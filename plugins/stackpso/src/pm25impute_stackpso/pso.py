"""Problema de otimização dos pesos, PSO, solução exata e ajuste do PSO com Optuna."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon


class Objetivo:
    """f(w) = MSE da combinação = wᵀAw − 2bᵀw + c, com A = PᵀP/N, b = Pᵀy/N, c = média de y²."""

    def __init__(self, P: np.ndarray, y: np.ndarray) -> None:
        self.A, self.b, self.c = P.T @ P / len(y), P.T @ y / len(y), float(np.mean(y**2))

    def __call__(self, w: np.ndarray) -> float:
        return float(w @ self.A @ w - 2 * self.b @ w + self.c)

    def lote(self, W: np.ndarray) -> np.ndarray:
        """f para várias linhas de pesos de uma vez."""
        return np.einsum("ij,jk,ik->i", W, self.A, W) - 2 * W @ self.b + self.c


def softmax(theta: np.ndarray) -> np.ndarray:
    e = np.exp(theta - theta.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def pso(
    f: Objetivo,
    n_dim: int,
    seed: int = 1,
    n_particulas: int = 30,
    n_iteracoes: int = 100,
    inercia: float = 0.7,
    c1: float = 1.5,
    c2: float = 1.5,
    limite: float = 8.0,
    inercia_final: float | None = None,
    v_max: float | None = None,
    topologia: str = "global",
    vizinhos: int = 2,
    guardar_particulas: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Minimiza f(softmax(θ)) com um enxame de partículas.

    Valores padrão: PSO clássico. ``inercia_final``, ``v_max`` e ``topologia="anel"`` são usados
    no ajuste com Optuna. ``guardar_particulas`` guarda os pesos de todas as partículas.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, (n_particulas, n_dim))
    v = np.zeros_like(x)
    f_x = f.lote(softmax(x))
    p_best, f_pbest = x.copy(), f_x.copy()
    hist: dict[str, list[Any]] = {
        "f": [f_pbest.min()],
        "g": [softmax(p_best[np.argmin(f_pbest)])],
        "avaliacoes": [n_particulas],
    }
    if guardar_particulas:
        hist["particulas"] = [softmax(x)]
    viz = None
    if topologia == "anel":
        viz = np.array([[(i + d) % n_particulas for d in range(-vizinhos, vizinhos + 1)] for i in range(n_particulas)])
    for it in range(n_iteracoes - 1):
        if viz is not None:
            guia = p_best[viz[np.arange(n_particulas), np.argmin(f_pbest[viz], axis=1)]]
        else:
            guia = p_best[np.argmin(f_pbest)]
        w = inercia if inercia_final is None else inercia + (inercia_final - inercia) * it / max(n_iteracoes - 2, 1)
        r1, r2 = rng.random(x.shape), rng.random(x.shape)
        v = w * v + c1 * r1 * (p_best - x) + c2 * r2 * (guia - x)
        if v_max is not None:
            v = np.clip(v, -v_max, v_max)
        x = np.clip(x + v, -limite, limite)
        f_x = f.lote(softmax(x))
        melhorou = f_x < f_pbest
        p_best[melhorou], f_pbest[melhorou] = x[melhorou], f_x[melhorou]
        hist["avaliacoes"].append(hist["avaliacoes"][-1] + n_particulas)
        hist["f"].append(f_pbest.min())
        hist["g"].append(softmax(p_best[np.argmin(f_pbest)]))
        if guardar_particulas:
            hist["particulas"].append(softmax(x))
    return softmax(p_best[np.argmin(f_pbest)]), {k: np.array(v_) for k, v_ in hist.items()}


def solucao_exata(f: Objetivo) -> tuple[np.ndarray, float]:
    """Ótimo por SLSQP, polido pelas condições de KKT nos pesos positivos."""
    k = len(f.b)
    exato = minimize(
        f,
        np.full(k, 1 / k),
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"ftol": 1e-12},
    )
    w0 = exato.x
    S = np.flatnonzero(w0 > 1e-6)
    M = np.block([[2 * f.A[np.ix_(S, S)], np.ones((len(S), 1))], [np.ones((1, len(S))), np.zeros((1, 1))]])
    sol = np.linalg.solve(M, np.r_[2 * f.b[S], 1.0])
    w = np.zeros(k)
    w[S] = sol[: len(S)]
    if not (w >= 0).all():
        w = w0
    return w, min(f(w), float(exato.fun))


def ajustar_pso(
    f: Objetivo,
    f_estrela: float,
    w_estrela: np.ndarray,
    n_trials: int = 100,
    seeds_busca: tuple[int, ...] = tuple(range(101, 111)),
    seeds_validacao: tuple[int, ...] = tuple(range(10)),
    orcamento: int = 3000,
    seed: int = 1,
    log: Callable[[str], None] = print,
    detalhes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ajusta os hiperparâmetros do PSO com Optuna, minimizando a área sob a curva de convergência.

    J = média, nas ``orcamento`` avaliações, de log10 do erro relativo ao ótimo exato.
    ``detalhes`` recebe o estudo, as configurações e a validação por semente.
    """
    import optuna

    k = len(f.b)
    gap_min, tol = 1e-12, 1e-6

    def medir(cfg: dict[str, Any], s: int) -> dict[str, Any]:
        cfg = dict(cfg)
        n = cfg.pop("n_particulas")
        w, h = pso(f, k, seed=s, n_particulas=n, n_iteracoes=orcamento // n, **cfg)
        grade = np.arange(1, orcamento + 1)
        pos = np.searchsorted(h["avaliacoes"], grade, side="right") - 1
        melhor = np.where(pos >= 0, h["f"][np.clip(pos, 0, None)], h["f"][0])
        g = np.maximum((melhor - f_estrela) / f_estrela, gap_min)
        ate = np.flatnonzero(g <= tol)
        return {
            "J": float(np.mean(np.log10(g))),
            "avaliacoes_ate_otimo": int(ate[0] + 1) if len(ate) else None,
            "dif_pesos": float(np.abs(w - w_estrela).max()),
            "pesos": w,
            "f_final": float(h["f"][-1]),
            "curva": g,
        }

    def config(p: dict[str, Any]) -> dict[str, Any]:
        c = {k: p[k] for k in ("n_particulas", "inercia", "c1", "c2", "topologia")}
        return c | {"inercia_final": p.get("inercia_final"), "v_max": p.get("v_max"), "vizinhos": p.get("vizinhos", 2)}

    def objetivo(trial: optuna.Trial) -> float:
        p: dict[str, Any] = {
            "n_particulas": trial.suggest_int("n_particulas", 10, 100, step=5),
            "inercia": trial.suggest_float("inercia", 0.3, 1.0),
            "c1": trial.suggest_float("c1", 0.3, 3.0),
            "c2": trial.suggest_float("c2", 0.3, 3.0),
            "topologia": trial.suggest_categorical("topologia", ["global", "anel"]),
        }
        if trial.suggest_categorical("inercia_decrescente", [True, False]):
            p["inercia_final"] = trial.suggest_float("inercia_final", 0.1, 1.0)
        if trial.suggest_categorical("limitar_velocidade", [True, False]):
            p["v_max"] = trial.suggest_float("v_max", 0.2, 8.0, log=True)
        if p["topologia"] == "anel":
            p["vizinhos"] = trial.suggest_int("vizinhos", 1, 5)
        valores = []
        for passo, s in enumerate(seeds_busca):
            valores.append(medir(config(p), s)["J"])
            trial.report(float(np.mean(valores)), passo)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(valores))

    estudo = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    estudo.enqueue_trial(
        {
            "n_particulas": 30,
            "inercia": 0.7,
            "c1": 1.5,
            "c2": 1.5,
            "topologia": "global",
            "inercia_decrescente": False,
            "limitar_velocidade": False,
        }
    )
    estudo.optimize(objetivo, n_trials=n_trials)
    melhor = config(estudo.best_params)
    classico = dict(n_particulas=30, inercia=0.7, c1=1.5, c2=1.5)
    val = {
        nome: [medir(cfg, s) for s in seeds_validacao] for nome, cfg in {"classico": classico, "optuna": melhor}.items()
    }
    J = {nome: np.array([r["J"] for r in rs]) for nome, rs in val.items()}
    dif = J["optuna"] - J["classico"]
    p_valor = float(wilcoxon(J["optuna"], J["classico"]).pvalue) if np.any(dif != 0) else 1.0
    podadas = sum(t.state == optuna.trial.TrialState.PRUNED for t in estudo.trials)
    if detalhes is not None:
        detalhes.update(
            estudo=estudo,
            configs={"classico": classico, "optuna": melhor},
            validacao=val,
            orcamento=orcamento,
            tol=tol,
            gap_min=gap_min,
        )
    log(f"PSO + Optuna: {len(estudo.trials)} tentativas ({podadas} podadas), melhor J {estudo.best_value:.2f}")

    def resumo(rs: list[dict[str, Any]]) -> dict[str, Any]:
        ate = [r["avaliacoes_ate_otimo"] for r in rs if r["avaliacoes_ate_otimo"] is not None]
        return {
            "J_media": float(np.mean([r["J"] for r in rs])),
            "avaliacoes_ate_otimo_mediana": float(np.median(ate)) if ate else None,
            "sementes_que_chegaram": len(ate),
            "maior_dif_pesos_exato": max(r["dif_pesos"] for r in rs),
        }

    return {
        "melhor_config": melhor,
        "tentativas": len(estudo.trials),
        "podadas": podadas,
        "classico": resumo(val["classico"]),
        "optuna": resumo(val["optuna"]),
        "wilcoxon_p": p_valor,
        "sementes_optuna_melhor": int((dif < 0).sum()),
        "dif_pesos_optuna_classico": float(np.abs(val["optuna"][0]["pesos"] - val["classico"][0]["pesos"]).max()),
    }
