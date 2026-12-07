"""Cinco imputadores combinados por média ponderada, com pesos escolhidos por PSO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from pm25impute.atributos import atributos_base, climatologia_em, idw, razao_local, razoes_medias, vizinhas_ajustadas
from pm25impute.metricas import rmse as _rmse
from pm25impute.tarefa import DadosImputacao, Simulador
from pm25impute_stackpso.pso import Objetivo, ajustar_pso, pso, solucao_exata
from pm25impute_stackpso.redes import prever_lstm, prever_mlp, treinar_lstm, treinar_mlp

COLS_VALOR_BASE = ["ant1", "ant2", "ant3", "pos1", "pos2", "pos3", "interp", "dia_ant", "dia_pos", "clim"]
COLS_EXTRAS = ["mp10_ajustado", "tem_mp10", "no2", "co", "met_temp", "met_ur", "met_vv", "met_u", "met_v"]
COLS_MP10_VIZ = ["mp10_aj_m2", "mp10_aj_m1", "mp10_aj_p1", "mp10_aj_p2", "mp10_variacao"]
GBM_FIXOS = {"early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 30}
NOMES = ["RF", "GBM", "MLP", "LSTM", "IDW"]


@dataclass
class _Contexto:
    """Aprendido no treino e usado na imputação."""

    razao_viz: pd.Series
    razao_mp10: float
    medianas_extras: pd.Series
    usar_vizinhas: bool = False
    usar_extras: bool = False
    usar_mp10_viz: bool = False


class StackPSO:
    """Stacking convexo de RF, GBM (normalizado pelo nível local), MLP, LSTM bidirecional e IDW.

    Parameters
    ----------
    n_replicas : int
        Réplicas de lacunas simuladas no treino.
    frac_treino : float
        Fração das horas medidas apagada em cada réplica.
    trials_rf, trials_gbm, trials_mlp, trials_lstm : int
        Tentativas do Optuna para cada imputador.
    ajustar_pso : bool
        Ajusta o PSO com Optuna. Só entra nos diagnósticos: os pesos usados são os do PSO clássico.
    trials_pso : int
        Tentativas do Optuna no ajuste do PSO.
    epocas_mlp_busca, epocas_mlp, epocas_lstm : int
        Máximo de épocas.
    seed : int
    """

    name = "stackpso"

    def __init__(
        self,
        n_replicas: int = 5,
        frac_treino: float = 0.10,
        trials_rf: int = 40,
        trials_gbm: int = 60,
        trials_mlp: int = 50,
        trials_lstm: int = 10,
        ajustar_pso: bool = True,
        trials_pso: int = 100,
        epocas_mlp_busca: int = 500,
        epocas_mlp: int = 800,
        epocas_lstm: int = 40,
        seed: int = 1,
        verboso: bool = True,
    ) -> None:
        self.n_replicas, self.frac_treino, self.seed = n_replicas, frac_treino, seed
        self.trials = {"rf": trials_rf, "gbm": trials_gbm, "mlp": trials_mlp, "lstm": trials_lstm, "pso": trials_pso}
        self.ajustar_pso_flag = ajustar_pso
        self.epocas_mlp_busca, self.epocas_mlp, self.epocas_lstm = epocas_mlp_busca, epocas_mlp, epocas_lstm
        self.verboso = verboso
        self.diagnosticos: dict[str, Any] = {}
        self._componentes: dict[str, np.ndarray] = {}
        self.ajuste_pso: dict[str, Any] = {}

    def _log(self, msg: str) -> None:
        if self.verboso:
            print(f"[stackpso] {msg}", flush=True)

    def _vizinhas(self, d: DadosImputacao, m: pd.Series, X_base: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        f = vizinhas_ajustadas(d.alvo, m, d.vizinhas, self.ctx.razao_viz)
        nomes_viz = list(f.columns)
        imp_idw = idw(f, d.distancias, X_base["interp"].to_numpy())
        f["n_viz"] = f.notna().sum(axis=1).astype(float)
        f["viz_media"] = f[nomes_viz].mean(axis=1).fillna(pd.Series(X_base["interp"].to_numpy(), index=f.index))
        for c in nomes_viz:
            f[c] = f[c].fillna(f["viz_media"])
        return f[nomes_viz + ["viz_media", "n_viz"]], imp_idw

    def _extras(self, d: DadosImputacao, m: pd.Series, X_base: pd.DataFrame) -> pd.DataFrame:
        razao, (p, _, _) = razao_local(d.alvo, m, d.poluentes["mp10"], self.ctx.razao_mp10, (0.1, 10.0))
        idx = d.alvo.index[p]
        f = pd.DataFrame(index=idx)
        f["mp10_ajustado"] = d.poluentes["mp10"].reindex(d.alvo.index).to_numpy(dtype="float64")[p] * razao
        f["tem_mp10"] = f["mp10_ajustado"].notna().astype(float)
        reserva = X_base["viz_media"] if "viz_media" in X_base else X_base["interp"]
        f["mp10_ajustado"] = f["mp10_ajustado"].fillna(pd.Series(reserva.to_numpy(), index=idx))
        outras = pd.concat([d.poluentes[["no2", "co"]], d.met], axis=1).reindex(idx).fillna(self.ctx.medianas_extras)
        return pd.concat([f, outras], axis=1)[COLS_EXTRAS]

    def _mp10_vizinho(self, d: DadosImputacao, m: pd.Series, mp10_ponto: np.ndarray) -> pd.DataFrame:
        razao, (p, inicio, fim) = razao_local(d.alvo, m, d.poluentes["mp10"], self.ctx.razao_mp10, (0.1, 10.0))
        w = d.poluentes["mp10"].reindex(d.alvo.index).to_numpy(dtype="float64")
        atual = w[p] * razao

        def mp10_em(pos: np.ndarray) -> np.ndarray:
            dentro = (pos >= 0) & (pos < len(w))
            return np.where(dentro, w[np.clip(pos, 0, len(w) - 1)], np.nan) * razao

        f = pd.DataFrame(index=d.alvo.index[p])
        for k, nome in zip([-2, -1, 1, 2], COLS_MP10_VIZ[:4], strict=True):
            f[nome] = mp10_em(p + k)
            f[nome] = f[nome].fillna(pd.Series(np.asarray(mp10_ponto), index=f.index))
        b_ant, b_pos = mp10_em(inicio - 1), mp10_em(fim + 1)
        b_ant, b_pos = np.where(np.isnan(b_ant), b_pos, b_ant), np.where(np.isnan(b_pos), b_ant, b_pos)
        fracao = (p - inicio + 1) / (fim - inicio + 2)
        f["mp10_variacao"] = np.nan_to_num(atual - (b_ant + fracao * (b_pos - b_ant)))
        return f

    def _atributos(
        self, d: DadosImputacao, m: pd.Series, mp10_ponto: np.ndarray | None = None
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Todos os atributos selecionados para os pontos de ``m`` e a imputação IDW."""
        X = atributos_base(d.alvo, m)
        V, imp_idw = self._vizinhas(d, m, X)
        if self.ctx.usar_vizinhas:
            X = pd.concat([X, V], axis=1)
        if self.ctx.usar_extras:
            E = self._extras(d, m, X)
            X = pd.concat([X, E], axis=1)
            if self.ctx.usar_mp10_viz:
                ponto = E["mp10_ajustado"].to_numpy() if mp10_ponto is None else mp10_ponto
                X = pd.concat([X, self._mp10_vizinho(d, m, ponto)], axis=1)
        return X, imp_idw

    def _rmse_cv(self, prever: Any, X: pd.DataFrame) -> float:
        erros = [_rmse(self.y[iv], prever(X.iloc[it], self.y[it], X.iloc[iv])) for it, iv in self.tscv.split(X)]
        return float(np.mean(erros))

    def _rf(self, params: dict[str, Any]) -> Any:
        def prever(X_tr: pd.DataFrame, y_tr: np.ndarray, X_novo: pd.DataFrame) -> np.ndarray:
            return RandomForestRegressor(**params, random_state=self.seed, n_jobs=-1).fit(X_tr, y_tr).predict(X_novo)

        return prever

    def _nivel(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        L = X[["ant1", "ant2", "ant3", "pos1", "pos2", "pos3"]].mean(axis=1).to_numpy() + 1.0
        Xn = X.copy()
        for c in self.cols_valor:
            Xn[c] = X[c] / L
        Xn["log_nivel"] = np.log(L)
        return Xn, L

    def _gbm(self, params: dict[str, Any]) -> Any:
        def prever(X_tr: pd.DataFrame, y_tr: np.ndarray, X_novo: pd.DataFrame) -> np.ndarray:
            Xt, Lt = self._nivel(X_tr)
            Xn, Ln = self._nivel(X_novo)
            mod = HistGradientBoostingRegressor(**params, **GBM_FIXOS, random_state=self.seed)
            mod.fit(Xt, y_tr / Lt, sample_weight=Lt**2)
            return mod.predict(Xn) * Ln

        return prever

    def _mlp(self, params: dict[str, Any]) -> Any:
        camadas = tuple(params[f"neuronios_camada_{i}"] for i in range(params["n_camadas"]))

        def prever(X_tr: pd.DataFrame, y_tr: np.ndarray, X_novo: pd.DataFrame) -> np.ndarray:
            corte = int(len(X_tr) * 0.9)
            esc = StandardScaler().fit(X_tr.iloc[:corte])
            mod, _ = treinar_mlp(
                esc.transform(X_tr.iloc[:corte]).astype(np.float32),
                y_tr[:corte].astype(np.float32),
                esc.transform(X_tr.iloc[corte:]).astype(np.float32),
                y_tr[corte:].astype(np.float32),
                camadas_ocultas=camadas,
                dropout=params["dropout"],
                lr=params["lr"],
                weight_decay=params["weight_decay"],
                epocas=self.epocas_mlp,
                seed=self.seed,
            )
            return prever_mlp(mod, esc.transform(X_novo).astype(np.float32))

        return prever

    def _sequencias(self, d: DadosImputacao, m: pd.Series, W: int) -> np.ndarray:
        """(amostras, 2W+1, canais): MP2,5, medição, climatologia, hora e dia do ano, vizinhas, MP10."""
        v = d.alvo.to_numpy(dtype="float64")
        p = np.flatnonzero(m.to_numpy())
        idx = pd.DatetimeIndex(d.alvo.index)
        media, desvio = self.media_seq, self.desvio_seq
        hora, dia = 2 * np.pi * idx.hour / 24, 2 * np.pi * idx.dayofyear / 365.25
        lista = [
            np.nan_to_num((v - media) / desvio),
            ~np.isnan(v),
            (climatologia_em(d.alvo, idx) - media) / desvio,
            np.sin(hora),
            np.cos(hora),
            np.sin(dia),
            np.cos(dia),
        ]
        extras = []
        if self.ctx.usar_vizinhas:
            extras.append(d.vizinhas.reindex(idx).mean(axis=1).to_numpy())
        if self.ctx.usar_extras:
            extras.append(d.poluentes["mp10"].reindex(idx).to_numpy() * self.ctx.razao_mp10)
        for x in extras:
            lista += [np.nan_to_num((x - media) / desvio), ~np.isnan(x)]
        canais = np.stack([np.asarray(c, dtype=float) for c in lista], axis=1).astype(np.float32)
        borda = np.zeros((W, canais.shape[1]), dtype=np.float32)
        canais = np.concatenate([borda, canais, borda])
        return canais[p[:, None] + np.arange(-W, W + 1)[None, :] + W]

    def _seq_treino(self, W: int) -> tuple[np.ndarray, np.ndarray]:
        if W not in self._cache_seq:
            X = np.concatenate([self._sequencias(r, r.mascara, W) for r in self.replicas])[self.ordem]
            self._cache_seq[W] = (X, ((self.y - self.media_seq) / self.desvio_seq).astype(np.float32))
        return self._cache_seq[W]

    def _lstm(self, params: dict[str, Any]) -> Any:
        def prever(X_tr: np.ndarray, y_tr: np.ndarray, X_novo: np.ndarray) -> np.ndarray:
            corte = int(len(X_tr) * 0.9)
            mod, _ = treinar_lstm(
                X_tr[:corte],
                y_tr[:corte],
                X_tr[corte:],
                y_tr[corte:],
                oculto=params["oculto"],
                camadas=params["camadas"],
                dropout=params["dropout"],
                lr=params["lr"],
                weight_decay=params["weight_decay"],
                epocas=self.epocas_lstm,
                seed=self.seed,
            )
            return prever_lstm(mod, X_novo) * self.desvio_seq + self.media_seq

        return prever

    def _estudo(self, objetivo: Any, n: int, poda: bool = False) -> optuna.Study:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1) if poda else None
        estudo = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=self.seed), pruner=pruner
        )
        estudo.optimize(objetivo, n_trials=n)
        return estudo

    def _buscar(self) -> dict[str, dict[str, Any]]:
        X, y, cv = self.X, self.y, self.tscv
        melhores: dict[str, dict[str, Any]] = {}
        self.estudos: dict[str, optuna.Study] = {}

        def obj_rf(t: optuna.Trial) -> float:
            p = {
                "n_estimators": t.suggest_int("n_estimators", 100, 800),
                "max_depth": t.suggest_int("max_depth", 4, 40),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 40),
                "max_features": t.suggest_float("max_features", 0.2, 1.0),
                "max_samples": t.suggest_float("max_samples", 0.4, 1.0),
            }
            return self._rmse_cv(self._rf(p), X)

        e = self._estudo(obj_rf, self.trials["rf"])
        melhores["rf"], self.estudos["rf"] = e.best_params, e
        self._log(f"RF: RMSE de validação {e.best_value:.3f}")

        Xn, L = self._nivel(X)

        def obj_gbm(t: optuna.Trial) -> float:
            p = {
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_iter": t.suggest_int("max_iter", 100, 2000),
                "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 7, 127),
                "max_depth": t.suggest_int("max_depth", 3, 15),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 200),
                "l2_regularization": t.suggest_float("l2_regularization", 1e-4, 10.0, log=True),
            }
            erros = []
            for it, iv in cv.split(Xn):
                mod = HistGradientBoostingRegressor(**p, **GBM_FIXOS, random_state=self.seed)
                mod.fit(Xn.iloc[it], y[it] / L[it], sample_weight=L[it] ** 2)
                erros.append(_rmse(y[iv], mod.predict(Xn.iloc[iv]) * L[iv]))
            return float(np.mean(erros))

        e = self._estudo(obj_gbm, self.trials["gbm"])
        melhores["gbm"], self.estudos["gbm"] = e.best_params, e
        self._log(f"GBM: RMSE de validação {e.best_value:.3f}")

        dobras = []
        for it, iv in cv.split(X):
            esc = StandardScaler().fit(X.iloc[it])
            dobras.append(
                (
                    esc.transform(X.iloc[it]).astype(np.float32),
                    esc.transform(X.iloc[iv]).astype(np.float32),
                    y[it].astype(np.float32),
                    y[iv].astype(np.float32),
                )
            )

        def obj_mlp(t: optuna.Trial) -> float:
            n = t.suggest_int("n_camadas", 1, 4)
            camadas = tuple(t.suggest_int(f"neuronios_camada_{i}", 16, 256, log=True) for i in range(n))
            dropout, lr = t.suggest_float("dropout", 0.0, 0.5), t.suggest_float("lr", 1e-4, 3e-2, log=True)
            wd = t.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
            erros = []
            for Xt, Xv, yt, yv in dobras:
                _, h = treinar_mlp(
                    Xt,
                    yt,
                    Xv,
                    yv,
                    camadas_ocultas=camadas,
                    dropout=dropout,
                    lr=lr,
                    weight_decay=wd,
                    epocas=self.epocas_mlp_busca,
                    seed=self.seed,
                )
                erros.append(min(h["val"]) ** 0.5)
            return float(np.mean(erros))

        e = self._estudo(obj_mlp, self.trials["mlp"])
        melhores["mlp"], self.estudos["mlp"] = e.best_params, e
        self._log(f"MLP: RMSE de validação {e.best_value:.3f}")

        def obj_lstm(t: optuna.Trial) -> float:
            W = t.suggest_categorical("janela", [24, 48, 72])
            p = {
                "oculto": t.suggest_categorical("oculto", [32, 64, 96, 128]),
                "camadas": t.suggest_int("camadas", 1, 2),
                "dropout": t.suggest_float("dropout", 0.0, 0.5),
                "lr": t.suggest_float("lr", 1e-4, 5e-3, log=True),
                "weight_decay": t.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            }
            Xs, ys = self._seq_treino(W)
            erros = []
            for k, (it, iv) in enumerate(cv.split(Xs)):
                _, h = treinar_lstm(Xs[it], ys[it], Xs[iv], ys[iv], epocas=self.epocas_lstm, seed=self.seed, **p)
                erros.append(min(h["val"]) ** 0.5 * self.desvio_seq)
                t.report(float(np.mean(erros)), k)
                if t.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(erros))

        e = self._estudo(obj_lstm, self.trials["lstm"], poda=True)
        melhores["lstm"], self.estudos["lstm"] = e.best_params, e
        self._log(f"LSTM: RMSE de validação {e.best_value:.3f}")
        return melhores

    def fit(self, treino: DadosImputacao, simulador: Simulador) -> None:
        np.random.seed(self.seed)  # noqa: NPY002
        torch.manual_seed(self.seed)
        s = self.seed
        self.replicas = [
            simulador.simular(treino, self.frac_treino, s + 100 + r, s + 200 + r) for r in range(self.n_replicas)
        ]
        tempos = np.concatenate([r.alvo.index[r.mascara.to_numpy()] for r in self.replicas])
        self.ordem = np.argsort(tempos, kind="stable")
        self.tempos = pd.DatetimeIndex(tempos[self.ordem])
        self.y = np.concatenate([treino.alvo[r.mascara].to_numpy() for r in self.replicas])[self.ordem]
        self.tscv = TimeSeriesSplit(n_splits=4, gap=8 * self.n_replicas)
        met_pol = pd.concat([treino.poluentes[["no2", "co"]], treino.met], axis=1)
        self.ctx = _Contexto(
            razao_viz=razoes_medias(treino.alvo, treino.vizinhas),
            razao_mp10=float(razoes_medias(treino.alvo, treino.poluentes[["mp10"]])["mp10"]),
            medianas_extras=met_pol.median(),
        )
        self.cols_valor = list(COLS_VALOR_BASE)
        diag: dict[str, Any] = {"amostras_treino": len(self.y)}

        def juntar(partes: list[pd.DataFrame]) -> pd.DataFrame:
            return pd.concat(partes).iloc[self.ordem].reset_index(drop=True)

        X = juntar([atributos_base(r.alvo, r.mascara) for r in self.replicas])
        saidas = [self._vizinhas(r, r.mascara, atributos_base(r.alvo, r.mascara)) for r in self.replicas]
        V = juntar([v for v, _ in saidas])
        self.idw_treino = np.concatenate([i for _, i in saidas])[self.ordem]

        rf_p = self._rf({"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.7})

        def gbm_p(X_tr: pd.DataFrame, y_tr: np.ndarray, X_novo: pd.DataFrame) -> np.ndarray:
            return (
                HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, random_state=self.seed)
                .fit(X_tr, y_tr)
                .predict(X_novo)
            )

        def testar(nome: str, X_sem: pd.DataFrame, X_com: pd.DataFrame) -> bool:
            linhas = {m: (self._rmse_cv(f, X_sem), self._rmse_cv(f, X_com)) for m, f in [("RF", rf_p), ("GBM", gbm_p)]}
            ganhos = {m: 100 * (1 - c / s_) for m, (s_, c) in linhas.items()}
            entra = all(g >= 0.5 for g in ganhos.values())
            diag.setdefault("selecao_atributos", {})[nome] = {"rmse_sem_com": linhas, "ganho_%": ganhos, "entra": entra}
            self._log(
                f"{nome}: ganho RF {ganhos['RF']:.1f}%, GBM {ganhos['GBM']:.1f}% -> "
                + ("entra" if entra else "fica de fora")
            )
            return entra

        X_viz = pd.concat([X, V], axis=1)
        if testar("vizinhas", X, X_viz):
            self.ctx.usar_vizinhas, X = True, X_viz
            self.cols_valor += [c for c in V.columns if c != "n_viz"]

        def base_r(r: DadosImputacao) -> pd.DataFrame:
            Xb = atributos_base(r.alvo, r.mascara)
            return pd.concat([Xb, self._vizinhas(r, r.mascara, Xb)[0]], axis=1) if self.ctx.usar_vizinhas else Xb

        E = juntar([self._extras(r, r.mascara, base_r(r)) for r in self.replicas])
        X_ext = pd.concat([X, E], axis=1)
        if testar("extras", X, X_ext):
            self.ctx.usar_extras, X = True, X_ext
            self.cols_valor += ["mp10_ajustado"]
            M = juntar([self._mp10_vizinho(r, r.mascara, np.full(int(r.mascara.sum()), np.nan)) for r in self.replicas])
            for c in COLS_MP10_VIZ[:4]:
                M[c] = M[c].fillna(E["mp10_ajustado"])
            X_m = pd.concat([X, M], axis=1)
            self.cols_valor += COLS_MP10_VIZ
            if testar("mp10_vizinho", X, X_m):
                self.ctx.usar_mp10_viz, X = True, X_m
            else:
                self.cols_valor = self.cols_valor[: -len(COLS_MP10_VIZ)]
        self.X = X
        self.colunas = list(X.columns)
        diag["atributos"] = self.colunas

        # padronização da LSTM
        self.media_seq, self.desvio_seq = float(np.nanmean(treino.alvo)), float(np.nanstd(treino.alvo))
        self._cache_seq: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        self.params = self._buscar()
        diag["hiperparametros"] = self.params
        self._prever = {
            "RF": self._rf(self.params["rf"]),
            "GBM": self._gbm(self.params["gbm"]),
            "MLP": self._mlp(self.params["mlp"]),
            "LSTM": self._lstm(self.params["lstm"]),
        }

        # previsões fora da amostra
        W = self.params["lstm"]["janela"]
        Xs, ys = self._seq_treino(W)
        dobras = list(TimeSeriesSplit(n_splits=5, gap=8 * self.n_replicas).split(X))
        P = np.full((len(X), len(NOMES)), np.nan)
        periodo = np.full(len(X), -1)
        for r, (it, bl) in enumerate(dobras):
            periodo[bl] = r
            for k, nome in enumerate(NOMES[:3]):
                P[bl, k] = self._prever[nome](X.iloc[it], self.y[it], X.iloc[bl])
            P[bl, 3] = self._prever["LSTM"](Xs[it], ys[it], Xs[bl])
            P[bl, 4] = self.idw_treino[bl]
            self._log(f"stacking: rodada {r + 1} de {len(dobras)}")
        fora = periodo >= 0
        self.dobras_comb = dobras
        P, y_s = P[fora], self.y[fora]
        self.P_fora, self.y_fora = P, y_s
        diag["rmse_fora_da_amostra"] = {n: _rmse(y_s, P[:, k]) for k, n in enumerate(NOMES)}

        # P e y divididos pelo desvio de y
        escala = float(y_s.std())
        f = Objetivo(P / escala, y_s / escala)
        rodadas = [pso(f, len(NOMES), seed=k, guardar_particulas=True) for k in range(5)]
        self.pesos = rodadas[self.seed % 5][0]
        w_ex, f_est = solucao_exata(f)
        self.objetivo, self.escala, self.rodadas_pso = f, escala, rodadas
        self.w_exato, self.f_exato = w_ex, f_est
        autoval = np.linalg.eigvalsh(f.A)
        diag["pesos_pso"] = dict(zip(NOMES, self.pesos.round(6).tolist(), strict=True))
        diag["pesos_por_semente"] = [w.round(6).tolist() for w, _ in rodadas]
        diag["pesos_slsqp"] = dict(zip(NOMES, w_ex.round(6).tolist(), strict=True))
        diag["rmse_fora_da_amostra"]["combinacao_pso"] = float(np.sqrt(f(self.pesos)) * escala)
        diag["rmse_fora_da_amostra"]["combinacao_exata"] = float(np.sqrt(f_est) * escala)
        diag["autovalores_PtP_sobre_N"] = autoval.round(4).tolist()
        diag["maior_dif_pso_slsqp"] = float(np.abs(self.pesos - w_ex).max())
        self._log(f"pesos PSO: {diag['pesos_pso']} | dif. para o SLSQP {diag['maior_dif_pso_slsqp']:.1e}")
        if self.ajustar_pso_flag:
            diag["ajuste_pso"] = ajustar_pso(
                f, f_est, w_ex, n_trials=self.trials["pso"], seed=self.seed, log=self._log, detalhes=self.ajuste_pso
            )

        self.diagnosticos = diag

    def imputar(self, dados: DadosImputacao) -> np.ndarray:
        m = dados.mascara
        assert m is not None
        X_novo, imp_idw = self._atributos(dados, m)
        X_novo = X_novo[self.colunas].reset_index(drop=True)
        # modelos finais: todo o treino
        prev = {nome: self._prever[nome](self.X, self.y, X_novo) for nome in NOMES[:3]}
        W = self.params["lstm"]["janela"]
        Xs, ys = self._seq_treino(W)
        prev["LSTM"] = self._prever["LSTM"](Xs, ys, self._sequencias(dados, m, W))
        prev["IDW"] = imp_idw
        P = np.column_stack([prev[n] for n in NOMES])
        self._componentes = prev
        return P @ self.pesos

    def componentes(self) -> dict[str, np.ndarray]:
        """Imputação de cada submodelo na última chamada de ``imputar``."""
        return dict(self._componentes)
