"""Executa o benchmark: monta a tarefa, treina cada modelo, imputa o gabarito e mede."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pm25impute.benchmark.config import BenchmarkConfig
from pm25impute.data import Dataset, carregar_dados, dados_sinteticos, hash_dados
from pm25impute.metricas import (
    RECORTES,
    escala_diaria,
    ic_diferenca_rmse,
    ic_rmse,
    mae,
    nse,
    rmse,
    tabela_gabarito,
    vies,
)
from pm25impute.modelos import Imputador, carregar_modelo, conferir_imputacao
from pm25impute.tarefa import Tarefa, montar_tarefa


@dataclass
class Resultado:
    gabarito: pd.DataFrame  # uma linha por hora: real, recortes e previsões
    placar: pd.DataFrame
    recortes: pd.DataFrame  # RMSE e viés por recorte
    diferencas: pd.DataFrame  # RMSE(modelo) − RMSE(referência)
    diaria: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)
    diagnosticos: dict[str, Any] = field(default_factory=dict)
    modelos: dict[str, Any] = field(default_factory=dict)  # modelos treinados


def carregar_dataset(cfg: BenchmarkConfig) -> Dataset:
    if cfg.dados.fonte == "sintetico":
        return dados_sinteticos()
    fim_treino = pd.Timestamp(cfg.tarefa.inicio_teste) - pd.Timedelta(hours=1)
    return carregar_dados(cfg.dados.pasta, cfg.dados.estacao_alvo, str(fim_treino))


def rodar_modelo(modelo: Imputador, tarefa: Tarefa) -> tuple[dict[str, np.ndarray], dict[str, Any], float]:
    """Treina e imputa. Devolve as previsões do modelo e dos componentes, os diagnósticos e o tempo."""
    t0 = time.perf_counter()
    modelo.fit(tarefa.treino, tarefa.simulador)
    n = int(tarefa.mascara.sum())
    saida = {modelo.name: conferir_imputacao(modelo.imputar(tarefa.teste), n, modelo.name)}
    componentes = getattr(modelo, "componentes", None)
    if callable(componentes):
        for nome, valores in componentes().items():
            saida[f"{modelo.name}/{nome}"] = conferir_imputacao(valores, n, f"{modelo.name}/{nome}")
    diag = getattr(modelo, "diagnosticos", {}) or {}
    return saida, diag, time.perf_counter() - t0


def avaliar(tarefa: Tarefa, previsoes: pd.DataFrame, cfg: BenchmarkConfig) -> Resultado:
    gab = tabela_gabarito(tarefa)
    real, lac = gab["real"].to_numpy(), gab["lacuna"].to_numpy()
    prev = {nome: previsoes[nome].to_numpy() for nome in previsoes}

    placar = {}
    for nome, p in prev.items():
        lo, hi = ic_rmse(real, p, lac, cfg.n_boot, cfg.seed_boot) if cfg.n_boot else (np.nan, np.nan)
        placar[nome] = {
            "rmse": rmse(real, p),
            "rmse_ic_inf": lo,
            "rmse_ic_sup": hi,
            "mae": mae(real, p),
            "vies": vies(real, p),
            "nse": nse(real, p),
        }
    placar = pd.DataFrame(placar).T.sort_values("rmse")
    if cfg.referencia in placar.index:
        placar["ganho_sobre_referencia_%"] = 100 * (1 - placar["rmse"] / placar.loc[cfg.referencia, "rmse"])

    recortes = []
    for col, (titulo, grupos) in RECORTES.items():
        for g in grupos:
            sel = (gab[col] == g).to_numpy()
            if sel.any():
                for metrica, f in [("rmse", rmse), ("vies", vies)]:
                    recortes.append(
                        {
                            "metrica": metrica,
                            "recorte": titulo,
                            "grupo": g,
                            "n": int(sel.sum()),
                            **{nome: f(real[sel], p[sel]) for nome, p in prev.items()},
                        }
                    )
    recortes = pd.DataFrame(recortes)

    dif = {}
    if cfg.referencia in prev and cfg.n_boot:
        ref = prev[cfg.referencia]
        for nome, p in prev.items():
            if nome == cfg.referencia:
                continue
            dif[nome] = {}
            for rotulo, sel in [("geral", slice(None)), ("picos", (gab["concentracao"] == "pico").to_numpy())]:
                d, lo, hi = ic_diferenca_rmse(real[sel], p[sel], ref[sel], lac[sel], cfg.n_boot, cfg.seed_boot)
                dif[nome].update({rotulo: d, f"{rotulo}_ic_inf": lo, f"{rotulo}_ic_sup": hi})
    diferencas = pd.DataFrame(dif).T
    diaria = escala_diaria(tarefa, previsoes, cfg.min_horas_dia, cfg.limite_diario)
    return Resultado(pd.concat([gab, previsoes.set_axis(gab.index)], axis=1), placar, recortes, diferencas, diaria)


def rodar_benchmark(cfg: BenchmarkConfig, dataset: Dataset | None = None) -> Resultado:
    from pm25impute import __version__

    ds = dataset if dataset is not None else carregar_dataset(cfg)
    t = cfg.tarefa
    tarefa = montar_tarefa(ds, t.inicio_teste, t.frac_gabarito, t.tamanho_max, t.seed)
    previsoes: dict[str, np.ndarray] = {}
    diagnosticos: dict[str, Any] = {}
    tempos: dict[str, float] = {}
    treinados: dict[str, Any] = {}
    for mc in cfg.modelos:
        modelo = carregar_modelo(mc.name, **mc.kwargs)
        saida, diag, seg = rodar_modelo(modelo, tarefa)
        previsoes.update(saida)
        tempos[modelo.name] = round(seg, 1)
        treinados[modelo.name] = modelo
        if diag:
            diagnosticos[modelo.name] = diag
    res = avaliar(tarefa, pd.DataFrame(previsoes), cfg)
    res.diagnosticos = diagnosticos
    res.modelos = treinados
    res.metadata = {
        "pm25impute": __version__,
        "hash_dados": hash_dados(ds),
        "hash_gabarito": tarefa.hash_gabarito(),
        "horas_gabarito": int(tarefa.mascara.sum()),
        "lacunas_gabarito": int(res.gabarito["lacuna"].nunique()),
        "dias_afetados": res.diaria.attrs.get("dias_afetados"),
        "dias_perdidos_sem_imputar": res.diaria.attrs.get("dias_perdidos"),
        "dias_acima_do_limite": res.diaria.attrs.get("dias_acima"),
        "dados": ds.info,
        "segundos_por_modelo": tempos,
        "config": cfg.model_dump(),
    }
    return res
