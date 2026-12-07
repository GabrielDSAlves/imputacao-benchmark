"""Dados sintéticos com a estrutura dos reais, para os testes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pm25impute.data.dataset import DISTANCIAS_KM, POLUENTES, Dataset


def dados_sinteticos(inicio: str = "2018-01-01", fim: str = "2023-12-31 23:00", seed: int = 0) -> Dataset:
    """Série com ciclo diário e anual, eventos de vários dias e falhas de vários tamanhos."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(inicio, fim, freq="h")
    n = len(idx)
    t = np.arange(n)
    evento = pd.Series(rng.normal(0, 1, n)).ewm(span=72).mean().to_numpy() * 6
    regional = (
        18
        + 6 * np.cos(2 * np.pi * (idx.dayofyear - 200) / 365.25)
        + 4 * np.sin(2 * np.pi * (idx.hour - 6) / 24)
        + evento
    )
    regional = np.clip(regional, 2, None)

    def com_ruido(escala: float) -> np.ndarray:
        return np.clip(regional * escala + rng.normal(0, 2.0, n), 1, None).round(0)

    alvo = pd.Series(com_ruido(1.0), index=idx, name="pm25")
    vizinhas = pd.DataFrame({c: com_ruido(rng.uniform(0.7, 1.3)) for c in DISTANCIAS_KM}, index=idx)
    poluentes = pd.DataFrame({"mp10": com_ruido(1.8), "no2": com_ruido(3.0), "co": regional / 20}, index=idx)
    met = pd.DataFrame(
        {
            "met_temp": 20 + 5 * np.sin(2 * np.pi * t / 24),
            "met_ur": 70 + rng.normal(0, 5, n),
            "met_vv": np.abs(rng.normal(1.5, 0.5, n)),
            "met_u": rng.normal(0, 1, n),
            "met_v": rng.normal(0, 1, n),
        },
        index=idx,
    )

    # falhas curtas e longas; em metade delas os poluentes também faltam
    falha = np.zeros(n, bool)
    i = 0
    while i < n:
        i += int(rng.exponential(120)) + 1
        tam = int(rng.choice([1, 1, 1, 2, 2, 3, 5, 8, 24, 72]))
        falha[i : i + tam] = True
        i += tam
    alvo[falha] = np.nan
    parada = falha & (rng.random(n) < 0.5)
    poluentes.loc[parada, POLUENTES] = np.nan
    for c in vizinhas:
        vizinhas.loc[rng.random(n) < 0.05, c] = np.nan
    distancias = pd.Series(DISTANCIAS_KM, name="km")
    return Dataset(alvo, vizinhas, poluentes, met, distancias, {"sintetico": True})
