"""Intervalos de confiança por bootstrap de lacunas inteiras.

As horas de uma mesma lacuna têm erros correlacionados. Reamostrar hora a hora daria
intervalos estreitos demais, então reamostramos lacunas inteiras (bootstrap em blocos).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def _somas_por_lacuna(erro2: dict[str, np.ndarray], lacuna: ArrayLike) -> pd.DataFrame:
    tabela = pd.DataFrame({**erro2, "n": 1})
    return tabela.groupby(np.asarray(lacuna)).sum()


def ic_rmse(
    real: ArrayLike, prev: ArrayLike, lacuna: ArrayLike, n_boot: int = 1000, seed: int = 1, nivel: float = 0.95
) -> tuple[float, float]:
    """IC do RMSE reamostrando lacunas."""
    r, p = np.asarray(real, float), np.asarray(prev, float)
    soma = _somas_por_lacuna({"e": (p - r) ** 2}, lacuna)
    if len(soma) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    amostras = rng.integers(0, len(soma), size=(n_boot, len(soma)))
    rmses = np.sqrt(soma["e"].to_numpy()[amostras].sum(1) / soma["n"].to_numpy()[amostras].sum(1))
    a = (1 - nivel) / 2 * 100
    lo, hi = np.percentile(rmses, [a, 100 - a])
    return float(lo), float(hi)


def ic_diferenca_rmse(
    real: ArrayLike,
    prev_a: ArrayLike,
    prev_b: ArrayLike,
    lacuna: ArrayLike,
    n_boot: int = 1000,
    seed: int = 1,
    nivel: float = 0.95,
) -> tuple[float, float, float]:
    """RMSE(a) − RMSE(b) e IC por bootstrap pareado (as mesmas lacunas para os dois)."""
    r = np.asarray(real, float)
    pa, pb = np.asarray(prev_a, float), np.asarray(prev_b, float)
    soma = _somas_por_lacuna({"a": (pa - r) ** 2, "b": (pb - r) ** 2}, lacuna)
    dif = float(np.sqrt(np.mean((pa - r) ** 2)) - np.sqrt(np.mean((pb - r) ** 2)))
    if len(soma) < 2:
        return dif, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    amostras = rng.integers(0, len(soma), size=(n_boot, len(soma)))
    n = soma["n"].to_numpy()[amostras].sum(1)
    d = np.sqrt(soma["a"].to_numpy()[amostras].sum(1) / n) - np.sqrt(soma["b"].to_numpy()[amostras].sum(1) / n)
    a = (1 - nivel) / 2 * 100
    lo, hi = np.percentile(d, [a, 100 - a])
    return dif, float(lo), float(hi)
