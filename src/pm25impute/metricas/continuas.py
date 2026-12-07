"""Métricas contínuas."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _pares(real: ArrayLike, prev: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    r, p = np.asarray(real, dtype="float64"), np.asarray(prev, dtype="float64")
    if r.shape != p.shape:
        raise ValueError(f"tamanhos diferentes: {r.shape} e {p.shape}")
    return r, p


def rmse(real: ArrayLike, prev: ArrayLike) -> float:
    """Raiz do erro quadrático médio."""
    r, p = _pares(real, prev)
    return float(np.sqrt(np.mean((p - r) ** 2))) if r.size else float("nan")


def mae(real: ArrayLike, prev: ArrayLike) -> float:
    """Erro absoluto médio."""
    r, p = _pares(real, prev)
    return float(np.mean(np.abs(p - r))) if r.size else float("nan")


def vies(real: ArrayLike, prev: ArrayLike) -> float:
    """Média de (previsto − real)."""
    r, p = _pares(real, prev)
    return float(np.mean(p - r)) if r.size else float("nan")


def nse(real: ArrayLike, prev: ArrayLike) -> float:
    """Eficiência de Nash-Sutcliffe: 1 − Σ(p − r)² / Σ(r − r̄)²."""
    r, p = _pares(real, prev)
    return float(1 - np.sum((p - r) ** 2) / np.sum((r - r.mean()) ** 2)) if r.size > 1 else float("nan")


def ultrapassagens(real: ArrayLike, prev: ArrayLike, limite: float) -> dict[str, float]:
    """Acerto dos valores acima de ``limite``: acertos, falsos alarmes, perdas, POD, FAR e CSI."""
    r, p = _pares(real, prev)
    a = int(np.sum((r > limite) & (p > limite)))
    b = int(np.sum((r <= limite) & (p > limite)))
    c = int(np.sum((r > limite) & (p <= limite)))
    nan = float("nan")
    return {
        "acertos": a,
        "falsos_alarmes": b,
        "perdas": c,
        "pod": a / (a + c) if a + c else nan,
        "far": b / (a + b) if a + b else nan,
        "csi": a / (a + b + c) if a + b + c else nan,
    }
