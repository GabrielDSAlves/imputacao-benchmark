"""Interface dos imputadores."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from pm25impute.tarefa import DadosImputacao, Simulador


@runtime_checkable
class Imputador(Protocol):
    """Interface de um modelo do pm25impute.

    ``fit`` recebe o treino e o :class:`Simulador`. ``imputar`` recebe a série com as lacunas
    do teste (``dados.mascara``) e devolve um valor por posição marcada, em ordem de tempo,
    sem ``NaN``.

    Opcionais: ``diagnosticos`` (dict serializável em JSON) e ``componentes()``, com as
    previsões dos submodelos na última imputação.
    """

    name: str

    def fit(self, treino: DadosImputacao, simulador: Simulador) -> None: ...

    def imputar(self, dados: DadosImputacao) -> np.ndarray: ...


def conferir_imputacao(valores: np.ndarray, n: int, nome: str) -> np.ndarray:
    """Valida a saída de ``imputar`` (tamanho e valores finitos)."""
    arr = np.asarray(valores, dtype="float64").reshape(-1)
    if arr.shape != (n,):
        raise ValueError(f"{nome}: imputar devolveu {arr.shape}, esperado ({n},)")
    if not np.isfinite(arr).all():
        raise ValueError(f"{nome}: imputar devolveu NaN ou infinito")
    return arr
