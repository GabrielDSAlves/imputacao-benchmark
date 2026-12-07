"""Modelos de referência (baselines)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pm25impute.atributos import (
    atributos_base,
    chave_calendario,
    idw,
    por_calendario,
    razoes_medias,
    vizinhas_ajustadas,
)
from pm25impute.tarefa import DadosImputacao, Simulador


def _mascara(dados: DadosImputacao) -> pd.Series:
    if dados.mascara is None:
        raise ValueError("dados.mascara é None: nada a imputar")
    return dados.mascara


class InterpolacaoLinear:
    """Reta entre o último valor antes e o primeiro depois da lacuna."""

    name = "interpolacao_linear"

    def fit(self, treino: DadosImputacao, simulador: Simulador) -> None:
        pass

    def imputar(self, dados: DadosImputacao) -> np.ndarray:
        return atributos_base(dados.alvo, _mascara(dados))["interp"].to_numpy()


class Climatologia:
    """Média do treino para o mesmo mês e hora."""

    name = "climatologia"

    def __init__(self) -> None:
        self._tabela: pd.Series | None = None

    def fit(self, treino: DadosImputacao, simulador: Simulador) -> None:
        self._tabela = por_calendario(treino.alvo.dropna()).mean()

    def imputar(self, dados: DadosImputacao) -> np.ndarray:
        assert self._tabela is not None, "chame fit antes"
        idx = pd.DatetimeIndex(dados.alvo.index[_mascara(dados).to_numpy()])
        valores = self._tabela.reindex(chave_calendario(idx)).to_numpy()
        return np.where(np.isnan(valores), float(self._tabela.mean()), valores)


class IDW:
    """Média das vizinhas ajustadas ao nível do alvo, com peso 1/d². Sem vizinhas, interpola."""

    name = "idw"

    def __init__(self) -> None:
        self._razoes: pd.Series | None = None

    def fit(self, treino: DadosImputacao, simulador: Simulador) -> None:
        self._razoes = razoes_medias(treino.alvo, treino.vizinhas)

    def imputar(self, dados: DadosImputacao) -> np.ndarray:
        assert self._razoes is not None, "chame fit antes"
        m = _mascara(dados)
        ajustados = vizinhas_ajustadas(dados.alvo, m, dados.vizinhas, self._razoes)
        return idw(ajustados, dados.distancias, atributos_base(dados.alvo, m)["interp"].to_numpy())
