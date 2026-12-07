"""A tarefa de imputação: o que o modelo vê no treino e no teste."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from pm25impute.data.dataset import Dataset
from pm25impute.tarefa.lacunas import EstacaoParada, criar_lacunas, tamanhos_das_falhas


@dataclass
class DadosImputacao:
    """Dados entregues ao modelo, com índice horário. ``mascara`` marca as posições a imputar."""

    alvo: pd.Series
    vizinhas: pd.DataFrame
    poluentes: pd.DataFrame
    met: pd.DataFrame
    distancias: pd.Series
    mascara: pd.Series | None = None

    def recortar(self, fim: pd.Timestamp) -> DadosImputacao:
        """Mesmos dados até ``fim`` (inclusive)."""

        def corte(x):  # type: ignore[no-untyped-def]
            return None if x is None else x.loc[:fim]

        return DadosImputacao(
            corte(self.alvo),
            corte(self.vizinhas),
            corte(self.poluentes),
            corte(self.met),
            self.distancias,
            corte(self.mascara),
        )


class Simulador:
    """Cria lacunas no treino com o mesmo protocolo do gabarito."""

    def __init__(self, tamanhos: np.ndarray, parada: EstacaoParada) -> None:
        self.tamanhos = tamanhos
        self._parada = parada

    def simular(self, dados: DadosImputacao, frac: float, seed: int, seed_parada: int) -> DadosImputacao:
        """Cópia de ``dados`` com lacunas novas em ``frac`` das horas medidas, marcadas em ``mascara``."""
        y, m = criar_lacunas(dados.alvo, frac, self.tamanhos, seed)
        pol = self._parada.aplicar(m, seed_parada).reindex(dados.alvo.index)
        return replace(dados, alvo=y, poluentes=pol, mascara=m)


@dataclass
class Tarefa:
    """Treino, teste e gabarito (``verdade``)."""

    treino: DadosImputacao
    teste: DadosImputacao
    verdade: pd.Series
    simulador: Simulador
    inicio_teste: pd.Timestamp

    @property
    def mascara(self) -> pd.Series:
        assert self.teste.mascara is not None
        return self.teste.mascara

    def hash_gabarito(self) -> str:
        h = hashlib.sha256()
        h.update(np.asarray(pd.DatetimeIndex(self.verdade.index).asi8).tobytes())
        h.update(self.verdade.to_numpy(dtype="float64").tobytes())
        return "sha256:" + h.hexdigest()


def montar_tarefa(
    ds: Dataset,
    inicio_teste: str = "2022-01-01",
    frac_gabarito: float = 0.15,
    tamanho_max: int = 168,
    seed: int = 1,
) -> Tarefa:
    """Treino antes de ``inicio_teste``; gabarito com ``frac_gabarito`` das horas medidas do teste.

    Tamanhos das lacunas: falhas reais de até ``tamanho_max`` horas. Estação parada com semente ``seed + 300``.
    """
    inicio = pd.Timestamp(inicio_teste)
    falhas = tamanhos_das_falhas(ds.alvo)
    tamanhos = falhas[falhas <= tamanho_max]
    parada = EstacaoParada(ds.alvo, ds.poluentes)
    no_teste = ds.indice >= inicio
    y_lacunas, mascara = criar_lacunas(ds.alvo, frac_gabarito, tamanhos, seed, periodo=no_teste)
    pol_teste = parada.aplicar(mascara, seed + 300)

    completo = DadosImputacao(ds.alvo, ds.vizinhas, ds.poluentes, ds.met, ds.distancias)
    treino = completo.recortar(inicio - pd.Timedelta(hours=1))
    teste = DadosImputacao(y_lacunas, ds.vizinhas, pol_teste, ds.met, ds.distancias, mascara)
    verdade = ds.alvo[mascara]
    return Tarefa(treino, teste, verdade, Simulador(tamanhos, parada), inicio)
