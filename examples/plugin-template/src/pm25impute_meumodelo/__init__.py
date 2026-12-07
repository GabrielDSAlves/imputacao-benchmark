"""Exemplo mínimo: média entre a interpolação linear e o IDW das vizinhas."""

import numpy as np

from pm25impute.atributos import atributos_base, idw, razoes_medias, vizinhas_ajustadas
from pm25impute.tarefa import DadosImputacao, Simulador


class MeuModelo:
    name = "meumodelo"

    def __init__(self, peso_interp: float = 0.5) -> None:
        self.peso_interp = peso_interp

    def fit(self, treino: DadosImputacao, simulador: Simulador) -> None:
        self.razoes = razoes_medias(treino.alvo, treino.vizinhas)

    def imputar(self, dados: DadosImputacao) -> np.ndarray:
        interp = atributos_base(dados.alvo, dados.mascara)["interp"].to_numpy()
        viz = vizinhas_ajustadas(dados.alvo, dados.mascara, dados.vizinhas, self.razoes)
        return self.peso_interp * interp + (1 - self.peso_interp) * idw(viz, dados.distancias, interp)
