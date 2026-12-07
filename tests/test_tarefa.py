import numpy as np
import pandas as pd
import pytest

from pm25impute import dados_sinteticos, montar_tarefa
from pm25impute.tarefa import criar_lacunas, tamanhos_das_falhas, trechos


@pytest.fixture(scope="module")
def ds():
    return dados_sinteticos(inicio="2020-01-01", fim="2022-12-31 23:00")


@pytest.fixture(scope="module")
def tarefa(ds):
    return montar_tarefa(ds, inicio_teste="2022-01-01", frac_gabarito=0.15)


def test_tamanhos_das_falhas():
    s = pd.Series([1, np.nan, np.nan, 2, np.nan, 3, np.nan, np.nan, np.nan])
    assert tamanhos_das_falhas(s).tolist() == [2, 1, 3]


def test_lacunas_so_apagam_medidos_e_ficam_separadas(ds):
    tam = tamanhos_das_falhas(ds.alvo)
    y, m = criar_lacunas(ds.alvo, 0.1, tam, seed=3)
    assert ds.alvo[m].notna().all()
    falta = y.isna().to_numpy()
    for i, j in trechos(m):  # vizinhos imediatos da lacuna artificial são observados
        assert (i == 0 or not falta[i - 1]) and (j == len(falta) or not falta[j])
    assert abs(m.sum() / ds.alvo.notna().sum() - 0.1) < 0.01


def test_gabarito_so_no_teste_e_reprodutivel(ds, tarefa):
    assert tarefa.mascara[tarefa.mascara].index.min() >= pd.Timestamp("2022-01-01")
    assert tarefa.treino.alvo.index.max() < pd.Timestamp("2022-01-01")
    assert tarefa.teste.alvo[tarefa.mascara].isna().all()  # o modelo não vê o gabarito
    outra = montar_tarefa(ds, inicio_teste="2022-01-01", frac_gabarito=0.15)
    assert outra.hash_gabarito() == tarefa.hash_gabarito()


def test_estacao_parada_reduz_mp10_nas_lacunas(ds, tarefa):
    antes = ds.poluentes["mp10"][tarefa.mascara].notna().mean()
    depois = tarefa.teste.poluentes["mp10"][tarefa.mascara].notna().mean()
    assert depois < antes


def test_simulador_cria_lacunas_no_treino(tarefa):
    sim = tarefa.simulador.simular(tarefa.treino, 0.1, seed=5, seed_parada=6)
    assert sim.mascara.sum() > 0
    assert sim.alvo[sim.mascara].isna().all()
    assert tarefa.treino.alvo[sim.mascara].notna().all()
