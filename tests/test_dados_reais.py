"""Confere que o benchmark reproduz o gabarito e as referências do trabalho original."""

from pathlib import Path

import pytest

from pm25impute import carregar_dados, montar_tarefa
from pm25impute.metricas import rmse
from pm25impute.modelos import IDW, InterpolacaoLinear

PASTA = Path(__file__).parents[1] / "data"
pytestmark = [
    pytest.mark.dados_reais,
    pytest.mark.skipif(not (PASTA / "pm25_estacoes_horario.csv").exists(), reason="sem dados reais"),
]


def test_reproduz_o_trabalho():
    ds = carregar_dados(PASTA)
    t = montar_tarefa(ds)
    assert int(t.mascara.sum()) == 5859
    for modelo, esperado in [(InterpolacaoLinear(), 8.76), (IDW(), 7.56)]:
        modelo.fit(t.treino, t.simulador)
        assert rmse(t.verdade, modelo.imputar(t.teste)) == pytest.approx(esperado, abs=0.005)
