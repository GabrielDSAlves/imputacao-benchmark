import numpy as np
import pytest

from pm25impute import dados_sinteticos, gravar, rodar_benchmark
from pm25impute.benchmark import BenchmarkConfig
from pm25impute.metricas import ic_diferenca_rmse, ic_rmse, mae, nse, rmse, ultrapassagens, vies
from pm25impute.modelos import Imputador, InterpolacaoLinear, carregar_modelo, conferir_imputacao


def test_metricas_basicas():
    r, p = np.array([1.0, 2, 3]), np.array([2.0, 2, 4])
    assert rmse(r, p) == pytest.approx(np.sqrt(2 / 3))
    assert mae(r, p) == pytest.approx(2 / 3)
    assert vies(r, p) == pytest.approx(2 / 3)
    assert nse(r, r) == 1 and nse(r, np.full(3, 2.0)) == 0


def test_ultrapassagens():
    u = ultrapassagens([10, 20, 30, 5], [16, 18, 10, 4], 15)
    assert (u["acertos"], u["falsos_alarmes"], u["perdas"]) == (1, 1, 1)
    assert u["pod"] == 0.5 and u["far"] == 0.5 and u["csi"] == pytest.approx(1 / 3)


def test_ic_contem_o_valor():
    rng = np.random.default_rng(0)
    r = rng.normal(20, 5, 600)
    p = r + rng.normal(0, 2, 600)
    lac = np.repeat(np.arange(200), 3)
    lo, hi = ic_rmse(r, p, lac, 300)
    assert lo < rmse(r, p) < hi
    d, lo, hi = ic_diferenca_rmse(r, p, r + rng.normal(0, 4, 600), lac, 300)
    assert d < 0 and hi < 0


def test_conferir_imputacao():
    with pytest.raises(ValueError):
        conferir_imputacao(np.array([1.0, np.nan]), 2, "x")
    with pytest.raises(ValueError):
        conferir_imputacao(np.array([1.0]), 2, "x")


def test_registro():
    assert isinstance(carregar_modelo("idw"), Imputador)
    assert isinstance(InterpolacaoLinear(), Imputador)
    with pytest.raises(KeyError):
        carregar_modelo("nao_existe")


def test_execucao_completa(tmp_path):
    ds = dados_sinteticos(inicio="2020-01-01", fim="2022-12-31 23:00")
    cfg = BenchmarkConfig.model_validate(
        {"modelos": [{"name": "interpolacao_linear"}, {"name": "climatologia"}, {"name": "idw"}], "n_boot": 50}
    )
    res = rodar_benchmark(cfg, dataset=ds)
    assert set(res.placar.index) == {"interpolacao_linear", "climatologia", "idw"}
    assert res.placar.loc["idw", "rmse"] < res.placar.loc["interpolacao_linear", "rmse"]
    assert set(res.recortes["recorte"]) >= {"Tamanho da lacuna", "Concentração de MP2,5"}
    assert set(res.recortes["metrica"]) == {"rmse", "vies"}
    assert {"nse", "vies"} <= set(res.placar.columns) and {"pod", "far", "csi"} <= set(res.diaria.columns)
    pasta = gravar(res, tmp_path / "saida")
    for arq in ["placar.md", "placar.csv", "recortes.csv", "previsoes.csv", "metadata.json", "placar.png"]:
        assert (pasta / arq).exists()


def test_carregar_por_caminho():
    assert carregar_modelo("pm25impute.modelos.referencia:IDW").name == "idw"
