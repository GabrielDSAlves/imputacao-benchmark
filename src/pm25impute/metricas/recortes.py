"""Recortes do gabarito e escala diária."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pm25impute.atributos import chave_calendario, por_calendario
from pm25impute.metricas.continuas import rmse, ultrapassagens
from pm25impute.tarefa import Tarefa

ESTACOES_ANO = {
    m: e
    for e, meses in [("verão", (12, 1, 2)), ("outono", (3, 4, 5)), ("inverno", (6, 7, 8)), ("primavera", (9, 10, 11))]
    for m in meses
}

# coluna -> (título, grupos)
RECORTES = {
    "tamanho": ("Tamanho da lacuna", ["até 3 h", "4 a 24 h", "mais de 24 h"]),
    "concentracao": ("Concentração de MP2,5", ["baixa", "média", "pico"]),
    "vizinhas": ("Vizinhas medindo", ["até 3", "4", "5"]),
    "estacao_ano": ("Estação do ano", ["verão", "outono", "inverno", "primavera"]),
    "mp10": ("MP10 na hora da lacuna", ["com MP10", "sem MP10"]),
}


def tabela_gabarito(tarefa: Tarefa) -> pd.DataFrame:
    """Uma linha por hora do gabarito, com o valor real, a lacuna e os recortes.

    Concentração: baixa até a mediana, média até o percentil 90 e pico acima, por (mês, hora),
    calculados no treino.
    """
    m = tarefa.mascara
    idx = pd.DatetimeIndex(m.index[m.to_numpy()])
    id_lacuna = (m != m.shift()).cumsum()[m]
    tamanho = id_lacuna.map(id_lacuna.value_counts())
    real = tarefa.verdade.to_numpy()
    obs_treino = tarefa.treino.alvo.dropna()
    mediana = por_calendario(obs_treino).median().reindex(chave_calendario(idx)).to_numpy()
    p90 = por_calendario(obs_treino).quantile(0.9).reindex(chave_calendario(idx)).to_numpy()
    n_viz = tarefa.teste.vizinhas.reindex(idx).notna().sum(axis=1).to_numpy()
    n_max = tarefa.teste.vizinhas.shape[1]
    tem_mp10 = tarefa.teste.poluentes["mp10"].reindex(idx).notna().to_numpy()
    return pd.DataFrame(
        {
            "real": real,
            "lacuna": id_lacuna.to_numpy(),
            "tamanho": pd.cut(tamanho.to_numpy(), [0, 3, 24, np.inf], labels=RECORTES["tamanho"][1]).astype(str),
            "concentracao": np.select([real <= mediana, real <= p90], ["baixa", "média"], "pico"),
            "vizinhas": pd.cut(
                n_viz, [-1, n_max - 2, n_max - 1, n_max], labels=[f"até {n_max - 2}", str(n_max - 1), str(n_max)]
            ).astype(str),
            "estacao_ano": idx.month.map(ESTACOES_ANO),
            "mp10": np.where(tem_mp10, "com MP10", "sem MP10"),
        },
        index=idx,
    )


def escala_diaria(tarefa: Tarefa, previsoes: pd.DataFrame, min_horas: int = 18, limite: float = 15.0) -> pd.DataFrame:
    """Erro da média diária (dia válido com ``min_horas`` horas medidas).

    RMSE nos dias perdidos (sem imputar, ficariam com menos de ``min_horas`` horas) e em todos os
    dias afetados. POD, FAR e CSI dos dias acima de ``limite`` µg/m³, nos dias afetados.
    """
    y_true = tarefa.teste.alvo.copy()
    y_true[tarefa.mascara] = tarefa.verdade
    dia = y_true.index.floor("D")
    real_dia = y_true.groupby(dia).mean().where(y_true.notna().groupby(dia).sum() >= min_horas)
    afetados = real_dia.index[real_dia.notna() & (tarefa.mascara.groupby(dia).sum() > 0).to_numpy()]
    restantes = tarefa.teste.alvo.groupby(dia).count()
    perdidos = afetados[(restantes.reindex(afetados) < min_horas).to_numpy()]
    linhas = {}
    for nome in previsoes.columns:
        s = y_true.copy()
        s[tarefa.mascara] = previsoes[nome].to_numpy()
        d = s.groupby(dia).mean()
        linhas[nome] = {
            "rmse_dias_perdidos": rmse(real_dia[perdidos], d[perdidos]),
            "rmse_dias_afetados": rmse(real_dia[afetados], d[afetados]),
            **ultrapassagens(real_dia[afetados], d[afetados], limite),
        }
    out = pd.DataFrame(linhas).T
    out.attrs.update(
        dias_afetados=len(afetados),
        dias_perdidos=len(perdidos),
        limite=limite,
        dias_acima=int((real_dia[afetados] > limite).sum()),
    )
    return out
