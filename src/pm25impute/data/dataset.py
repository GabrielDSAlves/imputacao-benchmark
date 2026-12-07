"""Leitura e preparo dos dados horários do QUALAR usados no benchmark."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# gerados por scripts/baixar_qualar.py
ARQUIVO_PM25 = "pm25_estacoes_horario.csv"
ARQUIVO_EXTRAS = "variaveis_extras_horario.csv"

# distância até Congonhas (km)
DISTANCIAS_KM = {
    "ibirapuera": 2.7,
    "usp_ipen": 9.4,
    "marginal_tiete": 13.6,
    "sbc_centro": 15.1,
    "pinheiros": 7.3,
}
POLUENTES = ["mp10", "no2", "co"]
VARIAVEIS_MET = ["temp", "ur", "vv", "u", "v"]


@dataclass
class Dataset:
    """Séries horárias no mesmo índice: alvo, vizinhas, poluentes do alvo e meteorologia regional."""

    alvo: pd.Series
    vizinhas: pd.DataFrame
    poluentes: pd.DataFrame
    met: pd.DataFrame
    distancias: pd.Series
    info: dict[str, object] = field(default_factory=dict)

    @property
    def indice(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.alvo.index)


def _corrigir_extras(extras: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Divide por 10 os valores decimais de CSVs antigos e retira os códigos 777 e 888 da direção do vento."""
    extras = extras.copy()
    temps = [c for c in extras.columns if c.endswith("_temp")]
    antigo = bool(temps) and float(extras[temps].stack().median()) > 60
    for c in extras.columns:
        if antigo and (c.endswith(("_temp", "_vv", "_press")) or c.endswith("_co")):
            extras[c] = extras[c] / 10
        if c.endswith("_dv"):
            extras[c] = extras[c].where(extras[c] <= 360)
    return extras, antigo


def carregar_dados(
    pasta: str | Path,
    estacao_alvo: str = "congonhas",
    fim_treino: str = "2021-12-31 23:00",
) -> Dataset:
    """Lê os dois CSVs do QUALAR. As colunas de MP2,5 diferentes de ``estacao_alvo`` viram vizinhas.

    ``fim_treino`` limita o período usado nas médias da meteorologia regional.
    """
    pasta = Path(pasta)
    pm = pd.read_csv(pasta / ARQUIVO_PM25, parse_dates=["datetime"]).set_index("datetime")
    pm = pm[~pm.index.duplicated()].sort_index().asfreq("h")
    zeros = int((pm[estacao_alvo] == 0).sum())
    pm = pm.mask(pm <= 0)
    alvo = pm[estacao_alvo].rename("pm25")
    vizinhas = pm.drop(columns=estacao_alvo)

    extras = pd.read_csv(pasta / ARQUIVO_EXTRAS, parse_dates=["datetime"]).set_index("datetime")
    extras = extras[~extras.index.duplicated()].sort_index().reindex(pm.index)
    extras, antigo = _corrigir_extras(extras)
    extras[f"{estacao_alvo}_mp10"] = extras[f"{estacao_alvo}_mp10"].mask(extras[f"{estacao_alvo}_mp10"] <= 0)

    # componentes do vento (direção de onde vem)
    for est in sorted({c.rsplit("_", 1)[0] for c in extras.columns if c.endswith("_vv")}):
        if f"{est}_dv" in extras:
            ang = np.deg2rad(extras[f"{est}_dv"])
            calmo = extras[f"{est}_vv"] == 0
            extras[f"{est}_u"] = (-extras[f"{est}_vv"] * np.sin(ang)).mask(calmo, 0.0)
            extras[f"{est}_v"] = (-extras[f"{est}_vv"] * np.cos(ang)).mask(calmo, 0.0)

    # meteorologia regional: média das anomalias (médias do treino) + média geral
    treino = extras.index <= pd.Timestamp(fim_treino)
    met = pd.DataFrame(index=extras.index)
    for var in VARIAVEIS_MET:
        cols = [c for c in extras.columns if c.endswith(f"_{var}") and extras.loc[treino, c].notna().any()]
        medias = extras.loc[treino, cols].mean()
        met[f"met_{var}"] = (extras[cols] - medias).mean(axis=1) + medias.mean()

    poluentes = extras[[f"{estacao_alvo}_{p}" for p in POLUENTES]].copy()
    poluentes.columns = POLUENTES
    distancias = pd.Series({c: DISTANCIAS_KM[c] for c in vizinhas.columns}, name="km")
    info = {"zeros_no_alvo": zeros, "csv_extras_antigo_corrigido": antigo, "estacao_alvo": estacao_alvo}
    return Dataset(alvo, vizinhas, poluentes, met, distancias, info)


def hash_dados(ds: Dataset) -> str:
    """SHA-256 do conteúdo do :class:`Dataset` (vai para o ``metadata.json``)."""
    h = hashlib.sha256()
    h.update(np.asarray(ds.indice.asi8).tobytes())
    for parte in [ds.alvo.to_frame(), ds.vizinhas, ds.poluentes, ds.met]:
        h.update(np.ascontiguousarray(parte.to_numpy(dtype="float64")).tobytes())
    return "sha256:" + h.hexdigest()
