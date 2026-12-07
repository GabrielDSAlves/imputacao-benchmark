"""Atributos dos pontos a imputar, calculados com os valores observados da série com lacunas."""

from __future__ import annotations

import numpy as np
import pandas as pd

PASSOS_24H = 24
JANELA_RAZAO = 24
MIN_PARES_RAZAO = 3


def chave_calendario(indice: pd.DatetimeIndex) -> pd.MultiIndex:
    """Chave (mês, hora) de cada instante."""
    return pd.MultiIndex.from_arrays([indice.month, indice.hour])


def por_calendario(serie: pd.Series):  # type: ignore[no-untyped-def]
    """Agrupa uma série por (mês, hora)."""
    return serie.groupby([serie.index.month, serie.index.hour])


def climatologia_em(serie: pd.Series, indice: pd.DatetimeIndex) -> np.ndarray:
    """Média por (mês, hora) dos valores observados de ``serie``, em cada instante de ``indice``."""
    return por_calendario(serie).mean().reindex(chave_calendario(indice)).to_numpy()


def atributos_base(serie: pd.Series, posicoes: pd.Series) -> pd.DataFrame:
    """Atributos da própria série nas ``posicoes``.

    ``ant1..3`` e ``pos1..3``, distâncias até eles, interpolação linear, valores 24 h antes e
    depois, climatologia de (mês, hora) e hora e dia do ano em seno e cosseno. Onde falta valor,
    usa a climatologia.
    """
    v = serie.to_numpy(dtype="float64")
    n = len(v)
    pos_obs = np.flatnonzero(~np.isnan(v))
    val_obs = v[pos_obs]
    p = np.flatnonzero(posicoes.to_numpy())
    clim_p = climatologia_em(serie, pd.DatetimeIndex(serie.index))[p]
    i_ant = np.searchsorted(pos_obs, p) - 1
    i_pos = np.searchsorted(pos_obs, p, side="right")

    f: dict[str, np.ndarray] = {}
    for k in (1, 2, 3):
        a, b = i_ant - (k - 1), i_pos + (k - 1)
        f[f"ant{k}"] = np.where(a >= 0, val_obs[np.clip(a, 0, len(val_obs) - 1)], clim_p)
        f[f"pos{k}"] = np.where(b < len(val_obs), val_obs[np.clip(b, 0, len(val_obs) - 1)], clim_p)
    dist_ant = np.where(i_ant >= 0, p - pos_obs[np.clip(i_ant, 0, len(pos_obs) - 1)], PASSOS_24H).astype(float)
    dist_pos = np.where(i_pos < len(pos_obs), pos_obs[np.clip(i_pos, 0, len(pos_obs) - 1)] - p, PASSOS_24H).astype(
        float
    )
    f["dist_ant"], f["dist_pos"] = dist_ant, dist_pos
    f["interp"] = f["ant1"] + (f["pos1"] - f["ant1"]) * dist_ant / (dist_ant + dist_pos)

    ffill, bfill = serie.ffill().to_numpy(), serie.bfill().to_numpy()
    dia_ant = np.where(p - PASSOS_24H >= 0, ffill[np.clip(p - PASSOS_24H, 0, n - 1)], np.nan)
    dia_pos = np.where(p + PASSOS_24H < n, bfill[np.clip(p + PASSOS_24H, 0, n - 1)], np.nan)
    f["dia_ant"] = np.where(np.isnan(dia_ant), clim_p, dia_ant)
    f["dia_pos"] = np.where(np.isnan(dia_pos), clim_p, dia_pos)
    f["clim"] = clim_p

    idx = pd.DatetimeIndex(serie.index[p])
    f["hora_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    f["hora_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    f["diaano_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    f["diaano_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    return pd.DataFrame(f, index=idx)


def bordas_da_lacuna(serie: pd.Series, posicoes: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Para cada ponto: posição na série, primeiro e último instante sem dado da sua lacuna."""
    v = serie.to_numpy(dtype="float64")
    n = len(v)
    p = np.flatnonzero(posicoes.to_numpy())
    obs = np.flatnonzero(~np.isnan(v))
    i_ant = np.searchsorted(obs, p) - 1
    i_pos = np.searchsorted(obs, p, side="right")
    inicio = np.where(i_ant >= 0, obs[np.clip(i_ant, 0, None)] + 1, 0)
    fim = np.where(i_pos < len(obs), obs[np.clip(i_pos, None, len(obs) - 1)] - 1, n - 1)
    return p, inicio, fim


def razao_local(
    serie: pd.Series,
    posicoes: pd.Series,
    fonte: pd.Series,
    razao_padrao: float,
    limites: tuple[float, float],
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Razão alvo/fonte nas ``JANELA_RAZAO`` horas antes e depois de cada lacuna, limitada a ``limites``.

    Com menos de ``MIN_PARES_RAZAO`` horas em que os dois mediram, usa ``razao_padrao``.
    """
    v = serie.to_numpy(dtype="float64")
    n = len(v)
    p, inicio, fim = bordas_da_lacuna(serie, posicoes)
    janelas = [(inicio - JANELA_RAZAO, inicio), (fim + 1, fim + 1 + JANELA_RAZAO)]
    w = fonte.reindex(serie.index).to_numpy(dtype="float64")
    ambos = ~np.isnan(v) & ~np.isnan(w)
    acum = {
        k: np.r_[0, np.cumsum(a)]
        for k, a in {"c": np.where(ambos, v, 0), "w": np.where(ambos, w, 0), "n": ambos}.items()
    }

    def soma(k: str) -> np.ndarray:
        return sum(acum[k][np.clip(b, 0, n)] - acum[k][np.clip(a, 0, n)] for a, b in janelas)  # type: ignore[return-value]

    s_c, s_w, pares = soma("c"), soma("w"), soma("n")
    razao = np.where((pares >= MIN_PARES_RAZAO) & (s_w > 0), s_c / np.maximum(s_w, 1e-9), razao_padrao)
    return np.clip(razao, *limites), (p, inicio, fim)


def razoes_medias(alvo: pd.Series, outras: pd.DataFrame) -> pd.Series:
    """Razão média alvo/coluna nas horas em que os dois mediram."""
    out = {}
    for c in outras.columns:
        ambos = alvo.notna() & outras[c].notna()
        out[c] = alvo[ambos].mean() / outras.loc[ambos, c].mean()
    return pd.Series(out)


def vizinhas_ajustadas(
    serie: pd.Series, posicoes: pd.Series, vizinhas: pd.DataFrame, razoes_treino: pd.Series
) -> pd.DataFrame:
    """Valor de cada vizinha multiplicado pela razão local, limitada a [0,25; 4]. ``NaN`` se não mediu."""
    p = np.flatnonzero(posicoes.to_numpy())
    viz = vizinhas.reindex(serie.index)
    out = {}
    for c in vizinhas.columns:
        razao, _ = razao_local(serie, posicoes, viz[c], float(razoes_treino[c]), (0.25, 4.0))
        out[f"viz_{c}"] = viz[c].to_numpy(dtype="float64")[p] * razao
    return pd.DataFrame(out, index=serie.index[p])


def idw(ajustados: pd.DataFrame, distancias: pd.Series, reserva: np.ndarray) -> np.ndarray:
    """Média das vizinhas ajustadas que mediram, com peso 1/d². Sem nenhuma, usa ``reserva``."""
    nomes = [c.removeprefix("viz_") for c in ajustados.columns]
    peso = 1 / distancias.reindex(nomes).to_numpy(dtype="float64") ** 2
    valores = ajustados.to_numpy(dtype="float64")
    pesos = np.where(np.isnan(valores), 0.0, peso)
    soma = pesos.sum(axis=1)
    media = np.nansum(np.nan_to_num(valores) * pesos, axis=1) / np.where(soma > 0, soma, 1)
    return np.where(soma > 0, media, reserva)
