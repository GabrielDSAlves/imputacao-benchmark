"""Lacunas artificiais com o formato das falhas reais."""

from __future__ import annotations

import numpy as np
import pandas as pd


def tamanhos_das_falhas(serie: pd.Series) -> np.ndarray:
    """Duração (em passos) de cada sequência de ``NaN`` da série."""
    falta = serie.isna().to_numpy().astype(int)
    d = np.diff(np.r_[0, falta, 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def trechos(mascara: pd.Series | np.ndarray) -> list[tuple[int, int]]:
    """Posições ``[início, fim)`` de cada trecho ``True``."""
    m = np.asarray(mascara, dtype=int)
    d = np.diff(np.r_[0, m, 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def criar_lacunas(
    y: pd.Series,
    frac: float,
    tamanhos: np.ndarray,
    seed: int,
    periodo: np.ndarray | None = None,
    max_tentativas: int = 500_000,
) -> tuple[pd.Series, pd.Series]:
    """Apaga ``frac`` das horas medidas de ``y`` (dentro de ``periodo``) em trechos com tamanhos de ``tamanhos``.

    Cada lacuna fica separada de outras falhas por pelo menos uma observação. Devolve ``y`` com as
    lacunas e a máscara das posições apagadas.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    permitido = np.ones(n, bool) if periodo is None else np.asarray(periodo, bool)
    candidatos = np.flatnonzero(permitido & y.notna().to_numpy())
    ocupado = np.r_[True, y.isna().to_numpy(), True]  # posição i da série = índice i+1
    mascara = np.zeros(n, dtype=bool)
    alvo, feitos, tentativas = int(len(candidatos) * frac), 0, 0
    while feitos < alvo and tentativas < max_tentativas:
        tentativas += 1
        tamanho = int(rng.choice(tamanhos))
        i = int(rng.choice(candidatos))
        if i + tamanho > n or not permitido[i : i + tamanho].all() or ocupado[i : i + tamanho + 2].any():
            continue
        ocupado[i + 1 : i + tamanho + 1] = True
        mascara[i : i + tamanho] = True
        feitos += tamanho
    m = pd.Series(mascara, index=y.index)
    y_lacunas = y.copy()
    y_lacunas[mascara] = np.nan
    return y_lacunas, m


class EstacaoParada:
    """Copia, para cada lacuna artificial, a falta de MP10, NO2 e CO de uma falha real do mesmo tamanho.

    Só entram no sorteio falhas em que o MP10 mediu nas ``janela`` horas antes ou depois.
    """

    def __init__(self, alvo: pd.Series, poluentes: pd.DataFrame, janela: int = 24) -> None:
        self.poluentes = poluentes
        self.falta = poluentes.isna().to_numpy()
        mp10_ok = poluentes["mp10"].notna().to_numpy()
        falha = alvo.isna().to_numpy().astype(int)
        d = np.diff(np.r_[0, falha, 0])
        inicios, fins = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        acum = np.r_[0, np.cumsum(mp10_ok)]
        em_volta = (
            acum[inicios]
            - acum[np.clip(inicios - janela, 0, None)]
            + acum[np.clip(fins + janela, None, len(mp10_ok))]
            - acum[fins]
        ) > 0
        self.inicios_por_tamanho: dict[int, np.ndarray] = (
            pd.Series(inicios[em_volta]).groupby((fins - inicios)[em_volta]).apply(np.array).to_dict()
        )

    def aplicar(self, mascara: pd.Series, seed: int) -> pd.DataFrame:
        """``poluentes`` com o padrão de falta de uma falha real copiado em cada lacuna."""
        rng = np.random.default_rng(seed)
        m = mascara.reindex(self.poluentes.index, fill_value=False).to_numpy().astype(int)
        d = np.diff(np.r_[0, m, 0])
        apagar = np.zeros_like(self.falta)
        for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
            if (j - i) in self.inicios_por_tamanho:
                r = rng.choice(self.inicios_por_tamanho[j - i])
                apagar[i:j] = self.falta[r : r + (j - i)]
        return self.poluentes.mask(apagar)
