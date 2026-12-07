"""MLP e LSTM bidirecional em PyTorch."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLPImputador(nn.Module):
    """Camadas densas + ReLU + dropout."""

    def __init__(self, n_entradas: int, camadas_ocultas: tuple[int, ...] = (64, 64), dropout: float = 0.0) -> None:
        super().__init__()
        modulos: list[nn.Module] = []
        dim = n_entradas
        for n in camadas_ocultas:
            modulos += [nn.Linear(dim, n), nn.ReLU(), nn.Dropout(dropout)]
            dim = n
        modulos.append(nn.Linear(dim, 1))
        self.rede = nn.Sequential(*modulos)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x).squeeze(-1)


def treinar_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    camadas_ocultas: tuple[int, ...] = (64, 64),
    dropout: float = 0.0,
    epocas: int = 300,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 1,
    paciencia: int = 100,
) -> tuple[MLPImputador, dict[str, list[float]]]:
    """Lote inteiro, Adam, MSE. Com validação, para cedo e devolve os pesos da melhor época."""
    torch.manual_seed(seed)
    modelo = MLPImputador(X_tr.shape[1], camadas_ocultas, dropout).to(DISPOSITIVO)
    otim = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    perda_fn = nn.MSELoss()
    Xt = torch.tensor(X_tr, dtype=torch.float32, device=DISPOSITIVO)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=DISPOSITIVO)
    tem_val = X_val is not None
    if tem_val:
        Xv = torch.tensor(X_val, dtype=torch.float32, device=DISPOSITIVO)
        yv = torch.tensor(y_val, dtype=torch.float32, device=DISPOSITIVO)
    hist: dict[str, list[float]] = {"treino": [], "val": []}
    melhor, melhor_estado, sem_melhora = np.inf, None, 0
    for _ in range(epocas):
        modelo.train()
        otim.zero_grad()
        perda = perda_fn(modelo(Xt), yt)
        perda.backward()
        otim.step()
        hist["treino"].append(perda.item())
        if tem_val:
            modelo.eval()
            with torch.no_grad():
                pv = perda_fn(modelo(Xv), yv).item()
            hist["val"].append(pv)
            if pv < melhor - 1e-6:
                melhor, sem_melhora = pv, 0
                melhor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
            else:
                sem_melhora += 1
                if sem_melhora >= paciencia:
                    break
    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    return modelo, hist


def prever_mlp(modelo: MLPImputador, X: np.ndarray) -> np.ndarray:
    modelo.eval()
    with torch.no_grad():
        return modelo(torch.tensor(X, dtype=torch.float32, device=DISPOSITIVO)).cpu().numpy()


class LSTMImputador(nn.Module):
    """LSTM bidirecional com saída no passo central."""

    def __init__(self, n_canais: int, oculto: int = 64, camadas: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            n_canais,
            oculto,
            num_layers=camadas,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if camadas > 1 else 0.0,
        )
        self.saida = nn.Sequential(nn.Linear(2 * oculto, oculto), nn.ReLU(), nn.Dropout(dropout), nn.Linear(oculto, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x)
        return self.saida(h[:, x.shape[1] // 2, :]).squeeze(-1)


def treinar_lstm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    oculto: int = 64,
    camadas: int = 1,
    dropout: float = 0.0,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    epocas: int = 40,
    paciencia: int = 5,
    lote: int = 256,
    seed: int = 1,
) -> tuple[LSTMImputador, dict[str, list[float]]]:
    """Mini-lotes, Adam, parada antecipada; devolve os pesos da melhor época."""
    torch.manual_seed(seed)
    gerador = torch.Generator().manual_seed(seed)
    modelo = LSTMImputador(X_tr.shape[2], oculto, camadas, dropout).to(DISPOSITIVO)
    otim = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=weight_decay)
    Xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
    Xv, yv = torch.tensor(X_val, device=DISPOSITIVO), torch.tensor(y_val, device=DISPOSITIVO)
    hist: dict[str, list[float]] = {"val": []}
    melhor, melhor_estado, sem_melhora = np.inf, None, 0
    for _ in range(epocas):
        modelo.train()
        for idx in torch.randperm(len(Xt), generator=gerador).split(lote):
            otim.zero_grad()
            perda = ((modelo(Xt[idx].to(DISPOSITIVO)) - yt[idx].to(DISPOSITIVO)) ** 2).mean()
            perda.backward()
            otim.step()
        modelo.eval()
        with torch.no_grad():
            pv = ((modelo(Xv) - yv) ** 2).mean().item()
        hist["val"].append(pv)
        if pv < melhor - 1e-6:
            melhor, sem_melhora = pv, 0
            melhor_estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                break
    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    return modelo, hist


def prever_lstm(modelo: LSTMImputador, X: np.ndarray) -> np.ndarray:
    modelo.eval()
    saidas = []
    with torch.no_grad():
        for parte in torch.tensor(X).split(4096):
            saidas.append(modelo(parte.to(DISPOSITIVO)).cpu().numpy())
    return np.concatenate(saidas)
