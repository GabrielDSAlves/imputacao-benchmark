"""Descoberta de modelos por entry points (plugins)."""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import entry_points
from typing import Any

from pm25impute.modelos.base import Imputador

GRUPO = "pm25impute.models"


def disponiveis() -> list[str]:
    """Nomes de todos os modelos instalados (do pm25impute e de plugins)."""
    return sorted(ep.name for ep in entry_points(group=GRUPO))


def carregar_modelo(nome: str, **kwargs: Any) -> Imputador:
    """Instancia um modelo pelo nome registrado em ``pm25impute.models``.

    Também aceita ``"modulo:Classe"`` para modelos que não foram instalados.
    """
    eps = entry_points(group=GRUPO)
    if nome in eps.names:
        modelo = eps[nome].load()(**kwargs)
    elif ":" in nome:
        modulo, classe = nome.split(":", 1)
        modelo = getattr(import_module(modulo), classe)(**kwargs)
    else:
        raise KeyError(f"modelo desconhecido {nome!r}; instalados: {disponiveis()}")
    if not isinstance(modelo, Imputador):
        raise TypeError(f"{nome}: não implementa o protocolo Imputador")
    return modelo
