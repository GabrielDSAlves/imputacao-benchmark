"""Configuração de uma execução (arquivo YAML)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class DadosConfig(BaseModel):
    fonte: Literal["local", "sintetico"] = "local"
    pasta: str = "data"
    estacao_alvo: str = "congonhas"


class TarefaConfig(BaseModel):
    inicio_teste: str = "2022-01-01"
    frac_gabarito: float = Field(0.15, gt=0, lt=1)
    tamanho_max: int = Field(168, gt=0)
    seed: int = 1


class ModeloConfig(BaseModel):
    name: str
    kwargs: dict[str, Any] = Field(default_factory=dict)


class BenchmarkConfig(BaseModel):
    dados: DadosConfig = Field(default_factory=DadosConfig)
    tarefa: TarefaConfig = Field(default_factory=TarefaConfig)
    modelos: list[ModeloConfig]
    referencia: str = "interpolacao_linear"
    n_boot: int = 1000
    seed_boot: int = 1
    min_horas_dia: int = 18
    limite_diario: float = 15.0
    saida: str = "resultados"


def carregar_config(caminho: str | Path) -> BenchmarkConfig:
    with open(caminho, encoding="utf-8") as f:
        return BenchmarkConfig.model_validate(yaml.safe_load(f))
