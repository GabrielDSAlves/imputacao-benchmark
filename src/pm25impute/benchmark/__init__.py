"""Execução e relatório."""

from pm25impute.benchmark.config import BenchmarkConfig, carregar_config
from pm25impute.benchmark.executor import Resultado, avaliar, rodar_benchmark, rodar_modelo
from pm25impute.benchmark.relatorio import gravar, placar_markdown

__all__ = [
    "BenchmarkConfig",
    "Resultado",
    "avaliar",
    "carregar_config",
    "gravar",
    "placar_markdown",
    "rodar_benchmark",
    "rodar_modelo",
]
