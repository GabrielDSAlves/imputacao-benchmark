"""Linha de comando: ``pm25impute modelos`` e ``pm25impute rodar config.yaml``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from pm25impute.benchmark import carregar_config, gravar, rodar_benchmark
from pm25impute.modelos import disponiveis


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pm25impute", description="Benchmark de imputação de MP2,5 horário")
    sub = p.add_subparsers(dest="comando", required=True)
    sub.add_parser("modelos", help="lista os modelos instalados")
    r = sub.add_parser("rodar", help="executa uma configuração")
    r.add_argument("config")
    r.add_argument("--saida", help="pasta de saída (sobrescreve a do arquivo)")
    a = p.parse_args(argv)
    if a.comando == "modelos":
        print("\n".join(disponiveis()))
        return 0
    cfg = carregar_config(a.config)
    res = rodar_benchmark(cfg)
    pasta = gravar(res, a.saida or cfg.saida)
    print(res.placar.round(3).to_string())
    print(f"\nResultados em {pasta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
