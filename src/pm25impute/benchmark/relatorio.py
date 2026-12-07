"""Grava o resultado: tabelas CSV, placar em Markdown, figura e metadados."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from pm25impute.benchmark.executor import Resultado


def _f(x: float, casas: int = 2) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{casas}f}".replace(".", ",")


def placar_markdown(res: Resultado) -> str:
    md = r = res.metadata
    linhas = [
        f"# Placar do pm25impute {r['pm25impute']}",
        "",
        f"Gabarito: {md['horas_gabarito']} horas em {md['lacunas_gabarito']} lacunas. "
        f"Dados `{md['hash_dados'][:19]}…`, gabarito `{md['hash_gabarito'][:19]}…`.",
        "",
        "| Modelo | RMSE | IC 95% | MAE | Viés | NSE | Ganho sobre a referência |",
        "|---|---|---|---|---|---|---|",
    ]
    for nome, x in res.placar.iterrows():
        ganho = x.get("ganho_sobre_referencia_%", np.nan)
        linhas.append(
            f"| {nome} | {_f(x['rmse'])} | {_f(x['rmse_ic_inf'])} a {_f(x['rmse_ic_sup'])} | "
            f"{_f(x['mae'])} | {_f(x['vies'])} | {_f(x['nse'])} | {_f(ganho, 1)}% |"
        )
    if len(res.diferencas):
        linhas += [
            "",
            "## Diferença de RMSE para a referência (negativo = melhor)",
            "",
            "| Modelo | Geral | IC 95% | Só picos | IC 95% |",
            "|---|---|---|---|---|",
        ]
        for nome, x in res.diferencas.iterrows():
            linhas.append(
                f"| {nome} | {_f(x['geral'])} | {_f(x['geral_ic_inf'])} a {_f(x['geral_ic_sup'])} | "
                f"{_f(x['picos'])} | {_f(x['picos_ic_inf'])} a {_f(x['picos_ic_sup'])} |"
            )
    nomes = list(res.placar.index)
    for metrica, titulo in [("rmse", "RMSE"), ("vies", "Viés")]:
        linhas += [
            "",
            f"## {titulo} por recorte",
            "",
            "| Recorte | Grupo | n | " + " | ".join(nomes) + " |",
            "|---|---|---|" + "---|" * len(nomes),
        ]
        for _, x in res.recortes[res.recortes["metrica"] == metrica].iterrows():
            linhas.append(f"| {x['recorte']} | {x['grupo']} | {x['n']} | " + " | ".join(_f(x[n]) for n in nomes) + " |")
    a = res.diaria.attrs
    linhas += [
        "",
        f"## Escala diária ({md['dias_afetados']} dias afetados, {md['dias_perdidos_sem_imputar']} "
        f"perdidos sem imputar, {a.get('dias_acima')} acima de {_f(a.get('limite'), 0)} µg/m³)",
        "",
        "| Modelo | RMSE dias perdidos | RMSE dias afetados | POD | FAR | CSI |",
        "|---|---|---|---|---|---|",
    ]
    for nome, x in res.diaria.loc[nomes].iterrows():
        linhas.append(
            f"| {nome} | {_f(x['rmse_dias_perdidos'])} | {_f(x['rmse_dias_afetados'])} | "
            f"{_f(x['pod'])} | {_f(x['far'])} | {_f(x['csi'])} |"
        )
    return "\n".join(linhas) + "\n"


def figura(res: Resultado, caminho: Path) -> None:
    nomes = list(res.placar.index)
    rec = res.recortes[res.recortes["metrica"] == "rmse"]
    titulos = list(dict.fromkeys(rec["recorte"]))
    fig = Figure(figsize=(16, 8))
    axes = fig.subplots(2, 3)
    ax = axes.flat[0]
    ordem = nomes[::-1]
    ax.barh(ordem, res.placar.loc[ordem, "rmse"], color="#8C9599")
    ax.set_title("RMSE no gabarito (µg/m³)", loc="left")
    for ax, titulo in zip(axes.flat[1:], titulos, strict=False):
        sub = rec[rec["recorte"] == titulo]
        x = np.arange(len(sub))
        w = 0.8 / len(nomes)
        for k, n in enumerate(nomes):
            ax.bar(x + (k - (len(nomes) - 1) / 2) * w, sub[n], w, label=n)
        ax.set_xticks(x, [f"{g}\n(n={c})" for g, c in zip(sub["grupo"], sub["n"], strict=True)])
        ax.set_title(titulo, loc="left")
    axes.flat[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)


def gravar(res: Resultado, pasta: str | Path) -> Path:
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    res.gabarito.to_csv(pasta / "previsoes.csv", index_label="datetime")
    res.placar.to_csv(pasta / "placar.csv", index_label="modelo")
    res.recortes.to_csv(pasta / "recortes.csv", index=False)
    res.diferencas.to_csv(pasta / "diferencas.csv", index_label="modelo")
    res.diaria.to_csv(pasta / "diaria.csv", index_label="modelo")
    (pasta / "placar.md").write_text(placar_markdown(res), encoding="utf-8")
    (pasta / "metadata.json").write_text(
        json.dumps(res.metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    if res.diagnosticos:
        (pasta / "diagnosticos.json").write_text(
            json.dumps(res.diagnosticos, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
    figura(res, pasta / "placar.png")
    return pasta
