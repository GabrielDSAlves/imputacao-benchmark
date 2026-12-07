import argparse
import getpass
import io
import os
import time
from pathlib import Path

import pandas as pd
import requests

URL_LOGIN = "https://qualar.cetesb.sp.gov.br/qualar/autenticador"
URL_DADOS = "https://qualar.cetesb.sp.gov.br/qualar/exportaDados.do?method=pesquisar"

# códigos das estações no QUALAR
ESTACOES = {
    73: "congonhas",
    83: "ibirapuera",
    95: "usp_ipen",  # Cid. Universitária-USP-Ipen
    270: "marginal_tiete",  # Marginal Tietê-Ponte dos Remédios
    272: "sbc_centro",  # São Bernardo do Campo-Centro
    99: "pinheiros",
}

# códigos dos parâmetros no QUALAR e unidade de cada um
PARAMETROS = {
    57: ("pm25", "µg/m³"),
    12: ("mp10", "µg/m³"),
    15: ("no2", "µg/m³"),
    16: ("co", "ppm"),
    25: ("temp", "°C"),
    28: ("ur", "%"),
    24: ("vv", "m/s"),
    23: ("dv", "graus"),
    29: ("press", "hPa"),
}
METEOROLOGIA = [25, 28, 24, 23]  # temperatura, umidade, velocidade e direção do vento

# o que cada arquivo final contém: estação -> parâmetros
ARQUIVOS = {
    "pm25": {
        "saida": "pm25_estacoes_horario.csv",
        "pedidos": {estacao: [57] for estacao in [73, 83, 95, 270, 272, 99]},
        "nome_coluna": lambda estacao, parametro: ESTACOES[estacao],
    },
    "extras": {
        "saida": "variaveis_extras_horario.csv",
        "pedidos": {
            73: [12, 15, 16],  # Congonhas: MP10, NO2 e CO (não mede meteorologia)
            83: METEOROLOGIA + [29],  # Ibirapuera: meteorologia e pressão
            270: METEOROLOGIA,  # Marginal Tietê
            99: METEOROLOGIA,  # Pinheiros
            272: METEOROLOGIA + [29],  # São Bernardo-Centro: meteorologia e pressão
        },
        "nome_coluna": lambda estacao, parametro: f"{ESTACOES[estacao]}_{PARAMETROS[parametro][0]}",
    },
}

PAUSA_S = 3  # pausa entre pedidos (s)
TENTATIVAS = 5


class Conexao:
    """Sessão autenticada no QUALAR, refeita quando o site derruba a sessão."""

    def __init__(self, usuario, senha):
        self.usuario, self.senha = usuario, senha
        self.entrar()

    def entrar(self):
        self.sessao = requests.Session()
        resposta = self.sessao.post(
            URL_LOGIN, data={"cetesb_login": self.usuario, "cetesb_password": self.senha}, timeout=60
        )
        resposta.raise_for_status()

    def pedir(self, corpo):
        resposta = self.sessao.post(URL_DADOS, data=corpo, timeout=300)
        resposta.raise_for_status()
        return resposta.text


def ler_tabela(html):
    """Lê a tabela de dados da resposta do QUALAR.

    A tabela é encontrada pelo nome das colunas, porque o número de colunas do site muda.
    Devolve um DataFrame (datetime, valor) só com as médias válidas, o atributo
    `linhas_no_site` guarda quantas linhas o site devolveu, válidas ou não."""
    vazio = pd.DataFrame(columns=["datetime", "valor"])
    vazio.attrs["linhas_no_site"] = 0
    try:
        tabelas = pd.read_html(io.StringIO(html), decimal=",", thousands=".", flavor="lxml")
    except (ValueError, ImportError):
        return vazio
    for t in tabelas:
        if isinstance(t.columns, pd.MultiIndex):
            t.columns = [str(c[-1]).strip() for c in t.columns]
        t.columns = [str(c).strip() for c in t.columns]
        if {"Data", "Hora", "Média Horária", "Válido"}.issubset(t.columns):
            tabela = t
            break
    else:
        return vazio

    total = int(tabela["Data"].notna().sum())
    tabela = tabela[tabela["Válido"].astype(str).str.strip() == "Sim"]
    if tabela.empty:
        vazio.attrs["linhas_no_site"] = total
        return vazio

    # 24:00 vira 00:00 do dia seguinte
    hora = tabela["Hora"].astype(str).str.strip()
    vira_dia = hora.str.startswith("24").values
    data = pd.to_datetime(
        tabela["Data"].astype(str).str.strip() + " " + hora.where(~vira_dia, "00:00"),
        format="%d/%m/%Y %H:%M",
        errors="coerce",
    )
    data[vira_dia] += pd.Timedelta(days=1)

    # valores que ficaram como texto: ponto de milhar e vírgula decimal
    bruto = tabela["Média Horária"]
    if pd.api.types.is_numeric_dtype(bruto):
        valor = bruto.astype(float)
    else:
        texto = bruto.astype(str).str.strip()
        valor = pd.to_numeric(
            texto.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce"
        )
    saida = pd.DataFrame({"datetime": data.values, "valor": valor.values}).dropna()
    saida.attrs["linhas_no_site"] = total
    return saida


def baixar_ano(conexao, estacao, parametro, ano):
    """Uma estação, um parâmetro, um ano. Devolve um DataFrame, ou None se não conseguiu baixar."""
    corpo = {
        "irede": "A",
        "dataInicialStr": f"01/01/{ano}",
        "dataFinalStr": f"31/12/{ano}",
        "iTipoDado": "P",
        "estacaoVO.nestcaMonto": estacao,
        "parametroVO.nparmt": parametro,
    }
    for tentativa in range(1, TENTATIVAS + 1):
        try:
            dados = ler_tabela(conexao.pedir(corpo))
            break
        except requests.RequestException as erro:
            espera = 15 * tentativa
            print(
                f"\n    tentativa {tentativa} falhou ({erro.__class__.__name__}); novo login em {espera} s",
                end=" ",
                flush=True,
            )
            time.sleep(espera)
            try:
                conexao.entrar()
            except requests.RequestException:
                pass
    else:
        return None

    if dados.attrs["linhas_no_site"] == 0:
        # resposta vazia: pode ser sessão expirada, faz novo login
        time.sleep(5)
        try:
            conexao.entrar()
            dados = ler_tabela(conexao.pedir(corpo))
        except requests.RequestException:
            pass
    return dados


def baixar(conexao, pedidos, pasta, anos):
    """Baixa cada estação x parâmetro x ano que ainda não está na pasta. Devolve os pedidos que falharam."""
    falhas = []
    for estacao, parametros in pedidos.items():
        for parametro in parametros:
            for ano in anos:
                nome = f"{ESTACOES[estacao]}_{PARAMETROS[parametro][0]}_{ano}"
                arquivo = pasta / f"{nome}.csv"
                vazio_confirmado = arquivo.with_suffix(".vazio").exists()
                if (arquivo.exists() and arquivo.stat().st_size > 30) or vazio_confirmado:
                    continue
                print(f"{ESTACOES[estacao]:15s} {PARAMETROS[parametro][0]:6s} {ano} ...", end=" ", flush=True)
                dados = baixar_ano(conexao, estacao, parametro, ano)
                if dados is None:
                    print("falhou (será tentado de novo na próxima execução)")
                    falhas.append(nome)
                    continue
                dados.to_csv(arquivo, index=False)
                if len(dados) == 0:
                    arquivo.with_suffix(".vazio").touch()  # vazio mesmo depois de novo login
                print(f"{len(dados)} horas válidas de {dados.attrs['linhas_no_site']} linhas")
                time.sleep(PAUSA_S)
    return falhas


def juntar(pedidos, nome_coluna, pasta, anos, saida):
    """Junta os arquivos anuais em uma tabela horária, uma coluna por estação e parâmetro."""
    series = {}
    for estacao, parametros in pedidos.items():
        for parametro in parametros:
            partes = []
            for ano in anos:
                arquivo = pasta / f"{ESTACOES[estacao]}_{PARAMETROS[parametro][0]}_{ano}.csv"
                if arquivo.exists() and arquivo.stat().st_size > 30:
                    partes.append(pd.read_csv(arquivo, parse_dates=["datetime"]).set_index("datetime")["valor"])
            if not partes:
                continue
            serie = pd.concat(partes).sort_index()
            serie = serie[~serie.index.duplicated(keep="first")]
            series[nome_coluna(estacao, parametro)] = serie
    tabela = pd.DataFrame(series).sort_index()
    inicio, fim = pd.Timestamp(f"{anos[0]}-01-01 01:00"), pd.Timestamp(f"{anos[-1] + 1}-01-01 00:00")
    tabela = tabela.reindex(pd.date_range(inicio, min(fim, tabela.index.max()), freq="h"))
    tabela.index.name = "datetime"
    tabela.to_csv(saida)
    return tabela


def main():
    parser = argparse.ArgumentParser(description="Baixa os dados horários do QUALAR usados no projeto.")
    parser.add_argument("--inicio", type=int, default=2011, help="primeiro ano (padrão: 2011)")
    parser.add_argument("--fim", type=int, default=2026, help="último ano (padrão: 2026)")
    parser.add_argument("--somente", choices=list(ARQUIVOS), help="baixa só um dos arquivos")
    parser.add_argument("--pasta-bruta", default="qualar_bruto", help="pasta dos arquivos anuais")
    parser.add_argument("--pasta-saida", default="data", help="pasta dos CSVs finais")
    args = parser.parse_args()

    anos = list(range(args.inicio, args.fim + 1))
    pasta_bruta, pasta_saida = Path(args.pasta_bruta), Path(args.pasta_saida)
    pasta_bruta.mkdir(exist_ok=True)
    pasta_saida.mkdir(exist_ok=True)

    usuario = os.environ.get("QUALAR_USUARIO") or input("Usuário do QUALAR: ")
    senha = os.environ.get("QUALAR_SENHA") or getpass.getpass("Senha do QUALAR: ")
    conexao = Conexao(usuario, senha)

    escolhidos = [args.somente] if args.somente else list(ARQUIVOS)
    falhas = []
    for chave in escolhidos:
        print(f"\n=== {ARQUIVOS[chave]['saida']} ===")
        falhas += baixar(conexao, ARQUIVOS[chave]["pedidos"], pasta_bruta, anos)

    for chave in escolhidos:
        cfg = ARQUIVOS[chave]
        saida = pasta_saida / cfg["saida"]
        tabela = juntar(cfg["pedidos"], cfg["nome_coluna"], pasta_bruta, anos, saida)
        print(f"\n{saida}: {len(tabela)} horas | fração de horas com dado em cada coluna:")
        print(tabela.notna().mean().round(2).to_string())

    if falhas:
        print(f"\nAtenção: {len(falhas)} pedidos falharam ({', '.join(falhas)}). Rode o script de novo.")


if __name__ == "__main__":
    main()
