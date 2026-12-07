# pm25impute

Benchmark de imputação de MP2,5 horário em estações da CETESB. Define os dados, as lacunas de teste, a interface dos modelos, as métricas e o relatório.

## Pergunta científica

Combinar imputadores com pesos otimizados reduz o erro de imputação de MP2,5 horário em Congonhas em relação ao melhor imputador isolado, inclusive nas lacunas longas e nos picos de concentração?

- Região: São Paulo, estação Congonhas (CETESB 73) e cinco estações vizinhas a até 15 km.
- Período: 2011 a 2026. Treino até 2021 e teste de 2022 em diante.
- Hipótese: as estações vizinhas e o MP10 trazem a informação que falta nas lacunas longas, onde a interpolação falha, e a combinação dos imputadores erra menos que cada um deles.
- Relevância: falhas na série invalidam médias diárias (a CETESB exige 2/3 das horas) e reduzem os dados disponíveis para estudos de saúde e para a verificação dos padrões de qualidade do ar.

## Instalação

```bash
git clone https://github.com/GabrielDSAlves/imputacao-benchmark.git
cd imputacao-benchmark
uv sync --extra eda --extra download
uv pip install -e plugins/stackpso    # só para rodar o método stackpso
```

Sem uv: 
```bash 
pip install -r requirements.txt
```

## Dados

`data/pm25_estacoes_horario.csv` e `data/variaveis_extras_horario.csv`: médias horárias do QUALAR (CETESB), de 2011 a 2026. Estações, variáveis, unidades e limitações em `docs/dados.md`. Para baixar de novo (precisa de cadastro):

```bash
uv run python scripts/baixar_qualar.py --pasta-saida data
```

## Uso

```bash
uv run pm25impute modelos                            # modelos disponíveis
uv run pm25impute rodar configs/benchmark.yaml       # referências
uv run pm25impute rodar configs/benchmark_trabalho.yaml   # referências + stackpso
```

Os resultados vão para `resultados/`.

## Notebooks

- `01_analise_exploratoria.ipynb`: análise dos dados e do protocolo.
- `02_imputacao-benchmark.ipynb`: imputação em Congonhas com o `stackpso`, com os gráficos e análises. Roda localmente ou no Kaggle (com GPU, cerca de 3 horas).

## Protocolo

| Item | Definição |
|---|---|
| Alvo | MP2,5 horário de Congonhas (CETESB 73), µg/m³ |
| Informação auxiliar | MP2,5 de Ibirapuera, USP-Ipen, Marginal Tietê, São Bernardo-Centro e Pinheiros; MP10, NO2 e CO de Congonhas; meteorologia regional |
| Divisão | Treino até 31/12/2021, teste a partir de 01/01/2022 |
| Gabarito | 15% das horas medidas do teste, em lacunas com os tamanhos das falhas reais de até 7 dias |
| Estação parada | Cada lacuna copia a falta de MP10, NO2 e CO de uma falha real do mesmo tamanho |
| Treino | `fit` recebe só o treino e um simulador de lacunas com o mesmo protocolo |
| Referências | Interpolação linear, climatologia (mês e hora) e IDW das vizinhas |
| Métricas | RMSE com IC 95%, MAE, viés e NSE, diferença de RMSE para a referência, geral e nos picos |
| Recortes | RMSE e viés por tamanho da lacuna, concentração, vizinhas medindo, estação do ano e MP10 |
| Escala diária | RMSE da média diária nos dias que seriam perdidos sem imputar; POD, FAR e CSI dos dias acima de 15 µg/m³ |
| Incerteza | Bootstrap de lacunas inteiras, 1000 reamostragens |



## Estrutura

```
configs/              configurações de execução
data/                 CSVs do QUALAR
docs/                 protocolo e criação de plugins
examples/             modelo mínimo de plugin
notebooks/            análise exploratória e imputação
plugins/stackpso/     stacking de RF, GBM, MLP, LSTM e IDW com pesos por PSO
scripts/              download do QUALAR
src/pm25impute/
  data/               leitura dos CSVs e dados sintéticos
  tarefa/             lacunas, estação parada, treino, teste e gabarito
  atributos.py        atributos das lacunas
  modelos/            interface, registro de plugins e referências
  metricas/           métricas, bootstrap, recortes e escala diária
  benchmark/          execução e relatório
  cli.py
tests/
```

## Novos modelos

Um modelo é uma classe com `name`, `fit(treino, simulador)` e `imputar(dados)`, registrada no grupo de plugins `pm25impute.models`. Ver `docs/plugins.md` e `examples/plugin-template`.

## Testes

```bash
uv run pytest
```

## FAIR e reprodutibilidade

| Princípio | Como é atendido |
|---|---|
| Encontrável | Repositório público com README, descrição dos dados (`docs/dados.md`) e do protocolo (`docs/protocolo.md`) |
| Acessível | Dados no repositório e script de download do QUALAR; código sob licença MIT |
| Interoperável | CSV com horário e unidades documentados; configuração em YAML; resultados em CSV, Markdown e JSON; modelos novos entram como plugins |
| Reutilizável | Dependências em `requirements.txt` e `pyproject.toml`; sementes fixas; testes; `metadata.json` com versão do pacote e hashes dos dados e do gabarito |

Para reproduzir os resultados: instalar, rodar `notebooks/02_imputacao-benchmark.ipynb` (ou `pm25impute rodar configs/benchmark_trabalho.yaml`) e conferir os hashes do `metadata.json`. Com a semente 1, o gabarito tem hash `sha256:9b5e98b5beac…`.

## Licença

MIT