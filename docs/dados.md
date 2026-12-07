# Dados

## Fonte

QUALAR, sistema de informações de qualidade do ar da CETESB (https://qualar.cetesb.sp.gov.br). Acesso gratuito com cadastro. Os arquivos foram baixados em novembro de 2026 com `scripts/baixar_qualar.py`.

Só entram as médias horárias marcadas como válidas pela CETESB. A CETESB marca cada média pelo fim da hora (01:00 a 24:00), no arquivo, 24:00 vira 00:00 do dia seguinte.

## Estações

| Estação | Código CETESB | Coluna | Distância de Congonhas (km) | Uso |
|---|---|---|---|---|
| Congonhas | 73 | `congonhas` | 0 | alvo; MP10, NO2 e CO |
| Ibirapuera | 83 | `ibirapuera` | 2,7 | MP2,5 vizinho; meteorologia e pressão |
| Pinheiros | 99 | `pinheiros` | 7,3 | MP2,5 vizinho; meteorologia |
| Cid. Universitária-USP-Ipen | 95 | `usp_ipen` | 9,4 | MP2,5 vizinho |
| Marginal Tietê-Ponte dos Remédios | 270 | `marginal_tiete` | 13,6 | MP2,5 vizinho; meteorologia |
| São Bernardo do Campo-Centro | 272 | `sbc_centro` | 15,1 | MP2,5 vizinho; meteorologia e pressão |

## Arquivos

| Arquivo | Tamanho | Linhas | Período |
|---|---|---|---|
| `data/pm25_estacoes_horario.csv` | 5,7 MB | 138.216 | 01/01/2011 a 07/10/2026 |
| `data/variaveis_extras_horario.csv` | 14 MB | 139.305 | 01/01/2011 a 22/11/2026 |

Resolução temporal: 1 hora. Os dois arquivos têm a coluna `datetime` (horário local, fim da hora medida) e uma coluna por variável. Célula vazia = sem medição válida.

`pm25_estacoes_horario.csv`: MP2,5 (µg/m³, parâmetro 57) das seis estações, uma coluna por estação.

`variaveis_extras_horario.csv`: colunas `<estacao>_<variavel>`.

| Variável | Parâmetro QUALAR | Unidade | Estações |
|---|---|---|---|
| `mp10` | 12 | µg/m³ | Congonhas |
| `no2` | 15 | µg/m³ | Congonhas |
| `co` | 16 | ppm | Congonhas |
| `temp` | 25 | °C | Ibirapuera, Marginal Tietê, Pinheiros, S. Bernardo |
| `ur` | 28 | % | idem |
| `vv` | 24 | m/s | idem |
| `dv` | 23 | graus (de onde o vento vem) | idem |
| `press` | 29 | hPa | Ibirapuera, S. Bernardo |

## Cobertura do MP2,5

| Estação | Início da medição | Horas com dado |
|---|---|---|
| Congonhas | 01/2011 | 93% |
| USP-Ipen | 08/2011 | 85% |
| Marginal Tietê | 09/2012 | 82% |
| S. Bernardo-Centro | 08/2014 | 72% |
| Ibirapuera | 04/2014 | 70% |
| Pinheiros | 01/2012 | 60% |

A meteorologia de Ibirapuera cobre só cerca de 10% das horas. Por isso o benchmark usa uma série regional, média das quatro estações.

## Limitações e tratamento

- Valores ≤ 0 de MP2,5 e MP10 são tratados como falha.
- A direção do vento usa os códigos 777 (calmo) e 888 (variável). O pacote os retira antes de calcular as componentes do vento.
- O `variaveis_extras_horario.csv` deste repositório veio de uma versão antiga do script, que multiplicava por 10 os valores com casa decimal (temperatura, vento, pressão e CO). O pacote detecta isso pela mediana da temperatura e divide por 10.
- A pressão é baixada, mas não é usada nos modelos.
- Precipitação não faz parte dos dados.

A leitura e o tratamento estão em `src/pm25impute/data/dataset.py`. O `metadata.json` de cada execução guarda o hash SHA-256 dos dados lidos.
