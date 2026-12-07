# Protocolo

## 1. Dados

Médias horárias do QUALAR (CETESB), baixadas com `scripts/baixar_qualar.py`. A CETESB marca
cada média pelo fim do intervalo; 24:00 vira 00:00 do dia seguinte.

| Série | Estações | Parâmetro QUALAR |
|---|---|---|
| Alvo | Congonhas (73) | MP2,5 (57) |
| Vizinhas | Ibirapuera (83), USP-Ipen (95), Marginal Tietê (270), São Bernardo-Centro (272), Pinheiros (99) | MP2,5 (57) |
| Poluentes do alvo | Congonhas (73) | MP10 (12), NO2 (15), CO (16) |
| Meteorologia | Ibirapuera, Marginal Tietê, Pinheiros, São Bernardo-Centro | temperatura (25), umidade (28), velocidade (24) e direção (23) do vento |

Preparo:

- valores ≤ 0 de MP2,5 e MP10 viram falha;
- direção 777 (calmo) e 888 (variável) não são ângulos, calmo vira vento zero e variável vira ausente;
- o vento vira componentes u = −v·sen(dir) e v = −v·cos(dir);
- cada variável meteorológica vira uma série regional: média das anomalias de cada estação
  (em relação à média dela no treino) mais a média geral;
- CSVs de versões antigas do script, com valores decimais multiplicados por 10, são corrigidos.

## 2. Divisão

Treino até 31/12/2021 e teste a partir de 01/01/2022.

## 3. Gabarito

1. Os tamanhos possíveis são as durações das falhas reais do alvo de até 168 h.
2. Sorteia-se um tamanho e uma posição medida do teste. A lacuna é aceita se todas as horas
   estiverem medidas e se ela ficar separada de qualquer outra falha por pelo menos 1 hora.
3. Repete até apagar 15% das horas medidas do teste (semente 1).
4. Estação parada: para cada lacuna de tamanho t, sorteia-se uma falha real de tamanho t
   em que o MP10 mediu nas 24 h em volta, e copia-se o padrão de falta de MP10, NO2 e CO dela
   (semente 301).

Sem o passo 4, o MP10 estaria presente em 97% das horas do gabarito. Com ele, em 41%
(51% nas falhas reais).

## 4. O que o modelo vê

- `fit(treino, simulador)`: dados até 2021 sem lacunas artificiais, e um simulador que cria
  lacunas no treino com os passos 1 a 4. Hiperparâmetros só podem ser escolhidos aqui.
- `imputar(dados)`: a série inteira com as falhas reais e as lacunas do gabarito, as vizinhas,
  os poluentes (com a estação parada) e a meteorologia, sem os valores escondidos.

O modelo pode usar os valores observados do teste em volta da lacuna.

## 5. Métricas e relatório

- RMSE, MAE, viés e NSE no gabarito, IC 95% do RMSE por bootstrap de lacunas inteiras (1000).
- Diferença de RMSE para a referência (interpolação linear), com bootstrap pareado, no geral e
  só nos picos.
- RMSE e viés por recorte: tamanho (até 3 h, 4 a 24 h, mais de 24 h), concentração (baixa, média, pico),
  vizinhas medindo (até 3, 4, 5), estação do ano e MP10 presente ou não.
- Escala diária: média de 24 h válida com 18 h, RMSE nos dias que, sem imputar, ficariam
  com menos de 18 h (os "dias perdidos"). Nos dias com lacunas, POD, FAR e CSI dos dias com
  média acima de 15 µg/m³ (diretriz de 24 h da OMS, 2021).
