# Placar do pm25impute 0.3.0

Gabarito: 5859 horas em 1936 lacunas. Dados `sha256:103ccfbb3a96…`, gabarito `sha256:f93461f84f51…`.

| Modelo | RMSE | IC 95% | MAE | Viés | NSE | Ganho sobre a referência |
|---|---|---|---|---|---|---|
| stackpso | 5,49 | 5,00 a 6,01 | 3,92 | -0,01 | 0,79 | 37,3% |
| stackpso/MLP | 5,65 | 5,20 a 6,13 | 4,08 | -0,27 | 0,77 | 35,5% |
| stackpso/GBM | 5,66 | 5,12 a 6,22 | 4,00 | 0,12 | 0,77 | 35,4% |
| stackpso/RF | 5,68 | 5,17 a 6,18 | 4,05 | 0,11 | 0,77 | 35,2% |
| stackpso/LSTM | 5,80 | 5,37 a 6,25 | 4,20 | -0,21 | 0,76 | 33,8% |
| stackpso/IDW | 7,56 | 7,06 a 8,15 | 5,33 | 0,08 | 0,59 | 13,6% |
| interpolacao_linear | 8,76 | 7,81 a 9,65 | 6,07 | -0,30 | 0,46 | 0,0% |

## Diferença de RMSE para a referência (negativo = melhor)

| Modelo | Geral | IC 95% | Só picos | IC 95% |
|---|---|---|---|---|
| stackpso | -3,26 | -3,91 a -2,63 | -6,75 | -9,79 a -3,50 |
| stackpso/RF | -3,08 | -3,71 a -2,45 | -6,28 | -9,58 a -2,81 |
| stackpso/GBM | -3,10 | -3,72 a -2,49 | -6,32 | -9,39 a -3,12 |
| stackpso/MLP | -3,11 | -3,73 a -2,47 | -6,71 | -9,78 a -3,35 |
| stackpso/LSTM | -2,96 | -3,63 a -2,26 | -5,88 | -8,89 a -2,42 |
| stackpso/IDW | -1,19 | -1,90 a -0,51 | -4,25 | -7,71 a -0,35 |

## RMSE por recorte

| Recorte | Grupo | n | stackpso | stackpso/MLP | stackpso/GBM | stackpso/RF | stackpso/LSTM | stackpso/IDW | interpolacao_linear |
|---|---|---|---|---|---|---|---|---|---|
| Tamanho da lacuna | até 3 h | 2362 | 4,83 | 4,87 | 4,96 | 5,07 | 5,18 | 7,59 | 6,11 |
| Tamanho da lacuna | 4 a 24 h | 2088 | 5,22 | 5,43 | 5,35 | 5,41 | 5,67 | 6,96 | 8,05 |
| Tamanho da lacuna | mais de 24 h | 1409 | 6,77 | 7,02 | 7,04 | 6,90 | 6,87 | 8,33 | 12,65 |
| Concentração de MP2,5 | baixa | 3611 | 4,18 | 4,18 | 4,32 | 4,34 | 4,35 | 6,07 | 6,74 |
| Concentração de MP2,5 | média | 1957 | 5,82 | 6,24 | 5,97 | 5,97 | 6,17 | 8,28 | 9,45 |
| Concentração de MP2,5 | pico | 291 | 12,76 | 12,80 | 13,19 | 13,23 | 13,63 | 15,26 | 19,51 |
| Vizinhas medindo | até 3 | 967 | 4,84 | 5,07 | 4,91 | 5,03 | 5,11 | 7,53 | 7,06 |
| Vizinhas medindo | 4 | 1932 | 5,75 | 5,90 | 5,87 | 5,80 | 6,20 | 7,78 | 8,85 |
| Vizinhas medindo | 5 | 2960 | 5,52 | 5,67 | 5,74 | 5,79 | 5,74 | 7,42 | 9,18 |
| Estação do ano | verão | 1251 | 4,96 | 5,00 | 5,10 | 5,07 | 5,20 | 6,68 | 7,27 |
| Estação do ano | outono | 1416 | 4,87 | 5,09 | 5,00 | 5,04 | 5,00 | 6,93 | 7,23 |
| Estação do ano | inverno | 1820 | 6,72 | 6,86 | 6,95 | 6,91 | 6,99 | 8,83 | 11,11 |
| Estação do ano | primavera | 1372 | 4,70 | 4,94 | 4,83 | 4,96 | 5,33 | 7,11 | 7,84 |
| MP10 na hora da lacuna | com MP10 | 2405 | 4,61 | 4,70 | 4,79 | 4,94 | 4,87 | 7,46 | 7,23 |
| MP10 na hora da lacuna | sem MP10 | 3454 | 6,03 | 6,23 | 6,19 | 6,13 | 6,36 | 7,63 | 9,68 |

## Viés por recorte

| Recorte | Grupo | n | stackpso | stackpso/MLP | stackpso/GBM | stackpso/RF | stackpso/LSTM | stackpso/IDW | interpolacao_linear |
|---|---|---|---|---|---|---|---|---|---|
| Tamanho da lacuna | até 3 h | 2362 | 0,12 | -0,09 | 0,23 | 0,17 | 0,01 | -0,05 | 0,06 |
| Tamanho da lacuna | 4 a 24 h | 2088 | -0,08 | -0,48 | 0,06 | -0,05 | -0,23 | 0,02 | -0,49 |
| Tamanho da lacuna | mais de 24 h | 1409 | -0,13 | -0,27 | 0,04 | 0,22 | -0,57 | 0,39 | -0,63 |
| Concentração de MP2,5 | baixa | 3611 | 1,68 | 1,47 | 1,70 | 1,89 | 1,83 | 1,18 | 2,19 |
| Concentração de MP2,5 | média | 1957 | -1,98 | -2,41 | -1,67 | -2,04 | -2,64 | -1,27 | -3,16 |
| Concentração de MP2,5 | pico | 291 | -7,74 | -7,55 | -7,45 | -7,60 | -9,21 | -4,47 | -11,98 |
| Vizinhas medindo | até 3 | 967 | 0,26 | -0,09 | 0,32 | 0,54 | 0,36 | 0,04 | 0,29 |
| Vizinhas medindo | 4 | 1932 | -0,11 | -0,42 | 0,04 | -0,06 | -0,26 | -0,21 | -0,10 |
| Vizinhas medindo | 5 | 2960 | -0,04 | -0,23 | 0,11 | 0,07 | -0,37 | 0,28 | -0,62 |
| Estação do ano | verão | 1251 | 0,00 | -0,16 | -0,07 | -0,11 | 0,33 | -0,36 | -0,27 |
| Estação do ano | outono | 1416 | 0,13 | -0,48 | 0,13 | 0,02 | 0,44 | 0,14 | -0,43 |
| Estação do ano | inverno | 1820 | -0,22 | -0,38 | 0,02 | 0,10 | -0,79 | 0,22 | -1,39 |
| Estação do ano | primavera | 1372 | 0,10 | -0,01 | 0,42 | 0,39 | -0,62 | 0,22 | 1,26 |
| MP10 na hora da lacuna | com MP10 | 2405 | 0,05 | -0,23 | 0,10 | 0,07 | 0,12 | -0,12 | -0,22 |
| MP10 na hora da lacuna | sem MP10 | 3454 | -0,06 | -0,30 | 0,14 | 0,13 | -0,45 | 0,22 | -0,36 |

## Escala diária (1272 dias afetados, 261 perdidos sem imputar, 593 acima de 15 µg/m³)

| Modelo | RMSE dias perdidos | RMSE dias afetados | POD | FAR | CSI |
|---|---|---|---|---|---|
| stackpso | 1,52 | 0,76 | 0,98 | 0,02 | 0,96 |
| stackpso/MLP | 1,67 | 0,83 | 0,97 | 0,02 | 0,96 |
| stackpso/GBM | 1,64 | 0,81 | 0,98 | 0,03 | 0,96 |
| stackpso/RF | 1,63 | 0,81 | 0,98 | 0,03 | 0,95 |
| stackpso/LSTM | 1,62 | 0,81 | 0,98 | 0,03 | 0,95 |
| stackpso/IDW | 2,19 | 1,11 | 0,98 | 0,03 | 0,95 |
| interpolacao_linear | 4,26 | 1,99 | 0,96 | 0,04 | 0,92 |
