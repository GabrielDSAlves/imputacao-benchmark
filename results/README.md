# Resultados

Execução de `notebooks/02_imputacao-benchmark.ipynb` no Kaggle (GPU Tesla T4), pm25impute 0.3.0, semente 1.


| Arquivo | Conteúdo |
|---|---|
| `placar.md` | Relatório do benchmark |
| `placar.csv` | RMSE com IC 95%, MAE, viés, NSE e ganho sobre a interpolação linear |
| `recortes.csv` | RMSE e viés por recorte |
| `diferencas.csv` | Diferença de RMSE para a interpolação linear, geral e nos picos, com IC 95% |
| `diaria.csv` | Escala diária: RMSE e acerto dos dias acima de 15 µg/m³ |
| `placar.png` | RMSE geral e por recorte |
| `metadata.json` | Configuração, tamanho do gabarito, hashes e tempo de execução |
| `diagnosticos.json` | Pesos, comparação com o SLSQP, autovalores, seleção de atributos, hiperparâmetros e ajuste do PSO |
