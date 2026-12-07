# pm25impute-stackpso

Stacking de imputadores com pesos por PSO, como plugin do pm25impute.

1. Lacunas simuladas no treino (5 réplicas de 10%).
2. 37 atributos em quatro grupos (série, vizinhas, MP10/NO2/CO/meteorologia, MP10 nas horas
   vizinhas). Um grupo entra se reduzir o RMSE do RF e do GBM em pelo menos 0,5%.
3. Cinco imputadores: Random Forest, GBM normalizado pelo nível local (prevê y/L com peso L²),
   MLP, LSTM bidirecional e IDW. Hiperparâmetros por Optuna (TPE) com TimeSeriesSplit.
4. Previsões fora da amostra (TimeSeriesSplit, 5 divisões) e pesos com w ≥ 0 e Σw = 1 por PSO
   com softmax, conferidos com o SLSQP.
5. Ajuste do PSO com Optuna (área sob a curva de convergência), opcional.

```bash
uv pip install -e plugins/stackpso
```

```yaml
modelos:
  - name: interpolacao_linear
  - name: idw
  - name: stackpso
```

Padrão: 40, 60, 50 e 10 tentativas (RF, GBM, MLP, LSTM). Com GPU leva cerca de 2 a 3 horas. Pesos,
comparação com o SLSQP, autovalores, seleção de atributos e ajuste do PSO vão para
`diagnosticos.json`.
