# Plugins

## Interface

```python
class Imputador(Protocol):
    name: str

    def fit(self, treino: DadosImputacao, simulador: Simulador) -> None: ...
    def imputar(self, dados: DadosImputacao) -> np.ndarray: ...
```

`DadosImputacao` tem `alvo`, `vizinhas`, `poluentes`, `met`, `distancias` e `mascara`
(posições a imputar). `imputar` devolve um valor por posição de `mascara`, em ordem de
tempo, sem `NaN`.

Lacunas simuladas no treino:

```python
sim = simulador.simular(treino, frac=0.10, seed=101, seed_parada=201)
# valores verdadeiros: treino.alvo[sim.mascara]
```

`pm25impute.atributos` tem os atributos da lacuna, a climatologia, as vizinhas ajustadas e o IDW.

Opcionais: `diagnosticos` (dict) e `componentes()` (previsões dos submodelos).

## Pacote

```toml
[project]
name = "pm25impute-meumodelo"
dependencies = ["pm25impute>=0.3,<0.4"]

[project.entry-points."pm25impute.models"]
meumodelo = "pm25impute_meumodelo:MeuModelo"
```

```bash
uv pip install -e ../pm25impute-meumodelo
uv run pm25impute modelos
```

```yaml
modelos:
  - name: interpolacao_linear
  - name: meumodelo
    kwargs: {parametro: 1}
```
