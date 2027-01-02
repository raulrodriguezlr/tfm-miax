# Qué predicen los modelos y cómo se entrega (MIAX-101)

Todos los modelos de las Épicas 7 y 8 (martingala, AR, VAR, LSTM y GNN) responden **a la misma pregunta** y entregan **la misma tabla**. Sin eso, compararlos no diría nada.

## 1. La pregunta

> A la hora `t`, con todo lo que se sabe hasta `t`, ¿cuánto se va a mover **por su cuenta** cada moneda entre `t` y `t + H`?

- **Por su cuenta** significa quitado el mercado: se predice el **residuo** (D-38), no el retorno completo. Si BTC sube un 1 % y arrastra a todas, esa parte no cuenta.
- **`t`** es la hora de decisión y **`H`** el horizonte: 1, 5, 15 o 60 minutos.
- **El mercado es el factor media** (`MeanFactor`, la media de todas las monedas), el mismo con el que se construye el grafo (D-54). Se ajusta con el train del fold, al mismo horizonte `H`, y se aplica al test sin volver a ajustarlo (D-03). La tabla no lleva columna de factor porque la respuesta es **una sola**: si algún estudio prueba otro factor (PCA, sin la propia moneda), guarda sus tablas en otra carpeta (`cache_dir`) y no las mezcla con estas. Lo que decidan los tres en la MIAX-246 sobre las monedas de precio a saltos cambiaría esta respuesta, así que conviene cerrarla antes de entrenar modelos definitivos.

En fórmula: `y(i, t)` es el residuo de la moneda `i` en la barra que cierra en `t + H`.

### Ejemplo con el reloj, a 5 minutos

| | Hora |
|---|---|
| Hora de decisión `t` | 10:00 |
| Última barra que el modelo puede mirar | la de 09:55 a 10:00 |
| Barra que tiene que adivinar | la de 10:00 a 10:05 |
| Siguiente decisión | 10:05 |

Se decide **una vez por barra**. Así los objetivos no se pisan entre sí y un mismo movimiento no cuenta varias veces en las métricas.

## 2. Horizontes: para qué se usa cada uno

| Horizonte | Uso |
|---|---|
| 1 min | Se informa. No se espera que cubra comisiones (D-39) |
| **5 min** | **Principal** para la pregunta del TFM: ¿aporta algo el grafo? Es la frecuencia del grafo causal (D-72) |
| **15 min y 1 h** | **Test económico**: los que tienen opción de superar las comisiones (D-39) |

Se fijan **antes de entrenar nada**. Elegir después el horizonte que mejor sale es una forma de engañarse. En la memoria se enseñan los cuatro.

## 3. Qué grafo recibe cada horizonte

| Horizonte | Grafo |
|---|---|
| 1 min | correlación con retardo, a 1 min |
| 5 min, 15 min y 1 h | causal (PCMCI), a 5 min |

El grafo de correlación a 1 min se prueba además en los cuatro, como comparación. Los modelos lo cogen con `load_dataset_graph`, que comprueba que es el de su trimestre ([contrato-b-c.md](contrato-b-c.md), §12).

**Límite que hay que contar en la memoria:** el grafo dice *quién informa a quién*, no *a cuántas barras*. Si una moneda adelanta a otra 5 minutos y el modelo usa barras de 15, ese adelanto cae casi siempre dentro de la misma barra y el modelo ya no lo puede aprovechar. Que el grafo aporte menos a 15 y 60 minutos sería, en parte, consecuencia de esto.

## 4. La tabla de predicciones

Una fila por moneda y hora de decisión:

| Columna | Tipo | Qué es |
|---|---|---|
| `fold` | texto | inicio del trimestre de prueba, `2025-01-01` |
| `model` | texto | nombre del modelo: minúsculas, números y `_` |
| `seed` | entero | semilla; 0 si el modelo no tiene azar |
| `horizon` | texto | `1m`, `5m`, `15m` o `1h` |
| `symbol` | texto | moneda |
| `decision_time` | fecha y hora UTC | `t` |
| `y_pred` | decimal | residuo previsto, en retorno logarítmico |
| `y_true` | decimal | residuo que hubo de verdad |

- **Vacíos:** `y_pred` vacío (`NaN`) significa que el modelo no predice esa moneda a esa hora; `y_true` vacío, que esa barra no tuvo dato válido. Nunca se rellenan con 0.
- **La rejilla va siempre entera:** todas las monedas del fold por todas las horas. Lo que falta es un vacío, no una fila ausente, y así dos modelos se comparan sobre las mismas filas.
- **Bordes:** la primera decisión es la del inicio del trimestre y la última cumple `t + H < fin del trimestre`. La primera barra del trimestre siguiente no entra.
- **Las primeras horas del trimestre pueden mirar atrás**, a los últimos datos del train. Son pasado, así que no hay fuga.

## 5. Cómo se usa

Todos los modelos usan el mismo recorrido, `run_walk_forward`. Cada uno solo aporta una función `predict`, que recibe el trimestre ya partido y devuelve la tabla ancha (horas de prueba por moneda) con su predicción:

```python
import pandas as pd

from miax.models import FoldSplit, run_walk_forward


def predict(split: FoldSplit) -> pd.DataFrame:
    # Siempre 0. Un modelo de verdad se ajusta aquí con split.fit_times y split.validation_times.
    return pd.DataFrame(0.0, index=split.test_times, columns=list(split.dataset.symbols))


summary = run_walk_forward(predict, model="mi_modelo", horizon="5m")
# data/processed/predictions/mi_modelo/5m/2023-01-01-s0.parquet, y así los 12 trimestres
```

`split.dataset` trae también el trimestre de prueba: el modelo solo puede ajustarse con las horas de ajuste y validación. El `seed` de `run_walk_forward` solo etiqueta la tabla y el fichero: un modelo con azar debe fijar esa misma semilla dentro de su `predict`.

La martingala (predecir siempre 0, la referencia mínima) ya está hecha:

```bash
python -m miax.models martingale                                  # 4 horizontes, 12 trimestres
python -m miax.models martingale --horizons 5m --tests 2025-01-01
```

El AR(p) por activo (MIAX-104) predice cada moneda solo con sus `p` últimos residuos: `c + phi1·r(t) + ... + phip·r(t−p+1)`. Se ajusta por mínimos cuadrados, una vez por moneda y trimestre, con las horas de ajuste y validación (no hay parada temprana). Los huecos de las entradas van a 0 y las horas sin respuesta no entran en el ajuste. Una moneda con menos de 1.000 filas útiles o sin varianza queda con `y_pred` vacío y se avisa en el log.

```bash
python -m miax.models ar                                          # p = 5, 4 horizontes, 12 trimestres
python -m miax.models ar --order 3 --horizons 5m --tests 2025-01-01
```

El `p` no se guarda en la tabla ni en la ruta: repetir con otro `--order` sobrescribe las predicciones de `ar`. Elegir `p` es la MIAX-105.

`validate_predictions` se ejecuta al construir, al guardar y al cargar, y enumera todos los fallos a la vez: columnas y tipos, la rejilla exacta de horas, los bordes y, si hay varios modelos del mismo trimestre y horizonte, que tengan las mismas monedas y la misma respuesta. Al cargar se comprueba también que el fichero esté en la ruta que le toca. `to_wide` devuelve la tabla ancha (hora por moneda), que es lo que necesitan las métricas y la cartera.

## 6. Lo que un modelo no debe hacer

- **Calcular su propio objetivo.** `forward_target` es el único sitio del proyecto que mira hacia delante, y lo que devuelve es la respuesta: nunca una entrada.
- **Quitar filas** porque no sabe predecirlas. Se deja `y_pred` vacío.
- **Predecir el retorno completo** o cambiar la escala. Si entrena con datos escalados, deshace la escala antes de entregar.
- **Elegir su horizonte principal** después de ver los resultados.

## 7. Decisiones que conviene confirmar

Las cuatro se han tomado aquí para poder avanzar y son fáciles de cambiar mientras no haya modelos entrenados. Quedan pendientes de verlas con el equipo y el tutor:

1. Horizonte principal de 5 minutos, y 15 y 60 para el test económico.
2. Una decisión por barra, sin solapes.
3. Un modelo por horizonte, en vez de uno que prediga los cuatro a la vez.
4. El grafo causal de 5 minutos como principal también a 15 y 60 minutos.
