# Dataset común a todos los modelos (MIAX-109)

Todos los modelos, del más simple al GNN, leen los datos del mismo sitio: `src/miax/models/dataset.py`. Si cada uno partiera los datos a su manera, la comparación final no valdría nada. **Ningún modelo define su propio corte entre entrenamiento y prueba.**

La respuesta que se predice y la tabla que se entrega están en [contrato-prediccion.md](contrato-prediccion.md) (MIAX-101).

## 1. Qué contiene

Un `FoldDataset` son los datos de un trimestre de prueba a un horizonte `H`: los 12 meses de entrenamiento y los 3 de prueba (D-37).

| Campo | Forma | Qué es |
|---|---|---|
| `x` | horas × monedas × 4 | Lo que se sabe de cada moneda en cada hora |
| `y` | horas × monedas | La respuesta: el residuo de la moneda entre `t` y `t + H` |
| `times`, `symbols`, `features` | | Nombres de cada eje, en el mismo orden que los datos |

Las cuatro entradas de cada moneda en la hora `t`:

| Entrada | Qué mide | Cómo pasa de 1 min a `H` |
|---|---|---|
| `residual` | Lo que se ha movido la moneda por su cuenta, sin el mercado, en la última barra | Se calcula directamente a `H`, igual que la respuesta |
| `realized_vol` | Cuánto se está moviendo el precio últimamente | El último valor conocido en `t` |
| `rel_volume` | Dinero negociado frente a lo habitual en esa moneda | Media de los minutos de la barra |
| `rel_trades` | Número de operaciones frente a lo habitual | Media de los minutos de la barra |

- **La fila `t` solo usa minutos de `(t - H, t]`** o anteriores: nada posterior a `t` (D-19).
- El factor de mercado se ajusta solo con el entrenamiento y se aplica a todo lo demás sin volver a ajustarlo.
- Una barra con menos de la mitad de sus minutos se deja vacía.
- **Los datos salen sin escalar.** El residuo ronda la milésima y la actividad la unidad, así que cada modelo tiene que escalar. La escala se calcula solo con el entrenamiento.

## 2. El corte entre entrenamiento y prueba

Vive en un solo método, `decision_mask`:

| Parte | Horas que entran |
|---|---|
| `train` | Las que cumplen `t + H < inicio del test`: la respuesta termina antes de que empiece la prueba |
| `test` | Las mismas horas que exige el contrato de predicciones (`decision_grid`) |

La última barra antes del corte no está en ninguna de las dos: su respuesta ya cae en el trimestre de prueba.

## 3. Cómo se usa

```python
import pandas as pd

from miax.models import build_predictions, iter_batches, load_fold_dataset, target_frame

dataset = load_fold_dataset(pd.Timestamp("2025-01-01", tz="UTC"), "5m")

for batch in iter_batches(dataset, "train", lookback=12, batch_size=256, shuffle=True, seed=0):
    batch.x  # (256, 12, monedas, 4): las 12 últimas barras de cada muestra, sin vacíos
    batch.mask  # False donde faltaba el dato y se ha puesto un 0
    batch.y  # (256, monedas): puede tener vacíos, que no cuentan para el error

target = target_frame(dataset, "test")
y_pred = pd.DataFrame(0.0, index=target.index, columns=target.columns)
table = build_predictions(y_pred, target, fold=dataset.fold, model="martingale", horizon="5m")
```

- **`lookback`** es cuántas barras hacia atrás ve el modelo. Las primeras horas del test miran a los últimos datos del entrenamiento, que son pasado.
- **Entrenamiento:** se puede barajar, siempre con semilla. Se saltan las horas en las que ninguna moneda tiene respuesta, y el log dice cuántas.
- **Prueba:** en orden y sin saltarse ninguna hora. Si `lookback` no cabe, da error en vez de perder decisiones.
- **Huecos:** en `x` se ponen a 0 y `mask` dice dónde. En `y` se dejan vacíos: una respuesta inventada falsearía el error.
- Los modelos clásicos (ridge, VAR) pueden usar `x` e `y` directamente, sin lotes, con `decision_mask`.

## 4. Comprobado con 2025T1 real

39 monedas, de enero de 2024 a marzo de 2025.

| Horizonte | Decisiones de train | Decisiones de test | Respuestas vacías (train / test) | Tamaño de `x` |
|---|---|---|---|---|
| 1 min | 527.039 | 129.599 | 3,6 % / 0,6 % | 410 MB |
| 5 min | 105.407 | 25.919 | 3,9 % / 0,9 % | 82 MB |
| 15 min | 35.135 | 8.639 | 4,0 % / 1,1 % | 27 MB |
| 1 h | 8.783 | 2.159 | 4,1 % / 1,1 % | 7 MB |

- Las horas y las respuestas del test son idénticas a las del contrato de predicciones en los cuatro horizontes.
- 900 valores de entrada por horizonte, elegidos al azar y recalculados aparte: ninguno distinto.
- El entrenamiento tiene más vacíos sobre todo por las monedas que empezaron a cotizar durante ese año: TAO, ENA, ETHFI y BOME no tienen datos hasta marzo o abril de 2024, y les falta entre un 21 % y un 28 % de las respuestas.
- A 1 minuto la carga llega a unos 3,9 GB de memoria, y recorrer todo el entrenamiento en lotes de 512 tarda unos 2 segundos.

## 5. Qué no hace

- **Validación** para parar el entrenamiento a tiempo y recorrido por los 12 trimestres: MIAX-131. `iter_batches` ya acepta una lista de horas para eso.
- **Purga**, la franja extra de seguridad antes del corte: MIAX-132.
- **Tensores de torch y grafo:** los añade quien haga los modelos (MIAX-115 en adelante). Aquí todo es numpy.
