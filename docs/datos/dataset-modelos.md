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
- **Desde la MIAX-246, las monedas de precio a saltos no entran en ese factor** (PEPE en los cuatro trimestres de 2024 y en 2025T1; JASMY en 2023T1). Siguen en el dataset, con su respuesta. En esos seis trimestres cambian las respuestas de todas las monedas, así que las predicciones guardadas antes hay que repetirlas.
- Una barra con menos de la mitad de sus minutos se deja vacía.
- **Los datos salen sin escalar.** El residuo ronda la milésima y la actividad la unidad, así que cada modelo tiene que escalar. La escala se calcula solo con el entrenamiento.

## 2. El corte entre entrenamiento y prueba

Vive en un solo método, `decision_mask`:

| Parte | Horas que entran |
|---|---|
| `train` | Las que cumplen `t + max(H, purga) < inicio del test`: la respuesta termina antes de que empiece la prueba (§6) |
| `test` | Las mismas horas que exige el contrato de predicciones (`decision_grid`) |

La última hora antes del corte no está en ninguna de las dos: es la franja de purga.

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
table = build_predictions(y_pred, target, fold=dataset.fold, model="mi_modelo", horizon="5m")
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
| 1 min | 526.980 | 129.599 | 3,6 % / 0,6 % | 410 MB |
| 5 min | 105.396 | 25.919 | 3,9 % / 0,9 % | 82 MB |
| 15 min | 35.132 | 8.639 | 4,0 % / 1,1 % | 27 MB |
| 1 h | 8.783 | 2.159 | 4,1 % / 1,1 % | 7 MB |

- Las horas y las respuestas del test son idénticas a las del contrato de predicciones en los cuatro horizontes.
- 900 valores de entrada por horizonte, elegidos al azar y recalculados aparte: ninguno distinto.
- El entrenamiento tiene más vacíos sobre todo por las monedas que empezaron a cotizar durante ese año: TAO, ENA, ETHFI y BOME no tienen datos hasta marzo o abril de 2024, y les falta entre un 21 % y un 28 % de las respuestas.
- A 1 minuto la carga llega a unos 3,9 GB de memoria, y recorrer todo el entrenamiento en lotes de 512 tarda unos 2 segundos.

## 5. Recorrer los 12 trimestres (MIAX-131)

*Walk-forward* es entrenar con un año, probar en el trimestre siguiente, avanzar un trimestre y repetir. Así se imita lo que pasaría de verdad: siempre se predice el futuro con datos del pasado. Son 12 pruebas, de 2023T1 a 2025T4 (D-37).

Para evaluar un modelo se usa `run_walk_forward` ([contrato-prediccion.md](contrato-prediccion.md), §5), que hace este recorrido y guarda las predicciones. El bucle a mano solo hace falta para casos especiales.

```python
from miax.models import iter_batches, walk_forward

for split in walk_forward("5m"):
    dataset, fit, validation, test = split
    for batch in iter_batches(
        dataset, "train", times=fit, lookback=12, batch_size=256, shuffle=True, seed=0
    ):
        ...  # ajustar el modelo
    for batch in iter_batches(dataset, "train", times=validation, lookback=12, batch_size=256):
        ...  # decidir cuándo parar
    for batch in iter_batches(dataset, "test", lookback=12, batch_size=256):
        ...  # predecir y guardar
    del split, dataset  # sin esto hay dos trimestres en memoria mientras carga el siguiente
```

Cada trimestre se parte en tres tramos, siempre en este orden:

| Tramo | Qué es | Para qué |
|---|---|---|
| Ajuste | Los 10 primeros meses del entrenamiento | Aprender |
| Validación | Los 2 últimos meses del entrenamiento | Decidir cuándo parar y con qué ajustes quedarse |
| Test | El trimestre siguiente | Medir. No se usa para decidir nada |

- La respuesta de cada muestra termina antes de que empiece el tramo siguiente.
- **La validación sale algo optimista**: el factor de mercado se ajusta con los 12 meses, validación incluida. No afecta al test.
- **2026 está bajo llave.** Se reserva para la evaluación final (MIAX-218), y pedir un fold que lo toque da error si no se escribe `allow_holdout=True`. El candado está en `load_fold_dataset`, la puerta por la que pasan todos los modelos.

Comprobado con los 12 trimestres reales, con las predicciones de la martingala (`python -m miax.models martingale`, MIAX-103):

| Horizonte | Horas de prueba | Filas | Respuestas vacías | Disco |
|---|---|---|---|---|
| 1 min | 1.578.228 | 59.174.910 | 3,1 % | 496 MB |
| 5 min | 315.636 | 11.834.622 | 4,5 % | 98 MB |
| 15 min | 105.204 | 3.944.574 | 5,1 % | 35 MB |
| 1 h | 26.292 | 985.806 | 5,3 % | 10 MB |

- Las horas cubren 2023, 2024 y 2025 sin huecos ni repeticiones. Falta una sola barra por trimestre, la última, cuya respuesta ya cae en el siguiente.
- Entran entre 32 y 39 monedas según el trimestre.
- **2023 tiene más vacíos que el resto**: un 11 % en 2023T2 y un 18 % en 2023T3 a 5 minutos, frente a un 0,5 % a 6 % desde 2024. No es un fallo de descarga. En el verano de 2023 muchas monedas pequeñas pasaban minutos enteros sin una sola operación (CHZ, un 24 % de los minutos), y sin operaciones no hay retorno que predecir. Conviene recordarlo al comparar trimestres: en esos dos, la nota sale de menos monedas y más líquidas.
- **Memoria:** cada trimestre usa entre 2 y 4 GB al cargar. Tres a la vez llegaron a agotar la memoria del equipo de prueba.

## 6. La purga (MIAX-132)

La respuesta de una muestra se conoce `H` después de decidir. A 5 minutos, la respuesta de la muestra de las 23:55 es lo que pasa hasta las 00:00, y con ese precio empieza ya el trimestre de prueba: el modelo habría visto un trozo del examen. La *purga* quita del entrenamiento las muestras pegadas al corte.

```text
           ajuste              purga      validación         purga        test
  ├──────────────────────────┤ 1 hora ├────────────────────┤ 1 hora ├──────────────►
                                      ▲                             ▲
                             corte de validación             inicio del test
```

- **La franja es de 1 hora en los cuatro horizontes**, la del horizonte más largo. Así todos los modelos dejan de aprender en el mismo momento y ninguno juega con datos más recientes que otro.
- Una muestra entra si `t + max(H, 1 hora)` es anterior al corte. Si alguien pone una purga menor que `H`, manda `H`: no se puede abrir la fuga por error.
- Se aplica en los dos cortes, y la quita siempre el entrenamiento. **El test no pierde ninguna hora.**
- La purga es un dato del propio `FoldDataset`, así que todas las funciones usan la misma.
- `split_fold` termina llamando a `check_no_overlap`, que vuelve a medir las distancias por otro camino. Si alguien cambia el corte y lo estropea, salta en el momento.

| Horizonte | Muestras que quita la purga por corte (además de las que ya quitaba `H`) |
|---|---|
| 1 min | 59 |
| 5 min | 11 |
| 15 min | 3 |
| 1 h | 0 |

**La prueba de fuga con datos reales.** Se cogen las velas de 10 monedas, se estropean al azar todos los precios y volúmenes de 2025T1 y se vuelve a construir el dataset. Si el entrenamiento viera algo del test, sus números cambiarían.

| Horizonte | Muestras de ajuste y validación | Cambian | Muestras de test | Cambian |
|---|---|---|---|---|
| 1 min | 526.920 | **0** | 129.599 | 129.599 |
| 5 min | 105.384 | **0** | 25.919 | 25.919 |
| 15 min | 35.128 | **0** | 8.639 | 8.639 |
| 1 h | 8.782 | **0** | 2.159 | 2.159 |

De las muestras que quedan fuera del entrenamiento, en cada horizonte hay justo una cuya respuesta sí cambiaba: la última. Es la que habría sido una fuga.

**Lo que la purga no arregla:** que el mercado de las 23:00 se parezca al de las 00:00 porque los movimientos se arrastran. Si eso obliga a dejar un hueco mayor se mira en el §7.

## 7. ¿Hace falta embargo? (MIAX-133)

El *embargo* es dejar un hueco mayor que la purga, de días, por si el mercado de antes del corte se parece demasiado al de después. **No hace falta: basta la purga de 1 hora.** Nada cambia en el dataset.

**La razón principal no depende de los datos.** El embargo clásico quita muestras de entrenamiento *posteriores* a la prueba, y aquí no hay ninguna: el entrenamiento siempre es anterior (D-37). Lo que se sabe justo antes del corte se sabría también en la vida real.

Aun así se ha comprobado, con una regla fijada antes de mirar los datos y decidiendo solo con los 4 trimestres de 2022, que no se usan para evaluar modelos:

```bash
python -m miax.eval embargo-study --jobs 3
```

**1. ¿Se arrastra la dirección del movimiento?** Parecido (autocorrelación, en valor absoluto) entre la respuesta y la de más tarde, en la moneda típica y en el peor retardo entre la purga y 14 días. Haría falta embargo si pasara de 0,05 en 3 de los 4 trimestres.

| Horizonte | 2022 (de menor a mayor) | Trimestres por encima de 0,05 | Entrenamientos de los 12 folds, máximo |
|---|---|---|---|
| 5 min | 0,004 – 0,007 | 0 de 4 | 0,008 |
| 15 min | 0,007 – 0,016 | 0 de 4 | 0,012 |
| 1 h | 0,012 – 0,027 | 0 de 4 | 0,025 |

**2. ¿Ayuda entrenar pegado al corte?** Un modelo lineal, entrenado dejando 1 hora o 7 días. La tabla da cuánto acierto (IC) se pierde en la primera semana del trimestre al dejar 7 días. Haría falta embargo si se perdiera más de 0,01 de mediana, en 3 de los 4 trimestres y más que en el resto del trimestre.

| Horizonte | Entrenando con 12 meses | Entrenando solo con el último mes |
|---|---|---|
| 5 min | 0,0004 | −0,0001 |
| 15 min | 0,0006 | 0,0039 |
| 1 h | −0,0006 | −0,0051 |

Un número negativo quiere decir que con el hueco se acertó más. Ninguno llega a 0,01.

**Lo que sí cruza el corte es el tamaño de los movimientos.** Los días agitados vienen juntos: el parecido entre tamaños es de 0,21 a 0,25 justo pasada la purga y todavía de 0,04 a 0,05 a los 14 días. Ningún hueco razonable lo quita, y no es fuga: al empezar el trimestre ese pasado ya se conoce.

**Límites:**

- **La prueba 2 solo detecta efectos grandes.** Con datos inventados en los que la cercanía ayuda, la ventana de 12 meses no lo detecta nunca y la de un mes detecta entre el 70 % y el 80 % de los casos fuertes, pero solo entre el 5 % y el 20 % de los moderados (a 1 h, con un efecto que dura 3 días). No demuestra que no haya ninguno.
- Con un mes de entrenamiento los trimestres sueltos varían mucho (a 1 h, de −0,016 a +0,045).
- Un modelo lineal memoriza poco. Conviene repetir la prueba con la red LSTM (MIAX-108).
- El factor de mercado se ajusta con todo el entrenamiento, también cuando se deja hueco.

**Aviso para los modelos: hay un rebote fácil de acertar.** El modelo lineal saca un IC de 0,07 a 0,11 a 5 minutos en la primera semana de los trimestres de 2022. No es fuga: en 2022T3, predecir simplemente que cada moneda deshace su último movimiento ya da 0,106 en el trimestre entero, más que el modelo entrenado con 12 meses (0,054), y si se predice una barra más tarde baja a 0,009. Puede venir de que el precio salta entre compra y venta, y entonces no se podría cobrar; no se ha comprobado. **Un modelo que no supere a «lo contrario de la última barra» no ha aprendido nada del grafo.**

## 8. Qué no hace

- **Tensores de torch y grafo:** los añade quien haga los modelos (MIAX-115 en adelante). Aquí todo es numpy.
