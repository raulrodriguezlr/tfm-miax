# PCMCI con barras de 5 minutos

Qué hace MIAX-082 para que PCMCI (MIAX-079) quepa en el calendario: darle los residuos cada **5 minutos** en vez de cada minuto. Aquí está cuánto tarda, cómo se ha elegido el escalado y qué se pierde.

> **Cifras anteriores a la MIAX-246.** Desde entonces las monedas de precio a saltos no entran en el factor (en 2025T1, PEPE; en 2022T2, SLP), y los números exactos de este documento cambian algo: el train de 2025T1 da ahora 167 aristas en vez de 177. No se han repetido las mediciones, porque aquí se eligen la barra y la ventana de escalado y eso no se ha vuelto a decidir.

**Configuración recomendada:** barras de 5 min, `tau_max=1`, `vol_window=12`, `vol_min_periods=6`.

---

## 1. Cómo se usa

```python
from miax.eval import horizon_residuals, load_fold
from miax.features import MeanFactor
from miax.graph import pcmci_edges, run_pcmci

residuals = horizon_residuals(fold, MeanFactor, "5m")  # train del fold (D-05)
result = run_pcmci(residuals, tau_max=1, vol_window=12, vol_min_periods=6, drop_unusable=True)
edges = pcmci_edges(result, one_per_pair=True)
```

`horizon_residuals` remuestrea la caché de 1 min (D-23), ajusta el factor **solo en el train y a ese mismo horizonte**, y da los residuos del train (`part="train"`, por defecto, sin leer el test) o del test proyectado (`part="test"`).

**Los parámetros de `run_pcmci` cuentan filas, no minutos.** Sus valores por defecto están pensados para 1 min: a 5 min, `tau_max=5` mira 25 minutos atrás y `vol_window=60` son 5 horas. Hay que pasar los de arriba.

---

## 2. Cuánto tarda

Portátil de Alonso, 2 hilos y **con otras mediciones a la vez**, así que son tiempos orientativos y más bien altos. La tabla sistemática está en [pcmci-tiempos.md](pcmci-tiempos.md) (MIAX-084).

| Datos | Monedas | Filas | `tau_max` | Tiempo |
|---|---|---|---|---|
| 12 meses a 5 min (train de 2025T1) | 39 | 105 408 | 1 | **394 s** |
| 12 meses a 5 min (train de 2022T2) | 39 | 105 120 | 1 | **308 s** |
| 1 trimestre a 5 min (2025T1) | 39 | 25 920 | 1 | 65 s |
| 1 trimestre a 5 min (2025T1), escalado de 12 barras sin huecos | 39 | 25 920 | 5 | 347 s |
| 1 trimestre a 1 min (2025T1) | 39 | 129 600 | 1 | 1237 s |

Un fold tarda entre 5 y 7 minutos, y los **12 folds de D-37, alrededor de hora y media** si todos se parecen a estos dos (extrapolación, no medido). Un train de 12 meses a 1 min tiene 527 000 filas, cuatro veces más que ese trimestre. Aunque el coste solo creciera en proporción a las filas, serían unas 1,4 horas por fold y 17 en total; no se ha intentado.

**Limitar las condiciones no compensa.** Con `max_conds_dim=3` el train de 2025T1 baja solo de 394 a 357 s y cambia el resultado (156 aristas en vez de 177), así que se deja sin límite.

---

## 3. Qué ventana de escalado

`ParCorr` supone varianza constante, así que se escala por la volatilidad pasada (D-49, D-69). A 1 min la ventana es de 60 filas (1 hora). A 5 min había dos candidatas: **12 barras** (la misma hora) o **60 barras** (5 horas).

**Regla fijada antes de mirar:** la que deje el porcentaje de p < 0,05 más cerca del 5 % en un placebo, no la que dé más aristas. El placebo es la correlación simple con retardos de 13 a 145 barras (65 a 725 min), donde no se espera relación, en 133 retardos y todos los pares de monedas:

| Trimestre | 12 barras (mín. 12) | **12 barras (mín. 6)** | 60 barras (mín. 30) | Sin escalar |
|---|---|---|---|---|
| 2022T2 (LUNA) | 5,17 % | **5,20 %** | 5,07 % | 20,71 % |
| 2022T4 (FTX) | 5,03 % | **4,94 %** | 4,67 % | 12,13 % |
| 2025T1 | 5,06 % | **5,02 %** | 4,91 % | 8,08 % |
| Desviación media del 5 % | 0,09 | **0,09** | 0,16 | 8,64 |

- Gana la de **1 hora**. La diferencia con la de 5 horas es pequeña: las dos están bien calibradas.
- **No escalar no es una opción:** en LUNA da 13 959 falsos con BH en los 133 retardos, frente a 38.
- **Mínimo de 6 barras y no de 12.** Se añadió después de ver la primera tabla: con `vol_window=12`, `run_pcmci` exige por defecto las 12 válidas y un solo hueco anula la hora siguiente (en 2022T4 quedan el 71 % de las filas frente al 84 % con 6). Pedir la mitad es la traducción exacta de D-49 (30 de 60).

### Placebo de PCMCI completo

Cada moneda se gira un número distinto de días enteros, lo que rompe cualquier relación entre ellas sin tocar cada serie por dentro, y se ejecuta PCMCI entero (`tau_max=1`, BH):

| Trimestre | Falsas (giro 1) | Falsas (giro 2) | Aristas con los datos reales |
|---|---|---|---|
| 2022T2 | 0 | 0 | 48 |
| 2022T4 | 1 | 0 | 41 |
| 2025T1 | 0 | 0 | 111 |

El giro rompe también la correlación dentro de la misma barra, así que este placebo es más fácil que la realidad.

En 2022T4, FTT y THETA no tienen datos suficientes en el test y se descartan (`drop_unusable=True`); con el valor por defecto, `run_pcmci` da error.

---

## 4. Qué se pierde

Mismo trimestre (2025T1, 39 monedas, `tau_max=1`, BH), a 1 min y a 5 min:

| | 1 min | 5 min |
|---|---|---|
| Aristas (de 1482 pares) | 600 | 111 |
| Tiempo | 1237 s | 65 s |

- **86 de las 111 aristas de 5 min están también a 1 min** (por azar serían 45), 85 con el mismo signo.
- **Se pierden 514 de las 600 de 1 min**, sobre todo débiles: su correlación parcial mediana es 0,011, frente a 0,017 en las que se conservan. De las 50 más fuertes a 1 min se conservan 30, así que **también se pierden algunas fuertes**.
- Parte de esa pérdida es solo tener cinco veces menos filas para detectar lo débil. No se ha separado de lo que ocurre dentro de la barra ni del efecto Epps.

- **El detalle dentro de la barra.** Un adelanto de 1 a 4 minutos puede caer entero en la misma barra de 5, y PCMCI no contrasta el retardo 0 (D-69).
- **El retardo deja de informar:** con `tau_max=1` siempre es 1 barra. Para el retardo en minutos está el lead-lag de 1 min (D-48).
- **Mirar más atrás no compensa.** En 2025T1 (escalado de 12 barras sin huecos), con `tau_max=5` quedan 26 aristas, 23 de ellas de retardo 1, frente a 59 con `tau_max=1`: hay cinco veces más contrastes que corregir y tarda unas ocho veces más.

A cambio, a 5 min pesa menos el efecto Epps (D-61), que actúa sobre todo en el primer minuto.

---

## 5. ¿Se repiten las aristas?

Aristas estimadas con los 12 meses de train frente a las del trimestre siguiente, sin datos en común:

| Fold | Train | Test | Comunes | Por azar | Mismo signo |
|---|---|---|---|---|---|
| 2022T2 | 152 | 48 | **14** | 4,9 | 13 |
| 2025T1 | 177 | 111 | **42** | 13,3 | 41 |

Se repiten unas **tres veces más de lo que daría el azar** (`aristas de train × aristas de test / pares`), y casi siempre con el mismo signo. Es un primer indicio, con 2 folds de 12: la medida sistemática es de la Épica 6.

**Las relaciones siguen siendo muy débiles:** la mayor correlación parcial es 0,045 en el train de 2025T1 y 0,061 en el de 2022T2.

---

## 6. Qué no resuelve

- Contrastar solo los pares prometedores (MIAX-083) ni la tabla sistemática de tiempos (MIAX-084).
- El grafo guardado de cada fold: es de la MIAX-087 ([contrato-b-c.md](contrato-b-c.md), §10). La poda de estos grafos se calibró en la MIAX-235: PCMCI no se poda ([poda-grafo.md](poda-grafo.md), §6).
- Los residuos del train son **dentro de muestra**: el factor se ha ajustado con esos mismos datos.
