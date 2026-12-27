# Control de liquidez (MIAX-217)

## 1. Pregunta

La objeción más fuerte a un grafo de lead-lag es esta: las monedas que se negocian mucho actualizan su precio antes que las que se negocian poco, así que «A adelanta a B» podría significar solo «A se negocia más que B». Si fuera así, el grafo no aportaría nada que no diga ya el volumen.

Este estudio mide **cuánto de la dirección de las aristas se explica por la liquidez**. Es el control obligatorio de D-39 (a).

## 2. Método

- **Grafo:** el de D-54 y D-58, en los 12 folds: residuos de 1 minuto del trimestre de test (factor media ajustado en train), FDR al 5 % y poda.
- **Liquidez de cada moneda**, dos medidas por separado, en el mismo trimestre: mediana de **USDT negociados por minuto** y mediana de **operaciones por minuto**, en los minutos con operaciones.
- **Medida principal, `exceso`:** de todo el peso del grafo, la parte que va de la moneda más líquida a la menos líquida, menos la que va al revés. Vale 1 si siempre adelanta la líquida, 0 si la liquidez no dice nada y −1 si siempre adelanta la ilíquida.
- **Dos medidas de apoyo:**
  - `asimetría`: en **todos** los pares, no solo en las aristas, si la correlación es mayor en el sentido de la líquida a la ilíquida. No depende de la poda ni de la FDR.
  - `fuerza neta`: si las monedas que más adelantan en conjunto (073) son las más líquidas.
- **p por permutación** (999): se reparte la liquidez al azar entre las monedas y se mira si el valor real destaca.

**Regla fijada antes de ver los datos**, para cada medida de liquidez:

| Veredicto | Condición |
|---|---|
| La liquidez **explica** la dirección | p < 0,05 y exceso positivo en 9 folds o más, y mediana del exceso de 0,5 o más |
| **No la explica** | p < 0,05 en 3 folds o menos, o mediana del valor absoluto del exceso menor que 0,1 |
| En parte | Lo demás |

Con menos de 12 folds válidos, el veredicto es «sin datos suficientes», salvo que los que faltan ya no puedan cambiarlo.

Ejecución (unos 4 minutos con 5 procesos):

```bash
python -m miax.eval liquidity-control --jobs 5
```

Tablas en `reports/tables/liquidity_{folds,decision,coins}.csv` (no se versionan).

## 3. Resultado

**La liquidez no explica la dirección, con ninguna de las dos medidas.**

> **Repetido en MIAX-246 (2026-12-26)**, sin las monedas de precio a saltos en el factor. Cambian 2023T1 y de 2024T1 a 2025T1; el veredicto es el mismo.

| | USDT negociados | Operaciones |
|---|---|---|
| Aristas que van de líquida a ilíquida (mediana) | 51,6 % | 52,8 % |
| Lo mismo, en peso | 52,4 % | 52,1 % |
| **Exceso (mediana)** | **0,05** | **0,04** |
| Folds con p < 0,05 | 1 de 12 | 1 de 12 |
| Veredicto | **no la explica** | **no la explica** |

Por fold, con los USDT negociados:

| Fold | Aristas | Exceso | p | Asimetría | p | Fuerza neta | p |
|---|---|---|---|---|---|---|---|
| 2023T1 | 270 | −0,02 | 0,85 | −0,22 | 0,03 | −0,29 | 0,08 |
| 2023T2 | 292 | −0,16 | 0,16 | −0,20 | 0,02 | −0,37 | 0,03 |
| 2023T3 | 273 | 0,01 | 0,87 | 0,03 | 0,64 | 0,00 | 0,98 |
| 2023T4 | 190 | 0,07 | 0,52 | 0,02 | 0,77 | 0,15 | 0,44 |
| 2024T1 | 172 | 0,11 | 0,24 | −0,03 | 0,58 | 0,14 | 0,39 |
| 2024T2 | 219 | 0,05 | 0,48 | 0,17 | 0,005 | 0,19 | 0,25 |
| **2024T3** | 167 | **0,22** | **0,01** | 0,16 | 0,02 | 0,32 | 0,06 |
| 2024T4 | 223 | 0,10 | 0,27 | 0,20 | 0,003 | 0,26 | 0,13 |
| 2025T1 | 280 | 0,05 | 0,43 | 0,08 | 0,30 | 0,06 | 0,67 |
| 2025T2 | 290 | −0,01 | 0,95 | 0,00 | 0,98 | 0,03 | 0,86 |
| 2025T3 | 290 | 0,00 | 0,96 | −0,02 | 0,75 | −0,01 | 0,92 |
| 2025T4 | 301 | 0,04 | 0,63 | 0,10 | 0,24 | 0,10 | 0,53 |

- **Una arista cualquiera va de la líquida a la ilíquida el 52 % de las veces**, casi lo mismo que al azar.
- **2024 es la excepción parcial.** En 2024T3 el exceso es 0,22 y claro (p = 0,01), y la asimetría es positiva y significativa en 2024T2, T3 y T4. Durante 2024 la liquidez sí inclinó algo la balanza, sin llegar a dominar. Con PEPE en el factor esa inclinación salía algo mayor (0,29 en 2024T3).
- **En la primera mitad de 2023 pasa lo contrario:** la asimetría es negativa, es decir, adelantaban un poco más las menos líquidas. El efecto no tiene un signo estable.

## 4. Comprobación anterior, sin PEPE en el universo

Es de antes de la MIAX-246 y se conserva porque fue la primera medida del problema a 1 minuto. MIAX-085 había encontrado que el precio a saltos de PEPE ensuciaba el factor de mercado en 2024, y todo se repitió quitando a PEPE **del factor y del grafo**. El veredicto fue el mismo con las dos medidas. Aristas significativas antes de podar, junto a las de ahora, con PEPE fuera del factor pero **dentro del grafo**:

| Fold | PEPE en todo (antes) | Sin PEPE en nada (prueba) | PEPE solo en el grafo (ahora) |
|---|---|---|---|
| **2024T1** | **1234** | **326** | **325** |
| 2024T2 | 406 | 373 | 385 |
| 2024T3 | 300 | 269 | 280 |
| 2024T4 | 469 | 406 | 433 |
| 2025T1 | 710 | 687 | 705 |

De 2025T2 a 2025T4 PEPE sigue en el factor, porque su precio ya no va a saltos, y nada cambia.

## 5. Cómo leerlo

- **Responde a la dirección, no a la existencia.** Dice que las flechas no apuntan de líquida a ilíquida. No dice que las relaciones sean útiles para predecir ni que sean causales.
- **No descarta el efecto Epps.** El precio rancio dentro del minuto de una misma moneda lo mide MIAX-070 (D-61); aquí se comparan monedas entre sí.
- **El universo ya es líquido:** son las monedas más negociadas de cada trimestre. Con monedas mucho menos negociadas el resultado podría ser otro.
- La liquidez se mide en el mismo trimestre que las aristas. Es una descripción y no entra en ningún modelo, así que no hay fuga.
