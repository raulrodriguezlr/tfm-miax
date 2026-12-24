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

| | USDT negociados | Operaciones |
|---|---|---|
| Aristas que van de líquida a ilíquida (mediana) | 52,0 % | 52,8 % |
| Lo mismo, en peso | 52,5 % | 51,2 % |
| **Exceso (mediana)** | **0,05** | **0,02** |
| Folds con p < 0,05 | 1 de 12 | 2 de 12 |
| Veredicto | **no la explica** | **no la explica** |

Por fold, con los USDT negociados:

| Fold | Aristas | Exceso | p | Asimetría | p | Fuerza neta | p |
|---|---|---|---|---|---|---|---|
| 2023T1 | 265 | −0,04 | 0,77 | −0,22 | 0,03 | −0,31 | 0,06 |
| 2023T2 | 292 | −0,16 | 0,16 | −0,20 | 0,02 | −0,37 | 0,03 |
| 2023T3 | 273 | 0,01 | 0,87 | 0,03 | 0,64 | 0,00 | 0,98 |
| 2023T4 | 190 | 0,07 | 0,52 | 0,02 | 0,77 | 0,15 | 0,44 |
| 2024T1 | 297 | 0,08 | 0,53 | 0,07 | 0,23 | 0,36 | 0,03 |
| 2024T2 | 219 | 0,14 | 0,09 | 0,21 | 0,001 | 0,31 | 0,06 |
| **2024T3** | 180 | **0,29** | **0,002** | 0,23 | 0,001 | 0,35 | 0,04 |
| 2024T4 | 229 | 0,12 | 0,18 | 0,25 | 0,004 | 0,33 | 0,05 |
| 2025T1 | 278 | 0,06 | 0,39 | 0,10 | 0,21 | 0,11 | 0,46 |
| 2025T2 | 290 | −0,01 | 0,95 | 0,00 | 0,98 | 0,03 | 0,86 |
| 2025T3 | 290 | 0,00 | 0,96 | −0,02 | 0,75 | −0,01 | 0,92 |
| 2025T4 | 301 | 0,04 | 0,63 | 0,10 | 0,24 | 0,10 | 0,53 |

- **Una arista cualquiera va de la líquida a la ilíquida el 52 % de las veces**, casi lo mismo que al azar.
- **2024 es la excepción parcial.** En 2024T3 el exceso es 0,29 y claro (p = 0,002), y la asimetría es positiva y significativa en 2024T2, T3 y T4. Durante 2024 la liquidez sí inclinó algo la balanza, sin llegar a dominar.
- **En la primera mitad de 2023 pasa lo contrario:** la asimetría es negativa, es decir, adelantaban un poco más las menos líquidas. El efecto no tiene un signo estable.

## 4. Comprobación sin PEPE

MIAX-085 encontró que el precio a saltos de PEPE ensucia el factor de mercado en 2024. Todo se repitió sin PEPE (fuera del factor y del grafo): **el veredicto es el mismo** con las dos medidas (exceso mediano de 0,03 y 0,05; 1 fold de 12 significativo en cada una).

La repetición dejó además un dato para MIAX-237, ya a 1 minuto. Aristas significativas antes de podar:

| Fold | Con PEPE | Sin PEPE |
|---|---|---|
| **2024T1** | **1234** | **326** |
| 2024T2 | 406 | 373 |
| 2024T3 | 300 | 269 |
| 2024T4 | 469 | 406 |
| 2025T1 | 710 | 687 |
| 2025T2 | 725 | 685 |
| 2025T3 | 722 | 685 |
| 2025T4 | 935 | 849 |

Casi todo lo raro de 2024T1 desaparece al quitar una sola moneda. En los demás trimestres el cambio es pequeño (del 3 % al 13 %, y ahí van incluidas las aristas de la propia PEPE).

## 5. Cómo leerlo

- **Responde a la dirección, no a la existencia.** Dice que las flechas no apuntan de líquida a ilíquida. No dice que las relaciones sean útiles para predecir ni que sean causales.
- **No descarta el efecto Epps.** El precio rancio dentro del minuto de una misma moneda lo mide MIAX-070 (D-61); aquí se comparan monedas entre sí.
- **El universo ya es líquido:** son las monedas más negociadas de cada trimestre. Con monedas mucho menos negociadas el resultado podría ser otro.
- La liquidez se mide en el mismo trimestre que las aristas. Es una descripción y no entra en ningún modelo, así que no hay fuga.
