# Control del efecto Epps y de la microestructura (MIAX-070)

## 1. Pregunta

El grafo de lead-lag (D-47, D-52, D-53) se calcula con retornos de 1 minuto sobre el **cierre de cada vela**, que es el precio de la **última operación de ese minuto**. Si la moneda que sigue (`j`) opera poco, su última operación del minuto puede caer a las :10 en vez de a las :59. Lo que se mueve el mercado entre :10 y :59 no entra en su cierre: aparece en su retorno del minuto siguiente. Así `corr(e_i(t−1), e_j(t))` sale positiva **sin lead-lag real**, solo por precio rancio dentro del minuto (efecto Epps).

La pregunta es **cuántas aristas del grafo pueden ser este artefacto**: una cota, no una corrección.

Los minutos **sin ninguna operación** ya no son problema: son `NO_TRADES`, inválidos (D-18), y el retorno que cruza el hueco se descarta. Por eso el artefacto que queda es **de retardo 1** y de segundos.

Diferencia con MIAX-217: la 217 mira si la *dirección* de las aristas sigue a la liquidez entre monedas. Aquí se mira el *mecanismo* arista a arista.

## 2. Método

Para cada arista `i → j` con retardo `ℓ` de cada fold (`miax.eval.epps_control`):

1. **¿Se debilita cuando el seguidor opera mucho?** (`follower_activity_split`). Se separan los minutos `t` según las operaciones de `j` en la vela que cierra en `t−1`, que es la que fija el precio de partida de `e_j(t)` y ya se conoce en `t`. Si `j` opera mucho, su cierre es reciente y no hay precio rancio. Se recalcula la correlación de la arista en los dos grupos (`corr_low`, `corr_high`) sobre los mismos residuos escalados por volatilidad pasada que usa `lead_lag_pvalues`, y `ratio = corr_high / corr_low`.
   - El umbral de "mucho" es la **mediana de operaciones por minuto de `j` en train** (`activity_thresholds`, minutos con operaciones). No se mira el test.
   - `ratio` es `NaN` (y la arista no se clasifica) si algún grupo tiene menos de 500 minutos, si `|corr_low| < 0,001` o si los dos grupos tienen signo distinto.
2. **¿Sobrevive a 5 minutos?** (`horizon_survival`). Se repite el grafo con retornos de 5 min (factor media ajustado en train a 5 min, `lead_lag_pvalues` con retardo 1, BH 0,05). Sobrevive si el mismo par `i → j` es arista a 5 min con el mismo signo.

**Regla fijada antes de ver los datos** (`classify_epps`):

- **cota superior** (`upper`): retardo 1 y `ratio < 0,5` (pierde más de la mitad de la fuerza cuando el seguidor opera mucho);
- **cota inferior** (`lower`): lo anterior y además **no** sobrevive a 5 min.

Se reportan en número de aristas y en peso `|corr|`.

**Grafo de partida:** el de 056 y D-54: los 12 folds de D-37 (test 2023T1 a 2025T4, train de 12 meses), factor media ajustado en train y aplicado al test, `lead_lag_pvalues` por defecto (retardos 1 a 5, `pooled`, 199 desfases), BH 0,05, sin poda.

Ejecución:

```bash
python -m miax.eval epps-control                      # 12 folds, unos 10 min
python -m miax.eval epps-control --tests 2025-01-01   # solo el fold de D-54
```

Tablas en `reports/tables/epps_folds.csv` y `epps_edges.csv` (no se versionan).

## 3. Resultados

Caché completa (D-59), 2026-12-08. La referencia D-54 cuadra: 2025T1 da **710 aristas**.

| Fold | Aristas | Retardo 1 | Aristas a 5 min | Cota sup. | Cota inf. | % sup. | % inf. | % peso sup. | % peso inf. |
|---|---|---|---|---|---|---|---|---|---|
| 2023T1 | 646 | 587 | 41 | 107 | 103 | 16,6 | 15,9 | 15,4 | 14,7 |
| 2023T2 | 614 | 561 | 92 | 82 | 71 | 13,4 | 11,6 | 12,7 | 10,5 |
| 2023T3 | 471 | 418 | 64 | 54 | 54 | 11,5 | 11,5 | 11,3 | 11,3 |
| 2023T4 | 368 | 334 | 29 | 98 | 96 | 26,6 | 26,1 | 29,7 | 29,2 |
| **2024T1** | **1234** | 1199 | 269 | **906** | **758** | **73,4** | **61,4** | **77,4** | **53,6** |
| 2024T2 | 406 | 293 | 103 | 46 | 44 | 11,3 | 10,8 | 12,0 | 11,5 |
| 2024T3 | 300 | 265 | 26 | 53 | 50 | 17,7 | 16,7 | 16,8 | 15,6 |
| 2024T4 | 469 | 377 | 180 | 51 | 48 | 10,9 | 10,2 | 11,2 | 10,3 |
| 2025T1 | 710 | 613 | 170 | 108 | 91 | 15,2 | 12,8 | 15,4 | 11,8 |
| 2025T2 | 725 | 665 | 84 | 190 | 183 | 26,2 | 25,2 | 24,8 | 23,5 |
| 2025T3 | 722 | 665 | 104 | 167 | 157 | 23,1 | 21,7 | 22,7 | 21,1 |
| 2025T4 | 935 | 806 | 906 | 164 | 98 | 17,5 | 10,5 | 17,2 | 9,9 |

- **Mediana entre folds:** cota superior **17,1 %**, inferior **14,4 %**. Rango sin 2024T1: 10 % a 27 %.
- **Agregado** (7600 aristas): superior 26,7 %, inferior 23,1 %; **sin 2024T1**, 17,6 % y 15,6 %.
- En retardo 1 la mediana de `ratio` es **0,76**: la arista típica se debilita algo cuando el seguidor opera mucho, pero no desaparece. En retardos 2 a 5 la mediana está entre 1,25 y 1,47.
- Solo el 14,7 % de las aristas de retardo 1 se ve también a 5 min. No basta para llamarlas espurias: al sumar 5 velas, un adelanto de un minuto se diluye. Por eso la cota inferior exige además el `ratio`.
- Las aristas marcadas pesan lo mismo que el resto (`|corr|` media 0,0159 frente a 0,0158).
- **Los seguidores marcados no son los ilíquidos:** los que más salen son DOGE (63), FET (61), SHIB (55), LDO (54), OP (51), ETH (43) y XRP (41). El umbral es por moneda (su propia mediana), así que lo que se mide es el minuto *tranquilo de esa moneda*, no la moneda poco líquida.

## 4. Conclusión

- **El lead-lag del grafo no es, en su mayoría, efecto Epps.** En un fold típico, entre un 10 % y un 27 % de las aristas cumple la regla, con mediana del 14 % al 17 %.
- **2024T1 es la excepción, y la causa es PEPE (MIAX-237):** sin ella en el factor, las aristas compatibles bajan al 18-21 %, como en los demás trimestres. Ver [2024t1.md](2024t1.md). Lo que sigue es lo que se veía con PEPE dentro: el 61 % al 73 % de sus aristas son compatibles con Epps. Es el mismo fold que en MIAX-231 salía con densidad 0,88 sin podar (1234 aristas de 1406 pares). Lo que lo infla es, sobre todo, precio rancio de retardo 1, no lead-lag de minutos. Conviene tenerlo en cuenta en 073 y 137.
- Este ticket **no cambia el grafo ni el pipeline**. Si se decide actuar, hay tres opciones, de menos a más agresiva, para decidir entre los tres en un ticket aparte:
  1. no hacer nada y citar la cota en la memoria (lo justifican la mediana del 14 % al 17 % y que la poda de D-58 ya recorta);
  2. quitar las aristas `lower` de cada fold, calculadas en train para no mirar el test;
  3. empezar los retardos en 2 o exigir que la arista se vea a 5 min, que también quitaría lead-lag real de un minuto.

## 5. Qué no responde

- **Efecto del ganador.** Las aristas se eligen en los mismos minutos de test donde se mide `ratio`, así que en aristas débiles el `ratio` es más ruidoso que con datos independientes (con 500 minutos por grupo, el error típico de una correlación ronda 0,045, del orden del peso de muchas aristas). Parte de la cota puede ser ruido y no precio rancio. Por eso es una **cota**, no una estimación.
- **No baja a datos tick.** Con tick se podría medir el retraso real de la última operación; Hayashi-Yoshida (D-60) queda listo para ese caso.
- **No mide la dirección por liquidez entre monedas**, que es la 217.
- La regla y sus umbrales (0,5 y la mediana de train) se fijaron antes de ver los datos y no se han ajustado.
