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

> **Repetido en MIAX-246 (2026-12-26)**, sin las monedas de precio a saltos en el factor. La referencia D-54 cuadra: 2025T1 da **705 aristas**. Cambian 2023T1 y de 2024T1 a 2025T1; los otros seis trimestres salen idénticos.

| Fold | Aristas | Retardo 1 | Aristas a 5 min | Cota sup. | Cota inf. | % sup. | % inf. | % peso sup. | % peso inf. |
|---|---|---|---|---|---|---|---|---|---|
| 2023T1 | 672 | 612 | 56 | 120 | 116 | 17,9 | 17,3 | 16,6 | 15,9 |
| 2023T2 | 614 | 561 | 92 | 82 | 71 | 13,4 | 11,6 | 12,7 | 10,5 |
| 2023T3 | 471 | 418 | 64 | 54 | 54 | 11,5 | 11,5 | 11,3 | 11,3 |
| 2023T4 | 368 | 334 | 29 | 98 | 96 | 26,6 | 26,1 | 29,7 | 29,2 |
| 2024T1 | 325 | 273 | 150 | 68 | 57 | 20,9 | 17,5 | 21,6 | 18,5 |
| 2024T2 | 385 | 275 | 102 | 51 | 48 | 13,2 | 12,5 | 14,7 | 13,9 |
| 2024T3 | 280 | 246 | 21 | 43 | 41 | 15,4 | 14,6 | 14,7 | 13,8 |
| 2024T4 | 433 | 351 | 184 | 50 | 44 | 11,5 | 10,2 | 11,7 | 9,9 |
| 2025T1 | 705 | 610 | 165 | 112 | 94 | 15,9 | 13,3 | 16,0 | 12,2 |
| 2025T2 | 725 | 665 | 84 | 190 | 183 | 26,2 | 25,2 | 24,8 | 23,5 |
| 2025T3 | 722 | 665 | 104 | 167 | 157 | 23,1 | 21,7 | 22,7 | 21,1 |
| 2025T4 | 935 | 806 | 906 | 164 | 98 | 17,5 | 10,5 | 17,2 | 9,9 |

- **Mediana entre folds:** cota superior **16,7 %**, inferior **14,0 %**. Rango: del 10 % al 27 %, sin excepciones.
- **Agregado** (6635 aristas): superior 18,1 %, inferior 16,0 %.
- **2024T1 deja de ser una excepción.** Con PEPE en el factor tenía 1234 aristas y entre el 61 % y el 73 % eran compatibles con Epps; ahora tiene 325 y son entre el 18 % y el 21 %, como en los demás.
- En retardo 1 la mediana de `ratio` es **0,90**: la arista típica casi no se debilita cuando el seguidor opera mucho. En retardos 2 a 5 la mediana está entre 1,25 y 1,50.
- Solo el 14,4 % de las aristas de retardo 1 se ve también a 5 min. No basta para llamarlas espurias: al sumar 5 velas, un adelanto de un minuto se diluye. Por eso la cota inferior exige además el `ratio`.
- Las aristas marcadas pesan lo mismo que el resto (`|corr|` media 0,0145 frente a 0,0147).
- **Los seguidores marcados no son los ilíquidos:** los que más salen son SHIB (66), FET (48), DOGE (42), SNX (32), NEIRO (32) y RUNE (31). El umbral es por moneda (su propia mediana), así que lo que se mide es el minuto *tranquilo de esa moneda*, no la moneda poco líquida.

## 4. Conclusión

- **El lead-lag del grafo no es, en su mayoría, efecto Epps.** En un fold típico, entre un 10 % y un 27 % de las aristas cumple la regla, con mediana del 14 % al 17 %.
- **Lo raro de 2024T1 no era precio rancio, era PEPE.** El rebote de su precio, copiado a las demás a través del factor, también parece un adelanto de un minuto y pasaba por Epps (MIAX-237, [2024t1.md](2024t1.md)). Con el factor corregido ese trimestre es uno más.
- Este ticket **no cambia el grafo ni el pipeline**. Si se decide actuar, hay tres opciones, de menos a más agresiva, para decidir entre los tres en un ticket aparte:
  1. no hacer nada y citar la cota en la memoria (lo justifican la mediana del 14 % al 17 % y que la poda de D-58 ya recorta);
  2. quitar las aristas `lower` de cada fold, calculadas en train para no mirar el test;
  3. empezar los retardos en 2 o exigir que la arista se vea a 5 min, que también quitaría lead-lag real de un minuto.

## 5. Qué no responde

- **Efecto del ganador.** Las aristas se eligen en los mismos minutos de test donde se mide `ratio`, así que en aristas débiles el `ratio` es más ruidoso que con datos independientes (con 500 minutos por grupo, el error típico de una correlación ronda 0,045, del orden del peso de muchas aristas). Parte de la cota puede ser ruido y no precio rancio. Por eso es una **cota**, no una estimación.
- **No baja a datos tick.** Con tick se podría medir el retraso real de la última operación; Hayashi-Yoshida (D-60) queda listo para ese caso.
- **No mide la dirección por liquidez entre monedas**, que es la 217.
- La regla y sus umbrales (0,5 y la mediana de train) se fijaron antes de ver los datos y no se han ajustado.
