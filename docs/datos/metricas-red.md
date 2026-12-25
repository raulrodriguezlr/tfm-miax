# Métricas de red del grafo de lead-lag (MIAX-073)

## 1. Pregunta

Con el grafo de cada trimestre ya podado (D-58), **qué monedas son las que más adelantan a otras**, si ese liderazgo se repite entre trimestres o rota, y cómo es la red en conjunto: cuántas relaciones van en los dos sentidos y si unas pocas monedas lo adelantan todo.

## 2. Método

**Grafo:** el de D-54 en los 12 folds de D-37 (test de 2023T1 a 2025T4, train de 12 meses): factor media ajustado en train y aplicado al test, `fold_edges` (056) y `prune_edges` con los valores por defecto de D-58 (suelo 0,010 y 8 entrantes). Convención D-47/D-53: la arista `i → j` dice que `i` adelanta a `j`, con peso `|corr|`.

**Por moneda** (`node_metrics` en `miax.graph.network`):

| Métrica | Qué mide |
|---|---|
| `out_degree`, `in_degree` | a cuántas monedas adelanta y cuántas la adelantan |
| `out_strength`, `in_strength` | lo mismo sumando `\|corr\|`; es la medida principal, porque contar aristas se satura con la poda (máximo 8 entrantes) |
| `net_strength` | salida menos entrada: positiva, más líder que seguidora |
| `influence` | PageRank ponderado sobre el grafo **invertido** (`damping` 0,85): una moneda influye si adelanta a monedas que a su vez adelantan a otras |
| `reciprocity` | qué parte de sus aristas salientes tiene también la arista contraria |
| `rank_out` | puesto por `out_strength` en su trimestre (empates por nombre) |

**Por trimestre** (`graph_metrics`): densidad (aristas / N·(N−1)), monedas aisladas, reciprocidad global (fracción de aristas cuya contraria también existe), Gini de la fuerza de salida (0 si todas adelantan igual; (N−1)/N si una sola lo adelanta todo), líder y su cuota de la fuerza de salida total.

**Tabla de influyentes** (`summarize_leaders`): para cada moneda, en cuántos trimestres está, en cuántos entra en el top 5 por fuerza de salida (`n_top`) y las medianas de fuerza neta, influencia y puesto.

```bash
python -m miax.eval network-metrics            # 12 folds, unos 10 min
```

Tablas en `reports/tables/network_{nodes,folds,leaders}.csv` (no se versionan).

## 3. Resultados

Caché completa (D-59), 2026-12-09. 2025T1 da 39 monedas y 278 aristas, como D-54 y D-58.

### 3.1. La red en cada trimestre

| Fold | Monedas | Aristas | Densidad | Reciprocidad | Gini salida | Líder | Cuota del líder |
|---|---|---|---|---|---|---|---|
| 2023T1 | 38 | 265 | 0,19 | 0,23 | 0,57 | RUNE | 11 % |
| 2023T2 | 38 | 292 | 0,21 | 0,27 | 0,54 | CFX | 12 % |
| 2023T3 | 39 | 273 | 0,18 | 0,27 | 0,49 | SHIB | 11 % |
| 2023T4 | 32 | 190 | 0,19 | 0,23 | 0,50 | SHIB | 15 % |
| **2024T1** | 38 | 297 | 0,21 | 0,28 | **0,61** | **PEPE** | **25 %** |
| 2024T2 | 37 | 219 | 0,16 | 0,26 | 0,47 | PEPE | 9 % |
| 2024T3 | 37 | 180 | 0,14 | 0,27 | 0,47 | PEPE | 12 % |
| 2024T4 | 37 | 229 | 0,17 | 0,34 | 0,40 | PEPE | 9 % |
| 2025T1 | 39 | 278 | 0,19 | 0,31 | 0,39 | AAVE | 7 % |
| 2025T2 | 39 | 290 | 0,20 | 0,27 | 0,53 | BNB | 10 % |
| 2025T3 | 38 | 290 | 0,21 | 0,31 | 0,53 | FET | 11 % |
| 2025T4 | 38 | 301 | 0,21 | 0,31 | 0,51 | PEPE | 12 % |

### 3.2. Monedas más influyentes (top 5 por fuerza de salida)

| Moneda | Trimestres en el universo | Veces en el top 5 | Fuerza neta (mediana) | Puesto (mediana) |
|---|---|---|---|---|
| ETH | 12 | **7** | +0,117 | 5 |
| PEPE | 8 | **5** (líder en 5) | +0,153 | **1** |
| SHIB | 11 | 4 | +0,112 | 9 |
| BTC | 12 | 2 | +0,091 | 9,5 |
| PEOPLE | 4 | 2 | +0,063 | 5,5 |
| BNB, AAVE, RUNE, LINK, ARB | 9 a 12 | 2 | de +0,001 a −0,055 | 17 a 31 |

Puesto de BTC por trimestre: 17, 10, 9, 10, 6, 10, 4, 9, 15, 9, 3 y 15. Puesto de ETH: 13, 17, 4, 7, 4, 3, 2, 5, 12, 5, 11 y 4.

## 4. Lectura

- **El liderazgo rota.** El líder cambia casi cada trimestre (RUNE, CFX, SHIB, PEPE, AAVE, BNB, FET) y el top 3 apenas se repite. Ninguna moneda manda en los 12.
- **ETH es la líder más constante:** está en el top 5 en 7 de 12 trimestres y casi siempre tiene fuerza neta positiva. **PEPE** es la más intensa cuando está en el universo: líder en 5 de sus 8 trimestres, todos seguidos de 2024T1 a 2024T4 más 2025T4.
- **BTC no lidera el grafo residualizado:** solo entra 2 veces en el top 5, con un puesto mediano de 9,5, el mismo que mide la 072 por su lado. En crudo, según la 072, BTC solo lidera en 2023T1 y está entre los 5 primeros hasta 2023T3: lo que BTC aporta es sobre todo el factor común, y al quitarlo no queda un BTC que adelante a todos.
- **Pocas relaciones son de ida y vuelta:** la reciprocidad global va de 0,23 a 0,34 (mediana por moneda 0,25). Tres de cada cuatro aristas van en un solo sentido, así que el grafo tiene dirección.
- **El liderazgo está concentrado pero no en una sola moneda:** Gini de 0,39 a 0,61 y el líder se lleva entre el 7 % y el 25 % de la fuerza de salida.
- **2024T1 es otra vez la excepción:** el Gini más alto (0,61) y PEPE con el 25 % de toda la fuerza de salida. Es el trimestre que la 070 marcó con un 61 a 73 % de aristas compatibles con efecto Epps, así que parte de ese liderazgo puede ser precio rancio de los seguidores. **Aclarado en MIAX-237:** es el rebote de precio de PEPE, que entra en el factor y se copia a las demás; no debe contarse como lead-lag. Ver [2024t1.md](2024t1.md).
- **Las tres medidas de liderazgo cuentan lo mismo:** la correlación de Spearman entre fuerza de salida e influencia es 0,89, y con la fuerza neta 0,74 y 0,76. La fuerza de salida basta para ordenar; la influencia añade poco.

## 5. Qué no responde

- **No descuenta las aristas compatibles con Epps** (D-61) ni da la versión sin retraso respecto al mercado (D-39 b). En 2024T1 esto pesa; en el resto la cota de Epps es del 10 al 27 %.
- **No dice si el liderazgo se puede aprovechar:** que ETH adelante a otras en 7 trimestres no implica que se pueda operar; eso lo responden los modelos y el test económico (Épicas 7 a 10).
- **La estabilidad del grafo entre trimestres** se mide con más cuidado en la Épica 6.
- Las métricas dependen de la poda (D-58): con otro suelo o máximo de entrantes cambian los grados y las fuerzas. No se ha medido cuánto cambia el orden de los líderes.

## 6. Figura de memoria (MIAX-076)

Una sola figura con tres paneles, que dibuja el grafo de D-54 con la poda de D-58 (convención D-47: la flecha va de quien adelanta a quien sigue).

- **(a) Grafo del trimestre** (por defecto 2025T1). Las monedas van en círculo, BTC arriba y luego por categoría; el área de cada nodo es su fuerza de salida y el color, su categoría. Cada arista es una flecha, más gruesa y opaca cuanto mayor es `|corr|`; roja si la correlación es positiva y azul si es negativa, los mismos colores que en (b). Las monedas sin ninguna arista salen huecas, y las 5 primeras por `rank_out` llevan la etiqueta en negrita.
- **(b) Matriz de adyacencia** del mismo trimestre y en el mismo orden: fila = quien adelanta, columna = quien sigue, color = correlación con signo. Blanco es "sin arista", no un dato que falta.
- **(c) Liderazgo en los 12 folds de D-37.** Puesto por fuerza de salida de las monedas que entran en el top 5 en algún fold; las celdas del top 5 llevan recuadro y el gris indica que la moneda no estaba en el universo de ese trimestre.

Se genera con:

```bash
python -m miax.viz lead-lag-graph --test 2025-01-01 [--nodes-table reports/tables/network_nodes.csv] [--rebuild]
```

Criterio de top (como en 073): si la tabla trae `out_strength`, una moneda con `out_strength <= 0` no cuenta como top aunque su puesto sea bajo.

Sin `--nodes-table` calcula las métricas de los 12 folds (unos 10 minutos). Escribe `reports/figures/lead_lag_graph_2025-01-01_1m.png` y `.pdf`, y la tabla por moneda del fold en `reports/tables/lead_lag_graph_2025-01-01_1m.csv`.

**Resultado (2025T1, caché completa, 2026-12-11):** 39 monedas y 278 aristas, las mismas que D-54 y D-58; BNB es la única moneda aislada. Las cinco que más adelantan, en negrita en (a), son AAVE, BOME, PEOPLE, HBAR y ORDI. En (c) salen 40 de las 90 monedas que pasan por algún fold: el liderazgo rota tanto que casi la mitad entra alguna vez en el top 5, y solo ETH (7 veces), PEPE (5) y SHIB (4) repiten a menudo. La tabla de los 12 folds coincide con la de §3.
