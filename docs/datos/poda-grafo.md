# Umbral de peso y poda del grafo de lead-lag (MIAX-068)

## 1. Pregunta

Tras la corrección FDR (D-52) y la lista de aristas (D-53), el grafo de lead-lag deja pasar más o menos **la mitad de los pares ordenados** y casi todos con pesos minúsculos (`|corr|` de 0,01). Así, casi todo conecta con todo, y el modelo de la Épica 8 necesita vecindarios acotados. Además, el tamaño del grafo cambia mucho entre trimestres (en 056, de 140 a 692 aristas), así que un corte que solo mire el peso daría grafos muy distintos según el fold.

La pregunta es **qué aristas significativas se quitan, y con qué valores**, sin elegirlos mirando los periodos con los que se evaluará el modelo.

## 2. Método

- **Poda** (`prune_edges` en `miax.graph.prune`), sobre la salida de `build_edges` y en este orden:
  1. **suelo de peso**: se quita toda arista con `|corr| < min_abs_corr` (el límite se queda);
  2. **máximo de entrantes por nodo**: cada moneda conserva como mucho sus `max_in_degree` aristas entrantes de mayor peso (en empate, la de `source` menor). En el GNN cada nodo agrega lo que le llega de sus vecinos, así que acotar lo que entra deja el vecindario de cada nodo del mismo tamaño sea cual sea el fold.

  Las aristas recíprocas no se tocan (las mide 073), y un nodo puede quedar sin entrantes.
- **Grafo de partida:** el de 056 y D-54: factor media ajustado en los 12 meses de train y aplicado al trimestre de test (D-03), `lead_lag_pvalues` por defecto (retardos 1–5, `pooled` con 199 desfases), BH a 0,05 y `build_edges` sin umbral.
- **Rejilla:** `min_abs_corr` en {0; 0,01; 0,015; 0,02} × `max_in_degree` en {3, 5, 8, sin límite}.
- **Datos de calibración:** los cuatro trimestres de **2022** (`CALIBRATION_TESTS`), cada uno con su train de 12 meses. Ningún fold de D-37 los usa como test (sus tests van de 2023T1 a 2025T4), así que los valores por defecto no se eligen con los periodos en los que se evaluará el modelo.
- **Regla fijada antes de ver los datos** (`choose_pruning`), sobre las medianas entre los trimestres de calibración:
  - candidata si la **densidad** (aristas / `N·(N−1)`) es **≤ 0,20** y al menos el **90 %** de los nodos conserva **alguna arista entrante**;
  - de las candidatas, la **menos agresiva**: la que deja más aristas; en empate, menor suelo y después mayor máximo de entrantes.
- **Descripción:** con la rejilla entera, los 12 folds de D-37, solo para describir; **no se usan para elegir**.

Ejecución:

```bash
python -m miax.eval prune-study                                   # calibración, 2022
python -m miax.eval prune-study --prefix folds --tests 2023-01-01 2023-04-01 2023-07-01 2023-10-01 2024-01-01 2024-04-01 2024-07-01 2024-10-01 2025-01-01 2025-04-01 2025-07-01 2025-10-01   # 12 folds (unos 14 min)
```

Tablas en `reports/tables/prune_{prefix}_folds.csv` y `prune_{prefix}_summary.csv` (no se versionan).

> **Recalibrado en MIAX-231 (2026-12-08).** La primera versión de este estudio se ejecutó con una caché incompleta (CLAUDE.md §11): faltaban las monedas recién llegadas al universo, y los folds tenían 29–35 monedas. Con la caché completa (32–39 monedas por fold), **la misma regla y los mismos trimestres de calibración** eligen **suelo 0,010** (antes 0,015) con el mismo máximo de 8 entrantes. Las tablas siguientes son las de la caché completa. Los valores no se eligen mirando los folds de evaluación: el cambio sale solo de corregir los datos de 2022.

## 3. Calibración (2022)

Grafo sin podar: 39 monedas de mediana y 742,5 aristas, densidad mediana **0,50**. Medianas de los cuatro trimestres:

| Suelo | Máx. entrantes | Aristas | Densidad | Con entrantes | Aislados | Peso conservado |
|---|---|---|---|---|---|---|
| 0 | sin límite | 742,5 | 0,497 | 100 % | 0 % | 100 % |
| 0 | 5 | 195 | 0,132 | 100 % | 0 % | 40 % |
| 0 | 8 | 309 | 0,208 | 100 % | 0 % | 56 % |
| 0,01 | 5 | 189,5 | 0,128 | 100 % | 0 % | 40 % |
| **0,01** | **8** | **288,5** | **0,195** | **100 %** | **0 %** | **55 %** |
| 0,01 | sin límite | 565,5 | 0,381 | 100 % | 0 % | 88 % |
| 0,015 | 8 | 216 | 0,145 | 96 % | 0 % | 47 % |
| 0,015 | sin límite | 327,5 | 0,215 | 96 % | 0 % | 66 % |
| 0,02 | 8 | 148 | 0,097 | 86 % | 8 % | 36 % |

(La tabla completa tiene las 16 combinaciones.)

**Elegida: suelo 0,010 y como mucho 8 entrantes por nodo.** Es la candidata que más aristas conserva. Sin suelo, 8 entrantes dejan una densidad del 20,8 %, justo por encima del 20 %; sin máximo de entrantes, el suelo 0,010 deja el 38 %. Son los valores por defecto de `prune_edges`.

## 4. Cómo quedan los 12 folds de D-37 (solo descripción)

| Fold | Monedas | Aristas sin podar | Densidad sin podar | Aristas podadas | Densidad | Con entrantes | Aislados | Peso conservado |
|---|---|---|---|---|---|---|---|---|
| 2023T1 | 38 | 646 | 0,459 | 265 | 0,188 | 100 % | 0 % | 54 % |
| 2023T2 | 38 | 614 | 0,437 | 292 | 0,208 | 100 % | 0 % | 59 % |
| 2023T3 | 39 | 471 | 0,318 | 273 | 0,184 | 100 % | 0 % | 67 % |
| 2023T4 | 32 | 368 | 0,371 | 190 | 0,192 | 100 % | 0 % | 62 % |
| 2024T1 | 38 | 1234 | 0,878 | 297 | 0,211 | 100 % | 0 % | 37 % |
| 2024T2 | 37 | 406 | 0,305 | 219 | 0,164 | 100 % | 0 % | 64 % |
| 2024T3 | 37 | 300 | 0,225 | 180 | 0,135 | 89 % | 3 % | 69 % |
| 2024T4 | 37 | 469 | 0,352 | 229 | 0,172 | 95 % | 0 % | 60 % |
| 2025T1 | 39 | 710 | 0,479 | 278 | 0,188 | 97 % | 3 % | 51 % |
| 2025T2 | 39 | 725 | 0,489 | 290 | 0,196 | 97 % | 0 % | 52 % |
| 2025T3 | 38 | 722 | 0,514 | 290 | 0,206 | 100 % | 0 % | 54 % |
| 2025T4 | 38 | 935 | 0,665 | 301 | 0,214 | 100 % | 0 % | 46 % |
| **Mediana** | 38 | 630 | 0,448 | 275,5 | **0,190** | **100 %** | 0 % | 57 % |

- **El grafo deja de ser una malla:** la densidad baja de 0,45 a 0,19 de mediana y se mueve entre 0,14 y 0,21 en todos los folds. Es estable: lo fija sobre todo el máximo de entrantes.
- **Ya no hay fragilidad en 2024.** Con la caché incompleta y el suelo 0,015, 2024T3 dejaba sin entrantes al 41 % de las monedas y aislaba al 24 %. Con la caché completa y el suelo 0,010, el peor fold (2024T3) deja el 89 % de las monedas con entrantes y aísla al 3 %. **El suelo frágil era, sobre todo, un efecto de la caché incompleta**; no hace falta un suelo relativo.
- **2024T1 es raro sin podar:** densidad 0,88 (1234 aristas de 1406 pares). La poda lo deja en 0,21, como los demás, pero podar no quita las aristas falsas, solo limita cuántas quedan. La causa es PEPE dentro del factor (MIAX-237, [2024t1.md](2024t1.md)): sin ella son 326 aristas.
- **No se reelige con estos datos:** los folds de evaluación solo describen.

## 5. Qué no responde

- No mide qué monedas lideran ni la reciprocidad (073), ni fija el formato `B → C` (074).
- Se calcula sobre el trimestre de test, como 056 y D-54. El grafo de verdad se construye con el train de cada fold (D-05, MIAX-137): con 12 meses hay más potencia y más aristas significativas, así que en 137 conviene **repetir esta descripción** sobre el train. Si allí el suelo sigue aislando nodos, una alternativa es un suelo **relativo** (por ejemplo, un cuantil de los pesos del fold) en lugar del absoluto, en un ticket aparte. Con la caché completa no hace falta (ver §4).
- La regla mira la estructura del grafo, no su utilidad para predecir: si el máximo de entrantes debe ser 5 u 8 para el modelo lo dirá la Épica 8.
