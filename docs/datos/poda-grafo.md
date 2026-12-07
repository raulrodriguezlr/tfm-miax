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

## 3. Calibración (2022)

Grafo sin podar: entre 31 y 33 monedas, de 451 a 576 aristas, densidad mediana **0,55**. Medianas de los cuatro trimestres:

| Suelo | Máx. entrantes | Aristas | Densidad | Con entrantes | Aislados | Peso conservado |
|---|---|---|---|---|---|---|
| 0 | sin límite | 564,5 | 0,552 | 100 % | 0 % | 100 % |
| 0 | 5 | 160 | 0,161 | 100 % | 0 % | 42 % |
| 0 | 8 | 253 | 0,255 | 100 % | 0 % | 59 % |
| 0,01 | 8 | 242,5 | 0,238 | 100 % | 0 % | 58 % |
| 0,015 | 5 | 132 | 0,129 | 100 % | 0 % | 37 % |
| **0,015** | **8** | **182,5** | **0,179** | **100 %** | **0 %** | **48 %** |
| 0,015 | sin límite | 277 | 0,271 | 100 % | 0 % | 69 % |
| 0,02 | sin límite | 169,5 | 0,166 | 94 % | 0 % | 49 % |

(La tabla completa tiene las 16 combinaciones.)

**Elegida: suelo 0,015 y como mucho 8 entrantes por nodo.** Es la candidata que más aristas conserva. Sin el máximo de entrantes, el suelo 0,015 deja una densidad del 27 %; sin el suelo, 8 entrantes dejan el 26 %. Son los valores por defecto de `prune_edges`.

## 4. Cómo quedan los 12 folds de D-37 (solo descripción)

| Fold | Monedas | Aristas sin podar | Densidad sin podar | Aristas podadas | Densidad | Con entrantes | Aislados | Peso conservado |
|---|---|---|---|---|---|---|---|---|
| 2023T1 | 29 | 387 | 0,477 | 121 | 0,149 | 83 % | 0 % | 48 % |
| 2023T2 | 32 | 477 | 0,481 | 180 | 0,181 | 100 % | 0 % | 52 % |
| 2023T3 | 31 | 405 | 0,435 | 160 | 0,172 | 97 % | 3 % | 56 % |
| 2023T4 | 29 | 294 | 0,362 | 80 | 0,099 | 93 % | 3 % | 41 % |
| 2024T1 | 33 | 288 | 0,273 | 50 | 0,047 | 70 % | 9 % | 27 % |
| 2024T2 | 33 | 378 | 0,358 | 76 | 0,072 | 70 % | 12 % | 33 % |
| 2024T3 | 29 | 209 | 0,257 | 53 | 0,065 | 59 % | 24 % | 38 % |
| 2024T4 | 29 | 287 | 0,353 | 51 | 0,063 | 69 % | 14 % | 28 % |
| 2025T1 | 33 | 520 | 0,492 | 153 | 0,145 | 88 % | 6 % | 43 % |
| 2025T2 | 34 | 655 | 0,584 | 193 | 0,172 | 97 % | 0 % | 44 % |
| 2025T3 | 34 | 583 | 0,520 | 182 | 0,162 | 100 % | 0 % | 48 % |
| 2025T4 | 35 | 810 | 0,681 | 229 | 0,192 | 100 % | 0 % | 44 % |
| **Mediana** | 32,5 | 396 | 0,456 | 137 | **0,147** | **90,5 %** | 3 % | 43 % |

- **El grafo deja de ser una malla:** la densidad baja de 0,46 a 0,15 de mediana y no pasa de 0,19 en ningún fold.
- **El límite de 8 entrantes se porta igual en todos los folds:** por sí solo deja densidades de 0,20 a 0,28 y ningún nodo sin entrantes salvo en 2024T3 (90 %).
- **El suelo de peso es la parte frágil.** En los cuatro trimestres de **2024** las correlaciones son más bajas y el suelo 0,015 deja sin entrantes al 30–41 % de las monedas (hasta un 24 % aisladas en 2024T3). En la mediana de los 12 folds la regla sigue cumpliéndose (0,147 y 90,5 %), pero justo. Un suelo absoluto no se adapta al régimen; el máximo de entrantes, sí.
- **No se reelige con estos datos:** cambiar los valores después de ver los folds de evaluación sería justo lo que la calibración con 2022 quería evitar.

## 5. Qué no responde

- No mide qué monedas lideran ni la reciprocidad (073), ni fija el formato `B → C` (074).
- Se calcula sobre el trimestre de test, como 056 y D-54. El grafo de verdad se construye con el train de cada fold (D-05, MIAX-137): con 12 meses hay más potencia y más aristas significativas, así que en 137 conviene **repetir esta descripción** sobre el train. Si allí el suelo sigue aislando nodos, una alternativa es un suelo **relativo** (por ejemplo, un cuantil de los pesos del fold) en lugar del absoluto. Sería un ticket aparte.
- La regla mira la estructura del grafo, no su utilidad para predecir: si el máximo de entrantes debe ser 5 u 8 para el modelo lo dirá la Épica 8.
