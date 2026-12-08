# Sensibilidad del grafo de lead-lag al factor elegido (MIAX-056)

## 1. Pregunta

Antes de buscar lead-lag se quita a cada moneda el movimiento común del mercado con un **factor** (Épica 3). Hay varias definiciones razonables de ese factor. La pregunta es si el **grafo de lead-lag** (qué aristas `i → j` salen, con qué signo y retardo, y qué monedas lideran) cambia según la definición elegida. Si cambia mucho, la conclusión del TFM depende de una elección arbitraria y hay que decirlo.

## 2. Método

- **Factores comparados** (todos de la Épica 3):

  | Nombre | Qué es | Decisión |
  |---|---|---|
  | `mean` | media simple de los retornos de cada minuto (**referencia**) | D-35 |
  | `pca` | primer componente principal de la matriz de correlación | D-36 |
  | `btc` | solo BTC como mercado | D-34 |
  | `loo_mean` | media sin la propia moneda | D-45 |
  | `lagged_mean` | media, quitando además el retraso respecto al mercado | D-46 |

- **Folds:** los 12 trimestres de prueba de D-37 (2023T1 a 2025T4). En cada uno, el factor se ajusta con los 12 meses de train y se aplica al trimestre de test sin reajustar (D-03), como en D-44 y D-54.
- **Grafo:** `lead_lag_pvalues` (retardos 1 a 5 min, `pooled` con 199 desfases, D-49), corrección FDR de Benjamini-Hochberg a `alpha = 0,05` (D-52) y `build_edges` sin umbral de peso (D-53).
- **Comparación con `mean`**, por fold:
  - `jaccard`: aristas comunes entre la unión de las dos listas (1 = mismo grafo, 0 = nada en común), contando el par ordenado `i → j`;
  - `sign_agreement` y `lag_agreement`: en las aristas comunes, fracción con el mismo signo y con el mismo retardo;
  - `weight_spearman`: correlación de rangos de los pesos `|corr|` en las aristas comunes;
  - `top_leaders_overlap`: cuántas de las 5 monedas con más aristas salientes coinciden.
- **Regla fijada antes de ver los datos** (parámetros de `study_factor_sensitivity`), sobre la mediana entre folds:
  - **insensible** si `jaccard >= 0,5` y `sign_agreement >= 0,9`;
  - **sensible** si `jaccard < 0,3`;
  - **parcialmente sensible** en medio.

  `btc` se informa aparte: D-42 ya mostró que deja mucho mercado sin quitar, y además su residuo de BTC es `NaN` (D-34), así que su grafo no puede tener aristas con BTC y su `jaccard` baja por construcción.

Ejecución: `python -m miax.eval factor-sensitivity` (41 min, 60 grafos). Tablas en `reports/tables/factor_sensitivity_folds.csv` y `factor_sensitivity_summary.csv`.

## 3. Resultados

Medianas entre los 12 folds:

> **Repetido en MIAX-231 (2026-12-08) con la caché completa.** La primera ejecución usó una caché incompleta (CLAUDE.md §11), con 17–32 monedas por fold; esta tiene 32–39. Entre paréntesis, las aristas de `mean` y el Jaccard de la primera ejecución.

| Factor | Aristas | Jaccard | Mismo signo | Mismo retardo | Spearman de pesos | Líderes en común (de 5) | Veredicto |
|---|---|---|---|---|---|---|---|
| `mean` | 630 (285) | 1 | 1 | 1 | 1 | 5 | referencia |
| `pca` | 650 | 0,85 (0,85) | 0,994 | 0,986 | 0,93 | 4 | **insensible** |
| `loo_mean` | 630,5 | 0,87 (0,91) | 0,997 | 0,990 | 0,93 | 4 | **insensible** |
| `lagged_mean` | 563,5 | 0,68 (0,81) | 0,971 | 0,964 | 0,77 | 3 | **insensible** |
| `btc` | 884 | 0,34 (0,40) | 0,71 | 0,79 | 0,20 | 1 | parcialmente sensible |

Por fold, el `jaccard` frente a `mean` queda:

- `pca`: entre 0,73 (2024T2) y 0,90 (2024T1);
- `loo_mean`: entre 0,75 (2024T2) y 0,95 (2025T4);
- `lagged_mean`: entre 0,57 (2024T2) y 0,93 (2024T1). Es la que más se aparta;
- `btc`: entre 0,21 (2024T3) y 0,53 (2025T4). Su acuerdo de signo baja a 0,28 en 2024T1.

El tamaño del grafo cambia mucho entre trimestres: con `mean` va de 300 aristas (2024T3) a 1234 (2024T1). Los cinco factores siguen esa misma evolución.

## 4. Conclusión

- **Entre los factores de mercado, el grafo no depende de la elección.** Media, PCA y media sin la propia moneda comparten el 85–87 % de las aristas, con el mismo signo en más del 99 % de las comunes y casi los mismos líderes. Elegir uno u otro no cambia las conclusiones de la Épica 4.
- **Usar solo BTC como mercado sí cambia el grafo**: comparte el 34 % de las aristas, el signo coincide solo en el 71 % de las comunes y los líderes son otros. Es coherente con D-42: BTC deja sin quitar buena parte del movimiento común, y el grafo recoge entonces otra cosa.
- **`lagged_mean` es la variante que más se separa**, y con la caché completa más que antes: 0,68 de mediana (0,81 con la caché incompleta) y 0,57 en 2024T2. Sigue por encima del umbral de la regla, pero indica que **una parte apreciable de las aristas de la media es retraso respecto al mercado** y no lead-lag entre monedas, sobre todo con las recién llegadas al universo, que faltaban en la primera ejecución. Refuerza el control D-39 (b): todo grafo que se presente lleva sus dos versiones, con y sin ese retraso.
- **Para la memoria:** la elección entre media y PCA es inocua para el grafo. Lo que sí importa es quitar el mercado entero y no solo BTC.

## 5. Qué no responde

- No elige el factor definitivo: es decisión del equipo (y del tutor).
- No mira el grafo podado (068) ni su estabilidad entre ventanas (Épica 6).
- Usa los trimestres de test por coste; el grafo de verdad se construye con el train de cada fold (D-05, MIAX-137).
