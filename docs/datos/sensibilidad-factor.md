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

Ejecución: `python -m miax.eval factor-sensitivity` (41 min la primera vez, 77 min en la última con otros estudios a la vez; 60 grafos). Tablas en `reports/tables/factor_sensitivity_folds.csv` y `factor_sensitivity_summary.csv`.

## 3. Resultados

Medianas entre los 12 folds:

> **Repetido en MIAX-246 (2026-12-26)**, sin las monedas de precio a saltos en el factor media y sus variantes. **El PCA no se ha tocado y sigue llevando a PEPE en 2024**, así que ahora compara dos cosas a la vez: otra forma de calcular el mercado, y un mercado con PEPE o sin ella. Entre paréntesis, las cifras de la MIAX-231, con PEPE en todos los factores.

| Factor | Aristas | Jaccard | Mismo signo | Mismo retardo | Spearman de pesos | Líderes en común (de 5) | Veredicto |
|---|---|---|---|---|---|---|---|
| `mean` | 542,5 (630) | 1 | 1 | 1 | 1 | 5 | referencia |
| `pca` | 650 (650) | 0,82 (0,85) | 0,994 | 0,989 | 0,91 | 4 | **insensible** |
| `loo_mean` | 564,5 (630,5) | 0,87 (0,87) | 0,997 | 0,990 | 0,93 | 3,5 | **insensible** |
| `lagged_mean` | 533,5 (563,5) | 0,67 (0,68) | 0,971 | 0,959 | 0,78 | 3 | **insensible** |
| `btc` | 884 (884) | 0,32 (0,34) | 0,71 | 0,78 | 0,21 | 1 | parcialmente sensible |

Por fold, el `jaccard` frente a `mean` queda:

- `pca`: entre 0,62 (2024T3) y 0,90 (2023T1), **salvo 2024T1, con 0,20**;
- `loo_mean`: entre 0,72 (2024T1) y 0,95 (2025T4);
- `lagged_mean`: entre 0,52 (2024T1) y 0,85 (2025T4). Es la variante de la media que más se aparta;
- `btc`: entre 0,20 (2024T3) y 0,53 (2025T4).

**2024T1 es la excepción, y la mediana no la enseña.** Ahí el PCA da 1354 aristas y la media, 325. Solo el 39 % de las comunes tiene el mismo signo y no coincide ningún líder. Antes de la MIAX-246 las dos coincidían en ese trimestre (Jaccard 0,90), pero porque las dos llevaban a PEPE dentro: **se parecían en el error**. En los otros tres trimestres de 2024 el acuerdo con el PCA también es más bajo (0,62 a 0,68), aunque con el mismo signo en casi todas las comunes.

El tamaño del grafo cambia mucho entre trimestres: con `mean` va de 280 aristas (2024T3) a 935 (2025T4).

## 4. Conclusión

- **Entre los factores de mercado, el grafo no depende de la elección, con una condición: que ninguno lleve monedas de precio a saltos.** Media y media sin la propia moneda comparten el 87 % de las aristas. Media y PCA comparten el 82 % de mediana y tienen el mismo signo en el 99 % de las comunes, pero en 2024T1 no se parecen.
- **En 2024 el PCA no sirve de control tal como está.** Para usarlo habría que aplicarle la misma regla que a la media. La MIAX-246 no lo hizo, y no se ha medido qué daría.
- **Usar solo BTC como mercado sí cambia el grafo**: comparte el 32 % de las aristas, el signo coincide solo en el 71 % de las comunes y los líderes son otros. Es coherente con D-42: BTC deja sin quitar buena parte del movimiento común, y el grafo recoge entonces otra cosa.
- **`lagged_mean` es la variante que más se separa**, con 0,67 de mediana y 0,52 en 2024T1. Sigue por encima del umbral de la regla, pero indica que **una parte apreciable de las aristas de la media es retraso respecto al mercado** y no lead-lag entre monedas. Refuerza el control D-39 (b): todo grafo que se presente lleva sus dos versiones, con y sin ese retraso.
- **Para la memoria:** la elección entre media y PCA es casi inocua para el grafo. Lo que sí importa es quitar el mercado entero y no solo BTC, y no dejar dentro del factor una moneda que se mueve a saltos.

## 5. Qué no responde

- No elige el factor definitivo: es decisión del equipo (y del tutor).
- No mira el grafo podado (068) ni su estabilidad entre ventanas (Épica 6).
- Usa los trimestres de test por coste; el grafo de verdad se construye con el train de cada fold (D-05, MIAX-137).
