# Contrato B → C: el grafo de lead-lag de un fold

Qué entrega el área B (residualización y lead-lag) y qué puede dar por hecho el área C (modelos) sin preguntar a nadie (MIAX-074). Todo lo que sigue se comprueba por código con `validate_fold_graph` (sección 6).

---

## 1. Qué es y para quién

El **grafo de un fold** es el único objeto que pasa de B a C: la matriz de quién adelanta a quién entre las monedas de un fold, con su peso, su signo y su retardo. Lo consume C para construir `edge_index` y `edge_weight` de la GNN (MIAX-117).

Es un objeto `FoldGraph` (`miax.graph.FoldGraph`) con su fichero `.npz`. Hay **un grafo por fold**, no uno global (D-05). De un mismo fold puede haber varios que difieren en método, intervalo o factor (sección 8).

**Garantía antifuga como parte del contrato:** el grafo que recibe C se estima **solo con datos anteriores al test del fold** (`estimation_end <= test_start`). Los estudios descriptivos 067–073 construyen el grafo sobre el propio test y **no** pasan por este contrato; el grafo por fold sobre el train es la MIAX-137.

---

## 2. Cómo obtener el grafo

B produce las aristas con `build_edges` y `prune_edges` (D-53, D-58) y las empaqueta:

```python
from miax.graph import build_fold_graph, save_fold_graph, load_fold_graph, graph_path

graph = build_fold_graph(
    pruned_edges,  # salida de prune_edges, estimada con datos de train
    symbols,  # las monedas del fold, en su orden
    test_start=test_start,  # pd.Timestamp UTC: primer instante del test
    estimation_start=train_start,
    estimation_end=train_end,  # exclusivo; debe ser <= test_start
    factor="mean",
    method="lead_lag",  # o "pcmci"
    interval="1m",  # duración de un paso de lag
    params={"alpha": 0.05, "max_lag": 5, "pvalue_method": "pooled", "engine": "fft"},
)
path = save_fold_graph(graph)  # data/processed/graphs/lead_lag-1m-mean/fold-YYYY-MM-DD.npz
```

C lo lee así:

```python
path = graph_path(test_start, method="lead_lag", interval="1m", factor="mean")
graph = load_fold_graph(path)
graph.weight  # (N, N) float64, fila = quien adelanta, columna = quien sigue
graph.lag  # (N, N) int64, en pasos de graph.interval; 0 = sin arista
graph.lag_minutes  # (N, N) int64, el mismo retardo en minutos
edges = graph.to_edges()  # tabla source, target, lag, weight, corr, sign
```

`graph.lag_frame()` da el retardo como `Int64` con `<NA>` donde no hay arista, igual que `lag_matrix` (D-57).

---

## 3. Esquema

| Campo | Tipo | Qué es |
|---|---|---|
| `symbols` | `tuple[str, ...]` | Las N monedas del fold, únicas y en este orden: es el orden de filas y columnas |
| `weight` | `float64` (N, N) | `\|corr\|` de la arista `fila → columna`; 0.0 sin arista; diagonal 0 |
| `corr` | `float64` (N, N) | Correlación **con signo**, mismas posiciones; 0.0 sin arista |
| `lag` | `int64` (N, N) | Retardo en pasos de `interval`, **mayor o igual que 1**; 0 = sin arista |
| `test_start` | `pd.Timestamp` UTC | Primer instante del test del fold |
| `estimation_start` | `pd.Timestamp` UTC | Inicio de los datos con que se estimó el grafo |
| `estimation_end` | `pd.Timestamp` UTC | Fin (exclusivo) de esos datos |
| `factor` | `str` | Factor de mercado que se quitó antes de estimar (`mean`, `pca`…); solo `[a-z0-9_]+` |
| `method` | `str` | Cómo se estimó: `lead_lag` (correlación desfasada) o `pcmci`. Obligatorio |
| `interval` | `str` | Duración de un paso de `lag`: `1m`, `5m`, `15m` o `1h` (`INTERVALS`, los horizontes de D-04), escrito exactamente así. Obligatorio |
| `params` | `dict` | Parámetros de la estimación: `alpha`, `fdr_method`, `max_lag`, `pvalue_method`, `n_shifts`, `min_obs`, `min_shift_rows`, `vol_window`, `min_abs_corr`, `max_in_degree`, `engine` (`direct` o `fft`). Solo `max_lag` se comprueba si está (y debe ser numérico). Solo admite tipos JSON (texto, números, booleanos, listas, diccionarios): las tuplas vuelven como listas al cargar |

Propiedades: `n_nodes`, `n_edges` (casillas con `lag > 0`) y `lag_minutes` ((N, N) `int64`: `lag` por los minutos de `interval`, 0 sin arista). Con `method="pcmci"`, `corr` es la correlación parcial (D-71). Los arrays `weight`, `corr` y `lag` son de **solo lectura** (`setflags(write=False)`) tanto al construir como al cargar: si C necesita modificarlos, copia antes.

---

## 4. Convención de dirección y retardo

**Fila = quien adelanta, columna = quien sigue.** `weight[i, j] > 0` significa que `i` adelanta a `j` con `lag[i, j]` pasos: lo que le pasa a `i` en `t − lag` anticipa a `j` en `t`. El flujo de información va del líder al seguidor: `edge_index = [source, target] = [fila, columna]`. El texto fijo guardado en el fichero es: «fila adelanta a columna; lag>0 = fila adelanta».

La matriz **no es simétrica**: `i → j` y `j → i` son aristas distintas y pueden existir las dos (reciprocidad).

Ejemplo con tres monedas `A, B, C` y las aristas `A → B` (retardo 2, corr +0,30), `B → A` (retardo 1, corr −0,25) y `C → A` (retardo 3, corr +0,50):

```
weight   A     B     C        lag   A  B  C        corr   A      B     C
  A     0.00  0.30  0.00       A    0  2  0         A     0.00   0.30  0.00
  B     0.25  0.00  0.00       B    1  0  0         B    -0.25   0.00  0.00
  C     0.50  0.00  0.00       C    3  0  0         C     0.50   0.00  0.00
```

`weight[A, B] = 0.30` y `weight[B, A] = 0.25`: son dos aristas, no una simétrica. `A` es líder de `B` con 2 pasos; `C` es líder de `A` con 3.

---

## 5. Validez y huecos

- **Sin arista = 0** (peso, correlación y retardo). Un `0` en `lag` **no** significa «contemporáneo»: en una arista el retardo es siempre mayor o igual que 1.
- Un **nodo aislado** (sin aristas ni entrantes ni salientes) es válido: sigue siendo una fila y una columna de ceros.
- Un **fold sin aristas** es válido: matrices de ceros.
- `N = 1` es válido (una matriz 1×1 de ceros).
- Nunca hay `NaN` ni infinitos, ni autolazos (diagonal 0).

---

## 6. Garantías que comprueba `validate_fold_graph`

`validate_fold_graph(graph)` reúne todas las violaciones y lanza **un único** `ValueError`. Comprueba:

1. **a.** `symbols` no está vacío y no tiene duplicados; `weight`, `corr` y `lag` son N×N.
2. **b.** `weight` y `corr` son `float64` y `lag` es `int64`; no hay `NaN` ni `±inf`.
3. **c.** `weight >= 0` y la diagonal de `weight`, `corr` y `lag` es 0.
4. **d.** `weight == |corr|` casilla a casilla.
5. **e.** `lag > 0` exactamente donde `weight > 0`: ni aristas sin retardo ni retardos sin arista.
6. **f.** `lag <= params["max_lag"]` si `max_lag` está en `params`.
7. **g.** Antifuga: `estimation_end <= test_start` y `estimation_start < estimation_end`.
8. **h.** `test_start`, `estimation_start` y `estimation_end` son `pd.Timestamp` con zona UTC.
9. **i.** `method` es `lead_lag` o `pcmci`; `interval` es `1m`, `5m`, `15m` o `1h` (otras grafías de la misma duración, como `60s` o `60m`, se rechazan). `graph_path` aplica las mismas reglas a `method`, `interval` y `factor`.
10. **j.** `factor` es un texto `[a-z0-9_]+`, de modo que no puede salirse de la carpeta de grafos.

Se ejecuta **automáticamente** en `build_fold_graph`, `save_fold_graph` y `load_fold_graph`.

---

## 7. Lo que C NO debe hacer

- **Tratar `weight` como simétrica** (`weight + weight.T`, `to_undirected`…): se pierde quién adelanta a quién.
- **Usar `lag == 0` como arista contemporánea:** 0 es «no hay arista».
- **Comparar `lag` entre grafos de distinto `interval`:** se compara `lag_minutes`.
- **Reestimar el grafo con datos del test** (D-05): el grafo ya viene estimado con datos anteriores a `test_start`. Si hace falta otro grafo, se pide a B.
- **Apilar grafos de folds distintos sin alinear `symbols`:** las monedas cambian entre folds y también su orden. Alinea por nombre, no por posición.
- Invertir el sentido al pasar a `edge_index`: la arista es `fila → columna`.

---

## 8. Fichero y símbolos por fold

Un `.npz` por fold y por combinación de método, intervalo y factor, en `data/processed/graphs/{method}-{interval}-{factor}/fold-YYYY-MM-DD.npz`; la fecha es `test_start` (`graph_path(test_start, method=..., interval=..., factor=...)`). Así, dos grafos del mismo fold conviven sin pisarse. Guardar de nuevo en la misma ruta sustituye el fichero; si el anterior tenía otros `symbols`, `estimation_start`, `estimation_end` o `params`, se avisa en el log con los campos que cambian; también se avisa si no se podía leer. Contiene los arrays `weight`, `corr`, `lag` y `meta`. `meta` es un JSON dentro de un array de texto, de modo que **no hay `pickle`** y se carga con `allow_pickle=False`. Sus claves son:

`format_version`, `symbols`, `test_start`, `estimation_start`, `estimation_end`, `factor`, `method`, `interval`, `params`, `convention` y `created_at`.

Si `test_start` no es medianoche UTC, el nombre es `fold-YYYY-MM-DDTHHMMSS.npz`; calcula siempre la ruta con `graph_path` en vez de montarla a mano. Los valores de `params` se guardan como JSON: solo se admiten tipos JSON y las tuplas vuelven como listas.

La escritura es atómica (fichero temporal de nombre único en la misma carpeta y `os.replace`, que se borra si falla): un lector ve el fichero anterior o el nuevo, nunca uno a medias. Las monedas (`symbols`) **cambian entre folds**.

---

## 9. Versiones y cambios

- `GRAPH_FORMAT_VERSION = 2` (en `miax.graph.contract`) cambia cuando cambia el formato en disco. Un fichero de otra versión lanza `ValueError`.
- **Versión 2 respecto a la 1 (MIAX-234):** `method` e `interval` pasan a ser obligatorios (en el objeto, en `build_fold_graph` y en `meta`), la ruta lleva la carpeta `{method}-{interval}-{factor}`, `graph_path` exige esos tres datos y `factor` se limita a `[a-z0-9_]+`. La dirección y el retardo no cambian. Un fichero de la versión 1 no se carga: se regenera.
- Los `data/` no se commitean: cada uno genera sus grafos con su caché.
- Cualquier cambio de este contrato (dirección, retardo, formato, garantías) se avisa **antes** en [ESTADO.md](../project/ESTADO.md) §3 y con una decisión nueva.
