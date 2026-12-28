# Corrección FDR del lead-lag

Qué hace MIAX-065 con los p-valores de `lead_lag_pvalues` (MIAX-064): corregir por **tasa de falsos descubrimientos** (FDR) para que miles de contrastes no den cientos de falsos. Es una capa sobre la tabla; no construye aristas (eso es MIAX-066).

---

## 1. Qué es un contraste

Un **par ordenado `i → j`**. El p-valor de 064 ya descuenta que se eligió el mejor de los `L` retardos (el nulo pasa por `peak_lag`, D-48), así que cada par es **un solo** contraste, no `N·N·L`. Con `N` monedas hay `N·(N−1)` contrastes.

La **familia** es la tabla que se pasa a `fdr_table`: un fold y un factor. No se mezclan folds ni factores. Los `p_value` `NaN` (par sin datos suficientes) **no cuentan** en `m` y siguen `NaN`: sin dato no es p = 1 (D-02).

---

## 2. Qué se calcula

Con los `m` p-valores finitos ordenados `p_(1) ≤ … ≤ p_(m)`:

`q_(k) = min_{j ≥ k} p_(j) · m · c / j`, recortado a 1,

con `c = 1` (Benjamini-Hochberg, `method="bh"`, por defecto) o `c = Σ_{i=1..m} 1/i` (Benjamini-Yekutieli, `method="by"`).

- `q_value` es el p ajustado: el menor FDR al que ese contraste se declararía significativo.
- `significant = q_value <= alpha` (`alpha = 0.05` por defecto; el borde cuenta). Es una columna `boolean` de pandas con `<NA>` donde `p_value` es `NaN`.
- Es lo mismo que el procedimiento por pasos de BH al nivel `alpha`. Concuerda con `statsmodels.stats.multitest.multipletests` (`fdr_bh` y `fdr_by`), que los tests usan de oráculo.

**BH o BY.** BH controla el FDR con contrastes independientes o con dependencia positiva. Los p-valores de 064 comparten series y desfases, así que esa hipótesis no está probada; BY vale bajo cualquier dependencia a cambio de ser más conservador (nunca marca más que BH). Cuántos falsos entran de verdad se mide con el placebo por fold (MIAX-229), no aquí.

---

## 3. Límite de resolución

BH solo puede aceptar un contraste si algún `p_(k) ≤ alpha · k / m`. Con `method="per_pair"` de 064 el p mínimo es `1 / (B + 1)` (`B` desfases), así que con muchos pares el p mínimo no llega a `alpha / m` y el corte es grueso. El `pooled` (por defecto) tiene resolución `1 / (M + 1)` con `M` el tamaño del nulo común, mucho más fino. Si la tabla trae `n_null` (lo deja `lead_lag_pvalues`), `fdr_table` calcula la resolución `1 / (n_null.max() + 1)` y avisa con un `log.warning` solo si supera `alpha / m`: el corte es grueso, y solo pasan contrastes si muchos pares empatan en el p mínimo (con BH puede pasar un bloque grande de golpe; con BY y alphas pequeños probablemente ninguno). Sube `n_shifts` o usa `method="pooled"`. Sin `n_null` no avisa.

---

## 4. Qué no resuelve

- **Lo indirecto o espurio:** que `i → j` sea significativo no dice que `i` adelante a `j` (puede ser un tercero o un movimiento simultáneo). Eso es PCMCI (Épica 5) y los controles de D-39.
- **Un nulo sesgado:** si el p-valor de 064 no está calibrado (saltos de volatilidad, supuesto de `pooled`), FDR corrige sobre p-valores malos. Lo vigilan MIAX-228 y MIAX-229.
- **Validación fuera de muestra:** el grafo se construye dentro de cada fold (D-05); FDR no valida nada fuera del train.
- Sin umbral de peso ni aristas (MIAX-066, MIAX-068).

---

## 5. Cómo se usa

```python
from miax.graph import fdr_table, lead_lag_pvalues

table = lead_lag_pvalues(residuals_train)  # train del fold (D-05)
table = fdr_table(table, alpha=0.05)  # añade q_value y significant
edges = table[table["significant"].fillna(False)]
```

`benjamini_hochberg(p, method="bh")` es la función genérica sobre un array de cualquier forma, pensada para reutilizarla (por ejemplo con PCMCI).
