# Grafo crudo frente a grafo residualizado: qué elimina la residualización (MIAX-072)

> **Estado de las cifras (2026-12-26).** Repetidas en MIAX-246, sin las monedas de precio a saltos en el factor. El grafo crudo no cambia; el residualizado cambia en 2023T1 y de 2024T1 a 2025T1. Medidas con la caché completa (146 monedas, CLAUDE.md §11), factor `mean`, los 12 folds de D-37 y motor `direct`; salen de `reports/tables/raw_vs_residual_*.csv`.

## 1. Pregunta

071 dejó el grafo **crudo** (mismo pipeline sin factor). 054 y 055 miden cuánta **correlación** quita cada factor (D-41, D-42), pero nadie medía qué le pasa al **grafo**. Aquí se compara, fold a fold y con el mismo pipeline (`lead_lag_pvalues` con escalado por volatilidad D-49, `fdr_table` BH 0,05 D-52, `build_edges` sin umbral D-53), el grafo de los retornos crudos de test con el de los residuos de un factor (por defecto `mean`, D-54; ajustado en train y proyectado en test, D-03). Solo cambia la entrada.

No elige factor (D-56) ni calcula métricas de red generales (073).

## 2. Cómo leer cada métrica

Una arista es `source -> target` (D-47/D-53); `A -> B` y `B -> A` son distintas.

| Métrica | Qué es |
|---|---|
| `n_raw`, `n_resid` | Aristas del grafo crudo y del residualizado |
| `n_common` | Aristas en los dos |
| `n_removed` | Solo en el crudo: lo que la residualización **elimina** |
| `n_new` | Solo en el residualizado: lo que **aparece** al quitar el factor |
| `removed_share` | `n_removed / n_raw` |
| `jaccard` | `n_common` sobre la unión de aristas dirigidas |
| `weight_removed_share` | Masa de `|corr|` de las aristas eliminadas sobre la masa total del crudo |
| `weight_ratio_common` | Mediana de `|corr|` residual / `|corr|` cruda en las comunes: cuánto se encoge lo que sobrevive |
| `lag_agreement`, `sign_agreement` | Parte de las comunes con el mismo retardo y el mismo signo |
| `lag1_share_raw`, `lag1_share_resid` | Parte de aristas de retardo 1 en cada grafo |
| `hub_in_*`, `hub_in_share_*` | Moneda con más fuerza **entrante** (suma de `|corr|`) y su cuota del total: el receptor dominante de 071 |
| `btc_out_strength_rank_*` | Posición de BTC por fuerza de **salida** en cada grafo (la fuerza sustituye a contar aristas, que satura con densidad 98 %) |
| `strength_spearman` | Spearman de las fuerzas de salida por moneda, crudo frente a residual |
| `top_leaders_overlap` | Cuántos de los `top_k` líderes por fuerza de salida coinciden |

Invariantes: `n_common + n_removed = n_raw` y `n_common + n_new = n_resid`. `NaN` donde no hay base (por ejemplo, sin aristas comunes), nunca 0. Un fold que falla queda con `error` y NaN sin tumbar el estudio.

## 3. Resultados

Sin regla de veredicto: se da la mediana entre folds y el rango (`raw_vs_residual_summary.csv`), y se dice lo observado, incluido si el crudo aporta algo que el residualizado pierda (`n_removed` frente a `n_new`).

| Cifra | 2025T1 (D-54) | 12 folds D-37: mediana (mín–máx) |
|---|---|---|
| `n_raw` / `n_resid` | 1451 / 705 (cuadra con 071 y D-54) | 1348 (982–1451) / 542,5 (280–935) |
| Densidad cruda / residual | 0,979 / 0,476 | 0,979 (0,897–0,999) / 0,404 (0,210–0,665) |
| `n_removed` / `n_new` | 758 / 12 | 774,5 (433–1067) / 7 (0–102) |
| `removed_share` | 0,522 | 0,598 (0,342–0,778) |
| `jaccard` | 0,474 | 0,400 (0,222–0,609) |
| `weight_removed_share` | 0,493 | 0,591 (0,349–0,763) |
| `weight_ratio_common` | 0,426 | 0,459 (0,302–0,710) |
| `lag_agreement` | 0,856 | 0,845 (0,544–0,911) |
| `sign_agreement` | 0,642 | 0,675 (0,520–0,708) |
| `lag1_share` crudo / residual | 0,984 / 0,865 | 0,960 (0,637–1,000) / 0,883 (0,714–0,921) |
| Hub receptor (cuota de fuerza entrante) | APE 0,057 / FLOKI 0,051 | cruda 0,060 (0,045–0,094), residual 0,061 (0,051–0,099) |
| Posición de BTC por fuerza de salida, crudo / residual | 26 / 15 de 39 | 16 (1–28) / 9,5 (3–23) |
| `strength_spearman` / `top_leaders_overlap` (de 5) | 0,202 / 2 | −0,040 (−0,214–0,209) / 1 (0–2) |
| Tiempo, un fold de 39 monedas | `direct` 131 s, `fft` 430 s (mismas tablas) | no aplica |

**Lectura** (con la caché completa, factor `mean`, los 12 folds sin errores):

1. **El grafo crudo es casi completo en todos los folds** (densidad 0,90–1,00): 2025T1 es típico, no una casualidad (responde al pendiente (1) de 071).
2. **La residualización elimina de mediana el 60 % de las aristas y el 59 % del peso**; lo que sobrevive conserva solo el 46 % de su `|corr|` (`weight_ratio_common`). Casi no crea aristas nuevas (mediana 7 frente a 774,5 eliminadas), salvo 2025T2 y 2025T4 (86 y 102).
3. **Quitar el factor cambia el sentido de un tercio de lo que queda**: solo el 67 % de las aristas comunes conserva el signo (el retardo, el 85 %).
4. **Los líderes del crudo no son los del residual**: Spearman de las fuerzas de salida de −0,04 y solo 1 de 5 líderes en común. **BTC lidera el crudo por fuerza de salida solo en 2023T1 (puesto 1; entre los 5 primeros hasta 2023T3)**; desde 2024 está entre los puestos 7 y 28. Por eso el «todo apunta a BTC» de 071 no se ve en 2025T1, y se ve en 2023.
5. **El hub receptor pesa poco** (cuota 0,06 frente a 0,026 si el reparto fuera uniforme) y **cambia de moneda en 11 de 12 folds**: el «domina un receptor (APE)» de 071 se matiza a «hay un receptor algo por encima del resto».
6. **2024T1 deja de ser la excepción.** Con PEPE en el factor solo se eliminaba el 12 % de las aristas y el signo se conservaba en el 14 % de las comunes. Ahora se elimina el 77 % y el signo se conserva en el 67 %, como en los demás. El grafo denso que quedaba lo ponía el propio factor ([2024t1.md](2024t1.md)).
7. En 2024T2 y 2024T3 el retardo coincide solo en el 54 % y el 59 % de las comunes, y en el crudo hay menos aristas de retardo 1 que en el resto (64 % y 72 %, frente al 93–100 %).

## 4. Cómo reproducirlo

```bash
python -m miax.eval raw-vs-residual                                   # los 12 folds
python -m miax.eval raw-vs-residual --tests 2025-01-01 --engine direct
python -m miax.eval raw-vs-residual --factor pca --anchor ETHUSDT
```

Tablas: `reports/tables/raw_vs_residual_folds.csv` (una fila por fold) y `reports/tables/raw_vs_residual_summary.csv` (mediana, mínimo y máximo por métrica).

## 5. Qué NO dice

- Que una arista desaparezca al residualizar **no prueba que fuera falsa**: puede ser factor común de mercado, o lead-lag real que el factor absorbe. Separarlo es PCMCI (Épica 5).
- Una arista nueva tras residualizar no es necesariamente más fiable: es lo que queda tras quitar el factor ajustado en train.
- No compara factores entre sí (056) ni da métricas de red generales (073).
- Las cifras no son comparables con las de cachés incompletas (CLAUDE.md §11).
