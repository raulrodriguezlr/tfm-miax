# Grafo de lead-lag sin residualizar: el "todo apunta a BTC" (MIAX-071)

> **Estado de las cifras (2026-12-09).** Solo está medido el fold D-54 (test 2025T1, caché completa para ese fold). **Los 12 folds de D-37 están por ejecutar** (`python -m miax.eval raw-graph`) y las cifras de abajo no se generalizan hasta entonces. Con las métricas actuales, el criterio del ticket («se ve el todo apunta a BTC») **no se cumple en 2025T1**: ver §3.

## 1. Pregunta

La residualización (D-34 a D-36) existe para quitar el factor de mercado, y hará falta enseñar qué cambia sin ella. Este documento es el contrafactual: el **mismo** pipeline de lead-lag (`lead_lag_pvalues` con los valores por defecto y el escalado por volatilidad pasada de D-49, `fdr_table` con BH 0,05 de D-52, `build_edges` sin umbral de D-53 y, aparte, `prune_edges` con los valores de D-58) alimentado con los **retornos crudos de 1 minuto del test**, sin quitar ningún factor.

Es un anclaje descriptivo. **No** compara con el grafo residualizado (MIAX-072) ni calcula métricas de red generales (MIAX-073).

## 2. Método

Por fold de D-37 (`miax.eval.raw_graph`, `study_raw_graph`):

1. `load_fold` y los retornos de test tal cual. No se ajusta nada con datos de test y el nulo usa solo el propio test, igual que D-54.
2. Aristas con `returns_edges` (la misma función que usa 056 tras residualizar) y su versión podada.
3. Métricas de BTC con la convención D-47/D-53: la arista `source → target` significa que `source` adelanta, así que "BTC lidera" es contar **salientes** de BTC:
   - `btc_out`: aristas salientes de BTC;
   - `btc_out_share`: `btc_out / (N − 1)`, es decir, a cuántas monedas adelanta;
   - `btc_rank_out`: posición de BTC por salientes (1 = la que más; empates por nombre);
   - `btc_weight_share`: parte del peso total (`|corr|`) que sale de BTC;
   - `btc_in`: aristas que llegan a BTC;
   - `btc_top`: BTC es la número 1 del fold.
   Las mismas métricas se dan tras la poda (`*_pruned`; ahí `btc_out_pruned` es a cuántos nodos les llega BTC entre sus 8 entrantes).
4. Los `top_k` líderes de cada fold por salientes (`raw_graph_leaders.csv`).

El motor del nulo es `fft` por defecto (D-51: mismo nulo que `direct`, mucho más rápido).

Sin regla de veredicto: se informa lo observado.

## 3. Qué se ve

Humo real, fold D-54 (test 2025T1, 1 min, 39 monedas, `pooled` 199, BH 0,05, 1482 pares):

| Cifra | Valor |
|---|---|
| Aristas crudas (BH) | **1451 de 1482 pares (97,9 %)**; 1428 de retardo 1 (frente a 705 con residuos del factor media, D-54, desde la MIAX-246; solo como dato, la comparación es 072) |
| Tras la poda de D-58 | 312 aristas (densidad 0,21) |
| `btc_out` / `btc_out_share` | 38 / 1,0, **pero la casi totalidad de las monedas también tiene 38**: con un grafo casi completo contar salientes no distingue a nadie |
| `btc_rank_out` | 6, solo por el desempate por nombre entre empatadas en 38 |
| `btc_top` | **False** |
| Fuerza de salida (suma de `|corr|`) de BTC | 1,015, **puesto 26 de 39**; encabezan ETH (1,436), ENA (1,420) y DOGE (1,407) |
| Peso medio de las aristas que salen de BTC | 0,0267, **por debajo** del de las que salen del resto (0,0294) |
| `btc_weight_share` | 0,024 (una moneda de 39 pesaría 0,026) |
| Tras la poda | BTC tiene **0 salientes** y 8 entrantes (`btc_top_pruned` False); lideran DOGE y ETH (34 salientes cada uno) |
| Arista más fuerte | DOGE → APE, `|corr|` 0,077; las diez primeras apuntan a **APE** |
| `fft` y `direct` dan las mismas tablas | sí (`assert_frame_equal`) |

**Lectura.** En crudo y con la caché completa, 2025T1 no enseña «todo apunta a BTC». Enseña dos cosas: (1) el grafo crudo es casi completo, porque el factor común de mercado hace que casi todo par sea significativo a 1 minuto; (2) lo que más destaca no es un líder sino un **receptor** (APE, a quien apuntan casi todas). La observación del humo de 064 («BTC adelanta a todos a 1 minuto», 24 monedas, caché incompleta) **no se reproduce** aquí; con 24 monedas el universo era otro.

**Limitación de las métricas actuales.** `btc_out`, `btc_out_share` y `btc_rank_out` cuentan aristas, y con una densidad del 98 % saturan (todos 38). Una medida útil con grafos casi completos es la **fuerza** (suma de pesos) y su posición; no está en `study_raw_graph` y queda como mejora pendiente (ver ESTADO).

## 4. Cómo reproducirlo

```bash
python -m miax.eval raw-graph                   # los 12 folds, escribe reports/tables/raw_graph_*.csv
python -m miax.eval raw-graph --tests 2025-01-01 --engine direct
```

Tablas: `reports/tables/raw_graph_folds.csv` (una fila por fold) y `reports/tables/raw_graph_leaders.csv`.

## 5. Qué NO dice

- Que BTC lidere en crudo **no es lead-lag propio** de BTC: es sobre todo el factor común de mercado, al que BTC pesa mucho y al que las demás reaccionan con minutos de retraso. Por eso se residualiza.
- No dice cuánto del grafo residualizado es real: eso es la comparación crudo/residualizado de MIAX-072.
- Las cifras no son comparables con las de cachés incompletas (CLAUDE.md §11).
