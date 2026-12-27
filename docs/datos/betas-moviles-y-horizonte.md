# Betas móviles y betas por horizonte

Decisión sobre dos dudas abiertas de la residualización (MIAX-053, control (d) de D-39 y riesgo R4): si la beta de cada moneda debe ser **fija por fold** o **móvil**, y si conviene estimarla con retornos de **1 minuto** o de **5 y 15 minutos**. Es un estudio **descriptivo**: no cambia `BtcFactor`, `MeanFactor` ni `PcaFactor`. Si la decisión fuera adoptar otro esquema, la implementación es un ticket nuevo.

> **Estado:** medido sobre los 12 folds (2023T1 a 2025T4) con datos reales de Binance. **Decisión: se mantienen las betas por fold a 1 min** (ninguna alternativa cumple la regla en los tres factores). Las cifras de §4 están copiadas de `beta_study_*.csv`.

---

## 1. La pregunta

- **A. ¿Beta fija por fold o beta móvil?** Las tres definiciones de factor (D-34 a D-36) ajustan las betas una vez en train y las congelan (D-03). Las betas cripto cambian entre regímenes, así que una beta fija de 12 meses puede ser rígida.
- **B. ¿Estimar la beta a 1 minuto o a 5 y 15 minutos?** Con negociación asíncrona (efecto Epps), la beta a 1 min de una moneda poco líquida sale sesgada a la baja. El residuo conserva entonces parte del mercado y el lead-lag que se vea después puede ser solo ese resto (D-39 R1 y R2).

---

## 2. Regla de decisión (fijada antes de ver los datos)

Se **mantienen las betas por fold a 1 min** (la opción más simple y la ya implementada) **salvo** que una alternativa mejore la métrica primaria en **al menos 9 de 12 folds para cada uno de los tres factores** (BTC, media y PCA).

| Pregunta | Esquemas alternativos | Métrica primaria (gana un fold si...) |
|---|---|---|
| A | beta móvil de 30 y de 90 días | quita **más** varianza (`var_removed`) **y** deja **menos** mercado instantáneo (`corr_lag0`), las dos a la vez |
| B | beta ajustada a 5 y a 15 min | `\|corr_lag1\|` **menor** que con la beta a 1 min |

Para B se reporta además si el cociente `β_5m/β_1m` crece con la iliquidez (Spearman positivo), pero **no es parte de la regla**. La **magnitud** de la mejora se reporta aparte y es de criterio estadístico (se comenta con el tutor). Un fold con la métrica en `NaN` no cuenta como victoria. El umbral es el parámetro `min_wins` (9).

- **El umbral es absoluto:** `min_wins=9` no se reescala si se piden menos de 12 folds (`--tests`). Con 4 folds la regla nunca pasa; es conservadora, no una inconsistencia.
- **La regla B puede dar victoria sin mejorar nada más:** gana un fold con solo bajar `|corr_lag1|`, aunque `var_removed` y `corr_lag0` no mejoren. Por eso la magnitud y el resto de métricas se miran aparte.

---

## 3. Método

- **Folds:** los 12 de D-37, test trimestral de 2023T1 a 2025T4, entrenando con los 12 meses anteriores (ventana deslizante) y las monedas de la lista del trimestre de prueba; una moneda con menos del 50 % de datos válidos en train queda fuera del fold. **2026 no se toca.**
- **`fold` (referencia, igual que `h1m`):** `fit(retornos de 1 min de train).transform(retornos de 1 min de test)`.
- **`roll30` y `roll90`:** cada 7 días, un modelo nuevo `fit(30 o 90 días anteriores).transform(bloque de 7 días)`. La ventana acaba justo antes del bloque (índice estrictamente menor que su primer minuto), así que lo que se proyecta nunca entra en el ajuste. Las primeras ventanas de cada fold toman datos del tramo de train, que es anterior al test. En cada ventana quedan fuera las monedas con menos del 50 % de datos válidos.
- **`h5m` y `h15m`:** `fit(retornos de 5 o 15 min de train).transform(retornos de 1 min de test)`. Los retornos de 5 y 15 min salen de `horizon_returns_from_cache` (barras de 1 min agregadas con la regla de D-23); cierran antes de que empiece el test (D-19). Los tres horizontes se proyectan sobre exactamente los mismos minutos de test.
- **Métricas** (solo en test, por moneda, resumidas con la mediana entre monedas): `var_removed = 1 − Σe²/Σr²`; `corr_lag0 = |corr(e_i(t), f(t))|`; `corr_lag1 = corr(e_i(t), f(t−1))` con signo y en valor absoluto. El residuo del propio factor BTC queda vacío (D-34). Con menos de `min_obs = 1000` observaciones comunes, la métrica de la moneda es `NaN`.
- **Sesgo por iliquidez** (solo betas OLS: BTC y media; las cargas del PCA van normalizadas a media 1 y su cociente no vale): `β_5m/β_1m` y `β_15m/β_1m` por moneda frente a su iliquidez en train (`1 − fracción de minutos válidos`), con la correlación de Spearman entre monedas y la mediana del cociente por tercil de liquidez. Solo cuentan las monedas con `β_1m > 0`.
- **Fallos de ajuste:** un ajuste que falla (PCA sin pares con solape, bloque sin datos previos) deja el residuo en `NaN`, nunca en 0 (D-02), y se cuenta en `n_failed` de la tabla; una beta `NaN` se ve porque baja `n_coins`.

---

## 4. Lo medido

> **Repetido en MIAX-246 (2026-12-26)** con la caché completa y sin las monedas de precio a saltos en el factor media. Las cifras anteriores eran de noviembre, con una caché incompleta (17–32 monedas por fold, CLAUDE.md §11), así que **cambian por las dos cosas a la vez**. La decisión no cambia. Las tablas 4.1 a 4.3 y la magnitud son las nuevas; el contraste con numpy de §4.4 es de la primera ejecución.

Ejecución completa de los 12 folds (`python -m miax.eval beta-study`): sale con código 0 y sin ajustes fallidos (`n_failed = 0` en todas las filas: ningún bloque móvil, ningún PCA y ningún ajuste a 5 o 15 min falló). Los folds tienen 38, 40, 40, 35 y ocho veces 40 monedas en el universo; con la regla del 50 % de datos válidos en train se quedan 38, 38, 39, 32, 38, 37, 37, 37, 39, 39, 38 y 38 monedas por fold (de 2023T1 a 2025T4). En las tablas, `n_coins` cuenta las monedas con métrica: con el factor BTC falta BTC, y en 2024T3 falta una más. Tiempo: 898 s (15 min) con los paneles en caché. Los paneles de los 12 folds ocupan en `data/processed/panel/1m/` unos 5,4 GB más.

### 4.1. Diagnóstico por fold y esquema (`beta_study_diagnostics.csv`)

Mediana entre monedas, solo en test. `fold` es la referencia (beta de train a 1 min); `roll30` y `roll90` son betas móviles; `h5m` y `h15m` son betas de 5 y 15 min.
**Factor BTC**

| Fold | Esquema | n_coins | var_removed | corr_lag0 | corr_lag1 | \|corr_lag1\| | n_failed |
|---|---|---:|---:|---:|---:|---:|---:|
| 2023-01-01 | fold | 37 | 0.2894 | 0.0907 | 0.0386 | 0.0386 | 0 |
| 2023-01-01 | roll30 | 37 | 0.3144 | 0.0509 | 0.0419 | 0.0419 | 0 |
| 2023-01-01 | roll90 | 37 | 0.3031 | 0.0677 | 0.0406 | 0.0406 | 0 |
| 2023-01-01 | h5m | 37 | 0.2903 | 0.1383 | 0.0377 | 0.0377 | 0 |
| 2023-01-01 | h15m | 37 | 0.2905 | 0.1535 | 0.0378 | 0.0378 | 0 |
| 2023-04-01 | fold | 37 | 0.2908 | 0.0861 | 0.0397 | 0.0397 | 0 |
| 2023-04-01 | roll30 | 37 | 0.3119 | 0.0239 | 0.0397 | 0.0397 | 0 |
| 2023-04-01 | roll90 | 37 | 0.3082 | 0.0294 | 0.0395 | 0.0395 | 0 |
| 2023-04-01 | h5m | 37 | 0.2998 | 0.1104 | 0.0380 | 0.0380 | 0 |
| 2023-04-01 | h15m | 37 | 0.3006 | 0.1288 | 0.0377 | 0.0377 | 0 |
| 2023-07-01 | fold | 38 | 0.2591 | 0.0479 | 0.0252 | 0.0252 | 0 |
| 2023-07-01 | roll30 | 38 | 0.2601 | 0.0498 | 0.0171 | 0.0214 | 0 |
| 2023-07-01 | roll90 | 38 | 0.2577 | 0.0383 | 0.0198 | 0.0231 | 0 |
| 2023-07-01 | h5m | 38 | 0.2550 | 0.0574 | 0.0219 | 0.0241 | 0 |
| 2023-07-01 | h15m | 38 | 0.2524 | 0.0692 | 0.0208 | 0.0237 | 0 |
| 2023-10-01 | fold | 31 | 0.2696 | 0.0525 | 0.0104 | 0.0145 | 0 |
| 2023-10-01 | roll30 | 31 | 0.2603 | 0.0412 | 0.0129 | 0.0147 | 0 |
| 2023-10-01 | roll90 | 31 | 0.2631 | 0.0528 | 0.0129 | 0.0148 | 0 |
| 2023-10-01 | h5m | 31 | 0.2688 | 0.0868 | 0.0092 | 0.0122 | 0 |
| 2023-10-01 | h15m | 31 | 0.2675 | 0.0880 | 0.0088 | 0.0114 | 0 |
| 2024-01-01 | fold | 37 | 0.3187 | 0.0599 | 0.0496 | 0.0496 | 0 |
| 2024-01-01 | roll30 | 37 | 0.3247 | 0.0256 | 0.0490 | 0.0490 | 0 |
| 2024-01-01 | roll90 | 37 | 0.3239 | 0.0430 | 0.0494 | 0.0494 | 0 |
| 2024-01-01 | h5m | 37 | 0.3164 | 0.0974 | 0.0502 | 0.0502 | 0 |
| 2024-01-01 | h15m | 37 | 0.3171 | 0.1136 | 0.0504 | 0.0504 | 0 |
| 2024-04-01 | fold | 36 | 0.3841 | 0.1054 | 0.0185 | 0.0185 | 0 |
| 2024-04-01 | roll30 | 36 | 0.3764 | 0.0295 | 0.0184 | 0.0184 | 0 |
| 2024-04-01 | roll90 | 36 | 0.3814 | 0.0734 | 0.0178 | 0.0178 | 0 |
| 2024-04-01 | h5m | 36 | 0.3866 | 0.0676 | 0.0192 | 0.0192 | 0 |
| 2024-04-01 | h15m | 36 | 0.3867 | 0.0532 | 0.0192 | 0.0192 | 0 |
| 2024-07-01 | fold | 35 | 0.4247 | 0.0911 | 0.0272 | 0.0272 | 0 |
| 2024-07-01 | roll30 | 35 | 0.4321 | 0.0313 | 0.0266 | 0.0266 | 0 |
| 2024-07-01 | roll90 | 35 | 0.4320 | 0.0540 | 0.0273 | 0.0273 | 0 |
| 2024-07-01 | h5m | 35 | 0.4200 | 0.1192 | 0.0279 | 0.0279 | 0 |
| 2024-07-01 | h15m | 35 | 0.4171 | 0.1388 | 0.0280 | 0.0280 | 0 |
| 2024-10-01 | fold | 36 | 0.3433 | 0.1133 | 0.0230 | 0.0230 | 0 |
| 2024-10-01 | roll30 | 36 | 0.3513 | 0.0138 | 0.0235 | 0.0235 | 0 |
| 2024-10-01 | roll90 | 36 | 0.3518 | 0.0516 | 0.0237 | 0.0237 | 0 |
| 2024-10-01 | h5m | 36 | 0.3510 | 0.0847 | 0.0230 | 0.0230 | 0 |
| 2024-10-01 | h15m | 36 | 0.3521 | 0.0652 | 0.0230 | 0.0230 | 0 |
| 2025-01-01 | fold | 38 | 0.3843 | 0.0885 | 0.0259 | 0.0259 | 0 |
| 2025-01-01 | roll30 | 38 | 0.3622 | 0.0814 | 0.0242 | 0.0242 | 0 |
| 2025-01-01 | roll90 | 38 | 0.3911 | 0.0634 | 0.0258 | 0.0258 | 0 |
| 2025-01-01 | h5m | 38 | 0.3850 | 0.0840 | 0.0261 | 0.0261 | 0 |
| 2025-01-01 | h15m | 38 | 0.3834 | 0.0853 | 0.0262 | 0.0262 | 0 |
| 2025-04-01 | fold | 38 | 0.4045 | 0.1382 | 0.0216 | 0.0216 | 0 |
| 2025-04-01 | roll30 | 38 | 0.4237 | 0.0455 | 0.0217 | 0.0217 | 0 |
| 2025-04-01 | roll90 | 38 | 0.4096 | 0.0994 | 0.0217 | 0.0217 | 0 |
| 2025-04-01 | h5m | 38 | 0.4089 | 0.1095 | 0.0220 | 0.0220 | 0 |
| 2025-04-01 | h15m | 38 | 0.4104 | 0.1041 | 0.0221 | 0.0221 | 0 |
| 2025-07-01 | fold | 37 | 0.3375 | 0.1676 | 0.0070 | 0.0107 | 0 |
| 2025-07-01 | roll30 | 37 | 0.3542 | 0.0146 | 0.0056 | 0.0107 | 0 |
| 2025-07-01 | roll90 | 37 | 0.3535 | 0.0210 | 0.0064 | 0.0098 | 0 |
| 2025-07-01 | h5m | 37 | 0.3385 | 0.1510 | 0.0069 | 0.0107 | 0 |
| 2025-07-01 | h15m | 37 | 0.3386 | 0.1411 | 0.0067 | 0.0106 | 0 |
| 2025-10-01 | fold | 37 | 0.2344 | 0.0675 | 0.1084 | 0.1084 | 0 |
| 2025-10-01 | roll30 | 37 | 0.2198 | 0.0235 | 0.1070 | 0.1070 | 0 |
| 2025-10-01 | roll90 | 37 | 0.2252 | 0.0780 | 0.1089 | 0.1089 | 0 |
| 2025-10-01 | h5m | 37 | 0.2390 | 0.0524 | 0.1088 | 0.1088 | 0 |
| 2025-10-01 | h15m | 37 | 0.2391 | 0.0518 | 0.1089 | 0.1089 | 0 |

**Factor media**

| Fold | Esquema | n_coins | var_removed | corr_lag0 | corr_lag1 | \|corr_lag1\| | n_failed |
|---|---|---:|---:|---:|---:|---:|---:|
| 2023-01-01 | fold | 38 | 0.5176 | 0.1181 | -0.0121 | 0.0284 | 0 |
| 2023-01-01 | roll30 | 38 | 0.5278 | 0.0240 | -0.0125 | 0.0304 | 0 |
| 2023-01-01 | roll90 | 38 | 0.5293 | 0.0638 | -0.0091 | 0.0292 | 0 |
| 2023-01-01 | h5m | 38 | 0.5191 | 0.1186 | -0.0120 | 0.0275 | 0 |
| 2023-01-01 | h15m | 38 | 0.5220 | 0.1243 | -0.0115 | 0.0268 | 0 |
| 2023-04-01 | fold | 38 | 0.4925 | 0.0807 | -0.0037 | 0.0333 | 0 |
| 2023-04-01 | roll30 | 38 | 0.5112 | 0.0445 | -0.0028 | 0.0369 | 0 |
| 2023-04-01 | roll90 | 38 | 0.5108 | 0.0503 | -0.0025 | 0.0390 | 0 |
| 2023-04-01 | h5m | 38 | 0.5057 | 0.0681 | -0.0079 | 0.0330 | 0 |
| 2023-04-01 | h15m | 38 | 0.5090 | 0.0619 | -0.0054 | 0.0318 | 0 |
| 2023-07-01 | fold | 39 | 0.4928 | 0.0760 | 0.0023 | 0.0237 | 0 |
| 2023-07-01 | roll30 | 39 | 0.4908 | 0.0223 | 0.0053 | 0.0264 | 0 |
| 2023-07-01 | roll90 | 39 | 0.4863 | 0.0411 | 0.0038 | 0.0226 | 0 |
| 2023-07-01 | h5m | 39 | 0.4874 | 0.0713 | 0.0024 | 0.0208 | 0 |
| 2023-07-01 | h15m | 39 | 0.4852 | 0.0620 | 0.0028 | 0.0212 | 0 |
| 2023-10-01 | fold | 32 | 0.5156 | 0.0766 | -0.0044 | 0.0185 | 0 |
| 2023-10-01 | roll30 | 32 | 0.5098 | 0.0313 | -0.0054 | 0.0157 | 0 |
| 2023-10-01 | roll90 | 32 | 0.5157 | 0.0489 | -0.0054 | 0.0154 | 0 |
| 2023-10-01 | h5m | 32 | 0.5172 | 0.0804 | -0.0047 | 0.0182 | 0 |
| 2023-10-01 | h15m | 32 | 0.5165 | 0.0857 | -0.0048 | 0.0182 | 0 |
| 2024-01-01 | fold | 38 | 0.5477 | 0.0845 | 0.0041 | 0.0213 | 0 |
| 2024-01-01 | roll30 | 38 | 0.5522 | 0.0238 | 0.0051 | 0.0189 | 0 |
| 2024-01-01 | roll90 | 38 | 0.5541 | 0.0433 | 0.0037 | 0.0195 | 0 |
| 2024-01-01 | h5m | 38 | 0.5492 | 0.0799 | 0.0053 | 0.0202 | 0 |
| 2024-01-01 | h15m | 38 | 0.5499 | 0.0764 | 0.0053 | 0.0194 | 0 |
| 2024-04-01 | fold | 37 | 0.6512 | 0.0867 | -0.0048 | 0.0200 | 0 |
| 2024-04-01 | roll30 | 37 | 0.6498 | 0.0327 | -0.0048 | 0.0219 | 0 |
| 2024-04-01 | roll90 | 37 | 0.6516 | 0.0559 | -0.0054 | 0.0207 | 0 |
| 2024-04-01 | h5m | 37 | 0.6509 | 0.0694 | -0.0041 | 0.0203 | 0 |
| 2024-04-01 | h15m | 37 | 0.6518 | 0.0650 | -0.0040 | 0.0198 | 0 |
| 2024-07-01 | fold | 36 | 0.6242 | 0.0559 | 0.0019 | 0.0165 | 0 |
| 2024-07-01 | roll30 | 36 | 0.6215 | 0.0212 | 0.0016 | 0.0165 | 0 |
| 2024-07-01 | roll90 | 36 | 0.6218 | 0.0396 | 0.0018 | 0.0164 | 0 |
| 2024-07-01 | h5m | 36 | 0.6243 | 0.0521 | 0.0019 | 0.0165 | 0 |
| 2024-07-01 | h15m | 36 | 0.6239 | 0.0493 | 0.0018 | 0.0164 | 0 |
| 2024-10-01 | fold | 37 | 0.6284 | 0.0816 | -0.0021 | 0.0113 | 0 |
| 2024-10-01 | roll30 | 37 | 0.6476 | 0.0423 | -0.0013 | 0.0129 | 0 |
| 2024-10-01 | roll90 | 37 | 0.6477 | 0.0645 | -0.0007 | 0.0119 | 0 |
| 2024-10-01 | h5m | 37 | 0.6272 | 0.0908 | -0.0028 | 0.0117 | 0 |
| 2024-10-01 | h15m | 37 | 0.6285 | 0.1006 | -0.0031 | 0.0113 | 0 |
| 2025-01-01 | fold | 39 | 0.6502 | 0.1202 | -0.0037 | 0.0164 | 0 |
| 2025-01-01 | roll30 | 39 | 0.6634 | 0.0276 | -0.0054 | 0.0136 | 0 |
| 2025-01-01 | roll90 | 39 | 0.6618 | 0.0406 | -0.0049 | 0.0130 | 0 |
| 2025-01-01 | h5m | 39 | 0.6495 | 0.1134 | -0.0043 | 0.0162 | 0 |
| 2025-01-01 | h15m | 39 | 0.6506 | 0.0739 | -0.0041 | 0.0160 | 0 |
| 2025-04-01 | fold | 39 | 0.6414 | 0.0691 | -0.0087 | 0.0202 | 0 |
| 2025-04-01 | roll30 | 39 | 0.6495 | 0.0287 | -0.0071 | 0.0203 | 0 |
| 2025-04-01 | roll90 | 39 | 0.6319 | 0.0723 | -0.0058 | 0.0203 | 0 |
| 2025-04-01 | h5m | 39 | 0.6418 | 0.0661 | -0.0087 | 0.0201 | 0 |
| 2025-04-01 | h15m | 39 | 0.6407 | 0.0690 | -0.0086 | 0.0202 | 0 |
| 2025-07-01 | fold | 38 | 0.6375 | 0.0840 | -0.0052 | 0.0219 | 0 |
| 2025-07-01 | roll30 | 38 | 0.6434 | 0.0235 | 0.0012 | 0.0200 | 0 |
| 2025-07-01 | roll90 | 38 | 0.6434 | 0.0400 | 0.0008 | 0.0200 | 0 |
| 2025-07-01 | h5m | 38 | 0.6374 | 0.0864 | -0.0047 | 0.0220 | 0 |
| 2025-07-01 | h15m | 38 | 0.6384 | 0.0908 | -0.0047 | 0.0216 | 0 |
| 2025-10-01 | fold | 38 | 0.6035 | 0.1838 | 0.0151 | 0.1618 | 0 |
| 2025-10-01 | roll30 | 38 | 0.6194 | 0.1449 | 0.0198 | 0.1631 | 0 |
| 2025-10-01 | roll90 | 38 | 0.6048 | 0.1078 | 0.0106 | 0.1564 | 0 |
| 2025-10-01 | h5m | 38 | 0.6029 | 0.1797 | 0.0101 | 0.1637 | 0 |
| 2025-10-01 | h15m | 38 | 0.6027 | 0.1850 | 0.0114 | 0.1645 | 0 |

**Factor PCA**

| Fold | Esquema | n_coins | var_removed | corr_lag0 | corr_lag1 | \|corr_lag1\| | n_failed |
|---|---|---:|---:|---:|---:|---:|---:|
| 2023-01-01 | fold | 38 | 0.5153 | 0.1299 | -0.0092 | 0.0265 | 0 |
| 2023-01-01 | roll30 | 38 | 0.5200 | 0.0329 | -0.0085 | 0.0271 | 0 |
| 2023-01-01 | roll90 | 38 | 0.5207 | 0.0821 | -0.0066 | 0.0264 | 0 |
| 2023-01-01 | h5m | 38 | 0.5197 | 0.1308 | -0.0087 | 0.0270 | 0 |
| 2023-01-01 | h15m | 38 | 0.5215 | 0.1302 | -0.0088 | 0.0276 | 0 |
| 2023-04-01 | fold | 38 | 0.4941 | 0.0983 | -0.0034 | 0.0336 | 0 |
| 2023-04-01 | roll30 | 38 | 0.5271 | 0.0383 | 0.0023 | 0.0363 | 0 |
| 2023-04-01 | roll90 | 38 | 0.5265 | 0.0467 | 0.0016 | 0.0341 | 0 |
| 2023-04-01 | h5m | 38 | 0.5016 | 0.0916 | -0.0042 | 0.0325 | 0 |
| 2023-04-01 | h15m | 38 | 0.5103 | 0.0883 | -0.0002 | 0.0317 | 0 |
| 2023-07-01 | fold | 39 | 0.4924 | 0.0713 | 0.0069 | 0.0266 | 0 |
| 2023-07-01 | roll30 | 39 | 0.4949 | 0.0313 | 0.0103 | 0.0239 | 0 |
| 2023-07-01 | roll90 | 39 | 0.4946 | 0.0351 | 0.0077 | 0.0236 | 0 |
| 2023-07-01 | h5m | 39 | 0.4953 | 0.0684 | 0.0077 | 0.0213 | 0 |
| 2023-07-01 | h15m | 39 | 0.4942 | 0.0695 | 0.0079 | 0.0223 | 0 |
| 2023-10-01 | fold | 32 | 0.5099 | 0.0817 | -0.0056 | 0.0168 | 0 |
| 2023-10-01 | roll30 | 32 | 0.5059 | 0.0314 | -0.0034 | 0.0150 | 0 |
| 2023-10-01 | roll90 | 32 | 0.5098 | 0.0571 | -0.0041 | 0.0146 | 0 |
| 2023-10-01 | h5m | 32 | 0.5160 | 0.1048 | -0.0056 | 0.0150 | 0 |
| 2023-10-01 | h15m | 32 | 0.5165 | 0.0976 | -0.0053 | 0.0146 | 0 |
| 2024-01-01 | fold | 38 | 0.5416 | 0.0814 | 0.0119 | 0.0215 | 0 |
| 2024-01-01 | roll30 | 38 | 0.5402 | 0.0360 | 0.0085 | 0.0209 | 0 |
| 2024-01-01 | roll90 | 38 | 0.5415 | 0.0486 | 0.0082 | 0.0207 | 0 |
| 2024-01-01 | h5m | 38 | 0.5373 | 0.1001 | 0.0161 | 0.0203 | 0 |
| 2024-01-01 | h15m | 38 | 0.5363 | 0.0994 | 0.0167 | 0.0207 | 0 |
| 2024-04-01 | fold | 37 | 0.6488 | 0.0754 | -0.0016 | 0.0218 | 0 |
| 2024-04-01 | roll30 | 37 | 0.6565 | 0.0462 | -0.0014 | 0.0244 | 0 |
| 2024-04-01 | roll90 | 37 | 0.6564 | 0.0618 | -0.0023 | 0.0230 | 0 |
| 2024-04-01 | h5m | 37 | 0.6467 | 0.0803 | -0.0005 | 0.0228 | 0 |
| 2024-04-01 | h15m | 37 | 0.6507 | 0.0833 | -0.0005 | 0.0219 | 0 |
| 2024-07-01 | fold | 36 | 0.6179 | 0.0605 | 0.0005 | 0.0161 | 0 |
| 2024-07-01 | roll30 | 36 | 0.6182 | 0.0228 | 0.0009 | 0.0159 | 0 |
| 2024-07-01 | roll90 | 36 | 0.6189 | 0.0471 | 0.0009 | 0.0157 | 0 |
| 2024-07-01 | h5m | 36 | 0.6178 | 0.0631 | 0.0007 | 0.0160 | 0 |
| 2024-07-01 | h15m | 36 | 0.6178 | 0.0544 | 0.0005 | 0.0159 | 0 |
| 2024-10-01 | fold | 37 | 0.6342 | 0.0910 | 0.0004 | 0.0100 | 0 |
| 2024-10-01 | roll30 | 37 | 0.6473 | 0.0333 | 0.0003 | 0.0137 | 0 |
| 2024-10-01 | roll90 | 37 | 0.6463 | 0.0576 | 0.0003 | 0.0106 | 0 |
| 2024-10-01 | h5m | 37 | 0.6318 | 0.0940 | -0.0003 | 0.0097 | 0 |
| 2024-10-01 | h15m | 37 | 0.6332 | 0.0845 | -0.0006 | 0.0096 | 0 |
| 2025-01-01 | fold | 39 | 0.6640 | 0.1056 | -0.0046 | 0.0147 | 0 |
| 2025-01-01 | roll30 | 39 | 0.6783 | 0.0282 | -0.0060 | 0.0141 | 0 |
| 2025-01-01 | roll90 | 39 | 0.6735 | 0.0494 | -0.0056 | 0.0131 | 0 |
| 2025-01-01 | h5m | 39 | 0.6691 | 0.0991 | -0.0043 | 0.0146 | 0 |
| 2025-01-01 | h15m | 39 | 0.6718 | 0.0975 | -0.0040 | 0.0145 | 0 |
| 2025-04-01 | fold | 39 | 0.6392 | 0.0754 | -0.0100 | 0.0209 | 0 |
| 2025-04-01 | roll30 | 39 | 0.6459 | 0.0452 | -0.0070 | 0.0209 | 0 |
| 2025-04-01 | roll90 | 39 | 0.6323 | 0.0794 | -0.0065 | 0.0212 | 0 |
| 2025-04-01 | h5m | 39 | 0.6384 | 0.0725 | -0.0102 | 0.0213 | 0 |
| 2025-04-01 | h15m | 39 | 0.6389 | 0.0815 | -0.0103 | 0.0213 | 0 |
| 2025-07-01 | fold | 38 | 0.6298 | 0.0988 | -0.0048 | 0.0206 | 0 |
| 2025-07-01 | roll30 | 38 | 0.6359 | 0.0232 | 0.0024 | 0.0188 | 0 |
| 2025-07-01 | roll90 | 38 | 0.6357 | 0.0457 | 0.0014 | 0.0190 | 0 |
| 2025-07-01 | h5m | 38 | 0.6291 | 0.0961 | -0.0049 | 0.0211 | 0 |
| 2025-07-01 | h15m | 38 | 0.6301 | 0.0944 | -0.0049 | 0.0206 | 0 |
| 2025-10-01 | fold | 38 | 0.6094 | 0.1831 | -0.0017 | 0.1667 | 0 |
| 2025-10-01 | roll30 | 38 | 0.6125 | 0.1474 | -0.0125 | 0.1595 | 0 |
| 2025-10-01 | roll90 | 38 | 0.6107 | 0.1250 | -0.0196 | 0.1735 | 0 |
| 2025-10-01 | h5m | 38 | 0.6091 | 0.1860 | -0.0091 | 0.1661 | 0 |
| 2025-10-01 | h15m | 38 | 0.6079 | 0.1859 | -0.0073 | 0.1761 | 0 |

### 4.2. Sesgo por iliquidez (`beta_study_bias.csv`)

Cociente `β_h/β_1m` por moneda; «Spearman» es la correlación entre el cociente y la iliquidez en train; las columnas de tercil son la mediana del cociente en cada tercil de liquidez. Solo BTC y media. Con 5m y 15m el cociente de las monedas más líquidas es ya distinto de 1 con el factor BTC.

| Fold | Factor | Horizonte | n_coins | Spearman | Mediana líquido | Mediana medio | Mediana ilíquido | Mediana total |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 2023-01-01 | BTC | 5m | 37 | 0.5486 | 1.0455 | 1.0571 | 1.0722 | 1.0528 |
| 2023-01-01 | BTC | 15m | 37 | 0.5546 | 1.0607 | 1.0770 | 1.1048 | 1.0743 |
| 2023-01-01 | media | 5m | 38 | 0.5071 | 0.9912 | 0.9970 | 1.0005 | 0.9953 |
| 2023-01-01 | media | 15m | 38 | 0.5154 | 0.9818 | 0.9990 | 1.0094 | 0.9964 |
| 2023-04-01 | BTC | 5m | 37 | 0.8533 | 1.0487 | 1.0591 | 1.1048 | 1.0601 |
| 2023-04-01 | BTC | 15m | 37 | 0.8459 | 1.0711 | 1.0941 | 1.1460 | 1.0927 |
| 2023-04-01 | media | 5m | 38 | 0.8540 | 0.9778 | 0.9899 | 1.0024 | 0.9881 |
| 2023-04-01 | media | 15m | 38 | 0.8540 | 0.9629 | 0.9856 | 1.0067 | 0.9856 |
| 2023-07-01 | BTC | 5m | 38 | 0.8303 | 1.0694 | 1.0902 | 1.1849 | 1.0882 |
| 2023-07-01 | BTC | 15m | 38 | 0.7754 | 1.0862 | 1.1153 | 1.2166 | 1.1092 |
| 2023-07-01 | media | 5m | 39 | 0.7550 | 0.9704 | 0.9831 | 1.0496 | 0.9820 |
| 2023-07-01 | media | 15m | 39 | 0.8008 | 0.9646 | 0.9808 | 1.0458 | 0.9778 |
| 2023-10-01 | BTC | 5m | 31 | 0.6281 | 1.0875 | 1.1088 | 1.1551 | 1.1093 |
| 2023-10-01 | BTC | 15m | 31 | 0.5533 | 1.0926 | 1.1362 | 1.1814 | 1.1417 |
| 2023-10-01 | media | 5m | 32 | 0.4899 | 0.9850 | 0.9931 | 1.0188 | 0.9918 |
| 2023-10-01 | media | 15m | 32 | 0.4309 | 0.9702 | 0.9957 | 1.0263 | 0.9952 |
| 2024-01-01 | BTC | 5m | 37 | 0.6379 | 1.0494 | 1.0825 | 1.1292 | 1.0839 |
| 2024-01-01 | BTC | 15m | 37 | 0.5976 | 1.0745 | 1.1116 | 1.1771 | 1.1082 |
| 2024-01-01 | media | 5m | 38 | 0.4672 | 0.9832 | 0.9935 | 1.0267 | 0.9971 |
| 2024-01-01 | media | 15m | 38 | 0.5292 | 0.9773 | 0.9969 | 1.0302 | 0.9987 |
| 2024-04-01 | BTC | 5m | 36 | 0.5291 | 1.0424 | 1.0726 | 1.0825 | 1.0652 |
| 2024-04-01 | BTC | 15m | 36 | 0.4287 | 1.0714 | 1.0969 | 1.0955 | 1.0920 |
| 2024-04-01 | media | 5m | 37 | 0.5596 | 0.9889 | 1.0039 | 1.0187 | 1.0024 |
| 2024-04-01 | media | 15m | 37 | 0.5285 | 0.9873 | 1.0132 | 1.0239 | 1.0003 |
| 2024-07-01 | BTC | 5m | 36 | 0.3738 | 1.0461 | 1.0637 | 1.0682 | 1.0586 |
| 2024-07-01 | BTC | 15m | 36 | 0.1980 | 1.0773 | 1.0953 | 1.0835 | 1.0839 |
| 2024-07-01 | media | 5m | 37 | 0.3319 | 0.9913 | 1.0035 | 1.0048 | 1.0028 |
| 2024-07-01 | media | 15m | 37 | 0.2787 | 0.9923 | 1.0095 | 1.0074 | 1.0066 |
| 2024-10-01 | BTC | 5m | 36 | 0.4232 | 1.0390 | 1.0488 | 1.0505 | 1.0436 |
| 2024-10-01 | BTC | 15m | 36 | 0.1350 | 1.0593 | 1.0912 | 1.0739 | 1.0744 |
| 2024-10-01 | media | 5m | 37 | 0.2037 | 0.9927 | 1.0018 | 1.0013 | 0.9998 |
| 2024-10-01 | media | 15m | 37 | 0.1514 | 0.9880 | 1.0107 | 0.9979 | 1.0011 |
| 2025-01-01 | BTC | 5m | 38 | 0.2650 | 1.0475 | 1.0534 | 1.0602 | 1.0497 |
| 2025-01-01 | BTC | 15m | 38 | 0.1160 | 1.0573 | 1.0647 | 1.0553 | 1.0602 |
| 2025-01-01 | media | 5m | 39 | 0.1338 | 0.9984 | 0.9957 | 0.9995 | 0.9984 |
| 2025-01-01 | media | 15m | 39 | 0.1986 | 0.9914 | 0.9997 | 1.0032 | 0.9997 |
| 2025-04-01 | BTC | 5m | 38 | 0.4151 | 1.0383 | 1.0435 | 1.0559 | 1.0429 |
| 2025-04-01 | BTC | 15m | 38 | 0.3642 | 1.0440 | 1.0519 | 1.0616 | 1.0510 |
| 2025-04-01 | media | 5m | 39 | 0.3633 | 0.9905 | 0.9970 | 1.0098 | 0.9970 |
| 2025-04-01 | media | 15m | 39 | 0.4025 | 0.9875 | 0.9977 | 1.0061 | 0.9977 |
| 2025-07-01 | BTC | 5m | 37 | 0.3603 | 1.0366 | 1.0370 | 1.0470 | 1.0381 |
| 2025-07-01 | BTC | 15m | 37 | 0.2696 | 1.0449 | 1.0485 | 1.0677 | 1.0497 |
| 2025-07-01 | media | 5m | 38 | 0.4668 | 0.9899 | 1.0019 | 1.0041 | 0.9994 |
| 2025-07-01 | media | 15m | 38 | 0.4352 | 0.9878 | 0.9969 | 1.0079 | 0.9946 |
| 2025-10-01 | BTC | 5m | 37 | 0.5167 | 1.0272 | 1.0362 | 1.0475 | 1.0361 |
| 2025-10-01 | BTC | 15m | 37 | 0.3768 | 1.0316 | 1.0409 | 1.0533 | 1.0418 |
| 2025-10-01 | media | 5m | 38 | 0.6048 | 0.9871 | 1.0009 | 1.0062 | 1.0009 |
| 2025-10-01 | media | 15m | 38 | 0.4386 | 0.9862 | 0.9996 | 1.0073 | 0.9996 |

**Resumen de las 12 tablas** (mediana de las medianas por tercil entre folds): con el factor BTC, `β_5m/β_1m` = 1,0458 (líquido), 1,0581 (medio) y 1,0702 (ilíquido), y `β_15m/β_1m` = 1,0659, 1,0927 y 1,0895; con el factor media, `β_5m/β_1m` = 0,9894, 0,9970 y 1,0055, y `β_15m/β_1m` = 0,9868, 0,9983 y 1,0076. Spearman medio entre folds: BTC 0,5318 (5m) y 0,4346 (15m); media 0,4781 (5m) y 0,4637 (15m). El Spearman es positivo (el cociente crece con la iliquidez) en **los 12 folds** en las cuatro combinaciones. La mediana del cociente del tercil ilíquido es mayor que la del líquido en los 12 folds, salvo uno con BTC a 15m. Con el factor BTC el cociente es mayor que 1 en los tres terciles (la beta a 1 min queda por debajo de la de 5 y 15 min incluso en monedas líquidas); con el factor media es ≈ 1 y solo se separa de 1 en los extremos, en torno a ±1 %.

### 4.3. Folds ganados y regla (`beta_study_decision.csv`)

| Esquema | Factor | Pregunta | Folds | Folds ganados | Mínimo | ¿Pasa? | Folds con Spearman > 0 |
|---|---|---|---:|---:|---:|---|---:|
| roll30 | BTC | A | 12 | 7 | 9 | no |  |
| roll30 | media | A | 12 | 8 | 9 | no |  |
| roll30 | PCA | A | 12 | 10 | 9 | sí |  |
| roll30 | todos | A | 12 | 7 | 9 | no |  |
| roll90 | BTC | A | 12 | 8 | 9 | no |  |
| roll90 | media | A | 12 | 9 | 9 | sí |  |
| roll90 | PCA | A | 12 | 9 | 9 | sí |  |
| roll90 | todos | A | 12 | 8 | 9 | no |  |
| h5m | BTC | B | 12 | 5 | 9 | no | 12 |
| h5m | media | B | 12 | 8 | 9 | no | 12 |
| h5m | PCA | B | 12 | 8 | 9 | no |  |
| h5m | todos | B | 12 | 5 | 9 | no |  |
| h15m | BTC | B | 12 | 5 | 9 | no | 12 |
| h15m | media | B | 12 | 11 | 9 | sí | 12 |
| h15m | PCA | B | 12 | 7 | 9 | no |  |
| h15m | todos | B | 12 | 5 | 9 | no |  |

### 4.4. Contraste independiente y reproducibilidad

> Los tres puntos siguientes son de la primera ejecución (noviembre). Comprueban el código, que no ha cambiado en estos cálculos; sus cifras no coinciden con las tablas nuevas.

- **Contraste con numpy puro del fold 2025T1** (cov/var y `np.linalg.lstsq`, sin pasar por los modelos ni por `beta_study`; retornos de 1 min de la caché del panel y de 5 y 15 min de `horizon_returns_from_cache`): `var_removed`, `corr_lag0`, `corr_lag1` y `|corr_lag1|` (mediana entre monedas) de `fold`, `h5m` y `h15m` para BTC y media coinciden con el CSV en las 10 cifras significativas con que se escribe; la beta de ETHUSDT por `lstsq` y por cov/var difiere en 7e-14 (BTC) y 3e-15 (media). La mediana del cociente (total y por tercil) coincide. ETHUSDT (BTC): `β_1m` = 0,98094237, `β_5m` = 0,98516893, `β_15m` = 0,98552571. 1000SATSUSDT no entra en ese fold (0 % de datos válidos en train); como moneda poco líquida se tomó APEUSDT (2,27 % de minutos no válidos, la más ilíquida del fold): `β_1m` = 1,2206682, `β_5m` = 1,313335 (cociente 1,0759149) y `β_15m` = 1,2976124 con el factor BTC.
- **Spearman con empates:** se calcula con rangos promediados (el Pearson de los rangos de iliquidez y de cociente, con los empates promediados), así que no depende del orden de las monedas; los terciles desempatan por iliquidez y, a igualdad, por símbolo alfabético. Contrastado con numpy y `scipy.stats.spearmanr` en 2025T1: BTC 5m 0,2701 y 15m 0,1390; media 5m 0,2283 y 15m 0,2730, iguales al CSV.
- **Regeneración:** con el Spearman de rangos promediados se volvió a ejecutar el estudio completo dos veces con los paneles en caché (621 s y 678 s) y los tres CSV salieron idénticos byte a byte (`md5`: `beta_study_bias.csv` 7005bec3…, `beta_study_decision.csv` a173b0d2…, `beta_study_diagnostics.csv` b5e73218…). `beta_study_diagnostics.csv` no cambió respecto a la ejecución con Spearman por rango `first`; en `beta_study_decision.csv` solo cambió el recuento de folds con Spearman > 0 de `h5m` con media (de 11 a 10). Ejecutar solo el fold 2025T1 da las mismas filas que ese fold dentro de la ejecución completa.
- **Magnitud (cifras nuevas).** Mediana entre folds de la diferencia con `fold`: `roll30` quita 0,0067 (BTC), 0,0070 (media) y 0,0054 (PCA) más de `var_removed` y baja `corr_lag0` en 0,052, 0,050 y 0,048; `roll90`, 0,0060, 0,0036 y 0,0038 de `var_removed` y −0,029, −0,033 y −0,035 de `corr_lag0`; `h5m` y `h15m` cambian `var_removed` y `|corr_lag1|` en 10⁻³ a 10⁻⁴ y `corr_lag0` en menos de 0,01. `corr_lag0` baja con `roll30` en 11, 12 y 12 folds, pero `var_removed` solo sube en 8, 8 y 10; la regla exige las dos a la vez.

---

## 5. Decisión

Regla de la §2 aplicada tal cual a la tabla 4.3: una alternativa se adopta solo si gana en **≥ 9 de 12 folds para cada uno de los tres factores**.

- **A, beta móvil:** `roll30` gana en 7 folds con BTC, 8 con media y 10 con PCA. `roll90`, en 8, 9 y 9: falla solo con BTC y **por un fold**. **Ninguna pasa.**
- **B, beta a 5 y 15 min:** `h5m` gana en 5 (BTC), 8 (media) y 8 (PCA); `h15m`, en 5, 11 y 7. Con BTC no llega a 9 en ninguna. **Ninguna pasa.**

**Decisión: se mantienen las betas por fold a 1 min** (la opción más simple y la ya implementada). Es una decisión de la regla, no de la magnitud, y **la beta móvil es un caso cercano que conviene comentar con el tutor**:
- En la primera ejecución se quedaba a un fold `roll30`; ahora es `roll90`. Que cambie cuál es la más cercana indica que estos recuentos son sensibles a qué monedas entran.
- Las dos bajan `corr_lag0` en casi todos los folds (`roll30`, unos 0,05 de mediana, frente a valores de `fold` de 0,05 a 0,18), pero `var_removed` casi no cambia (+0,004 a +0,007), en cantidades que pueden ser ruido.
- El resultado de A no es «la beta móvil no ayuda», sino «no mejora lo bastante en las dos métricas a la vez».

Las mejoras de `h5m` y `h15m` sí son pequeñas (§4.4). La parte secundaria de B sí sale: con el factor BTC la beta a 1 min queda por debajo de la de 5 y 15 min, y el cociente crece con la iliquidez en los 12 folds (§4.2). Eso no cambia la decisión, pero es el dato para el control de Epps (MIAX-070) y para comentarlo con el tutor.

---

## 6. Qué no se ha verificado

- Es **un solo periodo** (2023T1 a 2025T4), con 35 a 40 monedas en el universo de cada trimestre y entre 32 y 39 que pasan el filtro del 50 % de datos válidos en train (D-37). Ese filtro deja fuera como mucho el 9 % del universo (3 de 35 en 2023T4). Aun así importa, porque las que quedan fuera pueden ser de las más ilíquidas, justo las que más sesgo de Epps deberían mostrar.
- Solo se han probado ventanas de **30 y 90 días** con reajuste cada 7 días; el PCA móvil es un reajuste semanal, no un PCA recursivo.
- **No se mide aún el efecto sobre el grafo** de lead-lag: solo el residuo.
- La regla de ≥ 9 de 12 folds y las ventanas son decisiones de criterio, pendientes de comentar con el tutor.
- El retardo 1 (`corr_lag1`) solo se **mide**, no se corrige (betas con retardos: MIAX-216).
- **La composición de monedas no se aparea entre esquemas:** la mediana de cada esquema se calcula sobre conjuntos de monedas y de minutos algo distintos (cambia `n_coins`; en la media y el PCA el factor de cada esquema también cambia). Una victoria puede venir en parte de la composición y no solo de la beta.
- **No se aplicó `check_factor_model` al esquema móvil:** queda cubierto por los tests de no-fuga propios y porque los tres modelos ya pasan su contrato.

---

## 7. Cómo regenerarlo

```bash
python -m miax.eval beta-study --windows 30 90 --horizons 1m 5m 15m
```

Por defecto recorre los 12 trimestres de D-37 (`--tests` acepta otros inicios de trimestre, `YYYY-MM-DD` en UTC). Lee la caché de velas y guarda el panel de cada fold (12 + 3 meses con las monedas del trimestre de prueba) en `data/processed/panel/1m/`; `--rebuild` lo reconstruye. **Coste de disco:** un panel de 15 meses por fold en `data/processed/panel/1m/`, solapados un 75 % entre folds contiguos; en total varios GB, ignorados por git. Escribe `beta_study_diagnostics.csv`, `beta_study_bias.csv` y `beta_study_decision.csv` en `reports/tables/` (ignorada por git), con orden y formato numérico fijos: misma entrada, mismo CSV byte a byte. Códigos de salida: 0 bien, 1 si falla el trabajo (trimestre fuera del universo, sin caché), 2 si los argumentos no valen. Desde Python: `miax.eval.compare_schemes` y `miax.eval.write_tables`.

---

## 8. Relacionado

- MIAX-054 (métrica oficial de caída de correlación) y MIAX-055 (comparación de los tres factores): usan el esquema que salga de aquí.
- MIAX-070 (control de Epps): estudia el mismo fenómeno desde la correlación.
- MIAX-216 (betas con retardos): trata el retraso respecto al mercado que aquí solo se mide.
