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

> **Recalibrado otra vez en MIAX-246 (2026-12-26)**, ahora sin las monedas de precio a saltos en el factor (en 2022, JASMY y SLP). Con la misma regla y los mismos trimestres, la poda de los grafos trimestrales **no cambia** (§3); la del grafo de correlación de 12 meses **sí** (§6). Todas las tablas son las nuevas.

## 3. Calibración (2022)

Grafo sin podar: 39 monedas de mediana y 750 aristas, densidad mediana **0,50**. Medianas de los cuatro trimestres:

| Suelo | Máx. entrantes | Aristas | Densidad | Con entrantes | Aislados | Peso conservado |
|---|---|---|---|---|---|---|
| 0 | sin límite | 750 | 0,501 | 100 % | 0 % | 100 % |
| 0 | 5 | 195 | 0,132 | 100 % | 0 % | 39 % |
| 0 | 8 | 309,5 | 0,208 | 100 % | 0 % | 55 % |
| 0,01 | 5 | 191,5 | 0,129 | 100 % | 0 % | 39 % |
| **0,01** | **8** | **295,5** | **0,199** | **100 %** | **0 %** | **54 %** |
| 0,01 | sin límite | 583 | 0,392 | 100 % | 0 % | 88 % |
| 0,015 | 8 | 215 | 0,143 | 95 % | 0 % | 46 % |
| 0,015 | sin límite | 303,5 | 0,208 | 95 % | 0 % | 60 % |
| 0,02 | 8 | 130 | 0,088 | 83 % | 10 % | 32 % |

(La tabla completa tiene las 16 combinaciones.)

**Elegida: suelo 0,010 y como mucho 8 entrantes por nodo.** Es la candidata que más aristas conserva. Sin suelo, 8 entrantes dejan una densidad del 20,8 %, justo por encima del 20 %; sin máximo de entrantes, el suelo 0,010 deja el 39 %. Son los valores por defecto de `prune_edges`.

**Pasa por muy poco:** su densidad es 0,1994 y el tope, 0,20 (antes de la MIAX-246 era 0,195). Un cambio pequeño en los datos de 2022 podría llevar a otra combinación. La siguiente candidata, 0,015 y 8 entrantes, deja 215 aristas.

## 4. Cómo quedan los 12 folds de D-37 (solo descripción)

| Fold | Monedas | Aristas sin podar | Densidad sin podar | Aristas podadas | Densidad | Con entrantes | Aislados | Peso conservado |
|---|---|---|---|---|---|---|---|---|
| 2023T1 | 38 | 672 | 0,478 | 270 | 0,192 | 100 % | 0 % | 53 % |
| 2023T2 | 38 | 614 | 0,437 | 292 | 0,208 | 100 % | 0 % | 59 % |
| 2023T3 | 39 | 471 | 0,318 | 273 | 0,184 | 100 % | 0 % | 67 % |
| 2023T4 | 32 | 368 | 0,371 | 190 | 0,192 | 100 % | 0 % | 62 % |
| 2024T1 | 38 | 325 | 0,231 | 172 | 0,122 | 97 % | 3 % | 63 % |
| 2024T2 | 37 | 385 | 0,289 | 219 | 0,164 | 100 % | 0 % | 66 % |
| 2024T3 | 37 | 280 | 0,210 | 167 | 0,125 | 86 % | 3 % | 69 % |
| 2024T4 | 37 | 433 | 0,325 | 223 | 0,167 | 95 % | 0 % | 62 % |
| 2025T1 | 39 | 705 | 0,476 | 280 | 0,189 | 100 % | 0 % | 51 % |
| 2025T2 | 39 | 725 | 0,489 | 290 | 0,196 | 97 % | 0 % | 52 % |
| 2025T3 | 38 | 722 | 0,514 | 290 | 0,206 | 100 % | 0 % | 54 % |
| 2025T4 | 38 | 935 | 0,665 | 301 | 0,214 | 100 % | 0 % | 46 % |
| **Mediana** | 38 | 542,5 | 0,404 | 271,5 | **0,190** | **100 %** | 0 % | 61 % |

- **El grafo deja de ser una malla:** la densidad baja de 0,40 a 0,19 de mediana y se mueve entre 0,12 y 0,21 en todos los folds. Es estable: lo fija sobre todo el máximo de entrantes.
- **2024 es algo más ralo, pero no frágil.** El peor fold (2024T3) deja el 86 % de las monedas con entrantes y aísla al 3 %. Con la caché incompleta y el suelo 0,015 dejaba sin entrantes al 41 % y aislaba al 24 %: **el suelo frágil era, sobre todo, un efecto de la caché incompleta**; no hace falta un suelo relativo.
- **2024T1 ya no es raro:** sin podar pasa de 1234 aristas (densidad 0,88) a 325 (0,23). Lo inflaba PEPE dentro del factor (MIAX-237, [2024t1.md](2024t1.md)), y podar no lo arreglaba, solo limitaba cuántas aristas falsas quedaban.
- **No se reelige con estos datos:** los folds de evaluación solo describen.

## 5. Qué no responde

- No mide qué monedas lideran ni la reciprocidad (073), ni fija el formato `B → C` (074).
- Se calcula sobre el trimestre de test, como 056 y D-54. El grafo de verdad se construye con el train de cada fold (D-05, MIAX-137), y tiene su propia calibración en §6.
- La regla mira la estructura del grafo, no su utilidad para predecir: si el máximo de entrantes debe ser 5 u 8 para el modelo lo dirá la Épica 8.

## 6. Poda de los grafos que usará el modelo (MIAX-235)

### 6.1. Por qué hace falta otra calibración

Los valores de §3 salen de grafos de **un trimestre** y de la correlación a 1 minuto. El modelo recibirá grafos estimados con los **12 meses de train**, y también con **PCMCI a 5 minutos** (D-72). Con cuatro veces más datos hay más aristas significativas y más débiles, y el peso de PCMCI es una correlación parcial, en otra escala. No hay motivo para que sirvan los mismos valores.

- **Misma regla y mismos trimestres:** `choose_pruning` con densidad ≤ 0,20 y cobertura ≥ 90 %, sobre los folds de test de 2022. El grafo sale ahora del train de esos folds, que son los 12 meses anteriores a cada trimestre.
- **Rejilla:** suelos 0; 0,005; 0,01; 0,015; 0,02; 0,03 y máximos 3, 5, 8 y sin límite.
- **Caso añadido antes de ver los datos:** si ni el grafo sin podar llega al 90 % de cobertura, se exige no perder cobertura. No ha hecho falta usarlo.
- **Sin fuga:** ni el factor, ni los p-valores, ni la elección ven el trimestre de test.

```bash
python -m miax.eval prune-study --window train --method lead_lag --jobs 3   # calibración, 2022
python -m miax.eval prune-study --window train --method pcmci --jobs 3
```

Con `--tests` y otro `--prefix` se describen los 12 folds. Conviene no lanzar a la vez dos estudios que tengan que rehacer el mismo panel: escriben los mismos ficheros y uno falla.

### 6.2. Valores elegidos con 2022

Medianas de los cuatro trimestres:

| Método | Suelo | Máx. entrantes | Aristas | Densidad | Con entrantes | Aislados |
|---|---|---|---|---|---|---|
| Correlación, 1 min | 0 | sin límite | 765 | 0,507 | 100 % | 0 % |
| **Correlación, 1 min** | **0** | **5** | **195** | **0,132** | **100 %** | **0 %** |
| Correlación, 1 min | 0 | 8 | 310 | 0,209 | 100 % | 0 % |
| Correlación, 1 min | 0,005 | 5 | 195 | 0,132 | 100 % | 0 % |
| Correlación, 1 min | 0,010 | 8 | 147,5 | 0,102 | 91 % | 4 % |
| Correlación, 1 min | 0,010 | sin límite | 179 | 0,124 | 91 % | 4 % |
| Correlación, 1 min | 0,015 | sin límite | 46,5 | 0,032 | 50 % | 32 % |
| **PCMCI, 5 min** | **0** | **sin límite** | **123** | **0,082** | **95 %** | **0 %** |
| PCMCI, 5 min | 0,010 | 8 | 117,5 | 0,079 | 94 % | 0 % |
| PCMCI, 5 min | 0,015 | sin límite | 42 | 0,029 | 62 % | 22 % |

- **Correlación: sin suelo y con 5 entrantes por moneda** (desde la MIAX-246). Cada moneda conserva las 5 relaciones entrantes de más peso.
- **PCMCI: sin poda.** Al descontar a los demás padres ya deja un grafo ralo (8 % de los pares). Podarlo solo quitaría cobertura.
- Los valores están en `TRAIN_PRUNING` (`miax.graph`). Los valores por defecto de `prune_edges` **no cambian**: siguen siendo los de los grafos trimestrales.

**Por qué cambia la de correlación.** Antes ganaba el suelo 0,010 sin máximo de entrantes, con 200,5 aristas frente a unas 195. Al sacar a JASMY y a SLP del factor de 2022, ese suelo deja 179 aristas, y la regla, que elige la que más conserva, pasa a los 5 entrantes. Dos cosas que conviene saber:

- **La diferencia es pequeña** (195 frente a 179). No es una elección muy firme.
- **Sale solo de 2022.** No se ha mirado cómo quedan los folds de evaluación para elegirla: la regla es la misma y se fijó antes.

### 6.3. Los 12 folds (solo descripción)

| Fold | Correlación: densidad sin podar | Correlación: densidad | Con entrantes | PCMCI: densidad | Con entrantes |
|---|---|---|---|---|---|
| 2023T1 | 0,617 | 0,135 | 100 % | 0,053 | 79 % |
| 2023T2 | 0,615 | 0,135 | 100 % | 0,056 | 87 % |
| 2023T3 | 0,608 | 0,132 | 100 % | 0,046 | 79 % |
| 2023T4 | 0,657 | 0,161 | 100 % | 0,045 | 78 % |
| 2024T1 | 0,531 | 0,133 | 100 % | 0,047 | 89 % |
| 2024T2 | 0,483 | 0,137 | 100 % | 0,077 | 95 % |
| 2024T3 | 0,465 | 0,137 | 100 % | 0,089 | 97 % |
| 2024T4 | 0,380 | 0,139 | 100 % | 0,080 | 95 % |
| 2025T1 | 0,534 | 0,132 | 100 % | 0,113 | 100 % |
| 2025T2 | 0,548 | 0,132 | 100 % | 0,102 | 95 % |
| 2025T3 | 0,579 | 0,135 | 100 % | 0,137 | 100 % |
| 2025T4 | 0,664 | 0,135 | 100 % | 0,145 | 95 % |
| **Mediana** | 0,563 | 0,135 | 100 % | 0,078 | 95 % |

- **La densidad de la correlación queda entre 0,13 y 0,16 en los 12 folds** y todas las monedas tienen algún entrante. Con un máximo de 5 entrantes casi no puede ser de otra manera: ese máximo fija el tamaño del grafo.
- **Por eso la densidad ya no avisa de un trimestre raro.** Para detectar un problema como el de PEPE hay que mirar el grafo **sin podar**.
- **2024 deja de ser una malla también sin podar.** Estas son las densidades antes y después de sacar a PEPE del factor:

| Fold | Correlación sin podar, antes | Ahora | Con la poda anterior, antes | Con esa misma poda, ahora |
|---|---|---|---|---|
| 2024T1 | 0,899 | 0,531 | 0,737 | 0,128 |
| 2024T2 | 0,951 | 0,483 | 0,819 | 0,113 |
| 2024T3 | 0,842 | 0,465 | 0,629 | 0,078 |
| 2024T4 | 0,776 | 0,380 | 0,453 | 0,067 |

  La poda anterior es el suelo 0,010 sin máximo. Es decir, **lo que arregla 2024 es el factor, no el cambio de poda**: con los valores de antes la densidad también habría bajado a niveles normales, aunque en 2024T4 el 19 % de las monedas se habría quedado sin entrantes.
- **PCMCI** no pasa de 0,15 en ningún fold. Su punto débil sigue siendo 2023, donde entre el 78 % y el 87 % de las monedas tienen algún entrante, y ahora también 2024T1 (89 %).

### 6.4. Qué se hizo con 2024

En la MIAX-235 no se añadió un máximo de entrantes para tapar 2024: habría sido elegir mirando los folds de evaluación, y podar no quita las aristas falsas, solo limita cuántas quedan. El arreglo estaba en el factor, y los tres lo decidieron en la **MIAX-246**: las monedas de precio a saltos no entran en él ([2024t1.md](2024t1.md), §8).

El máximo de 5 entrantes que hay ahora **no contradice eso**: lo elige la regla con los datos de 2022, y 2024 ya estaba arreglado sin él.
