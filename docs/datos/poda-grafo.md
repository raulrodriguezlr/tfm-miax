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
| Correlación, 1 min | 0 | sin límite | 764,5 | 0,516 | 100 % | 0 % |
| Correlación, 1 min | 0,005 | 5 | 193,5 | 0,131 | 100 % | 0 % |
| Correlación, 1 min | 0,010 | 8 | 166 | 0,109 | 97 % | 0 % |
| **Correlación, 1 min** | **0,010** | **sin límite** | **200,5** | **0,135** | **97 %** | **0 %** |
| Correlación, 1 min | 0,015 | sin límite | 92 | 0,064 | 80 % | 9 % |
| **PCMCI, 5 min** | **0** | **sin límite** | **125,5** | **0,082** | **92 %** | **1 %** |
| PCMCI, 5 min | 0,010 | 8 | 123 | 0,081 | 91 % | 1 % |
| PCMCI, 5 min | 0,015 | sin límite | 53,5 | 0,035 | 70 % | 18 % |

- **Correlación: suelo 0,010 y sin máximo de entrantes.** El suelo es el mismo de D-58. Con un año de datos los pesos débiles se quedan más cerca de cero, así que el suelo ya deja un 13 % de densidad y el máximo sobra.
- **PCMCI: sin poda.** Al descontar a los demás padres ya deja un grafo ralo (8 % de los pares). Podarlo solo quitaría cobertura.
- Los valores están en `TRAIN_PRUNING` (`miax.graph`). Los valores por defecto de `prune_edges` **no cambian**: siguen siendo los de los grafos trimestrales.

### 6.3. Los 12 folds (solo descripción)

| Fold | Correlación: densidad sin podar | Correlación: densidad | Con entrantes | PCMCI: densidad | Con entrantes |
|---|---|---|---|---|---|
| 2023T1 | 0,595 | 0,176 | 95 % | 0,063 | 87 % |
| 2023T2 | 0,615 | 0,161 | 89 % | 0,056 | 87 % |
| 2023T3 | 0,608 | 0,163 | 95 % | 0,046 | 79 % |
| 2023T4 | 0,657 | 0,217 | 100 % | 0,045 | 78 % |
| 2024T1 | 0,899 | **0,737** | 100 % | 0,068 | 97 % |
| 2024T2 | 0,951 | **0,819** | 100 % | 0,119 | 100 % |
| 2024T3 | 0,842 | **0,629** | 100 % | 0,132 | 100 % |
| 2024T4 | 0,776 | **0,453** | 100 % | 0,095 | 97 % |
| 2025T1 | 0,654 | 0,174 | 100 % | 0,119 | 100 % |
| 2025T2 | 0,548 | 0,123 | 95 % | 0,102 | 95 % |
| 2025T3 | 0,579 | 0,129 | 87 % | 0,137 | 100 % |
| 2025T4 | 0,664 | 0,204 | 95 % | 0,145 | 95 % |
| **Mediana** | 0,656 | 0,190 | 97 % | 0,099 | 96 % |

- **En ocho de los 12 folds la poda de la correlación funciona:** la densidad queda entre 0,12 y 0,22.
- **En los cuatro de 2024 no:** queda entre 0,45 y 0,82, casi una malla. La causa es otra vez **PEPE** (D-76), porque los meses en que su precio iba a saltos caen dentro de esos trains. Al repetirlos con el universo sin PEPE:

| Fold | Correlación, con PEPE | Correlación, sin PEPE | PCMCI, con PEPE | PCMCI, sin PEPE |
|---|---|---|---|---|
| 2024T1 | 1036 | 180 | 95 | 64 |
| 2024T2 | 1091 | 150 | 159 | 93 |
| 2024T3 | 838 | 103 | 176 | 116 |
| 2024T4 | 604 | 89 | 127 | 100 |

  Son aristas tras la poda elegida. PEPE solo puede tener 74 aristas propias como mucho (72 en los tres últimos), así que en la correlación la bajada está sobre todo **entre las demás monedas**. En PCMCI la bajada cabe entera en esas aristas propias, y con esta prueba no se puede separar una cosa de la otra.
- **PCMCI aguanta mucho mejor** a PEPE: su densidad no pasa de 0,15 en ningún fold. Su punto débil es 2023, donde entre el 78 % y el 87 % de las monedas tienen algún entrante.
- **2024T4 confirma el caso que se escapaba** en [2024t1.md](2024t1.md): su salto mediano en train es pequeño, pero los cinco meses malos bastan para llenar el grafo. Un límite medido sobre el train entero no lo detectaría; medido mes a mes, sí.

### 6.4. Qué se hace con 2024

No se añade un máximo de entrantes para tapar 2024: sería elegir mirando los folds de evaluación, y podar no quita las aristas falsas, solo limita cuántas quedan. El arreglo está en el factor y lo decide el equipo en la **MIAX-246**. Si se decidiera no tocar el factor, el máximo de 8 dejaría esos cuatro folds en torno a 0,21 de densidad, y habría que añadirlo como decisión explícita.
