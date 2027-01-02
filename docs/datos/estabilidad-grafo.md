# Estabilidad del grafo en el tiempo (Épica 6)

El grafo de lead-lag dice qué moneda adelanta a cuál. Si esas relaciones cambian de un trimestre a otro, usar el grafo de ayer para predecir mañana pierde sentido. Esta página reúne lo que se mide en la Épica 6, ticket a ticket.

## Figura de la memoria (MIAX-099)

```bash
python -m miax.viz graph-evolution
```

Unos segundos, a partir de los grafos de la sección 1: hay que haberlos calculado antes y tienen que estar las 55 ventanas de cada método. Deja `reports/figures/graph_evolution_3m.png` y `.pdf`, que no se versionan. Resume las secciones 1 a 3 en tres paneles:

- **(a) Un grafo de PCMCI por año**, siempre el del cuarto trimestre. Cada moneda ocupa el mismo sitio en los cinco. En azul, las relaciones que ya estaban tres meses antes. En naranja, las que no estaban. En gris, las que no se pueden comparar porque alguna de las dos monedas no se podía observar entonces.
- **(b) El parecido con la ventana de tres meses antes** (el exceso de la §2), con los dos métodos. La línea de 0,2 es el límite que se fijó para la mediana, no para cada punto.
- **(c) El núcleo que persiste** (§3.3): las 22 parejas de PCMCI, ventana a ventana.

| Trimestre | Relaciones | Comparables | De ellas, ya estaban |
|---|---|---|---|
| 2021T4 | 44 | 23 | 6 |
| 2022T4 | 34 | 21 | 6 |
| 2023T4 | 16 | 10 | 1 |
| 2024T4 | 76 | 38 | 9 |
| 2025T4 | 132 | 106 | 13 |

**Cómo no leerla:**

- Los recuentos de (a) miran hacia atrás: de las relaciones de hoy, cuántas estaban. La retención de la §3.2 mira hacia delante: de las de entonces, cuántas siguen. No tienen por qué coincidir.
- **No se marca ninguna crisis**, a propósito: con estos grafos no se pueden fechar cambios (§4). Un pico o un valle de (b) no es una ruptura.
- Que una relación no se repita no demuestra que fuera falsa (§3.4), y la figura no habla del grafo de 12 meses que usa el modelo.

## 1. Un grafo por ventana (MIAX-091)

### 1.1. Qué se hace

Se recorre la historia con una **ventana deslizante**: un tramo de 3 meses que avanza de mes en mes. En cada parada se estima un grafo solo con los datos de ese tramo.

```
abr-jun 2021 → grafo 1
   may-jul 2021 → grafo 2
      jun-ago 2021 → grafo 3        ...hasta oct-dic 2025 → grafo 55
```

| Elección | Valor | Por qué |
|---|---|---|
| Largo de la ventana | 3 meses naturales | Es el tamaño con el que se calibró la poda (D-58), y los fines caen en inicio de mes, como los trimestres de prueba (D-37) |
| Paso | 1 mes | Da una serie fina. Dos ventanas separadas 3 meses **no comparten ningún dato** |
| Periodo | Ventanas que acaban entre 2021-07-01 y 2026-01-01 | La lista de monedas ya tiene unas 40 y todas tienen velas en la caché. 2026 está reservado y no se lee |
| Monedas | Las de la lista del trimestre en que acaba la ventana | Esa lista se eligió con volumen anterior (D-14) |
| Factor de mercado | Media, ajustada con la propia ventana | Sin las monedas de precio a saltos (D-86) |

Se estima con los dos métodos del proyecto, cada uno con su configuración de siempre:

- **Correlación adelantada**, a 1 minuto, con la corrección de D-52 y la poda de D-58.
- **PCMCI**, a 5 minutos (D-72), sin poda (D-77). Es el método que descarta las relaciones indirectas.

### 1.2. Sin mirar al futuro

El grafo de una ventana usa solo filas de `[inicio, fin)` y se podría usar desde `fin`. Un test cambia las velas posteriores a `fin` y comprueba que el grafo sale idéntico, con los dos métodos.

### 1.3. Resultado

Los 110 grafos (55 por método) se estiman sin fallos.

| Relaciones por grafo | Mínimo | Mediana | Máximo | Monedas sin ninguna relación (mediana) |
|---|---|---|---|---|
| Correlación, 3 meses | 132 | 255 | 307 | 0 |
| PCMCI, 3 meses | 12 | 46 | 146 | 6 |
| Correlación, 1 mes | 52 | 195 | 315 | 0 |
| PCMCI, 1 mes | 0 | 12 | 67 | 23 |

- **El número de relaciones cambia mucho**, sobre todo en PCMCI: baja a entre 12 y 28 en las ventanas que acaban de julio de 2023 a enero de 2024 y pasa de 100 en varias ventanas de 2025.
- **En correlación el recuento tiene techo:** la poda deja como mucho 8 relaciones de entrada por moneda, unas 320 con 40 monedas. Las ventanas de finales de 2025 están cerca de ese tope, así que ahí el recuento no puede subir más.
- **Con un mes, PCMCI no da para un grafo:** hay un mes sin ninguna relación y otro con una sola. La serie de 1 mes se usa solo con correlación.
- **Monedas sin datos para PCMCI:** en 7 de las 55 ventanas de 3 meses, todas con fin en 2023, entre 1 y 4 monedas tienen demasiados minutos sin operaciones y quedan aisladas. Van apuntadas en `params["dropped"]` de cada grafo, y las comparaciones siguientes no las cuentan en esa ventana.

El recuento no dice si las relaciones son **las mismas**. Eso se mide en la sección siguiente.

### 1.4. Cómo se repite

```bash
python -m miax.eval graph-windows --jobs 6
python -m miax.eval graph-windows --window-months 1 --first-end 2021-05-01 --jobs 6
```

Unos 25 y 8 minutos con 6 procesos (estimado: la corrida real reutilizó unos 25 grafos de una tanda anterior). Lanzar las dos a la vez es mucho más lento, porque compiten por el procesador. Los grafos quedan en `data/processed/graphs/windows-3m/` y `windows-1m/`, separados de los que usa el modelo. Si se corta, al repetir el comando se reutiliza lo ya calculado. **Tras resincronizar la caché de velas hay que añadir `--rebuild`.**

Desde código:

```python
from miax.eval.graph_windows import load_window_graphs

graphs = load_window_graphs("pcmci")  # 55 grafos ordenados por fecha
```

## 2. ¿Se parecen dos grafos seguidos? (MIAX-092)

**Respuesta corta: poco.** El grafo de un trimestre se parece al del trimestre siguiente más que por casualidad, pero mucho menos de lo que haría falta para llamarlo estable.

### 2.1. Cómo se mide

Se comparan dos grafos mirando solo las monedas que están en los dos, emparejadas por nombre.

- **Jaccard:** relaciones que están en los dos grafos, dividido entre las que están en alguno. 1 si son idénticos, 0 si no comparten ninguna. Una relación tiene dirección: que BTC adelante a SOL no es lo mismo que al revés.
- **Azar:** el Jaccard que saldría con el mismo número de relaciones repartidas a ciegas.
- **Exceso:** cuánto del camino entre el azar y la identidad se recorre. 0 es puro azar y 1 es idéntico. Es la medida principal.
- **Exceso con grados:** lo mismo, pero con un azar más exigente que respeta cuántas relaciones salen y entran de cada moneda. Responde si se repiten **las parejas** o solo **las monedas activas**.
- **Mismo signo:** de las relaciones que se repiten, cuántas mantienen el sentido (si la primera sube, la segunda sube, o al revés).

**La comparación que cuenta es la de ventanas separadas 3 meses**, que no comparten ningún dato. Dos ventanas separadas 1 mes comparten dos tercios de sus datos y se parecen por construcción.

### 2.2. Regla fijada antes de mirar

- Exceso mediano a 3 meses de 0,5 o más: estable. Menos de 0,2: casi no se parece más que al azar. En medio: parcialmente estable.
- Si el exceso cae menos de 0,1 entre 3 y 12 meses, la diferencia entre grafos no crece con el tiempo y apunta a ruido de estimación. Si cae más, hay evolución.

El azar con grados se añadió después de fijar la regla y antes de abrir ninguna tabla. No cambia la regla.

### 2.3. Resultado

Medianas de todas las parejas de ventanas con esa separación:

| Separación | Datos en común | Correlación: Jaccard | Exceso | Exceso con grados | PCMCI: Jaccard | Exceso | Exceso con grados |
|---|---|---|---|---|---|---|---|
| 1 mes | 2/3 | 0,43 | 0,38 | 0,30 | 0,30 | 0,28 | 0,25 |
| 2 meses | 1/3 | 0,28 | 0,21 | 0,14 | 0,16 | 0,14 | 0,13 |
| **3 meses** | **ninguno** | **0,20** | **0,12** | **0,07** | **0,11** | **0,09** | **0,08** |
| 6 meses | ninguno | 0,15 | 0,07 | 0,03 | 0,09 | 0,07 | 0,05 |
| 12 meses | ninguno | 0,12 | 0,03 | 0,01 | 0,07 | 0,05 | 0,05 |
| 24 meses | ninguno | 0,12 | 0,03 | 0,01 | 0,07 | 0,06 | 0,05 |

- **Los dos métodos quedan por debajo de 0,2:** según la regla, el grafo de un trimestre casi no se parece más que al azar al del siguiente. Solo 2 de las 52 parejas de correlación y 1 de las 52 de PCMCI llegan a 0,2.
- **Aun así no es azar.** De las relaciones de PCMCI se repite el 23 % tres meses después, cuando a ciegas se repetiría cerca del 4 %. En correlación, el 34 % frente al 17 %.
- **Lo que se repite, se repite igual.** Entre las relaciones que siguen, el signo coincide en el 95 % de los casos con correlación y en todos con PCMCI (medianas).
- **En correlación, lo que queda a un año son las monedas activas, no las parejas:** el exceso con grados baja a 0,01. **PCMCI conserva un núcleo pequeño** que no baja más: 0,05 a uno y a dos años.

### 2.4. Qué se puede decir y qué no

- **La segunda regla no distingue nada.** El exceso cae 0,09 en correlación y 0,04 en PCMCI, menos de 0,1, así que la regla apunta a ruido. Pero el punto de partida ya es de 0,12 y 0,09: casi no podía caer más. En proporción, la correlación pierde cerca de tres cuartas partes, lo que sí parece un cambio con el tiempo. Con esta regla no se puede concluir.
- **Dos causas quedan mezcladas:** que las relaciones cambien de verdad, y que cada grafo salga con ruido por usar solo 3 meses. Una relación real pero débil puede pasar el corte de significación un trimestre y no el siguiente. Para separarlas hay que partir cada ventana en dos mitades y ver cuánto se parecen entre sí. Eso queda para la MIAX-097.
- **No es el grafo que usa el modelo.** El del modelo se estima con 12 meses (D-37), cuatro veces más datos, y debería salir menos ruidoso. Aquí no se ha medido.
- Las parejas de ventanas se solapan entre sí, así que los 52 valores no son independientes.

### 2.5. Cómo se repite

```bash
python -m miax.eval stability-similarity
```

Unos segundos, a partir de los grafos de la sección 1. Tablas en `reports/tables/`: `stability_pairs_3m.csv` (todas las parejas), `stability_series_3m.csv` (la serie temporal) y `stability_decay_3m.csv` (el resumen por separación).

## 3. ¿Cuánto dura una relación? (MIAX-093)

**Respuesta corta: la relación típica dura una sola ventana.** De las que aparecen nuevas, el 83 % con PCMCI y el 68 % con correlación ya no están en la ventana siguiente. Debajo de ese vaivén hay **un núcleo pequeño de relaciones que aparece casi siempre**.

### 3.1. Cómo se mide

Con ventanas que avanzan de mes en mes, una relación «duraría» 3 meses aunque fuera casualidad. Por eso se usan **cadenas de ventanas contiguas que no comparten datos**: enero a marzo, abril a junio, y así. Salen tres cadenas, según el mes en que empiecen. Se juntan, pero no son independientes entre sí.

- **Racha:** número de ventanas seguidas en que está una relación. Una racha de 2 son 6 meses de datos.
- **Retención:** de las relaciones de una ventana, qué parte está también unas ventanas después.
- **Curva de duración (Kaplan-Meier):** probabilidad de que una relación nueva dure más de 1, 2, 3 ventanas. Tiene en cuenta las que no se han visto acabar, porque se terminan los datos o porque una moneda sale de la lista: solo cuentan mientras se las puede observar.
- **Azar:** la densidad del grafo, es decir, la probabilidad de que una pareja cualquiera tenga relación. **Azar con grados** respeta además cuántas relaciones tiene cada moneda.

**Regla fijada antes de mirar (la pide el ticket):** si más de la mitad de las relaciones nuevas dura una sola ventana, la relación típica dura una ventana y se escribe así.

### 3.2. Resultado

Probabilidad de que una relación nueva dure **más de** ese número de ventanas:

| Ventanas (meses) | Correlación | Por azar | PCMCI | Por azar |
|---|---|---|---|---|
| **1 (3 meses)** | **32 %** | 17 % | **17 %** | 5 % |
| 2 (6 meses) | 14 % | 3 % | 7 % | 0,2 % |
| 3 (9 meses) | 6 % | 0,5 % | 3 % | 0,01 % |

De todas las relaciones de una ventana, cuántas están también más tarde:

| Tiempo después | Correlación | Azar con grados | PCMCI | Azar con grados |
|---|---|---|---|---|
| 3 meses | 34 % | 27 % | 23 % | 8 % |
| 6 meses | 28 % | 24 % | 20 % | 8 % |
| 12 meses | 23 % | 22 % | 17 % | 7 % |
| 24 meses | 21 % | 19 % | 18 % | 7 % |

- **La regla se cumple con los dos métodos:** la relación típica dura una ventana.
- **PCMCI pierde casi todo en el primer salto y luego se queda quieto.** Del 23 % a los 3 meses pasa al 18 % a los 2 años. Eso no es un desgaste lento: es una mezcla de muchas relaciones que aparecen una vez y unas pocas que están siempre.
- **La correlación, en cambio, se va desgastando** hasta quedar pegada a su azar con grados a partir del año. Conserva qué monedas son activas, no qué parejas.
- El cambio de signo es raro: le pasa al 1 % de las rachas.

### 3.3. El núcleo que persiste

Entre las parejas observables en 12 ventanas o más, las que aparecen en al menos la mitad:

| | Parejas posibles | Presentes en la mitad o más | Las que habría por azar |
|---|---|---|---|
| Correlación | 2.506 | 126 | unas 6 |
| PCMCI | 2.438 | 22 | 0 |

Las más constantes con PCMCI (la primera adelanta a la segunda, siempre con signo positivo):

| Pareja | Ventanas en que aparece | Qué las une |
|---|---|---|
| BNB → CAKE | 30 de 30 | PancakeSwap funciona sobre la cadena de BNB |
| SOL → JUP | 12 de 12 | Jupiter funciona sobre Solana |
| DOGE → SHIB | 39 de 48 | Memecoins |
| TLM → ALICE | 9 de 12 | Juegos |
| ARB → OP | 19 de 27 | Redes de segunda capa de Ethereum |
| CAKE → BNB | 21 de 30 | La vuelta de la primera |

Las parejas constantes tienen sentido económico: la cadena y una aplicación suya, o dos monedas del mismo tipo. El método no conoce esas categorías, así que es una señal a favor de que ese núcleo es real. «Qué las une» es una lectura posterior, no parte de la medida.

### 3.4. Qué se puede decir y qué no

- **Para la memoria:** «la mayoría de las relaciones estimadas con 3 meses de datos no se repite al trimestre siguiente; una minoría pequeña y con sentido económico se mantiene durante años».
- **Durar una ventana no demuestra que la relación sea falsa.** Una real pero débil puede pasar el corte de significación un trimestre sí y otro no. Cuánto pesa eso se mide en la MIAX-097.
- **En correlación, la poda también mata relaciones:** cada moneda guarda como mucho 8 de entrada, y una puede salir solo porque otra la adelanta.
- Las ventanas del recuento por pareja se solapan (avanzan de mes en mes): 30 de 30 ventanas son unos 2 años y medio de datos, no 30 pruebas independientes. El azar de esa tabla es el uniforme, el menos exigente.
- La curva de duración supone que las monedas que salen de la lista no son especiales. No es del todo cierto: salen las que pierden volumen.
- **La curva de duración solo cuenta relaciones nuevas.** Las que ya están en la primera ventana no entran, y entre las nuevas pesan el ruido y las que faltan una ventana y reaparecen. En una serie inventada estable, con un 10 % de ruido por ventana, menos de la mitad de las nuevas pasa de una ventana (entre el 42 y el 45 % con las semillas del test). Por eso «la relación típica dura una ventana» no demuestra por sí sola que el grafo sea inestable: se lee junto al exceso (§2) y la retención. Comprobado en `tests/unit/test_stability_cases.py` (MIAX-098).

### 3.5. Cómo se repite

```bash
python -m miax.eval stability-persistence
```

Unos segundos. Tablas en `reports/tables/`: `stability_retention_3m.csv`, `stability_spells_3m.csv` (todas las rachas), `stability_survival_3m.csv` (la curva) y `stability_edges_3m.csv` (cada pareja posible y en cuántas ventanas aparece).

## 4. ¿Hay fechas en las que el grafo cambia de golpe? (MIAX-094)

**Respuesta corta: no concluyente.** No sale ninguna fecha de ruptura, pero la prueba tampoco vería una aunque fuera enorme. No se puede afirmar ni que las hubo ni que no.

### 4.1. Qué se busca y cómo

Una **ruptura** (o cambio de régimen) es una fecha a partir de la cual el mapa de relaciones es otro. Es distinto de la deriva, que es cambiar un poco cada mes.

- Se compara cada par de grafos contando cuántas relaciones comparten frente a las que compartirían por azar.
- En cada fecha posible se mira si los grafos de antes y los de después se parecen entre sí menos que los de un mismo lado. Esa diferencia, en unidades de la variación normal de la serie, es el **contraste**.
- El límite para marcar una fecha sale de 1.000 series inventadas sin ninguna ruptura, incluidas varias que derivan poco a poco. Se toma el caso más exigente.
- Correlación con 57 ventanas de 1 mes (6 a cada lado). PCMCI con 19 trimestres naturales (4 a cada lado), porque con 1 mes no es utilizable (§1).

### 4.2. Resultado en los datos reales

| | Mayor contraste | Fecha de ese máximo | Límite para marcarla | ¿Ruptura? |
|---|---|---|---|---|
| Correlación | 1,5 | marzo de 2024 | 5,5 | No |
| PCMCI | 2,2 | julio de 2022 | 4,9 | No |

Tampoco sale ninguna con la otra anchura probada (4 y 3 ventanas a cada lado) ni usando solo las monedas presentes en toda la serie. Las fechas de la tabla son solo dónde cae el máximo: valores así son normales sin ninguna ruptura, y no se deben citar como cambios.

### 4.3. Por qué no basta para decir que no las hubo

Para saber si el método las vería, se **planta** una ruptura en los grafos reales: a partir de una fecha al azar se intercambian monedas entre sí, con todas sus relaciones. Se repite 200 veces por tamaño.

| Monedas intercambiadas | Correlación: la detecta | PCMCI: la detecta |
|---|---|---|
| 25 % | 0 % | 3 % |
| 50 % | 1,5 % | 7,5 % |
| 75 % | 0,5 % | 11 % |
| 100 % | 0,5 % | 10 % |

Ni cambiando todas las monedas a la vez se detecta más de una de cada nueve veces. El motivo es el de la §2 y la §3: el grafo ya cambia tanto de una ventana a otra que un cambio grande no destaca.

**No es un fallo de la prueba.** La misma ruptura plantada en series inventadas que cambian un 5 % en cada ventana se detecta casi siempre con correlación (95 a 100 % al intercambiar la mitad de las monedas o más). En series que cambian un 60 % en cada ventana no se detecta nunca. Lo que decide es cuánto cambia el grafo por su cuenta.

Con PCMCI influye además que hay solo 19 ventanas: ve poco incluso en series inventadas tranquilas (69 % como mucho). Entre el 8 y el 13 % de sus pruebas tienen algún par de grafos sin relaciones comparables y cuentan como no detectadas; tratadas de otra forma, la detección subiría 2,5 puntos como mucho.

**Con series inventadas parecía mucho mejor:** al cambiar el 45 % de las relaciones, la correlación lo detectaba el 84 % de las veces. En correlación, la variación real es entre dos y tres veces la de esas series. Una calibración solo con datos inventados habría llevado a escribir «no hubo rupturas», que no está demostrado.

### 4.4. Para la memoria

Texto propuesto (capítulo de estabilidad y régimen, MIAX-190, y limitaciones, MIAX-191):

> Se buscaron fechas de ruptura estructural en la secuencia de grafos entre 2021 y 2025 sin imponer ningún suceso de antemano. Ninguna superó el umbral. Este resultado no permite concluir que la estructura fuera estable: al introducir de forma artificial una ruptura en los grafos reales, intercambiando todas las monedas a partir de una fecha, el procedimiento solo la detectó en el 0,5 % de los casos con correlación y en el 10 % con PCMCI. La variación habitual del grafo entre ventanas es tan alta que oculta incluso cambios de esa magnitud. Con esta resolución, por tanto, no es posible fechar cambios de régimen.

- **Se puede decir:** con grafos de 1 y 3 meses no se pueden fechar cambios de régimen, porque la variación normal los tapa.
- **No se puede decir:** «el grafo no tuvo cambios de régimen», ni «LUNA, FTX o el ETF no cambiaron nada».
- **Conviene contar también el método:** se comprobó qué era capaz de ver la prueba antes de interpretar su silencio.
- **No confundir con la MIAX-096**, que compara periodos de crisis y calma elegidos de antemano. Es otra pregunta y puede tener respuesta aunque esta no la tenga.

### 4.5. Qué se descartó por el camino

1. **Buscar cortes barajando los meses** (estadístico de energía con permutaciones). Sin ninguna ruptura, marcaba alguna en el 21,5 % de las series estables y en el 75 % de las que derivan. El límite fijado era el 10 %. Se descartó sin tocar los datos reales.
2. **Mirar solo el parecido entre los dos lados del corte**, sin compararlo con el de dentro de cada lado. En los ensayos con series inventadas de 57 ventanas no detectaba casi nada.
3. **El método de la §4.1** pasó la calibración (4,6 % de falsas como mucho) y es el que se aplicó. Su falta de vista con los datos reales se midió después de conocer el resultado, y no se cambió nada a raíz de ello.

Probar otro método, por ejemplo sobre las correlaciones sin recortar, iría en ticket propio y con una condición previa: que detecte rupturas plantadas en los datos reales. La detección con dos o más rupturas en la misma serie no se ha medido.

### 4.6. Cómo se repite

```bash
python -m miax.eval stability-regimes --jobs 6              # busca rupturas (1 min)
python -m miax.eval stability-regimes --calibrate --jobs 6  # falsas alarmas (2 min)
python -m miax.eval stability-regimes --power --jobs 6      # rupturas plantadas (1 min)
```

Tablas en `reports/tables/`: `stability_breaks_{1,3}m.csv` (rupturas, vacías), `stability_contrast_{1,3}m.csv` (el contraste de cada fecha), `stability_breaks_calibration.csv` y `stability_breaks_power.csv`.

## 5. ¿Son las L1 más estables que las memecoins? (MIAX-095)

**Respuesta corta: no. Desde abril de 2024 son menos estables.** Las relaciones que reciben las memecoins se repiten más de un trimestre al siguiente que las que reciben las L1 (las monedas de cadenas propias: Bitcoin, Ethereum, Solana...). Con PCMCI la diferencia es clara. Con correlación es menor y depende de cómo se mida.

### 5.1. Cómo se mide

- **Qué se compara:** para cada moneda, quién la adelanta en una ventana de 3 meses y quién la adelanta en la siguiente, sin datos compartidos. Son las relaciones que **recibe**, que es lo que usaría la GNN.
- **Exceso:** parecido entre las dos listas por encima del azar (0 es azar, 1 es idéntico), igual que en la §2.
- **Periodo:** de abril de 2024 a diciembre de 2025, 16 pares de ventanas. Antes había entre 1 y 3 memecoins por trimestre, muy pocas para comparar. Entran 12 L1 y 13 memecoins distintas.
- **Margen de error, dos versiones:** una cambia al azar qué monedas entran. La otra cambia además qué fechas entran, porque un mismo suceso puede mover a la vez a todas las memecoins. **Solo se dice que hay diferencia si sale con las dos.**

Todo esto se fijó antes de mirar los datos reales, también la segunda versión del margen, que se añadió tras la auditoría.

### 5.2. Resultado

| | L1 | Memecoins | Diferencia | Margen exigente (95 %) |
|---|---|---|---|---|
| Correlación: exceso | 0,065 | 0,137 | −0,072 | −0,136 a −0,008 |
| PCMCI: exceso | −0,002 | 0,132 | −0,134 | −0,215 a −0,052 |
| Correlación: relaciones que se repiten | 27 % | 39 % | | |
| PCMCI: relaciones que se repiten | 3 % | 37 % | | |

- **Con PCMCI, lo que reciben las L1 se repite igual que por azar.** Además reciben poco: 0,6 relaciones por moneda y ventana, frente a 2 de las memecoins.
- La diferencia tiene el mismo signo en los 16 pares de ventanas, en las dos mitades del periodo y quitando cualquier moneda, con los dos métodos.

### 5.3. Hasta dónde aguanta

| Otra forma de mirarlo | Correlación | PCMCI |
|---|---|---|
| Descontando que quien tiene pocas relaciones puede repetir menos | Indicio, no concluyente | Menos estables las L1 |
| Relaciones que **salen** de la moneda | No se ve diferencia | Menos estables las L1 |
| Solo relaciones dentro de su propio grupo | No se ve diferencia | Menos estables las L1 (indicio débil: pocas relaciones) |
| Desde 2021 (pocas memecoins antes de 2024) | No se ve diferencia | Menos estables las L1 |

En ningún caso salen más estables las L1. En correlación, la respuesta depende de cómo se mida, y así hay que contarlo.

### 5.4. Las demás categorías

Solo descriptivo: la pregunta era L1 frente a memecoins, y mirar muchas categorías da diferencias por casualidad. Exceso en el mismo periodo:

| Categoría | Monedas | Correlación | PCMCI |
|---|---|---|---|
| Memecoins | 13 | 0,137 | 0,132 |
| L2 | 5 | 0,132 | 0,044 |
| IA | 5 | 0,103 | 0,065 |
| DeFi | 12 | 0,073 | 0,122 |
| Infraestructura | 4 | 0,073 | 0,033 |
| L1 | 12 | 0,065 | −0,002 |

Exchange y juegos quedan fuera porque solo tienen una moneda cada una en este periodo.

### 5.5. Qué se puede decir y qué no

- **Para la memoria:** «no hay ninguna señal de que las relaciones que reciben las L1 sean más estables que las de las memecoins. Desde 2024 ocurre lo contrario, de forma clara con PCMCI y más débil con correlación».
- **No se sabe la causa.** Las L1 se negocian más, y puede que absorban la información tan rápido que quede poco que medir a 1 o 5 minutos. También puede influir quitar el factor de mercado, en el que pesan. Este estudio no separa la categoría de la liquidez.
- **Son 16 pares de ventanas solapados**, menos de dos años de datos: equivalen a unos 5 o 6 pares independientes.
- **PCMCI tenía poca capacidad de ver diferencias:** en las pruebas con datos inventados, que medían si las L1 eran más estables, detectaba como mucho el 5,6 %. La diferencia real va al revés y es mayor, por eso se ve. Con tan pocas relaciones, su tamaño exacto es poco fiable.
- **Falsas alarmas medidas con datos inventados:** hasta el 5,8 % con sucesos comunes de tamaño medio y el 9,6 % con sucesos grandes.

### 5.6. Cómo se repite

```bash
python -m miax.eval stability-categories              # relaciones que recibe cada moneda
python -m miax.eval stability-categories --side out   # las que salen de ella
python -m miax.eval stability-categories --side within
python -m miax.eval stability-categories --check      # falsas alarmas y deteccion
```

Tablas en `reports/tables/`: `stability_categories_3m.csv`, `stability_category_contrast_3m.csv` (con sufijo `_out` y `_within` en las otras dos) y `stability_categories_check_3m.csv`.

## 6. ¿Cambia el grafo en las crisis? (MIAX-096)

**Respuesta corta: no se ve que cambie quién adelanta a quién.** El grafo de las semanas agitadas y el de las semanas tranquilas del mismo año se parecen tanto entre sí como dos grupos de semanas elegidos al azar. Lo que sí sale en las semanas agitadas es **un mayor número de relaciones detectadas**.

### 6.1. Cómo se mide

- **Agitada o tranquila:** en cada año se toman las semanas de tres en tres, seguidas. La de más volatilidad del mercado va al grupo de **estrés**, la de menos al de **calma** y la de en medio no se usa. Así los dos grupos están repartidos por todo el año, y un cambio lento del mercado no se confunde con el efecto de la crisis.
- **Dos grafos por año**, uno con cada grupo, de 2021 (desde abril) a 2025. Son 13 semanas por grupo en 2021 y 17 en los demás años. 2026 no se lee.
- **Con qué se compara:** 20 repartos por año en los que, dentro de cada trío, se decide a cara o cruz cuál de las dos semanas va a cada grupo. Si la crisis cambiara el mapa, estrés y calma se parecerían **menos** que las mitades al azar.
- **Parecido:** el exceso sobre el azar de la §2 (0 es azar, 1 es idéntico), de media en los cinco años.

La clasificación funciona: las semanas de estrés tienen entre 1,5 y 1,9 veces la volatilidad de las de calma, y seis de las siete crisis conocidas del periodo caen en estrés (mayo de 2021, LUNA, Celsius, FTX, agosto de 2024 y octubre de 2025). La de marzo de 2023 (USDC) cae en una semana intermedia y queda fuera.

### 6.2. Regla fijada antes de mirar

Para cada método:

- p de 0,05 o menos: el mapa cambia.
- p mayor, y la prueba habría detectado al menos el 80 % de las veces un cambio en el 25 % de las monedas: no se ve diferencia.
- En otro caso: no concluyente.

La capacidad de detección se midió solo con los repartos al azar, antes de estimar los grafos de estrés y calma. Se intercambian los papeles de una parte de las monedas y se mira cuántas veces lo ve la prueba:

| Monedas intercambiadas | PCMCI | Correlación |
|---|---|---|
| Ninguna (falsas alarmas) | 6,6 % | 5,8 % |
| 10 % | 57,6 % | 95,0 % |
| **25 %** | **98,6 %** | **100 %** |

### 6.3. Resultado

| | PCMCI | Correlación |
|---|---|---|
| Parecido entre estrés y calma | 0,100 | 0,211 |
| Parecido entre mitades al azar | 0,102 | 0,207 |
| p | 0,41 | 0,67 |
| **Lectura** | **No se ve diferencia** | **No se ve diferencia** |

Quitando cualquiera de los cinco años, p sigue siendo mayor de 0,2 con los dos métodos. Con el azar más exigente, que respeta cuántas relaciones tiene cada moneda, sale lo mismo (0,37 y 0,71).

### 6.4. Lo que sí se mueve: cuántas relaciones se detectan

| Relaciones, estrés / calma | 2021 | 2022 | 2023 | 2024 | 2025 | Razón total | p |
|---|---|---|---|---|---|---|---|
| PCMCI | 30 / 32 | 41 / 25 | 42 / 11 | 43 / 38 | 210 / 62 | 2,2 | 0,007 |
| Correlación (antes de podar) | 322 / 310 | 583 / 480 | 378 / 328 | 343 / 313 | 864 / 691 | 1,2 | 0,011 |

El límite para estas medidas secundarias es 0,017, porque se miran tres a la vez.

- **Pesa mucho 2025**, el año de la caída de octubre. Sin él, la razón baja a 1,5 con PCMCI (p 0,13) y a 1,1 con correlación (p 0,05), por encima del límite. Es un indicio, no un resultado firme. Este repaso año a año se hizo después de ver los datos.
- **La fuerza media de las relaciones detectadas no cambia** (p 0,55 y 0,85).
- **Con PCMCI, las relaciones están más repartidas entre monedas en estrés** (p 0,001). Con tan pocas relaciones en calma, parte puede ser efecto del recuento.
- **No se sabe si hay más relaciones o si se ven mejor.** Las semanas tranquilas tienen más minutos en los que el precio no se mueve (en 2023, el 10,6 % frente al 8,6 %), y con esos minutos es más difícil detectar nada.

### 6.5. Qué se puede decir y qué no

- **Para la memoria:** «al comparar semanas agitadas y tranquilas de un mismo año no se observa que cambie quién adelanta a quién, con una prueba capaz de detectar un cambio en una cuarta parte de las monedas. En las semanas agitadas se detectan más relaciones, sobre todo en 2025, pero no se puede separar si aparecen o si se ven mejor».
- **No se ha demostrado que los dos mapas sean iguales.** Un cambio en el 10 % de las monedas se le escaparía a PCMCI cuatro de cada diez veces.
- **El parecido de partida ya es bajo.** Dos mitades del mismo año, elegidas al azar, solo llegan a 0,10 y 0,21: hay mucho ruido en cada grafo. Cuánto pesa se mide en la MIAX-097.
- **No habla de una crisis concreta ni de sus horas.** Se juntan 13 o 17 semanas por grupo. Un cambio de unas horas durante FTX quedaría diluido.
- **«El 25 % de las monedas» no es «el 25 % de las relaciones»:** al intercambiar una moneda se mueven todas las suyas, así que cambia bastante más de una cuarta parte del grafo.

### 6.6. Cómo se repite

```bash
python -m miax.eval stress-graphs --only random   # 400 grafos al azar
python -m miax.eval stress-contrast --power       # capacidad de deteccion, sin leer estres ni calma
python -m miax.eval stress-graphs --only real     # 20 grafos de estres y calma
python -m miax.eval stress-contrast               # contraste
```

Los grafos al azar tardan casi 4 horas con 2 procesos. Por defecto se usan 6, que necesitan unos 20 GB de memoria libres. Si se corta, al repetir se reutiliza lo hecho. Tras resincronizar la caché de velas hay que añadir `--rebuild`. Tablas en `reports/tables/`: `stress_weeks.csv` (cada semana y su grupo), `stress_contrast.csv`, `stress_years.csv`, `stress_edges.csv` y `stress_power.csv`.

## 7. ¿Cuánto es ruido y cuánto cambia el mercado? (MIAX-097)

**Respuesta corta: en PCMCI casi toda la falta de parecido entre trimestres es ruido de estimar con pocos datos (`S = 0,81`, margen `0,63` a `1,08`); en correlación se pierde cerca de la mitad de lo repetible (`S = 0,50`, margen `0,36` a `0,66`).** Con los dos métodos hay además un desgaste real en el tiempo que se distingue del puro ruido (`p = 0,012` y `p = 0,0001`).

### 7.1. Cómo se separan las dos causas

En la §2 vimos que dos trimestres seguidos se parecen poco (`0,09` y `0,12`), pero ahí iban mezcladas dos cosas: que cada grafo de 12 semanas sale ruidoso y que el mercado cambia de un trimestre al siguiente.

Para separarlas se toman los **9 semestres sin solape** entre julio de 2021 y diciembre de 2025 (24 semanas enteras cada uno; 2026 no se lee) y cada semestre se parte en dos mitades de 12 semanas de dos maneras:

| Mitades | Qué compara | Qué incluye su diferencia |
|---|---|---|
| **Seguidas (`A`)** | Las 12 primeras semanas frente a las 12 últimas | Ruido de estimación **y** cambio en el tiempo |
| **Intercaladas (`R`)** | De cada dos semanas seguidas, una a cada lado a cara o cruz (6 repartos por semestre) | **Solo ruido de estimación** (ambas mitades cubren los mismos 6 meses) |

El número para la memoria es el cociente entre los dos parecidos medios (exceso de Jaccard sobre el azar):

$$S = \frac{A}{R}$$

- `S` cerca de `1`: dos trimestres seguidos se parecen casi tanto como dos mitades contemporáneas; la falta de parecido de la §2 era sobre todo **ruido**.
- `S` cerca de `0`: aunque dentro del semestre haya estructura repetible (`R > 0`), de un trimestre al siguiente desaparece; el mapa **cambia de verdad**.

El margen de error al 95 % de `S` se calcula entre los 9 semestres con el intervalo de Fieller emparejado, y el valor `p` (a una cola, `A < R`) sorteando en cada semestre entre el reparto seguido y sus 6 intercalados.

### 7.2. Regla fijada antes de mirar y comprobación previa

1. **Puerta previa solo con los intercalados** (`--check`, sin leer ningún grafo de semanas seguidas): en cada semestre uno de los 6 repartos intercalados hace el papel de seguidas (`S` verdadero `= 1`). Se exige que el intervalo al 95 % cubra `1` al menos el **90 %** de las veces en 1.000 repeticiones; si no llega, no se interpreta la métrica.
2. **Lectura de `S`** (si `R` tiene su extremo inferior por encima de `0,02` y hay al menos 5 tramos):
   - Margen entero por encima de `0,5`: **se mantiene más de la mitad de lo repetible**.
   - Margen entero por debajo de `0,5`: **se pierde más de la mitad**.
   - El margen cruza `0,5`: **no concluyente** respecto a ese corte.
   - Si además `p <= 0,05`, **el cambio en el tiempo se distingue del ruido**.

Resultado de la comprobación previa con los 216 grafos intercalados:

| Método | Cambio plantado | Cobertura de `S = 1` | `S` medio | Ancho medio | Falsas alarmas / detección (`p <= 0,05`) |
|---|---|---|---|---|---|
| PCMCI | Ninguno | **96,2 %** | 1,00 | 0,38 | 4,7 % |
| PCMCI | 25 % de monedas | — | 0,55 | 0,43 | 100 % |
| PCMCI | 50 % de monedas | — | 0,24 | 0,34 | 100 % |
| Correlación | Ninguno | **96,6 %** | 1,00 | 0,12 | 4,3 % |
| Correlación | 25 % de monedas | — | 0,59 | 0,21 | 100 % |
| Correlación | 50 % de monedas | — | 0,30 | 0,21 | 100 % |

La cobertura supera el 90 % en ambos métodos y las falsas alarmas quedan por debajo del 5 %.

### 7.3. Resultado a escala trimestral

Media en los 9 semestres (julio de 2021 a diciembre de 2025):

| Método y medida | Seguidas `A` (95 %) | Intercaladas `R` (95 %) | **`S = A / R` (95 %)** | `p` (`A < R`) | Lectura |
|---|---|---|---|---|---|
| **PCMCI** · exceso | 0,101 (0,072 a 0,131) | 0,125 (0,083 a 0,168) | **0,81 (0,63 a 1,08)** | **0,012** | **Se mantiene más de la mitad de lo repetible**, y el cambio se distingue del ruido |
| PCMCI · exceso con grados | 0,091 (0,061 a 0,122) | 0,111 (0,068 a 0,154) | 0,83 (0,63 a 1,14) | 0,034 | Igual al descontar monedas activas |
| **Correlación** · exceso | 0,117 (0,081 a 0,153) | 0,231 (0,194 a 0,269) | **0,50 (0,36 a 0,66)** | **0,0001** | **No concluyente** frente a 0,5 (cae en la mitad), y el cambio se distingue del ruido |
| Correlación · exceso con grados | 0,065 (0,038 a 0,092) | 0,158 (0,122 a 0,193) | 0,41 (0,26 a 0,56) | 0,0001 | Cae más: parte de lo repetido eran las monedas activas |

- **En PCMCI domina el ruido de muestra corta:** incluso sin paso del tiempo, dos mitades intercaladas de 12 semanas solo alcanzan un exceso `R = 0,125`. De ese techo repetible, pasar al trimestre siguiente conserva el **81 %** (`A = 0,101`), y se mantiene igual al controlar los grados (`83 %`). Hay deriva real (`A < R` en 7 de los 9 semestres, `p = 0,012`), pero moderada de un trimestre a otro.
- **En correlación pesan tanto el ruido como el cambio temporal:** su techo contemporáneo es casi el doble (`R = 0,231`), pero de un trimestre al siguiente pierde la mitad (`A = 0,117`, `A < R` en los 9 semestres, `p = 0,0001`), y casi seis décimas al descontar los grados (`S = 0,41`).
- **El recuento de relaciones no distorsiona `A` frente a `R`:** de media salen `42,8` y `50,3` relaciones en primera y segunda mitad frente a `42,7` en las intercaladas con PCMCI (`443` y `508` frente a `439`, antes de podar, en correlación; la subida de la segunda mitad viene sobre todo del último semestre de 2025).

### 7.4. A un año vista y en los grafos de 12 meses del modelo

Sin reestimar grafos nuevos, aprovechando los repartos al azar de la §6 (~4 meses de semanas repartidas por cada año) y los grafos causales de 12 meses de los folds del modelo (D-37):

| Comparación a 1 año de distancia | PCMCI: exceso | PCMCI: razón sobre mismo año | Correlación: exceso | Correlación: razón sobre mismo año |
|---|---|---|---|---|
| Mitades anuales de la §6 (2021–2025) | 0,066 (mismo año: 0,100) | **0,66** (0,69 sin 2021–22) | 0,037 (mismo año: 0,211) | **0,18** (0,12 sin 2021–22) |
| Ventanas de **3 meses** en fechas de fold (8 pares) | **0,043** (0,039 con grados) | — | — | — |
| **Grafos de 12 meses del modelo** (8 pares sin solape) | **0,100** (0,088 con grados) | — | — | — |

- **A un año vista la brecha entre métodos se abre:** PCMCI conserva cerca de dos tercios de su parecido intraanual (`0,66`), en línea con el núcleo persistente de la §3; la correlación conserva menos de una quinta parte (`0,18`, `0,13` con grados).
- **Usar 12 meses en el modelo ayuda de verdad:** en las mismas 8 fechas de corte separadas un año (2023T1–2024T1 hasta 2024T4–2025T4), pasar de ventanas de 3 meses a los grafos de 12 meses que consume el modelo **más que duplica** el exceso de parecido (`0,043 → 0,100`, y `0,039 → 0,088` con grados) y eleva el número medio de relaciones causales detectadas (`32–58` → `82–139`).

### 7.5. Qué se puede decir y qué no

- **Número defendible para la memoria (MIAX-190):** «Al partir cada semestre en mitades seguidas (ruido más evolución) e intercaladas (solo ruido), el grafo causal PCMCI conserva entre un trimestre y el siguiente el **81 %** de su estructura repetible (`S = 0,81`, IC 95 % `0,63–1,08`, `p = 0,012`), mientras que el de correlación conserva el **50 %** (`S = 0,50`, IC 95 % `0,36–0,66`, `p = 0,0001`; `41 %` descontando grados). La baja similitud bruta entre trimestres (`0,09` y `0,12`) se debe, en PCMCI, mayoritariamente al ruido de estimar con 3 meses —lo que respalda entrenar los grafos del modelo con 12 meses, donde el parecido a un año vista más que se duplica (`0,043` a `0,100`)—, aunque existe una deriva temporal real en ambos métodos».
- **Conservar el 81 % de lo repetible no significa que el grafo sea fijo ni denso:** el techo repetible `R` con 12 semanas es `0,125` en PCMCI, bajo en términos absolutos.
- **El margen de error viene de solo 9 semestres** sin solape: por eso en PCMCI el intervalo es ancho (`0,38` de ancho medio en la comprobación) y en correlación no permite separar `0,50` de `0,5`.
- Los pares de folds de 12 meses separados un año no se solapan con su pareja, pero los 8 pares entre sí avanzan trimestre a trimestre y comparten meses: su media es descriptiva, sin intervalo.

### 7.6. Cómo se repite

```bash
python -m miax.eval quarter-graphs --only interleaved   # 216 grafos intercalados
python -m miax.eval stability-metric --check            # cobertura y deteccion, sin leer seguidas
python -m miax.eval quarter-graphs --only consecutive   # 36 grafos de mitades seguidas
python -m miax.eval stability-metric                    # metrica S = A / R y tablas anuales
```

Unas 2 horas con 2 procesos (por defecto `--jobs 6`, que exige unos 20 GB libres; con poca memoria conviene `--jobs 1` o `2`). Los grafos se guardan en `data/processed/graphs/splits/quarters/` y se reutilizan si se interrumpe. Tablas en `reports/tables/`: `stability_metric_check.csv`, `stability_metric.csv`, `stability_metric_spans.csv` y `stability_metric_years.csv`.
