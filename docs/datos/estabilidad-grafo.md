# Estabilidad del grafo en el tiempo (Épica 6)

El grafo de lead-lag dice qué moneda adelanta a cuál. Si esas relaciones cambian de un trimestre a otro, usar el grafo de ayer para predecir mañana pierde sentido. Esta página reúne lo que se mide en la Épica 6, ticket a ticket.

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
