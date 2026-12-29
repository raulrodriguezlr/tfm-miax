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
