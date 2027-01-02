# Changelog

Qué hace cada versión del proyecto. No qué commits tiene.

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/). Versionado según [CLAUDE.md §4.2](CLAUDE.md).

- **Snapshot** (`v0.X.0-snapshot.N`) — cada merge de `feature/*` a `develop`.
- **Release** (`v0.X.0`) — cada merge de `develop` a `main`. Lleva tag de git.
- **MINOR** sube al cerrar una épica. **PATCH**, al arreglar algo ya publicado.
- `v1.0.0` es la versión que se entrega al tribunal.

Cada línea explica **qué hace**, en castellano, y acaba con su ticket.

---

## [Sin publicar]

### Añadido · Documentación
- Guía para la tutoría (`docs/project/preguntas-tutor.md`): desarrolla las seis preguntas del póster, con lo que hay decidido y medido, las opciones y lo que se propone llevar.

### Añadido · Épica 6 (estabilidad del grafo)
- Un grafo de relaciones por cada tramo de 3 meses, avanzando de mes en mes desde 2021 (`python -m miax.eval graph-windows`), con correlación y con PCMCI. Es la base para medir si las relaciones entre monedas duran o cambian (MIAX-091)
- Medida de cuánto se parecen los grafos de dos épocas distintas, comparada con lo que saldría al azar (`python -m miax.eval stability-similarity`): el grafo de un trimestre se parece poco al del siguiente, aunque más que por casualidad (MIAX-092)
- Medida de cuánto dura cada relación entre monedas (`python -m miax.eval stability-persistence`): la mayoría dura un solo trimestre, pero hay un núcleo pequeño que se mantiene años, como BNB con CAKE o SOL con JUP (MIAX-093)
- Búsqueda de fechas en las que el grafo cambia de golpe (`python -m miax.eval stability-regimes`), con una prueba que planta rupturas en los datos reales: no se puede fechar ninguna, porque el grafo varía tanto cada mes que taparía incluso un cambio total (MIAX-094)
- Comparación de la estabilidad del grafo por tipo de moneda (`python -m miax.eval stability-categories`): las relaciones que reciben las L1 se repiten menos que las de las memecoins, con margen de error que tiene en cuenta los sucesos comunes (MIAX-095)
- Comparación del grafo en semanas de crisis y de calma (`python -m miax.eval stress-graphs` y `stress-contrast`): no se ve que cambie quién adelanta a quién; en crisis se detectan más relaciones, sobre todo en 2025 (MIAX-096)
- Métrica agregada de estabilidad para la memoria (`python -m miax.eval quarter-graphs` y `stability-metric`): separa cuánto del cambio entre trimestres es ruido de estimación y cuánto evolución real (`S = A / R`); en PCMCI se conserva el 81 % de lo repetible (`0,63–1,08`) y en correlación el 50 % (`0,36–0,66`), y en los grafos de 12 meses del modelo el parecido a un año vista más que duplica el de 3 meses (MIAX-097)
- Prueba conjunta de las medidas de estabilidad con cuatro historias inventadas (estable, inestable, con un núcleo fijo y con cambio gradual): cada medida responde lo que debe. También deja escrito que la curva de duración, por sí sola, no basta para llamar inestable a un grafo (MIAX-098)
- Figura de la memoria con la evolución del grafo entre 2021 y 2025 (`python -m miax.viz graph-evolution`): qué relaciones se repiten de un trimestre a otro, cuánto se parecen los grafos seguidos y qué parejas reaparecen más a menudo (MIAX-099)

### Añadido · Épica 4 (grafo de lead-lag, cierre)
- Comprobado que dividir cada movimiento por la volatilidad de la última hora aguanta los saltos bruscos (`python -m miax.eval scaling-study`): en 2022, también en las semanas de LUNA y FTX, no salen relaciones falsas de más y el grafo casi no cambia con ventanas más cortas (MIAX-236)

### Añadido · Épica 7 (baselines predictivos)
- Modelo de referencia más simple, que predice siempre cero (`python -m miax.models martingale`), y el recorrido por los 12 trimestres que usarán todos los modelos para predecir y guardar igual (MIAX-103)
- Modelo autorregresivo por moneda (`python -m miax.models ar`), que predice cada una solo con sus últimos movimientos propios, ajustado con los 12 meses anteriores al trimestre de prueba (MIAX-104)

### Añadido · Épica 9 (validación sin fuga)
- Grafo de correlación a 1 minuto de cada trimestre de prueba, estimado solo con sus 12 meses anteriores y con un control que mide si salen relaciones donde no debería haberlas (`python -m miax.graph correlation-folds`); pasa en los 12 (MIAX-137)
- Cada modelo recibe el grafo de su trimestre (`load_dataset_graph`), y se para con un error si es de otro trimestre, se estimó con otras fechas o no lleva las mismas monedas en el mismo orden (MIAX-137)

---

## [v0.6.0] — 2026-12-28

Cierra la Épica 5 (descubrimiento causal): el grafo causal de cada trimestre de prueba guardado para los modelos, su figura para la memoria, las pruebas con relaciones conocidas y el cuaderno que cuenta la épica entera. Incluye también la comprobación de la Épica 9 de que entre entrenamiento y prueba basta con una hora de separación.

### Añadido · Épica 9 (validación sin fuga)
- Comprobado que no hace falta dejar más de una hora entre el entrenamiento y la prueba (`python -m miax.eval embargo-study`): la dirección de los movimientos no se arrastra y entrenar pegado al corte no mejora el acierto (MIAX-133)

### Añadido · Épica 5 (descubrimiento causal)
- Grafo causal de cada trimestre de prueba, estimado solo con sus 12 meses anteriores y guardado en el formato que usa el modelo (`python -m miax.graph causal-folds`). Lleva las mismas monedas y en el mismo orden que los datos de los modelos (MIAX-087)
- Figura de memoria que compara el grafo de correlación con el de PCMCI (`causal-graph` en `python -m miax.viz`): los dos grafos de un trimestre con las monedas en el mismo sitio, en color las relaciones que sobreviven, caen y aparecen, y el mismo recuento en los 12 trimestres (MIAX-089)
- Cuaderno `notebooks/03-grafo/01-descubrimiento-causal-epica-5.ipynb` que cuenta toda la Épica 5: por qué engaña la correlación, qué hace PCMCI, qué relaciones sobreviven, por qué caen las demás y cómo son los 12 grafos causales, con las frases listas para la memoria (MIAX-090)

---

## [v0.5.0] — 2026-12-28

Cierra la Épica 4 (grafo de lead-lag) salvo la robustez del escalado ante saltos bruscos (MIAX-236), que queda pendiente, y la exploratoria MIAX-199, aparcada. Trae el grafo de relaciones entre monedas con sus controles, buena parte de la Épica 5 (descubrimiento causal) y las primeras piezas de las Épicas 7, 9 y 10. Las monedas de precio a saltos salen del factor de mercado, y los estudios afectados están repetidos.

### Añadido · Épica 10 (test económico)
- Conversión de las predicciones en pesos de cartera, comprando y vendiendo la misma cantidad según el orden de las monedas en cada hora (MIAX-143)

### Añadido · Épica 9 (validación sin fuga)
- Recorrido por los 12 trimestres de prueba con ajuste, validación y test separados en el tiempo, y 2026 protegido para que nadie lo use sin querer (MIAX-131)
- Purga de una hora entre ajuste, validación y test, con una comprobación automática en cada reparto y una prueba de fuga con precios reales estropeados (MIAX-132)

### Añadido · Épica 7 (baselines predictivos)
- Definición de la tarea común a todos los modelos: qué se predice, a qué horizontes, con qué grafo y en qué formato se entregan las predicciones (MIAX-101)
- Dataset y cargador comunes a todos los modelos: mismas entradas, misma respuesta y un único corte entre entrenamiento y prueba (MIAX-109)

### Corregido · Épica 1 (ingesta)
- La caché de velas cubre el año de entrenamiento de cada fold: `sync` baja por defecto 373 días antes del primer periodo de cada moneda (antes 7), y `load_fold` avisa cuando descarta una moneda que ya cotizaba porque falta su historia en la caché, en vez de quitarla en silencio. Hay que volver a sincronizar la caché (MIAX-230)

### Corregido · Épica 4 (grafo de lead-lag)
- Las monedas cuyo precio se mueve a saltos de más del 0,5 % en algún mes del entrenamiento (PEPE en 2024 y JASMY en 2023T1) ya no entran en el factor de mercado, aunque siguen en el grafo. Desaparecen las relaciones falsas de 2024: PEPE deja de liderar esos trimestres y, de las relaciones de la correlación, sobrevive a PCMCI la mitad y no una de cada tres. La poda del grafo de correlación de 12 meses pasa a ser de 5 entrantes por moneda, sin suelo. Estas cifras sustituyen a las de los estudios anteriores que usaban ese factor (MIAX-246)
- Repetidos con la caché completa los estudios de lead-lag: el suelo de peso por defecto de la poda (`prune_edges`) pasa de 0,015 a 0,010, el que elige la misma regla sobre 2022, y deja de aislar monedas en 2024; el placebo queda calibrado también en LUNA; la señal idiosincrática y la insensibilidad al factor se confirman (MIAX-231)
- El fichero que pasa el grafo de un fold al modelo guarda con qué método y a qué intervalo se estimó, y dos grafos del mismo fold ya no se borran uno a otro; el retardo se puede leer en minutos (MIAX-234)

### Añadido · Épica 11 (visualización)
- Diseño de la web de la defensa en `docs/diseno/ui.md`: una historia de nueve escenas que avanza con el scroll, con el grafo en 3D y vídeos ligados al recorrido, y un laboratorio para explorar los resultados. Se corrigen las dependencias del backlog y se crean los tickets que faltaban (MIAX-233)
- Visor 3D interactivo del grafo de lead-lag de un trimestre (`python -m miax.viz graph-3d`): las monedas flotan en 3D y al pulsar una se iluminan a quién adelanta y a quién sigue, con un panel de pesos, filtros de fuerza y categoría y giro automático. Se genera con la caché de cada uno en la carpeta nueva `visualizacion/`, donde solo se versiona la plantilla (MIAX-232)

### Añadido · Épica 4 (grafo de lead-lag)
- Matriz de adyacencia ponderada del lead-lag (`build_adjacency` y `lag_matrix` en `miax.graph.adjacency`): de la lista de aristas da la matriz N×N que consume el modelo, con fila = quien adelanta y columna = quien sigue, peso `|corr|` (o `corr` con `signed=True`), 0 donde no hay arista y diagonal a 0. Los nodos los fijan los símbolos del fold, así que una moneda sin aristas queda como nodo aislado; el retardo va en otra matriz con `<NA>` donde no hay arista (MIAX-067)
- Poda del grafo de lead-lag (`prune_edges` en `miax.graph.prune`): quita las aristas significativas con `|corr|` por debajo de 0,015 y deja a cada moneda como mucho sus 8 aristas entrantes más fuertes, para que el grafo no sea una malla completa (densidad mediana de 0,46 a 0,15 en los 12 folds). Los valores se calibran con los trimestres de 2022, que no son test de ningún fold, con una regla fijada de antemano (`prune-study` en `python -m miax.eval`); la construcción del grafo de un fold pasa a `fold_edges` sin cambiar el estudio de 056 (MIAX-068)
- Correlación y lead-lag de Hayashi-Yoshida para datos asíncronos (`hy_correlation` y `hy_lead_lag` en `miax.graph.hayashi_yoshida`): suma los productos de los cambios de precio de las dos series cuyos intervalos se solapan, sin rellenar una rejilla con el último precio, para el caso de bajar a datos operación a operación (MIAX-069)
- Control del efecto Epps en el grafo (`epps-control` en `python -m miax.eval`): acota cuántas aristas de 1 min pueden ser precio rancio del seguidor dentro del minuto, mirando si la arista pierde fuerza cuando el seguidor opera mucho (umbral sacado del train) y si sigue viéndose a 5 min. En los 12 folds, la mediana es del 14 % al 17 % de las aristas, salvo 2024T1 (61 % a 73 %); no cambia el grafo (MIAX-070)
- Grafo de lead-lag sin residualizar como anclaje (`raw-graph` en `python -m miax.eval`): pasa los retornos crudos de test por el mismo pipeline de p-valores, FDR, aristas y poda y mide cuánto lidera BTC (aristas salientes, cuota sobre N-1, posición, peso y entrantes tras la poda). En 2025T1 el "todo apunta a BTC" no se ve: el grafo crudo es casi completo (97,9 % de los pares) y BTC es la 26ª de 39 por fuerza de salida; los 12 folds quedan por ejecutar. `fold_edges` de 056 se parte en `returns_edges` sin cambiar su comportamiento (MIAX-071)
- Comparación del grafo de lead-lag crudo frente al residualizado (`raw-vs-residual` en `python -m miax.eval`): por fold y con el mismo pipeline, descompone qué aristas elimina el factor (solo crudo), cuáles conserva y cuáles aparecen (solo residual), cuánto peso y qué retardo y signo se mantienen, y cómo cambian el hub receptor y la posición de BTC por fuerza de salida. En los 12 folds elimina de mediana el 55 % de las aristas y el 56 % del peso, y BTC lidera el crudo solo en 2023T1 (MIAX-072)
- Métricas de red del grafo de lead-lag (`network-metrics` en `python -m miax.eval`): grados, fuerza de salida y entrada, fuerza neta, influencia (PageRank) y reciprocidad por moneda, y densidad, reciprocidad y concentración del liderazgo por trimestre, con una tabla de las monedas que más adelantan en los 12 folds. El liderazgo rota: ETH está en el top 5 en 7 de 12 trimestres, PEPE lidera 5 de los 8 en que está y BTC entra solo 2 veces (MIAX-073)
- Figura de memoria del grafo de lead-lag (`lead-lag-graph` en `python -m miax.viz`): en un trimestre (por defecto 2025T1) dibuja el grafo podado en círculo, con el tamaño de cada moneda según cuánto adelanta a las demás y flechas de quien adelanta a quien sigue, su matriz de adyacencia con signo y, para los 12 folds, el puesto de las monedas que alguna vez lideran, donde se ve que el liderazgo rota. La categoría de cada moneda del fold pasa a `fold_categories` sin cambiar el visor 3D (MIAX-076)
- Contrato de la interfaz `B → C` (`FoldGraph` en `miax.graph.contract`): el grafo de cada fold como tres matrices N×N (peso `|corr|`, correlación con signo y retardo, fila = quien adelanta) más cómo y con qué datos se estimó, comprobado por `validate_fold_graph`, que exige que el grafo se estime solo con datos anteriores al test. Se guarda en un `.npz` por fold sin pickle y con escritura atómica (`save_fold_graph`, `load_fold_graph`), y el documento `docs/datos/contrato-b-c.md` dice qué puede dar por hecho el área C (MIAX-074)
- Tests de recuperación del lead-lag de extremo a extremo: el pipeline real (p-valores, FDR y aristas) recupera retardo y signo exactos de un enlace inyectado y no da aristas con ruido puro (gaussiano, colas pesadas, AR(1) y volatilidad común realista), con propiedades de escala, signo, inversión temporal y datos faltantes, y la limitación del enlace indirecto documentada. Con volatilidad común muy violenta el escalado por volatilidad no basta (límite conocido, marcado `xfail` hasta un ticket propio) (MIAX-075)
- Control de liquidez: las flechas del grafo no van de las monedas más negociadas a las menos negociadas, así que el volumen no explica quién adelanta a quién (MIAX-217)
- Explicación de 2024T1: el exceso de relaciones de ese trimestre lo causa PEPE, cuyo precio se movía a saltos de casi el 1 % y ensuciaba el factor de mercado (MIAX-237)

### Añadido · Épica 5 (descubrimiento causal)
- Entorno de descubrimiento causal: `tigramite` 5.2.10.1 (con `joblib`, que necesita y no declara) fijado en `requirements.txt` y comprobado con las versiones de numpy, pandas y scipy del proyecto; un test verifica la versión y que PCMCI con `ParCorr` recupera un enlace inyectado y no encuentra nada en ruido blanco (MIAX-077)
- Adaptador de los residuos de un fold al formato de `tigramite` (`to_tigramite`): conserva los huecos como `NaN` en vez de rellenarlos con 0, valida el índice temporal y rechaza o descarta las columnas sin datos suficientes o constantes (MIAX-078)
- PCMCI con `ParCorr` sobre los residuos de un fold (`run_pcmci`): mide si cada moneda adelanta a otra, de 1 a `tau_max` minutos, descontando lo que ya explican las demás, y devuelve la matriz de valores y la de p-valores; lo que no se puede contrastar queda como `NaN` (MIAX-079)
- Corrección FDR de los p-valores de PCMCI (`pcmci_qvalues`): convierte la matriz de p-valores en q-valores, con Benjamini-Hochberg por defecto y Benjamini-Yekutieli como opción más estricta, contando juntos todos los pares de monedas y retardos y dejando fuera los autorretardos (MIAX-080)
- Lista de aristas causales de PCMCI (`pcmci_edges`): qué moneda adelanta a cuál, a cuántos minutos, con qué fuerza y signo, a partir de los contrastes que pasan la FDR; guarda todos los retardos significativos o, si se pide, solo el más fuerte de cada par, que es lo que usa el grafo (MIAX-081)
- PCMCI restringido a los pares candidatos de la línea base (`run_pcmci(candidates=...)`, `candidate_links`): solo contrasta los pares que la Épica 4 marcó como plausibles más los autorretardos, con todos los retardos de cada par; el resto queda con p=1 para que la corrección FDR use la familia completa y los q-valores sean comparables con los del PCMCI completo (MIAX-083)
- PCMCI con barras de 5 minutos: `horizon_residuals` da los residuos de un fold a 5 minutos con el factor ajustado solo en el entrenamiento, y con ellos un año de datos de todo el universo pasa a tardar entre 5 y 7 minutos por fold; `docs/datos/pcmci-5-minutos.md` recoge la configuración elegida, los tiempos y lo que se pierde (MIAX-082)
- Banco de tiempos de PCMCI (`pcmci-timing`): mide cuánto tarda según el número de monedas, el tamaño de la vela y los retardos, y dice qué configuración termina los 12 trimestres en una noche; a 5 minutos cabe de sobra y a 1 minuto con 5 retardos no (MIAX-084)
- Comparación de PCMCI con la correlación en los 12 trimestres: sobrevive cerca de la mitad de las relaciones (48 % en el trimestre mediano), y se descubre que el precio a saltos de PEPE infla las de principios de 2024 (MIAX-085)
- Reparto de las relaciones que PCMCI quita (`indirect-edges`): el 72 % cae porque PCMCI dispone de menos datos, y un 25 % porque las explican otras monedas (MIAX-086)
- Poda calibrada para los grafos que usará el modelo: un máximo de 5 flechas de entrada por moneda en el de correlación, sin suelo, y ninguna poda en el causal, que ya sale con pocas relaciones (MIAX-235)
- Pruebas de PCMCI con estructuras causales conocidas: recupera un enlace con su retardo y signo, una cadena A → B → C sin la arista directa A → C, una horquilla, un bucle y un colisionador, y no inventa aristas en ruido puro (MIAX-088)

---

## [v0.4.0] — 2026-12-28

Cierra la Épica 3 (residualización): los tres factores de mercado ajustados solo con el pasado, los controles que evitan mirar al futuro y la comprobación de que queda señal propia después de quitar el mercado. Trae además los primeros pasos de la Épica 4 (grafo de lead-lag).

### Añadido · Memoria
- Plantilla oficial de la memoria del TFM del Instituto BME en `docs/memoria/` (documento principal, clase, un fichero por capítulo, declaración de uso de IA, figuras y bibliografía), sin rellenar, para ir escribiendo la memoria capítulo a capítulo (sin ticket)

### Añadido · Épica 4 (grafo de lead-lag)
- Correlación cruzada con retardo entre dos series (`cross_correlation` en `miax.graph.lead_lag`): devuelve la correlación para los retardos de -k a +k, con el signo positivo cuando la primera serie adelanta a la segunda. Reutiliza el cálculo de MIAX-057, que pasa a `miax.graph.lead_lag` sin cambiar su comportamiento (MIAX-061)
- Barrido de retardos de 1 a L para todos los pares (`lag_sweep` en `miax.graph.lead_lag`): devuelve un cubo `[activo × activo × retardo]` con `corr(e_i(t-l), e_j(t))` y el número de observaciones de cada casilla, con tabla larga `to_frame()` (MIAX-062)
- Selección del retardo de correlación máxima por par (`select_peak_lags` en `miax.graph.lead_lag`): para cada par ordenado sin diagonal elige el retardo de mayor valor absoluto, con su correlación con signo y su número de observaciones; el empate va al retardo más corto. La regla vive en `peak_lag`, sobre arrays, para aplicarla igual al nulo de MIAX-064 (MIAX-063)
- p-valor por par del lead-lag con permutación por bloques (`lead_lag_pvalues` en `miax.graph.significance`): desplaza de forma circular el pasado de todas las monedas con los mismos desfases para todos los retardos y aplica a cada desfase el mismo `peak_lag`, de modo que el p-valor cuenta con haber elegido el máximo entre L retardos. Por defecto junta los nulos de todos los pares tras escalarlos por su mediana (`pooled`); `per_pair` da el p-valor de cada pareja sola. Antes de todo escala cada residuo por la desviación típica de los 60 minutos anteriores (`vol_window`, `scale_by_past_volatility`), porque el desplazamiento circular rompe las rachas de volatilidad comunes y sin ello los p-valores salen demasiado bajos. La versión exacta con muchos desfases en GPU o FFT queda en MIAX-228 (MIAX-064)
- Placebo de calibración del p-valor (`placebo_calibration` en `miax.graph.significance`): calcula los p-valores en los retardos 61 a 65 min, donde no debe haber lead-lag, y devuelve la fracción de pares con p < 0,05 (debe rondar el 5 %). Avisa por log si supera el umbral explícito (0,10) sin lanzar error, para que cada fold lo reporte. `lag_sweep` y `lead_lag_pvalues` aceptan una lista de retardos (`lags`) sin cambiar su comportamiento por defecto (MIAX-229)
- Nulo exacto por pareja con FFT (`engine="fft"` en `lead_lag_pvalues` y `placebo_calibration`): da el mismo nulo que el cálculo directo, pero lee todos los desfases de cada par de una vez como correlación cruzada circular, de modo que `per_pair` con 9.999 desfases corre en minutos en lugar de horas. La fórmula de la correlación pasa a `correlation_from_sums` (`miax.graph.lead_lag`), compartida por los dos motores sin cambiar el resultado. `compare_pvalue_methods` compara `pooled` (199 desfases) con el exacto (9.999) y devuelve Spearman, fracciones con p < 0,05 y < 0,01 y si cumple la tolerancia (MIAX-228)
- Corrección de contrastes múltiples por FDR sobre la tabla de p-valores del lead-lag (`benjamini_hochberg` y `fdr_table` en `miax.graph.fdr`): cada par ordenado es un contraste, los p `NaN` quedan fuera del recuento y se devuelve `q_value` y `significant` (`q_value <= alpha`). Benjamini-Hochberg por defecto y Benjamini-Yekutieli opcional (MIAX-065)
- Aristas dirigidas del grafo de lead-lag (`build_edges` en `miax.graph.edges`): de la tabla ya corregida por FDR se queda con los pares significativos y devuelve una fila por arista `source → target` con su retardo, su peso (`|corr|`), el signo aparte y el `q_value`, ordenadas por peso. Conserva las dos direcciones si ambas son significativas y deja el umbral de peso como parámetro explícito apagado (`min_abs_corr=0.0`), que fija MIAX-068 (MIAX-066)

### Añadido · Épica 8 (GNN temporal)
- Entorno del modelo de grafos fijado en `requirements.txt`: PyTorch 2.12.1 (con GPU CUDA 12.6 en Windows y solo CPU en Linux y en el CI), PyTorch Geometric 2.8.1 y PyTorch Geometric Temporal 0.56.2 con `torch-scatter` y `torch-sparse`; un test comprueba las versiones, la importación y que GConvGRU y A3TGCN entrenan un paso en CPU, y en GPU si la hay (MIAX-115)

### Añadido · Épica 3 (residualización)
- Sensibilidad del grafo de lead-lag al factor (`study_factor_sensitivity` en `miax.eval.factor_sensitivity`, subcomando `factor-sensitivity`): en los 12 folds construye el grafo con cinco factores y lo compara con el de la media por aristas comunes, signo, retardo, pesos y líderes, con una regla fijada de antemano; media, PCA y sus variantes dan el mismo grafo y solo BTC lo cambia (MIAX-056)
- Interfaz común `FactorModel` (`fit` solo con train, `transform` y `factors` sin reajustar, mismos símbolos, `NaN` propagado y estado ajustado vigilado contra fugas) y el modelo de referencia `NoFactor`, para intercambiar las definiciones de factor sin tocar el código que las usa (MIAX-047)
- Factor común = retorno de BTC (`BtcFactor`): beta por OLS en train y residuo `r − β·f` sin alfa, con el residuo de BTC vacío y su retorno disponible como nodo mercado; incluye `ols_betas`, reutilizable por las otras definiciones de factor (MIAX-048)
- Factor común = media transversal de retornos (`MeanFactor`): cada minuto, la media simple de las monedas con retorno (vacía si tienen retorno menos de la mitad), beta por OLS en train y residuo `r − β·f` sin alfa para todas las monedas, sin dar más peso a BTC; su serie de factor sirve de nodo mercado (MIAX-049)
- Factor común = primer componente principal (`PcaFactor`): PCA de la correlación de train por pares, con cargas en unidades de retorno y media 1 que hacen de betas y se congelan; en test, cada minuto el factor se proyecta sobre las monedas presentes, de modo que una moneda muy volátil no domina el factor y los huecos no tiran minutos (MIAX-050)
- Los tests de contrato de los modelos de factor fallan si alguno recalcula algo con los datos de test (el resultado de un minuto de test no puede depender del resto de la muestra), con modelos tramposos que demuestran que la alarma salta; y los tres modelos exponen sus betas congeladas con `betas` (MIAX-051)
- Los residuos de test con betas OLS ajustadas en train y congeladas, que pedía este ticket, ya los dan los tres modelos de factor y los vigila el contrato; el ticket se cierra sin código nuevo y la función que residualiza fold a fold pasa a MIAX-136 (MIAX-052)
- Métrica `correlation_drop`: dice cuánta correlación entre monedas quita una residualización, comparando la correlación media en valor absoluto antes y después en los mismos minutos y pares, junto con la media con signo y el peso del primer autovalor; el valor absoluto evita que la media y el PCA parezcan perfectos solo porque sus residuos suman cero. La correlación por pares y sus autovalores pasan de `miax.viz` a `miax.features.correlation` para compartirlos (MIAX-054)
- Comparativa de las tres definiciones de factor (BTC, media y PCA) con `python -m miax.viz factor-comparison`: en cada trimestre hasta 2025 ajusta cada factor en los dos primeros meses y mide en el tercero cuánta correlación quita, y deja en `reports/tables/` una tabla por trimestre y la tabla de tres columnas para la memoria, con solo los trimestres en que los tres factores tienen al menos 30 monedas; 2026 queda reservado (MIAX-055)
- Estudio de betas móviles frente a betas por fold, y betas a 1 min frente a 5 y 15 min (sesgo por iliquidez): compara los tres factores en los 12 trimestres de prueba con varianza quitada y correlación del residuo con el factor, y aplica una regla de decisión fijada antes de ver los datos (`python -m miax.eval beta-study`); el resultado es mantener las betas por fold a 1 min, y el documento `docs/datos/betas-moviles-y-horizonte.md` recoge las tablas y el sesgo por iliquidez (MIAX-053)
- Comprobación de que queda señal idiosincrática tras residualizar, el punto de decisión de la Épica 3 (`python -m miax.eval idio-signal`): en los 12 folds de validación mide si el pasado de unas monedas predice el residuo de otras más que el azar, comparando con 99 desplazamientos circulares, y aplica una regla fijada antes de ver los datos; queda señal en los 12 folds con los factores media y PCA, pequeña pero robusta a los minutos extremos, así que no se activa el pivote (`docs/datos/senal-idiosincratica.md`). La carga de un fold de `beta_study` pasa a `load_fold` para compartirla (MIAX-057)
- Tests de casos borde de la residualización con los tres factores: moneda o mercado constantes, un solo activo, monedas sin solape temporal con el factor o con el resto, una moneda sin datos en test, un test de una sola fila y un test todo `NaN`; ninguno rompe ni convierte un hueco en 0, y quedan fijadas las diferencias entre factores (con BTC y media una moneda constante tiene beta 0; con PCA queda fuera) (MIAX-059)
- Red antifuga de la residualización: un ayudante de tests cambia todo lo que pasa después de un instante, mete un movimiento enorme y otros huecos, y falla si cambia algo calculado antes. Se aplica a los tres factores, al ajuste en train con proyección sobre test, a las betas móviles, a la partición por trimestre y a la carga de folds; ocho modelos tramposos que miran al futuro de formas distintas hacen fallar el test (MIAX-058)
- Figura de la memoria con la correlación entre monedas antes y después de quitar el factor común (`python -m miax.viz correlation-before-after`): cuatro mapas de calor con la misma escala (crudo y residuos de BTC, media y PCA), la distribución de las correlaciones por pares y el |ρ| medio trimestre a trimestre; cada factor se ajusta en los dos primeros meses del trimestre y se pinta el tercero, y guarda PNG, PDF y un CSV con las cifras (MIAX-060)
- Factor media y PCA sin la propia moneda (`LooMeanFactor`, `LooPcaFactor`) y su comparación en los 12 folds (`python -m miax.eval loo-factor`): quitan la dependencia exacta entre residuos, pero no la correlación negativa de fondo, y apenas cambian las correlaciones por pares; la media y el PCA de siempre siguen siendo el residuo principal (MIAX-215)
- Residuo sin el retraso respecto al mercado (`LaggedFactor`, sobre cualquier factor) y su estudio en los 12 folds (`python -m miax.eval market-lag`): repite el contraste de señal de MIAX-057 y muestra que el lead-lag sobrevive al quitar el mercado de los minutos anteriores; el retraso solo es sistemático con el factor BTC (MIAX-216)
- Notebook `notebooks/02-residualizacion/01-residualizacion-epica-3.ipynb` que cuenta toda la Épica 3 para quien no ha visto cada ticket: por qué hay que quitar el factor común, los tres factores con datos reales, cómo se evita mirar al futuro, cuánto factor quita cada uno, qué beta usar, si queda señal y los dos controles de robustez, con una interpretación y un veredicto tras cada resultado y las conclusiones para la Épica 4 (MIAX-227)

### Añadido · Épica 2 (panel y preprocesado)
- Notebook `notebooks/01-eda/01-panel-epica-2.ipynb` que enseña cómo han quedado los datos tras el preprocesado en los 35 trimestres del universo: explica cada técnica de la Épica 2 con un ejemplo real (rejilla, causas de hueco, validez, retornos al cierre, colas, volatilidad, actividad relativa, panel, barras de 5/15/60 min, caché, contrato y correlación cruda), mide la calidad de los datos, las features, los horizontes y el factor común trimestre a trimestre, y lo interpreta; las tablas salen de `miax.viz.panel_overview`, que carga cada panel una sola vez (MIAX-214)

### Corregido · Épica 2 (panel y preprocesado)
- La figura de correlación cruda ya funciona en periodos con una moneda sin datos, como TONUSDT en 2026T3 (deslistada por Binance el 30 de junio de 2026): esa moneda se aparta del resumen y de los componentes principales en vez de hacer fallar el informe, se nombra en la figura y en la tabla de resumen, y las casillas sin dato del mapa de calor se pintan en gris para no confundirlas con una correlación 0 (MIAX-213)

### Cambiado
- Los notebooks se ordenan por etapa del proyecto: `01-eda` (panel y preprocesado), `02-residualizacion` (factor común), `03-grafo` y `04-modelos`; el notebook de la Épica 3 pasa a `notebooks/02-residualizacion/` (sin ticket)
- Revisión de decisiones del 2026-11-16: diseño de la validación (D-37), objetivo de predicción (D-38), controles de robustez del lead-lag (D-39) y Épica 14 de extensiones (oro, plata, euro, futuros y anuncios macro) en lugar de Polymarket (D-40); tickets nuevos MIAX-215 a 226

---

## [v0.3.0] — 2026-10-27

Cierra la Épica 2 (panel y preprocesado): el contrato de la interfaz `A → B` que valida el panel al construirlo y cargarlo, la prueba de punta a punta del tratamiento de huecos y la figura de correlación cruda, la foto del «antes» del espejismo de factor que se comparará tras residualizar (Épica 3).

### Añadido · Épica 2 (panel y preprocesado, cierre)
- Figura de correlación cruda entre activos (mapa de calor ordenado por categoría, correlación con BTC y varianza de cada componente principal) y tablas con sus cifras, regenerables con `python -m miax.viz raw-correlation`; es la foto del «antes» de residualizar (MIAX-046)
- Contrato de la interfaz `A → B`: `docs/datos/contrato-a-b.md` explica qué es cada feature del panel, en qué unidades está, cómo se leen el tiempo y los huecos y qué no debe hacer quien lo consume, y `validate_panel` lo comprueba automáticamente al construir y al cargar cada panel (sin `inf`, `NaN` en los huecos, sin retornos que salten un hueco, volatilidad no negativa, rejilla regular en UTC) (MIAX-044)
- Red de seguridad del tratamiento de huecos: una prueba de punta a punta recorre la cadena de la caché de velas al panel sobre un escenario sintético con todos los tipos de hueco (vela suelta, minutos sin operaciones, listado tardío, deslistado, caída general y un hueco a caballo de un cambio de mes) y la compara minuto a minuto con un cálculo independiente; estropear a propósito el tratamiento (rellenar con ceros, dar por válidos los minutos sin operaciones, saltarse el hueco, desalinear un minuto) hace fallar los tests (MIAX-045)

---

## [v0.2.0] — 2026-10-23

Cierra la Épica 1 (ingesta de datos) salvo la descarga de los pares nuevos del universo trimestral (MIAX-211), y trae casi toda la Épica 2 (panel y preprocesado): del universo congelado por periodos al panel maestro `tiempo × activo × feature` cacheado en Parquet. Quedan de la Épica 2 el contrato `A → B` (044), los tests de punta a punta (045) y la EDA (046).

### Añadido · Épica 1 (ingesta, cierre)
- Catálogo de pares de Binance: `list_pairs` consulta `/exchangeInfo` y devuelve cada par con su estado (`TRADING` o `BREAK`), activos base y cotizado y si admite spot y margen, con filtros opcionales por activo cotizado y estado (MIAX-024)
- Filtro de universo por volumen: `median_daily_quote_volume` mide la mediana del volumen diario en USDT en una ventana dada y `filter_by_volume` descarta los pares por debajo de un umbral explícito (10 M USDT/día por defecto) o sin velas en la ventana (MIAX-025)
- Filtro de universo por antigüedad: `first_candle_time` consulta la primera vela diaria de cada símbolo hasta una fecha de referencia y `filter_by_listing_age` descarta los pares con menos de 90 días de cotización (por defecto) o sin velas, para dejar fuera tokens recién listados con datos ruidosos (MIAX-026)
- Diversificación del universo por categoría: `configs/categories.yaml` clasifica los activos (L1, L2, DeFi, memecoins, infraestructura, IA, exchange, stablecoins y activos replicados), `load_categories` lo lee y `diversify_universe` limita pares por categoría (10) y en total (50), descarta stablecoins, activos replicados y activos sin categoría, y falla si quedan menos de 4 categorías (MIAX-027)
- Validador de integridad de la caché de klines: `validate_klines` revisa cada Parquet por separado y reporta ficheros ilegibles, esquema incorrecto, duplicados, desorden, velas desalineadas o en el mes equivocado, `close_time` u OHLC incoherentes (errores) y huecos (avisos), sin modificar nada (MIAX-029)
- Subcomandos de la CLI de ingesta: `python -m miax.ingest validate` revisa la integridad de la caché (sale con código 1 si hay errores o si un símbolo no tiene caché) y `python -m miax.ingest pairs` lista el catálogo de pares completo, con `--quote` y `--status` opcionales para filtrar, ambos con `--output` para guardar el resultado en Parquet; `download` sigue siendo el comando por defecto (MIAX-029)
- Las descargas de `/klines` cuentan con su peso real de 2 en el limitador, en lugar de 1 (MIAX-029)
- Universo congelado por periodos: `configs/universe_params.yaml` fija los parámetros y `python -m miax.ingest universe` elige, para cada año desde 2018, hasta 40 pares con al menos 5 M USDT/día de volumen mediano en los tres meses anteriores (sin usar datos del propio periodo) y los guarda en `configs/universe.yaml`, que `load_universe` lee de vuelta; `configs/categories.yaml` se amplía con los activos históricos y deslistados que fueron líquidos desde 2017 y una categoría `gaming` (MIAX-028)
- Tests de ingesta sin red: fixtures grabados de Binance (`tests/fixtures/binance/`, regenerables con `scripts/dev/record_fixtures.py`) y un Binance falso que atiende `/klines` y `/exchangeInfo` desde ellos; la CLI real (`download`, `validate`, `pairs`, `universe`) se prueba de punta a punta, incluidos la reanudación, el hueco de LUNAUSDT, un 429 con `Retry-After` y el par EOS en `BREAK`. La guardia de red apunta además los proxies a una dirección inalcanzable para que un subproceso con `requests` no salga a internet (MIAX-032)
- Documento del sesgo de supervivencia (`docs/datos/sesgo-supervivencia.md`): mide que la API de Binance sí sirve el histórico de los pares deslistados, explica cómo el universo por periodos los incluye (12 de 104 símbolos hoy en `BREAK`) y lista qué pares siguen faltando y por qué; se corrige el riesgo 8 del README, que afirmaba lo contrario (MIAX-031)
- Informe de cobertura temporal de la caché de klines: `coverage_report` da, por símbolo, la fecha inicial y final, el porcentaje de velas presentes, el de minutos con operaciones (`num_trades > 0`), los huecos y las velas que faltan al principio o al final del rango, y `universe_coverage` lo mide para cada par en su periodo del universo para detectar series cortadas (BCC, BCHABC, LUNA); `python -m miax.ingest coverage` lo ejecuta con `--symbol` o `--universe`, y sale con código 1 si algún símbolo no tiene velas (MIAX-030)
- Universos semestral y anual para pruebas de robustez: `configs/universe_params_semiannual.yaml` y `configs/universe_params_annual.yaml` generan `configs/universe_semiannual.yaml` y `configs/universe_annual.yaml` con la misma regla que el principal, cambiando solo la duración del periodo, para comprobar que las conclusiones no dependen de la frecuencia de rebalanceo (MIAX-198)

### Añadido · Épica 2 (panel y preprocesado)
- Alineación a una rejilla temporal común en UTC: `align_klines` devuelve, por campo, una tabla `tiempo × símbolo` con el mismo índice para todos los símbolos en un rango dado; lo que falta queda como `NaN`, nunca como 0 ni relleno, y una vela duplicada o desalineada falla con el símbolo en el error (MIAX-033)
- Clasificación de los huecos por causa: `classify_slots` y `classify_klines` etiquetan cada slot de la rejilla común como válido, vela sin operaciones, par aún no listado, parada del símbolo, caída de Binance (falta en al menos dos símbolos y en la mitad o más de los vivos), par deslistado o sin datos (`download_ends_from_universe` da el fin de descarga de cada par para no confundir el fin de la caché con un deslistado); `gap_runs` lista los tramos y `cause_counts` los cuenta por símbolo y causa. Es una clasificación ex post, para limpiar y para la memoria, nunca una feature del modelo; `cache_bounds` da la primera y la última vela de la caché de un símbolo (MIAX-034)
- Máscara de validez de huecos sin rellenar con ceros: `validity_mask` marca válido solo el slot con operaciones, `return_validity` exige que lo sean `t` y `t-1`, y `mask_invalid` deja `NaN` (nunca 0) en lo inválido, de modo que un hueco no se convierte en un retorno cero (MIAX-035)
- Retornos logarítmicos a 1 paso sobre los precios alineados, indexados por el instante en que se conocen (`open_time + intervalo`: el de la vela de 10:00 a 10:01 va en la fila 10:01): `log_returns` deja `NaN` (nunca 0) donde no son válidos `t` y `t-1`, y `returns_from_cache` los da desde la caché usando la vela anterior al rango para que el primer slot tenga retorno (MIAX-036)
- Decisión y herramientas sobre los valores extremos de los retornos: por defecto no se recorta nada (en 2025 el 0,1 % de los retornos aporta del 12 % al 40 % de la varianza y no parecen errores de datos), `tail_report` describe las colas de cada símbolo y `fit_clip_bounds` y `clip_returns` permiten winsorizar solo como análisis de sensibilidad, con límites ajustados en train y sin convertir nada en 0; documentado en `docs/datos/colas-retornos.md` (MIAX-037)
- Volatilidad realizada por ventana: `realized_volatility` calcula la raíz de la suma de retornos al cuadrado de las últimas `W` filas (60 por defecto), mirando solo hacia atrás, y la reescala por `W / n` para no infravalorar los pares con huecos; da `NaN` si menos del 80 % de la ventana tiene retorno válido, y `realized_volatility_from_cache` la entrega desde la caché con la ventana del primer slot ya completa (MIAX-038)
- Volumen relativo al propio pasado de cada activo: `log_relative_to_past` da `ln(V_τ)` menos la media del log de las 10080 velas válidas anteriores (7 días a 1m, sin incluir la vela actual ni mirar al futuro), de modo que BTC y un token pequeño quedan en la misma escala y un cambio de régimen se absorbe en una semana; es `NaN` (nunca 0) si el slot no es válido o menos de la mitad de la ventana lo es, y `relative_volume_from_cache` lo entrega desde la caché con la base del primer slot completa (MIAX-039)
- Número de operaciones relativo al propio pasado de cada activo: `relative_trades_from_cache` aplica a `num_trades` la misma base móvil de 7 días hacia atrás que el volumen relativo (sin la vela actual ni mirar al futuro), de modo que mide cuántas manos operan y no cuánto dinero, y `relative_activity_from_cache` hace lo mismo para cualquiera de `quote_asset_volume`, `volume` o `num_trades` (MIAX-040)
- Remuestreo de las velas de 1m a barras de 5m, 15m y 1h (`resample_from_cache`) y retornos a esos horizontes (`horizon_returns_from_cache`) desde el mismo origen: una barra es válida si su último minuto es válido y al menos el 80 % de sus minutos lo son, `open` es el del primer minuto válido, `high` y `low` el máximo y el mínimo de los minutos válidos, `close` el último y los volúmenes y operaciones se suman sin reescalar (MIAX-042)
- Panel maestro `tiempo × activo × feature`: `build_panel` entrega en un objeto `Panel` (estructura que no se reasigna ni admite features nuevas; los DataFrames internos no están protegidos, copia antes de modificar) el retorno, la volatilidad realizada, el volumen relativo y el número de operaciones relativo a 1m (cada uno idéntico a su `*_from_cache`) con la máscara de validez y `to_array()` de forma `(T, N, F)`, leyendo la caché dos veces en lugar de ocho; `period_panels` rinde un panel por periodo del universo, de uno en uno, y `NaN` (nunca 0) marca lo no válido (MIAX-041)
- Caché del panel en Parquet: `save_panel` y `load_panel` guardan y leen el panel de cada periodo con un fichero por feature y `valid` en `data/processed/panel/{intervalo}/{inicio}_{fin}/` (ida y vuelta idéntica bit a bit, con carga parcial de features y símbolos), `cached_panel` y `cached_period_panels` lo cargan en segundos si la caché vale y lo reconstruyen si cambian los parámetros o la caché de velas (huella de nombre y tamaño de los ficheros de mes), o se sube la versión del cálculo de las features (`FEATURES_VERSION`), y `python -m miax.features panel` genera la caché de todos los periodos del universo (MIAX-043)
- Subcomando `python -m miax.ingest sync` para completar la caché de velas con lo que necesitan los universos: por símbolo baja un tramo continuo desde su primer periodo en cualquiera de los universos menos unos días de calentamiento (7 por defecto) hasta el final de su último periodo, por delante y **por detrás** de lo ya cacheado (`fill_range`) y sin repetir lo que ya hay; un par que Binance no sirve en 1m en su rango (BCCUSDT, BCHABCUSDT) cuenta como 0 velas, no como fallo (MIAX-211)

### Cambiado
- El reparto por épicas desaparece de `ONBOARDING.md` y `WORKFLOW.md`: los tres hacemos de todo, y A, B y C quedan como etapas del pipeline, no como personas
- `load_klines` acepta `columns` para leer solo las columnas necesarias (más `open_time`), y la aritmética de slots de la cobertura se reutiliza como `slot_bounds`, sin cambiar el comportamiento (MIAX-033)
- La lista de ficheros de mes de un símbolo (`_month_files`) pasa de `integrity.py` a `store.py` para reutilizarla en `cache_bounds`, y `_grid_ms` de `alignment.py` pasa a ser pública (`grid_ms`) para reutilizarla en la clasificación, sin cambiar el comportamiento (MIAX-034)
- El desplazamiento del índice al instante de cierre de la vela pasa a la función pública `shift_to_close` y la comprobación de los parámetros de ventana a `check_window_params`, para reutilizarlas en el volumen relativo sin duplicarlas; `log_returns` y `realized_volatility` no cambian su comportamiento (MIAX-039)
- La cache de klines se guarda por defecto en `data/raw/klines` en lugar de `data/klines`: la descarga, la validación y la cobertura leen y escriben ahí, de modo que la carpeta `klines` del Drive se copia tal cual dentro de `data/raw/` (MIAX-197)
- Reglas de equipo ampliadas en `CLAUDE.md` y `AGENTS.md`: se refactoriza código de tickets cerrados antes que duplicarlo (sin cambios masivos), sin atribución a Claude en commits y PR, prueba de humo real antes del PR, cierre al mergear con squash (con el mensaje de todos los commits) y CLI con subcomandos
- `relative_volume_from_cache` delega en la nueva `relative_activity_from_cache` para no duplicar la lectura de la caché con el número de operaciones, sin cambiar el comportamiento (MIAX-040)
- El universo principal (`configs/universe.yaml`) pasa de periodos anuales a trimestrales, decidido antes de ver resultados de lead-lag; los mismos parámetros (suelo de 5 M, 40 pares, 10 por categoría) con `period_months: 3` (MIAX-198)
- El backlog recoge MIAX-211 (descarga de los pares nuevos de los tres universos) y los cuatro tickets exploratorios del tutor que solo estaban en Trello (MIAX-199, 200, 209 y 210)
- La caché de klines admite nombres de símbolo no latinos (`币安人生USDT`) sin dejar de prohibir separadores, `:` y `..`, y el bucle de `download_symbols` (orden, cortacircuitos y clasificación de errores) pasa a `run_symbol_batch` en `miax.ingest.batch` para que lo comparta `sync`, sin cambiar el comportamiento (MIAX-211)
- El universo solo admite pares que cotizaban al cierre de su ventana de volumen (volumen en el último día, `recent_trading_days: 1`): antes un par que dejaba de cotizar dentro de la ventana conservaba su mediana y entraba en un periodo sin velas (BCC, BCHABC, HNT, FTT, COCOS, MATIC, RNDR, EOS). Los tres universos se regeneran: el trimestral pasa de 1000 a 996 par-periodo (entran SNX, AR, GALA y S), el semestral de 506 a 502 y el anual de 244 a 240 (MIAX-212)

---

## [v0.1.0] — 2026-10-11

Primera release. Cierra la Épica 0: entorno fijado, paquete instalable, lint, tests, CI, utilidades comunes y ramas protegidas. Incluye además el arranque de la Épica 1 (ingesta de Binance, MIAX-016 a MIAX-023), que ya estaba en `develop`.

### Añadido · Épica 0 (fundación)
- README que explica el TFM completo a alguien sin contexto previo: problema, espejismo de factor, pregunta de investigación, metodología, evaluación y riesgos (MIAX-001)
- Tres diagramas vectoriales de la memoria: concepto de lead-lag, espejismo de factor y pipeline metodológico (MIAX-001)
- Banner de portada del repositorio (MIAX-001)
- Estructura de carpetas del proyecto con marcadores de posición (MIAX-001)
- `CLAUDE.md` con las reglas que cargan automáticamente todos los Claude del equipo: flujo de trabajo, modelo de ramas, convenciones de código y qué no se hace (MIAX-002)
- `AGENTS.md` para herramientas que no leen `CLAUDE.md` (MIAX-002)
- Cuatro subagentes versionados que ejecutan el flujo `coder → auditor → fixer → tester` en Sonnet (MIAX-003)
- Comprobación automática de entorno al arrancar sesión: avisa de paquetes, skills y subagentes que falten, y de estar en `main` (MIAX-004)
- Backlog completo del proyecto, numerado y ordenado por dependencias, desde la fase semilla hasta la defensa (MIAX-002)
- Proceso de equipo documentado: tablero, límite de trabajo en curso, definición de hecho y reparto por épicas (MIAX-002)
- Bitácora compartida entre sesiones para que los tres Claude sepan qué están haciendo los demás (MIAX-002)
- Entorno fijado sobre Python 3.12: `pip install -r requirements.txt` instala las mismas versiones exactas de datos, cálculo, grafos, configuración, visualización y desarrollo en cualquier máquina (MIAX-005)
- Test que falla si una dependencia entra en `requirements.txt` con rango en lugar de versión exacta (MIAX-005)
- Guía para instalar GitHub CLI e iniciar sesión, necesaria para abrir PR desde Claude (MIAX-005)
- Paquete `miax` instalable en modo editable: con `pip install -e .`, `import miax` funciona desde cualquier directorio (MIAX-006)
- Lint y formato con ruff en todo el repo: exige type hints y docstrings en funciones públicas, semillas con `default_rng` y fechas con zona horaria (MIAX-007)
- Configuración de pytest en `pyproject.toml`: recorre `tests/unit` y `tests/integration`, y falla ante marcadores o configuración desconocidos (MIAX-008)
- Guardia de red `autouse` que hace fallar cualquier test que intente conectar por socket, con mensaje explicando qué regla se ha roto (MIAX-008)
- Carga tipada de configuración desde YAML: `load_config` valida un fichero de `configs/` contra un dataclass y falla con un mensaje claro si falta un campo obligatorio, si un tipo no coincide o si hay un campo desconocido (MIAX-009)
- `utils.seeds`: fija la misma semilla en `random`, `numpy` y `torch` (si está instalado), y crea generadores numpy independientes con `default_rng` (MIAX-010)
- Lectura y escritura de Parquet con rutas relativas a la raíz del repo: la escritura es atómica y releer devuelve el mismo DataFrame, tipos e índice incluidos (MIAX-011)
- `get_logger`: todos los módulos loguean con el mismo formato (hora UTC, nivel, nombre, mensaje) y con nivel configurable; ruff prohíbe `print` en `src/` (MIAX-012)
- Plantillas de GitHub: abrir un PR precarga qué hace, cómo se ha comprobado, qué queda fuera, riesgo de fuga de datos y checklist; los issues salen de plantillas de incidencia o tarea, no en blanco (MIAX-014)
- CI en GitHub Actions: cada PR a `develop` o `main` ejecuta `ruff check`, `ruff format --check` y `pytest` sobre Python 3.12, y fuerza finales de línea LF para que el formato no dependa del sistema operativo (MIAX-013)
- Ramas `main` y `develop` protegidas: todo entra por PR, sin force-push ni borrado, y el check `Lint y tests` del CI tiene que estar en verde para mergear (MIAX-015)

### Añadido · Épica 1 (ingesta, en curso)
- Cliente HTTP base de la ingesta (`HttpClient`): GET con timeout y reintentos con backoff exponencial ante timeouts, fallos de conexión y 5xx; un 4xx falla al instante sin reintentar (MIAX-016)
- El cliente HTTP trata 429 y 418 como reintentables: espera lo que indique `Retry-After` (segundos o fecha HTTP, con tope configurable) o, si no viene, el backoff exponencial, de modo que un rate limit no rompe la descarga (MIAX-017)
- Descarga de klines con paginación hacia delante: un rango de más de 1000 velas se pide en bloques avanzando el cursor a la última `open_time` + 1 ms y se devuelve entero, con las columnas crudas de Binance tipadas (MIAX-018)
- Cacheo local de klines en Parquet, un fichero por mes UTC (`data/klines/{símbolo}/{intervalo}/YYYY-MM.parquet`): `save_klines` guarda ordenado por `open_time` y `load_klines` relee, con rango opcional, exactamente lo guardado (MIAX-020)
- Limitador de peso por ventana deslizante (`RateLimiter`): el cliente HTTP puede frenar antes de superar el presupuesto de peso de Binance y resincronizarse con la cabecera `X-MBX-USED-WEIGHT-1M`, para que una descarga larga no provoque 429 ni baneo de IP (MIAX-019)
- Reanudación de la descarga de klines: `update_symbol` baja solo las velas posteriores a la última cacheada conservando las velas previas del mes parcial, y relanzar con el rango ya cubierto no hace ninguna llamada a Binance (MIAX-021)
- CLI de ingesta: `python -m miax.ingest --symbol BTCUSDT` descarga y cachea klines de un rango en UTC (por defecto, 1m y los últimos 30 días), reanudando lo ya bajado y frenando con el limitador de peso (MIAX-022)
- Descarga masiva desde la CLI: `--symbol BTCUSDT,ETHUSDT,SOLUSDT` baja N símbolos en orden con un único limitador de peso compartido, muestra el progreso `[i/N]` y un resumen final, y un símbolo que falla no aborta el resto (MIAX-023)

### Cambiado
- Las tarjetas de Trello se asignan con una etiqueta por persona y la URL del PR se añade a la descripción, porque el conector de Trello no puede asignar miembros ni comentar (MIAX-005)

[Sin publicar]: https://github.com/raulrodriguezlr/tfm-miax/compare/v0.3.0...develop
[v0.3.0]: https://github.com/raulrodriguezlr/tfm-miax/releases/tag/v0.3.0
[v0.2.0]: https://github.com/raulrodriguezlr/tfm-miax/releases/tag/v0.2.0
[v0.1.0]: https://github.com/raulrodriguezlr/tfm-miax/releases/tag/v0.1.0
