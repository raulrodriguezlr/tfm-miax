# Backlog

Todas las tareas del TFM, de la fase semilla a la defensa. **Numeradas en el orden en que hay que hacerlas.**

- Un ticket = una rama `feature/MIAX-XXX` = un PR contra `develop`.
- No cojas un ticket si sus dependencias no están en *Done*.
- Si un ticket resulta ser dos tickets, se parte. No se amplía.

Proceso en [WORKFLOW.md](WORKFLOW.md) · Reglas en [CLAUDE.md](../../CLAUDE.md) · Estado del equipo en [ESTADO.md](ESTADO.md)

**Leyenda:** `Dep.` = tickets que deben estar cerrados antes. `—` = sin dependencias.

---

## Índice

| Épica | Tickets | Área | Qué deja hecho |
|---|---|---|---|
| [0. Fundación](#épica-0--fundación-del-proyecto) | 001–015 | A | Repo, reglas, entorno, CI |
| [1. Ingesta](#épica-1--ingesta-de-datos) | 016–032, 197, 198, 211 (+209 exploratorio) | A | Histórico de Binance en local |
| [2. Panel y preprocesado](#épica-2--panel-y-preprocesado) | 033–046 (+210 exploratorio) | A | Panel limpio de retornos |
| [3. Residualización](#épica-3--residualización-del-factor-común) | 047–060 | B | Retornos idiosincráticos |
| [4. Lead-lag](#épica-4--lead-lag-línea-base) | 061–076, 217, 228, 229, 234, 236, 237, 246 (+199 exploratorio) | B | Grafo dirigido con FDR |
| [5. Descubrimiento causal](#épica-5--descubrimiento-causal) | 077–090, 235 | B | Grafo causal con PCMCI |
| [6. Estabilidad](#épica-6--estabilidad-del-grafo) | 091–100 | B | ¿Aguanta el grafo en el tiempo? |
| [7. Baselines](#épica-7--baselines-predictivos) | 101–114 | C | Los rivales del GNN |
| [8. GNN temporal](#épica-8--gnn-temporal) | 115–130 | C | El modelo de grafos |
| [9. Validación](#épica-9--validación-sin-fuga-de-datos) | 131–142 | C | Purga, embargo, métricas |
| [10. Test económico](#épica-10--test-económico) | 143–158 | C | ¿Sobrevive a los costes? |
| [11. Dashboard](#épica-11--dashboard) | 159–172, 232, 238–245 | Todos | La web de la defensa: historia y laboratorio |
| [12. Reproducibilidad](#épica-12--reproducibilidad) | 173–182 | A | Que se pueda replicar |
| [13. Memoria y defensa](#épica-13--memoria-y-defensa) | 183–196 (+200 exploratorio) | Todos | El documento y el pitch |
| [14. Extensiones](#épica-14--extensiones-y-valor-añadido) | 219–226 | Todos | Externos (oro, plata, euro), futuros y macro |
| [Fuera de épica](#fuera-de-épica) | 201–208, 233 | Todos | Mejoras de proceso y extensiones |

### Orden recomendado (repaso del 2026-12-24)

El número no es una prioridad. Lo que marca la fecha de entrega es la cadena de tickets que solo se pueden hacer uno detrás de otro, y hoy la más larga tiene 14:

`101 → 143 → 144 → 145 → 146 → 147 → 148 → 151 → 152 → 156 → 189 → 192 → 195 → 196`

Empieza en **MIAX-101**, que está libre. Mientras no se cierre, no avanza casi nada de las Épicas 7 a 10. Con tres personas se puede ir por tres vías a la vez:

| Vía | Tickets, en orden | Qué desbloquea |
|---|---|---|
| **Grafo para el modelo** | 083, 085, 234, 235, 246, 087, 137 | El grafo de cada fold, estimado solo con el pasado |
| **Modelos y validación** | 101, 109, 131 a 133, 139, 140, 103 a 108 | Los rivales del grafo y las métricas |
| **Cartera y web** | 143 a 151 con predicciones sintéticas; 238, 159 y 239 | El test económico listo cuando lleguen los modelos, y el diseño aprobado |

La 246 ya está decidida (opción A: las monedas de precio a saltos no entran en el factor; ver ESTADO §2). Al integrarla, la 087 y la 137 dejan de estar paradas.

---

## Épica 0 — Fundación del proyecto

**Release objetivo:** `v0.1.0`

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-001 | README, diagramas y estructura de carpetas | — | ✅ Hecho |
| MIAX-002 | `CLAUDE.md`, `AGENTS.md`, backlog y proceso de equipo | 001 | ✅ Hecho |
| MIAX-003 | Cuatro subagentes versionados en `.claude/agents` | 002 | ✅ Hecho |
| MIAX-004 | Comprobación de entorno al arrancar sesión | 002 | ✅ Hecho |
| MIAX-005 | `requirements.txt` con versiones exactas fijadas | — | `pip install -r` reproduce el entorno |
| MIAX-006 | `pyproject.toml` y paquete instalable con `pip install -e .` | 005 | `import miax` funciona desde cualquier sitio |
| MIAX-007 | Configurar `ruff` (lint y formato) | 006 | `ruff check .` pasa en limpio |
| MIAX-008 | Configurar `pytest` y estructura de `tests/` | 006 | `pytest` corre y encuentra los tests |
| MIAX-009 | `utils/config.py`: cargar configuración desde YAML | 006 | Un YAML de `configs/` se lee tipado |
| MIAX-010 | `utils/seeds.py`: semillas deterministas globales | 006 | Dos ejecuciones dan el mismo resultado |
| MIAX-011 | `utils/io.py`: lectura y escritura de Parquet con rutas del repo | 006 | Guardar y releer un DataFrame es idéntico |
| MIAX-012 | `utils/logging.py`: logging con formato común | 006 | Todos los módulos loguean igual |
| MIAX-013 | CI en GitHub Actions: `ruff` + `pytest` en cada PR | 007, 008 | El PR muestra el check en verde |
| MIAX-014 | Plantillas de PR e issue en `.github/` | 002 | Abrir un PR precarga la plantilla |
| MIAX-015 | Crear `develop` y proteger `main` y `develop` | 013 | No se puede hacer push directo a ninguna |

---

## Épica 1 — Ingesta de datos

**Release objetivo:** `v0.2.0` · **Área:** A

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-016 | Cliente HTTP base con timeout y reintentos | 006, 012 | Un fallo transitorio se reintenta solo |
| MIAX-017 | Backoff ante 429 y 418 respetando `Retry-After` | 016 | Simular un 429 no rompe la descarga |
| MIAX-018 | Descarga de klines con paginación hacia delante | 016, 017 | Un rango mayor de 1000 velas se descarga entero |
| MIAX-019 | Limitador de peticiones por peso de IP | 017 | Una descarga larga no provoca baneo |
| MIAX-020 | Guardar un símbolo en Parquet particionado por mes | 011, 018 | El fichero se relee y coincide |
| MIAX-021 | Reanudación: no volver a descargar lo ya cacheado | 020 | Relanzar la descarga no repite llamadas |
| MIAX-022 | CLI de descarga: símbolo, intervalo y rango de fechas | 020 | `python -m miax.ingest --symbol BTCUSDT` funciona |
| MIAX-023 | Descarga masiva de N símbolos con progreso | 021, 022 | 30 símbolos se descargan sin intervención |
| MIAX-024 | Consultar `/exchangeInfo`: pares disponibles y su estado | 016 | Se lista el catálogo completo de pares |
| MIAX-025 | Filtro de universo por volumen mínimo | 024 | Se descartan pares ilíquidos con un umbral |
| MIAX-026 | Filtro de universo por antigüedad mínima de listado | 024 | Se descartan tokens recién listados |
| MIAX-027 | Diversificación del universo por categoría (L1, L2, DeFi, memecoins) | 025, 026 | El universo no es solo L1 |
| MIAX-028 | Congelar el universo elegido en `configs/universe.yaml` | 027 | El universo es un fichero versionado, no código |
| MIAX-029 | Validador de integridad: huecos, duplicados, timestamps desordenados | 020 | Un fichero corrupto se detecta y se reporta |
| MIAX-030 | Informe de cobertura temporal por símbolo | 029 | Tabla de fecha inicial, final y % de velas presentes |
| MIAX-031 | Documentar el sesgo de supervivencia como limitación declarada | 024 | Queda escrito qué pares faltan y por qué |
| MIAX-032 | Tests de ingesta con fixtures, sin tocar la red | 018, 021 | `pytest` pasa sin conexión |
| MIAX-197 | Guardar la cache de klines en data/raw/klines | 020 | Descarga, validación y cobertura usan data/raw/klines por defecto |
| MIAX-198 | Universos trimestral (principal), semestral y anual (robustez) | 028 | Tres universos congelados; el trimestral es configs/universe.yaml |
| MIAX-211 | Descargar las velas 1m de los pares nuevos de los tres universos (trimestral, semestral y anual), con su calentamiento | 198 | `coverage --universe` no muestra ningún par del universo sin caché; el zip compartido se regenera |
| MIAX-209 | [APARCADO, ver Épica 14] [EXPLORATORIO] Adaptador de ingesta de una fuente externa no cripto (p. ej. Polymarket 5m), con el mismo contrato que las klines | 016, 020 | Una serie externa se descarga, se cachea en Parquet y se relee como un símbolo de Binance |
| MIAX-212 | Excluir del universo los pares que no cotizan al cierre de su ventana de volumen | 198, 211 | Los tres universos regenerados no tienen ningún par-periodo sin velas salvo los que dejan de cotizar ya dentro del periodo |
| MIAX-230 | [FIX] La caché cubre los 12 meses de train de cada fold: calentamiento de `sync` a 366 días y aviso en `load_fold` al descartar por falta de descarga (incidencia de CLAUDE.md §11) | 211 | Con la caché resincronizada, ningún fold de D-37 descarta una moneda que ya cotizaba al empezar su train por no tener datos en la caché, y si ocurre queda en el log |
| MIAX-231 | [FIX] Repetir con la caché completa los estudios cuyos números se usan (CLAUDE.md §11, paso 3): referencia D-54, placebo D-50, poda (068, calibración y 12 folds) y sensibilidad al factor (056) | 230 | Los números de ESTADO y `docs/datos/` de esos estudios salen de la caché resincronizada, y se dice qué conclusión cambia |

---

## Épica 2 — Panel y preprocesado

**Release objetivo:** `v0.3.0` · **Área:** A · **Salida:** interfaz `A → B`

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-033 | Alinear todas las series a una rejilla temporal común en UTC | 020, 028 | Todos los símbolos comparten índice |
| MIAX-034 | Detectar y clasificar huecos: sin trades, símbolo caído, listado tardío | 033 | Cada hueco tiene una causa etiquetada |
| MIAX-035 | Política de huecos con máscara de validez, **sin** `fillna(0)` | 034 | Un hueco no se convierte en un retorno cero |
| MIAX-036 | Retornos logarítmicos sobre precios alineados | 035 | Los retornos son aditivos en el tiempo |
| MIAX-037 | Tratamiento de valores extremos y decisión sobre winsorización | 036 | Queda documentado qué se recorta y por qué |
| MIAX-038 | Volatilidad realizada por ventana | 036 | Feature disponible por activo y periodo |
| MIAX-039 | Volumen normalizado por activo | 033 | Comparable entre activos de tamaño distinto |
| MIAX-040 | Número de operaciones normalizado como proxy de actividad | 033 | Feature disponible por activo y periodo |
| MIAX-041 | Constructor del panel maestro `[tiempo × activo × feature]` | 036–040 | Un solo objeto alimenta todo lo demás |
| MIAX-042 | Remuestreo a 5m, 15m y 1h desde las velas de 1m | 036 | Los cuatro horizontes salen del mismo origen |
| MIAX-043 | Cachear el panel en Parquet particionado | 011, 041 | Cargar el panel tarda segundos, no minutos |
| MIAX-044 | Contrato de la interfaz `A → B`: esquema y validación | 041 | B puede consumir el panel sin preguntar |
| MIAX-045 | Tests de preprocesado, con foco en huecos y alineación | 035, 036 | Un hueco mal tratado hace fallar un test |
| MIAX-046 | EDA del panel y figura de correlación cruda para la memoria | 041 | Figura en `reports/figures/` |
| MIAX-213 | La EDA de correlación cruda admite periodos con una moneda sin datos (deslistada dentro del periodo, como TONUSDT en 2026T3) | 046 | `raw-correlation --period 2026-07-01` genera figura y tablas; las monedas sin datos quedan fuera de los componentes y se anotan; 2025T1 no cambia |
| MIAX-214 | Notebook del panel: cómo han quedado los datos tras el preprocesado, con las técnicas de la Épica 2 explicadas e interpretadas | 046, 213 | `notebooks/01-eda/01-panel-epica-2.ipynb` se ejecuta de principio a fin sobre la caché local, cubre 033–046 y 213 con una interpretación tras cada tabla o figura, y su lógica reutilizable vive en `src/` con tests |
| MIAX-210 | [APARCADO, ver Épica 14] [EXPLORATORIO] Reloj event-time para series que no cotizan 24/7, sin rellenar huecos | 035, 041, 209 | Dos series con cobertura distinta se alinean sin `fillna`, con máscara, y queda documentado |

---

## Épica 3 — Residualización del factor común

**Release objetivo:** `v0.4.0` · **Área:** B · **Riesgo cubierto:** espejismo de factor

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-047 | Interfaz común `FactorModel` con `fit` / `transform` | 044 | Las tres definiciones de factor son intercambiables |
| MIAX-048 | Factor = retorno de BTC | 047 | Devuelve residuos por activo |
| MIAX-049 | Factor = media transversal de retornos | 047 | Devuelve residuos por activo |
| MIAX-050 | Factor = primera componente principal | 047 | Devuelve residuos y cargas |
| MIAX-051 | `fit` solo en train: guardar betas y cargas, y **proyectarlas** sobre test | 048–050 | Test existe un test que falla si se recalcula en test |
| MIAX-052 | Residuos por OLS con betas congeladas · **cubierto por 048–051** (ver ESTADO) | 051 | Los residuos de test usan betas de train |
| MIAX-053 | Betas móviles frente a betas por fold, y betas estimadas a 1 minuto frente a 5 y 15 minutos (sesgo por iliquidez): comparar y decidir | 052 | Decisión documentada con datos |
| MIAX-054 | Métrica: caída de correlación media tras residualizar | 052 | Un número que dice cuánto factor se ha quitado |
| MIAX-055 | Comparativa de las tres definiciones de factor | 048–050, 054 | Tabla con las tres columnas |
| MIAX-056 | Análisis de sensibilidad del resultado al factor elegido | 055, 066 | Se sabe si la conclusión depende de la elección |
| MIAX-057 | Comprobar que queda señal idiosincrática tras residualizar | 054 | Si no queda, se activa el pivote del README §7.1 |
| MIAX-058 | Test antifuga específico de la residualización | 051 | Inyectar futuro hace fallar el test |
| MIAX-059 | Tests unitarios de residualización | 052 | Cobertura de casos borde: serie constante, un solo activo y activos sin solape temporal (`tests/unit/test_residualization_edge_cases.py`) |
| MIAX-060 | Figura de memoria: correlación antes y después de residualizar | 054 | Figura en `reports/figures/` |
| MIAX-215 | Factor media y PCA **sin la propia moneda** (*leave-one-out*): el factor de cada activo se calcula con los demás | 049, 050 | Los residuos dejan de sumar cero por construcción; se compara con D-35 y D-36 |
| MIAX-216 | Variante de residualización que quita también el factor de los minutos anteriores (betas con retardos) | 051 | Se reportan las dos versiones del residuo: con y sin el retraso respecto al mercado |
| MIAX-227 | Notebook de la residualización: qué queda al quitar el factor común, con cada resultado de la Épica 3 explicado e interpretado | 057, 060, 215, 216 | `notebooks/02-residualizacion/01-residualizacion-epica-3.ipynb` se ejecuta de principio a fin sobre la caché local; cubre 047–060, 215 y 216, con interpretación y veredicto tras cada resultado; la lógica reutilizable vive en `src/` con tests; se versiona con salidas (D-33) |

---

## Épica 4 — Lead-lag, línea base

**Release objetivo:** `v0.5.0` · **Área:** B

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-061 | Correlación cruzada con retardo entre dos series | 052 | Función probada contra un caso sintético |
| MIAX-062 | Barrido de retardos de 1 a L para todos los pares | 061 | Matriz `[activo × activo × retardo]` |
| MIAX-063 | Selección del retardo de correlación máxima por par | 062 | Un retardo y un signo por par ordenado |
| MIAX-064 | p-valor por permutación de bloques, corrigiendo el sesgo de selección | 063 | El p-valor tiene en cuenta que se eligió el máximo |
| MIAX-065 | Corrección de tests múltiples por FDR de Benjamini-Hochberg | 064 | Miles de contrastes no generan cientos de falsos |
| MIAX-066 | Construir aristas dirigidas `i → j` a partir de lo significativo | 065, 228, 229 | Lista de aristas con retardo y peso |
| MIAX-067 | Matriz de adyacencia ponderada | 066 | Objeto que consume el modelo |
| MIAX-068 | Umbral de peso y poda del grafo | 067 | El grafo no es una malla completa |
| MIAX-069 | Estimador de Hayashi-Yoshida para datos asíncronos | 061 | Alternativa disponible si se baja a tick |
| MIAX-070 | Control del efecto Epps y de la microestructura | 069 | Queda acotado el lead-lag espurio por iliquidez |
| MIAX-071 | Grafo **sin** residualizar, como anclaje de contraste | 062 | Se ve el "todo apunta a BTC" |
| MIAX-072 | Comparativa grafo crudo frente a grafo residualizado | 067, 071 | Se cuantifica qué elimina la residualización |
| MIAX-073 | Métricas de red: grado, centralidad, reciprocidad | 067 | Tabla de nodos más influyentes |
| MIAX-074 | Contrato de la interfaz `B → C`: formato de adyacencia por fold | 067 | C puede consumirla sin preguntar |
| MIAX-075 | Tests del estimador de lead-lag con series de retardo conocido | 061, 063 | Detecta un retardo inyectado a propósito |
| MIAX-076 | Figura de memoria: grafo de lead-lag | 068, 073 | Figura en `reports/figures/` |
| MIAX-217 | Control de liquidez: ¿la dirección de las aristas se explica por el volumen o por la frecuencia de operaciones? | 066 | Queda medido cuánto lead-lag es solo «el líquido adelanta al ilíquido» |
| MIAX-228 | p-valor exacto por pareja (`per_pair` con 9.999 desplazamientos) con FFT en CPU; GPU solo si no basta | 064 | Corre en minutos por fold de 12 meses con 40 monedas y coincide con `pooled` dentro de una tolerancia, lo que valida su supuesto de forma común. La FFT da todos los desplazamientos circulares a la vez y solo usa numpy/scipy; la vía GPU necesitaría antes MIAX-115 (PyTorch), que se puede adelantar. Va **antes de 066**: las aristas no se construyen sobre un p-valor sin validar |
| MIAX-229 | Placebo de calibración del p-valor por fold: retardos lejanos (61–65 min) donde no debe haber lead-lag | 064 | Función que da la fracción de pares con p < 0,05 en el placebo (debe rondar el 5 %) y avisa si se pasa de un umbral explícito; la usa MIAX-137 en cada fold. Va **antes de 066** |
| MIAX-234 | [FIX] Contrato `B → C`, versión 2: el grafo guarda su **intervalo** y su **método**, y dos grafos del mismo fold no comparten fichero | 074 | Un grafo de correlación a 1 min y uno de PCMCI a 5 min del mismo fold se guardan los dos y se distinguen al cargarlos; un `lag` sin intervalo no se puede construir. Va **antes de 087 y 117** |
| MIAX-236 | Robustez del escalado por volatilidad ante saltos bruscos (ventana adaptativa o EWMA) | 064, 075 | El `xfail` estricto de `test_lead_lag_recovery.py` pasa a verde sin tocar su cota, o queda escrito por qué se acepta el límite; se mide si cambian las aristas de 2022T2 y 2022T4 |
| MIAX-237 | Explicar 2024T1: por qué sale con densidad 0,88, un 61-73 % de aristas compatibles con Epps y PEPE con el 25 % de la fuerza | 070, 072, 073 | Una causa medida (un evento, unas pocas monedas o un cambio de mercado) o la constancia de que no se encuentra, con lo probado |
| MIAX-246 | **[DECIDIDO: opción A, límite de 50 pb mes a mes]** Qué hacer con las monedas de precio a saltos dentro del factor de mercado: sacarlas del factor a partir de un salto (recomendado, medido solo con train), usar la mediana o no tocar nada | 237 | Opción elegida entre los tres con `docs/datos/2024t1.md` delante; si cambia el factor, aplicada en un solo sitio, con test de que el salto se mide sin datos de test, y repetidos los estudios que cambien. Va **antes de 087** |
| MIAX-199 | [APARCADO, ver Épica 14] [EXPLORATORIO] Lead-lag entre series asíncronas solo en ventanas de solape (Hayashi-Yoshida + FDR) | 069, 065, 210 | Lead-lag cripto ↔ serie externa sin sesgo por huecos, con p-valores corregidos y figura |

---

## Épica 5 — Descubrimiento causal

**Release objetivo:** `v0.6.0` · **Área:** B

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-077 | Integrar `tigramite` y congelar su versión | 005 | Se importa y corre un ejemplo mínimo |
| MIAX-078 | Adaptador del panel al formato de `tigramite` | 077, 052 | Los residuos entran sin transformación manual |
| MIAX-079 | PCMCI con `ParCorr` y `tau_max` configurable | 078 | Devuelve matrices de valor y de p-valores |
| MIAX-080 | Corrección FDR sobre la matriz de p-valores | 079 | Se obtiene la matriz de q-valores |
| MIAX-081 | Extracción de enlaces significativos con su retardo | 080 | Lista de aristas causales |
| MIAX-082 | Reducir coste remuestreando a 5 minutos | 042, 079 | El tiempo de ejecución baja a algo viable |
| MIAX-083 | Reducir coste restringiendo al subgrafo candidato de la línea base | 066, 079 | PCMCI solo evalúa pares plausibles |
| MIAX-084 | Banco de tiempos de PCMCI por tamaño de universo | 082, 083 | Tabla que dice qué cabe en el calendario |
| MIAX-085 | Comparar PCMCI frente a correlación cruzada | 066, 081 | Cuántas aristas sobreviven y cuáles caen |
| MIAX-086 | Cuantificar las aristas indirectas eliminadas | 085 | Número concreto para la memoria |
| MIAX-087 | Grafo causal recalculado por fold | 081, 234, 235, 246 | Un grafo por fold, nunca uno global |
| MIAX-088 | Tests con series sintéticas de causalidad conocida | 079 | Recupera la estructura inyectada |
| MIAX-089 | Figura: grafo causal frente a grafo de correlación | 085 | Figura en `reports/figures/` |
| MIAX-090 | Notebook de descubrimiento causal para la memoria | 086 | Narrativa reproducible |
| MIAX-235 | Calibrar la poda para los grafos que usará el modelo: estimados con 12 meses de train y también con PCMCI | 068, 082 | Suelo y máximo de entrantes elegidos con 2022 y una regla fijada antes, para cada método. Los de D-58 salen de grafos de un trimestre y con correlación simple. Va **antes de 087** |

---

## Épica 6 — Estabilidad del grafo

**Release objetivo:** `v0.7.0` · **Área:** B · **Riesgo cubierto:** no estacionariedad

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-091 | Estimar el grafo por ventana deslizante | 067 | Una secuencia de grafos en el tiempo. Hay una implementación con tests en el PR #98, cerrado sin mergear: se parte de ahí o se dice por qué no |
| MIAX-092 | Medir similitud entre matrices de adyacencia consecutivas | 091 | Serie temporal de similitud |
| MIAX-093 | Persistencia de aristas: cuántas sobreviven entre ventanas | 091 | Distribución de vida útil de las aristas |
| MIAX-094 | Detectar cambios de régimen en la estructura del grafo | 092 | Fechas marcadas de ruptura. Cerrado como no concluyente (2026-12-29): con estos grafos no se pueden fechar |
| MIAX-095 | Estabilidad segmentada por categoría de activo | 091, 027 | ¿Las L1 son más estables que las memecoins? |
| MIAX-096 | Comparar grafo en periodos de estrés frente a calma | 094 | Dos grafos contrastados |
| MIAX-097 | Métrica agregada de estabilidad para la memoria | 092, 093 | Un número defendible ante el tribunal |
| MIAX-098 | Tests de las métricas de estabilidad | 092 | Casos sintéticos estable e inestable |
| MIAX-099 | Figura: evolución temporal del grafo | 092, 094 | Figura en `reports/figures/` |
| MIAX-100 | Notebook de estabilidad | 097 | Narrativa reproducible |

---

## Épica 7 — Baselines predictivos

**Release objetivo:** `v0.8.0` · **Área:** C

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-101 | Definir la tarea: objetivo, horizonte, unidad de predicción y **formato de la tabla de predicciones** | 044 | Queda escrito qué se predice (D-38), a qué frecuencia corre el modelo, qué grafo recibe (1 o 5 min) y qué columnas tiene una predicción. Con eso 109 y 143 pueden avanzar a la vez |
| MIAX-102 | Soportar horizontes múltiples: 1m, 5m, 15m y 60m | 042, 101 | El mismo código sirve para los cuatro |
| MIAX-103 | Baseline martingala: predicción constante cero | 101 | Referencia mínima disponible |
| MIAX-104 | Baseline AR(p) por activo | 101 | Un modelo por activo, entrenado |
| MIAX-105 | Selección de `p` por criterio de información | 104 | `p` elegido con datos, no a ojo |
| MIAX-106 | Baseline VAR multivariante | 101 | Captura dependencias lineales sin grafo |
| MIAX-107 | Control de dimensionalidad del VAR | 106 | No explota con 50 activos |
| MIAX-108 | **Baseline LSTM por activo, sin grafo** — el juez real | 101 | Red equivalente al GNN pero sin estructura |
| MIAX-109 | Dataset y cargador temporal comunes a todos los modelos | 101 | Ningún modelo define su propio split |
| MIAX-110 | Bucle de entrenamiento común | 109 | Todos los modelos se entrenan igual |
| MIAX-111 | Parada temprana sobre validación temporal | 110, 131 | No se entrena sobre el futuro |
| MIAX-112 | Registro de experimentos: parámetros, semilla y métricas | 110 | Cada ejecución queda trazada |
| MIAX-113 | Tests de los baselines | 103, 104, 106, 108 | Cada uno predice algo razonable en sintético |
| MIAX-114 | Tabla comparativa de baselines | 112, 139, 140 | Tabla para la memoria |

---

## Épica 8 — GNN temporal

**Release objetivo:** `v0.9.0` · **Área:** C

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-115 | Congelar versiones de PyTorch y PyTorch Geometric Temporal | 005 | Entorno reproducible que importa sin errores |
| MIAX-116 | Plan B: implementar GConvGRU propio si la librería rompe | 115 | Existe alternativa si el ecosistema falla |
| MIAX-117 | Convertir adyacencia a `edge_index` y `edge_weight` | 074, 234 | El grafo entra en el modelo |
| MIAX-118 | Dataset de grafo temporal por ventana | 109, 117 | Lotes con nodos, features y aristas |
| MIAX-119 | Modelo A3TGCN base | 115, 118 | Entrena sin errores y baja la pérdida |
| MIAX-120 | Cabeza de regresión, una predicción por nodo | 119 | Salida con la forma esperada |
| MIAX-121 | Bucle de entrenamiento del GNN | 110, 120 | Reutiliza el bucle común |
| MIAX-122 | Regularización: L2, dropout y modelo pequeño primero | 121 | Se combate el sobreajuste desde el diseño |
| MIAX-123 | Búsqueda de hiperparámetros acotada y documentada | 122 | Rejilla pequeña, sin sobreajustar el test |
| MIAX-124 | Grafo estático frente a grafo recalculado por fold | 121, 137 | Comparativa con datos |
| MIAX-125 | **Ablación: grafo vacío** (sin aristas) | 121 | Aísla la aportación de las aristas |
| MIAX-126 | **Ablación: aristas aleatorias** | 121 | Descarta que cualquier grafo sirva |
| MIAX-127 | Ablación de features por nodo | 121 | Se sabe qué feature aporta |
| MIAX-128 | Determinismo: misma semilla, mismo resultado | 010, 121 | Dos ejecuciones idénticas |
| MIAX-129 | Tests del GNN | 119, 120 | Formas, gradientes y determinismo |
| MIAX-130 | Curvas de entrenamiento para la memoria | 121 | Figura en `reports/figures/` |

---

## Épica 9 — Validación sin fuga de datos

**Release objetivo:** `v0.10.0` · **Área:** C · **Riesgo cubierto:** fuga de datos

**Diseño acordado (D-37 y D-38, ver ESTADO):** *walk-forward* trimestral, se prueba en cada trimestre de 2023T1 a 2025T4 entrenando con los 12 meses anteriores y con las monedas del trimestre de prueba; 2026 queda reservado como comprobación final (MIAX-218). Se predice el residuo, no el retorno crudo.

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-131 | Walk-forward básico por bloques temporales | 109 | Genera los 12 pares train/test de D-37 en orden, reutilizando `fold_windows` y `load_fold` |
| MIAX-132 | Purga: eliminar del train la franja contigua al test | 131 | Ningún objetivo del train usa precios del test: la franja que se quita es al menos el horizonte más largo (60 min) |
| MIAX-133 | Embargo: comprobar qué añade a la purga cuando el train es siempre anterior al test | 132 | La autocorrelación no cruza el corte, y queda escrito si hace falta embargo o basta la purga |
| MIAX-134 | [OPCIONAL] Validación combinatoria purgada (CPCV), solo como contraste de robustez | 133, 140 | El IC se reporta aparte del resultado principal. Entrena con datos posteriores al test, así que no encaja con D-37 ni con la garantía de D-66: nada depende de este ticket |
| MIAX-135 | Ajustar escalados y normalizaciones **solo** en train | 133 | Ninguna estadística ve el test |
| MIAX-136 | Ejecutar la residualización dentro de cada fold (incluye la función única `fit` en train → residuos de test, que iba a ser de 052) | 051, 133 | El factor se estima por fold |
| MIAX-137 | Construir el grafo dentro de cada fold | 087, 133 | El grafo se estima por fold |
| MIAX-138 | **Test antifuga:** inyectar futuro y verificar que se detecta | 135–137 | El test falla si alguien introduce fuga |
| MIAX-139 | Métricas MAE y RMSE | 133 | Comparables entre modelos |
| MIAX-140 | Information Coefficient (Spearman previsto vs realizado) | 133 | Métrica de sección cruzada |
| MIAX-141 | Diebold-Mariano con errores agrupados por activo | 139 | Significatividad sin inflar por panel |
| MIAX-142 | Tests de la validación | 132, 133 | Purga y embargo comprobados en sintético |
| MIAX-218 | Reserva final: evaluar una sola vez en 2026, con todo lo demás ya cerrado | 138, 156 | 2026 no se ha usado para decidir nada; el resultado se reporta salga lo que salga |

---

## Épica 10 — Test económico

**Release objetivo:** `v0.11.0` · **Área:** C · **Riesgo cubierto:** explotabilidad

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-143 | Convertir predicciones en pesos de cartera | 101 | Señal → pesos, documentado. Se construye y se prueba con predicciones sintéticas del formato de 101, sin esperar a los modelos |
| MIAX-144 | Cartera long-short dólar-neutral | 143 | Exposición neta cercana a cero |
| MIAX-145 | Normalización de exposición bruta | 144 | Apalancamiento controlado |
| MIAX-146 | Desplazar la posición un periodo y verificar que no mira al futuro | 145 | Test que falla sin el desplazamiento |
| MIAX-147 | Cálculo de rotación de cartera | 146 | Serie temporal de turnover |
| MIAX-148 | Modelo de comisiones con la tarifa de referencia documentada | 147 | Coste por operación explícito |
| MIAX-149 | Modelo de slippage | 147 | Coste de impacto estimado |
| MIAX-150 | Banda de no-negociación: operar solo si el cambio supera un umbral | 147 | La rotación baja de forma medible |
| MIAX-151 | PnL bruto y neto | 148, 149 | Dos series comparables, calculadas con **retornos reales** y no con residuos: se predice el residuo (D-38) pero se opera el precio, así que se incluye la cobertura del mercado y su coste |
| MIAX-152 | Sharpe anualizado por horizonte | 102, 151 | Una cifra por horizonte |
| MIAX-153 | Sensibilidad al coste: barrido de puntos básicos | 151 | Curva Sharpe frente a coste |
| MIAX-154 | Sensibilidad al horizonte de rebalanceo | 152, 150 | Se ve dónde muere la señal |
| MIAX-155 | Drawdown máximo y métricas de riesgo | 151 | Tabla de riesgo |
| MIAX-156 | Comparativa económica del GNN frente a todos los baselines | 114, 123, 152 | Tabla final del TFM |
| MIAX-157 | Tests del backtest, con foco en look-ahead | 146 | Cualquier look-ahead hace fallar un test |
| MIAX-158 | Figura: curva de PnL neta por modelo | 151 | Figura en `reports/figures/` |

---

## Épica 11 — Dashboard

**Release objetivo:** `v0.12.0` · **Área:** todos · **Skill:** `frontend-design` · **Diseño:** [docs/diseno/ui.md](../diseno/ui.md)

Son dos partes en una misma web: **la historia**, nueve escenas que avanzan con el scroll y se proyectan en la defensa, y **el laboratorio**, las vistas para explorar los resultados. El aspecto, el movimiento y lo que debe cumplir cada ticket están en el documento de diseño: **se lee antes de empezar cualquiera de estos**.

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-159 | Decidir la tecnología con una prueba real: una escena con el grafo 3D y otra con vídeo ligado al scroll | 015 | Decisión en `ESTADO.md` con los fotogramas por segundo medidos en el portátil de la defensa |
| MIAX-160 | Esqueleto: historia, laboratorio y navegación, con la selección guardada en la dirección | 159 | Arranca en local y **sin internet**, y se navega con teclado |
| MIAX-161 | Sistema de diseño en código: los tokens de Figma como variables y los componentes básicos con sus estados | 160, 238 | Una página de componentes igual que en Figma; un test falla si aparece un color fuera de los tokens |
| MIAX-162 | Laboratorio · Datos: mapa de tiempo por moneda, con los trimestres del universo y la causa de cada hueco | 030, 161, 239 | Se responde en segundos qué monedas había en un trimestre y a cuáles les faltan datos |
| MIAX-163 | Laboratorio · Grafo 3D: pulsar una moneda ilumina a quién adelanta (cian) y a quién sigue (ámbar), con pulsos que viajan en ese sentido; buscador, filtros y vista plana | 161, 232, 239 | Se explora entero con ratón y teclado, y las cifras coinciden con las tablas de 073 |
| MIAX-164 | Laboratorio · Tiempo en el grafo: al recorrer los 12 trimestres las monedas no se mueven, y las aristas nacen y se apagan | 163 | Se ve qué cambia entre dos trimestres sin leer un número |
| MIAX-165 | Laboratorio · Estabilidad: similitud entre grafos consecutivos con los cambios de régimen marcados | 099, 161 | Del cambio más brusco a sus dos grafos en dos clics |
| MIAX-166 | Laboratorio · Modelos: gráfico de puntos con intervalo y la LSTM sin grafo como línea de referencia | 114, 123, 141, 161 | De un vistazo se sabe si el grafo gana a la red sin grafo y si la diferencia es significativa |
| MIAX-167 | Laboratorio · Costes: la curva de ganancias responde a la comisión, el horizonte y la banda de no negociación | 153, 158, 161 | Responde en menos de 100 ms y marca el punto donde deja de ganar, que coincide con la tabla de 153 |
| MIAX-168 | Estados de carga, vacío y error en todas las vistas | 162–167 | Cada uno dice qué pasa y qué hacer; ninguna vista se queda en blanco |
| MIAX-169 | Tamaños de pantalla: proyector (1920 y 1280), portátil y móvil | 168, 244 | Usable en todos; en móvil la historia se lee sin escenas fijadas |
| MIAX-170 | Accesibilidad: teclado, foco, contraste, movimiento reducido y texto alternativo de escenas y gráficos | 169 | Auditoría automática en verde y recorrido completo solo con teclado |
| MIAX-171 | Tests de la interfaz: lectura de datos, progreso de las escenas y comparación de capturas | 168 | Un cambio visual sin querer hace fallar un test |
| MIAX-172 | Documentar cómo se instala, se exportan los datos y se levanta | 171 | Un comando en el README |
| MIAX-232 | Visor 3D interactivo del grafo de lead-lag de un trimestre, en `visualizacion/`: al pulsar una moneda se iluminan a quién adelanta y a quién sigue | 068 | `python -m miax.viz graph-3d --test 2025-01-01` genera desde la caché local un HTML que se abre con doble clic; la plantilla se versiona y las salidas no; documentado en CLAUDE.md. Base para 163 |
| MIAX-238 | **Dirección visual en Figma**: tokens, componentes y cinco pantallas acabadas (portada, espejismo a 0, 50 y 100 % y vista de grafo), con prototipo de la primera transición | — | Los tres la aprueban y el enlace está en el documento de diseño. Va **antes de escribir interfaz** |
| MIAX-239 | Exportar los resultados para la web: grafos de los 12 trimestres, métricas, cobertura y posición fija de cada moneda, en JSON con manifiesto | 072, 073, 232 | Un comando lo genera, un test valida el formato y ocupa menos de 5 MB. La web no calcula nada: solo lee esto |
| MIAX-240 | Motor de scroll: escenas fijadas con progreso de 0 a 1, reversibles, encadenadas y con teclado | 160, 161 | Tres escenas de prueba van y vuelven sin saltos a 60 fps y respetan el movimiento reducido |
| MIAX-241 | Tres piezas de vídeo hechas por código que avanzan con el scroll: del ruido a la red, el giro de la cinta y la cadena | 238, 240 | Avanzan y retroceden sin tirones, hasta 6 MB cada una y con imagen fija de respaldo |
| MIAX-242 | Historia · Escenas 0 a 2: portada con el grafo 3D, un minuto de ventaja y el espejismo del mercado | 163, 240, 241 | Alguien ajeno al proyecto explica con sus palabras qué es adelantar y por qué se quita el mercado |
| MIAX-243 | Historia · Escenas 3 a 5: ¿y si es casualidad?, el liderazgo rota, y causa o cadena | 086, 164, 242 | Esa persona explica cómo se descarta una coincidencia |
| MIAX-244 | Historia · Escenas 6 a 8: la red con grafo frente a la red sin grafo, dónde muere la señal y el cierre | 166, 167, 243 | Coincide con la memoria y no queda ninguna cifra de ejemplo |
| MIAX-245 | Ensayo técnico en el portátil y el proyector de la defensa, sin internet y con un plan B grabado | 170, 244 | Dos recorridos completos seguidos sin fallos |

---

## Épica 12 — Reproducibilidad

**Release objetivo:** `v0.13.0` · **Área:** A · **Riesgo cubierto:** irreproducibilidad

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-173 | Congelar todas las versiones exactas del entorno | 005, 115 | `pip freeze` versionado y comprobado |
| MIAX-174 | Semilla global aplicada en todo el pipeline | 010, 128 | Una ejecución completa es determinista |
| MIAX-175 | Manifiesto de datos: rango, hash y recuento por símbolo | 029 | Se puede verificar que los datos son los mismos |
| MIAX-176 | Script de reproducción de principio a fin | 174, 175 | Un comando reproduce todos los resultados |
| MIAX-177 | Tareas automatizadas para los comandos habituales | 176 | `make test`, `make data`, `make report` |
| MIAX-178 | CI ejecutando la suite completa en cada PR · **ya lo hace el CI de 013** | 013, 142 | Comprobado y cerrado |
| MIAX-179 | CI ejecutando el lint · **ya lo hace el CI de 013** | 007, 013 | Comprobado y cerrado |
| MIAX-180 | Documentar cómo reproducir el TFM desde cero | 176 | Alguien de fuera lo consigue siguiendo el README |
| MIAX-181 | Revisión final de fugas de datos en todo el repositorio | 138, 157 | Auditoría escrita, punto por punto |
| MIAX-182 | Auditoría final de reproducibilidad | 180, 181 | Dos ejecuciones independientes coinciden |

---

## Épica 13 — Memoria y defensa

**Release objetivo:** `v1.0.0` · **Área:** todos

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-183 | Índice de la memoria y reparto de capítulos | 015 | Cada capítulo tiene dueño |
| MIAX-184 | Capítulo: introducción y contexto | 183 | Borrador revisado por los tres |
| MIAX-185 | Capítulo: estado del arte | 183 | Con referencias cerradas |
| MIAX-186 | Capítulo: datos y universo | 031, 046 | Incluye el sesgo de supervivencia |
| MIAX-187 | Capítulo: metodología | 060, 076, 090 | Incluye las decisiones de diseño y su porqué |
| MIAX-188 | Capítulo: resultados estadísticos | 114, 123, 125, 126, 141 | Con test de significatividad |
| MIAX-189 | Capítulo: resultados económicos | 156 | Con sensibilidad a coste y horizonte |
| MIAX-190 | Capítulo: estabilidad y análisis de régimen | 097 | La inestabilidad se presenta como resultado. Incluye que no se pueden fechar rupturas (texto en `docs/datos/estabilidad-grafo.md` §4.4) |
| MIAX-191 | Capítulo: limitaciones y amenazas a la validez | 181 | Honesto y explícito. Incluye que la prueba de rupturas no vería ni una grande (`docs/datos/estabilidad-grafo.md` §4.4) |
| MIAX-192 | Capítulo: conclusiones | 188–191 | Responde la pregunta del §3 del README |
| MIAX-193 | Bibliografía completa y formateada | 185 | Sin referencias huérfanas |
| MIAX-194 | Figuras y tablas finales unificadas de estilo | 158, 099 | Mismo estilo en todas |
| MIAX-195 | Revisión cruzada entre los tres integrantes | 192, 193, 194 | Cada uno ha leído el capítulo de los otros |
| MIAX-196 | Presentación de defensa y ensayo con preguntas previsibles | 195 | Ensayo cronometrado hecho |
| MIAX-200 | [APARCADO, ver Épica 14] [EXPLORATORIO] Experimento y sección de extensiones de la memoria: lead-lag cripto frente a no cripto | 199, 076 | Figura y párrafo de extensión, con las limitaciones declaradas y separado del resultado central |

---

## Épica 14 — Extensiones y valor añadido

**Release objetivo:** `v0.14.0` (antes de cerrar la memoria) · **Área:** todos · **Sustituye a la línea exploratoria de Polymarket**

El tutor pidió probar el método con variables que no sean cripto. Polymarket está bloqueado en España desde mayo de 2026, así que la idea se cubre con datos que ya da Binance, con el mismo formato y sin huecos de horario. Ninguna de estas extensiones toca el resultado central: van aparte en la memoria. El modo señal y el *paper trading* (MIAX-207 y 208) siguen condicionados a un resultado A o B. Crisis frente a calma ya es MIAX-096.

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-219 | Descargar los activos externos al contado: oro tokenizado (`PAXGUSDT`, `XAUTUSDT`) y euro (`EURUSDT`), fuera del universo | 211 | Sus velas de 1m están en la caché con su cobertura medida |
| MIAX-220 | Panel con nodos externos: entran como columnas aparte, no cuentan para el factor ni para el universo | 219, 044 | El panel de un trimestre lleva las criptos y los externos sin mezclarlos |
| MIAX-221 | Lead-lag entre criptos y externos (oro, euro y, si hay datos, plata), con FDR | 220, 066 | Tabla y figura: quién adelanta a quién, con p-valores corregidos |
| MIAX-222 | Ingesta de velas de futuros perpetuos de Binance (API pública `fapi`), incluida la plata (`XAGUSDT`) y el oro (`XAUUSDT`) | 021 | Los perpetuos se descargan y cachean como el contado, en carpeta aparte |
| MIAX-223 | Contado frente a futuro: base y lead-lag entre el perpetuo y el contado de cada moneda | 222, 061 | Se sabe quién descubre antes el precio y cuándo se separan |
| MIAX-224 | Calendario de anuncios macro de EE. UU. (IPC, tipos de la Fed, empleo), versionado en `configs/` con su fuente | — | Fichero con fecha y hora UTC de cada anuncio |
| MIAX-225 | Estudio de eventos: lead-lag y correlación alrededor de los anuncios macro | 224, 066 | Se compara la ventana del anuncio con minutos normales |
| MIAX-226 | Sección de extensiones de la memoria | 221, 223, 225 | Figuras y texto, con las limitaciones declaradas y separadas del resultado central |

---

## Fuera de épica

Mejoras de proceso, de código y extensiones. Hasta MIAX-233 solo estaban en Trello.

| ID | Tarea | Dep. | Hecho cuando |
|---|---|---|---|
| MIAX-201 | Mover a *Done* la tarjeta al mergear el PR, con una GitHub Action (la clave de Trello va como *secret*) | 013 | Mergear un PR `MIAX-XXX` mueve su tarjeta sin que nadie lo haga a mano |
| MIAX-202 | Test que vigile la numeración de decisiones en ESTADO | 008 | Dos decisiones con el mismo número hacen fallar el CI, y una `D-??` en `develop` avisa |
| MIAX-203 | `check_setup`: skills de la app de escritorio, Python 3.12 y dependencias instaladas iguales a `requirements.txt` | 004 | Sin falsos avisos de skills; detecta otro Python y que falten `torch` o `tigramite` |
| MIAX-204 | Unificar la resolución de rutas en `utils/paths.py` | 009, 011 | Una sola función en lugar de una en `config.py` y otra en `io.py` |
| MIAX-205 | `load_config`: validar listas, diccionarios y opcionales | 009 | Un campo `list[str]` del YAML se valida en lugar de rechazarse |
| MIAX-206 | Versionar las skills obligatorias en `.claude/skills`, si su licencia lo permite | 004 | Nadie instala skills a mano para trabajar en el repo |
| MIAX-207 | [EXTENSIÓN] Modo señal en vivo, solo si el resultado es A o B | 156, 176 | Un comando devuelve la propuesta long-short del siguiente horizonte |
| MIAX-208 | [EXTENSIÓN] *Paper trading* del modo señal | 207 | Informe de lo que habría hecho durante semanas frente a lo que predijo el backtest |
| MIAX-233 | Repaso de la planificación y diseño de la web | — | Dependencias corregidas, tickets que faltaban creados y Épica 11 reescrita con su documento de diseño |

---

## Cómo añadir un ticket

Si aparece trabajo nuevo, **no reutilices un número**. Se añade al final de su épica con el siguiente número libre y se anota su dependencia. El orden numérico es el orden histórico en que se decidió hacer algo, no una prioridad rígida.
