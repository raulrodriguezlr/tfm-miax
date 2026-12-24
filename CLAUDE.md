# CLAUDE.md — Reglas del proyecto

Este fichero lo carga Claude Code automáticamente al abrir el repositorio. **No hay que pedir que se lea.** Aplica a los tres integrantes del equipo y a cualquier agente que trabaje aquí.

Si trabajas con otra herramienta (Codex, Cursor, Gemini CLI), lee [AGENTS.md](AGENTS.md) — apunta a este mismo documento.

---

## 0. Qué es este proyecto

TFM sobre relaciones de *lead-lag* entre criptoactivos. Contexto completo en [README.md](README.md). Léelo antes de tocar código.

**Vamos a estar meses con esto.** No tiene que funcionar el primer día.

> ⚠️ **Aviso vigente (2026-12-08): la caché de velas puede estar incompleta y cada uno tiene una distinta.** Antes de calcular o comparar resultados, lee §11.

---

## 1. Regla número uno

> **Una IA no hace el proyecto. Una IA hace *una tarea*.**

Si a un agente se le da una tarea acotada, la coge, la hace y se acaba ahí. No continúa con la siguiente. No inventa alcance.

**Refactorizar sí, a lo loco no.** El código está vivo y avanza: si para hacer bien el ticket hace falta tocar código de un ticket ya cerrado, se refactoriza en lugar de meter una chapuza o duplicar código (ver §6.5). Lo que no se hace es convertir un ticket en mil líneas cambiadas porque "ya que estaba".

**Prohibido:**
- Pedir "implementa el pipeline entero".
- Aceptar un PR que toca más de un ticket. Un refactor que el ticket necesita, contado en el PR, no cuenta como otro ticket.
- Dejar que un agente decida qué hacer después.

**Obligatorio:**
- Un ticket = una rama = un PR.
- El humano decide qué ticket entra. Siempre.

---

## 2. Flujo de trabajo obligatorio

Cada ticket recorre este camino. Sin atajos.

```
   Backlog  →  Sprint actual  →  In Progress  →  Review  →  Done
```

### 2.1. Fases

| Fase | Quién | Qué pasa |
|---|---|---|
| **1. Plan** | **Opus**, con el humano | Se lee el ticket, se acota, se decide el diseño. Sale un plan escrito. |
| **2. Código** | Subagente `miax-coder` (Sonnet) | Implementa el plan. Nada más que el plan. |
| **3. Auditoría** | Subagente `miax-auditor` (Sonnet) | Revisa el código contra el plan y contra estas reglas. Solo señala; no toca nada. |
| **4. Corrección** | Subagente `miax-fixer` (Sonnet) | Aplica los hallazgos del auditor. Solo esos. |
| **5. Test** | Subagente `miax-tester` (Sonnet) | Escribe y ejecuta los tests. Reporta lo que falla tal cual. |
| **6. PR** | El humano | Abre el PR, lo mueve a Review, pide revisión a un compañero. |

**El plan se hace en Opus. La ejecución va en Sonnet.** Planificar es donde se decide bien o mal; ejecutar es mecánico.

### 2.2. Cómo se lanza

```
1. Lee el ticket MIAX-XXX en docs/project/BACKLOG.md
2. Pide un plan (modo plan, Opus)
3. Apruebas el plan
4. Lanzas la cadena de subagentes: coder → auditor → fixer → tester
5. Revisas el diff tú mismo
6. Abres el PR
```

Los cuatro subagentes están definidos en `.claude/agents/`. Se invocan por nombre.

---

## 3. Skills obligatorias

| Trabajo | Skill |
|---|---|
| Cualquier código Python (pipeline, modelos, tests) | `senior-engineer` |
| Cualquier cosa del dashboard (`app/`) | `frontend-design`, y antes se lee [docs/diseno/ui.md](docs/diseno/ui.md) |
| Visores interactivos (`visualizacion/`, §12) | `frontend-design` (y `senior-engineer` para su parte en `src/`) |

Si no están instaladas, el arranque de sesión te avisa (ver §9). No empieces a programar sin ellas: el objetivo es que el código de los tres se parezca.

---

## 4. Git

### 4.1. Modelo de ramas

Tres niveles. Nada se salta un nivel.

```
   feature/MIAX-XXX  ──merge──►  develop  ──merge──►  main
                                    │                   │
                                 SNAPSHOT            RELEASE
```

| Rama | Qué es | Quién escribe |
|---|---|---|
| `main` | Solo releases. Estado presentable en cualquier momento. | Nadie directamente. Solo merges desde `develop`. |
| `develop` | Integración. Aquí viven los tickets ya revisados. | Nadie directamente. Solo merges desde `feature/*`. |
| `feature/MIAX-XXX` | Un ticket. Nace de `develop` y vuelve a `develop`. | Tú. |

**Nunca se hace push directo a `main` ni a `develop`.** Siempre vía PR.

Una rama por ticket. El nombre **es** el ticket, sin descripción — el ticket ya la tiene:

```
feature/MIAX-018
feature/MIAX-087
fix/MIAX-092          # arreglo sobre algo ya integrado
```

### 4.2. Snapshots y releases

| Evento | Qué se genera | Versión |
|---|---|---|
| Merge de `feature/*` → `develop` | **Snapshot** | `v0.5.0-snapshot.N` (N sube en cada merge) |
| Merge de `develop` → `main` | **Release** | `v0.5.0` con tag de git |

Numeración:

- **MINOR** (`0.4.0` → `0.5.0`): se cierra una épica completa.
- **PATCH** (`0.5.0` → `0.5.1`): arreglos sobre una release ya publicada.
- **`v1.0.0`**: la versión que se entrega al tribunal.

Toda release lleva tag:

```bash
git tag -a v0.5.0 -m "v0.5.0: grafo de lead-lag completo"
git push origin v0.5.0
```

### 4.3. Changelog

[CHANGELOG.md](CHANGELOG.md) se actualiza **siempre**, y dice qué hace cada versión, no qué commits tiene.

- En el PR a `develop`: añades tu línea bajo `## [Sin publicar]`.
- En el PR a `main`: `[Sin publicar]` se convierte en la versión con fecha, y se abre un `[Sin publicar]` vacío.

Una línea por cambio, en castellano, explicando **qué hace** — no el nombre del fichero:

```
- Descarga de klines con paginación y backoff ante 429 (MIAX-018)
```

No vale `- Cambios en ingest.py`.

### 4.4. Commits

Formato: `MIAX-XXX: qué hace, en imperativo`

```
MIAX-018: paginar la descarga de klines hacia delante
MIAX-092: medir similitud de adyacencia entre ventanas
```

Un commit debe poder explicarse en una línea. Si no puedes, son dos commits.

**Sin atribución a Claude:** los commits no llevan la línea `Co-Authored-By: Claude ...`. El trabajo es del equipo.

### 4.5. Pull requests

- Base del PR: **`develop`**, nunca `main`.
- Título: `MIAX-XXX: título del ticket`.
- El cuerpo dice: qué hace, cómo se ha comprobado, qué queda fuera, y si hay riesgo de fuga de datos.
- **Sin el pie "🤖 Generated with Claude Code"** en el cuerpo.
- Si el código habla con Binance o con datos reales, el cuerpo incluye el resultado de la **prueba de humo real** (§6.4).
- Si el PR incluye un refactor de código de otro ticket (§6.5), se dice explícitamente.
- **Lo revisa una persona del equipo, no un agente.** El auditor ya pasó antes; el PR es control humano.
- No se mergea con tests en rojo. El CI lo impide: la rama exige el check `Lint y tests`.

### 4.6. Antes de cada push

Tres cosas, siempre, sin excepción:

1. Actualizar [docs/project/ESTADO.md](docs/project/ESTADO.md) con lo que has hecho (§5).
2. Añadir tu línea al [CHANGELOG.md](CHANGELOG.md) bajo `[Sin publicar]`.
3. Pasar los tests y el lint: `pytest`, `ruff check .` y `ruff format --check .`.

### 4.7. Al mergear

Quien mergea cierra el ticket. Siempre, sin dejar nada colgando:

1. Mergear con **squash**: un commit por PR en `develop`. El repo ya está configurado para que el mensaje del squash reúna los mensajes de todos los commits de la rama, así que los commits de la rama tienen que estar bien escritos (§4.4). Si el mensaje sale pobre, se edita en el botón antes de confirmar.
   - Tras un squash, git no reconoce la rama como contenida en `develop`. Para borrarla, comprueba antes con `gh pr view <n>` que el PR está `MERGED`.
2. Mover la tarjeta a ✅ **Done** (§7.4).
3. Borrar la rama, en GitHub y en local.
4. Si hay una decisión `D-??` en ESTADO, ponerle su número en el siguiente PR que toque ESTADO (§5).

---

## 5. Bitácora compartida entre sesiones

Somos tres personas con tres Claudes distintos que no se ven entre sí. [docs/project/ESTADO.md](docs/project/ESTADO.md) es el único sitio donde se enteran de lo que hacen los demás.

**Si eres un agente trabajando en este repo:**

- **Lee `ESTADO.md` al empezar.** Antes de tocar nada. Te dice qué tickets están en curso, qué decisiones se han tomado y qué interfaces han cambiado.
- **Actualízalo antes de que tu humano haga push.** Tu entrada dice: qué ticket, qué has tocado, qué decisión no obvia has tomado, y qué queda pendiente.
- **No borres entradas de otros.** El fichero crece; ya se podará al cerrar cada épica.
- **Si hay conflicto de merge en `ESTADO.md`, se quedan las dos versiones.** Nunca se descarta la entrada de otro.
- **Decisiones nuevas como `D-??`.** En tu rama no pongas número: dos ramas en paralelo cogerían el mismo. El número definitivo es el siguiente libre en `develop` y se pone al integrar (§4.7). La regla completa está en ESTADO §2.

Sin esto, tres personas resuelven el mismo problema tres veces y de tres maneras distintas.

---

## 6. Código

### 6.1. Docstrings

**Una frase. Dos como mucho. Directas y al pie.**

```python
def residualize(returns: pd.DataFrame, factor: pd.Series) -> pd.DataFrame:
    """Elimina el factor comun de cada activo por OLS. Devuelve los residuos."""
```

No queremos esto:

```python
def residualize(returns, factor):
    """
    This function performs residualization of the returns.

    Parameters
    ----------
    returns : pd.DataFrame
        A DataFrame containing the returns...
    """
```

Nada de secciones `Parameters` / `Returns` / `Examples`. Los tipos van en la firma, no en el texto.

### 6.2. Reglas duras

- **Type hints en todas las funciones públicas.** Sin excepción.
- **Nada de rutas absolutas.** Todo relativo a la raíz del repo o desde `configs/`.
- **Nada de magia oculta**: si una función usa un umbral, va como parámetro con valor por defecto explícito.
- **Ninguna función mira al futuro.** Cualquier `shift`, ventana o split se comenta con una línea diciendo por qué no hay fuga.
- **Semillas fijas** en todo lo que tenga aleatoriedad.
- **Los datos no se commitean.** `data/` está ignorado salvo los `.gitkeep`.

### 6.3. Estructura

```
src/miax/
├── ingest/     # descarga y cacheo desde Binance
├── features/   # retornos, residualizacion, features por nodo
├── graph/      # lead-lag, PCMCI, estabilidad
├── models/     # GNN temporal y baselines
├── eval/       # purga/embargo, metricas, test economico
├── viz/        # figuras para la memoria
└── utils/      # io, config, semillas, logging

visualizacion/  # visores interactivos (HTML/JS); en git solo las plantillas (§12)
```

Los notebooks exploran. **La lógica vive en `src/`.** Si un notebook tiene una función que sirve para algo, se mueve a `src/` en el mismo PR.

### 6.4. Tests

- Todo lo de `src/` que no sea I/O puro lleva test.
- Los que tocan fugas de datos (purga, embargo, `shift`) llevan test **sí o sí**. Es el riesgo número uno del proyecto.
- `pytest` desde la raíz. Nada de tests que necesiten red.
- **Prueba de humo real antes del PR.** Los tests nunca tocan la red, pero el código que habla con Binance o con datos reales se prueba **una vez de verdad**, a mano y fuera de los tests (una llamada, unos pocos símbolos, una carpeta temporal). El resultado va en el cuerpo del PR. Los datos reales enseñan lo que un cliente falso no: así se descubrió que los pares deslistados conservan su histórico.

### 6.5. Refactorizar sin pasarse

- Si tu ticket necesita código que ya existe pero está mal ubicado o es privado de otro módulo, **se refactoriza** (se hace público, se mueve a su sitio) en lugar de duplicarlo. Duplicar es la chapuza que se paga después.
- Vale para código de **tickets ya cerrados**, sean de quien sean. **Nunca** se toca código de un ticket **en curso** de otro: mira *In Progress* en Trello, ESTADO §1 y las ramas remotas antes.
- **Comportamiento idéntico:** un refactor no cambia lo que hace el código, y los tests existentes pasan **sin tocarlos**. Si un test tiene que cambiar, eso ya no es un refactor y se discute.
- **Bugs pequeños de otros tickets** que te encuentres por el camino (una línea más su test): se arreglan en tu PR y se dicen. Si el arreglo es grande, va a ticket propio.
- El límite es el sentido común: si el refactor es más grande que el ticket, para y pregunta.

### 6.6. CLI y pipeline

- **La lógica vive en funciones de `src/`.** La CLI es una capa fina por encima: no tiene lógica propia.
- Cada paquete con CLI usa **subcomandos**: `python -m miax.<paquete> <comando>`, con un registro `{nombre: función}` en `__main__.py`. Una operación nueva es un subcomando más.
- **Códigos de salida:** `0` bien, `1` ha fallado algo del trabajo, `2` argumentos inválidos. Nunca un traceback por un error esperado.
- **Sin `print`** (D-11): todo va por el logger.
- **El pipeline completo llama a las funciones, no a la terminal.** Los subcomandos son para usar y depurar a mano.

---

## 7. Tablero (Trello)

**Tablero:** https://trello.com/b/PBzf0gtT/tfm-miax-lead-lag-cripto

Cada integrante conecta su cuenta de Trello a Claude (ajustes de conectores en claude.ai → Trello). Así su Claude lee el tablero, coge tickets y los mueve de columna sin que nadie copie nada a mano.

### 7.1. Listas

| Lista | Qué contiene |
|---|---|
| 📚 **Épicas (roadmap)** | Una tarjeta por épica. Contexto y riesgos. No se mueven. |
| 📥 **Backlog** | Tickets definidos, sin empezar. |
| 🎯 **Sprint actual** | Lo que el equipo se ha comprometido a hacer ahora. |
| 🔨 **In Progress** | Alguien está trabajando en ello ahora mismo. |
| 👀 **Review (PR abierto)** | PR abierto, esperando revisión humana. |
| ✅ **Done** | Mergeado en `develop`. |

### 7.2. Cómo se mueven las tarjetas

El *Backlog* tiene los tickets pendientes, ordenados por número. El orden que conviene seguir está en «Orden recomendado» de [BACKLOG.md](docs/project/BACKLOG.md). **Cada uno se sirve de ahí**: eliges el ticket más bajo disponible cuyas dependencias estén en *Done*, y lo arrastras a *Sprint actual*.

```
📥 Backlog  ──tú eliges──►  🎯 Sprint actual  ──►  🔨 In Progress  ──PR──►  👀 Review  ──merge──►  ✅ Done
```

- **Un ticket por persona en *In Progress*.** Si te bloqueas, lo devuelves a *Sprint actual* con una nota. No abres otro.
- De *In Progress* a *Review* se pasa **abriendo el PR**.
- De *Review* a *Done* se pasa cuando **otra persona** aprueba y se mergea.
- Las tarjetas de *Épicas* nunca se mueven: son el mapa, no trabajo.
- Cada tarjeta enlaza a su épica en la descripción, y lleva el prefijo `E0`–`E13` en el título. Buscando `E4` en Trello salen todos los tickets de esa épica.

### 7.3. Reglas del sprint

- El sprint se cierra y se repuebla **entre los tres**, no unilateralmente.
- No se traen del Backlog tickets con dependencias abiertas, por muy apetecibles que parezcan.
- Si un ticket se queda a medias al cerrar el sprint, se queda en *Sprint actual*; no vuelve al Backlog.

### 7.4. Qué hace el agente con Trello

El conector de Trello **no puede asignar miembros ni escribir comentarios**. La asignación se hace con **etiquetas**, que sí puede poner. Cada persona tiene la suya:

| Etiqueta | Persona |
|---|---|
| 🟢 `raul` | Raúl |
| 🔵 `piettro` | Piettro |
| 🟣 `alonso` | Alonso |

Si tienes el conector activo:

1. **Al empezar:** lee *Sprint actual*, comprueba dependencias y propone el ticket más bajo disponible.
2. **Al arrancar el ticket:** mueve la tarjeta a *In Progress* y le pone **tu etiqueta**. Para saber quién eres, lee tu perfil de Trello (`trelloReadMember` → `get_me`) y busca en el tablero la etiqueta con tu nombre (`trelloReadBoard` → `list_labels`). Si no la encuentra, para y avisa; no pone una al azar.
3. **Al abrir el PR:** mueve la tarjeta a *Review* y añade al final de la descripción una línea `**PR:** <url>`. Antes lee la descripción actual (`trelloReadCard`), porque `update` la sustituye entera y no se puede perder lo que ya había.
4. **Nunca mueve a *Done* por su cuenta.** Solo cuando su humano le dice que el PR está mergeado, y tras comprobarlo con `gh pr view`. Entonces hace el cierre completo de §4.7.

- **Una etiqueta de persona por tarjeta.** Si otro retoma un ticket, se quita la etiqueta anterior (`detach_label`) y se pone la suya.
- **La etiqueta se queda** al pasar a *Review* y *Done*: así queda registro de quién hizo qué.
- Si además quieres tu avatar en la tarjeta, arrástralo tú: es un clic y el agente no puede hacerlo.

### 7.5. Fuente de verdad

**El backlog canónico es [docs/project/BACKLOG.md](docs/project/BACKLOG.md)**, con todos los tickets, sus dependencias y su criterio de "hecho". Trello es la vista de estado, no el contenido.

Si los dos discrepan, manda el fichero del repo. Si un ticket cambia de alcance, se cambia en el markdown y luego en la tarjeta.

Reglas de proceso completas en [docs/project/WORKFLOW.md](docs/project/WORKFLOW.md).

---

## 8. Qué NO se hace

- No se mergea nada sin revisión humana.
- No se acepta un resultado bueno sin haber comprobado que no hay fuga de datos.
- No se cambia el alcance de un ticket a mitad. Se abre otro.
- No se instala una dependencia sin decirlo en el PR.
- No se optimiza nada antes de que funcione y esté medido.
- No se escribe en `main`.

---

## 9. Primera vez en el repo

Al abrir sesión se lanza `scripts/dev/check_setup.py`, que comprueba entorno y skills y dice qué falta. Si algo no está, lo arreglas antes de empezar.

Manualmente:

```bash
python scripts/dev/check_setup.py
```

### 9.1. GitHub CLI para abrir PR

Los PR se abren con `gh`, la CLI de GitHub. La usan tu Claude y el botón **Crear PR** de la app. Se configura una vez por máquina, y además tienes que ser colaborador del repo (pídeselo a Raúl).

1. Instálala:

   ```bash
   winget install --id GitHub.cli
   ```

   En macOS: `brew install gh`. En Linux: https://github.com/cli/cli#installation

2. **Cierra Claude del todo**, también desde el icono de la bandeja del sistema, y vuelve a abrirlo. La app lee el `PATH` al arrancar: si no la reinicias, sigue diciendo "GitHub CLI no disponible".

3. Inicia sesión desde una terminal nueva. Elige GitHub.com, HTTPS y *Login with a web browser*, y confirma el código en el navegador:

   ```bash
   gh auth login
   ```

4. Compruébalo. Tiene que decir `Logged in to github.com`:

   ```bash
   gh auth status
   ```

El login se hace siempre en el navegador. **Nunca pegues un token en el chat.**

---

## 10. Idioma

- **Código, nombres de variables, funciones y ramas:** inglés.
- **Commits, docstrings, comentarios, documentación, tickets y PRs:** castellano.

El tribunal lee castellano y el equipo también. Lo único en inglés es lo que se lee dentro del código.

---

## 11. Incidencia: caché de velas incompleta (2026-12-08, MIAX-230)

**Qué ha pasado.** `load_fold` descarta de un fold toda moneda con menos del 50 % de datos válidos en sus 12 meses de train (D-37). En varias cachés locales faltan justo esos 12 meses para monedas que ya cotizaban, así que se descartan **sin ningún aviso**. En la caché de Raúl, de las 40 monedas del universo de 2025T1 quedaban 24; en la de Alonso, 33. En los 12 folds de D-37 son **al menos 69 monedas-fold** perdidas por falta de descarga, no por falta de historia.

**Por qué (dos causas):**

1. **Hueco entre D-27 y D-37 (48 de los 69 casos).** `python -m miax.ingest sync` baja cada moneda desde su primer periodo en el universo menos un calentamiento de **7 días** (D-27, octubre). Después, D-37 (noviembre) fijó que cada fold entrena con los **12 meses anteriores**, y nadie revisó el calentamiento. Una moneda que cotiza desde hace años pero entra tarde en el universo (HBAR cotiza desde 2019 y entra en 2025T1) no tiene su año de train en la caché. Le pasa a **cualquiera** que haya seguido el procedimiento oficial.
2. **Caché antigua del Drive (21 casos).** En la carpeta compartida del Drive hay **dos zips de la caché**:
   - el del **13 de octubre**, obsoleto, hecho con el universo anual: **101 monedas**;
   - `klines_1m_2026-10-24.zip`, hecho tras pasar al universo trimestral: **146 monedas**.

   El 24 de octubre quedó apuntado en ESTADO que Raúl y Piettro debían actualizar su caché, y no se hizo. La de Raúl tenía exactamente las 101 del universo anual: faltan monedas enteras (OM) y otras empiezan tarde (SUI entra en 2023T4 y en esa caché empezaba en enero de 2025; HBAR solo tenía 2025). **Con qué zip trabaja cada uno decide qué monedas ve.**

**Quién lo detectó.** Alonso lo dejó escrito el 2026-12-07 en su entrada de MIAX-067 en ESTADO: D-54 no es reproducible entre máquinas (33 monedas en su caché frente a 24 en la de Raúl), y hay que elegir entre el zip y que `sync` baje los 12 meses de train. Su misma entrada confirma la causa 1: con las 146 monedas, HBAR y RENDER le salen con un 2 % de datos válidos en train.

**Quién puede tenerlo mal:**

- **Raúl:** las dos causas. Se ha resincronizado el 2026-12-08 con `--warmup-days 366` y se completa con 373.
- **Piettro:** casi seguro las dos, con el zip antiguo. Su humo de MIAX-065 usa 24 monedas en 2025T1, igual que la caché de Raúl.
- **Alonso:** solo la causa 1. Tiene las 146 monedas (zip nuevo o `sync`), pero con 7 días de calentamiento.
- **El zip del 24 de octubre del Drive** también tiene la causa 1. Tras la 230 hay que regenerarlo desde una caché resincronizada, o retirarlo. El del 13 de octubre se borra.

**A qué afecta y a qué no.**

- **El código está bien.** Ninguna función calcula mal. El fallo está en los **datos de entrada** (qué monedas llegan a cada fold) y en un valor por defecto (`--warmup-days`). No hay que reescribir nada de lo hecho, salvo lo que cambia la 230.
- **Afecta a todo estudio que pase por `load_fold`**, es decir, a todo lo que construye folds de D-37:

  | Ticket | Qué afecta | Decisión que se apoya en esos números |
  |---|---|---|
  | 053 | betas móviles y por horizonte | D-43 (descriptiva) |
  | 057 | señal idiosincrática por fold | D-44 (sale señal en 12 de 12 folds) |
  | 215 | factor sin la propia moneda | D-45 |
  | 216 | retraso respecto al mercado | D-46 |
  | 061–064 | humos de lead-lag, p-valor y placebo (2025T1, LUNA, FTX) | D-49 (escalado por volatilidad), D-50 (placebo 9,1 % en LUNA, cerca del umbral de 0,10) |
  | 228, 229 | validación de `pooled` frente al exacto | D-51 |
  | 065, 066 | humos de FDR y de aristas | D-52, D-53, **D-54** (referencia: 24 monedas, 552 pares, BH 292) |
  | 056 | sensibilidad al factor | D-56 (insensible entre factores de mercado) |
  | 068 | calibración de la poda con 2022 y descripción de los 12 folds | **valores por defecto de `prune_edges`** (eran suelo 0,015 y 8 entrantes; desde la 231, suelo 0,010 y 8) |

- **Afecta poco o nada** a la 054 y la 055 (cuánto factor quita cada definición, D-41 y D-42): ajustan y miden dentro de cada trimestre del universo, sin año de train, así que la causa 1 no les toca. La causa 2 sí pudo quitarles alguna moneda en la caché de quien los ejecutó.
- **No afecta** a la ingesta, el panel, los retornos, la validez ni los tests unitarios (Épicas 0–2), que no dependen de la caché real.

**Qué consecuencias ha tenido.**

- Los folds se calcularon con **20–27 monedas en vez de unas 30–40**, y con un número distinto en cada ordenador. Por eso los conteos de Raúl, Piettro y Alonso no cuadraban (también influyó dónde se ajustaba el factor; ver D-54).
- **Sesgo:** las monedas perdidas no son al azar, son las **recién llegadas** al universo (SUI, HBAR, BONK, OM…), que suelen ser las más movidas. Los resultados describen un universo más veterano que el elegido.
- **Las conclusiones cualitativas probablemente se mantienen**, porque en la mayoría el margen es amplio: la señal en 12 de 12 folds, media y PCA dando lo mismo o el grafo insensible al factor de mercado. **Se confirman al repetir.** Hay que vigilar sobre todo las que dependen de un umbral ajustado:
  - el placebo de LUNA (9,1 % frente a 0,10);
  - la calibración de la poda, cuyos valores por defecto pueden cambiar.
- **Los números concretos no son comparables entre personas ni definitivos** hasta repetirlos con la caché completa.

**Decisión (Raúl, 2026-12-08): opción 1.** Cada fold usa los **12 meses anteriores completos** de todas las monedas de la lista de su trimestre de prueba, aunque esas monedas no estuvieran en el universo durante ese año. La regla del 50 % de datos válidos sigue filtrando las que de verdad no tienen historia o eran ilíquidas. No hay fuga: el universo se elige con datos anteriores (D-14) y el train es anterior al test. Se descarta la opción 2 (usar solo los datos de cuando la moneda ya estaba en el universo) porque da a cada moneda una ventana de train distinta, en contra de D-37, y expulsa sistemáticamente a las recién llegadas.

**Camino a seguir:**

1. **MIAX-230** (`fix/MIAX-230`):
   - el calentamiento por defecto de `sync` pasa de 7 a **373 días**: los 366 que puede durar un train de 12 meses (D-37) más los 7 días previos que el panel necesita para las medidas de actividad;
   - el aviso de `load_fold` también salta si la caché de una moneda empieza después del inicio del train (descarga a medias), no solo si está vacía;
   - `load_fold` avisa en el log cuando descarta una moneda que ya cotizaba al empezar el train y no tiene sus datos en la caché;
   - D-27 se actualiza en ESTADO.
2. **Cada uno resincroniza su caché** en cuanto se mergee la 230, con los tres universos:

   ```bash
   python -m miax.ingest sync --universe-files universe.yaml,universe_semiannual.yaml,universe_annual.yaml
   ```

   Después, comprobar con `coverage --universe` que no queda ningún par sin caché, y que `data/raw/klines` tiene **146 carpetas de símbolo**. Si alguien tiene una caché de otro sitio (zip del Drive, otra carpeta), se queda con la de `data/raw/klines` resincronizada y borra o aparta las demás. El zip del Drive, si se sigue compartiendo, se regenera desde una caché ya resincronizada.
3. **Se repiten los estudios**, por orden de prioridad. Los números nuevos sustituyen a los antiguos en ESTADO y en `docs/datos/`, y si una conclusión cambia, se dice.
   1. Prioridad alta, porque su conclusión depende de un umbral ajustado o fija valores por defecto:
      - `prune-study` (068): recalibrar si hace falta;
      - el placebo por fold (229, D-50);
      - la referencia de humo de D-54.
   2. Prioridad media, porque el margen es amplio y casi seguro se confirma:
      - `factor-sensitivity` (056);
      - `idio-signal` (057, D-44).
   3. El resto (053, 215, 216, 228), cuando se vuelvan a usar sus números.
4. **Hasta entonces**, no se comparan conteos de monedas, aristas ni pares entre personas, y todo número que vaya a la memoria se marca como provisional.

**Estado (2026-12-08):** la 230 está mergeada; Raúl ha resincronizado (146 carpetas, 32–39 monedas por fold) y en la 231 ha repetido 068, D-50, D-54, 056 y 057. Ninguna conclusión se cae: el placebo mejora, la poda pasa a suelo 0,010 y deja de aislar monedas, y el retraso al mercado pesa más de lo que parecía en 056. Hay un zip nuevo de la caché (`klines_1m_2026-12-08.zip`) para el Drive. Alonso resincronizó el 2026-12-11 y sus tablas cuadran con las de Raúl. **Falta:** Piettro.

Cuando los tres hayáis resincronizado y repetido los estudios, esta sección se borra y queda solo la entrada en ESTADO.

---

## 12. Visualización (`visualizacion/`)

**Qué es.** Visores interactivos para **explorar los resultados con los ojos**: se abren con doble clic en el navegador, sin servidor. El primero es el **grafo 3D de lead-lag** (MIAX-232): las monedas de un trimestre flotan en 3D y, al pulsar una, se iluminan a quién adelanta (cian) y a quién sigue (ámbar), con partículas que viajan en la dirección del adelanto y un panel con los pesos. Sirve para entender el grafo, encontrar cosas raras (un nodo que lo adelanta todo, un trimestre inflado) y enseñarlo en las presentaciones.

**Es parte del proyecto y se mantiene.** Mejorarlo es trabajo como cualquier otro: **un ticket, una rama, un PR**, con la cadena de subagentes. Ideas en cola: selector de los 12 trimestres, marcar las aristas de efecto Epps (070), comparar el grafo crudo con el residualizado (071/072). Acabará siendo la base de la vista del grafo del dashboard (MIAX-163).

**Cómo se genera** (con la caché local de cada uno):

```bash
python -m miax.viz graph-3d --test 2025-01-01
```

Deja `visualizacion/salida/grafo-3d-2025T1.html`. Se abre con doble clic; necesita internet para cargar el motor 3D (three.js y 3d-force-graph desde esm.sh, con versiones fijadas). Añadiendo `#BTC` al final de la dirección se abre con esa moneda elegida.

**Reglas:**

- **En git van las plantillas, no las salidas.** `visualizacion/<visor>/plantilla.html` lleva un marcador (`/*DATA*/null`) donde el comando inyecta los datos; `visualizacion/salida/` está en `.gitignore`. Un visor con los números de una caché concreta no se commitea (§6.2: los datos no se commitean), y así cada uno lo regenera con los suyos.
- **La lógica vive en `src/miax/viz/`** (§6.3): preparar los datos, rellenar la plantilla y la CLI. La plantilla solo pinta lo que recibe; no calcula nada del TFM.
- **El grafo que se pinta es el del pipeline**, no uno hecho a mano: mismo factor, mismo FDR y misma poda que el resto (D-54, D-58). Si un filtro del visor oculta aristas, es solo para la vista y lo dice.
- **Versiones de librerías fijadas** en el import map de la plantilla. Si se suben, se prueba antes que el visor sigue abriendo (ya pasó: three 0.170 rompía 3d-force-graph).
- **Diseño:** colores de BME (azul marino `#002961`), logo y «MIAX 14». Skill `frontend-design`.
- Instrucciones de uso y de cómo mejorarlo en [visualizacion/README.md](visualizacion/README.md).
