# Preguntas para la tutoría: qué se pregunta, qué hay medido y qué proponemos

Desarrolla las seis preguntas del apartado «Para hablar con el tutor» del póster. Cada una lleva: **qué se pregunta en cristiano**, **qué hay hecho y medido** (con la decisión `D-xx` o el documento de donde sale), **opciones** y **lo que proponemos llevar**. Las cifras son las de [ESTADO.md](ESTADO.md) y `docs/datos/`; si cambian allí, cambian aquí.

> Estado del documento: borrador de preparación (2026-12-29), sin ticket. No cambia ninguna decisión: reúne lo que ya está decidido y marca lo que falta que confirme el tutor.

## Resumen en una tabla

| # | Pregunta | Estado hoy | Lo que se le pide al tutor |
|---|---|---|---|
| 1 | ¿Predecir el residuo (sin mercado) a 5 min? | Decidido por el equipo (D-38, D-78), «pendiente de confirmar con el tutor» | Que valide el planteamiento y el reparto de horizontes |
| 2 | ¿Vale el límite del 0,5 % para sacar una moneda del factor? | Decidido (D-86), pero es una elección sin calibrar | Que diga si le parece defendible o prefiere otra vía |
| 3 | ¿Qué hacer con que el grafo de 3 meses es poco estable? | Medido (D-91 a D-94); no se ha medido el de 12 meses, que es el que usa el modelo | Si se cuenta como resultado y se sigue, o se toca algo antes de entrenar |
| 4 | ¿Bastan 12 trimestres + 2026 reservado? | Decidido (D-37, D-73); la combinatoria queda opcional | Que acepte el diseño de validación |
| 5 | ¿Vale la regla de 9 de 12 trimestres? | Aplicada; salió 12 de 12 (D-44) | Que diga si la regla es razonable o hay que exigir otra cosa |
| 6 | ¿Cómo contar en la memoria los resultados no concluyentes? | Hay un texto propuesto para uno (D-93); falta criterio común | Que valide el criterio de redacción |

---

## 1. ¿Es correcto predecir el movimiento propio de cada moneda, sin el mercado, con 5 minutos como horizonte principal?

**En cristiano.** Casi todas las monedas suben y bajan juntas con el mercado. Si el modelo predice el retorno completo, en realidad está prediciendo a BTC. Por eso se predice **lo que se mueve la moneda por su cuenta** (el residuo: su retorno menos lo que explica el mercado) y se mide por **orden** (qué monedas lo harán mejor que las demás), no por el tamaño. Y se elige un horizonte: cuántos minutos hacia delante.

**Qué hay decidido.**
- Se predice el **residuo** del periodo siguiente, no el retorno crudo; métrica principal el *Information Coefficient* (correlación de Spearman entre el orden previsto y el real) (D-38). El mercado es el factor media, ajustado solo con el entrenamiento (D-03, D-78).
- **5 min es el horizonte principal** para la pregunta del TFM («¿aporta algo el grafo?») porque es la frecuencia del grafo causal (D-72). **15 min y 1 h** son los del test económico, los únicos con opción de cubrir comisiones (D-39). Se informan los cuatro (1, 5, 15, 60) y se fijan **antes de entrenar** para no elegir el que mejor salga ([contrato-prediccion.md](../datos/contrato-prediccion.md) §2).
- Una decisión por barra, un modelo por horizonte, y la cartera es neutral (suma de pesos 0, D-82).

**Qué sabemos que apoya la elección.** Tras quitar el mercado **queda señal** en los 12 trimestres (D-44), también a 5 y 15 min, y no es un artefacto del retraso respecto a BTC (D-46) ni de la liquidez (D-75).

**Lo que hay que decirle al tutor con honestidad.**
- La señal es **pequeña**: correlación típica entre el pasado de una moneda y el presente de otra de 0,007 frente a 0,003 del azar, y **se debilita al subir el horizonte** (cociente con el azar 6,2 a 1 min, 2,7 a 5 min, 2,0 a 15 min; [senal-idiosincratica.md](../datos/senal-idiosincratica.md) §4.1 y §5).
- **El pasado propio pesa más que el cruzado** (0,05 frente a 0,007): el baseline AR parte con ventaja y el grafo tiene que superarlo.
- Hay **tensión entre horizontes**: el que mejor responde a «¿aporta el grafo?» (5 min, donde la señal es mayor) no es el que puede dar dinero (15 min y 1 h, donde es menor). Además el grafo dice *quién informa a quién*, no *a cuántas barras*: un adelanto de 5 min dentro de una barra de 15 se pierde (contrato-prediccion §3).
- El residuo depende del factor elegido; con solo BTC el grafo es otro (D-56), y la media excluye ahora a las monedas de precio a saltos (D-86, pregunta 2).

**Alternativas posibles.** (a) Predecir el retorno crudo: se descarta, es predecir a BTC. (b) Un solo horizonte principal: más limpio, pero obliga a elegir entre la pregunta científica y la económica. (c) Predecir también la dirección (signo) en vez de solo el orden: no está planteado.

**Proponemos llevar:** mantener el residuo y el reparto 5 min (¿aporta el grafo?) / 15 min y 1 h (¿se puede operar?), diciendo expresamente que la señal es pequeña y decrece con el horizonte, y pedirle que valide que la cuestión científica y la económica se respondan en horizontes distintos.

---

## 2. ¿Vale el límite del 0,5 % para dejar una moneda fuera de la media del mercado?

**En cristiano.** El «mercado» que se resta es la media de las monedas. Si una moneda tiene un precio tan bajo que solo puede moverse a saltos grandes (el salto mínimo de Binance es una fracción grande de su precio), ese rebote entra en la media y, al restarla, **se copia a los residuos de todas las demás**, inventando relaciones. Se resolvió dejando esas monedas **fuera del cálculo de la media** (siguen en el universo, en el grafo y con su propio residuo).

**Qué hay decidido (D-86, MIAX-246).** Una moneda queda fuera del factor de un fold si su salto mínimo de precio supera **50 pb (0,5 %) en algún mes de su train**. Se mide solo con el entrenamiento (sin fuga). Afecta a PEPE en 2024T1–T4 y 2025T1 y a JASMY en 2023T1 (JASMY y SLP en 2022, solo calibración).

**Por qué era necesario.** Con PEPE dentro, 2024T1 tenía 1234 aristas de 1406 pares posibles; sin ella, 326. En los folds de 2024 el grafo estaba lleno de relaciones falsas ([2024t1.md](../datos/2024t1.md)).

**Lo que hay que decir al tutor.**
- **Es una elección, no una medida:** entre 24 y 85 pb **no hay ninguna moneda en los datos**, así que cualquier límite en ese rango deja fuera exactamente las mismas. La separación es muy nítida (PEPE 79–87 pb, la siguiente moneda no pasa de 23 pb), por eso el resultado **no es sensible al valor concreto**: 0,5 % es un punto de ese hueco, no un ajuste fino.
- Se mide **mes a mes** porque con la mediana del año se escapaba 2024T4 (cinco meses malos de doce, mediana de 14 pb).
- El PCA y BTC **no** se han tocado: sirven de contraste, pero en 2024 el PCA sigue llevando a PEPE y por eso ahí no vale como control de la media.
- Límite del estudio: se midió quitando monedas **de una en una**; dos que ensucien a la vez podrían taparse entre sí.

**Alternativas** (de la tabla de `2024t1.md` §8): (B) usar la **mediana** en vez de la media como factor, sin límite pero cambiando el factor en todos los trimestres y repitiendo las Épicas 3 y 4; (C) no tocar nada y avisar en la memoria, a costa de entrenar con grafos llenos de relaciones falsas.

**Proponemos llevar:** que el límite es un punto de un hueco de los datos sin casos entre 24 y 85 pb, y que cualquier valor ahí da el mismo resultado; preguntar si prefiere argumentarlo así o cambiar a la mediana (opción B) por no necesitar umbral, sabiendo que cuesta repetir estudios.

---

## 3. El grafo de 3 meses es poco estable. ¿Se cuenta como resultado y se sigue con el de 12 meses, o conviene cambiar algo antes de entrenar?

**En cristiano.** El grafo dice qué moneda adelanta a cuál. Si esas relaciones cambian de un trimestre al siguiente, usar el grafo de ayer para predecir mañana pierde sentido. Se midió y **cambian mucho**. La pregunta es qué hacemos con eso.

**Qué se ha medido (Épica 6, [estabilidad-grafo.md](../datos/estabilidad-grafo.md)).**
- Entre ventanas de 3 meses seguidas (sin datos en común) el parecido por encima del azar es de **0,12 con correlación y 0,09 con PCMCI**, bajo el límite de 0,2 fijado antes de mirar (D-91). Se repite más que por azar (PCMCI 23 % frente a un 4 %; correlación 34 % frente a 17 %) y con el mismo signo.
- **La relación típica dura una ventana**; las que pasan a la siguiente son el 17 % (PCMCI) y el 32 % (correlación), pero queda **un núcleo pequeño con sentido económico** que persiste años (BNB→CAKE, SOL→JUP, ARB→OP) (D-92).
- **No se pueden fechar cambios de régimen**: ninguna ruptura sale, pero con rupturas plantadas en datos reales solo se detecta el 0,5–10 %, así que «no sale» no significa «no hubo» (D-93).
- **Las L1 no son más estables que las memecoins** (D-94).

**Lo que no se sabe (importante para decidir).**
1. **El grafo que usa el modelo no es el de 3 meses**: se estima con 12 meses de train (D-37, D-77, D-87), cuatro veces más datos, y debería salir menos ruidoso. **No se ha medido su estabilidad.**
2. **Cambio real y ruido de estimación están mezclados.** Una relación débil puede pasar el corte un trimestre y no el siguiente. Separarlos (partir cada ventana en dos mitades) es MIAX-097, **pendiente**.
3. Lo que importa para predecir no es «grafo de este trimestre frente al siguiente», sino **si el grafo del train de 12 meses acierta en el test de 3 meses**, y eso tampoco está medido directamente.

**Opciones.**
- **A. Contarlo como resultado y seguir** con el grafo de 12 meses (lo que está planteado). Coste cero; el modelo mismo dirá si el grafo sirve (la comparación con la LSTM sin grafo decide).
- **B. Medir antes de entrenar** (MIAX-097 y el parecido entre el grafo de train y el del test). Barato, y convierte «es inestable» en un número defendible.
- **C. Cambiar algo:** quedarse solo con el **núcleo persistente**, promediar grafos de varias ventanas, o dejar al modelo aprender los pesos. Más trabajo y más grados de libertad para elegir a posteriori.

**Proponemos llevar:** A como línea base, más B como requisito previo barato, y **no tocar el grafo (C) salvo que B muestre** que el grafo de 12 meses es igual de inestable. Se cuenta como resultado de la memoria con la frase ya redactada («la mayoría de las relaciones estimadas con 3 meses no se repite al trimestre siguiente; una minoría pequeña y con sentido económico se mantiene durante años»). Preguntarle al tutor si basta con eso o si quiere ver B antes de entrenar.

---

## 4. ¿Bastan 12 trimestres de prueba más 2026 reservado, con la validación combinatoria solo como contraste opcional?

**En cristiano.** Hay que probar el modelo en datos que no ha visto y sin trampas de tiempo. Se hace **un trimestre cada vez, avanzando en el calendario** (*walk-forward*): se entrena con los 12 meses anteriores y se prueba en el trimestre siguiente.

**Qué hay decidido.**
- **12 pruebas, de 2023T1 a 2025T4**; cada una entrena con los 12 meses anteriores (10 de ajuste y los 2 últimos de validación para saber cuándo parar) (D-37, D-80). Entre entrenamiento y prueba queda 1 hora de separación; no hace falta más (D-81, D-88, comprobado con 2022).
- **2026 se reserva entero** y se evalúa **una sola vez**, al final, salga lo que salga (MIAX-218). Nada se decide mirándolo.
- La **validación combinatoria (CPCV)** pasa a opcional (D-73): entrena también con datos **posteriores** a la prueba, lo que choca con D-37, con la garantía `estimation_end <= test_start` del grafo (D-66) y con elegir el universo con datos anteriores (D-14). Si se hace, se reporta aparte (MIAX-134).
- Los parámetros que se calibraron (la poda, D-58) usan **2022**, que no es test de ningún fold.

**Puntos débiles a decir con claridad.**
- Las 12 pruebas **no son 12 experimentos independientes** en lo que comparten: los entrenamientos de trimestres vecinos comparten 9 de 12 meses, y todo cubre unos tres años de un mismo ciclo del mercado.
- 12 pruebas dan un resultado por trimestre muy ruidoso; hay que dar la **dispersión entre trimestres**, no solo la media.
- Con 4 horizontes y varios modelos hay riesgo de elegir el mejor a posteriori. Se mitiga fijando de antemano el horizonte principal (pregunta 1) y reportando todos.
- 2026 ya es un año completo disponible: el límite es que **solo se puede mirar una vez**; si algo sale mal ahí no se puede reajustar.

**Proponemos llevar:** que el walk-forward con 2026 reservado es el diseño principal, que la CPCV se queda como contraste opcional y por separado, y proponerle reportar siempre la dispersión entre los 12 trimestres (y no solo la media) y una prueba por bloques de trimestre en lugar de tratarlos como independientes. Preguntar si acepta la CPCV como opcional o la quiere como segundo resultado.

---

## 5. ¿Es razonable exigir 9 de 12 trimestres para dar por buena una señal?

**En cristiano.** Antes de construir el grafo hay que saber si, quitado el mercado, **queda algo que modelar**. Se hizo un contraste global por trimestre (no por pareja) y se fijó **antes de ver los datos** una regla: hay señal si el contraste sale significativo (p < 0,05) en **al menos 9 de los 12 trimestres**, con la media y con el PCA; si sale en 3 o menos, el TFM pivota al escenario C (no hay nada aprovechable); entre medias, «no concluyente».

**Resultado (D-44, [senal-idiosincratica.md](../datos/senal-idiosincratica.md) §5):** significativo en **12 de 12** con la media y el PCA (y también a 5 y 15 min, con asimetría y sin los minutos extremos). Es **real pero pequeña**.

**Por qué 9 de 12 es razonable.**
- Con 12 trimestres y un 5 % por azar, la probabilidad de sacar 9 o más sin señal real es ≈ 4·10⁻¹⁰, y de 4 o más, ≈ 0,2 %. El umbral es **muy exigente frente al azar** y no deja pasar por casualidad.
- Se fijó antes de mirar, y tiene tres zonas (señal / pivote / no concluyente) con una regla para la falta de datos (menos de 12 folds válidos es siempre «no concluyente», nunca pivote).

**Por qué hay que ser prudente al presentarlo.**
- **No fue una regla ajustada**: salió 12 de 12, así que cualquier umbral entre 4 y 12 habría dado el mismo veredicto. No se puede decir que 9 sea óptimo, solo que no cambió el resultado.
- **Los p-valores están en su suelo** (0,01 con 99 desplazamientos), así que no distinguen una señal fuerte de una enorme; para comparar tamaños se usa el cociente con el azar.
- La regla dice **si hay señal, no si es grande ni rentable**: la correlación típica es 0,007 y explica un 0,005 % de la varianza de un par. «Pasa el filtro» es **necesario, no suficiente**.
- Es un contraste **global** (todas las monedas a la vez). No dice qué parejas son reales; eso lo da el grafo y su corrección de contrastes múltiples (D-52).
- La señal incluye el efecto del precio rancio (Epps, D-61) en parte: se controla aparte, y una cota da una mediana de 14–17 % de aristas compatibles.

**Proponemos llevar:** que 9 de 12 es una regla muy exigente fijada de antemano y que el resultado (12/12) no depende de ella; pedirle opinión sobre si **la magnitud** debería entrar en el criterio (hoy es de criterio y se comenta con él), porque el riesgo real no es la significación sino que la señal sea demasiado pequeña para cubrir comisiones.

---

## 6. ¿Cómo conviene contar en la memoria los resultados no concluyentes?

**En cristiano.** Varias preguntas se han cerrado con «no se puede saber», no con «sí» o «no». El peligro es escribir «no hay» cuando la prueba solo dice «no lo he visto». La pregunta es qué estilo de redacción es el correcto y suficiente para un tribunal.

**Ya está decidido el criterio de fondo** (README §9): **el fracaso real no es un resultado negativo, sino uno no reproducible o contaminado por fuga de datos.** Un resultado negativo bien hecho es una conclusión científica legítima (escenario C).

**Los resultados no concluyentes o limitados que ya tenemos:**
| Qué | Qué se puede decir | Qué no |
|---|---|---|
| Fechas de ruptura del grafo (D-93) | Con grafos de 1 y 3 meses no se pueden fechar cambios de régimen | «No hubo rupturas» |
| Estabilidad a 3 meses (D-91, D-92) | La mayoría no se repite; un núcleo pequeño sí | Que el grafo de 12 meses sea inestable (no medido) |
| Aristas indirectas (D-85) | PCMCI quita relaciones, por razones medidas | Que demuestre que las que quita son indirectas |
| Liquidez (D-75) | No explica la dirección, salvo 2024T3 | Que el efecto Epps esté descartado |
| Betas móviles/por horizonte (D-43) | Se mantienen las betas por fold | Que sean las óptimas |
| Dependencia del factor (D-56) | Entre factores de mercado no depende; con solo BTC sí | — |
| Estudios afectados por la caché incompleta (CLAUDE.md §11) | Repetidos con la caché completa | Los números antiguos |

**Patrón de redacción que proponemos** (el de `estabilidad-grafo.md` §4.4), en cinco pasos:
1. **La regla**, fijada antes de mirar.
2. **Lo observado**, con el número.
3. **Lo que la prueba es capaz de ver**: se comprobó con un caso plantado a propósito qué detectaba antes de interpretar su silencio (en D-93 detecta como mucho el 0,5–10 %).
4. **Lo que se puede decir y lo que no**, en dos líneas separadas.
5. **Qué lo resolvería**, como trabajo futuro (con el ticket que lo cubriría).

**Reglas de estilo para toda la memoria:**
- Nunca «no hay X»; sí «no se detecta X con este método, que solo vería Y».
- Cada resultado limitado va en el capítulo de resultados **y** se recoge en limitaciones (MIAX-190 y 191).
- Se reporta salga lo que salga y siempre con la regla de antemano (lo hacemos ya con 2026 y con los estudios de las Épicas 3, 5 y 6).
- Marcar como provisional lo que depende de una elección sin calibrar (pregunta 2) o de un estudio pendiente (pregunta 3).

**Proponemos llevar:** este patrón de cinco pasos y la tabla anterior como lista de lo que se declarará «no concluyente»; preguntarle si prefiere esos resultados en el cuerpo del capítulo o agrupados en una sección de limitaciones, y si quiere ver el texto de D-93 como ejemplo.

---

## Lo que no está en la pregunta pero conviene saber para la reunión

- **El grafo se compara con una red equivalente sin grafo** (LSTM, MIAX-108): si no la supera, el grafo no aporta. Los tres finales posibles del póster (A aporta y aguanta comisiones, B aporta pero las comisiones se lo comen, C quitado el mercado no queda nada) valen como TFM si el resultado es reproducible y sin fuga.
- **Lo que queda por hacer** (póster): crisis frente a calma (MIAX-096), una cifra de estabilidad (MIAX-097), conectar el grafo con cada una de las 12 pruebas (MIAX-137), los modelos en enero, el test económico en febrero.
- Las decisiones **D-78 (tarea de predicción)** y **D-20, D-23, D-34 a D-36** quedan marcadas en ESTADO como «conviene validarlo con el tutor»: es buen momento de cerrarlas en la misma reunión.
