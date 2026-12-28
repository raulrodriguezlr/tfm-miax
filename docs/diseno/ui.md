# Diseño de la web del TFM (Épica 11)

Qué se quiere construir, cómo tiene que verse y moverse, y qué debe cumplir cada ticket de la Épica 11. El [BACKLOG](../project/BACKLOG.md) manda en dependencias y criterio de «hecho»; este documento manda en el diseño.

---

## 1. Qué es

Una web local con dos partes:

1. **La historia.** Una página que se recorre con el scroll y cuenta el TFM en nueve escenas, de la pregunta al resultado económico. Es lo que se proyecta en la defensa.
2. **El laboratorio.** Las vistas para explorar los resultados con libertad: datos, grafo, estabilidad, modelos y costes. Es lo que se abre cuando el tribunal pregunta «¿y si...?».

**Quién la mira:** un tribunal que sabe de mercados y no necesariamente de grafos, desde un proyector y durante pocos minutos. Cada escena tiene que entenderse sin leer un párrafo.

**Qué tiene que sentir:** que detrás hay un trabajo serio y que lo complicado se entiende.

---

## 2. Dirección visual

**La idea que lo une todo: la información viaja y llega con retraso.** Todo lo que se mueve en la web es un pulso que sale de una moneda y llega a otra un poco después. Esa es la única firma visual. Si una animación no cuenta eso ni ayuda a entender un dato, no entra.

| Elemento | Propuesta de partida (se cierra en MIAX-238) |
|---|---|
| Fondo | Azul muy oscuro derivado del azul de BME, no negro puro: `#020B1F` |
| Superficie | `#0A1C40`, y `#002961` (azul BME) para los bloques con peso |
| Texto | `#E8F0FF` principal y `#8FA6C8` secundario |
| **Adelanta** | Cian `#5CE1FF`. Solo se usa para quien adelanta |
| **Sigue** | Ámbar `#FFB020`. Solo se usa para quien sigue |
| Titulares | Serif con carácter (`Instrument Serif` o `Newsreader`) |
| Texto | `IBM Plex Sans` |
| Cifras | `IBM Plex Mono`, con números tabulares: al cambiar no bailan |
| Espaciado | Escala de 4, 8, 16, 24, 32, 48, 64, 96 y 160 px |

El cian y el ámbar **son datos, no decoración**: no se usan en botones, iconos ni fondos. Es el mismo código de color del visor 3D (MIAX-232), así que quien ya lo ha visto no aprende nada nuevo.

### Qué no puede ser

- Una plantilla de panel de control: barra lateral, fila de tarjetas iguales y gráficos con el estilo por defecto.
- Componentes de Bootstrap, Material o similares sin rediseñar, ni gráficos de Plotly tal cual salen.
- Degradados morados, cristal esmerilado en todas partes, iconos de adorno o partículas de fondo sin significado.
- Texto largo. Máximo por escena: un titular de una frase, un apoyo de dos líneas y las cifras.

**Prueba rápida antes de dar por buena una pantalla:** si se quita el logo y podría ser el panel de cualquier empresa, no vale.

---

## 3. La historia, escena a escena

Cada escena se queda fija en pantalla mientras el scroll la hace avanzar (de 0 a 100 %) y luego deja paso a la siguiente. Se puede ir hacia atrás: la animación retrocede igual. También se avanza con flechas y barra espaciadora, que es como se usará en la defensa.

| # | Escena | Qué se ve | Qué hace el scroll | Qué se entiende | Datos |
|---|---|---|---|---|---|
| 0 | **Portada** | El grafo 3D real de 2025T1 gira despacio en la oscuridad. Titular: «¿Qué cripto se mueve antes que cuál?» | La cámara entra en el grafo hasta quedarse con dos monedas | Hay una red, y se va a explicar de dónde sale | 232 |
| 1 | **Un minuto de ventaja** | Las curvas de precio de esas dos monedas, una en cian y otra en ámbar | Desliza una curva sobre la otra hasta que encajan; un contador marca el minuto | Qué es adelantar | 061 |
| 2 | **El espejismo** | Todas las monedas conectadas con todas: 1.451 de 1.482 relaciones posibles | «Quita el mercado»: las aristas se apagan hasta 710 y, tras la poda, 278 | Casi todo lo que parece relación es el mercado moviéndose a la vez | 071, 072, 068 |
| 3 | **¿Y si es casualidad?** | La serie de una moneda como una cinta que se corta y se gira | Cada giro suelta un punto en un histograma de casualidades; al final cae el valor real, muy lejos del montón | Cómo se distingue una relación real del azar | 064, 229 |
| 4 | **El liderazgo rota** | El grafo 3D y, al lado, las cinco monedas que más adelantan | Recorre los 12 trimestres: las aristas nacen y mueren y los puestos cambian. 2024T1 se marca como excepción | No hay un líder fijo | 073, 076 |
| 5 | **Causa o cadena** | Tres monedas: A mueve a B, B mueve a C, y parece que A mueve a C | La arista A → C se deshace al tener en cuenta B; después, el mismo efecto en el grafo entero | Qué aporta el descubrimiento causal | 085, 086 |
| 6 | **El juez** | Dos redes iguales frente a frente, una con grafo y otra sin él | Avanza por los trimestres de prueba y suma aciertos a cada una | Si el grafo aporta algo o no | 114, 125, 126, 141 |
| 7 | **Dónde muere la señal** | La curva de ganancias de la cartera, sin costes | Sube la comisión punto a punto: la curva se hunde. Después queda un control para moverla a mano | Si la señal sobrevive a operar | 153, 158 |
| 8 | **Lo que queda** | El resultado (A, B o C) en una frase y la puerta al laboratorio | Las cifras clave se asientan y el grafo de la portada vuelve, ya entendido | La conclusión | 156, 218 |

**Transiciones.** No se corta entre escenas: algo de la anterior se convierte en lo siguiente. Las dos monedas de la portada pasan a ser las dos curvas; las curvas se encogen hasta ser dos nodos del espejismo; una arista del espejismo se estira y es la cinta que se gira.

**Escenas sin datos todavía (5 a 8).** Se construyen con su sitio reservado y un estado visible de «pendiente de resultados». **Nunca se rellenan con números inventados**, ni siquiera para enseñar el diseño: en Figma se marcan como «cifra de ejemplo».

---

## 4. El laboratorio

| Vista | Lo que se puede hacer | Ticket |
|---|---|---|
| **Datos** | Ver qué monedas hay en cada trimestre y dónde faltan velas, en un mapa de tiempo por moneda. Al pasar por un hueco se dice su causa | 162 |
| **Grafo** | Elegir trimestre, pulsar una moneda y ver a quién adelanta y a quién sigue; filtrar por fuerza y categoría; comparar crudo, residualizado y causal | 163, 164 |
| **Estabilidad** | Recorrer la similitud entre grafos consecutivos con los cambios de régimen marcados | 165 |
| **Modelos** | Comparar modelos por métrica y horizonte, con su incertidumbre y si la diferencia es significativa | 166 |
| **Costes** | Mover la comisión, el horizonte y la banda de no negociación y ver la curva responder | 167 |

Se entra desde la historia (cada escena lleva a su vista con el mismo trimestre y la misma moneda elegidos) o desde la navegación. La dirección guarda la selección, así que un enlace abre justo lo que se estaba viendo.

**Cada cifra dice de dónde sale:** al pasar por encima se ve el trimestre, el estudio y la fecha en que se calculó.

---

## 5. Movimiento, 3D y vídeo

### Scroll

- El scroll **mueve el tiempo de la escena**; no lanza una animación que luego va por su cuenta. Parar de hacer scroll para la escena.
- Se animan solo posición, escala y opacidad en el DOM. Lo demás va en WebGL o canvas.
- Nada tarda más de 400 ms en responder a un clic.

### 3D (three.js)

- El grafo es **un solo componente** que usan la portada, las escenas 2, 4 y 5 y la vista del laboratorio. Nace del visor de MIAX-232.
- Las posiciones de los nodos se calculan antes y se guardan: una moneda está siempre en el mismo sitio entre trimestres. Si cada trimestre recoloca el grafo, no se ve qué ha cambiado.
- Sin efectos de adorno: ni niebla ni destellos que tapen las etiquetas.

### Vídeo que avanza con el scroll

Para lo que no compensa animar en directo hay tres piezas, **hechas por código** (Manim, three.js o Blender) y no con vídeo generativo:

| Pieza | Dónde | Qué cuenta |
|---|---|---|
| **Del ruido a la red** | Entrada de la portada, 6 a 8 s | Miles de operaciones sueltas se ordenan hasta formar el grafo |
| **El giro de la cinta** | Escena 3, 8 a 10 s | Cortar la serie, pasar el principio al final y volver a comparar |
| **La cadena** | Escena 5, 6 s | El pulso va de A a B y de B a C; la arista A → C era un eco |

- Se exportan como secuencia de imágenes WebP o como MP4 con todos los fotogramas clave (`-g 1`); un MP4 normal va a saltos al retroceder.
- El código que las genera se versiona. Cómo se distribuyen los ficheros exportados se decide en MIAX-159.
- Son **conceptuales**: no enseñan cifras de resultados, para no quedarse anticuadas.
- Cada una tiene una imagen fija de respaldo.

### Movimiento reducido

Con `prefers-reduced-motion` no hay scroll fijado, ni vídeo, ni giro: cada escena se muestra en su estado final con el mismo contenido.

---

## 6. Requisitos técnicos

- **Funciona sin internet.** El día de la defensa no se depende de la red: fuentes, librerías, datos y vídeos van en local. El visor de MIAX-232 carga three.js desde un CDN; aquí no se admite.
- **No calcula nada del TFM.** Lee ficheros que exporta el pipeline (MIAX-239). Si un número no está en la exportación, no aparece.
- **Un comando** para levantarla (MIAX-172).
- **Fluidez:** 60 fotogramas por segundo a 1920 x 1080 en el portátil de la defensa, y nunca menos de 30.
- **Peso:** hasta 6 MB por pieza de vídeo y 40 MB en total.
- **Contraste:** al menos 4,5:1 en el texto y 3:1 en titulares y trazos con significado. El proyector lava los colores: se prueba en uno.
- El color nunca es la única pista: adelantar y seguir se distinguen también por la dirección de la flecha y la posición.

### Tecnología propuesta (la decide MIAX-159)

| Pieza | Propuesta | Por qué |
|---|---|---|
| Aplicación | Vite, React y TypeScript, compilada a ficheros estáticos | Las escenas y las vistas comparten componentes; no hace falta servidor |
| 3D | three.js con `@react-three/fiber` | Ya se usa three.js en el visor |
| Scroll | GSAP con ScrollTrigger | Control exacto del progreso, hacia delante y hacia atrás |
| Gráficos | SVG o canvas propios, con D3 solo para escalas y ejes | Es lo que permite que un gráfico no parezca de plantilla |
| Estilos | CSS con variables, a partir de los tokens de Figma | Un único origen para color, tipografía y espacio |

Se descarta Streamlit o Dash para esta web: dan un panel rápido, pero no permiten escenas con scroll ni controlar el diseño.

---

## 7. Los tickets, uno a uno

**Orden:** 159, 238 y 239 se pueden empezar ya; ninguno necesita resultados de los modelos.

### Bases

**MIAX-238 · Dirección visual en Figma.** Es lo primero, y se aprueba entre los tres antes de escribir código de interfaz.
- Entrega un archivo de Figma con: los estilos de color, tipografía y espacio como variables; los componentes básicos en todos sus estados; y **cinco pantallas acabadas** a 1920 x 1080: portada, espejismo al 0, 50 y 100 % de scroll, y la vista de grafo del laboratorio.
- Incluye un prototipo con la transición de la portada a la escena 1.
- *Hecho cuando:* los tres lo aprueban y el enlace está en este documento.

**MIAX-159 · Tecnología.** Confirma o cambia la tabla del apartado 6 con una prueba pequeña: una escena fijada con el grafo 3D y otra con vídeo ligado al scroll, medidas en el portátil de la defensa.
- *Hecho cuando:* la decisión está en ESTADO con los fotogramas por segundo medidos y con cómo se reparten los vídeos.

**MIAX-239 · Exportación de resultados para la web.** Un comando de `miax.viz` que escribe los JSON que lee la aplicación: grafos de los 12 trimestres (crudo, residualizado y podado), métricas de red, cobertura y posiciones fijas de los nodos.
- Lleva un manifiesto con versión de formato, trimestres, fecha y código con que se generó. La aplicación comprueba la versión y avisa si no casa.
- Las salidas no se versionan, como en `visualizacion/` (D-62).
- *Hecho cuando:* un test valida el formato y la exportación de los 12 trimestres cabe en menos de 5 MB.

**MIAX-160 · Esqueleto.** Proyecto creado, navegación entre historia y laboratorio, y selección guardada en la dirección.
- *Hecho cuando:* arranca en local sin red, con las dos partes vacías y la navegación por teclado funcionando.

**MIAX-161 · Sistema de diseño en código.** Los tokens de Figma pasados a variables, y los componentes básicos (titular, cifra con origen, botón, control deslizante, selector de trimestre, etiqueta de moneda, leyenda) con sus estados.
- *Hecho cuando:* hay una página con todos los componentes, coincide con Figma y un test falla si aparece un color fuera de los tokens.

**MIAX-240 · Motor de scroll.** El componente «escena»: se fija, da un progreso de 0 a 1, encadena con la siguiente, va hacia atrás y responde a flechas y espacio.
- *Hecho cuando:* tres escenas de prueba van y vuelven sin saltos a 60 fps y con movimiento reducido se ven en su estado final.

**MIAX-241 · Piezas de vídeo.** Las tres del apartado 5, generadas por código, con su versión fija de respaldo.
- *Hecho cuando:* avanzan y retroceden con el scroll sin tirones y cumplen el límite de peso.

### El laboratorio

**MIAX-162 · Datos.** Una fila por moneda y el tiempo en horizontal, coloreado por el estado de cada tramo (con operaciones, sin operaciones, caída, sin listar). Los trimestres del universo se ven como bandas.
- *Hecho cuando:* se responde en menos de cinco segundos a «¿qué monedas había en 2022T2 y a cuáles les faltan datos?».

**MIAX-163 · Grafo.** El componente 3D definitivo. Pulsar una moneda ilumina en cian a quién adelanta y en ámbar a quién sigue, con pulsos que viajan en ese sentido y una ficha con la lista, el signo y el retardo en minutos. Hay buscador, filtro de fuerza y de categoría, y una vista plana (matriz) para quien prefiera leerla.
- *Hecho cuando:* se explora entero con ratón y con teclado, y las cifras coinciden con las tablas de 073.

**MIAX-164 · El tiempo en el grafo.** Una línea de tiempo con los 12 trimestres. Al moverla, las monedas no cambian de sitio: las aristas que desaparecen se apagan y las nuevas se dibujan de quien adelanta a quien sigue.
- *Hecho cuando:* se ve qué ha cambiado entre dos trimestres sin leer ningún número.

**MIAX-165 · Estabilidad.** La similitud entre grafos consecutivos como una línea continua, con los cambios de régimen marcados y nombrados. Pulsar un punto abre los dos grafos que se comparan.
- *Hecho cuando:* se localiza el cambio más brusco y se llega a sus dos grafos en dos clics.

**MIAX-166 · Modelos.** Un gráfico de puntos con su intervalo, un modelo por fila, y no una tabla de cifras. La LSTM sin grafo es la línea de referencia que atraviesa la vista. Si una diferencia no es significativa, se dice con texto y se ve atenuada.
- *Hecho cuando:* se responde de un vistazo a «¿el grafo gana a la red sin grafo?».

**MIAX-167 · Costes.** La curva de ganancias ocupa casi toda la pantalla, con tres controles: comisión, horizonte y banda de no negociación. Al subir la comisión la curva baja en directo, y se marca el punto donde deja de ganar.
- *Hecho cuando:* la curva responde en menos de 100 ms y el punto de equilibrio coincide con la tabla de 153.

### La historia

**MIAX-242 · Escenas 0 a 2.** Portada, un minuto de ventaja y el espejismo, con sus transiciones. Usan solo resultados que ya existen.
- *Hecho cuando:* alguien ajeno al proyecto las recorre y explica con sus palabras qué es adelantar y por qué se quita el mercado.

**MIAX-243 · Escenas 3 a 5.** La casualidad, el liderazgo que rota, y la causa frente a la cadena.
- *Hecho cuando:* esa misma persona explica cómo se descarta una coincidencia.

**MIAX-244 · Escenas 6 a 8.** El juez, los costes y el cierre, con los resultados finales.
- *Hecho cuando:* la conclusión coincide con la memoria y no queda ninguna cifra de ejemplo.

### Cierre

**MIAX-168 · Carga, vacío y error.** Cada vista dice qué pasa y qué hacer: «Falta la exportación de 2024T3. Se genera con este comando». Nada de pantallas en blanco ni ruedas girando sin texto.

**MIAX-169 · Tamaños de pantalla.** Primero 1920 x 1080 y 1280 x 720 (proyector), después portátil y móvil. En móvil la historia se lee sin escenas fijadas.

**MIAX-170 · Accesibilidad.** Foco visible, teclado en todo, movimiento reducido, contraste medido y una descripción de texto para cada escena y gráfico.

**MIAX-171 · Tests.** Los datos exportados se leen bien, el progreso de una escena da el estado esperado, y una comparación de capturas de las pantallas clave avisa si algo cambia sin querer.

**MIAX-245 · Ensayo técnico.** Recorrido completo en el portátil y el proyector de la defensa, sin internet, con los fotogramas medidos y un plan B grabado en vídeo.
- *Hecho cuando:* se ha hecho dos veces seguidas sin fallos.

**MIAX-172 · Documentar.** Cómo se instala, se exportan los datos y se levanta, con un comando.

---

## 8. Lista de comprobación para cualquier PR de la interfaz

- [ ] Coincide con la pantalla de Figma, o el cambio está acordado y actualizado allí.
- [ ] Solo usa tokens: ni colores ni tamaños sueltos.
- [ ] El cian y el ámbar solo significan adelantar y seguir.
- [ ] Todas las cifras salen de la exportación y dicen su origen.
- [ ] Se puede usar con teclado y con movimiento reducido.
- [ ] Funciona sin internet.
- [ ] El PR lleva capturas a 1920 x 1080 (o un vídeo corto si cambia una animación).
