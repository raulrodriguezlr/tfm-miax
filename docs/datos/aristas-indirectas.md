# Cuántas relaciones quita PCMCI por ser indirectas

Qué mide MIAX-086. En MIAX-085 se vio que dos de cada tres relaciones de la correlación desaparecen al pasar a PCMCI ([pcmci-vs-correlacion.md](pcmci-vs-correlacion.md)). Aquí se mira **por qué desaparece cada una**.

**Resultado, sumando los 12 folds** (3.225 relaciones de la correlación, 2.203 que caen):

| Por qué cae | Relaciones | % de las que caen |
|---|---:|---:|
| **Faltan datos:** ya no se ve con las filas que usa PCMCI | 1.593 | **72 %** |
| **Otras monedas** la explican (indirecta) | 471 – 507 | **21 – 23 %** |
| **Su propio pasado** la explica | 103 – 139 | 5 – 6 % |

El rango sale de descontar primero el pasado propio o primero las otras monedas (§1).

**Frase para la memoria:**

> Al pasar de la correlación a PCMCI desaparecen dos de cada tres relaciones. La mayoría (72 %) se pierde porque PCMCI dispone de menos observaciones, no porque se demuestre que sean falsas. Entre las relaciones que sí se pueden evaluar con esas observaciones, el 29–31 % deja de ser significativo al descontar el pasado de las demás monedas.

**Lo que no se puede escribir:** que PCMCI demuestra que dos de cada tres relaciones de la correlación son indirectas.

---

## 1. Cómo se reparte

Con la configuración de D-72 (5 minutos, 1 retardo) y los 12 meses de train de cada fold, se repite el contraste de cada relación añadiendo una cosa cada vez:

1. **Las filas de PCMCI**, sin descontar nada.
2. **El pasado propio** de las dos monedas.
3. **Las otras monedas.** Este último paso es PCMCI.

Cada relación se apunta al **primer paso en que deja de ser significativa** (FDR del 5 % en cada paso). Como el orden influye, se repite descontando antes las otras monedas que el pasado propio; de ahí salen los rangos.

El reparto se fijó antes de ver los resultados. Después de ver los dos primeros trimestres se añadieron dos cifras, que no lo cambian: qué parte de las filas conserva PCMCI y el porcentaje sobre las relaciones evaluables.

```bash
python -m miax.eval indirect-edges --jobs 6
```

Tarda unos 21 minutos y deja `reports/tables/indirect_edges_{folds,pairs,summary}.csv` (no se versionan).

**Comprobaciones:**

- El último paso reproduce la correlación parcial de PCMCI en todos los pares de los 12 folds (diferencia por debajo de 10⁻¹⁰). Si no lo hiciera, el fold daría error.
- Los recuentos de relaciones de la correlación, de PCMCI y de caídas son los de MIAX-085, fold a fold.

---

## 2. Por trimestre

| Fold | Correlación | Caen | Por filas | Por pasado propio | Por otras monedas | Indirectas entre las evaluables | Filas que conserva PCMCI |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2023T1 | 126 | 71 | 48 | 4 – 5 | 18 – 19 | 23 – 24 % | 74 % |
| 2023T2 | 106 | 63 | 49 | 1 – 2 | 12 – 13 | 21 – 23 % | 59 % |
| 2023T3 | 107 | 75 | 67 | 2 | 6 | 15 % | 52 % |
| 2023T4 | 105 | 78 | 72 | 1 – 2 | 4 – 5 | 12 – 15 % | 44 % |
| 2024T1 | 485 | 425 | 254 | 38 – 61 | 110 – 133 | 48 – 58 % | 41 % |
| 2024T2 | 572 | 455 | 332 | 22 – 34 | 89 – 101 | 37 – 42 % | 54 % |
| 2024T3 | 508 | 409 | 351 | 10 – 14 | 44 – 48 | 28 – 31 % | 62 % |
| 2024T4 | 241 | 174 | 155 | 3 – 4 | 15 – 16 | 17 – 19 % | 64 % |
| 2025T1 | 279 | 148 | 85 | 3 – 9 | 54 – 60 | 28 – 31 % | 73 % |
| 2025T2 | 201 | 101 | 57 | 1 – 3 | 41 – 43 | 29 – 30 % | 66 % |
| 2025T3 | 205 | 78 | 46 | 2 – 3 | 29 – 30 | 18 – 19 % | 78 % |
| 2025T4 | 290 | 126 | 77 | 7 – 9 | 40 – 42 | 19 – 20 % | 76 % |

**Evaluables** son las relaciones que siguen siendo significativas con las filas de PCMCI: 1.632 de las 3.225. Las filas son la mediana entre las relaciones de la correlación.

- **Un trimestre normal da menos que el total:** la mediana por fold es del 22–24 %. El total sube por los trimestres que infla PEPE.
- **Sin 2024T1, 2024T2 y 2024T3** (los que PEPE infla, D-76), las indirectas son el 22–23 % de las evaluables. Las caídas por falta de datos siguen siendo el 72 %. Otros trains también contienen meses de PEPE, así que esto no es «sin PEPE».

---

## 3. Por qué faltan tantos datos

**Para contrastar una relación, PCMCI necesita que en ese momento tengan dato las dos monedas y todas las que descuenta.** Basta con que falte una para perder la fila. Con monedas que empezaron a cotizar a mitad del año o que se negocian poco, se queda con el **63 %** de las filas (mediana de los folds).

Las relaciones son muy débiles, y con menos datos dejan de distinguirse del ruido:

| Filas que conserva | Relaciones | Caen por filas | Sobreviven a PCMCI |
|---|---:|---:|---:|
| menos del 40 % | 320 | 71 % | 11 % |
| 40 – 60 % | 1.200 | 62 % | 20 % |
| 60 – 80 % | 1.030 | 48 % | 36 % |
| más del 80 % | 675 | 20 % | 56 % |

**Consecuencia:** el grafo de PCMCI no solo es más limpio, también tiene menos datos. Cuántas relaciones da en cada trimestre depende en parte de cuántos huecos hay.

---

## 4. Cómo leer «indirecta»

- **Qué significa aquí:** la relación deja de ser significativa cuando se sabe qué hicieron las otras monedas 5 y 10 minutos antes. Lo típico es que la moneda que parecía adelantar se mueva a la vez que otra, y sea esa otra la que aporta la información.
- **No es una cadena demostrada** «A mueve a B y B mueve a C»: con un solo retardo, PCMCI no ve pasos intermedios.
- **No desaparecen del todo.** En las que caen por este motivo, la relación se queda en el 62 % de su tamaño (mediana de los folds). Se debilitan lo bastante para no pasar el corte.
- **Las que caen por filas no están juzgadas.** Algunas serán también indirectas, otras reales y otras falsas; con estos datos no se sabe.
- **Añadir monedas al cálculo no quita relaciones por sí solo.** Descontando las mismas monedas desplazadas en el tiempo no cae ninguna de las que superan los dos primeros pasos; con las de verdad cae el 34 %. Es una comprobación básica: no demuestra que las que caen sean indirectas.
- **Los folds no son independientes:** los trains de 12 meses se solapan y una misma relación puede contarse en varios.

---

## 5. Qué no responde

- Qué moneda concreta explica cada relación.
- Qué grafo quedaría si PCMCI perdiera menos filas. Convendría mirarlo antes de fijar el grafo causal de los modelos (MIAX-087).
- Qué grafo predice mejor: eso lo dicen los modelos.

**Fuga de datos:** no hay. Solo se usan los residuos del train de cada fold, con el factor ajustado en él (D-05).
