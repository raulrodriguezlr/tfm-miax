# Cuántas relaciones quita PCMCI por ser indirectas

Qué mide MIAX-086. En MIAX-085 se vio que la mitad de las relaciones de la correlación desaparecen al pasar a PCMCI ([pcmci-vs-correlacion.md](pcmci-vs-correlacion.md)). Aquí se mira **por qué desaparece cada una**.

> **Repetido en MIAX-246 (2026-12-26)** sin las monedas de precio a saltos en el factor. Antes salían 3.225 relaciones y 2.203 caídas, con un 29–31 % de indirectas entre las evaluables: esa cifra estaba inflada por PEPE en 2024. Las de abajo son las nuevas.

**Resultado, sumando los 12 folds** (1.881 relaciones de la correlación, 963 que caen):

| Por qué cae | Relaciones | % de las que caen |
|---|---:|---:|
| **Faltan datos:** ya no se ve con las filas que usa PCMCI | 693 | **72 %** |
| **Otras monedas** la explican (indirecta) | 240 – 244 | **25 %** |
| **Su propio pasado** la explica | 26 – 30 | 3 % |

El rango sale de descontar primero el pasado propio o primero las otras monedas (§1).

**Frase para la memoria:**

> Al pasar de la correlación a PCMCI desaparece la mitad de las relaciones. La mayoría de ellas (72 %) se pierde porque PCMCI dispone de menos observaciones, no porque se demuestre que sean falsas. Entre las relaciones que sí se pueden evaluar con esas observaciones, el 20–21 % deja de ser significativo al descontar el pasado de las demás monedas.

**Lo que no se puede escribir:** que PCMCI demuestra que la mitad de las relaciones de la correlación son indirectas.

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
| 2023T1 | 128 | 80 | 65 | 2 | 13 | 21 % | 70 % |
| 2023T2 | 106 | 63 | 49 | 1 – 2 | 12 – 13 | 21 – 23 % | 59 % |
| 2023T3 | 107 | 75 | 67 | 2 | 6 | 15 % | 52 % |
| 2023T4 | 105 | 78 | 72 | 1 – 2 | 4 – 5 | 12 – 15 % | 44 % |
| 2024T1 | 99 | 60 | 55 | 0 – 1 | 4 – 5 | 9 – 11 % | 49 % |
| 2024T2 | 144 | 77 | 59 | 0 | 18 | 21 % | 54 % |
| 2024T3 | 138 | 61 | 45 | 0 | 16 | 17 % | 65 % |
| 2024T4 | 116 | 51 | 36 | 3 – 4 | 11 – 12 | 14 – 15 % | 71 % |
| 2025T1 | 242 | 113 | 65 | 3 – 6 | 42 – 45 | 24 – 25 % | 72 % |
| 2025T2 | 201 | 101 | 57 | 1 – 3 | 41 – 43 | 28 – 30 % | 66 % |
| 2025T3 | 205 | 78 | 46 | 2 – 3 | 29 – 30 | 18 – 19 % | 78 % |
| 2025T4 | 290 | 126 | 77 | 7 – 9 | 40 – 42 | 19 – 20 % | 76 % |

**Evaluables** son las relaciones que siguen siendo significativas con las filas de PCMCI: 1.188 de las 1.881. Las filas son la mediana entre las relaciones de la correlación.

- **Un trimestre normal se parece al total:** la mediana por fold es del 19 %, frente al 20–21 % sumando todos. Antes de la MIAX-246 el total era mucho mayor que la mediana, porque lo empujaba PEPE.
- **2024 ya es como los demás.** Con PEPE en el factor, las indirectas de 2024T1 eran el 48–58 % de las evaluables; ahora son el 9–11 %. Casi todo lo que PCMCI «explicaba por otras monedas» en ese trimestre era el rebote de PEPE.

---

## 3. Por qué faltan tantos datos

**Para contrastar una relación, PCMCI necesita que en ese momento tengan dato las dos monedas y todas las que descuenta.** Basta con que falte una para perder la fila. Con monedas que empezaron a cotizar a mitad del año o que se negocian poco, se queda con el **65 %** de las filas (mediana de los folds).

Las relaciones son muy débiles, y con menos datos dejan de distinguirse del ruido:

| Filas que conserva | Relaciones | Caen por filas | Sobreviven a PCMCI |
|---|---:|---:|---:|
| menos del 40 % | 113 | 62 % | 29 % |
| 40 – 60 % | 549 | 53 % | 36 % |
| 60 – 80 % | 646 | 36 % | 51 % |
| más del 80 % | 573 | 17 % | 63 % |

**Consecuencia:** el grafo de PCMCI no solo es más limpio, también tiene menos datos. Cuántas relaciones da en cada trimestre depende en parte de cuántos huecos hay.

---

## 4. Cómo leer «indirecta»

- **Qué significa aquí:** la relación deja de ser significativa cuando se sabe qué hicieron las otras monedas 5 y 10 minutos antes. Lo típico es que la moneda que parecía adelantar se mueva a la vez que otra, y sea esa otra la que aporta la información.
- **No es una cadena demostrada** «A mueve a B y B mueve a C»: con un solo retardo, PCMCI no ve pasos intermedios.
- **No desaparecen del todo.** En las que caen por este motivo, la relación se queda en el 63 % de su tamaño (mediana de los folds). Se debilitan lo bastante para no pasar el corte.
- **Las que caen por filas no están juzgadas.** Algunas serán también indirectas, otras reales y otras falsas; con estos datos no se sabe.
- **Añadir monedas al cálculo no quita relaciones por sí solo.** Descontando las mismas monedas desplazadas en el tiempo no cae ninguna de las que superan los dos primeros pasos; con las de verdad cae el 23 %. Es una comprobación básica: no demuestra que las que caen sean indirectas.
- **Los folds no son independientes:** los trains de 12 meses se solapan y una misma relación puede contarse en varios.

---

## 5. Qué no responde

- Qué moneda concreta explica cada relación.
- Qué grafo quedaría si PCMCI perdiera menos filas. Los grafos de la MIAX-087 se han guardado con la configuración ya decidida, sin mirar esto; si se estudia y cambia algo, se regeneran con un comando.
- Qué grafo predice mejor: eso lo dicen los modelos.

**Fuga de datos:** no hay. Solo se usan los residuos del train de cada fold, con el factor ajustado en él (D-05).
