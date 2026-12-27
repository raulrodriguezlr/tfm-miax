# PCMCI frente a correlación cruzada (MIAX-085)

## 1. Pregunta

La correlación cruzada dice que una moneda adelanta a otra si sus movimientos se parecen con un retraso. Pero ese parecido puede venir de otro sitio: de una tercera moneda que mueve a las dos, o de que cada una arrastra su propio pasado. PCMCI vuelve a medir cada relación **descontando esas otras explicaciones**.

La pregunta es **cuántas relaciones de la correlación sobreviven a ese filtro, y cuáles caen**.

## 2. Método

- **Datos:** residuos de 5 minutos de los 12 meses de train de cada fold de D-37 (factor media ajustado en ese mismo train). Nada del trimestre de test.
- **Retardo:** 1 barra (5 minutos), con el escalado por volatilidad de D-72.
- **Tres contrastes sobre los mismos pares**, los tres con FDR (BH) al 5 %:

  | Nombre | Qué es |
  |---|---|
  | `perm` | Correlación con p-valor por permutación: el de la Épica 4 |
  | `simple` | La misma correlación con p-valor por fórmula (t de Student) |
  | `pcmci` | Correlación parcial de PCMCI, que descuenta el pasado propio y las demás monedas |

  `perm` y `simple` miden lo mismo y solo cambia el p-valor; sirve para comprobar que la diferencia con PCMCI no viene de cómo se calcula el p. La comparación principal es `simple` frente a `pcmci`.
- **Tres destinos para cada arista:** *sobrevive* (está en las dos), *cae* (solo en `simple`) o es *nueva* (solo en `pcmci`).

Ejecución (unos 14 minutos con 6 procesos):

```bash
python -m miax.eval pcmci-vs-corr --jobs 6
```

Deja `reports/tables/pcmci_vs_corr_{folds,pairs,summary}.csv` (no se versionan). `pairs` tiene **todos** los pares de todos los folds, no solo las aristas.

## 3. Resultado

> **Repetido en MIAX-246 (2026-12-26).** El factor de mercado ya no incluye las monedas de precio a saltos (PEPE en los trains de 2024T1 a 2025T1 y JASMY en el de 2023T1). Las cifras de esta sección y de la siguiente son las nuevas; lo que se veía antes está en la sección 5.

| Fold | Monedas | `perm` | `simple` | `pcmci` | Sobreviven | Caen | Nuevas | % que sobrevive |
|---|---|---|---|---|---|---|---|---|
| 2023T1 | 38 | 116 | 128 | 74 | 48 | 80 | 26 | 38 % |
| 2023T2 | 36 | 106 | 106 | 79 | 43 | 63 | 36 | 41 % |
| 2023T3 | 37 | 83 | 107 | 68 | 32 | 75 | 36 | 30 % |
| 2023T4 | 31 | 75 | 105 | 45 | 27 | 78 | 18 | 26 % |
| 2024T1 | 37 | 62 | 99 | 66 | 39 | 60 | 27 | 39 % |
| 2024T2 | 37 | 110 | 144 | 102 | 67 | 77 | 35 | 47 % |
| 2024T3 | 37 | 107 | 138 | 119 | 77 | 61 | 42 | 56 % |
| 2024T4 | 37 | 91 | 116 | 106 | 65 | 51 | 41 | 56 % |
| 2025T1 | 39 | 242 | 242 | 167 | 129 | 113 | 38 | 53 % |
| 2025T2 | 39 | 193 | 201 | 151 | 100 | 101 | 51 | 50 % |
| 2025T3 | 38 | 202 | 205 | 193 | 127 | 78 | 66 | 62 % |
| 2025T4 | 38 | 269 | 290 | 204 | 164 | 126 | 40 | 57 % |
| **Mediana** | 37 | 108,5 | 133 | 104 | 66 | 77,5 | 37 | **48 %** |

- **Sobrevive más o menos la mitad de las relaciones de la correlación** (mediana del 48 %; entre el 26 % y el 62 %).
- **Lo que sobrevive no es casualidad:** las dos listas coinciden 6 veces más de lo esperable por azar (mediana), y en el peor fold 3,9 veces.
- **El signo se mantiene** en casi todas las que sobreviven (mediana del 100 %, mínimo del 97 %).
- **PCMCI no solo quita:** el 35 % de sus aristas (mediana) no salían con la correlación. Descontar lo demás también destapa relaciones que estaban tapadas.
- **El p-valor no es la causa:** `perm` y `simple` coinciden mucho (Jaccard mediano de 0,78), y `simple` y `pcmci`, bastante menos (0,39).

## 4. Cuáles caen

**Las débiles caen más**, sumando los 12 folds:

| \|correlación\| | Aristas | Sobreviven |
|---|---|---|
| hasta 0,010 | 514 | 34 % |
| 0,010 a 0,015 | 1034 | 49 % |
| 0,015 a 0,020 | 237 | 71 % |
| más de 0,020 | 96 | 71 % |

**Las de signo negativo caen más:** de las 571 negativas («si una sube, la otra baja después») sobrevive el 37 %; de las 1310 positivas, el 54 %.

## 5. Lo que cambió al sacar a PEPE del factor

En la primera versión de este estudio (2026-12-24), 2024T1, 2024T2 y 2024T3 tenían más del doble de aristas simples que los demás, casi todas negativas y casi todas caían. **La causa era una sola moneda.**

- **El precio de PEPE es tan pequeño que solo puede moverse a saltos.** En el train de 2024T1, el salto mínimo es del **0,84 %** de su precio; en una moneda típica, del 0,04 %. El precio rebota entre dos escalones y la autocorrelación de su residuo es de −0,35 (la mediana de las monedas es −0,06).
- **El rebote se copiaba a todas.** El factor de mercado era la media de las monedas, con PEPE dentro. Al restar ese factor, cada moneda recibía un poco del rebote de PEPE con el signo cambiado, y todas parecían relacionadas entre sí.

Desde la MIAX-246, una moneda con un salto mínimo mayor del 0,5 % en algún mes del train no entra en el factor. Sigue en el grafo, con su propio residuo.

| Fold | `simple`, antes | `simple`, ahora | `pcmci`, antes | `pcmci`, ahora | Sobrevivía | Sobrevive |
|---|---|---|---|---|---|---|
| 2023T1 | 126 | 128 | 89 | 74 | 44 % | 38 % |
| 2024T1 | 485 | 99 | 95 | 66 | 12 % | 39 % |
| 2024T2 | 572 | 144 | 159 | 102 | 20 % | 47 % |
| 2024T3 | 508 | 138 | 176 | 119 | 19 % | 56 % |
| 2024T4 | 241 | 116 | 127 | 106 | 28 % | 56 % |
| 2025T1 | 279 | 242 | 177 | 167 | 47 % | 53 % |
| **Mediana de los 12** | 223 | 133 | 139 | 104 | 35 % | 48 % |

Los otros seis folds no tienen monedas excluidas y salen idénticos.

- **PCMCI ya limpiaba buena parte del artefacto**, pero no todo: sus aristas de 2024T1 a 2024T3 también bajan alrededor de un tercio.
- **La conclusión cambia de tamaño, no de sentido.** Antes se decía que sobrevivía una de cada tres; parte de lo que «quitaba» PCMCI era el rebote de PEPE.

La causa a 1 minuto está en [2024t1.md](2024t1.md) (MIAX-237).

## 6. Cómo leerlo

- **«Cae» no significa «la explica otra moneda».** Una arista puede caer por tres motivos: el pasado propio de cada moneda, otra moneda, o que PCMCI usa menos filas cuando hay huecos. Este estudio no los separa. El reparto está en [aristas-indirectas.md](aristas-indirectas.md) (MIAX-086): el 72 % de las que caen lo hace por tener menos filas, y el 25 %, por otras monedas.
- **«Sobrevive» no significa «causa».** Significa que no la explican las monedas del universo con 5 minutos de retraso. Un motivo que no esté en los datos sigue siendo posible.
- **Las relaciones siguen siendo muy débiles:** la correlación mediana de las que sobreviven es 0,0125, y la mayor correlación parcial de todas las aristas es 0,075 (BNB hacia CAKE, en 2024T1).
- **Los folds no son independientes:** los trains de 12 meses se solapan, así que tres trimestres seguidos raros comparten meses.
- Los residuos son **dentro de muestra**: el factor se ajusta con esos mismos datos.

## 7. La figura para la memoria (MIAX-089)

```bash
python -m miax.viz causal-graph --test 2025-01-01 --pairs-table reports/tables/pcmci_vs_corr_pairs.csv
```

Deja `reports/figures/causal_graph_2025-01-01_5m.png` y `.pdf` (no se versionan) en unos segundos. Sin `--pairs-table` calcula antes los 12 trimestres: unos 14 minutos con `--jobs 6`, y bastante más en serie.

- **(a) y (b):** el grafo de correlación (`simple`) y el de PCMCI del mismo trimestre, con cada moneda en el mismo sitio. En azul, las relaciones que sobreviven; en naranja, las que caen; en verde, las nuevas.
- **(c):** el recuento de la sección 3 en los 12 trimestres, con el porcentaje que sobrevive.
- **Cómo se lee:** la flecha va de la moneda que adelanta a la que sigue, el grosor es la fuerza de la relación y el círculo crece con todo lo que la moneda adelanta. Las escalas son las mismas en (a) y (b).

En 2025T1 se pasa de 242 relaciones a 167: sobreviven 129, caen 113 y aparecen 38. La nota al pie recuerda lo de la sección 6: que una relación caiga no demuestra que fuera falsa.

## 8. Qué no responde

- Por qué cae cada arista concreta (086), la poda del grafo de PCMCI (235) ni el grafo guardado por fold (087).
- Qué método da mejores predicciones: eso lo dicen los modelos.
