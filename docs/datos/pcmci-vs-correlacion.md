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

| Fold | Monedas | `perm` | `simple` | `pcmci` | Sobreviven | Caen | Nuevas | % que sobrevive |
|---|---|---|---|---|---|---|---|---|
| 2023T1 | 38 | 127 | 126 | 89 | 55 | 71 | 34 | 44 % |
| 2023T2 | 36 | 106 | 106 | 79 | 43 | 63 | 36 | 41 % |
| 2023T3 | 37 | 83 | 107 | 68 | 32 | 75 | 36 | 30 % |
| 2023T4 | 31 | 75 | 105 | 45 | 27 | 78 | 18 | 26 % |
| 2024T1 | 37 | 462 | 485 | 95 | 60 | 425 | 35 | 12 % |
| 2024T2 | 37 | 542 | 572 | 159 | 117 | 455 | 42 | 20 % |
| 2024T3 | 37 | 470 | 508 | 176 | 99 | 409 | 77 | 19 % |
| 2024T4 | 37 | 223 | 241 | 127 | 67 | 174 | 60 | 28 % |
| 2025T1 | 39 | 267 | 279 | 177 | 131 | 148 | 46 | 47 % |
| 2025T2 | 39 | 193 | 201 | 151 | 100 | 101 | 51 | 50 % |
| 2025T3 | 38 | 202 | 205 | 193 | 127 | 78 | 66 | 62 % |
| 2025T4 | 38 | 269 | 290 | 204 | 164 | 126 | 40 | 57 % |
| **Mediana** | 37 | 212,5 | 223 | 139 | 83 | 113,5 | 41 | **35 %** |

- **De cada tres relaciones de la correlación, sobrevive una** (mediana del 35 %; entre el 12 % y el 62 %).
- **Lo que sobrevive no es casualidad:** las dos listas coinciden 4,2 veces más de lo esperable por azar (mediana), y en el peor fold 1,5 veces.
- **El signo se mantiene** en casi todas las que sobreviven (mediana del 100 %, mínimo del 95 %).
- **PCMCI no solo quita:** el 38 % de sus aristas (mediana) no salían con la correlación. Descontar lo demás también destapa relaciones que estaban tapadas.
- **El p-valor no es la causa:** `perm` y `simple` coinciden mucho (Jaccard mediano de 0,85), y `simple` y `pcmci`, poco (0,26).

## 4. Cuáles caen

**Las débiles caen más**, sumando los 12 folds:

| \|correlación\| | Aristas | Sobreviven |
|---|---|---|
| hasta 0,010 | 917 | 19 % |
| 0,010 a 0,015 | 1510 | 32 % |
| 0,015 a 0,020 | 406 | 43 % |
| más de 0,020 | 392 | 48 % |

**Las de signo negativo caen mucho más:** de las 1881 negativas («si una sube, la otra baja después») sobrevive el 17 %; de las 1344 positivas, el 52 %. Parte de esa diferencia es el efecto de PEPE (sección 5): sin 2024T1 a 2024T3 son el 33 % y el 52 %.

## 5. PEPE infla tres trimestres

2024T1, 2024T2 y 2024T3 tienen más del doble de aristas simples que los demás, casi todas negativas y casi todas caen. **La causa es una sola moneda.**

- **El precio de PEPE es tan pequeño que solo puede moverse a saltos.** En el train de 2024T1, el salto mínimo es del **0,84 %** de su precio; en una moneda típica, del 0,04 %. El precio rebota entre dos escalones y la autocorrelación de su residuo es de −0,35 (la mediana de las monedas es −0,06).
- **El rebote se copia a todas.** El factor de mercado es la media de las monedas, con PEPE dentro. Al restar ese factor, cada moneda recibe un poco del rebote de PEPE con el signo cambiado, y todas parecen relacionadas entre sí.

Comprobación: aristas `simple` **entre las demás monedas**, con PEPE dentro del factor y sin ella.

| Fold | Con PEPE | Sin PEPE |
|---|---|---|
| 2024T1 | 420 | **101** |
| 2024T3 | 439 | **137** |
| 2025T1 | 246 | 229 |

En 2025T1 el precio de PEPE ya había subido, el salto mínimo era del 0,12 % y el efecto casi desaparece.

**PCMCI limpia buena parte de este artefacto:** en esos tres folds quita del 80 % al 88 % de las aristas. Sin ellos, la mediana de supervivencia sube del 35 % al **44 %**, que describe mejor un trimestre normal.

Esto se ha medido a 5 minutos y con la correlación simple. A 1 minuto pasa lo mismo y PEPE es la única moneda que lo provoca (MIAX-237, [2024t1.md](2024t1.md)). Qué hacer con las monedas de precio a saltos lo decide el equipo en MIAX-246.

## 6. Cómo leerlo

- **«Cae» no significa «la explica otra moneda».** Una arista puede caer por tres motivos: el pasado propio de cada moneda, otra moneda, o que PCMCI usa menos filas cuando hay huecos. Este estudio no los separa. El reparto está en [aristas-indirectas.md](aristas-indirectas.md) (MIAX-086): el 72 % de las que caen lo hace por tener menos filas, y el 21–23 %, por otras monedas.
- **«Sobrevive» no significa «causa».** Significa que no la explican las monedas del universo con 5 minutos de retraso. Un motivo que no esté en los datos sigue siendo posible.
- **Las relaciones siguen siendo muy débiles:** la correlación mediana de las que sobreviven es 0,0135, y la mayor correlación parcial de todas las aristas es 0,074 (PEPE hacia SHIB, las dos con el salto mínimo más grande de su fold).
- **Los folds no son independientes:** los trains de 12 meses se solapan, así que tres trimestres seguidos raros comparten meses.
- Los residuos son **dentro de muestra**: el factor se ajusta con esos mismos datos.

## 7. Qué no responde

- Por qué cae cada arista concreta (086), su figura (089), la poda del grafo de PCMCI (235) ni el grafo guardado por fold (087).
- Qué método da mejores predicciones: eso lo dicen los modelos.
