# Qué configuración de PCMCI cabe en el calendario

Qué mide MIAX-084: cuánto tarda PCMCI según el número de monedas, el tamaño de la vela, los retardos que mira (`tau_max`) y si solo contrasta los pares candidatos de la línea base (el recorte de MIAX-083).

**Regla, fijada antes de medir:** una configuración «cabe» si los 12 folds de D-37 terminan en **8 horas** (una noche), ejecutando 6 a la vez.

**Resultado, con las 39 monedas de 2025T1:**

| Vela | `tau_max` | Recorte | Un fold | Los 12 folds | ¿Cabe? |
|---|---:|---|---:|---:|---|
| 5 min | 1 | no | 8 min | **17 min** | sí |
| 5 min | 1 | sí | 4 min | 7 min | sí |
| 5 min | 5 | no | 56 min (est.) | 1,9 h (est.) | sí |
| 5 min | 5 | sí | 6 min | 13 min | sí |
| 1 min | 1 | no | 2,9 h (est.) | 5,9 h (est.) | **justo** |
| 1 min | 1 | sí | 1,9 h (est.) | 3,7 h (est.) | sí, según la estimación |
| 1 min | 5 | no | 8,3 h (est.) | 16,6 h (est.) | **no** |
| 1 min | 5 | sí | 4,6 h (est.) | 9,2 h (est.) | **no** |

«(est.)» es una estimación, no una medida (§3). Los 12 folds son dos tandas de 6, así que son el doble de un fold.

**Recomendación:** seguir con la configuración de D-72 (5 min, `tau_max=1`) **sin recorte**. Son 17 minutos y se contrastan todos los pares.

---

## 1. Cómo se repite

```bash
python -m miax.eval pcmci-timing --jobs 6
python -m miax.eval pcmci-timing --horizons 1m --tau-maxs 5 --sizes 10 15 20 30 0 --row-shares 0.05 0.25 1.0 --jobs 2 --out-dir reports/tables/pcmci_timing_1m_tau5
```

El primero tardó 27 minutos y el segundo 47. El segundo hizo falta porque a 1 min con `tau_max=5` el primero solo pudo medir uno o dos casos, y con eso no se puede estimar.

Dejan `pcmci_timing_cases.csv` (un caso por fila) y `pcmci_timing_groups.csv` (la fórmula de cada grupo y cuánto se equivoca). Los tiempos dependen del ordenador: estos son del portátil de Alonso, con 16 procesadores lógicos.

---

## 2. Tiempos por número de monedas

Segundos de **un fold**, con el train entero de 12 meses. En cursiva, estimados.

| Vela | `tau_max` | Recorte | 10 | 20 | 30 | 39 |
|---|---:|---|---:|---:|---:|---:|
| 5 min | 1 | no | 13 | 104 | 286 | 502 |
| 5 min | 1 | sí | 11 | 50 | 134 | 220 |
| 5 min | 5 | no | 108 | 518 | *1.688* | *3.350* |
| 5 min | 5 | sí | 43 | 165 | 364 | 381 |
| 1 min | 1 | no | 185 | *1.453* | *4.854* | *10.593* |
| 1 min | 1 | sí | 186 | *1.151* | *3.346* | *6.674* |
| 1 min | 5 | no | *928* | *5.436* | *15.290* | *29.856* |
| 1 min | 5 | sí | 847 | *3.879* | *9.385* | *16.623* |

- **El número de monedas pesa mucho:** sin recorte, el tiempo crece aproximadamente con la potencia 2,6–3,0 del número de monedas. Con el doble de monedas tarda entre 6 y 8 veces más.
- **El recorte incluye calcular los candidatos.** Con 39 monedas a 5 min y `tau_max=1` ahorra algo más de la mitad del tiempo (502 → 220 s), pero encuentra menos pares: 125 frente a 177.
- Las dos últimas filas se midieron con 2 procesos y las demás con 6, así que no son comparables entre sí (§3).

---

## 3. Cuánto fiarse

**Cómo se estima.** Cuando se prevé que un caso pase de 15 minutos, no se ejecuta. Su tiempo sale de una fórmula, `coef · monedas^b · filas^c`, ajustada a los casos medidos de su grupo.

**Cuánto se equivoca.** En cada grupo se ajusta la fórmula sin el caso medido más caro y se compara con lo que tardó de verdad:

| Vela | `tau_max` | Recorte | Estimado / real |
|---|---:|---|---:|
| 5 min | 1 | no | 1,34 |
| 5 min | 1 | sí | 0,96 |
| 5 min | 5 | no | 1,41 |
| 5 min | 5 | sí | 1,34 |
| 1 min | 1 | no | 1,19 |
| 1 min | 1 | sí | 1,01 |
| 1 min | 5 | no | 1,42 |
| 1 min | 5 | sí | 0,70 |

El error va de un 30 % por debajo a un 42 % por encima. Es una sola comprobación por grupo, y los casos de 1 min con 39 monedas quedan bastante más lejos de lo medido que el caso con el que se comprueba.

**La carga del ordenador cuenta mucho.** El mismo caso (1 min, `tau_max=5`, 10 monedas, un cuarto del año) tardó 296 s en la primera medición, con 6 procesos, y 156 s en la segunda, con 2. Por eso:

- **1 min con `tau_max=5` no cabe, y su cifra se queda corta:** se midió con 2 procesos, y con 6 a la vez tardaría más.
- **1 min con `tau_max=1` cabe solo sobre el papel:** 5,9 h con un error posible del 40 % puede pasar de las 8 h.
- **A 5 min la conclusión no depende de esto:** lo más lento son 1,9 h, a mucha distancia de las 8.

Durante parte de las dos mediciones hubo además tests ejecutándose, y al final de la primera quedaban menos de 6 procesos.

---

## 4. Qué se recomienda

1. **PCMCI de uso diario: 5 min, `tau_max=1`, todos los pares.** El tiempo ya no obliga a recortar, y el recorte pierde relaciones.
2. **El recorte de MIAX-083, para repetir muchas veces** (por ejemplo, probar parámetros), sabiendo que encuentra menos pares.
3. **`tau_max=5` a 5 min es viable** si algún día interesa mirar hasta 25 minutos atrás.
4. **1 min con `tau_max=1`, como mucho una vez,** dejándolo una noche y probando antes un fold entero. D-72 decía que a 1 min no cabía: con `tau_max=1` está en el límite, y con `tau_max=5` no cabe.

Esto habla solo de **tiempo**. Qué configuración da mejores relaciones es otra pregunta.

---

## 5. Qué no se ha medido

- **La memoria.** Antes de lanzar 6 folds a la vez a 1 min hay que comprobar que caben.
- **Otros trimestres.** Solo 2025T1, que con 39 monedas es de los más grandes.
- **Otros ordenadores.** Para saber los tiempos en el tuyo, §1.

**Fuga de datos:** no hay. Solo se usan los residuos del train del fold, con el factor ajustado en él (D-05).
