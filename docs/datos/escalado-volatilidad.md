# Escalado por volatilidad ante saltos bruscos (MIAX-236)

## 1. Pregunta

Antes de medir quién adelanta a quién, cada movimiento de una moneda se divide por lo que esa moneda se ha movido en los **60 minutos anteriores** (D-49). Así un minuto de pánico no pesa mucho más que uno tranquilo.

Si el mercado se agita de golpe, esos 60 minutos se quedan viejos: la división se queda corta para todas las monedas a la vez, y dos monedas sin relación pueden parecer relacionadas. Un test con datos inventados muy violentos (`test_lead_lag_recovery.py`) falla por esto desde la MIAX-075.

La pregunta es **si ese fallo aparece también con datos reales** y, por tanto, si hay que cambiar la ventana.

**Respuesta: no aparece. La ventana de 60 minutos se mantiene.**

## 2. Qué pasa con datos inventados

Paneles de 5 monedas **sin ninguna relación** entre ellas y con una volatilidad común que cambia sin parar. Se cuenta en qué porcentaje de 200 paneles sale alguna relación falsa. Lo ideal es un 5 %.

| Escalado | Violento (`sigma` 0,08) | Más realista (`sigma` 0,02) |
|---|---|---|
| **60 minutos (el actual)** | 31 % | 8,5 % |
| 30 minutos | 16,5 % | 7,5 % |
| **15 minutos** | 9 % | 6,5 % |
| EWMA, semivida de 10 minutos | 13,5 % | 7 % |
| EWMA, semivida de 5 minutos | 9 % | 6,5 % |
| Dividir por la volatilidad verdadera | 8,5 % | no medido |

- **EWMA** es una media que da más peso a lo reciente. La **semivida** es el tiempo en que ese peso cae a la mitad.
- La última fila es el tope: ni conociendo la volatilidad exacta se baja del 8,5 %. Con 200 paneles, cada porcentaje tiene un margen de unos 2 a 3 puntos.
- **La ventana de 15 minutos llega al tope sin añadir código**, porque la ventana ya es un parámetro. La EWMA no la mejora, así que no se añade.
- Con una relación real débil inyectada, las ventanas de 60 y de 15 la encuentran casi igual (74 % y 73 %).

Es un **sondeo previo**, con semillas de exploración (9000 a 9199), y sirvió para elegir la alternativa. La confirmación con otras 20 semillas, fijadas antes de ejecutar, está en el test `test_violent_common_volatility_with_short_window`. Las filas de 60, 30 y 15 se repiten con la función `_panels_with_edges("common_vol", 200, 9000, vol_sigma=..., vol_window=..., vol_min_periods=...)` de ese fichero.

## 3. Método con datos reales

- **Datos:** los cuatro trimestres de **2022**, que no son test de ningún fold (D-37). El comando se niega a correr con trimestres de 2023 en adelante, para no elegir la ventana mirando los periodos de evaluación.
- **Serie:** residuos a 1 minuto del trimestre, con el factor media ajustado en los 12 meses anteriores (D-03, D-86).
- **Ventanas:** 60, 30 y 15 minutos, con un mínimo de la mitad de datos válidos.
- **Placebo (D-50):** porcentaje de pares con p < 0,05 a retardos de 61 a 65 minutos, donde no se espera relación. Debe rondar el 5 %.
- **Grafo:** relaciones a retardos de 1 a 5 minutos con la corrección habitual (D-52), y cuánto se parece cada grafo al de 60 minutos. El **Jaccard** es la parte de las relaciones que está en los dos grafos sobre todas las que hay en alguno: 1 si son idénticos y 0 si no comparten ninguna.

**Regla fijada antes de mirar los datos reales.** Se mantienen los 60 minutos si se cumple todo:

1. el placebo de la ventana de 60 no pasa del 10 % en ningún trimestre (el límite de D-50);
2. la ventana de 15 no se acerca al 5 % en más de 3 puntos respecto a la de 60;
3. el Jaccard mediano entre los grafos de 60 y de 15 es de al menos 0,5;
4. el signo coincide en al menos el 90 % de las relaciones comunes (mediana).

Los límites 3 y 4 son los de la MIAX-056 (D-56).

```bash
python -m miax.eval scaling-study --jobs 3    # 26 minutos con 3 procesos
```

## 4. Resultado

| Criterio | Valor | Límite | ¿Se cumple? |
|---|---|---|---|
| Placebo máximo con 60 minutos | 4,9 % | hasta 10 % | Sí |
| Mejora máxima de la ventana de 15 | 0,7 puntos | hasta 3 puntos | Sí |
| Jaccard mediano entre 60 y 15 | 0,83 | desde 0,5 | Sí |
| Mismo signo (mediana) | 99,0 % | desde 90 % | Sí |

**Placebo por trimestre** (lo ideal es un 5 %):

| Trimestre | 60 min | 30 min | 15 min |
|---|---|---|---|
| 2022T1 | 4,9 % | 4,9 % | 5,7 % |
| 2022T2 (LUNA) | 4,5 % | 4,0 % | 4,4 % |
| 2022T3 | 4,9 % | 4,7 % | 4,3 % |
| 2022T4 (FTX) | 3,9 % | 5,0 % | 5,4 % |

**Las dos semanas más violentas, por separado** (solo informativo, no entra en la regla):

| Semana | 60 min | 30 min | 15 min |
|---|---|---|---|
| LUNA, del 7 al 13 de mayo de 2022 | 4,0 % | 4,0 % | 4,9 % |
| FTX, del 6 al 12 de noviembre de 2022 | 4,4 % | 4,8 % | 4,6 % |

**Cuánto cambian las relaciones al pasar de 60 a 15 minutos:**

| Trimestre | Con 60 | Con 15 | Jaccard | Mismo signo | Datos que quedan con 15 |
|---|---|---|---|---|---|
| 2022T1 | 793 | 782 | 0,85 | 99,0 % | 99,96 % |
| 2022T2 (LUNA) | 767 | 719 | 0,85 | 99,9 % | 99,7 % |
| 2022T3 | 733 | 710 | 0,80 | 99,1 % | 99,3 % |
| 2022T4 (FTX) | 664 | 610 | 0,82 | 97,6 % | 97,6 % |

## 5. Lectura

- **Con datos reales no salen relaciones falsas de más**, ni siquiera en las semanas de LUNA y FTX. Una ventana más corta no aporta una mejora clara.
- **El grafo depende poco de la ventana:** cambia sobre todo en las relaciones que están justo en el límite de ser significativas, y las comunes conservan el signo casi siempre.
- **El placebo sí detecta este problema cuando existe.** Sin escalar, da un 42 % en 2022T2 y un 26 % en 2022T4 (D-50).
- **Los datos inventados son más duros que los reales.** Una explicación posible es que en ellos la volatilidad cambia sin descanso durante todo el panel, mientras que en el mercado real los saltos ocupan una parte pequeña del trimestre. No se ha comprobado por separado.

## 6. Decisión (D-89)

- Se mantienen los 60 minutos. **No hay que rehacer ningún grafo ni estudio.**
- El caso violento sigue como fallo conocido (`xfail` estricto), con el generador y la cota sin tocar. Es un límite aceptado: si algún día deja de fallar, el test avisa.
- `vol_window=15` con `vol_min_periods=8` queda probado como alternativa si un periodo futuro saca un placebo fuera de límite.

## 7. Límites

- El placebo mira retardos de alrededor de una hora. Dice que los p-valores están bien calibrados, no que cada relación a 1 o 5 minutos sea real.
- Los pares de una misma semana no son independientes entre sí, así que los porcentajes de LUNA y FTX son orientativos.
- Se mide sobre grafos de un trimestre. Los del modelo usan 12 meses, donde los días violentos pesan todavía menos.
- PCMCI a 5 minutos no entra aquí: su ventana de una hora se eligió con otro placebo ([pcmci-5-minutos.md](pcmci-5-minutos.md), D-72).
