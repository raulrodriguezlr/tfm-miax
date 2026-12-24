# De la predicción a la cartera (MIAX-143)

Una predicción dice qué moneda se espera que suba o baje por su cuenta. Para saber si eso vale dinero hay que convertirla en posiciones. Eso hace `signal_to_weights`, en `src/miax/eval/weights.py`.

Un **peso** es la parte del capital que se pone en una moneda: positivo si se compra, negativo si se vende. Con pesos de +0,05 en SOL y -0,05 en ADA, se compra SOL y se vende ADA por la misma cantidad.

## 1. La regla

En cada hora se ordenan las monedas por su predicción: se compran las de arriba y se venden las de abajo. Hay tres formas de repartir:

| Esquema | Cómo reparte | Papel |
|---|---|---|
| `rank` | Según el **puesto** de la moneda: más peso cuanto más lejos del puesto medio | **Principal** |
| `quantile` | Lo mismo a cada una del 20 % de arriba y del 20 % de abajo, y nada al resto | Contraste |
| `value` | Según el **tamaño** de la predicción, restando la media de la hora | Contraste |

**`rank` es el principal, y se fija antes de ver ningún resultado económico.** Razones:

- Usa lo mismo que mide la nota principal de los modelos (el IC de Spearman, D-38): el orden de las monedas.
- No depende de la escala de cada modelo, así que se comparan modelos y no escalas.
- Una predicción disparatada no se lleva la cartera. En la prueba con datos reales, la moneda con más peso llegó al 6 % con `rank` y al 50 % con `value`.

### Ejemplo

Cinco monedas en una hora:

| Moneda | Predicción | Puesto | Peso con `rank` |
|---|---|---|---|
| SOL | +0,30 % | 5 | +0,333 |
| LINK | +0,10 % | 4 | +0,167 |
| ETH | 0,00 % | 3 | 0 |
| XRP | -0,05 % | 2 | -0,167 |
| ADA | -0,40 % | 1 | -0,333 |

El puesto medio es 3. Se resta (2, 1, 0, -1, -2) y se divide entre 6 para que los pesos, sin signo, sumen 1.

## 2. Garantías

- **Lo comprado y lo vendido suman lo mismo.** Los pesos de cada hora suman 0 y, sin signo, suman 1.
- **Un modelo que no opina no opera.** Si todas las predicciones de una hora son iguales (la martingala), la cartera queda a 0.
- **Empates:** las monedas empatadas reciben el mismo peso. El resultado no depende del orden de las columnas.
- **Sin predicción, sin posición.** Con menos de 5 predicciones en una hora no se opera en toda la hora.
- **Sin fuga:** la fila `t` sale solo de las predicciones de la hora `t`.

## 3. Cómo se usa

```python
from miax.eval.weights import signal_to_weights
from miax.models import load_predictions, to_wide

table = load_predictions("data/processed/predictions/martingale/5m/2025-01-01-s0.parquet")
weights = signal_to_weights(to_wide(table, "y_pred"))  # hora x moneda
```

## 4. Comprobado con datos reales

2025T1 con 39 monedas, a 5 minutos y a 1 hora. Se usan dos señales: la martingala y una **de juguete**, el último movimiento de cada moneda cambiado de signo. La de juguete solo sirve para comprobar la maquinaria. **No se ha mirado si ganaría dinero**, para no elegir el esquema viendo resultados.

| Horizonte | Esquema | Monedas con peso (mediana) | Mayor peso de una moneda | Rotación media por barra |
|---|---|---|---|---|
| 5 min | `rank` | 38 | 6 % | 1,35 |
| 5 min | `quantile` | 14 | 8 % | 1,59 |
| 5 min | `value` | 39 | 50 % | 1,45 |
| 1 h | `rank` | 38 | 6 % | 1,33 |
| 1 h | `quantile` | 14 | 8 % | 1,57 |
| 1 h | `value` | 39 | 48 % | 1,44 |

La martingala da una cartera vacía en todos los casos.

**Rotación** es cuánta cartera se cambia de una barra a la siguiente. Vale 2 si se deshace entera y se monta otra distinta.

> **Aviso para la Épica 10.** Una señal que cambia en cada barra mueve unas 1,3 veces la cartera cada vez. Suponiendo una comisión del 0,1 %, son unos 0,13 puntos porcentuales de coste por barra: cada 5 minutos en un caso y cada hora en el otro. Casi ninguna señal aguanta eso, y menos a 5 minutos. Por eso el test económico se hace a 15 minutos y 1 hora (D-39), y la banda de no operar (MIAX-150) va a pesar tanto como el modelo.

## 5. Qué no hace todavía

- Límites a la exposición y al apalancamiento: MIAX-144 y MIAX-145.
- El desfase de una barra entre decidir y operar: MIAX-146. Los pesos de la fila `t` son lo que se **decide** en `t`, no lo que ya se tiene.
- Rotación, comisiones y resultado neto: MIAX-147 a MIAX-151.
