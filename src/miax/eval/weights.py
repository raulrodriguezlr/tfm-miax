"""Pesos de cartera a partir de las predicciones (MIAX-143)."""

from __future__ import annotations

import numpy as np
import pandas as pd

SCHEMES: tuple[str, ...] = ("rank", "quantile", "value")


def _check_arguments(
    predictions: pd.DataFrame, scheme: str, quantile: float, min_coins: int
) -> None:
    """`ValueError` si la tabla o los parametros no valen."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme debe ser uno de {SCHEMES}, es {scheme!r}")
    if not isinstance(quantile, float | np.floating) or not 0 < quantile <= 0.5:
        raise ValueError(f"quantile debe ser un decimal en (0, 0.5], es {quantile!r}")
    if isinstance(min_coins, bool) or not isinstance(min_coins, int | np.integer) or min_coins < 2:
        raise ValueError(f"min_coins debe ser un entero >= 2, es {min_coins!r}")
    if predictions.empty:
        raise ValueError("predictions esta vacia")
    if predictions.columns.has_duplicates:
        raise ValueError("predictions tiene columnas (monedas) repetidas")
    if not all(pd.api.types.is_any_real_numeric_dtype(dtype) for dtype in predictions.dtypes):
        raise ValueError("predictions debe tener solo columnas numericas (no bool)")
    index = predictions.index
    if not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC":
        raise ValueError("predictions debe tener un DatetimeIndex en UTC")
    if index.hasnans or not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError("las horas de predictions deben ser crecientes, sin repetidas ni vacias")


def _rank_signal(values: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Puesto de cada moneda en su hora menos el puesto medio; empates al puesto medio."""
    ranks = pd.DataFrame(values).rank(axis=1, method="average").to_numpy()
    return ranks - (count[:, None] + 1) / 2


def _quantile_signal(values: np.ndarray, count: np.ndarray, quantile: float) -> np.ndarray:
    """+1 a las `k` monedas de arriba y -1 a las `k` de abajo, repartido entre las empatadas."""
    # El margen evita que 0.29 * 100 = 28.999999999999996 se quede en 28.
    k = np.maximum(np.floor(quantile * count + 1e-9), 1)[:, None]
    frame = pd.DataFrame(values)
    # Cada grupo de empatadas ocupa los puestos (below, last].
    below = frame.rank(axis=1, method="min").to_numpy() - 1
    last = frame.rank(axis=1, method="max").to_numpy()
    top = np.clip(last - np.maximum(below, count[:, None] - k), 0, None)
    bottom = np.clip(np.minimum(last, k) - below, 0, None)
    return (top - bottom) / (last - below)


def _value_signal(values: np.ndarray, lowest: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Prediccion menos la media de su hora."""
    # Restar antes el minimo evita que el redondeo de la media descompense filas casi constantes.
    shifted = values - lowest[:, None]
    mean = np.nansum(shifted, axis=1) / np.maximum(count, 1)
    return shifted - mean[:, None]


def signal_to_weights(
    predictions: pd.DataFrame,
    *,
    scheme: str = "rank",
    quantile: float = 0.2,
    min_coins: int = 5,
) -> pd.DataFrame:
    """Pesos long-short (hora x moneda) con suma 0 y suma de `|peso|` 1, o fila entera a 0.

    `quantile` solo se usa en el esquema del mismo nombre.
    """
    _check_arguments(predictions, scheme, quantile, min_coins)
    # Texto mas corto en su precision: np.float32(0.29) vale 0.29 y no 0.2899999916.
    quantile = float(str(quantile))
    values = predictions.to_numpy(dtype="float64", na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("predictions tiene valores infinitos")
    # Antifuga: todo se calcula por filas (axis=1); la fila t solo depende de la fila t.
    present = ~np.isnan(values)
    count = present.sum(axis=1)
    lowest = np.where(present, values, np.inf).min(axis=1)
    highest = np.where(present, values, -np.inf).max(axis=1)
    # Se compara maximo con minimo: centrar una senal constante puede dejar ruido de redondeo.
    active = (count >= min_coins) & (highest > lowest)
    if scheme == "rank":
        signal = _rank_signal(values, count)
    elif scheme == "quantile":
        signal = _quantile_signal(values, count, quantile)
    else:
        # Las filas sin datos tienen minimo infinito; se anulan despues.
        signal = _value_signal(values, np.where(count > 0, lowest, 0.0), count)
    signal = np.where(present & active[:, None], signal, 0.0)
    gross = np.abs(signal).sum(axis=1, keepdims=True)
    weights = np.divide(signal, gross, out=np.zeros_like(signal), where=gross > 0)
    return pd.DataFrame(weights, index=predictions.index, columns=predictions.columns)
