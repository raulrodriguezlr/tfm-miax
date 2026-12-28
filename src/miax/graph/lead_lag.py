"""Correlacion cruzada con retardo: base del lead-lag entre residuos (MIAX-061, MIAX-062)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

_VARIANCE_EPS = 1e-12


def check_regular_index(index: pd.Index) -> None:
    """`ValueError` si el indice no es temporal, creciente y de paso constante."""
    steps = np.diff(index.asi8) if isinstance(index, pd.DatetimeIndex) else None
    if steps is None or (len(steps) and (steps[0] <= 0 or (steps != steps[0]).any())):
        raise ValueError("el indice de los residuos debe ser temporal, creciente y regular")


def standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columnas centradas y de desviacion 1 con 0 donde falta, y su mascara de datos validos.

    Solo mejora el condicionamiento: la correlacion por pares no cambia con esta escala.
    """
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    filled = np.where(finite, values, 0.0)
    mean = np.divide(filled.sum(axis=0), count, out=np.zeros(values.shape[1]), where=count > 0)
    centred = np.where(finite, values - mean, 0.0)
    var = np.divide(
        (centred**2).sum(axis=0), count - 1, out=np.zeros(values.shape[1]), where=count > 1
    )
    ok = var > 0
    std = np.sqrt(np.where(ok, var, 1.0))
    mask = finite & ok
    return np.where(mask, centred / std, 0.0), mask.astype("float64")


class LagBlocks:
    """Bloques pasado `e(t-lag)` y presente `e(t)` de un retardo (0 o mayor), para los productos."""

    def __init__(self, z: np.ndarray, mask: np.ndarray, lag: int) -> None:
        # El bloque pasado son las filas 0..T-lag-1 y el presente las lag..T-1: cada `t` solo se
        # empareja con `t-lag` (anterior), nunca con una fila posterior. Con lag 0 es todo.
        self.past = z[: len(z) - lag]
        self.past_mask = mask[: len(z) - lag]
        now, now_mask = z[lag:], mask[lag:]
        self.now_cat = np.concatenate([now, now * now, now_mask], axis=1)
        self.now_mask = now_mask
        self.now = now
        self.length = len(self.past)


def lagged_correlation_matrix(
    blocks: LagBlocks, shift: int, min_obs: int
) -> tuple[np.ndarray, np.ndarray]:
    """`C[i, j] = corr(e_i(t-lag), e_j(t))` por pares completos; `NaN` sin datos o sin varianza.

    Con `shift > 0` el bloque pasado de todas las monedas se desplaza a la vez de forma circular.
    """
    past, past_mask = blocks.past, blocks.past_mask
    if shift:
        # Desplazamiento circular del pasado: rompe su relacion temporal con el presente y
        # conserva la dinamica de cada serie y la correlacion contemporanea entre monedas.
        past = np.roll(past, shift, axis=0)
        past_mask = np.roll(past_mask, shift, axis=0)
    n_cols = past.shape[1]
    from_mask = past_mask.T @ blocks.now_cat
    sy, syy, n = (from_mask[:, k * n_cols : (k + 1) * n_cols] for k in range(3))
    sx = past.T @ blocks.now_mask
    sxx = (past * past).T @ blocks.now_mask
    sxy = past.T @ blocks.now
    return correlation_from_sums(n, sx, sxx, sy, syy, sxy, min_obs)


def correlation_from_sums(
    n: np.ndarray,
    sx: np.ndarray,
    sxx: np.ndarray,
    sy: np.ndarray,
    syy: np.ndarray,
    sxy: np.ndarray,
    min_obs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Correlacion y mascara de validez desde las sumas por pares completos (cualquier forma)."""
    cov = n * sxy - sx * sy
    var_x = n * sxx - sx * sx
    var_y = n * syy - sy * sy
    valid = (n >= min_obs) & (var_x > _VARIANCE_EPS * n * n) & (var_y > _VARIANCE_EPS * n * n)
    denominator = np.sqrt(np.where(valid, var_x * var_y, 1.0))
    corr = np.where(valid, np.clip(cov / denominator, -1.0, 1.0), np.nan)
    return corr, valid


def lagged_cross_correlation(
    residuals: pd.DataFrame, lag: int, *, min_obs: int = 1000
) -> np.ndarray:
    """Matriz N x N con `corr(e_i(t-lag), e_j(t))` por pares completos; `NaN` si no hay datos."""
    if lag < 1:
        raise ValueError(f"lag debe ser >= 1: {lag}")
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    check_regular_index(residuals.index)
    if len(residuals) <= lag:
        raise ValueError(f"hay {len(residuals)} filas y el retardo es {lag}")
    z, mask = standardize(residuals.to_numpy(dtype="float64"))
    return lagged_correlation_matrix(LagBlocks(z, mask, lag), 0, min_obs)[0]


def cross_correlation(
    x: pd.Series, y: pd.Series, max_lag: int, *, min_obs: int = 1000
) -> pd.Series:
    """Correlacion de `x` e `y` para retardos -max_lag..max_lag; `l > 0` es `corr(x(t-l), y(t))`.

    Con `l > 0` adelanta `x`, con `l < 0` adelanta `y` y `l = 0` es la contemporanea.
    """
    if max_lag < 0:
        raise ValueError(f"max_lag debe ser >= 0: {max_lag}")
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    if not x.index.equals(y.index):
        raise ValueError("x e y deben tener el mismo indice")
    check_regular_index(x.index)
    if len(x) <= max_lag:
        raise ValueError(f"hay {len(x)} filas y el retardo maximo es {max_lag}")
    values = np.column_stack([x.to_numpy(dtype="float64"), y.to_numpy(dtype="float64")])
    z, mask = standardize(values)
    lags = np.arange(-max_lag, max_lag + 1)
    out = pd.Series(np.nan, index=pd.Index(lags, name="lag"), dtype="float64")
    # Cada `t` solo se empareja con `t-l` (pasado); el grafo se estima dentro de cada fold (D-05).
    for lag in range(max_lag + 1):
        corr, _ = lagged_correlation_matrix(LagBlocks(z, mask, lag), 0, min_obs)
        out.loc[lag] = corr[0, 1]
        if lag:
            out.loc[-lag] = corr[1, 0]
    return out


def pair_counts(blocks: LagBlocks) -> np.ndarray:
    """Matriz N x N con los pares completos `(e_i(t-lag), e_j(t))` de un retardo."""
    return np.rint(blocks.past_mask.T @ blocks.now_mask).astype("int64")


@dataclass(frozen=True)
class LagSweep:
    """Correlaciones con retardo de todos los pares: `corr[i, j, k]` es `corr(e_i(t-l), e_j(t))`."""

    corr: np.ndarray
    n_obs: np.ndarray
    symbols: list[str]
    lags: np.ndarray

    def to_frame(self) -> pd.DataFrame:
        """Tabla larga con `leader, follower, lag, corr, n_obs` y N*N*L filas."""
        n, _, n_lags = self.corr.shape
        return pd.DataFrame(
            {
                "leader": np.repeat(np.array(self.symbols, dtype=object), n * n_lags),
                "follower": np.tile(np.repeat(np.array(self.symbols, dtype=object), n_lags), n),
                "lag": np.tile(self.lags, n * n),
                "corr": self.corr.ravel(),
                "n_obs": self.n_obs.ravel(),
            }
        )


def lag_sweep(
    residuals: pd.DataFrame,
    max_lag: int = 5,
    *,
    min_obs: int = 1000,
    lags: Sequence[int] | None = None,
) -> LagSweep:
    """Correlacion con retardo 1..max_lag (o `lags`) de todos los pares; la diagonal se conserva."""
    if lags is None:
        if max_lag < 1:
            raise ValueError(f"max_lag debe ser >= 1: {max_lag}")
        lag_values = np.arange(1, max_lag + 1)
    else:
        raw = list(lags)
        lag_values = np.asarray(raw)
        if (
            lag_values.ndim != 1
            or lag_values.size == 0
            or lag_values.dtype.kind not in "iu"
            or lag_values[0] < 1
        ):
            raise ValueError(f"lags debe ser una lista de enteros >= 1: {raw}")
        if (np.diff(lag_values) <= 0).any():
            raise ValueError(f"lags debe ser estrictamente creciente: {raw}")
    top = int(lag_values[-1])
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    if residuals.columns.has_duplicates:
        raise ValueError("los residuos tienen columnas duplicadas")
    check_regular_index(residuals.index)
    if len(residuals) <= top:
        raise ValueError(f"hay {len(residuals)} filas y el retardo maximo es {top}")
    z, mask = standardize(residuals.to_numpy(dtype="float64"))
    n = z.shape[1]
    corr = np.empty((n, n, lag_values.size))
    n_obs = np.empty((n, n, lag_values.size), dtype="int64")
    # Cada `t` solo se empareja con `t-l` (pasado); se llama dentro de cada fold con train (D-05).
    for k, lag in enumerate(lag_values):
        blocks = LagBlocks(z, mask, int(lag))
        corr[:, :, k] = lagged_correlation_matrix(blocks, 0, min_obs)[0]
        n_obs[:, :, k] = pair_counts(blocks)
    return LagSweep(
        corr=corr,
        n_obs=n_obs,
        symbols=[str(c) for c in residuals.columns],
        lags=lag_values,
    )


def peak_lag(corr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Elige por casilla el retardo de mayor |corr| (ultimo eje): indice y valor con signo.

    Ignora los `NaN`, da -1 y `NaN` si no hay datos y en empate toma el retardo mas corto.
    """
    if corr.shape[-1] == 0:
        raise ValueError("corr no tiene retardos (ultimo eje vacio)")
    magnitude = np.where(np.isnan(corr), -np.inf, np.abs(corr))
    # argmax devuelve el primer maximo: el empate se resuelve al retardo mas corto.
    idx = magnitude.argmax(axis=-1)
    has_data = ~np.isnan(corr).all(axis=-1)
    value = np.take_along_axis(corr, idx[..., None], axis=-1)[..., 0]
    return np.where(has_data, idx, -1), np.where(has_data, value, np.nan)


def select_peak_lags(sweep: LagSweep) -> pd.DataFrame:
    """Una fila por par ordenado i != j con `leader, follower, lag, corr, sign, n_obs` del pico."""
    n = len(sweep.symbols)
    idx, value = peak_lag(sweep.corr)
    safe = np.where(idx >= 0, idx, 0)
    n_obs = np.take_along_axis(sweep.n_obs, safe[..., None], axis=-1)[..., 0]
    n_obs = np.where(idx >= 0, n_obs, 0)
    lag = pd.array(np.where(idx >= 0, sweep.lags[safe], 0).ravel(), dtype="Int64")
    lag[(idx < 0).ravel()] = pd.NA
    sign = np.where(np.isnan(value), 0, np.sign(value)).astype("int64")
    # Orden C de la matriz N x N: leader y luego follower; se descarta la diagonal.
    off = ~np.eye(n, dtype=bool).ravel()
    symbols = np.array(sweep.symbols, dtype=object)
    return pd.DataFrame(
        {
            "leader": np.repeat(symbols, n)[off],
            "follower": np.tile(symbols, n)[off],
            "lag": lag[off],
            "corr": value.ravel()[off].astype("float64"),
            "sign": pd.array(sign.ravel()[off], dtype="Int64"),
            "n_obs": n_obs.ravel()[off].astype("int64"),
        }
    )


def scale_by_past_volatility(
    frame: pd.DataFrame, window: int = 60, *, min_periods: int = 30
) -> pd.DataFrame:
    """Divide cada valor por la desviacion tipica de los `window` minutos anteriores (0 da `NaN`).

    En un salto brusco de volatilidad ese minuto queda como valor extremo y la calibracion empeora.
    """
    if window < 2 or min_periods < 2 or min_periods > window:
        raise ValueError(
            f"se requiere 2 <= min_periods <= window: window={window}, min_periods={min_periods}"
        )
    # shift(1): la volatilidad de t usa solo t-window..t-1, nunca el minuto actual ni posteriores.
    vol = frame.rolling(window, min_periods=min_periods).std().shift(1)
    return frame / vol.where(vol > 0)
