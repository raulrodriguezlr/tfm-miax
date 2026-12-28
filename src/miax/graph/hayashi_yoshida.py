"""Correlacion y lead-lag de Hayashi-Yoshida para series asincronas, sin rejilla."""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _validate(name: str, s: pd.Series) -> None:
    """Comprueba indice temporal creciente estricto, valores finitos y al menos 2 puntos."""
    if not isinstance(s.index, pd.DatetimeIndex):
        raise TypeError(f"{name}: el indice debe ser DatetimeIndex")
    if len(s) < 2:
        raise ValueError(f"{name}: se necesitan al menos 2 puntos")
    if not np.isfinite(s.to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: hay NaN o valores no finitos")
    if not s.index.is_monotonic_increasing or s.index.has_duplicates:
        raise ValueError(f"{name}: el indice debe ser estrictamente creciente")


def _increments(
    s: pd.Series, shift_ns: int, lo: int, hi: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve inicios, finales (ns) e incrementos de los intervalos dentro de [lo, hi]."""
    t = s.index.as_unit("ns").asi8 + shift_ns
    v = s.to_numpy(dtype=float)
    start, end, d = t[:-1], t[1:], np.diff(v)
    keep = (start >= lo) & (end <= hi)
    return start[keep], end[keep], d[keep]


def _validate_pair(x: pd.Series, y: pd.Series) -> None:
    """Valida ambas series y que los dos indices tengan o no zona horaria a la vez."""
    _validate("x", x)
    _validate("y", y)
    if (x.index.tz is None) != (y.index.tz is None):
        raise ValueError("x e y: un indice tiene zona horaria y el otro no")


def _hy(x: pd.Series, y: pd.Series, lag: pd.Timedelta) -> tuple[float, str | None]:
    """Calcula HY sobre series ya validadas; devuelve (NaN, motivo) si no es calculable."""
    shift = int(lag.value)
    xi = x.index.as_unit("ns").asi8 + shift
    yi = y.index.as_unit("ns").asi8
    # Tramo comun tras desplazar: ambas series solo aportan intervalos dentro de el.
    lo, hi = max(xi[0], yi[0]), min(xi[-1], yi[-1])
    if lo >= hi:
        return np.nan, "x e y no se solapan en el tiempo tras el desplazamiento"
    xs, xe, dx = _increments(x, shift, lo, hi)
    ys, ye, dy = _increments(y, 0, lo, hi)
    if dx.size == 0 or dy.size == 0:
        return np.nan, "no quedan intervalos dentro del tramo comun"
    var = float(np.sum(dx**2) * np.sum(dy**2))
    if var <= 0.0:
        return np.nan, "varianza nula en el tramo comun"
    # Intervalos (a,b] y (c,d] se solapan si c < b y d > a; ys y ye son crecientes.
    first = np.searchsorted(ye, xs, side="right")
    last = np.searchsorted(ys, xe, side="left")
    cum = np.concatenate(([0.0], np.cumsum(dy)))
    ok = last > first
    cov = float(np.sum(dx[ok] * (cum[last[ok]] - cum[first[ok]])))
    return cov / float(np.sqrt(var)), None


def hy_correlation(x: pd.Series, y: pd.Series, lag: pd.Timedelta | None = None) -> float:
    """Correlacion de Hayashi-Yoshida de dos log-precios con instantes propios.

    Con `lag > 0` los instantes de `x` se desplazan +lag, es decir `corr(x(t-lag), y(t))`.
    `lag=None` equivale a 0.
    """
    # Solo usa los datos recibidos; se llama con el train de cada fold (D-05), sin mirar al futuro.
    _validate_pair(x, y)
    value, reason = _hy(x, y, pd.Timedelta(0) if lag is None else lag)
    if reason is not None:
        raise ValueError(reason)
    return value


def hy_lead_lag(x: pd.Series, y: pd.Series, lags: Sequence[pd.Timedelta]) -> pd.Series:
    """Correlacion HY por retardo; `lag > 0` indica que `x` adelanta a `y` (D-47).

    Las entradas invalidas lanzan error; un retardo sin solape, sin intervalos
    o con varianza nula da NaN.
    """
    _validate_pair(x, y)
    values = [_hy(x, y, lag)[0] for lag in lags]
    return pd.Series(values, index=pd.Index(list(lags), name="lag"), dtype=float)
