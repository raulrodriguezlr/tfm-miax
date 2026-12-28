"""Tests de la correlacion y el lead-lag de Hayashi-Yoshida."""

import numpy as np
import pandas as pd
import pytest

from miax.graph import hy_correlation, hy_lead_lag

T0 = pd.Timestamp("2025-01-01")


def _series(seconds: list[float], values: list[float]) -> pd.Series:
    idx = T0 + pd.to_timedelta(seconds, unit="s")
    return pd.Series(values, index=idx, dtype=float)


def _brute(x: pd.Series, y: pd.Series, lag: pd.Timedelta) -> float:
    """Referencia O(n*m) con el mismo tramo comun."""
    xt = (x.index.as_unit("ns") + lag).asi8
    yt = y.index.as_unit("ns").asi8
    lo, hi = max(xt[0], yt[0]), min(xt[-1], yt[-1])
    xv, yv = x.to_numpy(), y.to_numpy()
    xi = [i for i in range(len(xt) - 1) if xt[i] >= lo and xt[i + 1] <= hi]
    yj = [j for j in range(len(yt) - 1) if yt[j] >= lo and yt[j + 1] <= hi]
    cov = sum(
        (xv[i + 1] - xv[i]) * (yv[j + 1] - yv[j])
        for i in xi
        for j in yj
        if xt[i] < yt[j + 1] and yt[j] < xt[i + 1]
    )
    vx = sum((xv[i + 1] - xv[i]) ** 2 for i in xi)
    vy = sum((yv[j + 1] - yv[j]) ** 2 for j in yj)
    return cov / np.sqrt(vx * vy)


def test_synchronous_equals_realized_correlation() -> None:
    """Con instantes sincronos y lag 0 coincide con la correlacion realizada."""
    rng = np.random.default_rng(0)
    secs = list(range(200))
    x = _series(secs, np.cumsum(rng.normal(size=200)).tolist())
    y = _series(secs, np.cumsum(rng.normal(size=200)).tolist())
    dx, dy = x.diff().dropna(), y.diff().dropna()
    expected = (dx * dy).sum() / np.sqrt((dx**2).sum() * (dy**2).sum())
    assert hy_correlation(x, y) == pytest.approx(expected, abs=1e-12)


def test_hand_case_partial_overlaps() -> None:
    """Caso a mano con solapes parciales: cov 9, varianzas 6 y 5."""
    x = _series([0, 2, 4, 6], [0, 1, 3, 4])
    y = _series([0, 3, 6], [0, 2, 3])
    assert hy_correlation(x, y) == pytest.approx(9 / np.sqrt(30), abs=1e-12)


def test_matches_bruteforce_reference() -> None:
    """La version vectorizada iguala a la referencia O(n*m)."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        xs = np.sort(rng.choice(np.arange(0, 500), size=30, replace=False))
        ys = np.sort(rng.choice(np.arange(0, 500), size=40, replace=False))
        x = _series(xs.tolist(), np.cumsum(rng.normal(size=30)).tolist())
        y = _series(ys.tolist(), np.cumsum(rng.normal(size=40)).tolist())
        for lag in (pd.Timedelta(0), pd.Timedelta(seconds=7), pd.Timedelta(seconds=-13)):
            assert hy_correlation(x, y, lag) == pytest.approx(_brute(x, y, lag), abs=1e-12)


def test_lead_lag_sign_follows_d47() -> None:
    """Si y sigue a x 30 s, el maximo sale en +30 s (D-47); al reves, en -30 s."""
    rng = np.random.default_rng(2)
    secs = np.arange(0, 3000, 5)
    x = pd.Series(np.cumsum(rng.normal(size=secs.size)), index=T0 + pd.to_timedelta(secs, "s"))
    # y repite x con 30 s de retraso: y(t) = x(t - 30 s)
    y = pd.Series(x.to_numpy(), index=x.index + pd.Timedelta(seconds=30))
    lags = [pd.Timedelta(seconds=s) for s in (-30, 0, 30)]
    assert hy_lead_lag(x, y, lags).idxmax() == pd.Timedelta(seconds=30)
    assert hy_lead_lag(y, x, lags).idxmax() == pd.Timedelta(seconds=-30)


def test_lead_lag_returns_series_indexed_by_lags() -> None:
    """El resultado se indexa por los retardos pedidos."""
    x = _series([0, 2, 4, 6], [0, 1, 3, 4])
    y = _series([0, 3, 6], [0, 2, 3])
    lags = [pd.Timedelta(0), pd.Timedelta(seconds=1)]
    out = hy_lead_lag(x, y, lags)
    assert list(out.index) == lags
    assert out.iloc[0] == pytest.approx(hy_correlation(x, y))


def test_errors() -> None:
    """Entradas invalidas lanzan ValueError (TypeError si el indice no es temporal)."""
    ok = _series([0, 1, 2], [0, 1, 0.5])
    with pytest.raises(TypeError, match="DatetimeIndex"):
        hy_correlation(pd.Series([0.0, 1.0, 2.0]), ok)
    with pytest.raises(ValueError, match="creciente"):
        hy_correlation(_series([0, 2, 1], [0, 1, 2]), ok)
    with pytest.raises(ValueError, match="creciente"):
        hy_correlation(_series([0, 1, 1], [0, 1, 2]), ok)
    with pytest.raises(ValueError, match="NaN"):
        hy_correlation(_series([0, 1, 2], [0, np.nan, 2]), ok)
    with pytest.raises(ValueError, match="NaN"):
        hy_correlation(_series([0, 1, 2], [0, np.inf, 2]), ok)
    with pytest.raises(ValueError, match="2 puntos"):
        hy_correlation(_series([0], [1]), ok)
    with pytest.raises(ValueError, match="solapan"):
        hy_correlation(ok, _series([10, 11], [0, 1]))
    with pytest.raises(ValueError, match="varianza nula"):
        hy_correlation(_series([0, 1, 2], [1, 1, 1]), ok)
    with pytest.raises(ValueError, match="zona horaria"):
        hy_correlation(ok, ok.tz_localize("UTC"))


def test_lead_lag_nan_for_lag_without_overlap() -> None:
    """Un lag mayor que la duracion da NaN en ese lag y el resto del barrido sigue."""
    x = _series([0, 2, 4, 6], [0, 1, 3, 4])
    y = _series([0, 3, 6], [0, 2, 3])
    lags = [pd.Timedelta(0), pd.Timedelta(seconds=100), pd.Timedelta(seconds=1)]
    out = hy_lead_lag(x, y, lags)
    assert np.isnan(out.iloc[1])
    assert np.isfinite(out.iloc[[0, 2]]).all()


def _poisson_times(rng: np.random.Generator, n: int, mean: float) -> np.ndarray:
    """Instantes enteros (s) de un proceso de Poisson de media `mean` en [0, n)."""
    gaps = rng.exponential(mean, size=int(n / mean * 1.3))
    t = np.unique(np.round(np.cumsum(gaps)).astype(int))
    return t[t < n]


def _observe(path: np.ndarray, secs: np.ndarray) -> pd.Series:
    return pd.Series(path[secs], index=T0 + pd.to_timedelta(secs, unit="s"), dtype=float)


def test_async_correlation_recovered_while_previous_tick_collapses() -> None:
    """Con rho=0,6 y Poisson distintos, HY da ~0,6 y previous-tick en rejilla de 1 s casi 0."""
    rng = np.random.default_rng(0)
    n = 24 * 3600
    z = rng.normal(size=(n, 2))
    wx = np.cumsum(z[:, 0])
    wy = np.cumsum(0.6 * z[:, 0] + 0.8 * z[:, 1])
    x = _observe(wx, _poisson_times(rng, n, 5.0))
    y = _observe(wy, _poisson_times(rng, n, 20.0))
    hy = hy_correlation(x, y)
    assert hy == pytest.approx(0.6, abs=0.08)
    grid = pd.date_range(T0, periods=n, freq="s")
    xg = x.reindex(grid, method="ffill")
    yg = y.reindex(grid, method="ffill")
    rets = pd.concat([xg, yg], axis=1, keys=["x", "y"], sort=True).dropna().diff().dropna()
    prev_tick = rets["x"].corr(rets["y"])
    assert prev_tick < 0.6 - 0.15
    assert prev_tick < hy / 2


def test_illiquidity_does_not_fabricate_lead_lag() -> None:
    """Sin retraso real e y mucho menos frecuente que x, el maximo HY queda en lag 0."""
    rng = np.random.default_rng(1)
    n = 24 * 3600
    z = rng.normal(size=(n, 2))
    wx = np.cumsum(z[:, 0])
    wy = np.cumsum(0.6 * z[:, 0] + 0.8 * z[:, 1])
    x = _observe(wx, _poisson_times(rng, n, 5.0))
    y = _observe(wy, _poisson_times(rng, n, 60.0))
    lags = [pd.Timedelta(seconds=s) for s in range(-60, 61, 10)]
    assert hy_lead_lag(x, y, lags).idxmax() == pd.Timedelta(0)
    assert hy_lead_lag(y, x, lags).idxmax() == pd.Timedelta(0)


def test_lead_lag_recovered_with_async_poisson_data() -> None:
    """Si y sigue a x 30 s (Poisson distintos), maximo en +30 s; invertido, en -30 s."""
    rng = np.random.default_rng(2)
    n = 24 * 3600
    w = np.cumsum(rng.normal(size=n))
    tx = _poisson_times(rng, n, 5.0)
    ty = _poisson_times(rng, n, 8.0)
    ty = ty[ty >= 30]
    x = _observe(w, tx)
    # y(t) = x(t - 30 s): en el instante t se observa el camino de hace 30 s
    y = pd.Series(w[ty - 30], index=T0 + pd.to_timedelta(ty, unit="s"), dtype=float)
    lags = [pd.Timedelta(seconds=s) for s in range(-60, 61, 10)]
    assert hy_lead_lag(x, y, lags).idxmax() == pd.Timedelta(seconds=30)
    assert hy_lead_lag(y, x, lags).idxmax() == pd.Timedelta(seconds=-30)


def test_no_data_outside_common_span_is_used() -> None:
    """Datos de y fuera del tramo comun (antes o despues de x) no cambian el resultado."""
    rng = np.random.default_rng(3)
    secs_x = np.arange(1000, 3000, 7)
    secs_y = np.arange(0, 5000, 11)
    x = pd.Series(
        np.cumsum(rng.normal(size=secs_x.size)), index=T0 + pd.to_timedelta(secs_x, unit="s")
    )
    y = pd.Series(
        np.cumsum(rng.normal(size=secs_y.size)), index=T0 + pd.to_timedelta(secs_y, unit="s")
    )
    for lag in (pd.Timedelta(0), pd.Timedelta(seconds=20), pd.Timedelta(seconds=-20)):
        lo, hi = x.index[0] + lag, x.index[-1] + lag
        # recorte con un punto de margen a cada lado: el tramo comun no cambia
        i0 = max(int(y.index.searchsorted(lo, side="right")) - 1, 0)
        i1 = int(y.index.searchsorted(hi, side="left"))
        y_cut = y.iloc[i0 : i1 + 1]
        assert hy_correlation(x, y, lag) == pytest.approx(hy_correlation(x, y_cut, lag), abs=1e-12)
        # valores futuros distintos tras el final del tramo: mismo resultado
        y_alt = y.copy()
        y_alt[y_alt.index > hi] = rng.normal(size=int((y_alt.index > hi).sum())) * 100
        assert hy_correlation(x, y_alt, lag) == pytest.approx(hy_correlation(x, y, lag), abs=1e-12)


def test_lead_lag_empty_lags_gives_empty_series() -> None:
    """Sin retardos devuelve una Serie vacia."""
    x = _series([0, 2, 4, 6], [0, 1, 3, 4])
    y = _series([0, 3, 6], [0, 2, 3])
    out = hy_lead_lag(x, y, [])
    assert isinstance(out, pd.Series)
    assert out.empty


def test_negative_lag_mirrors_swapped_series() -> None:
    """corr(x, y, -theta) == corr(y, x, +theta)."""
    rng = np.random.default_rng(4)
    xs = np.sort(rng.choice(np.arange(0, 800), size=60, replace=False))
    ys = np.sort(rng.choice(np.arange(0, 800), size=50, replace=False))
    x = _series(xs.tolist(), np.cumsum(rng.normal(size=60)).tolist())
    y = _series(ys.tolist(), np.cumsum(rng.normal(size=50)).tolist())
    for s in (5, 13, 40):
        theta = pd.Timedelta(seconds=s)
        assert hy_correlation(x, y, -theta) == pytest.approx(hy_correlation(y, x, theta), abs=1e-12)
