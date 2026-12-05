"""Tests basicos de `cross_correlation` (MIAX-061)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from miax.features.correlation import raw_correlation
from miax.graph import cross_correlation, lag_sweep
from miax.graph.lead_lag import lagged_cross_correlation
from tests.unit.leakage import perturb_after


def _pair(n: int = 3000, lag: int = 3) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(61)
    index = pd.date_range("2024-01-01", periods=n, freq="min")
    x = pd.Series(rng.standard_normal(n), index=index)
    y = 0.6 * x.shift(lag) + 0.5 * pd.Series(rng.standard_normal(n), index=index)
    return x, y.fillna(0.0)


def test_x_leads_y_peaks_at_positive_lag() -> None:
    """La serie x adelanta a y 3 pasos: el maximo esta en +3."""
    x, y = _pair()
    got = cross_correlation(x, y, 6, min_obs=100)
    assert got.index.name == "lag" and list(got.index) == list(range(-6, 7))
    assert int(got.abs().idxmax()) == 3


def test_swapped_peaks_at_negative_lag() -> None:
    """Con x e y intercambiadas el maximo esta en -3."""
    x, y = _pair()
    got = cross_correlation(y, x, 6, min_obs=100)
    assert int(got.abs().idxmax()) == -3


def _gappy_pair(n: int = 1500) -> tuple[pd.Series, pd.Series]:
    x, y = _pair(n)
    rng = np.random.default_rng(7)
    x = x.mask(rng.random(n) < 0.1)
    y = y.mask(rng.random(n) < 0.1)
    return x, y


def test_negative_coefficient() -> None:
    """Una relacion inversa da el maximo en +3 con valor negativo."""
    x, y = _pair()
    got = cross_correlation(x, -y, 6, min_obs=100)
    assert int(got.abs().idxmax()) == 3
    assert got.loc[3] < 0


def test_matches_pandas_reference_with_nan_gaps() -> None:
    """Con huecos NaN cada retardo coincide con pandas por pares completos (NaN no es 0)."""
    x, y = _gappy_pair()
    max_lag, min_obs = 5, 100
    got = cross_correlation(x, y, max_lag, min_obs=min_obs)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            ref = x.shift(lag).corr(y, min_periods=min_obs)
        else:
            ref = y.shift(-lag).corr(x, min_periods=min_obs)
        assert got.loc[lag] == pytest.approx(ref, abs=1e-10)


def test_lag_zero_matches_raw_correlation() -> None:
    """El retardo 0 coincide con `raw_correlation`."""
    x, y = _gappy_pair()
    frame = pd.DataFrame({"x": x, "y": y})
    got = cross_correlation(x, y, 2, min_obs=100)
    ref = raw_correlation(frame, min_periods=100).loc["x", "y"]
    assert got.loc[0] == pytest.approx(ref, abs=1e-10)


def test_consistent_with_lagged_cross_correlation() -> None:
    """Coincide con `lagged_cross_correlation` en +l y -l."""
    x, y = _gappy_pair()
    frame = pd.DataFrame({"x": x, "y": y})
    got = cross_correlation(x, y, 4, min_obs=100)
    for lag in range(1, 5):
        mat = lagged_cross_correlation(frame, lag, min_obs=100)
        assert got.loc[lag] == pytest.approx(mat[0, 1], abs=1e-12)
        assert got.loc[-lag] == pytest.approx(mat[1, 0], abs=1e-12)


def test_constant_series_is_nan() -> None:
    """Una serie constante da NaN en todos los retardos."""
    x, y = _pair()
    got = cross_correlation(x * 0.0 + 1.0, y, 3, min_obs=100)
    assert got.isna().all()


def test_min_obs_boundary() -> None:
    """Con menos de min_obs pares sale NaN y justo en min_obs sale valor."""
    x, y = _pair(n=200)
    got = cross_correlation(x, y, 3, min_obs=200)
    assert not np.isnan(got.loc[0])  # 200 pares
    assert got.drop(0).isna().all()  # 199 o menos
    assert not np.isnan(cross_correlation(x, y, 3, min_obs=197).loc[3])  # justo 197 pares
    assert np.isnan(cross_correlation(x, y, 3, min_obs=198).loc[3])


def test_max_lag_zero_single_value() -> None:
    """Con max_lag=0 sale un solo valor, la correlacion contemporanea."""
    x, y = _pair()
    got = cross_correlation(x, y, 0, min_obs=100)
    assert list(got.index) == [0] and len(got) == 1
    assert got.loc[0] == pytest.approx(x.corr(y), abs=1e-10)


def test_different_index_raises() -> None:
    """Indices distintos dan ValueError."""
    x, y = _pair()
    with pytest.raises(ValueError):
        cross_correlation(x, y.shift(freq="min"), 3, min_obs=100)


def test_irregular_index_raises() -> None:
    """Un indice con hueco temporal da ValueError."""
    x, y = _pair()
    keep = x.index.delete(100)
    with pytest.raises(ValueError):
        cross_correlation(x.loc[keep], y.loc[keep], 3, min_obs=100)


def test_non_temporal_index_raises() -> None:
    """Un indice no temporal da ValueError."""
    x, y = _pair()
    with pytest.raises(ValueError):
        cross_correlation(x.reset_index(drop=True), y.reset_index(drop=True), 3, min_obs=100)


def test_invalid_params_raise() -> None:
    """max_lag negativo, max_lag >= len y min_obs < 2 dan ValueError."""
    x, y = _pair(n=50)
    with pytest.raises(ValueError):
        cross_correlation(x, y, -1, min_obs=10)
    with pytest.raises(ValueError):
        cross_correlation(x, y, 50, min_obs=10)
    with pytest.raises(ValueError):
        cross_correlation(x, y, 3, min_obs=1)


def test_no_lookahead() -> None:
    """Perturbar todo lo posterior al corte no cambia el resultado calculado hasta el corte."""
    x, y = _gappy_pair(2000)
    frame = pd.DataFrame({"x": x, "y": y})
    cut = frame.index[1200]
    bad = perturb_after(frame, cut)
    assert not bad.equals(frame)
    before = cross_correlation(frame["x"].iloc[:1200], frame["y"].iloc[:1200], 5, min_obs=100)
    after = cross_correlation(bad["x"].iloc[:1200], bad["y"].iloc[:1200], 5, min_obs=100)
    pd.testing.assert_series_equal(before, after, check_exact=True)
    # Control: el resultado con el futuro incluido si cambia, asi que la perturbacion es real.
    full = cross_correlation(bad["x"], bad["y"], 5, min_obs=100)
    assert not full.equals(cross_correlation(x, y, 5, min_obs=100))


def _four_coins(n: int = 4000) -> pd.DataFrame:
    rng = np.random.default_rng(62)
    index = pd.date_range("2024-01-01", periods=n, freq="min")
    df = pd.DataFrame(rng.standard_normal((n, 4)), index=index, columns=list("ABCD"))
    df["B"] = 0.7 * df["A"].shift(2).fillna(0.0) + 0.5 * df["B"]
    df["D"] = 0.7 * df["C"].shift(4).fillna(0.0) + 0.5 * df["D"]
    return df


def test_lag_sweep_shape_and_injected_links() -> None:
    """Forma (N, N, L) y los enlaces A->B (2) y C->D (4) destacan."""
    sweep = lag_sweep(_four_coins(), max_lag=5, min_obs=100)
    assert sweep.corr.shape == (4, 4, 5) and sweep.n_obs.shape == (4, 4, 5)
    assert sweep.symbols == list("ABCD") and list(sweep.lags) == [1, 2, 3, 4, 5]
    assert sweep.corr[0, 1, 1] > 0.5 and sweep.corr[2, 3, 3] > 0.5
    off = sweep.corr.copy()
    off[0, 1, 1] = off[2, 3, 3] = 0.0
    assert np.abs(off[~np.eye(4, dtype=bool)]).max() < 0.1
    assert len(sweep.to_frame()) == 4 * 4 * 5
    assert list(sweep.to_frame().columns) == ["leader", "follower", "lag", "corr", "n_obs"]


def _gappy_coins(n: int = 1500) -> pd.DataFrame:
    df = _four_coins(n)
    rng = np.random.default_rng(11)
    return df.mask(rng.random(df.shape) < 0.1)


def test_sweep_matches_cross_correlation_and_lagged_matrix() -> None:
    """Cada casilla (con diagonal) coincide con `cross_correlation` y `lagged_cross_correlation`."""
    frame = _gappy_coins()
    max_lag, min_obs = 4, 100
    sweep = lag_sweep(frame, max_lag=max_lag, min_obs=min_obs)
    for k, lag in enumerate(sweep.lags):
        mat = lagged_cross_correlation(frame, int(lag), min_obs=min_obs)
        np.testing.assert_allclose(sweep.corr[:, :, k], mat, atol=1e-12, equal_nan=True)
    for i, a in enumerate(frame.columns):
        for j, b in enumerate(frame.columns):
            ref = cross_correlation(frame[a], frame[b], max_lag, min_obs=min_obs)
            for k, lag in enumerate(sweep.lags):
                assert sweep.corr[i, j, k] == pytest.approx(
                    ref.loc[int(lag)], abs=1e-12, nan_ok=True
                )
    assert not np.isnan(sweep.corr[0, 0, 0])


def test_n_obs_matches_manual_count_with_gaps() -> None:
    """`n_obs` coincide con el conteo a mano de pares completos."""
    frame = _gappy_coins()
    sweep = lag_sweep(frame, max_lag=3, min_obs=100)
    for i, a in enumerate(frame.columns):
        for j, b in enumerate(frame.columns):
            for k, lag in enumerate(sweep.lags):
                expected = int((frame[a].shift(int(lag)).notna() & frame[b].notna()).sum())
                assert sweep.n_obs[i, j, k] == expected
    assert sweep.n_obs.dtype == np.int64


def test_below_min_obs_is_nan_but_n_obs_is_real() -> None:
    """Con `n_obs < min_obs` la correlacion es NaN y `n_obs` conserva el conteo real."""
    frame = _four_coins(300)
    sweep = lag_sweep(frame, max_lag=2, min_obs=299)
    assert sweep.n_obs[0, 1, 0] == 299 and not np.isnan(sweep.corr[0, 1, 0])
    assert sweep.n_obs[0, 1, 1] == 298 and np.isnan(sweep.corr[0, 1, 1])
    assert np.isnan(sweep.corr[sweep.n_obs < 299]).all()
    assert (sweep.n_obs > 0).all()


def test_constant_and_all_nan_coin() -> None:
    """Moneda constante o toda NaN: su fila y su columna salen NaN; la toda NaN con n_obs 0."""
    frame = _four_coins(500)
    frame["B"] = 1.0
    frame["C"] = np.nan
    sweep = lag_sweep(frame, max_lag=3, min_obs=50)
    for idx in (1, 2):
        assert np.isnan(sweep.corr[idx, :, :]).all() and np.isnan(sweep.corr[:, idx, :]).all()
        assert (sweep.n_obs[idx, :, :] == 0).all() and (sweep.n_obs[:, idx, :] == 0).all()
    assert not np.isnan(sweep.corr[0, 0, :]).any() and not np.isnan(sweep.corr[3, 3, :]).any()


def test_to_frame_rows_and_dtypes() -> None:
    """`to_frame` reproduce `corr[i, j, k]` y `n_obs[i, j, k]` con sus simbolos y tipos."""
    sweep = lag_sweep(_gappy_coins(800), max_lag=3, min_obs=50)
    out = sweep.to_frame()
    assert out["lag"].dtype == np.int64
    assert out["corr"].dtype == np.float64
    assert out["n_obs"].dtype == np.int64
    for i, j, k in [(0, 1, 1), (2, 3, 2), (3, 0, 0), (1, 1, 2)]:
        row = out[
            (out["leader"] == sweep.symbols[i])
            & (out["follower"] == sweep.symbols[j])
            & (out["lag"] == sweep.lags[k])
        ]
        assert len(row) == 1
        assert row["corr"].iloc[0] == sweep.corr[i, j, k]
        assert row["n_obs"].iloc[0] == sweep.n_obs[i, j, k]
    assert out.groupby(["leader", "follower", "lag"]).size().eq(1).all()


def test_sweep_invalid_inputs_raise() -> None:
    """Parametros o datos invalidos dan ValueError."""
    frame = _four_coins(100)
    with pytest.raises(ValueError):
        lag_sweep(frame, max_lag=0, min_obs=10)
    with pytest.raises(ValueError):
        lag_sweep(frame, max_lag=2, min_obs=1)
    with pytest.raises(ValueError):
        lag_sweep(frame.rename(columns={"B": "A"}), max_lag=2, min_obs=10)
    with pytest.raises(ValueError):
        lag_sweep(frame.drop(frame.index[10]), max_lag=2, min_obs=10)
    with pytest.raises(ValueError):
        lag_sweep(frame.reset_index(drop=True), max_lag=2, min_obs=10)
    with pytest.raises(ValueError):
        lag_sweep(frame, max_lag=100, min_obs=10)
    with pytest.raises(ValueError):
        lag_sweep(frame, max_lag=150, min_obs=10)


def test_sweep_no_lookahead() -> None:
    """Perturbar lo posterior al corte no cambia el barrido calculado con datos hasta el corte."""
    frame = _gappy_coins(2000)
    cut = frame.index[1200]
    bad = perturb_after(frame, cut)
    assert not bad.equals(frame)
    before = lag_sweep(frame.iloc[:1200], max_lag=5, min_obs=100)
    after = lag_sweep(bad.iloc[:1200], max_lag=5, min_obs=100)
    np.testing.assert_array_equal(before.corr, after.corr)
    np.testing.assert_array_equal(before.n_obs, after.n_obs)
    # Control: con el futuro incluido el resultado si cambia, asi que la perturbacion es real.
    full = lag_sweep(bad, max_lag=5, min_obs=100)
    ref = lag_sweep(frame, max_lag=5, min_obs=100)
    assert not np.array_equal(full.corr, ref.corr, equal_nan=True)
