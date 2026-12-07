"""Tests basicos de `lead_lag_pvalues` (MIAX-064)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from miax.graph import (
    lag_sweep,
    lead_lag_pvalues,
    placebo_calibration,
    scale_by_past_volatility,
    select_peak_lags,
)
from miax.graph.lead_lag import LagBlocks, standardize
from miax.graph.significance import null_shifts
from tests.unit.leakage import perturb_after

# vol_window=None: estos tests prueban el nulo y no el escalado por volatilidad.
KW = {"n_shifts": 199, "min_shift_rows": 200, "min_obs": 100, "vol_window": None}


def _ar1_panel(seed: int, n: int = 6000, link: bool = False) -> pd.DataFrame:
    """8 series AR(1) independientes con autocorrelacion de 0 a 0,6 y huecos; `link`: A -> B."""
    rng = np.random.default_rng(seed)
    phis = np.linspace(0.0, 0.6, 8)
    eps = rng.standard_normal((n, 8))
    x = np.zeros((n, 8))
    for t in range(1, n):
        x[t] = phis * x[t - 1] + eps[t]
    if link:
        x[2:, 1] += 0.5 * x[:-2, 0]
    frame = pd.DataFrame(
        x, index=pd.date_range("2024-01-01", periods=n, freq="min"), columns=list("ABCDEFGH")
    )
    return frame.mask(rng.random(frame.shape) < 0.05)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_calibration_independent_series(seed: int) -> None:
    """Con series independientes (con autocorrelacion) el p-valor no se concentra abajo."""
    out = lead_lag_pvalues(_ar1_panel(seed), **KW)
    p = out["p_value"].to_numpy()
    assert len(p) == 56 and np.isfinite(p).all()
    assert 0.01 <= (p < 0.1).mean() <= 0.25
    # El KS supone p independientes y los pares comparten series: umbral laxo.
    assert stats.kstest(p, "uniform").pvalue > 0.001


def test_injected_link_is_significant() -> None:
    """El enlace A -> B a retardo 2 tiene el p minimo y el resto de pares no."""
    pooled = lead_lag_pvalues(_ar1_panel(5, link=True), **KW)
    row = pooled[(pooled.leader == "A") & (pooled.follower == "B")].iloc[0]
    assert row["lag"] == 2
    assert row["p_value"] <= 2 / (row["n_null"] + 1)
    rest = pooled.drop(row.name)
    assert (rest["p_value"] > 0.001).all()
    per_pair = lead_lag_pvalues(_ar1_panel(5, link=True), method="per_pair", **KW)
    row = per_pair[(per_pair.leader == "A") & (per_pair.follower == "B")].iloc[0]
    assert row["p_value"] == pytest.approx(1 / (199 + 1))


def test_observed_matches_select_peak_lags() -> None:
    """Las columnas de 063 salen intactas y se anaden stat, null_scale, p_value y n_null."""
    frame = _ar1_panel(6, n=3000)
    out = lead_lag_pvalues(frame, **{**KW, "n_shifts": 20})
    ref = select_peak_lags(lag_sweep(frame, 5, min_obs=100))
    pd.testing.assert_frame_equal(out[list(ref.columns)], ref)
    assert list(out.columns[len(ref.columns) :]) == ["stat", "null_scale", "p_value", "n_null"]
    np.testing.assert_array_equal(out["stat"], ref["corr"].abs())


def test_same_seed_same_pvalues() -> None:
    """Mismo `seed` da los mismos p; otro `seed` los cambia."""
    frame = _ar1_panel(7, n=3000)
    kw = {**KW, "n_shifts": 30}
    a, b = lead_lag_pvalues(frame, **kw), lead_lag_pvalues(frame, **kw)
    pd.testing.assert_frame_equal(a, b)
    assert not a["p_value"].equals(lead_lag_pvalues(frame, seed=1, **kw)["p_value"])


def test_errors() -> None:
    """Parametros invalidos y pocas filas dan `ValueError`."""
    frame = _ar1_panel(8, n=3000)
    with pytest.raises(ValueError, match="method"):
        lead_lag_pvalues(frame, method="x", **KW)
    with pytest.raises(ValueError, match="n_shifts"):
        lead_lag_pvalues(frame, **{**KW, "n_shifts": 0})
    with pytest.raises(ValueError, match="min_shift_rows"):
        lead_lag_pvalues(frame, **{**KW, "min_shift_rows": 5})
    with pytest.raises(ValueError, match="no bastan"):
        lead_lag_pvalues(frame, **{**KW, "min_shift_rows": 2000})


def _iid_panel(seed: int, n: int = 4000, k: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.standard_normal((n, k)),
        index=pd.date_range("2024-01-01", periods=n, freq="min"),
        columns=[f"C{i}" for i in range(k)],
    )


def _linked_panel(seed: int = 11, n: int = 5000) -> pd.DataFrame:
    """Ruido blanco con enlaces C0->C1 (fuerte), C2->C3 (media), C4->C5 (debil), retardo 1 a 3."""
    frame = _iid_panel(seed, n)
    x = frame.to_numpy().copy()
    x[1:, 1] += 0.8 * x[:-1, 0]
    x[2:, 3] += 0.4 * x[:-2, 2]
    x[3:, 5] += 0.15 * x[:-3, 4]
    return pd.DataFrame(x, index=frame.index, columns=frame.columns)


def test_null_shifts_range_unique_deterministic() -> None:
    """Desfases en el rango, sin repetidos, fijos por seed y distintos entre seeds."""
    n_rows, max_lag, lo = 3000, 5, 200
    a = null_shifts(n_rows, max_lag, 100, min_shift_rows=lo, seed=3)
    assert len(a) == 100 and len(set(a.tolist())) == 100
    assert a.min() >= lo and a.max() <= n_rows - max_lag - lo
    np.testing.assert_array_equal(a, null_shifts(n_rows, max_lag, 100, min_shift_rows=lo, seed=3))
    assert not np.array_equal(a, null_shifts(n_rows, max_lag, 100, min_shift_rows=lo, seed=4))


def test_null_shifts_can_use_whole_range() -> None:
    """Pedir exactamente todos los desfases posibles es valido y no repite."""
    out = null_shifts(30, 2, 17, min_shift_rows=6, seed=0)
    assert sorted(out.tolist()) == list(range(6, 23))


def test_null_shifts_errors() -> None:
    """Demasiados desfases, min_shift_rows <= max_lag o pocas filas dan ValueError."""
    with pytest.raises(ValueError, match="n_shifts"):
        null_shifts(30, 2, 18, min_shift_rows=6, seed=0)
    with pytest.raises(ValueError, match="min_shift_rows"):
        null_shifts(3000, 5, 10, min_shift_rows=5, seed=0)
    with pytest.raises(ValueError, match="min_shift_rows"):
        null_shifts(3000, 5, 10, min_shift_rows=3, seed=0)
    with pytest.raises(ValueError, match="no bastan"):
        null_shifts(100, 5, 1, min_shift_rows=60, seed=0)


def test_circular_distance_from_zero_per_lag() -> None:
    """Para todo retardo el desfase efectivo queda a >= min_shift_rows del desfase 0."""
    n_rows, max_lag, lo = 1500, 5, 100
    for seed in range(5):
        shifts = null_shifts(n_rows, max_lag, 200, min_shift_rows=lo, seed=seed)
        for lag in range(1, max_lag + 1):
            length = n_rows - lag
            r = shifts % length
            assert (np.minimum(r, length - r) >= lo).all()


def test_pooled_vs_per_pair_agree() -> None:
    """Los p de ambos metodos ordenan los pares de forma parecida (Spearman alto)."""
    frame = _linked_panel()
    kw = KW
    pooled = lead_lag_pvalues(frame, method="pooled", **kw)
    per_pair = lead_lag_pvalues(frame, method="per_pair", **kw)
    rho = stats.spearmanr(pooled["p_value"], per_pair["p_value"]).statistic
    print(f"spearman pooled vs per_pair: {rho:.3f}")
    assert rho > 0.7
    for lead, fol in [("C0", "C1"), ("C2", "C3")]:
        for table in (pooled, per_pair):
            row = table[(table.leader == lead) & (table.follower == fol)].iloc[0]
            assert row["p_value"] < 0.01


@pytest.mark.parametrize("method", ["pooled", "per_pair"])
def test_nan_pairs_and_pvalue_range(method: str) -> None:
    """Moneda constante o sin datos: p NaN en sus pares; el resto finito y en (0, 1]."""
    frame = _iid_panel(21, n=3000, k=5)
    frame["C3"] = 1.0
    frame["C4"] = np.nan
    out = lead_lag_pvalues(
        frame, method=method, n_shifts=50, min_shift_rows=200, min_obs=100, vol_window=None
    )
    bad = out["leader"].isin(["C3", "C4"]) | out["follower"].isin(["C3", "C4"])
    assert out.loc[bad, "p_value"].isna().all()
    good = out.loc[~bad, "p_value"]
    assert len(good) == 6 and np.isfinite(good).all()
    assert ((good > 0) & (good <= 1)).all()


def test_per_pair_pvalue_granularity() -> None:
    """Con n_shifts=B, p >= 1/(B+1) y es multiplo de 1/(B+1)."""
    b = 40
    out = lead_lag_pvalues(
        _linked_panel(n=3000),
        method="per_pair",
        n_shifts=b,
        min_shift_rows=200,
        min_obs=100,
        vol_window=None,
    )
    p = out["p_value"].to_numpy()
    assert (p >= 1 / (b + 1) - 1e-12).all() and (p <= 1).all()
    k = p * (b + 1)
    np.testing.assert_allclose(k, np.round(k), atol=1e-9)


def test_calibration_with_selection_of_maximum() -> None:
    """Sin relacion, P(p<0.05) se queda cerca de 0,05 con L=1 y con L=5."""
    frac = {}
    for max_lag in (1, 5):
        hits, total = 0, 0
        for seed in (31, 32, 33):
            out = lead_lag_pvalues(
                _iid_panel(seed, n=3000),
                max_lag,
                n_shifts=99,
                min_shift_rows=200,
                min_obs=100,
                vol_window=None,
            )
            hits += int((out["p_value"] < 0.05).sum())
            total += len(out)
        frac[max_lag] = hits / total
    print(f"fraccion p<0.05: {frac}")
    for value in frac.values():
        assert value <= 0.15
    assert frac[5] <= frac[1] + 0.06


def test_no_lookahead_pvalues() -> None:
    """Perturbar el futuro no cambia el resultado sobre las filas anteriores al corte."""
    frame = _linked_panel(n=3000)
    kw = {**KW, "n_shifts": 30}
    cut = frame.index[2000]
    bad = perturb_after(frame, cut)
    assert not bad.equals(frame)
    before = lead_lag_pvalues(frame.iloc[:2000], **kw)
    after = lead_lag_pvalues(bad.iloc[:2000], **kw)
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    # Control: con el futuro incluido el resultado si cambia.
    assert not lead_lag_pvalues(bad, **kw)["p_value"].equals(
        lead_lag_pvalues(frame, **kw)["p_value"]
    )


def test_default_volatility_path_matches_scaled_select_peak_lags() -> None:
    """Con `vol_window=60` por defecto el observado es el de la serie escalada."""
    frame = _ar1_panel(6, n=3000)
    kw = {"n_shifts": 20, "min_shift_rows": 200, "min_obs": 100}
    out = lead_lag_pvalues(frame, **kw)
    ref = select_peak_lags(lag_sweep(scale_by_past_volatility(frame), 5, min_obs=100))
    pd.testing.assert_frame_equal(out[list(ref.columns)], ref)


def test_no_lookahead_pvalues_with_volatility_scaling() -> None:
    """Perturbar el futuro no cambia los p-valores con `vol_window=60`."""
    frame = _linked_panel(n=3000)
    kw = {**KW, "n_shifts": 30, "vol_window": 60}
    bad = perturb_after(frame, frame.index[2000])
    before = lead_lag_pvalues(frame.iloc[:2000], **kw)
    after = lead_lag_pvalues(bad.iloc[:2000], **kw)
    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_small_vol_window_without_min_periods_works() -> None:
    """`vol_window=20` sin `vol_min_periods` no da ValueError."""
    out = lead_lag_pvalues(_iid_panel(43, n=3000), **{**KW, "n_shifts": 20, "vol_window": 20})
    assert len(out) == 56


def test_scale_by_past_volatility_is_causal() -> None:
    """Cambiar el valor en t no altera el escalado de t ni de antes, solo de t+1..t+window."""
    window, t = 20, 100
    frame = _iid_panel(41, n=200, k=3)
    base = scale_by_past_volatility(frame, window, min_periods=10)
    changed = frame.copy()
    changed.iloc[t, 0] = 50.0
    out = scale_by_past_volatility(changed, window, min_periods=10)
    # El valor en t cambia el numerador de t, pero no la volatilidad usada para dividir.
    np.testing.assert_allclose(out.iloc[:t].to_numpy(), base.iloc[:t].to_numpy())
    assert out.iloc[t, 0] / changed.iloc[t, 0] == pytest.approx(base.iloc[t, 0] / frame.iloc[t, 0])
    after = slice(t + 1, t + window + 1)
    assert (out.iloc[after, 0] != base.iloc[after, 0]).all()
    np.testing.assert_allclose(
        out.iloc[t + window + 1 :, 0].to_numpy(), base.iloc[t + window + 1 :, 0].to_numpy()
    )
    pd.testing.assert_frame_equal(out.iloc[:, 1:], base.iloc[:, 1:])


def test_scale_by_past_volatility_zero_vol_is_nan() -> None:
    """Volatilidad 0 o sin historia da NaN, nunca infinito."""
    frame = pd.DataFrame({"A": np.ones(100), "B": np.random.default_rng(0).standard_normal(100)})
    out = scale_by_past_volatility(frame, 20, min_periods=10)
    assert out["A"].isna().all()
    assert out["B"].iloc[:10].isna().all() and out["B"].iloc[10:].notna().all()
    assert not np.isinf(out.to_numpy()).any()


def test_scale_by_past_volatility_errors() -> None:
    """Ventana o min_periods invalidos dan ValueError."""
    frame = _iid_panel(42, n=100, k=2)
    for window, min_periods in [(1, 2), (10, 1), (10, 11)]:
        with pytest.raises(ValueError, match="min_periods"):
            scale_by_past_volatility(frame, window, min_periods=min_periods)


def _common_vol_panel(seed: int, n: int = 30000, k: int = 8) -> pd.DataFrame:
    """Shocks independientes por moneda con una volatilidad comun log-AR(1): sin lead-lag."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n) * 0.04
    log_vol = np.zeros(n)
    for t in range(1, n):
        log_vol[t] = 0.998 * log_vol[t - 1] + shocks[t]
    return pd.DataFrame(
        rng.standard_normal((n, k)) * np.exp(log_vol)[:, None],
        index=pd.date_range("2024-01-01", periods=n, freq="min"),
        columns=[f"C{i}" for i in range(k)],
    )


@pytest.mark.parametrize("seeds", [(1, 2, 3), (4, 5, 6)])
def test_placebo_common_volatility_is_fixed_by_scaling(seeds: tuple[int, ...]) -> None:
    """Con volatilidad comun el nulo circular se infla; escalar por vol. pasada lo corrige."""
    kw = {"n_shifts": 99, "min_shift_rows": 1440, "min_obs": 1000}
    frac = {}
    for vol_window in (None, 60):
        hits, total = 0, 0
        for seed in seeds:
            out = lead_lag_pvalues(_common_vol_panel(seed), 5, vol_window=vol_window, **kw)
            hits += int((out["p_value"] < 0.05).sum())
            total += len(out)
        frac[vol_window] = hits / total
    print(f"placebo volatilidad comun, fraccion p<0.05: {frac}")
    assert frac[None] >= 0.25
    assert frac[60] <= 0.12


def test_lag_sweep_custom_lags_match_default_cells() -> None:
    """`lags=[3, 7]` da las casillas 3 y 7 del barrido 1..7."""
    frame = _iid_panel(50, n=3000, k=4)
    full = lag_sweep(frame, 7, min_obs=100)
    part = lag_sweep(frame, lags=[3, 7], min_obs=100)
    assert part.lags.tolist() == [3, 7]
    np.testing.assert_array_equal(part.corr, full.corr[:, :, [2, 6]])
    np.testing.assert_array_equal(part.n_obs, full.n_obs[:, :, [2, 6]])


@pytest.mark.parametrize("lags", [[], [0, 1], [-1], [3, 3], [5, 2], [1.5, 2.5], [[1, 2], [3, 4]]])
def test_lag_sweep_invalid_lags(lags: list) -> None:
    """Retardos vacios, < 1, repetidos, decrecientes o no enteros dan ValueError."""
    with pytest.raises(ValueError, match="lags"):
        lag_sweep(_iid_panel(51, n=500, k=3), lags=lags, min_obs=100)


def test_lag_sweep_lags_need_more_rows_than_max() -> None:
    """Con tantas filas como el mayor retardo falla."""
    with pytest.raises(ValueError, match="filas"):
        lag_sweep(_iid_panel(52, n=100, k=3), lags=[2, 100], min_obs=50)


def test_pvalues_with_default_lags_match_no_lags() -> None:
    """`lags=[1..5]` equivale a no pasar `lags`."""
    frame = _iid_panel(53, n=3000, k=5)
    kw = {**KW, "n_shifts": 20}
    pd.testing.assert_frame_equal(
        lead_lag_pvalues(frame, **kw), lead_lag_pvalues(frame, lags=[1, 2, 3, 4, 5], **kw)
    )


def _far_link_panel(
    link_lag: int, seed: int = 7, n: int = 6000, n_followers: int = 1
) -> pd.DataFrame:
    """Ruido iid de 6 monedas con enlaces A -> B, C... (`n_followers`) al retardo `link_lag`."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 6))
    for j in range(1, 1 + n_followers):
        x[link_lag:, j] += 0.5 * x[:-link_lag, 0]
    return pd.DataFrame(
        x, index=pd.date_range("2024-01-01", periods=n, freq="min"), columns=list("ABCDEF")
    )


PLACEBO_KW = {"n_shifts": 99, "min_shift_rows": 200, "min_obs": 100, "vol_window": None}


def test_placebo_common_volatility_passes_with_scaling_and_fails_without(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Con volatilidad comun el placebo pasa escalando y salta (con aviso) sin escalar."""
    kw = {"n_shifts": 99, "min_obs": 1000}
    frame = _common_vol_panel(1)
    scaled = placebo_calibration(frame, vol_window=60, **kw)
    assert scaled.passed and scaled.n_pairs == 56
    with caplog.at_level("WARNING"):
        raw = placebo_calibration(frame, vol_window=None, **kw)
    assert not raw.passed
    assert "placebo" in caplog.text


def test_placebo_ignores_short_link_and_detects_far_link() -> None:
    """Un enlace a retardo 2 no contamina el placebo; uno a 63 si."""
    # Medido: lider comun A -> B, C, D; retardo 2 da 2/30 (pasa), retardo 63 da 8/30 (salta).
    short = placebo_calibration(_far_link_panel(2, n_followers=3), **PLACEBO_KW)
    assert short.passed
    far = placebo_calibration(_far_link_panel(63, n_followers=3), **PLACEBO_KW)
    assert not far.passed
    row = far.table[(far.table.leader == "A") & (far.table.follower == "B")].iloc[0]
    assert row["lag"] == 63 and row["p_value"] < 0.05


def test_placebo_thresholds_and_determinism() -> None:
    """Los umbrales se respetan, el resultado es determinista y los errores saltan."""
    frame = _far_link_panel(63)
    a = placebo_calibration(frame, max_fraction=0.9, **PLACEBO_KW)
    b = placebo_calibration(frame, max_fraction=0.9, **PLACEBO_KW)
    assert a.fraction == b.fraction and a.passed and a.alpha == 0.05 and a.max_fraction == 0.9
    assert a.fraction == pytest.approx((a.table["p_value"] < 0.05).mean())
    strict = placebo_calibration(frame, max_fraction=0.01, **PLACEBO_KW)
    assert not strict.passed
    for kwargs in ({"alpha": 0.0}, {"alpha": 1.0}, {"max_fraction": 0.0}, {"max_fraction": 1.0}):
        with pytest.raises(ValueError):
            placebo_calibration(frame, **kwargs, **PLACEBO_KW)
    with pytest.raises(ValueError, match="finito"):
        placebo_calibration(frame, **{**PLACEBO_KW, "min_obs": 10_000})


def test_lag_sweep_generator_lags_error_message_keeps_values() -> None:
    """Un generador invalido no se consume antes del mensaje de error."""
    with pytest.raises(ValueError, match=r"lags.*\[0, 1\]"):
        lag_sweep(_iid_panel(54, n=500, k=3), lags=(v for v in [0, 1]), min_obs=100)


def test_placebo_per_pair_runs() -> None:
    """El placebo con `method="per_pair"` devuelve una fraccion valida sobre todos los pares."""
    kw = {**PLACEBO_KW, "n_shifts": 49}
    out = placebo_calibration(_far_link_panel(2), method="per_pair", **kw)
    assert out.n_pairs == 30 and 0.0 <= out.fraction <= 1.0
    assert out.fraction == pytest.approx((out.table["p_value"] < out.alpha).mean())


def test_no_lookahead_pvalues_far_lags_and_placebo() -> None:
    """Con retardos 61..65 perturbar el futuro no cambia lo calculado sobre el pasado."""
    frame = _far_link_panel(63, n=4000, n_followers=3)
    bad = perturb_after(frame, frame.index[3000])
    assert not bad.equals(frame)
    kw = {**PLACEBO_KW, "n_shifts": 30, "min_obs": 100}
    lags = [61, 62, 63, 64, 65]
    pd.testing.assert_frame_equal(
        lead_lag_pvalues(frame.iloc[:3000], lags=lags, **kw),
        lead_lag_pvalues(bad.iloc[:3000], lags=lags, **kw),
        check_exact=True,
    )
    a = placebo_calibration(frame.iloc[:3000], **kw)
    b = placebo_calibration(bad.iloc[:3000], **kw)
    assert a.fraction == b.fraction
    pd.testing.assert_frame_equal(a.table, b.table, check_exact=True)
    # Control: con el futuro incluido el resultado si cambia.
    assert not lead_lag_pvalues(bad, lags=lags, **kw)["p_value"].equals(
        lead_lag_pvalues(frame, lags=lags, **kw)["p_value"]
    )


def test_circular_distance_from_zero_far_lags() -> None:
    """Para los retardos 61..65 el desfase efectivo queda a >= min_shift_rows del 0."""
    n_rows, max_lag, lo = 6000, 65, 1440
    for seed in range(5):
        shifts = null_shifts(n_rows, max_lag, 199, min_shift_rows=lo, seed=seed)
        for lag in range(61, 66):
            length = n_rows - lag
            r = shifts % length
            assert (np.minimum(r, length - r) >= lo).all()


def _engine_blocks(lags: tuple[int, ...], n: int = 700) -> tuple[list[LagBlocks], int]:
    """Bloques con huecos NaN, una moneda constante y una vacia, para comparar motores."""
    frame = _iid_panel(3, n=n, k=6)
    frame.iloc[100:130, 0] = np.nan
    frame = frame.mask(np.random.default_rng(4).random(frame.shape) < 0.03)
    frame["C4"] = 1.0
    frame["C5"] = np.nan
    z, mask = standardize(frame.to_numpy(dtype="float64"))
    return [LagBlocks(z, mask, lag) for lag in lags], frame.shape[1]


@pytest.mark.parametrize("pair_block", [1, 4, 8])
def test_fft_null_equals_direct_null(pair_block: int) -> None:
    """El nulo por FFT coincide con el directo (1e-9), con retardos cercanos y lejanos."""
    from miax.graph.significance import _null_peaks, _null_peaks_fft

    blocks, n = _engine_blocks((1, 2, 5, 61, 65))
    shifts = null_shifts(700, 65, 25, min_shift_rows=100, seed=2)
    direct = _null_peaks(blocks, shifts, n, 50)
    fast = _null_peaks_fft(blocks, shifts, n, 50, pair_block)
    assert np.isnan(direct).any() and np.isfinite(direct).any()
    np.testing.assert_array_equal(np.isnan(fast), np.isnan(direct))
    np.testing.assert_allclose(fast, direct, atol=1e-9, equal_nan=True)


def test_fft_shift_sign_convention_matches_roll() -> None:
    """Cada desfase s de la FFT equivale a `np.roll(past, s)` en la suma cruzada."""
    from scipy import fft as scipy_fft

    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(11), rng.standard_normal(11)
    r = scipy_fft.irfft(np.conj(scipy_fft.rfft(x)) * scipy_fft.rfft(y), n=11)
    for s in range(11):
        assert r[s] == pytest.approx(float(np.roll(x, s) @ y))


@pytest.mark.parametrize("method", ["pooled", "per_pair"])
def test_engine_fft_gives_same_pvalues(method: str) -> None:
    """`engine="fft"` y `"direct"` dan la misma tabla (p, escala y conteos)."""
    frame = _ar1_panel(9, n=3000)
    kw = {**KW, "n_shifts": 30, "method": method}
    direct = lead_lag_pvalues(frame, **kw)
    fast = lead_lag_pvalues(frame, engine="fft", **kw)
    pd.testing.assert_frame_equal(direct, fast, rtol=1e-8, atol=1e-10)


def test_engine_unknown_raises() -> None:
    """Un motor desconocido da `ValueError`."""
    with pytest.raises(ValueError, match="engine"):
        lead_lag_pvalues(_ar1_panel(8, n=3000), engine="gpu", **KW)


def test_compare_pvalue_methods_on_linked_panel() -> None:
    """Con enlaces, `pooled` y exacto coinciden dentro de la tolerancia."""
    from miax.graph import compare_pvalue_methods

    res = compare_pvalue_methods(
        _linked_panel(n=4000),
        n_shifts_exact=499,
        n_shifts_pooled=199,
        min_shift_rows=200,
        min_obs=100,
        vol_window=None,
    )
    assert res.passed and res.spearman >= 0.9
    assert list(res.table.columns) == ["leader", "follower", "p_pooled", "p_exact"]
    assert len(res.table) == 56
    assert 0 <= res.fraction_01_exact <= res.fraction_05_exact <= 1
    strict = compare_pvalue_methods(
        _linked_panel(n=4000),
        n_shifts_exact=499,
        min_spearman=1.0,
        max_fraction_gap=0.0,
        min_shift_rows=200,
        min_obs=100,
        vol_window=None,
    )
    # Con 499 vs 199 desfases la concordancia no es exacta: el umbral estricto no se cumple.
    assert strict.spearman < 1.0
    assert strict.passed is False
    assert strict.min_spearman == 1.0 and strict.max_fraction_gap == 0.0


CMP_KW = {"min_shift_rows": 200, "min_obs": 100, "vol_window": None}


def test_pair_block_invalid_raises() -> None:
    """`pair_block < 1` da ValueError en el nulo FFT y en `lead_lag_pvalues`."""
    from miax.graph.significance import _null_peaks_fft

    blocks, n = _engine_blocks((1, 2))
    shifts = null_shifts(700, 2, 5, min_shift_rows=100, seed=2)
    with pytest.raises(ValueError, match="pair_block"):
        _null_peaks_fft(blocks, shifts, n, 50, 0)
    with pytest.raises(ValueError, match="pair_block"):
        lead_lag_pvalues(_iid_panel(8, n=3000, k=3), engine="fft", pair_block=0, **KW)


def test_placebo_unknown_engine_raises() -> None:
    """Un motor invalido en el placebo da ValueError."""
    with pytest.raises(ValueError, match="engine"):
        placebo_calibration(_far_link_panel(2), engine="gpu", **PLACEBO_KW)


def test_placebo_fft_equals_direct() -> None:
    """El placebo con `engine="fft"` da la misma fraccion y tabla que con `"direct"`."""
    frame = _far_link_panel(63, n=4000, n_followers=3)
    kw = {**PLACEBO_KW, "n_shifts": 30}
    direct = placebo_calibration(frame, engine="direct", **kw)
    fast = placebo_calibration(frame, engine="fft", **kw)
    assert direct.fraction == fast.fraction and direct.n_pairs == fast.n_pairs
    assert direct.passed == fast.passed
    pd.testing.assert_frame_equal(direct.table, fast.table, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("method", ["pooled", "per_pair"])
def test_no_lookahead_pvalues_fft_engine(method: str) -> None:
    """Con `engine="fft"` perturbar el futuro no cambia lo calculado sobre el pasado."""
    frame = _linked_panel(n=3000)
    kw = {**KW, "n_shifts": 30, "engine": "fft", "method": method}
    bad = perturb_after(frame, frame.index[2000])
    assert not bad.equals(frame)
    before = lead_lag_pvalues(frame.iloc[:2000], **kw)
    after = lead_lag_pvalues(bad.iloc[:2000], **kw)
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    # Control: con el futuro incluido el resultado si cambia.
    assert not lead_lag_pvalues(bad, **kw)["p_value"].equals(
        lead_lag_pvalues(frame, **kw)["p_value"]
    )


def test_no_lookahead_compare_pvalue_methods() -> None:
    """Perturbar el futuro no cambia la comparacion calculada sobre el pasado."""
    from miax.graph import compare_pvalue_methods

    frame = _linked_panel(n=3000)
    kw = {"n_shifts_exact": 40, "n_shifts_pooled": 20, **CMP_KW}
    bad = perturb_after(frame, frame.index[2000])
    assert not bad.equals(frame)
    before = compare_pvalue_methods(frame.iloc[:2000], **kw)
    after = compare_pvalue_methods(bad.iloc[:2000], **kw)
    pd.testing.assert_frame_equal(before.table, after.table, check_exact=True)
    assert before.spearman == after.spearman
    assert before.n_agree_01 == after.n_agree_01
    # Control: con el futuro incluido la tabla si cambia.
    full = compare_pvalue_methods(bad, **kw)
    assert not full.table["p_exact"].equals(compare_pvalue_methods(frame, **kw).table["p_exact"])


def test_compare_pvalue_methods_errors() -> None:
    """Umbrales fuera de rango y menos de 3 pares comparables dan ValueError."""
    from miax.graph import compare_pvalue_methods

    frame = _iid_panel(61, n=3000, k=4)
    kw = {"n_shifts_exact": 20, "n_shifts_pooled": 20, **CMP_KW}
    for bad_kw in ({"min_spearman": 1.5}, {"min_spearman": -1.5}, {"max_fraction_gap": -0.1}):
        with pytest.raises(ValueError):
            compare_pvalue_methods(frame, **bad_kw, **kw)
    with pytest.raises(ValueError, match="comparar"):
        compare_pvalue_methods(frame[["C0", "C1"]], **kw)


def test_compare_pvalue_methods_agree_counts_match_pairs() -> None:
    """n_agree_01 + n_disagree_01 es el numero de pares comparados (sin los NaN)."""
    from miax.graph import compare_pvalue_methods

    frame = _iid_panel(62, n=3000, k=5)
    frame["C4"] = np.nan
    res = compare_pvalue_methods(frame, n_shifts_exact=60, n_shifts_pooled=40, **CMP_KW)
    both = res.table.dropna(subset=["p_pooled", "p_exact"])
    assert len(both) == 12 and len(res.table) == 20
    assert res.n_agree_01 + res.n_disagree_01 == len(both)
    expected = int(((both["p_pooled"] < 0.01) != (both["p_exact"] < 0.01)).sum())
    assert res.n_disagree_01 == expected


def test_correlation_from_sums_by_hand() -> None:
    """Correlacion +1 y -1 a mano; n < min_obs o varianza 0 dan NaN y mascara falsa."""
    from miax.graph.lead_lag import correlation_from_sums

    x = np.array([1.0, 2.0, 3.0, 4.0])

    def sums(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, ...]:
        return tuple(np.array(v) for v in (len(a), a.sum(), a @ a, b.sum(), b @ b, a @ b))

    corr, valid = correlation_from_sums(*sums(x, 2 * x), 4)
    assert valid and corr == pytest.approx(1.0)
    corr, valid = correlation_from_sums(*sums(x, 10 - x), 4)
    assert valid and corr == pytest.approx(-1.0)
    # Caso no trivial contra `np.corrcoef`.
    y = np.array([1.0, 3.0, 2.0, 5.0])
    corr, _ = correlation_from_sums(*sums(x, y), 4)
    assert corr == pytest.approx(np.corrcoef(x, y)[0, 1])
    corr, valid = correlation_from_sums(*sums(x, 2 * x), 5)
    assert np.isnan(corr) and not valid
    corr, valid = correlation_from_sums(*sums(x, np.ones(4)), 4)
    assert np.isnan(corr) and not valid
