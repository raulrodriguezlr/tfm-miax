"""Tests del estudio del embargo (MIAX-133): fuga, calculo, regla, estudio y CLI, sin red."""

from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import miax.eval.__main__ as cli
import miax.eval.embargo_study as es
from miax.eval.embargo_study import (
    ACF_COLUMNS,
    DECISION_COLUMNS,
    DEFAULT_GAPS,
    DEFAULT_HORIZONS,
    FIT_WINDOWS,
    GAP_COLUMNS,
    SPANS,
    EmbargoResult,
    answer_autocorrelation,
    decide_embargo,
    default_lags,
    embargo_verdict,
    gap_scores,
    study_embargo,
    write_embargo_tables,
)
from miax.eval.prune_study import CALIBRATION_TESTS
from miax.models import FoldDataset
from miax.utils.folds import DEFAULT_PURGE, WALK_FORWARD_TESTS
from tests.unit.synthetic_fold import step_of, zero_fold

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
TEST = "2022-04-01"


def _dataset(
    test: str = TEST,
    horizon: str = "1h",
    *,
    train_days: int = 60,
    test_days: int = 10,
    n_coins: int = 6,
    seed: int = 0,
) -> FoldDataset:
    """Fold sintetico pequeno con dos features y una respuesta que depende de ellas."""
    start = pd.Timestamp(test, tz="UTC")
    begin, end = start - train_days * DAY, start + test_days * DAY
    times = pd.date_range(begin, end, freq=step_of(horizon), inclusive="left").as_unit("ms")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(times), n_coins, 2)).astype("float32")
    y = 0.3 * x[..., 0] - 0.1 * x[..., 1] + rng.normal(size=(len(times), n_coins))
    y += np.linspace(-0.5, 0.5, n_coins)
    return FoldDataset(
        fold=f"{start:%Y-%m-%d}",
        horizon=horizon,
        symbols=tuple(f"C{k}" for k in range(n_coins)),
        features=("residual", "realized_vol"),
        times=times,
        x=x,
        y=np.ascontiguousarray(y),
        train_start=begin,
        test_start=start,
        test_end=end,
    )


def _with(dataset: FoldDataset, rows: np.ndarray, *, x: bool = False, seed: int = 1) -> FoldDataset:
    """Copia del fold con `y` (y `x` si se pide) alterados en `rows`."""
    rng = np.random.default_rng(seed)
    new_y = dataset.y.copy()
    new_y[rows] = rng.normal(3.0, 5.0, new_y[rows].shape)
    new_x = dataset.x.copy()
    if x:
        new_x[rows] = rng.normal(2.0, 4.0, new_x[rows].shape).astype("float32")
    return replace(dataset, x=new_x, y=new_y)


def _spy_fits(monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """Guarda `(filas de ajuste, prediccion)` de cada ajuste de `gap_scores`."""
    calls: list[tuple[np.ndarray, np.ndarray]] = []
    original = es._fit_predict

    def spy(
        dataset: FoldDataset, fit: np.ndarray, test: np.ndarray, eligible: np.ndarray
    ) -> np.ndarray:
        pred = original(dataset, fit, test, eligible)
        calls.append((fit.copy(), pred.copy()))
        return pred

    monkeypatch.setattr(es, "_fit_predict", spy)
    return calls


def _spy_betas(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    """Guarda los coeficientes de cada llamada a `lstsq`."""
    betas: list[np.ndarray] = []
    original = np.linalg.lstsq

    def spy(*args: object, **kwargs: object) -> tuple:
        out = original(*args, **kwargs)
        betas.append(out[0].copy())
        return out

    monkeypatch.setattr(np.linalg, "lstsq", spy)
    return betas


def _since(dataset: FoldDataset, moment: pd.Timestamp) -> np.ndarray:
    return np.asarray(dataset.times >= moment)


# --- Antifuga ---


def test_leak_acf_ignores_test_and_purged_rows() -> None:
    """Cambiar `x` e `y` desde la franja purgada no cambia la autocorrelacion; el train si."""
    data = _dataset()
    lags = default_lags("1h")
    base = answer_autocorrelation(data, lags, min_obs=50)
    future = _with(data, _since(data, data.test_start - HOUR), x=True)
    pd.testing.assert_frame_equal(base, answer_autocorrelation(future, lags, min_obs=50))
    past = _with(data, ~_since(data, data.test_start - 10 * DAY))
    other = answer_autocorrelation(past, lags, min_obs=50)
    assert not np.allclose(base["direction_abs_median"], other["direction_abs_median"])


def test_leak_coefficients_ignore_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Los coeficientes no cambian al alterar el futuro y si al alterar el train."""
    data = _dataset()
    betas = _spy_betas(monkeypatch)

    def run(dataset: FoldDataset) -> np.ndarray:
        betas.clear()
        gap_scores(dataset)
        return np.vstack(betas)

    base = run(data)
    assert base.shape == (len(DEFAULT_GAPS) * len(FIT_WINDOWS), 2)
    np.testing.assert_array_equal(base, run(_with(data, _since(data, data.test_start), x=True)))
    past = _with(data, ~_since(data, data.test_start - 20 * DAY), x=True)
    assert not np.allclose(base, run(past))


def test_leak_predictions_for_same_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Para las mismas entradas de test, la prediccion no depende del resto del test."""
    data = _dataset()
    calls = _spy_fits(monkeypatch)

    def run(dataset: FoldDataset) -> list[np.ndarray]:
        calls.clear()
        gap_scores(dataset)
        return [pred for _, pred in calls]

    base = run(data)
    only_y = run(_with(data, _since(data, data.test_start)))
    for a, b in zip(base, only_y, strict=True):
        np.testing.assert_array_equal(a, b)
    # `x` e `y` alterados desde el segundo dia: el primero tiene las mismas entradas.
    later = run(_with(data, _since(data, data.test_start + DAY), x=True))
    for a, b in zip(base, later, strict=True):
        np.testing.assert_array_equal(a[:24], b[:24])
    train = run(_with(data, ~_since(data, data.test_start - 20 * DAY)))
    assert all(not np.allclose(a, b) for a, b in zip(base, train, strict=True))


@pytest.mark.parametrize("gap_days", [1, 7, 14])
def test_leak_gap_strip_only_reaches_the_purge(gap_days: int) -> None:
    """Las `y` de la franja del hueco no mueven el IC de ese hueco y si el de la purga."""
    data = _dataset()
    gap = gap_days * DAY
    strip = np.asarray(
        (data.times + gap >= data.test_start) & (data.times + HOUR < data.test_start)
    )
    assert strip.sum() == 24 * gap_days - 1
    base = gap_scores(data)
    other = gap_scores(_with(data, strip))
    same = base["gap_hours"] == 24.0 * gap_days
    pd.testing.assert_frame_equal(base[same], other[same])
    purge = (base["gap_hours"] == 1.0) & (base["span"] != "first_day")
    assert (base.loc[purge, "ic"] != other.loc[purge, "ic"]).all()


@pytest.mark.parametrize("horizon", ["1h", "15m"])
def test_leak_short_window_length_and_end(horizon: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """La ventana de 30 dias mide lo mismo en todos los huecos y acaba antes del hueco."""
    data = zero_fold(pd.Timestamp(TEST, tz="UTC"), horizon)
    calls = _spy_fits(monkeypatch)
    gap_scores(data)
    step = step_of(horizon)
    size = int(30 * DAY / step)
    keys = [(gap, window) for gap in DEFAULT_GAPS for window in FIT_WINDOWS]
    for (gap, window), (fit, _) in zip(keys, calls, strict=True):
        assert data.times[fit[-1]] + max(step, gap) < data.test_start
        assert data.times[fit[-1] + 1] + max(step, gap) >= data.test_start
        assert (np.diff(fit) == 1).all()
        assert len(fit) == size if window == "30d" else fit[0] == 0


@pytest.mark.parametrize("test", [*WALK_FORWARD_TESTS, "2026-01-01", "2021-10-01", "2022-05-01"])
def test_leak_gaps_only_in_calibration(test: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fuera de 2022 los huecos se rechazan antes de cargar nada."""

    def must_not_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(es, "load_fold_dataset", must_not_load)
    monkeypatch.setattr(es, "load_universe", must_not_load)
    with pytest.raises(ValueError, match="calibracion"):
        gap_scores(_dataset(test, train_days=20, test_days=2))
    with pytest.raises(ValueError, match="calibracion"):
        study_embargo(gap_tests=[CALIBRATION_TESTS[0], test])


def test_leak_default_purge_is_one_hour() -> None:
    """La purga por defecto sigue siendo de una hora y es el primer hueco."""
    assert DEFAULT_PURGE == HOUR
    assert DEFAULT_GAPS == (HOUR, DAY, 7 * DAY, 14 * DAY)


# --- Autocorrelacion ---


def _train_y(data: FoldDataset) -> pd.DataFrame:
    return pd.DataFrame(data.y[data.decision_mask("train")])


def test_acf_signal_shows_only_at_its_lag() -> None:
    """Una dependencia inyectada a 6 h sale en 6 h y en ningun otro retardo."""
    data = _dataset(train_days=200)
    noise = np.random.default_rng(3).normal(size=data.y.shape)
    y = noise.copy()
    y[6:] += noise[:-6]
    lags = [pd.Timedelta(hours=h) for h in (2, 5, 6, 7, 12)]
    out = answer_autocorrelation(replace(data, y=y), lags).set_index("lag_minutes")
    assert out.loc[360.0, "direction_abs_median"] == pytest.approx(0.5, abs=0.05)
    assert (out.drop(360.0)["direction_abs_median"] < 0.05).all()
    assert (out["n_coins"] == 6).all()


def test_acf_matches_pandas_with_gaps() -> None:
    """Con huecos coincide con `corr` y `shift` de pandas, moneda a moneda."""
    data = _dataset()
    y = data.y.copy()
    y[np.random.default_rng(4).random(y.shape) < 0.2] = np.nan
    y[100:300, 0] = np.nan
    data = replace(data, y=y)
    frame = _train_y(data)
    lags = default_lags("1h")[:6]
    out = answer_autocorrelation(data, lags, min_obs=10)
    for lag, row in zip(lags, out.itertuples(), strict=True):
        k = int(lag / HOUR)
        direction = [abs(frame[c].corr(frame[c].shift(-k))) for c in frame]
        size = [frame[c].abs().corr(frame[c].abs().shift(-k)) for c in frame]
        assert row.direction_abs_median == pytest.approx(np.median(direction), abs=1e-12)
        assert row.direction_abs_p90 == pytest.approx(np.percentile(direction, 90), abs=1e-12)
        assert row.size_median == pytest.approx(np.median(size), abs=1e-12)


def test_acf_min_obs_is_an_exact_bound() -> None:
    """Una moneda cuenta con `min_obs` pares justos y deja de contar con uno mas."""
    data = _dataset()
    y = data.y.copy()
    y[52:, 0] = np.nan  # 50 pares a 2 h
    data = replace(data, y=y)
    lag = [2 * HOUR]
    assert answer_autocorrelation(data, lag, min_obs=50)["n_coins"].item() == 6
    assert answer_autocorrelation(data, lag, min_obs=51)["n_coins"].item() == 5


def test_acf_constant_and_empty_series_are_nan() -> None:
    """Series constantes, todo `NaN` o un retardo mas largo que el train dan `NaN` sin monedas."""
    data = _dataset(n_coins=1)
    for value in (0.1, np.nan):
        flat = replace(data, y=np.full(data.y.shape, value))
        out = answer_autocorrelation(flat, [2 * HOUR], min_obs=10)
        assert out["n_coins"].item() == 0
        assert out[["direction_abs_median", "direction_abs_p90", "size_median"]].isna().all().all()
    long = answer_autocorrelation(data, [1000 * DAY], min_obs=10)
    assert long["n_coins"].item() == 0 and np.isnan(long["direction_abs_median"].item())


def test_acf_persistent_size_without_direction() -> None:
    """Una magnitud persistente con signo al azar sale en tamano y no en direccion."""
    data = _dataset(train_days=200)
    rng = np.random.default_rng(5)
    level = pd.DataFrame(rng.normal(size=data.y.shape)).ewm(span=200).mean().to_numpy()
    y = np.exp(10 * level) * rng.choice([-1.0, 1.0], data.y.shape)
    out = answer_autocorrelation(replace(data, y=np.ascontiguousarray(y)), [2 * HOUR, DAY])
    assert (out["size_median"] > 0.2).all()
    assert (out["direction_abs_median"] < 0.05).all()


@pytest.mark.parametrize(
    ("horizon", "first"), [("5m", 65), ("15m", 75), ("1h", 120)], ids=["5m", "15m", "1h"]
)
def test_acf_default_lags(horizon: str, first: int) -> None:
    """El primero es purga + H, todos son multiplos de H y no se repiten."""
    lags = default_lags(horizon)
    minutes = [lag / pd.Timedelta(minutes=1) for lag in lags]
    later = [60 * h for h in (2, 6, 12, 24, 48, 72, 168, 336) if 60 * h > first]
    assert minutes == [first, *later]
    assert all(lag % step_of(horizon) == pd.Timedelta(0) for lag in lags)


@pytest.mark.parametrize(
    ("lags", "min_obs"),
    [([pd.Timedelta(0)], 10), ([-HOUR], 10), ([pd.Timedelta("90min")], 10), ([2 * HOUR], 1)],
)
def test_acf_rejects_bad_arguments(lags: list[pd.Timedelta], min_obs: int) -> None:
    """Retardos no positivos o fuera de la rejilla y `min_obs` menor que 2 fallan."""
    with pytest.raises(ValueError):
        answer_autocorrelation(_dataset(), lags, min_obs=min_obs)


# --- Ajuste, IC y huecos ---


def test_fit_matches_lstsq_with_coin_dummies() -> None:
    """El ajuste es el de minimos cuadrados con un termino por moneda, con huecos en `x`."""
    data = _dataset(n_coins=4)
    rng = np.random.default_rng(6)
    x, y = data.x.copy(), data.y.copy()
    x[rng.random(x.shape) < 0.1] = np.nan
    y[rng.random(y.shape) < 0.1] = np.nan
    x[..., 1] += 5.0
    data = replace(data, x=x, y=y)
    fit = np.flatnonzero(data.decision_mask("train"))
    test = np.flatnonzero(data.decision_mask("test"))
    pred = es._fit_predict(data, fit, test)

    used = np.isfinite(y[fit])
    samples = x[fit].astype("float64")[used]
    mean, std = np.nanmean(samples, axis=0), np.nanstd(samples, axis=0)
    z = np.nan_to_num((samples - mean) / std)
    coin = np.nonzero(used)[1]
    design = np.column_stack([z, np.eye(4)[coin]])
    beta = np.linalg.lstsq(design, y[fit][used], rcond=None)[0]
    z_test = np.nan_to_num((x[test].astype("float64") - mean) / std)
    np.testing.assert_allclose(pred, z_test @ beta[:2] + beta[2:], atol=1e-10)


def test_fit_coin_below_share_leaves_every_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Una moneda floja en un solo hueco queda fuera en todos los de esa ventana."""
    data = _dataset()
    y = data.y.copy()
    hole = (data.times >= data.test_start - 44 * DAY) & (data.times < data.test_start - 28 * DAY)
    y[np.asarray(hole), 0] = np.nan  # solo deja corta la ventana de 30 dias con hueco de 14
    data = replace(data, y=y)
    calls = _spy_fits(monkeypatch)
    out = gap_scores(data)
    short = out["window"] == "30d"
    assert (out.loc[short, "n_coins"] == 5).all()
    assert (out.loc[~short, "n_coins"] == 6).all()
    keys = [window for _ in DEFAULT_GAPS for window in FIT_WINDOWS]
    for window, (_, pred) in zip(keys, calls, strict=True):
        assert np.isnan(pred[:, 0]).all() is np.bool_(window == "30d")
        assert np.isfinite(pred[:, 1:]).all()


def test_fit_share_is_inclusive_and_validated() -> None:
    """Justo la proporcion minima entra; fuera de (0, 1] es error, igual que otra ventana."""
    data = _dataset()
    y = data.y.copy()
    last = np.flatnonzero(data.decision_mask("train"))[-360:]
    y[last, 0] = np.nan  # la mitad de la ventana de 30 dias sin hueco
    data = replace(data, y=y)
    out = gap_scores(data, [HOUR], ["30d"])
    assert (out["n_coins"] == 6).all()
    assert (gap_scores(data, [HOUR], ["30d"], min_fit_share=0.51)["n_coins"] == 5).all()
    for share in (0.0, 1.1):
        with pytest.raises(ValueError):
            gap_scores(data, min_fit_share=share)
    with pytest.raises(ValueError):
        gap_scores(data, windows=["7d"])


@pytest.mark.parametrize("n_coins", [1, 4])
def test_fit_too_few_coins_gives_nan(n_coins: int) -> None:
    """Con menos de `min_coins` monedas el IC es `NaN` y sin horas."""
    out = gap_scores(_dataset(n_coins=n_coins))
    assert out["ic"].isna().all() and (out["n_hours"] == 0).all()
    assert (out["n_coins"] == n_coins).all()


def test_fit_all_nan_train_and_long_gap() -> None:
    """Sin ninguna muestra de ajuste sale `NaN`, no un error."""
    data = _dataset(train_days=10)
    out = gap_scores(data)
    assert out.loc[out["gap_hours"] == 14 * 24, "ic"].isna().all()
    empty = gap_scores(replace(data, y=np.full(data.y.shape, np.nan)))
    assert empty["ic"].isna().all() and (empty["n_coins"] == 0).all()


def test_ic_matches_scipy_spearman_with_ties_and_nan() -> None:
    """El IC por fila es el Spearman de scipy sobre las parejas validas."""
    rng = np.random.default_rng(7)
    pred = rng.integers(0, 5, size=(300, 9)).astype("float64")
    target = rng.integers(0, 5, size=(300, 9)).astype("float64")
    pred[rng.random(pred.shape) < 0.2] = np.nan
    target[rng.random(target.shape) < 0.2] = np.nan
    pred[0], target[1] = 2.0, 3.0
    out = es._hourly_ic(pred, target, 5)
    assert np.isnan(out[:2]).all()
    for i in range(2, len(pred)):
        valid = np.isfinite(pred[i]) & np.isfinite(target[i])
        a, b = pred[i, valid], target[i, valid]
        if valid.sum() < 5 or np.ptp(a) == 0 or np.ptp(b) == 0:
            assert np.isnan(out[i])
        else:
            assert out[i] == pytest.approx(stats.spearmanr(a, b)[0], abs=1e-12)


@pytest.mark.parametrize("horizon", ["1h", "15m"])
def test_ic_spans_have_exact_limits(horizon: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`first_day`, `first_week` y `rest` cortan justo en 1 y 7 dias desde el test."""
    data = _dataset(horizon=horizon, test_days=10)
    calls = _spy_fits(monkeypatch)
    out = gap_scores(data, [HOUR], ["12m"])
    per_day = int(DAY / step_of(horizon))
    ic = es._hourly_ic(calls[0][1], data.y[data.decision_mask("test")], 5)
    slices = [slice(0, per_day), slice(0, 7 * per_day), slice(7 * per_day, None)]
    assert out["span"].tolist() == list(SPANS)
    assert out["n_hours"].tolist() == [per_day, 7 * per_day, 3 * per_day - 1]
    np.testing.assert_allclose(out["ic"], [ic[s].mean() for s in slices])


def test_gap_scores_is_deterministic() -> None:
    """Las mismas entradas dan la misma tabla."""
    pd.testing.assert_frame_equal(gap_scores(_dataset()), gap_scores(_dataset()))


# --- Regla ---


def _acf_table(values: dict[str, float], horizons: tuple[str, ...] = ("1h",)) -> pd.DataFrame:
    """Dos retardos por fold: el maximo es el valor dado."""
    rows = [
        {"fold": fold, "horizon": h, "lag_minutes": lag, "direction_abs_median": value * scale}
        for h in horizons
        for fold, value in values.items()
        for lag, scale in ((120.0, 1.0), (360.0, 0.1))
    ]
    return pd.DataFrame(rows, columns=ACF_COLUMNS)


def _gap_table(
    first: list[float],
    rest: list[float] | None = None,
    *,
    folds: tuple[str, ...] = CALIBRATION_TESTS,
    horizon: str = "1h",
    window: str = "30d",
) -> pd.DataFrame:
    """IC del hueco corto igual a la perdida dada y del largo igual a cero."""
    rest = rest if rest is not None else [0.0] * len(first)
    rows = [
        {
            "fold": fold,
            "horizon": horizon,
            "window": window,
            "gap_hours": gap,
            "span": span,
            "ic": value if gap == 1.0 else 0.0,
        }
        for fold, a, b in zip(folds, first, rest, strict=False)
        for gap in (1.0, 168.0)
        for span, value in (("first_week", a), ("rest", b))
    ]
    return pd.DataFrame(rows, columns=GAP_COLUMNS)


def _decide(acf: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    return decide_embargo(acf, gaps, horizons=["1h"], windows=["30d"]).set_index("criterion")


def _four(values: list[float]) -> dict[str, float]:
    return dict(zip(CALIBRATION_TESTS, values, strict=False))


@pytest.mark.parametrize(
    ("values", "met"),
    [
        ([0.05] * 4, False),
        ([0.06, 0.06, 0.01, 0.01], False),
        ([0.06, 0.06, 0.06, 0.01], True),
    ],
    ids=["igual_al_umbral", "2_de_4", "3_de_4"],
)
def test_rule_direction(values: list[float], met: bool) -> None:
    """El criterio 1 pide superar estrictamente el umbral en 3 de 4 folds."""
    out = _decide(_acf_table(_four(values)), _gap_table([0.0] * 4))
    assert out.loc["direction", "met"] == met
    assert embargo_verdict(out) is met


@pytest.mark.parametrize(
    ("first", "rest", "met"),
    [
        ([0.01] * 4, None, False),
        ([0.05, 0.05, -0.001, -0.001], None, False),
        ([0.05, 0.05, 0.0, 0.05], None, True),
        ([0.05, 0.05, 0.0, 0.0], None, False),
        ([0.05, 0.05, 0.05, -0.02], [0.08] * 4, False),
        ([0.05] * 4, [0.05] * 4, False),
        ([0.05] * 4, [0.04] * 4, True),
    ],
    ids=["umbral", "2_de_4", "3_de_4", "ceros", "resto_mayor", "resto_igual", "resto_menor"],
)
def test_rule_proximity(first: list[float], rest: list[float] | None, met: bool) -> None:
    """El criterio 2 pide mediana mayor que el umbral y que el resto, y 3 folds positivos."""
    out = _decide(_acf_table(_four([0.0] * 4)), _gap_table(first, rest))
    assert out.loc["proximity", "met"] == met
    assert embargo_verdict(out) is met


def test_rule_each_criterion_is_enough_alone() -> None:
    """Basta con que se cumpla uno en un solo horizonte y ventana."""
    acf = _acf_table(_four([0.0] * 4), DEFAULT_HORIZONS)
    gaps = pd.concat(
        [
            _gap_table([0.05 if (h, w) == ("15m", "30d") else 0.0] * 4, horizon=h, window=w)
            for h in DEFAULT_HORIZONS
            for w in FIT_WINDOWS
        ]
    )
    out = decide_embargo(acf, gaps)
    assert len(out) == 9 and list(out.columns) == DECISION_COLUMNS
    assert out["met"].sum() == 1 and embargo_verdict(out) is True
    acf.loc[acf["horizon"] == "5m", "direction_abs_median"] = 0.2
    only_direction = decide_embargo(acf, gaps.assign(ic=0.0))
    assert only_direction.loc[only_direction["met"], "criterion"].tolist() == ["direction"]
    assert embargo_verdict(only_direction) is True


@pytest.mark.parametrize("how", ["sin_fold", "nan"])
def test_rule_missing_data_is_undecided(how: str) -> None:
    """Si falta un fold o hay `NaN`, `met` es `<NA>` y no hay veredicto."""
    values = [0.0] * 4
    acf = _acf_table(_four(values))
    gaps = _gap_table(values)
    last = CALIBRATION_TESTS[-1]
    if how == "sin_fold":
        acf, gaps = acf[acf["fold"] != last], gaps[gaps["fold"] != last]
    else:
        acf.loc[acf.index[-1], "direction_abs_median"] = np.nan
        gaps.loc[(gaps["fold"] == last) & (gaps["span"] == "rest"), "ic"] = np.nan
    out = _decide(acf, gaps)
    assert out["met"].isna().all() and out["met"].dtype == "boolean"
    assert (out["n_folds"] == 3).all()
    assert embargo_verdict(out) is None


def test_rule_empty_tables_are_undecided() -> None:
    """Sin ningun dato todo queda sin decidir."""
    out = decide_embargo(
        pd.DataFrame(columns=ACF_COLUMNS), pd.DataFrame(columns=GAP_COLUMNS), horizons=["1h"]
    )
    assert out["met"].isna().all() and embargo_verdict(out) is None
    assert embargo_verdict(out.iloc[:0]) is None


def test_rule_true_beats_undecided() -> None:
    """Un criterio cumplido manda sobre los que quedan sin decidir."""
    acf = _acf_table(_four([0.2, 0.2, 0.2]))
    out = _decide(acf, _gap_table([0.0] * 3))
    assert out.loc["direction", "met"] and pd.isna(out.loc["proximity", "met"])
    assert embargo_verdict(out) is True


def test_rule_ignores_evaluation_folds() -> None:
    """Los folds de evaluacion pueden estar en la tabla pero no deciden nada."""
    acf = _acf_table(_four([0.0] * 4))
    gaps = _gap_table([0.0] * 4)
    extra_acf = _acf_table(dict.fromkeys(WALK_FORWARD_TESTS, 0.9))
    extra_gaps = _gap_table([0.5] * 12, folds=WALK_FORWARD_TESTS)
    pd.testing.assert_frame_equal(
        _decide(acf, gaps),
        _decide(pd.concat([acf, extra_acf]), pd.concat([gaps, extra_gaps])),
    )


def test_rule_default_values() -> None:
    """Los umbrales fijados antes de ver los datos."""
    defaults = {name: p.default for name, p in inspect.signature(decide_embargo).parameters.items()}
    assert defaults["max_acf"] == 0.05 and defaults["max_ic_loss"] == 0.01
    assert defaults["min_folds"] == 3
    assert defaults["short_gap"] == HOUR and defaults["long_gap"] == 7 * DAY
    assert defaults["tests"] == CALIBRATION_TESTS


@pytest.mark.parametrize("persistent", [True, False], ids=["media_persistente", "sin_dependencia"])
def test_rule_detects_persistent_coin_mean(persistent: bool) -> None:
    """Con medias por moneda que duran dias salta la cercania; con ruido puro no salta nada."""
    acf_parts, gap_parts = [], []
    for k, test in enumerate(CALIBRATION_TESTS):
        data = _dataset(test, train_days=60, test_days=60, n_coins=30, seed=20 + k)
        rng = np.random.default_rng(40 + k)
        y = rng.normal(size=data.y.shape)
        if persistent:
            # AR(1) con memoria de unos 7 dias y varianza uno.
            phi = np.exp(-1 / 168)
            level = rng.normal(size=data.y.shape[1])
            for t in range(len(y)):
                level = phi * level + np.sqrt(1 - phi**2) * rng.normal(size=len(level))
                y[t] += 2 * level
        data = replace(data, y=y)
        acf_parts.append(answer_autocorrelation(data, default_lags("1h")[:4], min_obs=100))
        gap_parts.append(gap_scores(data, windows=["30d"]))
    out = _decide(pd.concat(acf_parts), pd.concat(gap_parts))
    assert out.loc["proximity", "met"] == persistent
    assert out.loc["direction", "met"] == persistent
    if persistent:
        assert out.loc["proximity", "median_value"] > 0.05
        assert out.loc["proximity", "n_folds_over"] == 4


# --- Estudio, CSV y CLI ---


def _fake_load(test_start: pd.Timestamp, horizon: str, **kwargs: object) -> FoldDataset:
    return _dataset(f"{test_start:%Y-%m-%d}", horizon, train_days=20, test_days=9)


_ORIGINAL_FOLD_TASK = es._fold_task


def _task_with_fake_data(*args: object) -> object:
    """En un proceso hijo cambia la carga por la sintetica; solo para `jobs > 1`."""
    es.load_fold_dataset = _fake_load
    return _ORIGINAL_FOLD_TASK(*args)


def _study(**kwargs: object) -> EmbargoResult:
    base: dict[str, object] = {
        "horizons": ["1h"],
        "gap_tests": CALIBRATION_TESTS[:2],
        "acf_tests": WALK_FORWARD_TESTS[:1],
        "universe": pd.DataFrame(),
        "min_obs": 20,
    }
    return study_embargo(**{**base, **kwargs})  # type: ignore[arg-type]


def test_study_loads_once_and_gaps_only_in_2022(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cada fold y horizonte se carga una vez y la parte B solo sale en 2022."""
    loaded: list[tuple[str, str]] = []

    def load(start: pd.Timestamp, horizon: str, **kwargs: object) -> FoldDataset:
        loaded.append((f"{start:%Y-%m-%d}", horizon))
        return _fake_load(start, horizon)

    monkeypatch.setattr(es, "load_fold_dataset", load)
    result = study_embargo(universe=pd.DataFrame(), min_obs=20)
    folds = [*CALIBRATION_TESTS, *WALK_FORWARD_TESTS]
    assert sorted(loaded) == sorted((f, h) for f in folds for h in DEFAULT_HORIZONS)
    assert set(result.acf["fold"]) == set(folds)
    assert set(result.gaps["fold"]) == set(CALIBRATION_TESTS)
    assert len(result.gaps) == 4 * 3 * len(DEFAULT_GAPS) * 2 * 3
    assert (result.acf["error"] == "").all() and (result.gaps["error"] == "").all()
    assert len(result.decision) == 9


@pytest.mark.parametrize(
    "exc", [ValueError("malo"), OSError("disco"), RuntimeError("roto"), MemoryError()]
)
def test_study_failed_fold_keeps_the_rest(exc: Exception, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fold que falla deja sus filas con `error` y los demas se miden."""
    bad = CALIBRATION_TESTS[0]

    def load(start: pd.Timestamp, horizon: str, **kwargs: object) -> FoldDataset:
        if f"{start:%Y-%m-%d}" == bad:
            raise exc
        return _fake_load(start, horizon)

    monkeypatch.setattr(es, "load_fold_dataset", load)
    result = _study()
    for table in (result.acf, result.gaps):
        failed = table["fold"] == bad
        assert failed.any() and table.loc[failed, "error"].str.startswith(type(exc).__name__).all()
        assert (table.loc[~failed, "error"] == "").all() and (~failed).any()
    assert result.gaps.loc[result.gaps["fold"] == bad, "ic"].isna().all()
    assert result.decision["met"].isna().any()


def test_study_without_gap_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin trimestres de huecos la tabla sale vacia y la decision queda abierta."""
    monkeypatch.setattr(es, "load_fold_dataset", _fake_load)
    result = _study(gap_tests=[])
    assert result.gaps.empty and list(result.gaps.columns) == [*GAP_COLUMNS, "error"]


@pytest.mark.parametrize(
    "kwargs", [{"jobs": 0}, {"min_obs": 1}, {"horizons": []}, {"horizons": ["1m"]}]
)
def test_study_validates_before_loading(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Los parametros invalidos fallan sin cargar datos."""

    def must_not_load(*args: object, **kw: object) -> None:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(es, "load_fold_dataset", must_not_load)
    with pytest.raises(ValueError):
        _study(**kwargs)


def test_study_jobs_2_equals_jobs_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con dos procesos reales sale lo mismo que en uno."""
    monkeypatch.setattr(es, "load_fold_dataset", _fake_load)
    one = _study()
    monkeypatch.setattr(es, "_fold_task", _task_with_fake_data)
    monkeypatch.setattr(es, "load_fold_dataset", None)  # el padre no carga nada
    two = study_embargo(
        ["1h"],
        gap_tests=CALIBRATION_TESTS[:2],
        acf_tests=WALK_FORWARD_TESTS[:1],
        universe=pd.DataFrame(),
        jobs=2,
        min_obs=20,
    )
    assert (two.acf["error"] == "").all()
    for a, b in zip(one, two, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_write_tables_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tres CSV con sus nombres y columnas, que se releen igual."""
    monkeypatch.setattr(es, "load_fold_dataset", _fake_load)
    result = _study()
    paths = write_embargo_tables(result, out_dir=tmp_path / "tablas")
    assert [p.name for p in paths] == [f"embargo_{n}.csv" for n in ("acf", "gap", "decision")]
    columns = [[*ACF_COLUMNS, "error"], [*GAP_COLUMNS, "error"], DECISION_COLUMNS]
    for path, table, names in zip(paths, result, columns, strict=True):
        back = pd.read_csv(path)
        assert list(back.columns) == names
        text = [c for c in ("error", "window", "fold_values") if c in names]
        back[text] = back[text].fillna("")
        if "met" in names:
            back["met"] = back["met"].astype("boolean")
        pd.testing.assert_frame_equal(back, table, check_dtype=False, rtol=1e-8)


def _result(met: object, error: str = "") -> EmbargoResult:
    acf = pd.DataFrame([{"fold": TEST, "horizon": "1h", "error": error}])
    decision = pd.DataFrame([dict.fromkeys(DECISION_COLUMNS, "")])
    decision["met"] = pd.array([met], dtype="boolean")
    return EmbargoResult(acf, pd.DataFrame(columns=GAP_COLUMNS), decision)


def _log(monkeypatch: pytest.MonkeyPatch, level: str) -> list[str]:
    messages: list[str] = []
    monkeypatch.setattr(cli.logger, level, lambda text, *args: messages.append(text % args))
    return messages


@pytest.mark.parametrize(
    ("met", "verdict"),
    [(True, "hace falta embargo"), (False, "basta la purga"), (pd.NA, "sin decidir")],
)
def test_cli_logs_verdict_and_writes(
    met: object, verdict: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sale 0, pasa los argumentos, escribe las tablas y deja el veredicto en el log."""
    calls: list[tuple[object, ...]] = []

    def fake(horizons: list[str], **kwargs: object) -> EmbargoResult:
        calls.append((horizons, kwargs))
        return _result(met)

    monkeypatch.setattr(cli, "study_embargo", fake)
    messages = _log(monkeypatch, "info")
    argv = ["embargo-study", "--horizons", "5m", "1h", "--jobs", "2", "--out-dir", str(tmp_path)]
    assert cli.main(argv) == 0
    assert calls == [(["5m", "1h"], {"jobs": 2})]
    assert f"Veredicto: {verdict}" in messages
    assert (tmp_path / "embargo_decision.csv").exists()


def test_cli_failed_fold_exits_1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Con un fold con error se escriben las tablas y sale 1."""
    monkeypatch.setattr(cli, "study_embargo", lambda *a, **k: _result(pd.NA, "OSError: x"))
    errors = _log(monkeypatch, "error")
    assert cli.main(["embargo-study", "--out-dir", str(tmp_path)]) == 1
    assert errors == [f"Folds sin medir: {TEST} 1h"]
    assert (tmp_path / "embargo_acf.csv").exists()


@pytest.mark.parametrize("exc", [ValueError("x"), OSError("x"), RuntimeError("x"), MemoryError()])
def test_cli_expected_error_exits_1(
    exc: Exception, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Un error esperado se registra y sale 1 sin traceback."""

    def boom(*args: object, **kwargs: object) -> None:
        raise exc

    monkeypatch.setattr(cli, "study_embargo", boom)
    errors = _log(monkeypatch, "error")
    assert cli.main(["embargo-study", "--out-dir", str(tmp_path)]) == 1
    assert len(errors) == 1


@pytest.mark.parametrize(
    "argv", [["--horizons", "1m"], ["--jobs", "0"], ["--horizons"], ["--jobs", "x"]]
)
def test_cli_invalid_arguments_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos salen con 2 sin lanzar el estudio."""

    def must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("no debe ejecutar")

    monkeypatch.setattr(cli, "study_embargo", must_not_run)
    try:
        code = cli.main(["embargo-study", *argv])
    except SystemExit as exit_:
        code = exit_.code
    assert code == 2
