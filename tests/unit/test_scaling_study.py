"""Tests del estudio del escalado por volatilidad (MIAX-236): regla, calculo, fuga y CLI."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

import miax.eval.__main__ as cli
import miax.eval.scaling_study as es
from miax.eval.beta_study import FoldData
from miax.eval.factor_sensitivity import compare_edge_sets, fold_residuals, returns_edges
from miax.eval.prune_study import CALIBRATION_TESTS
from miax.eval.scaling_study import (
    DECISION_COLUMNS,
    EVENT_COLUMNS,
    FOLD_COLUMNS,
    PLACEBO_LAGS,
    ScalingResult,
    decide_scaling,
    min_periods_for,
    scaling_verdict,
    study_scaling,
    write_scaling_tables,
)
from miax.features.factor_mean import MeanFactor
from miax.graph.significance import placebo_calibration, scale_residuals
from miax.utils.config import ConfigError

SYMS = [f"C{k}USDT" for k in range(6)]
Q1, Q2, Q3 = "2022-01-01", "2022-04-01", "2022-07-01"
WINDOWS = (60, 30, 15)
EDGE_KW: dict[str, object] = {"n_shifts": 19, "min_obs": 200, "min_shift_rows": 100}
MINUTE = pd.Timedelta(minutes=1)


def _returns(start: pd.Timestamp, n_rows: int, seed: int) -> pd.DataFrame:
    """Retornos indexados al cierre, con volatilidad comun brusca y lideres a retardo 1."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start + MINUTE, periods=n_rows, freq="min")
    vol = np.exp(lfilter([1.0], [1.0, -0.995], rng.standard_normal(n_rows) * 0.1))
    data = rng.standard_normal((n_rows, len(SYMS)))
    for src, dst, coef in ((0, 1, 0.35), (2, 3, -0.2), (4, 5, 0.1)):
        data[1:, dst] += coef * data[:-1, src]
    data += rng.standard_normal(n_rows)[:, None]
    return pd.DataFrame(0.001 * data * vol[:, None], index=index, columns=SYMS)


@cache
def _fold(test: str, n_test: int = 2000, offset_days: int = 0) -> FoldData:
    start = pd.Timestamp(test, tz="UTC")
    first_test = start + pd.Timedelta(days=offset_days)
    train = _returns(start - pd.Timedelta(days=30), 1500, seed=start.month)
    return FoldData(
        test, SYMS, SYMS, pd.Series(1.0, index=SYMS), train,
        _returns(first_test, n_test, seed=100 + start.month),
        start - pd.DateOffset(months=12), start, start + pd.DateOffset(months=3),
    )  # fmt: skip


def _use_folds(monkeypatch: pytest.MonkeyPatch, make: Callable[[str], FoldData]) -> None:
    monkeypatch.setattr(es, "load_fold", lambda start, **kw: make(f"{start:%Y-%m-%d}"))


@pytest.fixture
def fake_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye `load_fold` por folds sinteticos sin red ni cache."""
    _use_folds(monkeypatch, _fold)


def _run(tests: tuple[str, ...] = (Q1, Q3), **kwargs: object) -> ScalingResult:
    base: dict[str, object] = {"universe": pd.DataFrame(), **EDGE_KW}
    return study_scaling(tests, **{**base, **kwargs})  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def baseline() -> ScalingResult:
    """Un estudio de Q1 y Q3 compartido por los tests que solo leen."""
    patch = pytest.MonkeyPatch()
    _use_folds(patch, _fold)
    try:
        return _run()
    finally:
        patch.undo()


def _table(
    *,
    ref: float | list[float] = 0.06,
    cand: float | list[float] = 0.05,
    jaccard: float | list[float] = 0.8,
    sign: float | list[float] = 0.95,
    window: int = 15,
    labels: tuple[str, ...] = CALIBRATION_TESTS,
) -> pd.DataFrame:
    """Tabla por fold minima para la regla: referencia 60 y candidata."""

    def spread(value: float | list[float]) -> list[float]:
        return value if isinstance(value, list) else [value] * len(labels)

    rows = []
    for k, label in enumerate(labels):
        rows.append((label, 60, spread(ref)[k], 1.0, 1.0, ""))
        rows.append((label, window, spread(cand)[k], spread(jaccard)[k], spread(sign)[k], ""))
    return pd.DataFrame(
        rows, columns=["fold", "vol_window", "placebo", "jaccard", "sign_agreement", "error"]
    )


def _failed(decision: pd.DataFrame) -> set[str]:
    return set(decision.loc[~decision["passed"].astype(bool), "criterion"])


# --- min_periods_for y regla ---


@pytest.mark.parametrize(("window", "expected"), [(60, 30), (30, 15), (15, 8), (3, 2), (2, 1)])
def test_min_periods_for(window: int, expected: int) -> None:
    """Mitad de la ventana redondeada hacia arriba."""
    assert min_periods_for(window) == expected


def test_decide_good_case() -> None:
    """Caso bueno: cuatro criterios cumplidos, con sus valores y limites."""
    out = decide_scaling(_table())
    assert list(out.columns) == DECISION_COLUMNS
    assert list(out["criterion"]) == ["placebo", "gain", "jaccard", "sign"]
    np.testing.assert_allclose(out["value"], [0.06, 0.01, 0.8, 0.95])
    np.testing.assert_allclose(out["limit"], [0.10, 0.03, 0.5, 0.9])
    assert scaling_verdict(out) is True
    assert all(label in out["detail"].iloc[0] for label in CALIBRATION_TESTS)


@pytest.mark.parametrize(
    ("kwargs", "failing"),
    [
        ({"ref": 0.101, "cand": 0.10}, "placebo"),
        ({"ref": 0.081, "cand": 0.05}, "gain"),
        ({"jaccard": 0.499}, "jaccard"),
        ({"sign": 0.899}, "sign"),
    ],
)
def test_decide_each_criterion_fails_alone(kwargs: dict[str, float], failing: str) -> None:
    """Justo fuera de cada limite por defecto cae solo ese criterio."""
    out = decide_scaling(_table(**kwargs))
    assert _failed(out) == {failing}
    assert scaling_verdict(out) is False


def test_decide_limits_are_inclusive() -> None:
    """El valor igual al limite cumple."""
    assert scaling_verdict(decide_scaling(_table(ref=0.10, cand=0.10, jaccard=0.5, sign=0.9)))
    # Valores exactos en binario para el limite de la ganancia.
    out = decide_scaling(_table(ref=0.75, cand=0.5), nominal=0.5, max_gain=0.25, max_placebo=0.75)
    assert scaling_verdict(out)
    np.testing.assert_array_equal(out["value"].iloc[:2], [0.75, 0.25])


def test_decide_placebo_and_gain_use_the_maximum() -> None:
    """Un solo trimestre malo basta: se mira el maximo, no la mediana."""
    out = decide_scaling(_table(ref=[0.05, 0.05, 0.05, 0.11], cand=[0.05, 0.05, 0.05, 0.11]))
    assert _failed(out) == {"placebo"}
    out = decide_scaling(_table(ref=[0.05, 0.05, 0.09, 0.05], cand=0.05))
    assert _failed(out) == {"gain"}
    assert out.set_index("criterion").loc["gain", "value"] == pytest.approx(0.04)


def test_decide_jaccard_and_sign_use_the_median() -> None:
    """Jaccard y signo por mediana: ni el minimo ni la media."""
    good = decide_scaling(
        _table(jaccard=[0.1, 0.55, 0.55, 0.6], sign=[0.1, 0.92, 0.92, 0.93])
    ).set_index("criterion")
    assert good.loc["jaccard", "value"] == pytest.approx(0.55) and good.loc["jaccard", "passed"]
    assert good.loc["sign", "value"] == pytest.approx(0.92) and good.loc["sign", "passed"]
    bad = decide_scaling(_table(jaccard=[0.4, 0.45, 0.45, 1.0], sign=[0.8, 0.85, 0.85, 1.0]))
    assert _failed(bad) == {"jaccard", "sign"}


@pytest.mark.parametrize(
    ("ref", "cand", "gain", "passed"),
    [
        (0.09, 0.05, 0.04, False),
        (0.05, 0.09, -0.04, True),
        (0.01, 0.05, 0.04, False),
        (0.05, 0.01, -0.04, True),
    ],
)
def test_decide_gain_sign(ref: float, cand: float, gain: float, passed: bool) -> None:
    """`gain` es lo que la candidata se acerca al nominal respecto a la referencia."""
    row = decide_scaling(_table(ref=ref, cand=cand)).set_index("criterion").loc["gain"]
    assert row["value"] == pytest.approx(gain) and bool(row["passed"]) is passed


@pytest.mark.parametrize(
    ("window", "column", "failing"),
    [
        (60, "placebo", {"placebo", "gain"}),
        (15, "placebo", {"gain"}),
        (15, "jaccard", {"jaccard"}),
        (15, "sign_agreement", {"sign"}),
    ],
)
def test_decide_nan_never_passes(window: int, column: str, failing: set[str]) -> None:
    """Un NaN en un solo fold tumba los criterios que lo usan y lo dice."""
    table = _table()
    table.loc[(table["fold"] == Q2) & (table["vol_window"] == window), column] = np.nan
    out = decide_scaling(table)
    assert _failed(out) == failing
    bad = out[~out["passed"].astype(bool)]
    assert bad["value"].isna().all() and bad["detail"].str.contains(Q2).all()


@pytest.mark.parametrize(
    ("window", "failing"),
    [(60, {"placebo", "gain"}), (15, {"gain", "jaccard", "sign"})],
)
def test_decide_error_never_passes(window: int, failing: set[str]) -> None:
    """Un fold con error no cuenta aunque tenga valores."""
    table = _table()
    table.loc[(table["fold"] == Q2) & (table["vol_window"] == window), "error"] = "boom"
    out = decide_scaling(table)
    assert _failed(out) == failing
    assert out.loc[~out["passed"].astype(bool), "detail"].str.contains("error").all()


def test_decide_missing_or_single_quarter_fails() -> None:
    """Falta un trimestre, o solo hay uno: nada se aprueba."""
    for labels in (CALIBRATION_TESTS[:3], CALIBRATION_TESTS[:1]):
        out = decide_scaling(_table(labels=labels))
        assert not out["passed"].astype(bool).any() and out["value"].isna().all()
        assert out["detail"].str.contains(CALIBRATION_TESTS[3]).all()


def test_decide_missing_candidate_window_fails() -> None:
    """Sin filas de la ventana candidata solo queda evaluable el placebo de la referencia."""
    out = decide_scaling(_table(window=30))
    assert _failed(out) == {"gain", "jaccard", "sign"}
    assert scaling_verdict(decide_scaling(_table(window=30), candidate=30)) is True


def test_decide_ignores_extra_folds_and_rejects_duplicates() -> None:
    """Los folds fuera de `required` no cuentan; un fold repetido no se aprueba."""
    extra = _table(ref=0.9, cand=0.9, jaccard=0.0, sign=0.0, labels=("2021-10-01",))
    pd.testing.assert_frame_equal(
        decide_scaling(pd.concat([_table(), extra, extra])), decide_scaling(_table())
    )
    doubled = pd.concat([_table(), _table()])
    assert not decide_scaling(doubled)["passed"].astype(bool).any()


def test_verdict_of_empty_decision_is_false() -> None:
    """Sin criterios no hay aprobado; sin folds pedidos tampoco."""
    assert scaling_verdict(pd.DataFrame(columns=DECISION_COLUMNS)) is False
    assert scaling_verdict(decide_scaling(_table(), required=())) is False


# --- estudio ---


def test_study_shape(baseline: ScalingResult) -> None:
    """Una fila por fold y ventana, sin eventos en Q1 y Q3, decision incompleta."""
    folds = baseline.folds
    assert list(folds.columns) == FOLD_COLUMNS
    assert list(zip(folds["fold"], folds["vol_window"], strict=True)) == [
        (label, w) for label in (Q1, Q3) for w in WINDOWS
    ]
    assert (folds["error"] == "").all()
    assert (folds["n_pairs"] == 30).all() and (folds["n_edges"] > 0).all()
    assert list(baseline.events.columns) == EVENT_COLUMNS and baseline.events.empty
    pd.testing.assert_frame_equal(baseline.decision, decide_scaling(folds))
    assert scaling_verdict(baseline.decision) is False


def test_study_reference_has_jaccard_one(baseline: ScalingResult) -> None:
    """La fila de la referencia coincide consigo misma."""
    ref = baseline.folds[baseline.folds["vol_window"] == 60]
    for column in ("jaccard", "sign_agreement", "lag_agreement"):
        assert (ref[column] == 1.0).all()


@pytest.mark.parametrize("window", WINDOWS)
def test_study_uses_each_window_and_min_periods(baseline: ScalingResult, window: int) -> None:
    """Placebo, aristas y metricas coinciden con un calculo aparte con esa ventana y minimo."""
    residuals = fold_residuals(_fold(Q1), MeanFactor)
    row = baseline.folds.set_index(["fold", "vol_window"]).loc[(Q1, window)]
    placebo = placebo_calibration(
        residuals,
        PLACEBO_LAGS,
        vol_window=window,
        vol_min_periods=min_periods_for(window),
        **EDGE_KW,  # type: ignore[arg-type]
    )
    assert row["placebo"] == placebo.fraction and row["n_pairs"] == placebo.n_pairs
    graphs = {
        str(w): returns_edges(
            residuals,
            vol_window=w,
            vol_min_periods=min_periods_for(w),
            **EDGE_KW,  # type: ignore[arg-type]
        )
        for w in {60, window}
    }
    assert row["n_edges"] == len(graphs[str(window)])
    metrics = compare_edge_sets(graphs, "60").set_index("factor").loc[str(window)]
    for column in ("jaccard", "sign_agreement", "lag_agreement", "weight_spearman"):
        assert row[column] == pytest.approx(metrics[column], nan_ok=True)


def test_study_passes_window_and_min_periods_downstream(
    fake_folds: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """El placebo recibe la serie ya escalada y el grafo la ventana y el minimo de cada una."""
    scaled_seen: list[pd.DataFrame] = []
    graph_seen: list[tuple[object, object]] = []

    def spy_placebo(series: pd.DataFrame, lags: object, **kw: object) -> object:
        assert kw["vol_window"] is None and lags == PLACEBO_LAGS
        scaled_seen.append(series)
        return placebo_calibration(series, lags, **kw)  # type: ignore[arg-type]

    def spy_edges(series: pd.DataFrame, **kw: object) -> pd.DataFrame:
        graph_seen.append((kw["vol_window"], kw["vol_min_periods"]))
        return returns_edges(series, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(es, "placebo_calibration", spy_placebo)
    monkeypatch.setattr(es, "returns_edges", spy_edges)
    _run((Q1,))
    assert graph_seen == [(60, 30), (30, 15), (15, 8)]
    residuals = fold_residuals(_fold(Q1), MeanFactor)
    for (window, minimum), seen in zip(graph_seen, scaled_seen, strict=True):
        pd.testing.assert_frame_equal(seen, scale_residuals(residuals, window, minimum))


def test_study_row_share_counts_previous_nans(monkeypatch: pytest.MonkeyPatch) -> None:
    """`row_share` es sobre las celdas finitas de los residuos, no sobre todas."""
    fold = _fold(Q1)
    test = fold.returns_test.copy()
    test.iloc[:500, 0] = np.nan
    _use_folds(monkeypatch, lambda label: fold._replace(returns_test=test))
    folds = _run((Q1,)).folds.set_index("vol_window")
    finite = 2000 * 6 - 500
    for window in WINDOWS:
        lost = min_periods_for(window) * 6
        assert folds.loc[window, "row_share"] == pytest.approx((finite - lost) / finite)


def test_study_params_reach_the_computation(
    fake_folds: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """alpha, FDR, max_lag, desfases y motor llegan al placebo y al grafo."""
    seen: dict[str, dict[str, object]] = {}

    def spy_placebo(series: pd.DataFrame, lags: object, **kw: object) -> object:
        seen["placebo"] = kw
        return placebo_calibration(series, lags, **kw)  # type: ignore[arg-type]

    def spy_edges(series: pd.DataFrame, **kw: object) -> pd.DataFrame:
        seen["edges"] = kw
        return returns_edges(series, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(es, "placebo_calibration", spy_placebo)
    monkeypatch.setattr(es, "returns_edges", spy_edges)
    _run((Q1,), alpha=0.1, fdr_method="by", max_lag=3, engine="fft")
    assert seen["placebo"] == {**EDGE_KW, "engine": "fft", "vol_window": None}
    assert seen["edges"] == {
        **EDGE_KW,
        "engine": "fft",
        "alpha": 0.1,
        "fdr_method": "by",
        "max_lag": 3,
        "vol_window": 15,
        "vol_min_periods": 8,
    }


def test_study_windows_and_tests_are_deduplicated_and_sorted(fake_folds: None) -> None:
    """Repetidos fuera; los trimestres salen en orden cronologico."""
    folds = _run((Q3, Q1, Q3), windows=(60, 15, 15)).folds
    assert list(zip(folds["fold"], folds["vol_window"], strict=True)) == [
        (Q1, 60), (Q1, 15), (Q3, 60), (Q3, 15),
    ]  # fmt: skip


def test_study_is_deterministic(fake_folds: None, baseline: ScalingResult) -> None:
    """Mismas semillas, mismas tablas."""
    again = _run()
    for first, second in zip(baseline, again, strict=True):
        pd.testing.assert_frame_equal(first, second)


def test_study_hands_jobs_to_the_pool(fake_folds: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """`jobs` llega al reparto en procesos (el resultado solo no lo delata)."""
    seen: list[int] = []
    real = es.run_bounded

    def spy(func: Callable, tasks: object, jobs: int) -> dict:
        seen.append(jobs)
        return real(func, tasks, 1)  # type: ignore[arg-type]

    monkeypatch.setattr(es, "run_bounded", spy)
    _run((Q1,), jobs=3)
    assert seen == [3]


@pytest.mark.parametrize("exc", [ValueError("sin velas"), OSError("disco")])
def test_study_fold_without_data_keeps_the_rest(
    exc: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un fold que no carga deja sus filas, y las de sus eventos, con el error."""

    def load(label: str) -> FoldData:
        if label == Q2:
            raise exc
        return _fold(label)

    _use_folds(monkeypatch, load)
    result = _run((Q1, Q2))
    bad = result.folds[result.folds["fold"] == Q2]
    assert len(bad) == 3 and (bad["error"] == str(exc)).all()
    assert bad["placebo"].isna().all() and bad["n_edges"].isna().all()
    assert (result.folds.loc[result.folds["fold"] == Q1, "error"] == "").all()
    assert list(result.events["event"]) == ["LUNA"] * 3
    assert (result.events["error"] == str(exc)).all()


def test_study_fold_without_residuals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si el factor no se ajusta, el fold sale con error y sin valores."""
    _use_folds(monkeypatch, lambda label: _fold(label)._replace(factor_excluded=tuple(SYMS)))
    result = _run((Q2,))
    assert len(result.folds) == 3 and (result.folds["error"] != "").all()
    assert result.folds["placebo"].isna().all()
    assert len(result.events) == 3 and (result.events["error"] != "").all()


@pytest.mark.parametrize("broken", [30, 60])
def test_study_window_failure(
    broken: int, fake_folds: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Falla una ventana: su fila lleva el error; si es la referencia, todas."""

    def edges(series: pd.DataFrame, **kw: object) -> pd.DataFrame:
        if kw["vol_window"] == broken:
            raise ValueError("ventana rota")
        return returns_edges(series, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(es, "returns_edges", edges)
    folds = _run((Q1,)).folds.set_index("vol_window")
    assert folds.loc[broken, "error"] == "ventana rota"
    assert np.isnan(folds.loc[broken, "jaccard"])
    others = folds.drop(index=broken)
    if broken == 60:
        assert others["error"].str.contains("referencia").all() and others["jaccard"].isna().all()
    else:
        assert (others["error"] == "").all() and others["jaccard"].notna().all()


def test_study_event_without_data_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un trimestre sin minutos del evento deja el error en el evento, no en el fold."""
    _use_folds(monkeypatch, _fold)
    result = _run((Q2,))
    assert (result.folds["error"] == "").all()
    assert len(result.events) == 3 and (result.events["error"] != "").all()
    assert (result.events["n_rows"] == 0).all() and result.events["placebo"].isna().all()


# --- antifuga y recorte de eventos ---


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[pd.DataFrame]:
    """Guarda cada serie que entra al placebo; el grafo se sustituye por uno vacio."""
    seen: list[pd.DataFrame] = []

    def spy(series: pd.DataFrame, lags: object, **kw: object) -> object:
        seen.append(series.copy())
        raise ValueError("solo captura")

    monkeypatch.setattr(es, "placebo_calibration", spy)
    return seen


def test_leak_future_does_not_change_earlier_scaled_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Alterar el test desde un minuto no cambia nada de lo escalado antes (grafo incluido)."""
    fold = _fold(Q1)
    cut = 1200
    future = fold.returns_test.copy()
    future.iloc[cut:] *= np.linspace(5.0, 50.0, len(future) - cut)[:, None]
    seen = _capture(monkeypatch)
    _use_folds(monkeypatch, lambda label: fold)
    _run((Q1,))
    base = list(seen)
    seen.clear()
    _use_folds(monkeypatch, lambda label: fold._replace(returns_test=future))
    _run((Q1,))
    for before, after in zip(base, seen, strict=True):
        pd.testing.assert_frame_equal(before.iloc[:cut], after.iloc[:cut])
        # La primera fila alterada usa solo volatilidad anterior: cambia por el numerador.
        assert not np.allclose(before.iloc[cut:], after.iloc[cut:])


def test_event_slice_is_by_close_and_scaled_before_cutting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LUNA: de 00:01 del dia inicial a 00:00 del dia final, 10080 filas, ya escaladas."""
    # Test desde el 6 de mayo: un dia antes del evento y otro despues.
    fold = _fold(Q2, 9 * 1440, 35)
    seen = _capture(monkeypatch)
    _use_folds(monkeypatch, lambda label: fold)
    events = _run((Q2,)).events
    assert (events["n_rows"] == 10080).all()
    residuals = fold_residuals(fold, MeanFactor)
    parts = seen[1::2]
    assert len(parts) == 3
    for window, part in zip(WINDOWS, parts, strict=True):
        assert part.index[0] == pd.Timestamp("2022-05-07 00:01", tz="UTC")
        assert part.index[-1] == pd.Timestamp("2022-05-14 00:00", tz="UTC")
        whole = scale_residuals(residuals, window, min_periods_for(window))
        pd.testing.assert_frame_equal(part, whole.loc[part.index], check_freq=False)
        assert np.isfinite(part.iloc[:60].to_numpy()).all()


def test_event_is_measured_only_in_its_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    """LUNA sale en T2 y FTX en T4; T1 y T3 no tienen eventos."""
    _capture(monkeypatch)
    _use_folds(monkeypatch, _fold)
    events = _run(CALIBRATION_TESTS, windows=(60, 15)).events
    assert list(events["event"]) == ["LUNA", "LUNA", "FTX", "FTX"]


# --- validaciones ---


@pytest.mark.parametrize(
    "kwargs",
    [
        {"windows": (60,)},
        {"windows": (30, 15)},
        {"windows": (60, 60)},
        {"windows": (60, 2)},
        {"factor": "nope"},
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"fdr_method": "xx"},
        {"engine": "xx"},
        {"max_lag": 0},
        {"n_shifts": 0},
        {"min_obs": 1},
        {"min_shift_rows": 65},
        {"jobs": 0},
        {"tests": ()},
        {"tests": ("2023-01-01",)},
        {"tests": (Q1, "2024-04-01")},
    ],
)
def test_study_invalid_params_fail_before_loading(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parametros invalidos (y trimestres de evaluacion) fallan sin cargar datos."""

    def must_not_load(*args: object, **kw: object) -> FoldData:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(es, "load_fold", must_not_load)
    monkeypatch.setattr(es, "load_universe", must_not_load)
    tests = kwargs.pop("tests", (Q1,)) if "tests" in kwargs else (Q1,)
    with pytest.raises(ValueError):
        study_scaling(tests, **kwargs)  # type: ignore[arg-type]


# --- tablas ---


def test_write_tables_round_trip(baseline: ScalingResult, tmp_path: Path) -> None:
    """Tres CSV con LF que devuelven las mismas tablas, identicos al reescribir."""
    paths = write_scaling_tables(baseline, out_dir=tmp_path / "a")
    assert [p.name for p in paths] == [
        "scaling_folds.csv",
        "scaling_events.csv",
        "scaling_decision.csv",
    ]
    again = write_scaling_tables(baseline, out_dir=tmp_path / "b")
    for first, second in zip(paths, again, strict=True):
        assert first.read_bytes() == second.read_bytes() and b"\r" not in first.read_bytes()
    folds = pd.read_csv(paths[0])
    assert list(folds.columns) == FOLD_COLUMNS
    for column in ("placebo", "row_share", "n_edges", "jaccard"):
        np.testing.assert_allclose(folds[column], baseline.folds[column].astype(float), rtol=1e-9)
    assert list(pd.read_csv(paths[1]).columns) == EVENT_COLUMNS
    decision = pd.read_csv(paths[2])
    assert list(decision.columns) == DECISION_COLUMNS
    assert list(decision["passed"]) == list(baseline.decision["passed"])


# --- CLI ---


def _result(fold_error: str = "", event_error: str = "") -> ScalingResult:
    folds = pd.DataFrame([{"fold": Q1, "vol_window": 60, "error": fold_error}])
    events = pd.DataFrame([{"event": "LUNA", "vol_window": 60, "error": event_error}])
    decision = pd.DataFrame(
        [{"criterion": "placebo", "value": 0.5, "limit": 0.1, "passed": False, "detail": "d"}]
    )
    return ScalingResult(folds, events, decision)


def test_cli_passes_arguments_and_out_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La CLI solo parsea; regla no cumplida sale con 0."""
    calls: dict[str, object] = {}

    def fake(tests: list[str], **kwargs: object) -> ScalingResult:
        calls.update(tests=tests, kwargs=kwargs)
        return _result()

    def write(result: ScalingResult, **kwargs: object) -> None:
        calls["out_dir"] = kwargs["out_dir"]

    monkeypatch.setattr(cli, "study_scaling", fake)
    monkeypatch.setattr(cli, "write_scaling_tables", write)
    argv = ["scaling-study", "--tests", Q1, "--windows", "60", "15", "--n-shifts", "19",
            "--jobs", "2", "--rebuild", "--out-dir", str(tmp_path)]  # fmt: skip
    assert cli.main(argv) == 0
    assert calls["tests"] == [Q1] and calls["out_dir"] == str(tmp_path)
    assert calls["kwargs"] == {"windows": [60, 15], "n_shifts": 19, "jobs": 2, "rebuild": True}
    calls.clear()
    assert cli.main(["scaling-study"]) == 0
    assert calls["tests"] == list(CALIBRATION_TESTS)
    assert calls["kwargs"] == {
        "windows": [60, 30, 15], "n_shifts": 199, "jobs": 1, "rebuild": False,
    }  # fmt: skip


@pytest.mark.parametrize(("fold_error", "event_error"), [("boom", ""), ("", "boom")])
def test_cli_partial_errors_exit_1(
    fold_error: str, event_error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un fold o un evento con error dan 1, con las tablas ya escritas."""
    written: list[ScalingResult] = []
    monkeypatch.setattr(cli, "study_scaling", lambda tests, **kw: _result(fold_error, event_error))
    monkeypatch.setattr(cli, "write_scaling_tables", lambda r, **kw: written.append(r))
    assert cli.main(["scaling-study"]) == 1
    assert len(written) == 1


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("x"),
        RuntimeError("x"),
        OSError("disco"),
        MemoryError("x"),
        ConfigError("config"),
    ],
)
def test_cli_job_failure_exits_1(
    exc: Exception, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Los errores esperados salen con 1 y sin traceback."""

    def boom(tests: list[str], **kwargs: object) -> ScalingResult:
        raise exc

    monkeypatch.setattr(cli, "study_scaling", boom)
    assert cli.main(["scaling-study"]) == 1
    assert "Traceback" not in caplog.text


@pytest.mark.parametrize(
    "extra",
    [
        ["--tests", "2022-02-01"],
        ["--tests", "no-es-fecha"],
        ["--tests", "2023-01-01"],
        ["--tests", Q1, "2024-04-01"],
        ["--windows", "60"],
        ["--windows", "30", "15"],
        ["--windows", "60", "2"],
        ["--jobs", "0"],
        ["--n-shifts", "0"],
        ["--windows", "abc"],
        ["--desconocido"],
    ],
)
def test_cli_invalid_arguments_exit_2(extra: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos salen con 2 sin ejecutar el estudio."""

    def must_not_run(*args: object, **kwargs: object) -> ScalingResult:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_scaling", must_not_run)
    assert cli.main(["scaling-study", *extra]) == 2


def test_cli_end_to_end_writes_tables(
    fake_folds: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """El estudio real corre bajo la CLI con folds sinteticos; la regla incumplida da 0."""
    monkeypatch.setattr(
        cli,
        "study_scaling",
        lambda tests, **kw: study_scaling(
            tests, universe=pd.DataFrame(), min_obs=200, min_shift_rows=100, **kw
        ),
    )
    argv = ["scaling-study", "--tests", Q1, "--n-shifts", "19", "--out-dir", str(tmp_path)]
    assert cli.main(argv) == 0
    assert len(pd.read_csv(tmp_path / "scaling_folds.csv")) == 3
    assert not pd.read_csv(tmp_path / "scaling_decision.csv")["passed"].any()
