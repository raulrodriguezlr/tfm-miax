"""Tests del control del efecto Epps (MIAX-070): sinteticos, sin red ni cache real."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.epps_control as epps
from miax.eval.epps_control import (
    EDGE_COLUMNS,
    FOLD_COLUMNS,
    SPLIT_COLUMNS,
    EppsConsistencyError,
    EppsResult,
    activity_thresholds,
    classify_epps,
    follower_activity_split,
    horizon_survival,
    load_trades_grid,
    study_epps,
    write_epps_tables,
)
from miax.graph import lead_lag_pvalues, scale_by_past_volatility
from miax.graph.significance import DEFAULT_VOL_MIN_PERIODS, DEFAULT_VOL_WINDOW
from miax.ingest.klines import KLINE_COLUMNS, KLINE_DTYPES
from miax.ingest.store import save_klines

_START = pd.Timestamp("2024-01-01", tz="UTC")


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range(_START, periods=n, freq="1min")


def _edge(source: str, target: str, lag: int = 1, corr: float = 0.3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": [source],
            "target": [target],
            "lag": [lag],
            "corr": [corr],
            "weight": [abs(corr)],
        }
    )


def _epps_data(n: int = 30000, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Precio comun y seguidor con ultimo precio rancio segun operaciones; (retornos, ops)."""
    rng = np.random.default_rng(seed)
    m = rng.standard_normal(n)
    trades = rng.choice([2.0, 50.0], size=n)
    # fraccion rancia del minuto: ~U(0,1) con pocas operaciones, ~U(0,0.05) con muchas
    stale = rng.random(n) * np.where(trades < 10, 1.0, 0.05)
    follower = np.zeros(n)
    follower[1:] = (1 - stale[1:]) * m[1:] + stale[:-1] * m[:-1]
    idx = _index(n)
    returns = pd.DataFrame({"LEAD": m, "FOLL": follower}, index=idx)
    ops = pd.DataFrame({"LEAD": np.full(n, 50.0), "FOLL": trades}, index=idx)
    return returns, ops


# 1. Epps sintetico


def test_epps_synthetic_spurious_edge_is_classified() -> None:
    """Seguidor rancio: lag 1 con ratio < 0,5; lower solo si no sobrevive a 5 min."""
    returns, ops = _epps_data()
    thresholds = pd.Series({"LEAD": 10.0, "FOLL": 10.0})
    out = follower_activity_split(_edge("LEAD", "FOLL"), returns, ops, thresholds)
    assert out.loc[0, "corr_low"] > 0.2
    assert out.loc[0, "ratio"] < 0.5
    out["survives_5m"] = False
    row = classify_epps(out).iloc[0]
    assert bool(row["upper"]) and bool(row["lower"])
    out["survives_5m"] = True
    row = classify_epps(out).iloc[0]
    assert bool(row["upper"]) and not bool(row["lower"])


# 2. lead-lag real de 3 min


def test_real_lead_lag_is_not_epps_and_survives() -> None:
    """Real lead lag is not epps and survives."""
    rng = np.random.default_rng(11)
    n = 30000
    lead = rng.standard_normal(n)
    foll = rng.standard_normal(n) * 0.5
    foll[3:] += lead[:-3]
    idx = _index(n)
    returns = pd.DataFrame({"LEAD": lead, "FOLL": foll}, index=idx)
    ops = pd.DataFrame({"LEAD": 50.0, "FOLL": rng.choice([2.0, 50.0], size=n)}, index=idx)
    thresholds = pd.Series({"LEAD": 10.0, "FOLL": 10.0})
    edges = _edge("LEAD", "FOLL", lag=3, corr=0.8)
    out = follower_activity_split(edges, returns, ops, thresholds)
    assert 0.8 < out.loc[0, "ratio"] < 1.25
    edges_5m = _edge("LEAD", "FOLL", lag=1, corr=0.5)
    out["survives_5m"] = horizon_survival(out, edges_5m)
    assert bool(out.loc[0, "survives_5m"])
    classified = classify_epps(out)
    assert not bool(classified.loc[0, "upper"]) and not bool(classified.loc[0, "lower"])


# 3. antifuga


def test_activity_thresholds_depend_only_on_train() -> None:
    """Activity thresholds depend only on train."""
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"A": rng.integers(1, 100, 500).astype(float)}, index=_index(500))
    first = activity_thresholds(train)
    # lo que haya en test no puede entrar: la funcion solo recibe train
    assert "test" not in inspect.signature(activity_thresholds).parameters
    again = activity_thresholds(train.copy())
    pd.testing.assert_series_equal(first, again)


def test_activity_thresholds_ignores_zero_nan_and_validates() -> None:
    """Activity thresholds ignores zero nan and validates."""
    frame = pd.DataFrame({"A": [0.0, np.nan, 2.0, 4.0, 6.0], "B": [0.0, np.nan, 0.0, 0.0, 0.0]})
    out = activity_thresholds(frame)
    assert out["A"] == pytest.approx(4.0)
    assert np.isnan(out["B"])
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            activity_thresholds(frame, bad)


def _fake_fold(n_train: int, n_test: int, seed: int = 0) -> SimpleNamespace:
    rng = np.random.default_rng(seed)
    idx = _index(n_train + n_test)
    cols = ["A", "B"]
    return SimpleNamespace(
        label="2024T1",
        kept=cols,
        returns_train=pd.DataFrame(
            rng.standard_normal((n_train, 2)), index=idx[:n_train], columns=cols
        ),
        returns_test=pd.DataFrame(
            rng.standard_normal((n_test, 2)), index=idx[n_train:], columns=cols
        ),
    )


def _patch_fold_epps(
    monkeypatch: pytest.MonkeyPatch, trades_all: pd.DataFrame, captured: dict[str, object]
) -> None:
    edges = _edge("A", "B", lag=1, corr=0.3)
    monkeypatch.setattr(epps, "fold_edges", lambda fold, *a, **k: edges.copy())
    monkeypatch.setattr(epps, "_edges_5m", lambda fold, **k: edges.copy())
    monkeypatch.setattr(
        epps, "project_fixed", lambda factor, train, test: SimpleNamespace(residuals=test)
    )
    monkeypatch.setattr(epps, "load_trades_grid", lambda symbols, index, **k: trades_all)
    real_thr = epps.activity_thresholds
    real_split = epps.follower_activity_split

    def spy_thr(frame: pd.DataFrame, quantile: float = 0.5) -> pd.Series:
        captured["thr_input"] = frame
        out = real_thr(frame, quantile)
        captured["thr"] = out
        return out

    def spy_split(edges_: pd.DataFrame, res: pd.DataFrame, *a: object, **k: object) -> pd.DataFrame:
        captured["scaled"] = res
        return real_split(edges_, res, *a, **k)

    monkeypatch.setattr(epps, "activity_thresholds", spy_thr)
    monkeypatch.setattr(epps, "follower_activity_split", spy_split)


def _run_fold(fold: SimpleNamespace) -> object:
    return epps._fold_epps(
        fold,  # type: ignore[arg-type]
        quantile=0.5,
        max_ratio=0.5,
        epps_lag=1,
        min_group_obs=5,
        min_abs_corr_low=1e-3,
        alpha=0.05,
        n_shifts=5,
        min_obs=10,
        min_shift_rows=10,
        base_dir=".",
    )


def test_fold_epps_cut_uses_train_rows_only_for_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cambiar las operaciones de test no mueve los umbrales; el insumo son las filas de train."""
    n_train, n_test = 300, 300
    fold = _fake_fold(n_train, n_test)
    rng = np.random.default_rng(3)
    idx = fold.returns_train.index.append(fold.returns_test.index)
    base = pd.DataFrame(rng.integers(1, 60, (600, 2)).astype(float), index=idx, columns=["A", "B"])
    modified = base.copy()
    modified.iloc[n_train:] = modified.iloc[n_train:] * 1000 + 17
    cap1: dict[str, object] = {}
    cap2: dict[str, object] = {}
    _patch_fold_epps(monkeypatch, base, cap1)
    _run_fold(fold)
    _patch_fold_epps(monkeypatch, modified, cap2)
    _run_fold(fold)
    assert cap1["thr_input"].index.equals(fold.returns_train.index)  # type: ignore[attr-defined]
    assert len(cap1["thr_input"]) == n_train  # type: ignore[arg-type]
    pd.testing.assert_series_equal(cap1["thr"], cap2["thr"])  # type: ignore[arg-type]


# 12. coherencia de escala


def test_fold_epps_scaling_matches_lead_lag_pvalues(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fold epps scaling matches lead lag pvalues."""
    fold = _fake_fold(300, 300)
    idx = fold.returns_train.index.append(fold.returns_test.index)
    trades = pd.DataFrame(np.full((600, 2), 10.0), index=idx, columns=["A", "B"])
    cap: dict[str, object] = {}
    _patch_fold_epps(monkeypatch, trades, cap)
    _run_fold(fold)
    expected = scale_by_past_volatility(
        fold.returns_test, DEFAULT_VOL_WINDOW, min_periods=DEFAULT_VOL_MIN_PERIODS
    )
    pd.testing.assert_frame_equal(cap["scaled"], expected)  # type: ignore[arg-type]
    param = inspect.signature(lead_lag_pvalues).parameters["vol_window"]
    assert param.default == DEFAULT_VOL_WINDOW
    assert epps.DEFAULT_VOL_WINDOW is DEFAULT_VOL_WINDOW or epps.DEFAULT_VOL_WINDOW == 60
    assert epps.DEFAULT_VOL_MIN_PERIODS == DEFAULT_VOL_MIN_PERIODS


# 4. g usa t-1


def test_activity_group_uses_previous_minute() -> None:
    """Activity group uses previous minute."""
    n = 8
    ei = np.array([0.1, 1.0, 1.0, 0.3, 2.0, 2.0, 0.2, 0.4])
    ej = np.array([0.5, 0.2, 2.0, 1.0, 0.3, 1.0, 2.0, 0.6])
    idx = _index(n)
    res = pd.DataFrame({"I": ei, "J": ej}, index=idx)
    trades = pd.DataFrame({"I": 1.0, "J": 1.0}, index=idx)
    trades.iloc[2, 1] = 10.0
    trades.iloc[5, 1] = 10.0
    out = follower_activity_split(
        _edge("I", "J"), res, trades, pd.Series({"I": 5.0, "J": 5.0}), min_obs=2
    )
    # filas de alta actividad: t=3 y t=6 (barras 2 y 5); con t y t+1 mezclados saldria -1
    assert out.loc[0, "n_high"] == 2
    assert out.loc[0, "corr_high"] == pytest.approx(1.0)


# 5. signo del retardo


def test_lag_sign_source_leads() -> None:
    """Lag sign source leads."""
    rng = np.random.default_rng(5)
    n = 2000
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    b[2:] = a[:-2]
    idx = _index(n)
    res = pd.DataFrame({"A": a, "B": b}, index=idx)
    trades = pd.DataFrame(100.0, index=idx, columns=["A", "B"])
    thr = pd.Series({"A": 1.0, "B": 1.0})
    fwd = follower_activity_split(_edge("A", "B", lag=2), res, trades, thr, min_obs=500)
    rev = follower_activity_split(_edge("B", "A", lag=2), res, trades, thr, min_obs=500)
    assert fwd.loc[0, "corr_high"] == pytest.approx(1.0)
    assert abs(rev.loc[0, "corr_high"]) < 0.15


# 6. ratio NaN


def _random_pair(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    idx = _index(n)
    trades = pd.DataFrame(
        {"A": 50.0, "B": rng.choice([2.0, 50.0], size=n)}, index=idx, columns=["A", "B"]
    )
    return pd.DataFrame({"A": x, "B": np.zeros(n)}, index=idx), trades, x


def test_ratio_nan_when_group_smaller_than_min_obs() -> None:
    """Ratio nan when group smaller than min obs."""
    res, trades, x = _random_pair(2000, 2)
    res["B"] = np.r_[0.0, x[:-1]]
    trades["B"] = 50.0  # todo alta actividad: grupo bajo vacio
    out = follower_activity_split(
        _edge("A", "B"), res, trades, pd.Series({"A": 10.0, "B": 10.0}), min_obs=100
    )
    assert out.loc[0, "n_low"] == 0 and np.isnan(out.loc[0, "corr_low"])
    assert np.isnan(out.loc[0, "ratio"])


def test_ratio_nan_when_corr_low_tiny() -> None:
    """Ratio nan when corr low tiny."""
    res, trades, _ = _random_pair(4000, 3)
    res["B"] = np.random.default_rng(4).standard_normal(4000)  # sin relacion
    out = follower_activity_split(
        _edge("A", "B"),
        res,
        trades,
        pd.Series({"A": 10.0, "B": 10.0}),
        min_obs=100,
        min_abs_corr_low=0.5,
    )
    assert np.isfinite(out.loc[0, "corr_low"]) and np.isfinite(out.loc[0, "corr_high"])
    assert np.isnan(out.loc[0, "ratio"])


def test_ratio_nan_when_signs_differ() -> None:
    """Ratio nan when signs differ."""
    res, trades, x = _random_pair(4000, 5)
    low = np.r_[False, (trades["B"].to_numpy() < 10)[:-1]]
    y = np.zeros(4000)
    y[1:] = x[:-1]
    y = np.where(low, y, -y)  # +1 en grupo bajo, -1 en alto
    res["B"] = y
    out = follower_activity_split(
        _edge("A", "B"), res, trades, pd.Series({"A": 10.0, "B": 10.0}), min_obs=100
    )
    assert out.loc[0, "corr_low"] > 0.9 and out.loc[0, "corr_high"] < -0.9
    assert np.isnan(out.loc[0, "ratio"])


# 7. horizon_survival


def test_horizon_survival_cases() -> None:
    """Horizon survival cases."""
    e1 = pd.DataFrame(
        {
            "source": ["A", "A", "B"],
            "target": ["B", "C", "C"],
            "corr": [0.2, 0.2, -0.3],
        }
    )
    e5 = pd.DataFrame({"source": ["A", "B"], "target": ["B", "C"], "corr": [0.1, 0.4]})
    flags = horizon_survival(e1, e5)
    assert flags.tolist() == [True, False, False]  # B->C signo opuesto; A->C ausente
    assert flags.dtype == bool
    empty = pd.DataFrame({"source": [], "target": [], "corr": []})
    assert horizon_survival(e1, empty).tolist() == [False, False, False]


# 8. classify_epps


def test_classify_epps_rules() -> None:
    """Classify epps rules."""
    frame = pd.DataFrame(
        {
            "lag": [1, 2, 1, 1],
            "ratio": [0.1, 0.1, np.nan, 0.9],
            "survives_5m": [False, False, False, False],
        }
    )
    out = classify_epps(frame)
    assert out["upper"].tolist() == [True, False, False, False]
    assert out["lower"].tolist() == [True, False, False, False]
    out2 = classify_epps(frame, max_ratio=1.0, epps_lag=2)
    assert out2["upper"].tolist() == [False, True, False, False]


def test_classify_epps_errors() -> None:
    """Classify epps errors."""
    with pytest.raises(EppsConsistencyError):
        classify_epps(pd.DataFrame({"lag": [1], "ratio": [0.1]}))
    ok = pd.DataFrame({"lag": [1], "ratio": [0.1], "survives_5m": [False]})
    with pytest.raises(ValueError):
        classify_epps(ok, max_ratio=0.0)
    with pytest.raises(ValueError):
        classify_epps(ok, epps_lag=0)


# 9. errores de follower_activity_split


def test_split_consistency_errors() -> None:
    """Split consistency errors."""
    res, trades, _ = _random_pair(50, 9)
    thr = pd.Series({"A": 10.0, "B": 10.0})
    with pytest.raises(EppsConsistencyError):
        follower_activity_split(_edge("A", "B"), res, trades.iloc[:-1], thr, min_obs=2)
    with pytest.raises(EppsConsistencyError):
        follower_activity_split(_edge("A", "ZZ"), res, trades, thr, min_obs=2)
    with pytest.raises(EppsConsistencyError):
        follower_activity_split(_edge("ZZ", "B"), res, trades, thr, min_obs=2)
    with pytest.raises(EppsConsistencyError):
        follower_activity_split(_edge("A", "B"), res, trades, pd.Series({"A": 1.0}), min_obs=2)
    with pytest.raises(EppsConsistencyError):
        follower_activity_split(_edge("A", "B"), res, trades.drop(columns="B"), thr, min_obs=2)
    with pytest.raises(EppsConsistencyError):
        follower_activity_split(_edge("A", "B", lag=0), res, trades, thr, min_obs=2)


def test_split_parameter_errors() -> None:
    """Split parameter errors."""
    res, trades, _ = _random_pair(50, 9)
    thr = pd.Series({"A": 10.0, "B": 10.0})
    with pytest.raises(ValueError):
        follower_activity_split(_edge("A", "B"), res, trades, thr, min_obs=1)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            follower_activity_split(_edge("A", "B"), res, trades, thr, min_abs_corr_low=bad)


def test_split_lag_longer_than_data_gives_nan() -> None:
    """Split lag longer than data gives nan."""
    res, trades, _ = _random_pair(10, 9)
    out = follower_activity_split(
        _edge("A", "B", lag=50), res, trades, pd.Series({"A": 10.0, "B": 10.0}), min_obs=2
    )
    assert np.isnan(out.loc[0, "ratio"]) and out.loc[0, "n_low"] == 0 and out.loc[0, "n_high"] == 0


# 10. load_trades_grid


def _klines(opens_ms: list[int], trades: list[int]) -> pd.DataFrame:
    n = len(opens_ms)
    data: dict[str, object] = {c: np.zeros(n) for c in KLINE_COLUMNS}
    data["open_time"] = opens_ms
    data["close_time"] = [o + 59_999 for o in opens_ms]
    data["num_trades"] = trades
    return pd.DataFrame(data).astype(KLINE_DTYPES)


def test_load_trades_grid_aligns_close_time(tmp_path: Path) -> None:
    """La barra que abre en t-1 min se etiqueta en t; el hueco da NaN; cruza el cambio de mes."""
    first = pd.Timestamp("2024-01-31 23:58", tz="UTC")
    opens = [int((first + pd.Timedelta(minutes=k)).timestamp() * 1000) for k in (0, 1, 2, 4)]
    save_klines(_klines(opens, [10, 20, 30, 50]), "AAAUSDT", "1m", base_dir=tmp_path)
    index = pd.date_range(first + pd.Timedelta(minutes=1), periods=5, freq="1min")
    grid = load_trades_grid(["AAAUSDT"], index, base_dir=tmp_path)
    assert grid.index.equals(index)
    # cierres: 23:59->10, 00:00->20, 00:01->30, 00:02->NaN, 00:03->50
    assert grid["AAAUSDT"].iloc[:3].tolist() == [10.0, 20.0, 30.0]
    assert np.isnan(grid["AAAUSDT"].iloc[3])
    assert grid["AAAUSDT"].iloc[4] == 50.0
    assert grid.dtypes.iloc[0] == "float64"


# 11. aristas vacias


def test_empty_edges_keep_columns() -> None:
    """Empty edges keep columns."""
    res, trades, _ = _random_pair(50, 9)
    empty = pd.DataFrame({"source": [], "target": [], "lag": [], "corr": [], "weight": []})
    out = follower_activity_split(empty, res, trades, pd.Series({"A": 1.0, "B": 1.0}))
    assert out.empty and all(c in out.columns for c in SPLIT_COLUMNS)
    out["survives_5m"] = horizon_survival(out, empty)
    assert out["survives_5m"].empty
    classified = classify_epps(out)
    assert classified.empty and {"upper", "lower"} <= set(classified.columns)
    row = epps._fold_row("F", classified, 0, 1)
    assert list(row) == FOLD_COLUMNS
    assert row["n_edges"] == 0 and row["n_upper"] == 0 and np.isnan(row["frac_upper"])


def test_study_epps_no_folds_gives_empty_tables() -> None:
    """Study epps no folds gives empty tables."""
    result = study_epps([], universe=pd.DataFrame())
    assert list(result.edges.columns) == EDGE_COLUMNS and result.edges.empty
    assert list(result.folds.columns) == FOLD_COLUMNS and result.folds.empty


def test_study_epps_invalid_parameters() -> None:
    """Study epps invalid parameters."""
    for kwargs in (
        {"quantile": 1.0},
        {"alpha": 0.0},
        {"max_ratio": -1.0},
        {"epps_lag": 0},
        {"min_group_obs": 1},
        {"n_shifts": 0},
        {"min_abs_corr_low": 0.0},
    ):
        with pytest.raises(ValueError):
            study_epps([], universe=pd.DataFrame(), **kwargs)  # type: ignore[arg-type]


# 13. CLI y tablas


def _result() -> EppsResult:
    edges = pd.DataFrame([["F", "A", "B", 1, 0.3, 0.3, 0.2, 0.01, 10, 10, 0.05, True, True, True]])
    edges.columns = EDGE_COLUMNS
    folds = pd.DataFrame([dict.fromkeys(FOLD_COLUMNS, 0.5)])
    return EppsResult(edges, folds)


def test_write_epps_tables(tmp_path: Path) -> None:
    """Write epps tables."""
    paths = write_epps_tables(_result(), out_dir=tmp_path)
    assert [p.name for p in paths] == ["epps_folds.csv", "epps_edges.csv"]
    assert list(pd.read_csv(tmp_path / "epps_edges.csv").columns) == EDGE_COLUMNS
    assert list(pd.read_csv(tmp_path / "epps_folds.csv").columns) == FOLD_COLUMNS


def test_cli_epps_control_ok(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Cli epps control ok."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> EppsResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _result()

    monkeypatch.setattr(cli, "study_epps", fake_study)
    code = cli.main(
        ["epps-control", "--tests", "2024-01-01", "--out-dir", str(tmp_path), "--rebuild"]
    )
    assert code == 0
    assert calls["tests"] == ["2024-01-01"] and calls["kwargs"] == {"rebuild": True}
    assert (tmp_path / "epps_edges.csv").exists() and (tmp_path / "epps_folds.csv").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["epps-control", "--tests", "garbage"],
        ["epps-control", "--tests", "2024-02-15"],
        ["epps-control", "--tests"],
    ],
)
def test_cli_epps_control_invalid_arguments_exit_2(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    """Cli epps control invalid arguments exit 2."""

    def must_not_run(*a: object, **k: object) -> EppsResult:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_epps", must_not_run)
    assert cli.main(argv) == 2


def test_cli_epps_control_job_failure_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cli epps control job failure exits 1."""

    def boom(*a: object, **k: object) -> EppsResult:
        raise RuntimeError("fallo")

    monkeypatch.setattr(cli, "study_epps", boom)
    assert cli.main(["epps-control", "--tests", "2024-01-01"]) == 1
