"""Tests de la calibracion de la poda del grafo (MIAX-068): metricas, eleccion, tablas y CLI."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.factor_sensitivity as sens
import miax.eval.prune_study as ps
from miax.eval.beta_study import FoldData, ResidualFit, fold_windows
from miax.eval.factor_sensitivity import FactorFitError, fold_edges
from miax.eval.prune_study import (
    CALIBRATION_TESTS,
    DEFAULT_MAX_DENSITY,
    DEFAULT_MIN_IN_COVERAGE,
    FOLD_COLUMNS,
    SUMMARY_COLUMNS,
    choose_pruning,
    study_pruning,
    summarize_pruning,
    write_pruning_tables,
)
from miax.features.factor_mean import MeanFactor
from miax.utils.config import ConfigError

KEPT = ["A", "B", "C", "D"]
# D queda aislado; A tiene salientes pero ningun entrante; B<->C son reciprocas.
RAW_ROWS = [("A", "B", 0.5), ("A", "C", 0.4), ("B", "C", 0.3), ("C", "B", 0.2)]
TESTS = ["2022-01-01", "2022-04-01"]


def _raw() -> pd.DataFrame:
    """Aristas sin podar del fold simulado."""
    return pd.DataFrame(
        {
            "source": [r[0] for r in RAW_ROWS],
            "target": [r[1] for r in RAW_ROWS],
            "lag": pd.array([1] * len(RAW_ROWS), dtype="Int64"),
            "weight": [r[2] for r in RAW_ROWS],
            "corr": [r[2] for r in RAW_ROWS],
            "sign": [1] * len(RAW_ROWS),
            "q_value": [0.01] * len(RAW_ROWS),
            "n_obs": [1000] * len(RAW_ROWS),
        }
    )


def _fold(test_start: pd.Timestamp) -> FoldData:
    """Fold minimo: solo importan `label` y `kept`."""
    empty = pd.DataFrame()
    return FoldData(
        f"{test_start:%Y-%m-%d}", KEPT, KEPT, pd.Series(1.0, index=KEPT), empty, empty,
        test_start - pd.Timedelta(days=365), test_start, test_start + pd.Timedelta(days=90),
    )  # fmt: skip


@pytest.fixture
def fake_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye `load_fold` y `fold_edges` por un fold y un grafo conocidos."""
    monkeypatch.setattr(ps, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(ps, "fold_edges", lambda fold, make_model, **kw: _raw())


def _run(
    tests: list[str] | None = None,
    floors: tuple[float, ...] = (0.0, 0.25, 0.35),
    ks: tuple[int | None, ...] = (1, None),
) -> pd.DataFrame:
    return study_pruning(tests or TESTS, floors=floors, max_in_degrees=ks, universe=pd.DataFrame())


def _row(table: pd.DataFrame, fold: str, floor: float, k: int | None) -> pd.Series:
    mask = (table["fold"] == fold) & (table["min_abs_corr"] == floor)
    mask &= table["max_in_degree"].isna() if k is None else table["max_in_degree"] == k
    assert mask.sum() == 1
    return table[mask].iloc[0]


def test_metrics_by_hand(fake_folds: None) -> None:
    """Densidad, cobertura, aislados, peso retenido y reciprocas calculados a mano."""
    table = _run()
    assert list(table.columns) == FOLD_COLUMNS
    assert len(table) == len(TESTS) * 3 * 2
    assert (table["error"] == "").all()
    full = _row(table, "2022-01-01", 0.0, None)
    assert full["n_nodes"] == 4 and full["n_edges_raw"] == 4 and full["n_edges"] == 4
    assert full["density"] == pytest.approx(4 / 12)
    assert full["in_coverage"] == pytest.approx(2 / 4)  # A tiene salientes pero no cuenta
    assert full["isolated_share"] == pytest.approx(1 / 4)  # D
    assert full["weight_kept"] == pytest.approx(1.0)
    assert full["reciprocal_pairs"] == 1
    top1 = _row(table, "2022-01-01", 0.0, 1)
    assert top1["n_edges"] == 2 and top1["reciprocal_pairs"] == 0
    assert top1["weight_kept"] == pytest.approx((0.5 + 0.4) / 1.4)
    assert top1["in_coverage"] == pytest.approx(2 / 4)
    floored = _row(table, "2022-01-01", 0.35, None)
    assert floored["n_edges"] == 2 and floored["density"] == pytest.approx(2 / 12)
    assert floored["weight_kept"] == pytest.approx(0.9 / 1.4)


def test_max_in_degree_none_is_na(fake_folds: None) -> None:
    """`max_in_degree` None sale como <NA> y una fila por combinacion."""
    table = _run(floors=(0.0,), ks=(2, None))
    assert str(table["max_in_degree"].dtype) == "Int64"
    assert table["max_in_degree"].isna().sum() == len(TESTS)
    assert len(table) == len(TESTS) * 2


def test_fold_failures_leave_error_rows_and_study_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallos en `load_fold` y en `fold_edges` dejan filas con error y NaN; el resto sigue."""

    def load(start: pd.Timestamp, **kw: object) -> FoldData:
        if f"{start:%Y-%m-%d}" == "2022-01-01":
            raise ValueError("sin cache")
        return _fold(start)

    def edges(fold: FoldData, make_model: Callable[[], MeanFactor], **kw: object) -> pd.DataFrame:
        if fold.label == "2022-04-01":
            raise FactorFitError("ajuste del factor fallido")
        return _raw()

    monkeypatch.setattr(ps, "load_fold", load)
    monkeypatch.setattr(ps, "fold_edges", edges)
    table = _run(tests=["2022-01-01", "2022-04-01", "2022-07-01"], floors=(0.0,), ks=(1,))
    by_fold = table.set_index("fold")
    assert by_fold.loc["2022-01-01", "error"] == "sin cache"
    assert by_fold.loc["2022-04-01", "error"] == "ajuste del factor fallido"
    assert by_fold.loc["2022-07-01", "error"] == ""
    for label in ("2022-01-01", "2022-04-01"):
        assert np.isnan(by_fold.loc[label, "density"]) and pd.isna(by_fold.loc[label, "n_edges"])
    assert by_fold.loc["2022-07-01", "n_edges"] == 2


def test_summarize_ignores_error_folds() -> None:
    """La mediana solo usa folds sin error."""
    folds = _manual_folds(
        [
            ("f1", 0.0, None, 0.1, 0.95, 10, ""),
            ("f2", 0.0, None, 0.9, 0.10, 1000, "roto"),
            ("f3", 0.0, None, 0.3, 0.97, 30, ""),
        ]
    )
    summary = summarize_pruning(folds)
    assert list(summary.columns) == SUMMARY_COLUMNS
    row = summary.iloc[0]
    assert row["n_folds"] == 2 and row["n_edges"] == 20
    assert row["density"] == pytest.approx(0.2) and pd.isna(row["max_in_degree"])


def _manual_folds(
    rows: list[tuple[str, float, int | None, float, float, int, str]],
) -> pd.DataFrame:
    """Tabla por fold con (fold, suelo, k, densidad, cobertura, n_edges, error)."""
    frame = pd.DataFrame(
        [
            {
                **dict.fromkeys(FOLD_COLUMNS, np.nan),
                "fold": f,
                "min_abs_corr": floor,
                "max_in_degree": k,
                "density": d,
                "in_coverage": c,
                "n_edges": n,
                "error": e,
            }
            for f, floor, k, d, c, n, e in rows
        ],
        columns=FOLD_COLUMNS,
    )
    frame["max_in_degree"] = frame["max_in_degree"].astype("Int64")
    return frame


def test_choose_least_aggressive_among_candidates() -> None:
    """Entre las que cumplen, gana la de mas aristas; las que no cumplen se descartan."""
    folds = _manual_folds(
        [
            ("f", 0.0, None, 0.50, 0.99, 500, ""),  # densa: descartada
            ("f", 0.0, 8, 0.15, 0.95, 150, ""),
            ("f", 0.0, 3, 0.08, 0.95, 80, ""),
            ("f", 0.02, None, 0.05, 0.50, 900, ""),  # poca cobertura: descartada
        ]
    )
    best = choose_pruning(folds)
    assert best is not None and best["max_in_degree"] == 8 and best["min_abs_corr"] == 0.0


def test_choose_tiebreak_lower_floor_then_higher_k_with_none_infinite() -> None:
    """Empate en aristas: menor suelo; luego mayor k, con None como infinito."""
    floors = _manual_folds([("f", 0.02, 5, 0.1, 0.95, 100, ""), ("f", 0.01, 5, 0.1, 0.95, 100, "")])
    assert choose_pruning(floors)["min_abs_corr"] == 0.01  # type: ignore[index]
    ks = _manual_folds(
        [
            ("f", 0.0, 5, 0.1, 0.95, 100, ""),
            ("f", 0.0, None, 0.1, 0.95, 100, ""),
            ("f", 0.0, 8, 0.1, 0.95, 100, ""),
        ]
    )
    assert pd.isna(choose_pruning(ks)["max_in_degree"])  # type: ignore[index]
    ks_finite = ks[ks["max_in_degree"].notna()]
    assert choose_pruning(ks_finite)["max_in_degree"] == 8  # type: ignore[index]


def test_choose_returns_none_and_warns_when_nothing_qualifies(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Sin candidatas devuelve None y avisa."""
    folds = _manual_folds([("f", 0.0, 3, 0.5, 0.95, 100, "")])
    with caplog.at_level(logging.WARNING):
        assert choose_pruning(folds) is None
    assert "Ninguna combinacion" in caplog.text


def test_choose_respects_thresholds() -> None:
    """Con otros umbrales cambia la combinacion elegida."""
    folds = _manual_folds([("f", 0.0, 3, 0.10, 0.80, 100, ""), ("f", 0.0, 5, 0.30, 0.95, 300, "")])
    assert choose_pruning(folds) is None
    assert choose_pruning(folds, min_in_coverage=0.7)["max_in_degree"] == 3  # type: ignore[index]
    assert choose_pruning(folds, max_density=0.4)["max_in_degree"] == 5  # type: ignore[index]
    assert choose_pruning(folds, max_density=0.05, min_in_coverage=0.7) is None
    assert DEFAULT_MAX_DENSITY == 0.20 and DEFAULT_MIN_IN_COVERAGE == 0.90


def test_write_tables(fake_folds: None, tmp_path: Path) -> None:
    """Escribe las dos tablas con el prefijo y las columnas esperadas."""
    folds = _run()
    paths = write_pruning_tables(folds, summarize_pruning(folds), prefix="x", out_dir=tmp_path)
    assert [p.name for p in paths] == ["prune_x_folds.csv", "prune_x_summary.csv"]
    assert list(pd.read_csv(tmp_path / "prune_x_folds.csv").columns) == FOLD_COLUMNS
    assert list(pd.read_csv(tmp_path / "prune_x_summary.csv").columns) == SUMMARY_COLUMNS
    assert b"\r" not in (tmp_path / "prune_x_folds.csv").read_bytes()


def test_calibration_tests_are_2022_and_outside_d37() -> None:
    """Cuatro trimestres de 2022, validos como fold y fuera de 2023T1-2025T4."""
    assert len(CALIBRATION_TESTS) == 4
    for text in CALIBRATION_TESTS:
        start = pd.Timestamp(text, tz="UTC")
        fold_windows(start)
        assert start.year == 2022
        assert not (
            pd.Timestamp("2023-01-01", tz="UTC") <= start < pd.Timestamp("2026-01-01", tz="UTC")
        )
    assert [pd.Timestamp(t).quarter for t in CALIBRATION_TESTS] == [1, 2, 3, 4]


def test_fold_edges_raises_fit_error_when_factor_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si el ajuste del factor falla, `fold_edges` lanza FactorFitError (subclase de ValueError)."""
    failed = ResidualFit(pd.DataFrame(), pd.Series(dtype="float64"), 1, 1, None)
    monkeypatch.setattr(sens, "project_fixed", lambda make_model, fit, test: failed)
    fold = _fold(pd.Timestamp("2022-01-01", tz="UTC"))
    with pytest.raises(FactorFitError, match="ajuste"):
        fold_edges(fold, MeanFactor)
    assert issubclass(FactorFitError, ValueError)


# --- CLI ---


def _patch_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    real_write = write_pruning_tables
    monkeypatch.setattr(
        cli,
        "write_pruning_tables",
        lambda f, s, prefix: real_write(f, s, prefix=prefix, out_dir=tmp_path),
    )


def test_cli_registered_and_end_to_end(
    fake_folds: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """El subcomando corre con folds simulados, escribe en tmp_path y sale con 0."""
    assert "prune-study" in cli._COMMANDS
    _patch_cli(monkeypatch, tmp_path)
    real_study = study_pruning
    seen: dict[str, object] = {}

    def fake_study(tests: list[str], **kw: object) -> pd.DataFrame:
        seen["tests"] = tests
        return real_study(
            tests, universe=pd.DataFrame(), floors=(0.0, 0.35), max_in_degrees=(1, None)
        )

    monkeypatch.setattr(cli, "study_pruning", fake_study)
    assert cli.main(["prune-study", "--prefix", "t"]) == 0
    assert seen["tests"] == list(CALIBRATION_TESTS)
    assert (tmp_path / "prune_t_folds.csv").exists() and (tmp_path / "prune_t_summary.csv").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["prune-study", "--tests", "2022-02-01"],
        ["prune-study", "--tests", "no-fecha"],
        ["prune-study", "--max-density", "0"],
        ["prune-study", "--max-density", "1.5"],
        ["prune-study", "--min-in-coverage", "2"],
        ["prune-study", "--prefix", "a/b"],
    ],
)
def test_cli_invalid_arguments_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos salen con 2 sin ejecutar el estudio."""

    def must_not_run(*a: object, **kw: object) -> pd.DataFrame:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_pruning", must_not_run)
    assert cli.main(argv) == 2


@pytest.mark.parametrize(
    "exc", [ValueError("x"), OSError("x"), RuntimeError("x"), ConfigError("x")]
)
def test_cli_job_failure_exits_1(exc: Exception, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo del trabajo sale con 1, sin traceback."""

    def boom(*a: object, **kw: object) -> pd.DataFrame:
        raise exc

    monkeypatch.setattr(cli, "study_pruning", boom)
    assert cli.main(["prune-study", "--tests", "2022-01-01"]) == 1
