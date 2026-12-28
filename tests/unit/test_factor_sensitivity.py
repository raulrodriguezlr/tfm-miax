"""Tests de la sensibilidad del grafo al factor (MIAX-056): metricas, estudio, tablas y CLI."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.factor_sensitivity as study
from miax.eval.beta_study import FoldData
from miax.eval.factor_sensitivity import (
    FOLD_COLUMNS,
    SENSITIVITY_MAKERS,
    SUMMARY_COLUMNS,
    FactorSensitivityResult,
    _verdict,
    compare_edge_sets,
    study_factor_sensitivity,
    write_factor_sensitivity_tables,
)
from miax.features.factor import FactorModel
from miax.features.factor_btc import BtcFactor
from miax.features.factor_lagged import LaggedFactor
from miax.features.factor_loo import LooMeanFactor
from miax.features.factor_mean import MeanFactor
from miax.features.factor_pca import PcaFactor
from miax.graph.edges import EDGE_COLUMNS
from miax.utils.config import ConfigError

N_ROWS, N_COINS = 1500, 6
SYMS = ["BTCUSDT"] + [f"S{i}USDT" for i in range(N_COINS - 1)]
TESTS = ["2023-01-01", "2023-04-01"]
# Parametros pequenos para que el pooled corra rapido sobre 1500 minutos.
FAST: dict[str, object] = {"n_shifts": 20, "min_obs": 200, "min_shift_rows": 50}


def _edges(rows: list[tuple[str, str, int, float, int]]) -> pd.DataFrame:
    """Aristas minimas: (source, target, lag, corr con signo, n_obs fijo)."""
    frame = pd.DataFrame(
        {
            "source": [r[0] for r in rows],
            "target": [r[1] for r in rows],
            "lag": pd.array([r[2] for r in rows], dtype="Int64"),
            "weight": [abs(r[3]) for r in rows],
            "corr": [r[3] for r in rows],
            "sign": [1 if r[3] > 0 else -1 for r in rows],
            "q_value": [0.01] * len(rows),
            "n_obs": [r[4] for r in rows],
        },
        columns=EDGE_COLUMNS,
    )
    return frame


REF = _edges(
    [
        ("A", "B", 1, 0.30, 100),
        ("A", "C", 2, 0.20, 100),
        ("D", "B", 1, -0.10, 100),
        ("D", "A", 3, 0.05, 100),
    ]
)


# --- compare_edge_sets ---


def test_compare_by_hand() -> None:
    """Jaccard, signos, retardos, Spearman y lideres calculados a mano."""
    other = _edges(
        [
            ("A", "B", 1, 0.40, 100),  # igual signo y lag
            ("A", "C", 1, -0.10, 100),  # signo y lag distintos
            ("D", "B", 1, -0.05, 100),  # igual
            ("E", "A", 1, 0.20, 100),  # solo en other
        ]
    )
    out = compare_edge_sets({"mean": REF, "x": other}).set_index("factor")
    row = out.loc["x"]
    assert row["n_edges"] == 4
    assert row["jaccard"] == pytest.approx(3 / 5)
    assert row["sign_agreement"] == pytest.approx(2 / 3)
    assert row["lag_agreement"] == pytest.approx(2 / 3)
    # comunes: pesos ref (.3,.2,.1) frente a (.4,.1,.05): mismo orden, Spearman 1
    assert row["weight_spearman"] == pytest.approx(1.0)
    # lideres ref {A:2, D:2}, other {A:2, D:1, E:1}: con top_k=5 coinciden A y D
    assert row["top_leaders_overlap"] == 2


def test_compare_reference_row_is_identity() -> None:
    """La fila de la referencia sale con jaccard 1 y concordancias 1."""
    row = compare_edge_sets({"mean": REF, "x": REF}).set_index("factor").loc["mean"]
    assert row["jaccard"] == 1.0 and row["sign_agreement"] == 1.0 and row["lag_agreement"] == 1.0
    assert row["n_edges"] == 4 and row["top_leaders_overlap"] == 2


def test_compare_top_leaders_ties_by_name_and_top_k() -> None:
    """Con top_k=1 los empates se rompen por nombre: A en la referencia."""
    other = _edges([("D", "B", 1, 0.1, 100), ("D", "C", 1, 0.1, 100)])
    out = compare_edge_sets({"mean": REF, "x": other}, top_k=1).set_index("factor")
    assert out.loc["x", "top_leaders_overlap"] == 0  # ref {A}, other {D}
    assert compare_edge_sets({"mean": REF, "x": REF}, top_k=1).iloc[1]["top_leaders_overlap"] == 1
    # Z (posterior por nombre) aparece primero con las mismas aristas que A: debe salir A.
    reversed_ties = _edges([("Z", "B", 1, 0.1, 100), ("A", "B", 1, 0.1, 100)])
    only_a = _edges([("A", "C", 1, 0.1, 100)])
    out = compare_edge_sets({"mean": reversed_ties, "x": only_a}, top_k=1).set_index("factor")
    assert out.loc["x", "top_leaders_overlap"] == 1  # ref {A}, no {Z}


def test_compare_empty_factor_and_empty_reference() -> None:
    """Un factor sin aristas da jaccard 0 y NaN en el resto; unión vacia da NaN."""
    empty = _edges([])
    out = compare_edge_sets({"mean": REF, "x": empty}).set_index("factor")
    assert out.loc["x", "n_edges"] == 0 and out.loc["x", "jaccard"] == 0.0
    assert np.isnan(out.loc["x", "sign_agreement"]) and np.isnan(out.loc["x", "weight_spearman"])
    assert out.loc["x", "top_leaders_overlap"] == 0
    both = compare_edge_sets({"mean": empty, "x": empty}).set_index("factor")
    assert np.isnan(both.loc["x", "jaccard"])


def test_compare_spearman_needs_three_common_edges() -> None:
    """Con menos de 3 aristas comunes el Spearman es NaN."""
    other = _edges([("A", "B", 1, 0.3, 100), ("A", "C", 2, 0.2, 100)])
    out = compare_edge_sets({"mean": REF, "x": other}).set_index("factor")
    assert np.isnan(out.loc["x", "weight_spearman"]) and out.loc["x", "sign_agreement"] == 1.0


def test_compare_direction_matters() -> None:
    """A->B y B->A son pares distintos."""
    flipped = _edges([("B", "A", 1, 0.3, 100)])
    out = compare_edge_sets({"mean": _edges([("A", "B", 1, 0.3, 100)]), "x": flipped})
    assert out.set_index("factor").loc["x", "jaccard"] == 0.0


def test_compare_missing_reference_raises() -> None:
    """Sin la referencia entre los factores es ValueError."""
    with pytest.raises(ValueError, match="referencia"):
        compare_edge_sets({"x": REF}, reference="mean")


def test_compare_duplicate_pairs_raise() -> None:
    """Un par repetido en un factor es ValueError."""
    dup = _edges([("A", "B", 1, 0.3, 100), ("A", "B", 2, 0.2, 100)])
    with pytest.raises(ValueError, match="duplicadas"):
        compare_edge_sets({"mean": REF, "x": dup})


# --- veredicto ---


@pytest.mark.parametrize(
    ("jaccard", "sign", "expected"),
    [
        (0.5, 0.9, "insensible"),
        (0.8, 0.89, "parcialmente sensible"),
        (0.4, 1.0, "parcialmente sensible"),
        (0.3, 1.0, "parcialmente sensible"),
        (0.29, 1.0, "sensible"),
        (float("nan"), 1.0, "sin datos"),
        (0.7, float("nan"), "parcialmente sensible"),
    ],
)
def test_verdict_rule(jaccard: float, sign: float, expected: str) -> None:
    """La regla fijada: insensible >=(0.5, 0.9), sensible jaccard <0.3, en medio parcial."""
    got = _verdict(
        jaccard, sign, insensitive_jaccard=0.5, insensitive_sign=0.9, sensitive_jaccard=0.3
    )
    assert got == expected


# --- estudio de punta a punta ---


def _frame(start: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=N_ROWS, freq="min", tz="UTC")
    common = rng.normal(0, 0.001, N_ROWS)
    data = common[:, None] * np.linspace(0.5, 1.5, N_COINS) + rng.normal(
        0, 0.001, (N_ROWS, N_COINS)
    )
    # S0 lidera a S1 y S2 con retardo 1: estructura de lead-lag para que haya aristas.
    lead = data[:, 1].copy()
    data[1:, 2] += 1.5 * lead[:-1]
    data[1:, 3] += 1.5 * lead[:-1]
    return pd.DataFrame(data, index=idx, columns=SYMS)


def _fold(test_start: pd.Timestamp) -> FoldData:
    month = test_start.month
    train = _frame("2023-01-01", seed=month)
    test = _frame("2024-01-01", seed=100 + month)
    return FoldData(
        f"{test_start:%Y-%m-%d}", SYMS, SYMS, pd.Series(1.0, index=SYMS), train, test,
        test_start - pd.Timedelta(days=365), test_start, test_start + pd.Timedelta(days=90),
    )  # fmt: skip


MAKERS: dict[str, Callable[[], FactorModel]] = {
    "mean": lambda: MeanFactor(min_periods=100),
    "pca": lambda: PcaFactor(min_periods=100),
    "btc": lambda: BtcFactor(min_periods=100),
    "loo_mean": lambda: LooMeanFactor(min_periods=100),
    "lagged_mean": lambda: LaggedFactor(MeanFactor(min_periods=100), min_periods=100),
}


@pytest.fixture
def fake_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye `load_fold` por folds sinteticos sin red ni cache."""
    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))


def _run(**kwargs: object) -> FactorSensitivityResult:
    base: dict[str, object] = {"universe": pd.DataFrame(), "makers": MAKERS, **FAST}
    return study_factor_sensitivity(TESTS, **{**base, **kwargs})  # type: ignore[arg-type]


def test_study_end_to_end(fake_folds: None) -> None:
    """Salen 2 folds x 5 factores, la referencia con jaccard 1 y el resumen con veredicto."""
    result = _run()
    assert list(result.folds.columns) == FOLD_COLUMNS
    assert len(result.folds) == 2 * len(MAKERS)
    assert (result.folds["error"] == "").all()
    mean_rows = result.folds[result.folds["factor"] == "mean"]
    assert (mean_rows["n_edges"] > 0).all() and (mean_rows["jaccard"] == 1.0).all()
    summary = result.summary.set_index("factor")
    assert list(result.summary.columns) == SUMMARY_COLUMNS
    assert list(summary.index) == list(MAKERS)
    assert summary.loc["mean", "verdict"] == "referencia"
    assert bool(summary.loc["btc", "market_factor"]) is False
    assert bool(summary.loc["pca", "market_factor"]) is True
    assert set(summary["verdict"]) <= {
        "referencia", "insensible", "parcialmente sensible", "sensible", "sin datos",
    }  # fmt: skip
    assert (summary["n_folds"] == 2).all()


def test_study_is_deterministic(fake_folds: None) -> None:
    """Dos ejecuciones dan las mismas tablas (semillas fijas)."""
    a, b = _run(), _run()
    pd.testing.assert_frame_equal(a.folds, b.folds)
    pd.testing.assert_frame_equal(a.summary, b.summary)


def test_study_factor_fit_failure_is_reported(
    fake_folds: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un factor cuyo ajuste falla deja el error en su fila y no tumba el estudio."""

    class Broken(MeanFactor):
        def fit(self, returns: pd.DataFrame) -> Self:
            raise ValueError("sin datos")

    result = _run(makers={**MAKERS, "loo_mean": Broken})
    bad = result.folds[result.folds["factor"] == "loo_mean"]
    assert (bad["error"] == "ajuste del factor fallido").all() and bad["jaccard"].isna().all()
    assert result.summary.set_index("factor").loc["loo_mean", "verdict"] == "sin datos"


def test_study_reference_failure_marks_all_rows(fake_folds: None) -> None:
    """Si la referencia no da grafo, todas las filas del fold llevan error."""

    class Broken(MeanFactor):
        def fit(self, returns: pd.DataFrame) -> Self:
            raise ValueError("sin datos")

    result = _run(makers={**MAKERS, "mean": Broken})
    assert (result.folds["error"] != "").all()


def test_study_unknown_reference_raises(fake_folds: None) -> None:
    """Una referencia fuera de los factores es ValueError."""
    with pytest.raises(ValueError, match="referencia"):
        _run(reference="nope")


def test_study_inconsistent_thresholds_raise(fake_folds: None) -> None:
    """sensitive_jaccard mayor que insensitive_jaccard es ValueError."""
    with pytest.raises(ValueError, match="sensitive_jaccard"):
        _run(sensitive_jaccard=0.8)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"fdr_method": "xx"},
        {"max_lag": 0},
        {"min_abs_corr": -0.1},
        {"min_abs_corr": float("nan")},
        {"n_shifts": 0},
        {"min_obs": 1},
        {"min_shift_rows": 5},
        {"top_k": 0},
    ],
)
def test_study_invalid_api_params_fail_early(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parametros invalidos lanzan ValueError antes de cargar ningun fold."""

    def must_not_load(*args: object, **kw: object) -> FoldData:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(study, "load_fold", must_not_load)
    monkeypatch.setattr(study, "load_universe", must_not_load)
    with pytest.raises(ValueError):
        study_factor_sensitivity(TESTS, makers=MAKERS, **kwargs)  # type: ignore[arg-type]


def test_default_makers() -> None:
    """Los cinco factores del plan, con las clases esperadas."""
    assert list(SENSITIVITY_MAKERS) == ["mean", "pca", "btc", "loo_mean", "lagged_mean"]
    assert isinstance(SENSITIVITY_MAKERS["lagged_mean"](), LaggedFactor)
    assert isinstance(SENSITIVITY_MAKERS["loo_mean"](), LooMeanFactor)


# --- antifuga ---


def test_factor_is_fitted_only_on_train(fake_folds: None) -> None:
    """El factor se ajusta con datos estrictamente anteriores a test."""
    seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    class Spy(MeanFactor):
        def fit(self, returns: pd.DataFrame) -> Self:
            seen.append((returns.index.min(), returns.index.max()))
            return super().fit(returns)

    _run(makers={"mean": lambda: Spy(min_periods=100)})
    test_first = _fold(pd.Timestamp("2023-01-01", tz="UTC")).returns_test.index.min()
    assert len(seen) == len(TESTS)
    assert all(last < test_first for _, last in seen)


# --- tablas ---


def test_write_tables_deterministic_and_formatted(fake_folds: None, tmp_path: Path) -> None:
    """Dos escrituras dan ficheros identicos, con LF y sin ceros de relleno."""
    first = write_factor_sensitivity_tables(_run(), out_dir=tmp_path / "a")
    second = write_factor_sensitivity_tables(_run(), out_dir=tmp_path / "b")
    assert [p.name for p in first] == [
        "factor_sensitivity_folds.csv",
        "factor_sensitivity_summary.csv",
    ]
    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes()
        assert b"\r" not in a.read_bytes()


# --- CLI ---


def _fake_result() -> FactorSensitivityResult:
    return FactorSensitivityResult(pd.DataFrame(), pd.DataFrame({"factor": ["mean"]}))


def test_registry_has_factor_sensitivity() -> None:
    """El registro incluye el subcomando."""
    assert "factor-sensitivity" in cli._COMMANDS


def test_cli_is_a_thin_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parsea, llama al estudio y a la escritura y devuelve 0."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> FactorSensitivityResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _fake_result()

    monkeypatch.setattr(cli, "study_factor_sensitivity", fake_study)
    monkeypatch.setattr(cli, "write_factor_sensitivity_tables", lambda r: calls.setdefault("w", r))
    argv = ["factor-sensitivity", "--tests", "2024-01-01", "--reference", "pca", "--rebuild"]
    assert cli.main(argv) == 0
    assert calls["tests"] == ["2024-01-01"] and "w" in calls
    assert calls["kwargs"] == {"reference": "pca", "rebuild": True}


def test_cli_defaults_to_twelve_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin --tests usa los 12 trimestres y la referencia mean."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> FactorSensitivityResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _fake_result()

    monkeypatch.setattr(cli, "study_factor_sensitivity", fake_study)
    monkeypatch.setattr(cli, "write_factor_sensitivity_tables", lambda r: None)
    assert cli.main(["factor-sensitivity"]) == 0
    assert len(calls["tests"]) == 12  # type: ignore[arg-type]
    assert calls["kwargs"] == {"reference": "mean", "rebuild": False}


@pytest.mark.parametrize(
    "exc",
    [ValueError("x"), RuntimeError("x"), OSError("disco"), ConfigError("config")],
)
def test_cli_job_failure_exits_1(
    exc: Exception, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Los errores esperados salen con 1 y sin traceback."""

    def boom(tests: list[str], **kwargs: object) -> FactorSensitivityResult:
        raise exc

    monkeypatch.setattr(cli, "study_factor_sensitivity", boom)
    assert cli.main(["factor-sensitivity", "--tests", "2024-01-01"]) == 1
    assert "Traceback" not in caplog.text


def test_cli_write_failure_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un OSError al escribir tambien sale con 1."""
    monkeypatch.setattr(cli, "study_factor_sensitivity", lambda tests, **kw: _fake_result())

    def boom(result: FactorSensitivityResult) -> None:
        raise OSError("sin permisos")

    monkeypatch.setattr(cli, "write_factor_sensitivity_tables", boom)
    assert cli.main(["factor-sensitivity", "--tests", "2024-01-01"]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["factor-sensitivity", "--tests", "2023-02-01"],
        ["factor-sensitivity", "--tests", "no-es-fecha"],
        ["factor-sensitivity", "--reference", "nope"],
        ["factor-sensitivity", "--tests"],
        ["factor-sensitivity", "--desconocido"],
    ],
)
def test_cli_invalid_arguments_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos salen con 2 sin ejecutar el estudio."""

    def must_not_run(*args: object, **kwargs: object) -> FactorSensitivityResult:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_factor_sensitivity", must_not_run)
    assert cli.main(argv) == 2


def test_cli_end_to_end_with_synthetic_folds(
    fake_folds: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """El estudio real corre bajo la CLI con folds inyectados y escribe en tmp_path."""
    real_study, real_write = study_factor_sensitivity, write_factor_sensitivity_tables
    monkeypatch.setattr(
        cli,
        "study_factor_sensitivity",
        lambda tests, **kw: real_study(
            tests,
            universe=pd.DataFrame(),
            makers=MAKERS,
            **FAST,
            **kw,  # type: ignore[arg-type]
        ),
    )
    monkeypatch.setattr(
        cli, "write_factor_sensitivity_tables", lambda r: real_write(r, out_dir=tmp_path)
    )
    assert cli.main(["factor-sensitivity", "--tests", *TESTS]) == 0
    folds = pd.read_csv(tmp_path / "factor_sensitivity_folds.csv")
    summary = pd.read_csv(tmp_path / "factor_sensitivity_summary.csv")
    assert list(folds.columns) == FOLD_COLUMNS and len(folds) == 2 * len(MAKERS)
    assert list(summary.columns) == SUMMARY_COLUMNS
    assert summary.set_index("factor").loc["mean", "verdict"] == "referencia"


def test_study_reference_failure_summary_has_no_data_verdict(fake_folds: None) -> None:
    """Sin grafo de la referencia en ningun fold, los demas factores salen 'sin datos'."""

    class Broken(MeanFactor):
        def fit(self, returns: pd.DataFrame) -> Self:
            raise ValueError("sin datos")

    summary = _run(makers={**MAKERS, "mean": Broken}).summary.set_index("factor")
    assert (summary.drop(index="mean")["verdict"] == "sin datos").all()
    assert (summary["n_folds"] == 0).all()


# --- returns_edges con ventana (MIAX-236) ---


def test_returns_edges_vol_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """La ventana explicita por defecto no cambia nada; otra ventana y su minimo llegan."""
    frame = _frame("2024-01-01", seed=3)
    frame *= np.exp(np.sin(np.arange(N_ROWS) / 15.0) * 2.0)[:, None]
    base = study.returns_edges(frame, **FAST)  # type: ignore[arg-type]
    same = study.returns_edges(frame, vol_window=60, **FAST)  # type: ignore[arg-type]
    other = study.returns_edges(frame, vol_window=15, vol_min_periods=8, **FAST)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(base, same)
    assert len(base) and not base.equals(other)

    seen: dict[str, object] = {}
    real = study.lead_lag_pvalues

    def spy(*args: object, **kwargs: object) -> pd.DataFrame:
        seen.update(kwargs)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(study, "lead_lag_pvalues", spy)
    study.returns_edges(frame, vol_window=15, vol_min_periods=8, **FAST)  # type: ignore[arg-type]
    assert (seen["vol_window"], seen["vol_min_periods"]) == (15, 8)
