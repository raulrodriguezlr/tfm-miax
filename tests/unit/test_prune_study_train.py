"""Tests de la poda para grafos de train (MIAX-235): sin ver test, PCMCI, regla, `jobs` y CLI."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.prune_study as ps
from miax.eval.beta_study import FoldData, project_fixed
from miax.eval.factor_sensitivity import fold_edges, returns_edges
from miax.eval.prune_study import FOLD_COLUMNS, choose_pruning, study_pruning, summarize_pruning
from miax.features.factor_mean import MeanFactor
from miax.graph import TRAIN_PRUNING, prune_edges
from miax.utils import parallel

SYMS = ["AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT"]
TESTS = ["2022-01-01", "2022-04-01"]
# Parametros pequenos para que el calculo corra rapido.
FAST: dict[str, object] = {"n_shifts": 19, "min_obs": 200, "min_shift_rows": 50}
GRID: dict[str, object] = {"floors": (0.0, 0.05), "max_in_degrees": (1, None)}


def _returns(n: int, seed: int, start: pd.Timestamp, freq: str = "1min") -> pd.DataFrame:
    """Retornos con A adelantando a B y B a C una barra."""
    data = np.random.default_rng(seed).normal(size=(n, len(SYMS)))
    for t in range(1, n):
        data[t, 1] += 0.6 * data[t - 1, 0]
        data[t, 2] += 0.6 * data[t - 1, 1]
    index = pd.date_range(start, periods=n, freq=freq, tz=None if start.tzinfo else "UTC")
    return pd.DataFrame(data, index=index, columns=SYMS)


def _fold(test_start: pd.Timestamp, *, test_seed: int = 2) -> FoldData:
    return FoldData(
        f"{test_start:%Y-%m-%d}",
        SYMS,
        SYMS,
        pd.Series(1.0, index=SYMS),
        _returns(3000, 1, test_start - pd.Timedelta(days=30)),
        _returns(2500, test_seed, test_start),
        test_start - pd.Timedelta(days=30),
        test_start,
        test_start + pd.Timedelta(days=90),
    )


def _study(**kwargs: object) -> pd.DataFrame:
    return study_pruning(TESTS, universe=pd.DataFrame(), **{**FAST, **GRID, **kwargs})  # type: ignore[arg-type]


def test_default_is_the_test_window_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin `method` ni `window` las aristas son las de `fold_edges` (residuos de test)."""
    monkeypatch.setattr(ps, "load_fold", lambda start, **kw: _fold(start))
    table = _study()
    raw = fold_edges(_fold(pd.Timestamp(TESTS[0], tz="UTC")), MeanFactor, **FAST)  # type: ignore[arg-type]
    assert table["n_edges_raw"].iloc[0] == len(raw) > 0
    assert table["n_edges"].iloc[2] == len(prune_edges(raw, min_abs_corr=0.05, max_in_degree=1))
    pd.testing.assert_frame_equal(table, _study(method="lead_lag", window="test", jobs=1))


def test_train_window_does_not_see_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con `window="train"` cambiar el test no cambia nada."""
    monkeypatch.setattr(ps, "load_fold", lambda start, **kw: _fold(start))
    base = _study(window="train")
    assert (base["error"] == "").all() and base["n_edges_raw"].iloc[0] > 0
    monkeypatch.setattr(ps, "load_fold", lambda start, **kw: _fold(start, test_seed=99))
    pd.testing.assert_frame_equal(base, _study(window="train"))


@pytest.mark.parametrize("window", ["test", "train"])
def test_jobs_do_not_change_the_result(window: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un proceso o dos dan la misma tabla, tambien con un fold que no carga."""

    def load(start: pd.Timestamp, **kw: object) -> FoldData:
        if start.month == 7:
            raise ValueError("sin cache")
        return _fold(start)

    monkeypatch.setattr(ps, "load_fold", load)
    tests = [*TESTS, "2022-07-01"]
    kwargs = {"universe": pd.DataFrame(), "window": window, **FAST, **GRID}
    one = study_pruning(tests, jobs=1, **kwargs)  # type: ignore[arg-type]
    two = study_pruning(tests, jobs=2, **kwargs)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(one, two)
    assert set(one.loc[one["error"] == "sin cache", "fold"]) == {"2022-07-01"}


def test_train_lead_lag_uses_train_residuals(monkeypatch: pytest.MonkeyPatch) -> None:
    """El grafo de train sale de `returns_edges` sobre los residuos de train."""
    monkeypatch.setattr(ps, "load_fold", lambda start, **kw: _fold(start))
    table = _study(window="train")
    train = _fold(pd.Timestamp(TESTS[0], tz="UTC")).returns_train
    residuals = project_fixed(MeanFactor, train, train).residuals
    assert table["n_edges_raw"].iloc[0] == len(returns_edges(residuals, **FAST))  # type: ignore[arg-type]


def test_pcmci_on_synthetic_train(monkeypatch: pytest.MonkeyPatch) -> None:
    """PCMCI pide residuos de train a 5 min; la moneda descartada cuenta como nodo aislado."""
    seen: list[tuple[str, str, int, int]] = []

    def residuals(
        fold: FoldData, make_model: object, horizon: str, *, part: str, base_dir: object
    ) -> pd.DataFrame:
        seen.append((horizon, part, len(fold.returns_train), len(fold.returns_test)))
        frame = _returns(2000, 5, fold.train_start, freq="5min")
        frame["EUSDT"] = np.nan  # inutilizable: PCMCI la descarta
        return frame

    monkeypatch.setattr(ps, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(ps, "horizon_residuals", residuals)
    calls: dict[str, dict[str, object]] = {}

    def spy(name: str) -> None:
        real = getattr(ps, name)

        def wrapper(*args: object, **kw: object) -> object:
            calls[name] = kw
            return real(*args, **kw)

        monkeypatch.setattr(ps, name, wrapper)

    spy("run_pcmci")
    spy("pcmci_edges")
    table = study_pruning(
        TESTS[:1], universe=pd.DataFrame(), method="pcmci", window="train", **GRID
    )
    assert seen == [("5m", "train", 0, 0)]
    # Valores de D-72.
    assert calls["run_pcmci"] == {
        "tau_max": 1,
        "pc_alpha": 0.05,
        "vol_window": 12,
        "vol_min_periods": 6,
        "drop_unusable": True,
    }
    assert calls["pcmci_edges"] == {"alpha": 0.05, "method": "bh", "one_per_pair": True}
    full = table[(table["min_abs_corr"] == 0.0) & table["max_in_degree"].isna()].iloc[0]
    assert full["error"] == "" and full["n_nodes"] == len(SYMS)
    assert 2 <= full["n_edges"] <= 12  # A -> B y B -> C como minimo, sin EUSDT
    assert full["isolated_share"] >= 1 / len(SYMS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "pcmci"},
        {"method": "otro"},
        {"window": "valid"},
        {"jobs": 0},
        {"method": "pcmci", "window": "train", "tau_max": 0},
    ],
)
def test_invalid_parameters(kwargs: dict[str, object]) -> None:
    """Parametros no validos dan `ValueError` antes de cargar datos."""
    with pytest.raises(ValueError):
        _study(**kwargs)


def _folds(rows: list[tuple[str, float, int | None, float, float, int, str]]) -> pd.DataFrame:
    """Tabla por fold con (fold, suelo, k, densidad, cobertura, n_edges, error)."""
    names = ["fold", "min_abs_corr", "max_in_degree", "density", "in_coverage", "n_edges", "error"]
    frame = pd.DataFrame([dict(zip(names, r, strict=True)) for r in rows], columns=FOLD_COLUMNS)
    frame["max_in_degree"] = frame["max_in_degree"].astype("Int64")
    return frame


def test_choose_requires_no_coverage_loss_when_unpruned_is_short(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Si el grafo sin podar no llega a la cobertura, se exige la suya y se avisa."""
    folds = _folds(
        [
            ("f", 0.0, None, 0.30, 0.80, 300, ""),  # densa
            ("f", 0.0, 8, 0.15, 0.80, 150, ""),
            ("f", 0.02, 8, 0.10, 0.70, 200, ""),  # pierde cobertura
        ]
    )
    with caplog.at_level(logging.WARNING):
        best = choose_pruning(folds)
    assert best is not None and best["min_abs_corr"] == 0.0 and best["max_in_degree"] == 8
    assert "sin podar" in caplog.text


def test_choose_keeps_the_threshold_when_unpruned_reaches_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Con cobertura suficiente sin podar, la regla no cambia."""
    folds = _folds([("f", 0.0, None, 0.30, 0.95, 300, ""), ("f", 0.0, 8, 0.15, 0.85, 150, "")])
    with caplog.at_level(logging.WARNING):
        assert choose_pruning(folds) is None
    assert "sin podar" not in caplog.text


def test_choose_warns_about_lost_folds(caplog: pytest.LogCaptureFixture) -> None:
    """Los folds con error se avisan antes de elegir."""
    folds = _folds(
        [("f1", 0.0, 8, 0.1, 0.95, 100, ""), ("f2", 0.0, 8, np.nan, np.nan, 0, "sin cache")]
    )
    with caplog.at_level(logging.WARNING):
        assert choose_pruning(folds) is not None
    assert "1 de 2 folds" in caplog.text and "f2" in caplog.text
    assert summarize_pruning(folds)["n_folds"].iloc[0] == 1


def test_train_pruning_has_both_methods() -> None:
    """Hay valores para cada metodo."""
    assert set(TRAIN_PRUNING) == set(ps.METHODS)


@pytest.mark.parametrize(
    ("argv", "names"),
    [
        ([], "calibration"),
        (["--window", "train"], "calibration_train_lead_lag"),
        (["--window", "train", "--method", "pcmci"], "calibration_train_pcmci"),
        (["--window", "train", "--prefix", "folds"], "folds_train_lead_lag"),
    ],
)
def test_cli_passes_options_and_names_tables(
    argv: list[str], names: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cada combinacion escribe tablas propias y los flags llegan al estudio."""
    seen: dict[str, object] = {}
    real_write = ps.write_pruning_tables

    def fake_study(tests: list[str], **kw: object) -> pd.DataFrame:
        seen.update(kw)
        return _folds([("f", 0.0, 8, 0.1, 0.95, 100, "")])

    monkeypatch.setattr(cli, "study_pruning", fake_study)
    monkeypatch.setattr(
        cli,
        "write_pruning_tables",
        lambda f, s, prefix: real_write(f, s, prefix=prefix, out_dir=tmp_path),
    )
    assert cli.main(["prune-study", "--jobs", "3", "--n-shifts", "7", *argv]) == 0
    assert seen["jobs"] == 3 and seen["n_shifts"] == 7
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"prune_{names}_folds.csv",
        f"prune_{names}_summary.csv",
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ["--method", "pcmci"],
        ["--method", "otro"],
        ["--window", "valid"],
        ["--jobs", "0"],
        ["--n-shifts", "0"],
    ],
)
def test_cli_invalid_options_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Opciones no validas salen con 2 sin ejecutar el estudio."""

    def must_not_run(*a: object, **kw: object) -> pd.DataFrame:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_pruning", must_not_run)
    assert cli.main(["prune-study", *argv]) == 2


@pytest.mark.parametrize(
    ("window", "floors"),
    [("test", [0.0, 0.01, 0.015, 0.02]), ("train", [0.0, 0.005, 0.01, 0.015, 0.02, 0.03])],
)
def test_default_grid_and_jobs_per_window(
    window: str, floors: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sin `floors` cada ventana usa su rejilla, y `jobs` llega a `run_bounded`."""
    seen: list[int] = []

    def fake_run(func: object, tasks: object, jobs: int) -> dict[str, object]:
        seen.append(jobs)
        raw = pd.DataFrame({"source": ["AUSDT"], "target": ["BUSDT"], "weight": [0.1]})
        return {key: (raw, "") for key, _ in tasks}  # type: ignore[attr-defined]

    monkeypatch.setattr(ps, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(ps, "run_bounded", fake_run)
    table = study_pruning(TESTS[:1], universe=pd.DataFrame(), window=window, jobs=3)
    assert seen == [3]
    assert list(table["min_abs_corr"].unique()) == floors
    assert len(table) == len(floors) * 4  # maximos 3, 5, 8 y sin limite


@pytest.mark.parametrize(
    "kwargs",
    [{"pc_alpha": 1.0}, {"pcmci_vol_min_periods": 1}, {"pcmci_vol_min_periods": 13}],
)
def test_invalid_pcmci_parameters(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parametros de PCMCI no validos fallan antes de cargar datos."""

    def must_not_load(*a: object, **kw: object) -> FoldData:
        raise AssertionError("no debe cargar")

    monkeypatch.setattr(ps, "load_fold", must_not_load)
    with pytest.raises(ValueError):
        _study(method="pcmci", window="train", **kwargs)


def test_choose_warns_when_grid_lacks_the_unpruned_combination(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Sin (suelo 0, sin maximo) se avisa y la cobertura exigida no se relaja."""
    folds = _folds([("f", 0.0, 8, 0.1, 0.80, 100, ""), ("f", 0.02, None, 0.1, 0.80, 90, "")])
    with caplog.at_level(logging.WARNING):
        assert choose_pruning(folds) is None
    assert "no lleva (suelo 0, sin maximo)" in caplog.text


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            [],
            {
                "method": "lead_lag",
                "window": "test",
                "floors": None,
                "max_in_degrees": (3, 5, 8, None),
                "rebuild": False,
            },
        ),
        (
            [
                *["--method", "pcmci", "--window", "train", "--rebuild"],
                *["--floors", "0", "0.02", "--max-in-degrees", "4", "none"],
            ],
            {
                "method": "pcmci",
                "window": "train",
                "floors": [0.0, 0.02],
                "max_in_degrees": [4, None],
                "rebuild": True,
            },
        ),
    ],
)
def test_cli_forwards_grid_and_graph_flags(
    argv: list[str], expected: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metodo, ventana, rejilla y `--rebuild` llegan tal cual al estudio."""
    seen: dict[str, object] = {}

    def fake_study(tests: list[str], **kw: object) -> pd.DataFrame:
        seen.update(kw)
        return _folds([("f", 0.0, 8, 0.1, 0.95, 100, "")])

    monkeypatch.setattr(cli, "study_pruning", fake_study)
    monkeypatch.setattr(cli, "write_pruning_tables", lambda f, s, prefix: [])
    assert cli.main(["prune-study", *argv]) == 0
    assert {key: seen[key] for key in expected} == expected


@pytest.mark.parametrize(
    "argv",
    [
        ["--floors", "-0.1"],
        ["--floors", "inf"],
        ["--floors", "nan"],
        ["--max-in-degrees", "0"],
        ["--max-in-degrees", "todos"],
    ],
)
def test_cli_invalid_grid_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Una rejilla no valida sale con 2 sin ejecutar el estudio."""

    def must_not_run(*a: object, **kw: object) -> pd.DataFrame:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_pruning", must_not_run)
    assert cli.main(["prune-study", *argv]) == 2


def test_run_bounded_limits_in_flight_and_keeps_task_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Se pide tarea solo con hueco libre, y el resultado sigue el orden de las tareas."""
    pending: list[tuple[Future, int]] = []

    class Pool:
        def __init__(self, max_workers: int) -> None:
            pass

        def submit(self, func: object, value: int) -> Future:
            future: Future = Future()
            pending.append((future, value))
            return future

        def shutdown(self, **kw: object) -> None:
            pass

    def finish_newest(running: set[Future], **kw: object) -> tuple[set[Future], set[Future]]:
        future, value = pending.pop()  # acaban al reves de como entran
        future.set_result(value)
        return {future}, running - {future}

    in_flight: list[int] = []

    def tasks() -> Iterator[tuple[str, tuple[int]]]:
        for i in range(5):
            in_flight.append(len(pending))
            yield f"t{i}", (i,)
        while pending:  # el resultado exige todos los futuros resueltos
            future, value = pending.pop()
            future.set_result(value)

    monkeypatch.setattr(parallel, "wait", finish_newest)
    out = parallel.run_bounded(str, tasks(), 2, executor=Pool)  # type: ignore[arg-type]
    assert max(in_flight) == 1  # al preparar una tarea queda al menos un hueco
    assert list(out.items()) == [(f"t{i}", i) for i in range(5)]
