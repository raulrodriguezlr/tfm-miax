"""Tests de los grafos de correlacion por fold (MIAX-137): cache sintetica, sin red."""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.graph.__main__ as cli
import miax.graph.fold_graph as fg
from miax.eval import beta_study as study_module
from miax.eval.beta_study import FoldData
from miax.eval.factor_sensitivity import returns_edges
from miax.graph import (
    INTERVAL_BY_METHOD,
    TRAIN_PRUNING,
    FoldGraph,
    build_fold_graph,
    graph_path,
    load_fold_graph,
    prune_edges,
    save_fold_graph,
)
from miax.models import GRAPH_FOR_HORIZON
from tests.unit.test_fold_graph import (
    FIRST,
    FOLLOWER,
    LEADER,
    SECOND,
    SYMBOLS,
    TESTS,
    TRAIN_DAYS,
    UNIVERSE,
    _assert_same_graph,
    _closes,
    _fold,
    _perturbed,
    _short_windows,
    _use_residuals,
    _write_cache,
)

SEED = 137
SILENT = logging.getLogger("miax.graph.fold_graph")


def _build(base: Path, out: Path, tests: list[str] = TESTS, **kwargs: object) -> pd.DataFrame:
    """`build_correlation_graphs` real sobre ventanas cortas."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_module, "fold_windows", _short_windows)
        return fg.build_correlation_graphs(
            tests,
            universe=UNIVERSE,
            base_dir=base,
            panel_dir=out / "panel",
            cache_dir=out / "graphs",
            **kwargs,  # type: ignore[arg-type]
        )


def _load(out: Path, start: pd.Timestamp = FIRST) -> FoldGraph:
    """El grafo de correlacion guardado de un fold."""
    return load_fold_graph(
        graph_path(start, method="lead_lag", interval="1m", factor="mean", cache_dir=out / "graphs")
    )


def _minute_residuals(
    links: list[tuple[int, int, int, float]], columns: list[str], n: int = 6000
) -> pd.DataFrame:
    """Residuos de 1 min antes de `FIRST` con enlaces `(origen, destino, retardo, fuerza)`."""
    noise = np.random.default_rng(SEED).normal(size=(n, len(columns)))
    values = noise.copy()
    for source, target, lag, strength in links:
        values[lag:, target] += strength * noise[:-lag, source]
    index = pd.date_range(end=FIRST - pd.Timedelta(minutes=1), periods=n, freq="1min")
    return pd.DataFrame(values, index=index, columns=columns)


# Siete monedas adelantan a la ultima: mas entrantes que el maximo de la poda.
MANY = [f"C{i}USDT" for i in range(8)]
MANY_LINKS = [(i, 7, 1 + i % 5, 0.3 + 0.03 * i) for i in range(7)]


@pytest.fixture
def warnings_of(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Capta los avisos de `fold_graph`, cuyo logger no propaga al raiz."""
    SILENT.addHandler(caplog.handler)
    yield caplog
    SILENT.removeHandler(caplog.handler)


@pytest.fixture(scope="module")
def closes() -> dict[str, np.ndarray]:
    """Cierres sinteticos compartidos."""
    return _closes()


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory, closes: dict[str, np.ndarray]) -> Path:
    """Cache sintetica sin alterar."""
    return _write_cache(tmp_path_factory.mktemp("klines"), closes)


@pytest.fixture(scope="module")
def built(cache: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pd.DataFrame]:
    """Los dos folds sinteticos estimados de punta a punta."""
    out = tmp_path_factory.mktemp("built")
    return out, _build(cache, out)


# --- fuga de datos ------------------------------------------------------------------------------


def test_graph_ignores_everything_from_test_start(
    built: tuple[Path, pd.DataFrame], closes: dict[str, np.ndarray], tmp_path: Path
) -> None:
    """Estropear las velas desde `test_start` no cambia pesos, corr, retardos ni `params`."""
    altered = _perturbed(tmp_path / "k", closes, FIRST, SECOND + TRAIN_DAYS)
    assert _build(altered, tmp_path, TESTS[:1])["error"].tolist() == [""]
    before, after = _load(built[0]), _load(tmp_path)
    assert before.n_edges > 0 and "placebo_fraction" in before.params
    _assert_same_graph(before, after)


def test_graph_changes_when_train_changes(
    built: tuple[Path, pd.DataFrame], closes: dict[str, np.ndarray], tmp_path: Path
) -> None:
    """Contraste: cambiar el train si cambia el grafo."""
    altered = _perturbed(tmp_path / "k", closes, FIRST - TRAIN_DAYS, FIRST)
    _build(altered, tmp_path, TESTS[:1])
    assert not np.array_equal(_load(built[0]).corr, _load(tmp_path).corr)


def test_test_returns_are_never_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ni retornos de test estropeados ni residuos fuera de `part=train` llegan al calculo."""
    residuals = _minute_residuals([(0, 1, 2, 0.6)], SYMBOLS)
    calls = _use_residuals(monkeypatch, residuals)
    fold = _fold(rows=10)
    dirty = fold._replace(returns_test=fold.returns_test + 1e9)
    _assert_same_graph(fg.correlation_fold_graph(fold), fg.correlation_fold_graph(dirty))
    assert [c[2]["part"] for c in calls] == ["train", "train"]


def test_fold_sent_to_compute_has_no_test_returns(cache: Path, tmp_path: Path) -> None:
    """El proceso recibe `returns_test` vacio y el train acabado antes de `test_start`."""
    folds: list[FoldData] = []
    real = fg.correlation_fold_graph

    def spy(fold: FoldData, **kwargs: object) -> FoldGraph:
        folds.append(fold)
        return real(fold, **kwargs)  # type: ignore[arg-type]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fg, "correlation_fold_graph", spy)
        _build(cache, tmp_path, TESTS[:1])
    assert folds[0].returns_test.shape == (0, len(SYMBOLS))
    assert len(folds[0].returns_train) > 0
    assert folds[0].returns_train.index.max() < FIRST


@pytest.mark.parametrize("jobs", [1, 2])
def test_holdout_rejected_before_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, jobs: int
) -> None:
    """2026 se rechaza sin leer universo ni fold."""

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("no debe cargar nada")

    monkeypatch.setattr(study_module, "load_fold", forbidden)
    monkeypatch.setattr(fg, "load_universe", forbidden)
    with pytest.raises(ValueError):
        fg.build_correlation_graphs(["2024-04-01", "2026-01-01"], jobs=jobs, cache_dir=tmp_path)


# --- grafo --------------------------------------------------------------------------------------


def test_injected_lead_has_direction_and_lag(built: tuple[Path, pd.DataFrame]) -> None:
    """El lider adelanta 5 min al seguidor: arista `[A, B]` con retardo 5 y signo positivo."""
    graph = _load(built[0])
    a, b = graph.symbols.index(LEADER), graph.symbols.index(FOLLOWER)
    assert graph.lag[a, b] == 5
    assert graph.corr[a, b] > 0.3
    assert graph.weight[b, a] < graph.weight[a, b] / 5


@pytest.mark.parametrize("strength", [0.6, -0.6])
def test_injected_lead_keeps_its_sign(monkeypatch: pytest.MonkeyPatch, strength: float) -> None:
    """Un adelanto positivo o negativo sale con su signo y solo en su sentido."""
    _use_residuals(monkeypatch, _minute_residuals([(0, 1, 3, strength)], SYMBOLS))
    graph = fg.correlation_fold_graph(_fold())
    assert graph.lag[0, 1] == 3 and graph.lag[1, 0] == 0
    assert np.sign(graph.corr[0, 1]) == np.sign(strength)


def test_edges_match_returns_edges_pruned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Las aristas son las de `returns_edges` podadas con `TRAIN_PRUNING['lead_lag']`."""
    residuals = _minute_residuals(MANY_LINKS, MANY)
    _use_residuals(monkeypatch, residuals)
    graph = fg.correlation_fold_graph(_fold(kept=MANY))
    raw = returns_edges(residuals)
    floor, degree = TRAIN_PRUNING["lead_lag"]
    pruned = prune_edges(raw, min_abs_corr=floor, max_in_degree=degree)
    assert len(pruned) < len(raw)
    expected = build_fold_graph(
        pruned,
        MANY,
        test_start=graph.test_start,
        estimation_start=graph.estimation_start,
        estimation_end=graph.estimation_end,
        factor="mean",
        method="lead_lag",
        interval="1m",
    )
    for name in ("weight", "corr", "lag"):
        np.testing.assert_array_equal(getattr(graph, name), getattr(expected, name))
    assert graph.params["n_edges_raw"] == len(raw)
    assert graph.n_edges == len(pruned)
    assert (graph.lag > 0).sum(axis=0).max() == degree


def test_nodes_are_kept_in_order_with_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Los nodos son `fold.kept` en su orden y la moneda sin datos queda aislada."""
    kept = ["ZUSDT", "MUSDT", "AUSDT", "KUSDT"]
    residuals = _minute_residuals([(0, 2, 1, 0.6), (2, 3, 1, 0.6)], kept)
    residuals["MUSDT"] = np.nan
    _use_residuals(monkeypatch, residuals)
    graph = fg.correlation_fold_graph(_fold(kept=kept))
    assert graph.symbols == tuple(kept)
    assert not graph.lag[1].any() and not graph.lag[:, 1].any()
    assert graph.lag[0, 2] == 1 and graph.lag[2, 3] == 1


def test_each_fold_has_method_interval_factor_and_window(
    built: tuple[Path, pd.DataFrame],
) -> None:
    """Metodo, intervalo, factor y ventana `[train_start, test_start)` de cada fold."""
    out, table = built
    assert table["error"].tolist() == ["", ""]
    for start in (FIRST, SECOND):
        graph = _load(out, start)
        assert (graph.method, graph.interval, graph.factor) == ("lead_lag", "1m", "mean")
        assert graph.test_start == start
        assert graph.estimation_start == start - TRAIN_DAYS
        assert graph.estimation_end == start
        assert graph.symbols == tuple(SYMBOLS)


@pytest.mark.parametrize("kept", [[], ["AUSDT"]])
def test_less_than_two_coins_raises(monkeypatch: pytest.MonkeyPatch, kept: list[str]) -> None:
    """Con menos de 2 monedas el error es claro y no se leen residuos."""
    calls = _use_residuals(monkeypatch, _minute_residuals([], SYMBOLS))
    with pytest.raises(ValueError, match="menos de 2 monedas"):
        fg.correlation_fold_graph(_fold(kept=kept))
    assert calls == []


@pytest.mark.parametrize("lags", [(61, 62, 63, 64), (61, 62, 63, 64, 65, 66), (61, 61, 62, 63, 64)])
def test_bad_placebo_lags_raise_before_loading(
    monkeypatch: pytest.MonkeyPatch, lags: tuple[int, ...]
) -> None:
    """Retardos del placebo en numero distinto de `max_lag` o repetidos: `ValueError`."""
    calls = _use_residuals(monkeypatch, _minute_residuals([], SYMBOLS))
    with pytest.raises(ValueError, match="placebo_lags"):
        fg.correlation_fold_graph(_fold(), placebo_lags=lags)
    assert calls == []


def test_placebo_gets_the_same_parameters_as_the_study(monkeypatch: pytest.MonkeyPatch) -> None:
    """Estudio y placebo reciben los mismos residuos y parametros, con los valores fijados."""
    residuals = _minute_residuals([(0, 1, 1, 0.5)], SYMBOLS)
    _use_residuals(monkeypatch, residuals)
    seen: dict[str, tuple[tuple, dict]] = {}

    def spy(name: str) -> None:
        real = getattr(fg, name)

        def wrapper(*args: object, **kwargs: object) -> object:
            seen[name] = (args, kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(fg, name, wrapper)

    for name in ("lead_lag_pvalues", "placebo_calibration", "fdr_table", "prune_edges"):
        spy(name)
    fg.correlation_fold_graph(_fold())
    common = {
        "n_shifts": 199,
        "method": "pooled",
        "min_shift_rows": 1440,
        "seed": 64,
        "min_obs": 1000,
        "vol_window": 60,
        "vol_min_periods": 30,
        "engine": "direct",
    }
    study_args, study_kwargs = seen["lead_lag_pvalues"]
    assert study_args[0] is residuals and study_args[1] == 5
    assert study_kwargs == common
    placebo_args, placebo_kwargs = seen["placebo_calibration"]
    assert placebo_args[0] is residuals
    assert tuple(placebo_args[1]) == (61, 62, 63, 64, 65)
    assert placebo_kwargs == {**common, "alpha": 0.05, "max_fraction": 0.10}
    assert seen["fdr_table"][0][1] == 0.05 and seen["fdr_table"][1] == {"method": "bh"}
    assert seen["prune_edges"][1] == {"min_abs_corr": 0.0, "max_in_degree": 5}


def test_params_are_complete_json_typed_and_round_trip(cache: Path, tmp_path: Path) -> None:
    """`params` trae los valores usados, con tipos JSON, y sobrevive al disco."""
    graph = fg.correlation_fold_graph(_fold_from_cache(cache, tmp_path), base_dir=cache)
    params = dict(graph.params)
    raw_count = params.pop("n_edges_raw")
    fraction = params.pop("placebo_fraction")
    passed = params.pop("placebo_passed")
    n_pairs = params.pop("placebo_n_pairs")
    assert params == {
        "alpha": 0.05,
        "fdr_method": "bh",
        "max_lag": 5,
        "pvalue_method": "pooled",
        "n_shifts": 199,
        "min_obs": 1000,
        "min_shift_rows": 1440,
        "vol_window": 60,
        "vol_min_periods": 30,
        "seed": 64,
        "min_abs_corr": 0.0,
        "max_in_degree": 5,
        "engine": "direct",
        "n_rows": TRAIN_DAYS // pd.Timedelta(minutes=1),
        "factor_excluded": [],
        "placebo_max_fraction": 0.10,
        "placebo_lags": [61, 62, 63, 64, 65],
        "placebo_alpha": 0.05,
    }
    n = len(SYMBOLS)
    assert type(raw_count) is int and raw_count >= graph.n_edges > 0
    assert type(fraction) is float and 0 <= fraction <= 1
    assert passed is (fraction <= 0.10)
    assert type(n_pairs) is int and n_pairs == n * (n - 1)
    assert json.loads(json.dumps(dict(graph.params))) == dict(graph.params)
    loaded = load_fold_graph(save_fold_graph(graph, cache_dir=tmp_path))
    _assert_same_graph(graph, loaded)


def _fold_from_cache(cache: Path, out: Path) -> FoldData:
    """El fold real del primer trimestre sintetico."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_module, "fold_windows", _short_windows)
        return study_module.load_fold(
            FIRST, universe=UNIVERSE, base_dir=cache, cache_dir=out / "panel"
        )


def test_deterministic(built: tuple[Path, pd.DataFrame], cache: Path, tmp_path: Path) -> None:
    """Con la misma semilla, el mismo grafo."""
    _build(cache, tmp_path, TESTS[:1])
    _assert_same_graph(_load(built[0]), _load(tmp_path))


def _failing_placebo(monkeypatch: pytest.MonkeyPatch) -> None:
    """El placebo real, marcado como no superado."""
    real = fg.placebo_calibration

    def fail(*args: object, **kwargs: object) -> object:
        return dataclasses.replace(real(*args, **kwargs), passed=False)

    monkeypatch.setattr(fg, "placebo_calibration", fail)


def test_failed_placebo_saves_graph_warns_and_cli_returns_0(
    monkeypatch: pytest.MonkeyPatch,
    cache: Path,
    tmp_path: Path,
    warnings_of: pytest.LogCaptureFixture,
) -> None:
    """Un placebo que no pasa no es un fallo: grafo guardado, aviso con el fold y codigo 0."""
    _failing_placebo(monkeypatch)
    monkeypatch.setattr(study_module, "fold_windows", _short_windows)
    tables: list[pd.DataFrame] = []

    def build(tests: list[str], **kwargs: object) -> pd.DataFrame:
        run = partial(
            fg.build_correlation_graphs,
            universe=UNIVERSE,
            base_dir=cache,
            panel_dir=tmp_path / "panel",
            cache_dir=tmp_path / "graphs",
        )
        tables.append(run(tests, **kwargs))
        return tables[0]

    monkeypatch.setattr(cli, "build_correlation_graphs", build)
    assert cli.main(["correlation-folds", "--tests", TESTS[0]]) == 0
    assert tables[0]["error"].tolist() == [""]
    assert not tables[0]["placebo_passed"].iloc[0]
    assert _load(tmp_path).params["placebo_passed"] is False
    assert any(
        r.levelno == logging.WARNING and TESTS[0] in r.getMessage() and "placebo" in r.getMessage()
        for r in warnings_of.records
    )


# --- varios folds -------------------------------------------------------------------------------


def _tiny_graph(fold: FoldData) -> FoldGraph:
    """Grafo de correlacion de una arista, sin estimar nada."""
    a, b = fold.kept[:2]
    edges = pd.DataFrame(
        {"source": [a], "target": [b], "lag": [1], "weight": [0.5], "corr": [0.5], "sign": [1]}
    )
    return build_fold_graph(
        edges,
        fold.kept,
        test_start=fold.test_start,
        estimation_start=fold.train_start,
        estimation_end=fold.test_start,
        factor="mean",
        method="lead_lag",
        interval="1m",
        params={
            "n_rows": 10,
            "n_edges_raw": 3,
            "placebo_fraction": 0.02,
            "placebo_passed": True,
        },
    )


def _fake_world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    load_error: dict[str, BaseException] | None = None,
    calc_error: dict[str, BaseException] | None = None,
) -> None:
    """`load_fold` y el calculo de juguete, con fallos a la carta."""

    def load(start: pd.Timestamp, **kwargs: object) -> FoldData:
        label = f"{start:%Y-%m-%d}"
        if label in (load_error or {}):
            raise load_error[label]  # type: ignore[index]
        return _fold(start, rows=3)

    def calc(fold: FoldData, **kwargs: object) -> FoldGraph:
        if fold.label in (calc_error or {}):
            raise calc_error[fold.label]  # type: ignore[index]
        return _tiny_graph(fold)

    monkeypatch.setattr(study_module, "load_fold", load)
    monkeypatch.setattr(fg, "correlation_fold_graph", calc)


def _check_dtypes(table: pd.DataFrame) -> None:
    """Columnas y tipos de la tabla de correlacion."""
    assert list(table.columns) == [
        "fold",
        "n_nodes",
        "n_edges_raw",
        "n_edges",
        "density",
        "n_isolated",
        "n_rows",
        "placebo_fraction",
        "placebo_passed",
        "path",
        "error",
    ]
    for name in ("n_nodes", "n_edges_raw", "n_edges", "n_isolated", "n_rows"):
        assert str(table[name].dtype) == "Int64", name
    assert table["density"].dtype == table["placebo_fraction"].dtype == "float64"
    assert str(table["placebo_passed"].dtype) == "boolean"


def test_table_values(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Cuentas de la tabla de un fold."""
    _fake_world(monkeypatch)
    table = fg.build_correlation_graphs(TESTS[:1], universe=UNIVERSE, cache_dir=tmp_path)
    _check_dtypes(table)
    row = table.iloc[0]
    n = len(SYMBOLS)
    assert (row["n_nodes"], row["n_edges_raw"], row["n_edges"], row["n_isolated"]) == (
        n,
        3,
        1,
        n - 2,
    )
    assert row["density"] == pytest.approx(1 / (n * (n - 1)))
    assert (row["n_rows"], row["placebo_fraction"], row["error"]) == (10, 0.02, "")
    assert bool(row["placebo_passed"]) and Path(row["path"]).is_file()


@pytest.mark.parametrize("where", ["load", "calc"])
@pytest.mark.parametrize(
    ("error", "text"),
    [
        (ValueError("sin datos"), "sin datos"),
        (OSError("disco"), "disco"),
        (RuntimeError("nucleo"), "nucleo"),
        (MemoryError(), "MemoryError"),
        (ValueError(), "ValueError"),
    ],
)
def test_one_failing_fold_does_not_stop_the_rest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    where: str,
    error: BaseException,
    text: str,
) -> None:
    """El fallo queda en `error`, nunca vacio, y los demas folds se guardan."""
    _fake_world(monkeypatch, **{f"{where}_error": {"2024-04-01": error}})  # type: ignore[arg-type]
    table = fg.build_correlation_graphs(
        ["2024-01-01", "2024-04-01", "2024-07-01"], universe=UNIVERSE, cache_dir=tmp_path
    )
    _check_dtypes(table)
    assert table["error"].tolist() == ["", text, ""]
    assert table["path"].iloc[1] == "" and pd.isna(table["placebo_passed"].iloc[1])
    assert len(list(tmp_path.rglob("*.npz"))) == 2


def test_all_folds_failing_keeps_dtypes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Con todos los folds caidos la tabla conserva columnas y tipos."""
    _fake_world(monkeypatch, load_error={label: ValueError("x") for label in TESTS})
    table = fg.build_correlation_graphs(TESTS, universe=UNIVERSE, cache_dir=tmp_path)
    _check_dtypes(table)
    assert (table["error"] == "x").all()


def test_stale_file_is_warned_and_untouched(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    warnings_of: pytest.LogCaptureFixture,
) -> None:
    """Si el fold falla y habia fichero, se avisa y no se toca."""
    _fake_world(monkeypatch)
    fg.build_correlation_graphs(TESTS[:1], universe=UNIVERSE, cache_dir=tmp_path)
    path = next(tmp_path.rglob("*.npz"))
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert "ejecucion anterior" not in warnings_of.text
    _fake_world(monkeypatch, calc_error={TESTS[0]: ValueError("x")})
    fg.build_correlation_graphs(TESTS[:1], universe=UNIVERSE, cache_dir=tmp_path)
    assert "ejecucion anterior" in warnings_of.text and path.name in warnings_of.text
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


@pytest.mark.integration
def test_two_jobs_give_the_same_as_one(
    built: tuple[Path, pd.DataFrame], cache: Path, tmp_path: Path
) -> None:
    """Con `jobs=2` (procesos reales) salen las mismas tablas y grafos que con 1."""
    table = _build(cache, tmp_path, jobs=2)
    pd.testing.assert_frame_equal(table.drop(columns="path"), built[1].drop(columns="path"))
    for start in (FIRST, SECOND):
        _assert_same_graph(_load(built[0], start), _load(tmp_path, start))


# --- CLI y constantes ---------------------------------------------------------------------------


def _fake_cli(monkeypatch: pytest.MonkeyPatch, error: str = "") -> list[tuple]:
    """Sustituye la construccion por una tabla de una fila y anota las llamadas."""
    calls: list[tuple] = []

    def build(tests: list[str], **kwargs: object) -> pd.DataFrame:
        calls.append((tests, kwargs))
        row = {"fold": "2024-04-01", "error": error}
        if not error:
            row |= {"n_nodes": 3, "n_edges_raw": 2, "n_edges": 1, "n_isolated": 1, "path": "p"}
            row |= {"placebo_fraction": 0.01, "placebo_passed": True}
        return pd.DataFrame([row])

    monkeypatch.setattr(cli, "build_correlation_graphs", build)
    return calls


def test_cli_ok_and_failed_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    """0 si todo va bien (con sus argumentos) y 1 si un fold falla."""
    calls = _fake_cli(monkeypatch)
    argv = ["correlation-folds", "--tests", "2024-01-01,2024-04-01", "--jobs", "2", "--rebuild"]
    assert cli.main(argv) == 0
    assert calls == [(["2024-01-01", "2024-04-01"], {"jobs": 2, "rebuild": True})]
    _fake_cli(monkeypatch, error="sin datos")
    assert cli.main(["correlation-folds"]) == 1


@pytest.mark.parametrize(
    "error", [ValueError("x"), RuntimeError("x"), OSError("x"), cli.ConfigError("x")]
)
def test_cli_expected_errors_exit_1(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """Un error esperado del trabajo da 1, sin excepcion."""

    def boom(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(cli, "build_correlation_graphs", boom)
    assert cli.main(["correlation-folds"]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["correlation-folds", "--tests"],
        ["correlation-folds", "--tests", ","],
        ["correlation-folds", "--tests", "abc"],
        ["correlation-folds", "--tests", "2026-01-01"],
        ["correlation-folds", "--jobs", "0"],
        ["correlation-folds", "--jobs", "dos"],
    ],
)
def test_cli_bad_arguments_exit_2(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    """Argumentos invalidos dan 2 sin llegar a calcular."""
    calls = _fake_cli(monkeypatch)
    assert cli.main(argv) == 2
    assert calls == []


def test_cli_registry_has_both_commands() -> None:
    """El registro tiene los dos subcomandos."""
    assert set(cli._COMMANDS) == {"causal-folds", "correlation-folds"}


def test_intervals_and_horizons_are_consistent() -> None:
    """`GRAPH_FOR_HORIZON` usa el intervalo de `INTERVAL_BY_METHOD`, con sus valores literales."""
    assert dict(INTERVAL_BY_METHOD) == {"lead_lag": "1m", "pcmci": "5m"}
    assert dict(GRAPH_FOR_HORIZON) == {
        "1m": ("lead_lag", "1m"),
        "5m": ("pcmci", "5m"),
        "15m": ("pcmci", "5m"),
        "1h": ("pcmci", "5m"),
    }
    assert all(INTERVAL_BY_METHOD[m] == i for m, i in GRAPH_FOR_HORIZON.values())
