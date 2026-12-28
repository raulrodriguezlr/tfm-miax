"""Tests de los grafos causales por fold (MIAX-087): cache sintetica, sin red ni cache real."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.graph.__main__ as cli
import miax.graph.fold_graph as fg
from miax.eval import beta_study as study_module
from miax.eval.beta_study import FoldData
from miax.eval.pcmci_vs_corr import pair_table
from miax.features.factor_mean import MeanFactor
from miax.features.resample import horizon_returns_from_cache
from miax.graph import FoldGraph, build_fold_graph, graph_path, load_fold_graph
from miax.ingest import save_klines
from miax.ingest.klines import KLINE_COLUMNS, KLINE_DTYPES
from miax.ingest.universe import to_ms
from miax.utils.folds import WALK_FORWARD_TESTS

SEED = 87
ONE_MIN = pd.Timedelta(minutes=1)
TRAIN_DAYS = pd.Timedelta(days=8)
TEST_DAYS = pd.Timedelta(days=3)
FIRST = pd.Timestamp("2024-04-01", tz="UTC")
SECOND = pd.Timestamp("2024-07-01", tz="UTC")
TESTS = ["2024-04-01", "2024-07-01"]
# A proposito sin orden alfabetico: los nodos deben salir en el orden de `kept`.
SYMBOLS = ["BTCUSDT", "CCCUSDT", "BBBUSDT", "AAAUSDT", "EEEUSDT", "DDDUSDT"]
LEADER, FOLLOWER = "AAAUSDT", "BBBUSDT"
UNIVERSE = pd.DataFrame(
    [
        {"period_start": start, "period_end": start + TEST_DAYS, "symbol": symbol}
        for start in (FIRST, SECOND)
        for symbol in SYMBOLS
    ]
)
SILENT = logging.getLogger("miax.graph.fold_graph")


def _short_windows(
    test_start: pd.Timestamp, *, train_months: int = 12, test_months: int = 3
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Ventanas de juguete: 8 dias de train y 3 de test."""
    return test_start - TRAIN_DAYS, test_start, test_start + TEST_DAYS


def _times() -> pd.DatetimeIndex:
    """Minutos con velas: dos tramos, cada uno con el train, el test y un dia de margen."""
    parts = [
        pd.date_range(start - TRAIN_DAYS, start + TEST_DAYS + pd.Timedelta(days=1), freq="1min")
        for start in (FIRST, SECOND)
    ]
    return parts[0].append(parts[1])


TIMES = _times()


def _closes(strength: float = 0.9, seed: int = SEED) -> dict[str, np.ndarray]:
    """Cierres con factor comun y `LEADER` adelantando 5 min a `FOLLOWER`."""
    rng = np.random.default_rng(seed)
    n = len(TIMES)
    factor = rng.normal(0.0, 0.001, n)
    noise = {s: rng.normal(0.0, 0.001, n) for s in SYMBOLS}
    # La causa es anterior al efecto: el seguidor en t usa el ruido del lider en t-5.
    noise[FOLLOWER][5:] += strength * noise[LEADER][:-5]
    return {s: 100.0 * np.exp(np.cumsum(factor + noise[s])) for s in SYMBOLS}


def _write_cache(base_dir: Path, closes: dict[str, np.ndarray]) -> Path:
    """Guarda las velas de 1 min de cada simbolo."""
    open_times = TIMES.as_unit("ms").asi8
    n = len(TIMES)
    for symbol, close in closes.items():
        frame = pd.DataFrame(
            {
                "open_time": open_times,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": np.ones(n),
                "close_time": open_times + 59_999,
                "quote_asset_volume": np.full(n, 100.0),
                "num_trades": np.full(n, 5),
                "taker_buy_base": np.full(n, 0.5),
                "taker_buy_quote": np.full(n, 5.0),
                "ignore": np.zeros(n),
            },
            columns=KLINE_COLUMNS,
        ).astype(KLINE_DTYPES)
        save_klines(frame, symbol, "1m", base_dir=base_dir)
    return base_dir


def _perturbed(
    base_dir: Path, closes: dict[str, np.ndarray], lo: pd.Timestamp, hi: pd.Timestamp
) -> Path:
    """Cache igual salvo las velas que abren en `[lo, hi)`, alteradas."""
    rng = np.random.default_rng(SEED + 1)
    mask = np.asarray((TIMES >= lo) & (TIMES < hi))
    changed = {}
    for symbol, close in closes.items():
        out = close.copy()
        out[mask] *= np.exp(rng.normal(0.0, 0.01, mask.sum()))
        changed[symbol] = out
    return _write_cache(base_dir, changed)


def _build(base: Path, out: Path, tests: list[str] = TESTS, **kwargs: object) -> pd.DataFrame:
    """`build_causal_graphs` real (con `load_fold` de verdad) sobre ventanas cortas."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_module, "fold_windows", _short_windows)
        return fg.build_causal_graphs(
            tests,
            universe=UNIVERSE,
            base_dir=base,
            panel_dir=out / "panel",
            cache_dir=out / "graphs",
            **kwargs,  # type: ignore[arg-type]
        )


def _load(out: Path, start: pd.Timestamp) -> FoldGraph:
    path = graph_path(start, method="pcmci", interval="5m", factor="mean", cache_dir=out / "graphs")
    return load_fold_graph(path)


def _assert_same_graph(first: FoldGraph, second: FoldGraph) -> None:
    """Igualdad exacta de todo salvo la fecha de creacion."""
    assert first.symbols == second.symbols
    for name in ("weight", "corr", "lag"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert dict(first.params) == dict(second.params)


def _fold(
    start: pd.Timestamp = FIRST,
    *,
    kept: list[str] | None = None,
    excluded: tuple[str, ...] = (),
    rows: int = 0,
) -> FoldData:
    """Fold de juguete sin retornos cargados (o con `rows` filas de relleno)."""
    names = list(SYMBOLS if kept is None else kept)
    index = pd.date_range(start, periods=rows, freq="1min")
    returns = pd.DataFrame(0.0, index=index, columns=names)
    return FoldData(
        f"{start:%Y-%m-%d}",
        names,
        names,
        pd.Series(1.0, index=names),
        returns,
        returns.copy(),
        start - TRAIN_DAYS,
        start,
        start + TEST_DAYS,
        excluded,
    )


def _residuals(
    links: list[tuple[int, int, int, float]], columns: list[str], n: int = 3000
) -> pd.DataFrame:
    """Residuos a 5 min antes de `FIRST` con enlaces `(origen, destino, retardo, fuerza)`."""
    noise = np.random.default_rng(SEED).normal(size=(n, len(columns)))
    values = noise.copy()
    for source, target, lag, strength in links:
        values[lag:, target] += strength * noise[:-lag, source]
    index = pd.date_range(end=FIRST - pd.Timedelta(minutes=5), periods=n, freq="5min")
    return pd.DataFrame(values, index=index, columns=columns)


def _use_residuals(monkeypatch: pytest.MonkeyPatch, residuals: pd.DataFrame) -> list[tuple]:
    """Sustituye `horizon_residuals` y devuelve la lista de sus llamadas."""
    calls: list[tuple] = []

    def fake(fold: FoldData, make_model: object, horizon: str, **kwargs: object) -> pd.DataFrame:
        calls.append((make_model, horizon, kwargs))
        return residuals

    monkeypatch.setattr(study_module, "horizon_residuals", fake)
    return calls


def _tiny_graph(fold: FoldData, **kwargs: object) -> FoldGraph:
    """Grafo de una sola arista, sin estimar nada."""
    a, b = fold.kept[:2]
    edges = pd.DataFrame(
        {"source": [a], "target": [b], "lag": [1], "weight": [0.5], "corr": [-0.5], "sign": [-1]}
    )
    return build_fold_graph(
        edges,
        fold.kept,
        test_start=fold.test_start,
        estimation_start=fold.train_start,
        estimation_end=fold.test_start,
        factor="mean",
        method="pcmci",
        interval="5m",
        params={"dropped": [], "n_rows": 10},
    )


def _fake_world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    load_error: dict[str, BaseException] | None = None,
    calc_error: dict[str, BaseException] | None = None,
) -> list[str]:
    """`load_fold` y el calculo de juguete; devuelve los folds cargados."""
    loaded: list[str] = []

    def load(start: pd.Timestamp, **kwargs: object) -> FoldData:
        label = f"{start:%Y-%m-%d}"
        loaded.append(label)
        if label in (load_error or {}):
            raise load_error[label]  # type: ignore[index]
        return _fold(start)

    def calc(fold: FoldData, **kwargs: object) -> FoldGraph:
        if fold.label in (calc_error or {}):
            raise calc_error[fold.label]  # type: ignore[index]
        return _tiny_graph(fold)

    monkeypatch.setattr(study_module, "load_fold", load)
    monkeypatch.setattr(fg, "causal_fold_graph", calc)
    return loaded


@pytest.fixture
def warnings_of(caplog: pytest.LogCaptureFixture):  # noqa: ANN201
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
    """Cambiar los precios desde `test_start` deja el grafo identico bit a bit."""
    altered = _perturbed(tmp_path / "k", closes, FIRST, SECOND - TRAIN_DAYS)
    table = _build(altered, tmp_path, TESTS[:1])
    assert table["error"].tolist() == [""]
    before, after = _load(built[0], FIRST), _load(tmp_path, FIRST)
    assert before.n_edges > 0
    _assert_same_graph(before, after)


def test_graph_changes_when_train_changes(
    built: tuple[Path, pd.DataFrame], closes: dict[str, np.ndarray], tmp_path: Path
) -> None:
    """Contraste: cambiar el train si cambia el grafo."""
    altered = _perturbed(tmp_path / "k", closes, FIRST - TRAIN_DAYS, FIRST)
    _build(altered, tmp_path, TESTS[:1])
    before, after = _load(built[0], FIRST), _load(tmp_path, FIRST)
    assert not np.array_equal(before.corr, after.corr)


def test_each_fold_has_its_own_file_and_window(built: tuple[Path, pd.DataFrame]) -> None:
    """Dos folds dan dos ficheros con su ventana; la estimacion acaba en `test_start`."""
    out, table = built
    assert table["error"].tolist() == ["", ""]
    assert table["path"].nunique() == 2
    graphs = [_load(out, start) for start in (FIRST, SECOND)]
    for graph, start in zip(graphs, (FIRST, SECOND), strict=True):
        assert graph.test_start == start
        assert graph.estimation_end == start
        assert graph.estimation_start == start - TRAIN_DAYS
        assert graph.params["n_rows"] == TRAIN_DAYS // pd.Timedelta(minutes=5)
        assert (graph.method, graph.interval, graph.factor) == ("pcmci", "5m", "mean")
    assert not np.array_equal(graphs[0].corr, graphs[1].corr)


def test_fold_sent_to_compute_has_no_returns(cache: Path, tmp_path: Path) -> None:
    """El fold llega sin retornos de train ni de test y los residuos se piden con `part=train`."""
    folds: list[FoldData] = []
    parts: list[object] = []
    real_graph, real_residuals = fg.causal_fold_graph, study_module.horizon_residuals

    def spy_graph(fold: FoldData, **kwargs: object) -> FoldGraph:
        folds.append(fold)
        return real_graph(fold, **kwargs)  # type: ignore[arg-type]

    def spy_residuals(*args: object, **kwargs: object) -> pd.DataFrame:
        parts.append(kwargs.get("part"))
        return real_residuals(*args, **kwargs)  # type: ignore[arg-type]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fg, "causal_fold_graph", spy_graph)
        patch.setattr(study_module, "horizon_residuals", spy_residuals)
        _build(cache, tmp_path, TESTS[:1])
    assert parts == ["train"]
    assert len(folds) == 1
    assert folds[0].returns_train.shape == (0, len(SYMBOLS))
    assert folds[0].returns_test.shape == (0, len(SYMBOLS))


# --- grafo --------------------------------------------------------------------------------------


@pytest.mark.parametrize("strength", [0.9, -0.9])
def test_injected_lead_has_direction_and_sign(tmp_path: Path, strength: float) -> None:
    """A adelanta 1 barra a B: arista en `[A, B]` con su signo y no una comparable en `[B, A]`."""
    base = _write_cache(tmp_path / "k", _closes(strength))
    _build(base, tmp_path, TESTS[:1])
    graph = _load(tmp_path, FIRST)
    a, b = graph.symbols.index(LEADER), graph.symbols.index(FOLLOWER)
    assert graph.lag[a, b] == 1
    assert np.sign(graph.corr[a, b]) == np.sign(strength)
    assert graph.weight[a, b] > 0.3
    # El factor media mete el adelanto en los demas residuos y puede dejar un eco debil B -> A.
    assert graph.weight[b, a] < graph.weight[a, b] / 5


def test_deterministic(built: tuple[Path, pd.DataFrame], cache: Path, tmp_path: Path) -> None:
    """Dos ejecuciones con los mismos datos dan el mismo grafo."""
    _build(cache, tmp_path, TESTS[:1])
    _assert_same_graph(_load(built[0], FIRST), _load(tmp_path, FIRST))


def test_dropped_coin_is_isolated_node_in_kept_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Los nodos son `fold.kept` en su orden; la descartada queda aislada y en `dropped`."""
    kept = ["ZUSDT", "MUSDT", "AUSDT", "KUSDT"]
    residuals = _residuals([(0, 2, 1, 0.6), (2, 3, 1, 0.6)], kept)
    residuals["MUSDT"] = np.nan
    _use_residuals(monkeypatch, residuals)
    graph = fg.causal_fold_graph(_fold(kept=kept))
    assert graph.symbols == tuple(kept)
    assert graph.params["dropped"] == ["MUSDT"]
    assert not graph.lag[1].any() and not graph.lag[:, 1].any()
    assert graph.lag[0, 2] == 1 and graph.lag[2, 3] == 1
    # Sin factor de por medio el sentido contrario queda vacio.
    assert graph.lag[2, 0] == 0 and graph.lag[3, 2] == 0


def test_all_nan_residuals_raise_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin ningun dato utilizable es un `ValueError`, no un grafo vacio."""
    _use_residuals(monkeypatch, _residuals([], SYMBOLS) * np.nan)
    with pytest.raises(ValueError):
        fg.causal_fold_graph(_fold())


@pytest.mark.parametrize("kept", [[], ["AUSDT"]])
def test_less_than_two_coins_raises(monkeypatch: pytest.MonkeyPatch, kept: list[str]) -> None:
    """Con menos de 2 monedas en `kept` el error es claro y no se leen residuos."""
    calls = _use_residuals(monkeypatch, _residuals([], SYMBOLS))
    with pytest.raises(ValueError, match="menos de 2 monedas"):
        fg.causal_fold_graph(_fold(kept=kept))
    assert calls == []


def test_calls_use_the_five_minute_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Factor media a 5m y los parametros exactos de PCMCI, FDR y poda."""
    calls = _use_residuals(monkeypatch, _residuals([(0, 1, 1, 0.6)], SYMBOLS))
    seen: dict[str, dict[str, object]] = {}

    def spy(name: str) -> None:
        real = getattr(fg, name)

        def wrapper(*args: object, **kwargs: object) -> object:
            seen[name] = kwargs
            return real(*args, **kwargs)

        monkeypatch.setattr(fg, name, wrapper)

    for name in ("run_pcmci", "pcmci_edges", "prune_edges"):
        spy(name)
    fg.causal_fold_graph(_fold(), base_dir="base")
    assert calls == [(MeanFactor, "5m", {"part": "train", "base_dir": "base"})]
    assert seen["run_pcmci"] == {
        "tau_max": 1,
        "vol_window": 12,
        "vol_min_periods": 6,
        "pc_alpha": 0.05,
        "min_valid_share": 0.5,
        "drop_unusable": True,
    }
    assert seen["pcmci_edges"] == {"alpha": 0.05, "method": "bh", "one_per_pair": True}
    assert seen["prune_edges"] == {"min_abs_corr": 0.0, "max_in_degree": None}


def test_factor_excluded_coins_are_applied(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Las monedas excluidas del factor no entran en la media."""
    fold = _fold(excluded=(LEADER,))
    used: list[pd.DataFrame] = []
    real = fg.run_pcmci

    def spy(residuals: pd.DataFrame, **kwargs: object) -> object:
        used.append(residuals)
        return real(residuals, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(fg, "run_pcmci", spy)
    graph = fg.causal_fold_graph(fold, base_dir=cache)

    train = horizon_returns_from_cache(
        SYMBOLS, "5m", to_ms(fold.train_start), to_ms(fold.test_start), base_dir=cache
    )

    def expected(make_model: Callable[[], MeanFactor]) -> pd.DataFrame:
        return study_module.project_fixed(make_model, train, train).residuals

    without = expected(lambda: MeanFactor().excluding([LEADER]))
    pd.testing.assert_frame_equal(used[0], without, check_exact=True)
    assert not used[0].equals(expected(MeanFactor))
    assert graph.params["factor_excluded"] == [LEADER]


def test_edges_match_pair_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """Las aristas son las de PCMCI en `pair_table` sobre los mismos residuos."""
    residuals = _residuals([(0, 1, 1, 0.5), (1, 2, 1, -0.4), (3, 4, 1, 0.1)], SYMBOLS)
    _use_residuals(monkeypatch, residuals)
    graph = fg.causal_fold_graph(_fold())
    table = pair_table(residuals, n_shifts=19)
    rows = table[table["edge_pcmci"]]
    expected = {(r.source, r.target, float(r.val_pcmci)) for r in rows.itertuples()}
    found = {(r.source, r.target, float(r.corr)) for r in graph.to_edges().itertuples()}
    assert len(expected) >= 2
    assert found == expected


def test_one_edge_per_pair_with_two_lags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con dos retardos significativos en un par queda el de mayor `|val|`."""
    _use_residuals(monkeypatch, _residuals([(0, 1, 1, 0.3), (0, 1, 2, 0.8)], SYMBOLS))
    graph = fg.causal_fold_graph(_fold(), tau_max=2)
    assert graph.lag[0, 1] == 2
    assert graph.params["max_lag"] == 2


def test_params_are_complete_and_json_typed(built: tuple[Path, pd.DataFrame]) -> None:
    """`params` trae todo, con tipos JSON, y sobrevive a la ida y vuelta por disco."""
    graph = _load(built[0], FIRST)
    params = dict(graph.params)
    assert params == {
        "alpha": 0.05,
        "fdr_method": "bh",
        "max_lag": 1,
        "pc_alpha": 0.05,
        "vol_window": 12,
        "vol_min_periods": 6,
        "min_valid_share": 0.5,
        "min_abs_corr": 0.0,
        "max_in_degree": None,
        "n_rows": 2304,
        "dropped": [],
        "factor_excluded": [],
    }
    assert json.loads(json.dumps(params)) == params
    assert graph.symbols == tuple(SYMBOLS)


def test_disk_round_trip(cache: Path, tmp_path: Path) -> None:
    """El grafo cargado es igual al estimado en memoria."""
    memory = fg.causal_fold_graph(_fold(), base_dir=cache)
    loaded = load_fold_graph(fg.save_fold_graph(memory, cache_dir=tmp_path))
    _assert_same_graph(memory, loaded)
    assert loaded.estimation_end == memory.estimation_end == FIRST


# --- varios folds -------------------------------------------------------------------------------


@pytest.mark.parametrize("where", ["load", "calc"])
@pytest.mark.parametrize(
    ("error", "text"),
    [
        (ValueError("sin datos"), "sin datos"),
        (OSError("disco"), "disco"),
        (RuntimeError("tigramite"), "tigramite"),
        (MemoryError(), "MemoryError"),
    ],
)
def test_one_failing_fold_does_not_stop_the_rest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    where: str,
    error: BaseException,
    text: str,
) -> None:
    """El fallo queda en `error` y los demas folds se guardan."""
    _fake_world(monkeypatch, **{f"{where}_error": {"2024-04-01": error}})  # type: ignore[arg-type]
    table = fg.build_causal_graphs(
        ["2024-01-01", "2024-04-01", "2024-07-01"], universe=UNIVERSE, cache_dir=tmp_path
    )
    assert table["fold"].tolist() == ["2024-01-01", "2024-04-01", "2024-07-01"]
    assert table["error"].tolist() == ["", text, ""]
    assert table["path"].iloc[1] == "" and pd.isna(table["n_edges"].iloc[1])
    assert len(list(tmp_path.rglob("*.npz"))) == 2


def test_all_folds_failing_keeps_dtypes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Con todos los folds caidos la tabla conserva columnas y tipos."""
    _fake_world(monkeypatch, load_error={label: ValueError("x") for label in TESTS})
    table = fg.build_causal_graphs(TESTS, universe=UNIVERSE, cache_dir=tmp_path)
    assert list(table.columns) == fg.BUILD_COLUMNS
    assert (table["error"] == "x").all()
    assert str(table["n_edges"].dtype) == "Int64" and table["density"].dtype == "float64"


@pytest.mark.parametrize("where", ["load", "calc"])
def test_key_error_propagates_and_done_folds_stay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, where: str
) -> None:
    """Un `KeyError` no se traga, y lo ya estimado queda guardado."""
    _fake_world(monkeypatch, **{f"{where}_error": {"2024-04-01": KeyError("bug")}})  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        fg.build_causal_graphs(["2024-01-01", "2024-04-01"], universe=UNIVERSE, cache_dir=tmp_path)
    assert [p.name for p in tmp_path.rglob("*.npz")] == ["fold-2024-01-01.npz"]


def test_stale_file_is_warned_and_untouched(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    warnings_of: pytest.LogCaptureFixture,
) -> None:
    """Si el fold falla y habia fichero, se avisa y no se toca."""
    _fake_world(monkeypatch)
    fg.build_causal_graphs(TESTS[:1], universe=UNIVERSE, cache_dir=tmp_path)
    path = next(tmp_path.rglob("*.npz"))
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert "ejecucion anterior" not in warnings_of.text
    _fake_world(monkeypatch, calc_error={TESTS[0]: ValueError("x")})
    fg.build_causal_graphs(TESTS[:1], universe=UNIVERSE, cache_dir=tmp_path)
    assert "ejecucion anterior" in warnings_of.text and path.name in warnings_of.text
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_table_counts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Columnas, tipos y cuentas de la tabla."""
    _fake_world(monkeypatch)
    table = fg.build_causal_graphs(TESTS[:1], universe=UNIVERSE, cache_dir=tmp_path)
    assert list(table.columns) == fg.BUILD_COLUMNS
    for name in ("n_nodes", "n_dropped", "n_edges", "n_isolated", "n_rows"):
        assert str(table[name].dtype) == "Int64", name
    assert table["density"].dtype == "float64"
    row = table.iloc[0]
    n = len(SYMBOLS)
    assert (row["n_nodes"], row["n_edges"], row["n_isolated"], row["n_dropped"]) == (n, 1, n - 2, 0)
    assert row["density"] == pytest.approx(1 / (n * (n - 1)))
    assert (row["n_rows"], row["dropped"], row["error"]) == (10, "", "")
    assert Path(row["path"]).is_file()


def test_dropped_column_lists_names(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Las descartadas salen separadas por `;` y cuentan como aisladas."""
    residuals = _residuals([(0, 1, 1, 0.6)], SYMBOLS)
    residuals[["EEEUSDT", "DDDUSDT"]] = np.nan
    _use_residuals(monkeypatch, residuals)
    monkeypatch.setattr(study_module, "load_fold", lambda start, **kw: _fold(start))
    table = fg.build_causal_graphs(TESTS[:1], universe=UNIVERSE, cache_dir=tmp_path)
    row = table.iloc[0]
    assert (row["n_nodes"], row["n_dropped"], row["dropped"]) == (6, 2, "EEEUSDT;DDDUSDT")
    graph = _load_from(tmp_path, FIRST)
    linked = graph.lag > 0
    assert row["n_isolated"] == int((~(linked.any(0) | linked.any(1))).sum()) >= 2
    assert row["n_edges"] == graph.n_edges


def _load_from(cache_dir: Path, start: pd.Timestamp) -> FoldGraph:
    path = graph_path(start, method="pcmci", interval="5m", factor="mean", cache_dir=cache_dir)
    return load_fold_graph(path)


def test_two_jobs_give_the_same_files_and_table(
    built: tuple[Path, pd.DataFrame], cache: Path, tmp_path: Path
) -> None:
    """Con procesos de verdad, `jobs=2` da lo mismo que `jobs=1`."""
    table = _build(cache, tmp_path, jobs=2)
    one = built[1].drop(columns="path")
    pd.testing.assert_frame_equal(table.drop(columns="path"), one)
    for start in (FIRST, SECOND):
        _assert_same_graph(_load(built[0], start), _load(tmp_path, start))


@pytest.mark.parametrize(
    ("tests", "jobs"),
    [
        (TESTS, 0),
        (TESTS, True),
        (TESTS, 1.5),
        ([], 1),
        ("2024-04-01", 1),
        (["2024-02-01"], 1),
        (["2024-04-02"], 1),
        (["abc"], 1),
        (["2026-01-01"], 1),
        (["2024-04-01", "2026-04-01"], 1),
    ],
)
def test_bad_arguments_fail_before_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tests: object, jobs: object
) -> None:
    """Argumentos invalidos y la reserva de 2026 fallan sin cargar datos."""

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("no se debe cargar nada")

    monkeypatch.setattr(study_module, "load_fold", forbidden)
    monkeypatch.setattr(fg, "load_universe", forbidden)
    with pytest.raises(ValueError):
        fg.build_causal_graphs(tests, jobs=jobs, cache_dir=tmp_path)  # type: ignore[arg-type]


def test_tests_are_sorted_and_unique(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Se cargan sin repetir y en orden."""
    loaded = _fake_world(monkeypatch)
    table = fg.build_causal_graphs(
        ["2024-07-01", "2024-01-01", "2024-07-01"], universe=UNIVERSE, cache_dir=tmp_path
    )
    assert loaded == table["fold"].tolist() == ["2024-01-01", "2024-07-01"]


def test_default_is_the_twelve_folds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Sin `tests` son los 12 folds de D-37."""
    loaded = _fake_world(monkeypatch)
    fg.build_causal_graphs(universe=UNIVERSE, cache_dir=tmp_path)
    assert loaded == list(WALK_FORWARD_TESTS) and len(loaded) == 12


# --- CLI ----------------------------------------------------------------------------------------


def _fake_cli(monkeypatch: pytest.MonkeyPatch, error: str = "") -> list[tuple]:
    calls: list[tuple] = []

    def build(tests: list[str], **kwargs: object) -> pd.DataFrame:
        calls.append((tests, kwargs))
        row = {"fold": "2024-04-01", "error": error}
        if not error:
            row |= {"n_nodes": 3, "n_edges": 1, "n_isolated": 1, "path": "p"}
        return pd.DataFrame([row])

    monkeypatch.setattr(cli, "build_causal_graphs", build)
    return calls


def test_cli_ok_passes_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sale con 0 y pasa fechas (comas y espacios), `jobs` y `rebuild`."""
    calls = _fake_cli(monkeypatch)
    argv = ["causal-folds", "--tests", "2024-01-01,2024-04-01", "2024-07-01,", "--jobs", "3"]
    assert cli.main([*argv, "--rebuild"]) == 0
    assert calls == [(["2024-01-01", "2024-04-01", "2024-07-01"], {"jobs": 3, "rebuild": True})]
    assert cli.main(["causal-folds"]) == 0
    assert calls[1] == (list(WALK_FORWARD_TESTS), {"jobs": 1, "rebuild": False})


def test_cli_failed_fold_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fold con error da 1."""
    _fake_cli(monkeypatch, error="sin datos")
    assert cli.main(["causal-folds"]) == 1


@pytest.mark.parametrize(
    "error", [ValueError("x"), RuntimeError("x"), OSError("x"), cli.ConfigError("x")]
)
def test_cli_expected_errors_exit_1(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """Un error esperado del trabajo da 1, sin excepcion."""

    def boom(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(cli, "build_causal_graphs", boom)
    assert cli.main(["causal-folds"]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["otra"],
        ["causal-folds", "--tests"],
        ["causal-folds", "--tests", ","],
        ["causal-folds", "--tests", "abc"],
        ["causal-folds", "--tests", "99999-01-01"],
        ["causal-folds", "--tests", "2026-01-01"],
        ["causal-folds", "--jobs", "0"],
        ["causal-folds", "--jobs", "dos"],
    ],
)
def test_cli_bad_arguments_exit_2(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    """Argumentos invalidos dan 2 sin llegar a calcular."""
    calls = _fake_cli(monkeypatch)
    assert cli.main(argv) == 2
    assert calls == []


@pytest.mark.integration
def test_cli_module_has_no_traceback() -> None:
    """`python -m miax.graph` con una fecha mala sale con 2 y sin traceback."""
    done = subprocess.run(
        [sys.executable, "-m", "miax.graph", "causal-folds", "--tests", "abc"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 2
    assert "Traceback" not in done.stderr


@pytest.mark.integration
def test_import_graph_does_not_load_heavy_modules() -> None:
    """`import miax.graph` no carga tigramite ni `miax.eval`."""
    code = (
        "import sys, miax.graph; "
        "print([m for m in sys.modules if m.split('.')[0] == 'tigramite' "
        "or m.startswith('miax.eval')])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
    )
    assert done.stdout.strip() == "[]"
