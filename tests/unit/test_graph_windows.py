"""Grafos por ventana deslizante (MIAX-091): datos sinteticos, sin red ni cache real."""

from __future__ import annotations

import dataclasses
import functools
import logging
import pickle
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as eval_cli
import miax.eval.graph_windows as gw
from miax.eval.beta_study import FoldData, warn_missing_history
from miax.features.tick import DEFAULT_MAX_TICK_BPS
from miax.graph import (
    FoldGraph,
    build_fold_graph,
    graph_path,
    load_fold_graph,
    save_fold_graph,
    validate_fold_graph,
)
from miax.graph.prune import DEFAULT_MAX_IN_DEGREE, DEFAULT_MIN_ABS_CORR
from miax.ingest import save_klines
from miax.ingest.klines import KLINE_COLUMNS, KLINE_DTYPES
from miax.utils.config import ConfigError

SEED = 91
MINUTE = pd.Timedelta(minutes=1)
# Carpeta real por defecto, leida antes de que el fixture autouse la redirija.
REAL_DIR = gw.windows_dir(3)
REAL_GRAPH_DIR = gw.GRAPH_DIR


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


FEB, MAR, APR = _ts("2025-02-01"), _ts("2025-03-01"), _ts("2025-04-01")


def _universe(quarters: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for start, symbols in quarters.items():
        end = _ts(start) + pd.DateOffset(months=3)
        rows += [
            {
                "period_start": _ts(start),
                "period_end": end,
                "symbol": symbol,
                "first_candle": "2020-01-01",
            }
            for symbol in symbols
        ]
    return pd.DataFrame(rows)


UNIVERSE = _universe(
    {
        "2024-10-01": ["AAA", "BBB", "QQQ"],
        "2025-01-01": ["AAA", "BBB", "CCC"],
        "2025-04-01": ["AAA", "BBB", "DDD"],
        "2025-10-01": ["AAA", "ZZZ"],
    }
)


@pytest.fixture(autouse=True)
def _never_write_in_repo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La carpeta por defecto de los grafos apunta a `tmp_path` en todos los tests."""
    monkeypatch.setattr(gw, "GRAPH_DIR", str(tmp_path / "default-graphs"))


@pytest.fixture
def logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Los loggers de miax no propagan: se les cuelga el handler de caplog."""
    names = ("miax.eval.graph_windows", "miax.eval.beta_study")
    for name in names:
        logging.getLogger(name).addHandler(caplog.handler)
    yield caplog
    for name in names:
        logging.getLogger(name).removeHandler(caplog.handler)


# --- window_ends y window_symbols ---


def test_window_ends_default_grid() -> None:
    """Por defecto salen 55 fines mensuales en UTC."""
    ends = gw.window_ends(gw.FIRST_END, gw.LAST_END)
    assert len(ends) == 55
    assert ends[0] == _ts("2021-07-01") and ends[-1] == _ts("2026-01-01")
    assert ends[1] == _ts("2021-08-01")
    assert all(e.day == 1 and e == e.normalize() and str(e.tz) == "UTC" for e in ends)


def test_window_ends_step_and_single() -> None:
    """El paso se respeta y un rango de un solo mes da un fin."""
    ends = gw.window_ends("2025-01-01", "2025-08-01", step_months=3)
    assert ends == [_ts("2025-01-01"), _ts("2025-04-01"), _ts("2025-07-01")]
    assert gw.window_ends(FEB, FEB) == [FEB]


@pytest.mark.parametrize(
    ("first", "last", "kwargs"),
    [
        ("2025-01-02", "2025-03-01", {}),
        ("2025-01-01", "2025-03-02", {}),
        ("2025-01-01T01:00", "2025-03-01", {}),
        (pd.Timestamp("2025-01-01"), "2025-03-01", {}),
        ("2025-01-01", pd.Timestamp("2025-03-01", tz="Europe/Madrid"), {}),
        ("2025-03-01", "2025-01-01", {}),
        ("2025-01-01", "2026-02-01", {}),
        ("NaT", "2025-03-01", {}),
        ("2025-01-01", "2025-03-01", {"step_months": 0}),
        ("2025-01-01", "2025-03-01", {"step_months": 1.5}),
        ("2025-01-01", "2025-03-01", {"step_months": True}),
    ],
)
def test_window_ends_rejects(first: object, last: object, kwargs: dict) -> None:
    """Fechas, orden, reserva o paso invalidos dan `ValueError`."""
    with pytest.raises(ValueError):
        gw.window_ends(first, last, **kwargs)


@pytest.mark.parametrize(
    ("end", "expected"),
    [
        ("2025-01-01", ["AAA", "BBB", "QQQ"]),
        ("2025-02-01", ["AAA", "BBB", "CCC"]),
        ("2025-04-01", ["AAA", "BBB", "CCC"]),
        ("2025-05-01", ["AAA", "BBB", "DDD"]),
        ("2026-01-01", ["AAA", "ZZZ"]),
    ],
)
def test_window_symbols_uses_quarter_of_last_day(end: str, expected: list[str]) -> None:
    """La lista es la del trimestre del ultimo dia."""
    assert gw.window_symbols(UNIVERSE, _ts(end)) == expected


# --- window_fold con retornos falsos ---


def _fake_cache(
    monkeypatch: pytest.MonkeyPatch, gaps: dict[str, int] | None = None, rows: int = 100
) -> dict[str, list]:
    """Sustituye lectura de retornos, salto de precio y aviso; `gaps` = filas no finitas."""
    calls: dict[str, list] = {"returns": [], "tick": [], "history": []}

    def returns(symbols, interval, start_ms, end_ms, *, base_dir):  # noqa: ANN001, ANN202
        calls["returns"].append((list(symbols), interval, start_ms, end_ms))
        index = pd.date_range(pd.Timestamp(start_ms, unit="ms", tz="UTC"), periods=rows, freq="min")
        frame = pd.DataFrame(1.0, index=index, columns=list(symbols))
        for symbol, n in (gaps or {}).items():
            frame.iloc[:n, frame.columns.get_loc(symbol)] = np.nan
        return frame

    def tick(symbols, start, end, *, max_tick_bps, base_dir):  # noqa: ANN001, ANN202
        calls["tick"].append((list(symbols), start, end, max_tick_bps))
        return (symbols[0],)

    monkeypatch.setattr(gw, "horizon_returns_from_cache", returns)
    monkeypatch.setattr(gw, "coarse_tick_symbols", tick)
    monkeypatch.setattr(gw, "warn_missing_history", lambda *a, **k: calls["history"].append(a))
    return calls


def test_window_fold_shape_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Filas `[start, end)`, test vacio y salto medido dentro."""
    calls = _fake_cache(monkeypatch)
    fold = gw.window_fold("2025-04-01", universe=UNIVERSE)
    ms = lambda day: int(_ts(day).timestamp() * 1000)
    assert calls["returns"] == [(["AAA", "BBB", "CCC"], "1m", ms("2025-01-01"), ms("2025-04-01"))]
    assert (fold.train_start, fold.test_start, fold.test_end) == (_ts("2025-01-01"), APR, APR)
    assert fold.label == "2025-04-01"
    assert fold.returns_test.shape == (0, 3)
    assert list(fold.returns_test.columns) == list(fold.returns_train.columns) == fold.kept
    assert len(fold.returns_train) == 100
    assert fold.factor_excluded == ("AAA",)
    assert calls["tick"] == [(fold.kept, fold.train_start, APR, DEFAULT_MAX_TICK_BPS)]


def test_window_fold_month_arithmetic_and_no_tick_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Meses naturales y filtro apagable."""
    calls = _fake_cache(monkeypatch)
    fold = gw.window_fold(MAR, window_months=1, universe=UNIVERSE, max_tick_bps=None)
    assert fold.train_start == FEB
    assert fold.factor_excluded == () and calls["tick"] == []


@pytest.mark.parametrize(("missing", "kept"), [(50, True), (51, False)])
def test_window_fold_valid_share_is_inclusive(
    monkeypatch: pytest.MonkeyPatch, logs: pytest.LogCaptureFixture, missing: int, kept: bool
) -> None:
    """Con justo el minimo de datos la moneda entra."""
    calls = _fake_cache(monkeypatch, gaps={"CCC": missing})
    fold = gw.window_fold(FEB, universe=UNIVERSE)
    assert ("CCC" in fold.kept) is kept
    assert fold.train_valid["CCC"] == pytest.approx((100 - missing) / 100)
    assert fold.symbols == ["AAA", "BBB", "CCC"]
    assert ("sin el minimo de datos: CCC" in logs.text) is not kept
    # La moneda descartada no llega al calculo del salto de precio.
    assert calls["tick"][0][0] == fold.kept
    assert calls["history"][0][2:5] == (["AAA", "BBB", "CCC"], fold.kept, fold.train_start)


def test_window_fold_custom_share_and_all_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Umbral propio y menos de 2 monedas."""
    _fake_cache(monkeypatch, gaps={"CCC": 20})
    fold = gw.window_fold(FEB, universe=UNIVERSE, min_valid_share=0.9)
    assert fold.kept == ["AAA", "BBB"]
    _fake_cache(monkeypatch, gaps={"BBB": 100, "CCC": 100})
    with pytest.raises(gw.WindowSkipped, match=r"menos de 2 monedas con datos \(1\)"):
        gw.window_fold(FEB, universe=UNIVERSE)


def test_window_fold_quarter_missing_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin trimestre en el universo no se lee nada."""
    calls = _fake_cache(monkeypatch)
    with pytest.raises(gw.WindowSkipped, match="no esta en el universo"):
        gw.window_fold("2025-08-01", universe=UNIVERSE)
    assert calls["returns"] == []


@pytest.mark.parametrize(
    ("end", "kwargs"),
    [
        ("2026-02-01", {}),
        ("2025-02-02", {}),
        ("2025-02-01", {"window_months": 0}),
        ("2025-02-01", {"min_valid_share": 0.0}),
        ("2025-02-01", {"min_valid_share": 1.01}),
    ],
)
def test_window_fold_bad_arguments_read_nothing(
    monkeypatch: pytest.MonkeyPatch, end: str, kwargs: dict
) -> None:
    """Argumentos invalidos fallan antes de leer."""
    calls = _fake_cache(monkeypatch)
    with pytest.raises(ValueError) as error:
        gw.window_fold(end, universe=UNIVERSE, **kwargs)
    assert not isinstance(error.value, gw.WindowSkipped)
    assert calls["returns"] == []


# --- warn_missing_history publico ---


def test_warn_missing_history_reports_only_listed_and_uncached(
    monkeypatch: pytest.MonkeyPatch, logs: pytest.LogCaptureFixture
) -> None:
    """Solo listadas sin cache."""
    start = _ts("2025-01-01")
    bounds = {"HALF": (int(_ts("2025-01-20").timestamp() * 1000), 0), "FULL": (0, 0)}
    monkeypatch.setattr(
        "miax.eval.beta_study.cache_bounds", lambda s, i, *, base_dir: bounds.get(s)
    )
    universe = pd.DataFrame(
        {
            "symbol": ["HALF", "NONE", "FULL", "NEW", "KEPT"],
            "first_candle": ["2020-01-01"] * 3 + ["2025-01-02", "2020-01-01"],
        }
    )
    symbols = list(universe["symbol"])
    warn_missing_history("x", universe, symbols, ["KEPT"], start)
    assert "2 monedas" in logs.text and logs.text.rstrip().endswith("HALF, NONE")
    logs.clear()
    warn_missing_history("x", universe.drop(columns="first_candle"), symbols, [], start)
    assert logs.text == ""


# --- lead_lag_window_graph en memoria ---

COINS = [f"C{i}" for i in range(8)]


def _memory_fold(rows: int = 6000, excluded: tuple[str, ...] = ()) -> FoldData:
    """Fold de ventana con C0 adelantando 2 minutos a C1."""
    x = np.random.default_rng(SEED).standard_normal((rows, len(COINS)))
    x[2:, 1] += 0.4 * x[:-2, 0]
    index = pd.date_range(end=FEB - MINUTE, periods=rows, freq="min")
    returns = pd.DataFrame(x, index=index, columns=COINS)
    return FoldData(
        "2025-02-01",
        COINS,
        COINS,
        pd.Series(1.0, index=COINS),
        returns,
        returns.iloc[0:0],
        _ts("2025-01-01"),
        FEB,
        FEB,
        excluded,
    )


def test_lead_lag_recovers_injected_link_and_params() -> None:
    """Enlace, retardo, contrato y `params`."""
    graph = gw.lead_lag_window_graph(_memory_fold(excluded=("C7",)))
    validate_fold_graph(graph)
    assert graph.symbols == tuple(COINS)
    assert graph.lag[0, 1] == 2 and graph.corr[0, 1] > 0.25
    assert graph.weight.max() == graph.weight[0, 1]
    assert (graph.method, graph.interval, graph.factor) == ("lead_lag", "1m", "mean")
    assert graph.estimation_start == _ts("2025-01-01")
    assert graph.estimation_end == graph.test_start == FEB
    params = dict(graph.params)
    assert params.pop("n_edges_raw") >= graph.n_edges
    assert params == {
        "alpha": 0.05,
        "fdr_method": "bh",
        "max_lag": 5,
        "n_shifts": 199,
        "min_obs": 1000,
        "min_shift_rows": 1440,
        "engine": "direct",
        "vol_window": 60,
        "min_abs_corr": DEFAULT_MIN_ABS_CORR,
        "max_in_degree": DEFAULT_MAX_IN_DEGREE,
        "n_rows": 6000,
        "factor_excluded": ["C7"],
    }
    # D-58: poda por defecto, no la de los folds de train (que no poda).
    assert (params["min_abs_corr"], params["max_in_degree"]) == (0.010, 8)


def test_lead_lag_forwards_estimation_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Los argumentos llegan al calculo y a la poda."""
    seen: dict[str, object] = {}

    def fake_edges(residuals, **kwargs):  # noqa: ANN001, ANN003, ANN202
        seen.update(kwargs)
        return pd.DataFrame(
            {
                "source": ["C0", "C2", "C3"],
                "target": ["C1", "C1", "C4"],
                "lag": pd.array([2, 1, 1], dtype="Int64"),
                "weight": [0.3, 0.2, 0.005],
                "corr": [0.3, -0.2, 0.005],
                "sign": pd.array([1, -1, 1], dtype="Int64"),
            }
        )

    monkeypatch.setattr(gw, "returns_edges", fake_edges)
    fold = _memory_fold()
    default = gw.lead_lag_window_graph(fold)
    assert default.n_edges == 2 and default.params["n_edges_raw"] == 3
    # Solo el tope de entrantes, sin suelo: C1 pierde su arista mas debil.
    capped = gw.lead_lag_window_graph(fold, max_in_degree=1, min_abs_corr=0.0)
    assert capped.n_edges == 2 and capped.lag[2, 1] == 0 and capped.lag[0, 1] == 2
    given = {
        "alpha": 0.1,
        "fdr_method": "by",
        "max_lag": 4,
        "n_shifts": 19,
        "min_obs": 500,
        "min_shift_rows": 100,
        "engine": "fft",
    }
    graph = gw.lead_lag_window_graph(fold, max_in_degree=1, min_abs_corr=0.25, **given)
    assert seen == {**given, "vol_window": 60}
    assert graph.n_edges == 1 and graph.weight[0, 1] == 0.3
    assert {k: graph.params[k] for k in given} == given
    assert (graph.params["min_abs_corr"], graph.params["max_in_degree"]) == (0.25, 1)


# --- Cache sintetica real: los dos metodos de punta a punta y antifuga ---

LEADER, FOLLOWER, COARSE, SPARSE, ABSENT = "AAAUSDT", "BBBUSDT", "EEEUSDT", "SSSUSDT", "NNNUSDT"
KEPT = [LEADER, FOLLOWER, "CCCUSDT", COARSE]
CACHE_UNIVERSE = _universe({"2025-01-01": [*KEPT, SPARSE, ABSENT]})
TIMES = pd.date_range("2024-12-27", "2025-02-06", freq="min", inclusive="left", tz="UTC")
# Margen antes del inicio: el primer retorno a 5 min usa las 2 barras anteriores a la ventana.
BEFORE = TIMES < _ts("2025-01-01") - pd.Timedelta(minutes=10)
AFTER = TIMES >= FEB


def _closes() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    n = len(TIMES)
    factor = rng.normal(0.0, 0.001, n)
    noise = {s: rng.normal(0.0, 0.001, n) for s in [*KEPT, SPARSE]}
    noise[FOLLOWER][5:] += 0.9 * noise[LEADER][:-5]
    out = {s: 100.0 * np.exp(np.cumsum(factor + noise[s])) for s in noise}
    # Salto minimo de 1 sobre ~100: unos 100 pb, por encima del limite de D-86.
    out[COARSE] = np.round(out[COARSE])
    return out


def _write_cache(base: Path, closes: dict[str, np.ndarray]) -> Path:
    for symbol, close in closes.items():
        keep = np.ones(len(TIMES), dtype=bool)
        if symbol == SPARSE:
            keep = np.asarray(TIMES >= _ts("2025-01-25"))
        open_times = TIMES[keep].as_unit("ms").asi8
        n = len(open_times)
        values = close[keep]
        frame = pd.DataFrame(
            {
                "open_time": open_times,
                "open": values,
                "high": values,
                "low": values,
                "close": values,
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
        save_klines(frame, symbol, "1m", base_dir=base)
    return base


def _perturbed(mask: np.ndarray) -> dict[str, np.ndarray]:
    """Cierres con las velas de `mask` alteradas y redondeadas (salto grueso)."""
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for symbol, close in _closes().items():
        changed = close.copy()
        changed[mask] = np.round(changed[mask] * np.exp(rng.normal(0.0, 0.05, mask.sum())))
        out[symbol] = changed
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, pd.DataFrame]:
    """Cache sintetica y una corrida real de los dos metodos para la ventana de enero."""
    base = _write_cache(tmp_path_factory.mktemp("klines"), _closes())
    out = tmp_path_factory.mktemp("graphs")
    table = gw.build_window_graphs(
        [FEB], window_months=1, universe=CACHE_UNIVERSE, base_dir=base, cache_dir=out
    )
    return base, out, table


def _load(out: Path, method: str, end: pd.Timestamp = FEB) -> FoldGraph:
    interval = {"pcmci": "5m", "lead_lag": "1m"}[method]
    return load_fold_graph(
        graph_path(end, method=method, interval=interval, factor="mean", cache_dir=out)
    )


CONFIG_KEYS = {
    "pcmci": [
        "alpha",
        "fdr_method",
        "max_lag",
        "pc_alpha",
        "vol_window",
        "vol_min_periods",
        "min_valid_share",
        "min_abs_corr",
        "max_in_degree",
        "max_tick_bps",
        "window_min_valid_share",
        "window_months",
    ],
    "lead_lag": [
        "alpha",
        "fdr_method",
        "max_lag",
        "n_shifts",
        "min_obs",
        "min_shift_rows",
        "engine",
        "vol_window",
        "min_abs_corr",
        "max_in_degree",
        "max_tick_bps",
        "window_min_valid_share",
        "window_months",
    ],
}


@pytest.mark.parametrize(("method", "lag"), [("pcmci", 1), ("lead_lag", 5)])
def test_real_window_graph(built: tuple, method: str, lag: int) -> None:
    """Cache sintetica de punta a punta en los dos metodos."""
    _, out, table = built
    row = table.set_index("method").loc[method]
    assert row["error"] == "" and not row["reused"]
    graph = _load(out, method)
    validate_fold_graph(graph)
    assert graph.symbols == tuple(KEPT)
    assert graph.lag[0, 1] == lag and graph.corr[0, 1] > 0.05
    assert graph.estimation_start == _ts("2025-01-01")
    assert graph.estimation_end == graph.test_start == FEB
    assert graph.params["discarded"] == [SPARSE, ABSENT]
    assert graph.params["factor_excluded"] == [COARSE]
    assert graph.params["window_months"] == 1
    assert graph.params["max_tick_bps"] == DEFAULT_MAX_TICK_BPS
    assert graph.params["window_min_valid_share"] == 0.5
    extra = {"n_rows", "factor_excluded", "n_edges_raw", "dropped", "discarded"}
    assert set(graph.params) - extra == set(CONFIG_KEYS[method])
    assert (row["start"], row["end"]) == ("2025-01-01", "2025-02-01")
    assert (row["n_nodes"], row["n_edges"]) == (4, graph.n_edges)
    assert (
        row["n_rows"] == graph.params["n_rows"] == 31 * 24 * {"pcmci": 12, "lead_lag": 60}[method]
    )
    assert row["factor_excluded"] == COARSE


def test_real_output_is_reused(built: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lo que escribe la estimacion real coincide con la configuracion que se le pide."""
    base, out, _ = built

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("no debia recalcular")

    monkeypatch.setattr(gw, "window_graph", boom)
    table = gw.build_window_graphs(
        [FEB], window_months=1, universe=CACHE_UNIVERSE, base_dir=base, cache_dir=out
    )
    assert table["reused"].tolist() == [True, True]
    assert table["error"].tolist() == ["", ""]


def _window(base: Path, method: str) -> FoldGraph:
    return gw.window_graph(FEB, method, window_months=1, universe=CACHE_UNIVERSE, base_dir=base)


@pytest.fixture
def quick_lead_lag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Menos desfases y motor `fft`: la antifuga depende de las filas leidas, no de ellos."""
    quick = functools.partial(gw.lead_lag_window_graph, n_shifts=19, engine="fft")
    monkeypatch.setattr(gw, "lead_lag_window_graph", quick)


@pytest.mark.parametrize("method", ["pcmci", "lead_lag"])
def test_no_leak_outside_the_window(
    built: tuple, quick_lead_lag: None, tmp_path: Path, method: str
) -> None:
    """Alterar velas desde `end` y antes de `start` no cambia el grafo."""
    base = built[0]
    other = _write_cache(tmp_path / "klines", _perturbed(np.asarray(BEFORE | AFTER)))
    original, changed = _window(base, method), _window(other, method)
    assert changed.symbols == original.symbols
    for name in ("weight", "corr", "lag"):
        np.testing.assert_array_equal(getattr(changed, name), getattr(original, name))
    assert dict(changed.params) == dict(original.params)


def test_leak_check_detects_changes_inside(
    built: tuple, quick_lead_lag: None, tmp_path: Path
) -> None:
    """Control: la misma perturbacion dentro de la ventana si cambia el grafo."""
    inside = np.asarray((TIMES >= _ts("2025-01-10")) & (TIMES < _ts("2025-01-12")))
    other = _write_cache(tmp_path / "klines", _perturbed(inside))
    changed, original = _window(other, "lead_lag"), _window(built[0], "lead_lag")
    assert not np.array_equal(changed.corr, original.corr)


def test_window_graph_rejects_method_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Metodo desconocido: no se lee nada."""
    calls = _fake_cache(monkeypatch)
    with pytest.raises(ValueError, match="method"):
        gw.window_graph(FEB, "pearson", universe=UNIVERSE)
    assert calls["returns"] == []


# --- build_window_graphs con estimacion falsa ---


def _fake_graph(
    end: pd.Timestamp, method: str, *, window_months: int = 1, universe: pd.DataFrame = UNIVERSE
) -> FoldGraph:
    """Grafo de una arista con los `params` de la configuracion vigente."""
    symbols = gw.window_symbols(universe, end)
    edges = pd.DataFrame(
        {
            "source": [symbols[0]],
            "target": [symbols[1]],
            "lag": [1],
            "weight": [0.5],
            "corr": [-0.5],
            "sign": [-1],
        }
    )
    interval = {"pcmci": "5m", "lead_lag": "1m"}[method]
    params = {
        **gw._config_params(method),
        "window_months": window_months,
        "discarded": [],
        "n_rows": 10,
        "factor_excluded": [],
    }
    return build_fold_graph(
        edges,
        symbols,
        test_start=end,
        estimation_start=end - pd.DateOffset(months=window_months),
        estimation_end=end,
        factor="mean",
        method=method,
        interval=interval,
        params=params,
    )


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, pd.Timestamp]]:
    """Sustituye la estimacion y anota que ventanas se calculan."""
    done: list[tuple[str, pd.Timestamp]] = []

    def fake(end, method, *, window_months, universe, base_dir):  # noqa: ANN001, ANN202
        done.append((method, end))
        return _fake_graph(end, method, window_months=window_months, universe=universe)

    monkeypatch.setattr(gw, "window_graph", fake)
    return done


def _build(out: Path, ends: list | None = None, **kwargs: object) -> pd.DataFrame:
    kwargs.setdefault("window_months", 1)
    kwargs.setdefault("universe", UNIVERSE)
    return gw.build_window_graphs(
        [FEB, MAR] if ends is None else ends,
        cache_dir=out,
        **kwargs,  # type: ignore[arg-type]
    )


def test_build_rows_order_and_values(calls: list, tmp_path: Path) -> None:
    """Una fila por metodo y fin, sin repetir."""
    table = _build(tmp_path, [MAR, "2025-02-01", FEB])
    assert list(table.columns) == gw.BUILD_COLUMNS
    assert list(zip(table["method"], table["end"], strict=True)) == [
        ("pcmci", "2025-02-01"),
        ("pcmci", "2025-03-01"),
        ("lead_lag", "2025-02-01"),
        ("lead_lag", "2025-03-01"),
    ]
    # Se calcula por fecha y luego por metodo.
    assert calls == [("pcmci", FEB), ("lead_lag", FEB), ("pcmci", MAR), ("lead_lag", MAR)]
    assert (table["n_nodes"] == 3).all() and (table["n_edges"] == 1).all()
    assert (table["n_isolated"] == 1).all()
    assert table["density"].tolist() == pytest.approx([1 / 6] * 4)
    assert str(table["n_edges"].dtype) == "Int64"
    assert all(Path(p).is_file() for p in table["path"])


def test_build_path_is_relative_inside_repo(
    calls: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """La ruta dentro del repo sale relativa."""
    monkeypatch.setattr(gw, "REPO_ROOT", tmp_path)
    table = _build(tmp_path / "out", [FEB], methods=["lead_lag"])
    assert table["path"].tolist() == ["out/lead_lag-1m-mean/fold-2025-02-01.npz"]


def test_build_default_dir_depends_on_window(calls: list) -> None:
    """La carpeta por defecto lleva la ventana."""
    assert REAL_DIR == f"{REAL_GRAPH_DIR}/windows-3m"
    table = gw.build_window_graphs([APR], methods=["lead_lag"], window_months=2, universe=UNIVERSE)
    assert Path(table["path"][0]).parent.parent == Path(gw.GRAPH_DIR) / "windows-2m"


def test_build_loads_universe_only_if_not_given(
    calls: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sin universo se carga el congelado."""
    monkeypatch.setattr(gw, "load_universe", lambda: UNIVERSE)
    table = gw.build_window_graphs([FEB], window_months=1, cache_dir=tmp_path)
    assert table["error"].tolist() == ["", ""]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ends": []},
        {"ends": "2025-02-01"},
        {"ends": [FEB, "2026-02-01"]},
        {"methods": []},
        {"methods": "pcmci"},
        {"methods": ["pcmci", "otro"]},
        {"jobs": 0},
        {"window_months": 0},
    ],
)
def test_build_bad_arguments_compute_nothing(calls: list, tmp_path: Path, kwargs: dict) -> None:
    """Argumentos invalidos fallan antes de calcular."""
    arguments: dict = {"ends": [FEB], "universe": UNIVERSE, "cache_dir": tmp_path, **kwargs}
    with pytest.raises(ValueError):
        gw.build_window_graphs(arguments.pop("ends"), **arguments)
    assert calls == []


def test_build_failure_marks_row_and_continues(
    calls: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un fallo va a `error` y las demas siguen."""
    good = gw.window_graph

    def flaky(end, method, **kwargs):  # noqa: ANN001, ANN003, ANN202
        if end == FEB and method == "pcmci":
            raise gw.WindowSkipped("sin datos")
        if end == FEB:
            raise MemoryError
        return good(end, method, **kwargs)

    monkeypatch.setattr(gw, "window_graph", flaky)
    table = _build(tmp_path)
    assert table["error"].tolist() == ["sin datos", "", "MemoryError", ""]
    failed = table.iloc[0]
    assert (failed["start"], failed["end"]) == ("2025-01-01", "2025-02-01")
    assert pd.isna(failed["n_nodes"]) and pd.isna(failed["n_edges"])
    assert (failed["path"], failed["factor_excluded"], failed["reused"]) == ("", "", False)
    # Sin grafo vacio fingido.
    assert len(list(tmp_path.rglob("*.npz"))) == 2


@pytest.mark.parametrize("error", [ValueError, OSError, RuntimeError])
def test_build_expected_errors_from_save(
    calls: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type
) -> None:
    """Los errores esperables al guardar tambien."""

    def broken(*args: object, **kwargs: object) -> None:
        raise error("disco")

    monkeypatch.setattr(gw, "save_fold_graph", broken)
    assert _build(tmp_path, [FEB])["error"].tolist() == ["disco", "disco"]


def test_build_unexpected_error_propagates_keeping_done(
    calls: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un bug propaga y lo hecho queda."""
    good = gw.window_graph

    def bug(end, method, **kwargs):  # noqa: ANN001, ANN003, ANN202
        if end == MAR:
            raise KeyError("bug")
        return good(end, method, **kwargs)

    monkeypatch.setattr(gw, "window_graph", bug)
    with pytest.raises(KeyError):
        _build(tmp_path)
    assert len(list(tmp_path.rglob("fold-2025-02-01.npz"))) == 2


def test_build_failure_sets_old_file_aside(
    calls: list,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    logs: pytest.LogCaptureFixture,
) -> None:
    """El fichero anterior pasa a `.stale`."""
    _build(tmp_path, methods=["lead_lag"])

    def fail(*args: object, **kwargs: object) -> None:
        raise gw.WindowSkipped("ahora falla")

    monkeypatch.setattr(gw, "window_graph", fail)
    table = _build(tmp_path, [MAR], methods=["lead_lag"], rebuild=True)
    assert table["error"].tolist() == ["ahora falla"]
    folder = tmp_path / "lead_lag-1m-mean"
    assert sorted(p.name for p in folder.iterdir()) == [
        "fold-2025-02-01.npz",
        "fold-2025-03-01.npz.stale",
    ]
    assert "renombrado" in logs.text and "ahora falla" in logs.text
    loaded = gw.load_window_graphs("lead_lag", window_months=1, cache_dir=tmp_path)
    assert [g.estimation_end for g in loaded] == [FEB]


def test_build_set_aside_that_cannot_rename_only_warns(
    calls: list,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    logs: pytest.LogCaptureFixture,
) -> None:
    """Si no se puede renombrar, avisa."""
    _build(tmp_path, [FEB], methods=["lead_lag"])

    def locked(self: Path, target: Path) -> None:
        raise PermissionError("abierto")

    def fail(*args: object, **kwargs: object) -> None:
        raise gw.WindowSkipped("ahora falla")

    monkeypatch.setattr(gw, "window_graph", fail)
    monkeypatch.setattr(Path, "replace", locked)
    table = _build(tmp_path, [FEB], methods=["lead_lag"], rebuild=True)
    assert table["error"].tolist() == ["ahora falla"]
    assert "No se pudo apartar" in logs.text


def test_build_reuses_and_rebuilds(calls: list, tmp_path: Path) -> None:
    """Reutiliza, recalcula con `rebuild` y retoma."""
    _build(tmp_path)
    calls.clear()
    again = _build(tmp_path)
    assert calls == [] and again["reused"].all()
    assert (again["n_edges"] == 1).all() and (again["n_rows"] == 10).all()
    forced = _build(tmp_path, rebuild=True)
    assert len(calls) == 4 and not forced["reused"].any()
    calls.clear()
    # Una corrida cortada se retoma: solo lo que falta.
    (tmp_path / "pcmci-5m-mean" / "fold-2025-03-01.npz").unlink()
    resumed = _build(tmp_path)
    assert calls == [("pcmci", MAR)]
    assert resumed["reused"].tolist() == [True, False, True, True]


def _rewrite(out: Path, method: str, **changes: object) -> None:
    """Vuelve a guardar el grafo de febrero con `params` cambiados (`None` borra la clave)."""
    graph = _load(out, method)
    params = {**graph.params, **changes}
    params = {k: v for k, v in params.items() if v is not None}
    save_fold_graph(dataclasses.replace(graph, params=params), cache_dir=out)


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Grafos falsos de febrero de los dos metodos, para copiar y alterar."""
    out = tmp_path_factory.mktemp("saved")
    for method in gw.WINDOW_METHODS:
        save_fold_graph(_fake_graph(FEB, method), cache_dir=out)
    return out


def _copy(saved: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(saved, tmp_path / "copy"))


@pytest.mark.parametrize(
    ("method", "key"),
    [(m, k) for m, keys in CONFIG_KEYS.items() for k in keys],
)
def test_build_recomputes_on_any_param_change(
    calls: list, saved: Path, tmp_path: Path, method: str, key: str
) -> None:
    """Cualquier escalar distinto recalcula."""
    out = _copy(saved, tmp_path)
    old = _load(out, method).params[key]
    # `max_lag` solo admite subir: el contrato valida el retardo contra el.
    new = {"max_lag": 9, "fdr_method": "otro", "engine": "otro"}.get(key)
    if new is None:
        new = 7 if old is None else old + 1
    _rewrite(out, method, **{key: new})
    table = _build(out, [FEB], methods=[method])
    assert calls == [(method, FEB)] and not table["reused"][0]


@pytest.mark.parametrize("key", ["discarded", "alpha"])
def test_build_recomputes_when_param_is_absent(
    calls: list, saved: Path, tmp_path: Path, key: str
) -> None:
    """Un fichero sin la clave se recalcula."""
    out = _copy(saved, tmp_path)
    _rewrite(out, "lead_lag", **{key: None})
    _build(out, [FEB], methods=["lead_lag"])
    assert calls == [("lead_lag", FEB)]


def test_build_recomputes_when_current_constant_changes(
    calls: list, saved: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cambiar la configuracion recalcula."""
    out = _copy(saved, tmp_path)
    monkeypatch.setattr(gw, "CAUSAL_PC_ALPHA", 0.2)
    table = _build(out, [FEB])
    assert calls == [("pcmci", FEB)]
    assert table["reused"].tolist() == [False, True]


@pytest.mark.parametrize(
    "symbols", [["AAA", "BBB"], ["AAA", "BBB", "CCC", "NEW"], ["AAA", "BBB", "OTR"]]
)
def test_build_recomputes_when_coin_list_changes(
    calls: list,
    saved: Path,
    tmp_path: Path,
    logs: pytest.LogCaptureFixture,
    symbols: list[str],
) -> None:
    """Otra lista de monedas recalcula."""
    out = _copy(saved, tmp_path)
    _build(out, [FEB], universe=_universe({"2025-01-01": symbols}))
    assert len(calls) == 2 and "monedas de la ventana" in logs.text


def test_build_discarded_coins_count_as_listed(calls: list, saved: Path, tmp_path: Path) -> None:
    """Las descartadas cuentan como de la lista."""
    out = _copy(saved, tmp_path)
    _rewrite(out, "lead_lag", discarded=["DDD"])
    wider = _universe({"2025-01-01": ["AAA", "BBB", "CCC", "DDD"]})
    table = _build(out, [FEB], methods=["lead_lag"], universe=wider)
    assert calls == [] and table["reused"][0]


def test_build_recomputes_quarter_without_universe(
    calls: list, saved: Path, tmp_path: Path
) -> None:
    """Sin trimestre no se reutiliza."""
    out = _copy(saved, tmp_path)
    table = _build(out, [FEB], methods=["lead_lag"], universe=_universe({"2024-10-01": ["AAA"]}))
    assert not table["reused"][0]
    assert table["error"][0] != ""


@pytest.mark.parametrize("field", ["estimation_start", "estimation_end"])
def test_build_recomputes_wrong_dates(calls: list, saved: Path, tmp_path: Path, field: str) -> None:
    """Otras fechas de estimacion recalculan."""
    out = _copy(saved, tmp_path)
    graph = _load(out, "lead_lag")
    wrong = {"estimation_start": _ts("2025-01-02"), "estimation_end": _ts("2025-01-31")}[field]
    save_fold_graph(dataclasses.replace(graph, **{field: wrong}), cache_dir=out)
    _build(out, [FEB], methods=["lead_lag"])
    assert calls == [("lead_lag", FEB)]


def test_build_recomputes_other_method_and_corrupt_file(
    calls: list, saved: Path, tmp_path: Path, logs: pytest.LogCaptureFixture
) -> None:
    """Otro metodo o fichero roto."""
    out = _copy(saved, tmp_path)
    lead = out / "lead_lag-1m-mean" / "fold-2025-02-01.npz"
    causal = out / "pcmci-5m-mean" / "fold-2025-02-01.npz"
    shutil.copy(causal, lead)
    _build(out, [FEB], methods=["lead_lag"])
    assert calls == [("lead_lag", FEB)]
    calls.clear()
    causal.write_bytes(b"roto")
    table = _build(out, [FEB], methods=["pcmci"])
    assert calls == [("pcmci", FEB)] and table["error"][0] == ""
    assert "Se recalcula" in logs.text
    assert _load(out, "pcmci").n_edges == 1


def test_build_recomputes_file_of_other_method(calls: list, saved: Path, tmp_path: Path) -> None:
    """Mismos `params` pero otro `method` en el fichero: se recalcula."""
    out = _copy(saved, tmp_path)
    graph = dataclasses.replace(_load(out, "lead_lag"), method="pcmci")
    moved = save_fold_graph(graph, cache_dir=tmp_path / "x")
    shutil.copy(moved, out / "lead_lag-1m-mean" / moved.name)
    _build(out, [FEB], methods=["lead_lag"])
    assert calls == [("lead_lag", FEB)]


def test_build_passes_jobs_and_pending_tasks_to_run_bounded(
    calls: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Solo lo pendiente va a `jobs`."""
    seen: dict[str, object] = {}

    def spy(func, tasks, jobs):  # noqa: ANN001, ANN202
        pending = list(tasks)
        seen.update(func=func, jobs=jobs, pending=pending)
        return {key: func(*args) for key, args in pending}

    _build(tmp_path, [FEB])
    monkeypatch.setattr(gw, "run_bounded", spy)
    _build(tmp_path, jobs=2)
    assert seen["jobs"] == 2
    assert [key for key, _ in seen["pending"]] == [("pcmci", MAR), ("lead_lag", MAR)]
    # La tarea tiene que viajar a otro proceso.
    pickle.dumps((seen["func"], seen["pending"][0][1]))


# --- load_window_graphs ---


def _save(out: Path, *ends: str, method: str = "lead_lag", window_months: int = 1) -> None:
    for end in ends:
        graph = _fake_graph(_ts(end), method, window_months=window_months)
        save_fold_graph(graph, cache_dir=out)


def test_load_sorted_and_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Orden por fin y rango inclusivo."""
    _save(tmp_path, "2025-03-01", "2025-01-01", "2025-02-01")
    real = Path.glob
    monkeypatch.setattr(Path, "glob", lambda self, p: iter(sorted(real(self, p), reverse=True)))

    def ends(**kwargs: object) -> list[str]:
        graphs = gw.load_window_graphs("lead_lag", window_months=1, cache_dir=tmp_path, **kwargs)
        return [f"{g.estimation_end:%m}" for g in graphs]

    assert ends() == ["01", "02", "03"]
    assert ends(first_end="2025-02-01") == ["02", "03"]
    assert ends(last_end="2025-02-01") == ["01", "02"]
    assert ends(first_end=FEB, last_end=FEB) == ["02"]
    with pytest.raises(ValueError, match="no hay grafos"):
        ends(first_end="2025-04-01")


def test_load_empty_and_bad_arguments(tmp_path: Path) -> None:
    """Vacio o argumentos invalidos dan `ValueError`."""
    with pytest.raises(ValueError, match="no hay grafos"):
        gw.load_window_graphs("pcmci", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="method"):
        gw.load_window_graphs("otro", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="step_months"):
        gw.load_window_graphs("pcmci", cache_dir=tmp_path, step_months=0)
    _save(tmp_path, "2025-02-01")
    with pytest.raises(ValueError, match="first_end"):
        gw.load_window_graphs(
            "lead_lag", window_months=1, cache_dir=tmp_path, first_end="2025-02-15"
        )


def test_load_default_dir(tmp_path: Path) -> None:
    """Sin `cache_dir` lee la carpeta de su ventana."""
    _save(Path(gw.windows_dir(2)), "2025-02-01", window_months=2)
    assert len(gw.load_window_graphs("lead_lag", window_months=2)) == 1


def test_load_rejects_other_window_and_mixed_config(tmp_path: Path) -> None:
    """No se mezclan largos de ventana."""
    _save(tmp_path, "2025-02-01", "2025-03-01")
    with pytest.raises(ValueError, match="no son de 3 meses"):
        gw.load_window_graphs("lead_lag", cache_dir=tmp_path)
    graph = _fake_graph(MAR, "lead_lag")
    save_fold_graph(
        dataclasses.replace(graph, params={**graph.params, "window_months": 2}),
        cache_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="no son de 1 meses"):
        gw.load_window_graphs("lead_lag", window_months=1, cache_dir=tmp_path)


@pytest.mark.parametrize("key", [k for k in CONFIG_KEYS["lead_lag"] if k != "window_months"])
def test_load_rejects_each_mixed_param(saved: Path, tmp_path: Path, key: str) -> None:
    """No se mezclan configuraciones."""
    out = _copy(saved, tmp_path)
    graph = _fake_graph(MAR, "lead_lag")
    new = {"max_lag": 9, "fdr_method": "by", "engine": "fft"}.get(key, graph.params[key])
    if new == graph.params[key]:
        new = graph.params[key] + 1
    save_fold_graph(dataclasses.replace(graph, params={**graph.params, key: new}), cache_dir=out)
    with pytest.raises(ValueError, match="homogenea"):
        gw.load_window_graphs("lead_lag", window_months=1, cache_dir=out)


def test_load_ignores_row_counts_in_homogeneity(saved: Path, tmp_path: Path) -> None:
    """Filas y excluidas pueden variar."""
    out = _copy(saved, tmp_path)
    graph = _fake_graph(MAR, "lead_lag")
    params = {**graph.params, "n_rows": 999, "factor_excluded": ["AAA"]}
    save_fold_graph(dataclasses.replace(graph, params=params), cache_dir=out)
    assert len(gw.load_window_graphs("lead_lag", window_months=1, cache_dir=out)) == 2


def test_load_rejects_foreign_interval_in_folder(tmp_path: Path) -> None:
    """Un intervalo ajeno en la carpeta falla."""
    _save(tmp_path, "2025-02-01", "2025-03-01")
    folder = tmp_path / "lead_lag-1m-mean"
    graph = dataclasses.replace(_fake_graph(MAR, "lead_lag"), interval="5m")
    moved = save_fold_graph(graph, cache_dir=tmp_path / "x")
    shutil.copy(moved, folder / moved.name)
    with pytest.raises(ValueError, match="homogenea"):
        gw.load_window_graphs("lead_lag", window_months=1, cache_dir=tmp_path)


def test_load_warns_about_gaps(tmp_path: Path, logs: pytest.LogCaptureFixture) -> None:
    """Avisa de huecos segun `step_months`."""
    _save(tmp_path, "2025-01-01", "2025-04-01", "2025-07-01")
    gw.load_window_graphs("lead_lag", window_months=1, cache_dir=tmp_path, step_months=3)
    assert "Faltan ventanas" not in logs.text
    gw.load_window_graphs("lead_lag", window_months=1, cache_dir=tmp_path)
    assert "2025-02, 2025-03, 2025-05, 2025-06" in logs.text


def test_load_ignores_stale(tmp_path: Path) -> None:
    """Los `.stale` no se cargan."""
    _save(tmp_path, "2025-02-01", "2025-03-01")
    path = tmp_path / "lead_lag-1m-mean" / "fold-2025-03-01.npz"
    path.replace(path.with_name(f"{path.name}.stale"))
    graphs = gw.load_window_graphs("lead_lag", window_months=1, cache_dir=tmp_path)
    assert [g.estimation_end for g in graphs] == [FEB]


# --- Tabla y CLI ---


def test_write_window_table(calls: list, tmp_path: Path) -> None:
    """Nombre, columnas y fin de linea del CSV."""
    table = _build(tmp_path / "g", [FEB])
    path = gw.write_window_table(table, window_months=2, out_dir=tmp_path / "a" / "b")
    assert path == tmp_path / "a" / "b" / "graph_windows_2m.csv"
    assert b"\r\n" not in path.read_bytes()
    back = pd.read_csv(path)
    assert list(back.columns) == gw.BUILD_COLUMNS
    assert back["method"].tolist() == ["pcmci", "lead_lag"]
    assert back["density"].tolist() == pytest.approx([1 / 6] * 2)


def _fake_build(monkeypatch: pytest.MonkeyPatch, errors: list[str] | Exception) -> dict:
    seen: dict = {}

    def build(ends, **kwargs):  # noqa: ANN001, ANN003, ANN202
        seen.update(kwargs, ends=ends)
        if isinstance(errors, Exception):
            raise errors
        rows = [{"method": "pcmci", "end": "2025-02-01", "error": e} for e in errors]
        return pd.DataFrame(rows, columns=gw.BUILD_COLUMNS)

    monkeypatch.setattr(eval_cli, "build_window_graphs", build)
    return seen


def test_cli_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Valores por defecto de la CLI."""
    seen = _fake_build(monkeypatch, [""])
    assert eval_cli.main(["graph-windows", "--out-dir", str(tmp_path)]) == 0
    assert seen["ends"] == gw.window_ends("2021-07-01", "2026-01-01")
    assert seen["methods"] == ["pcmci", "lead_lag"]
    assert (seen["window_months"], seen["jobs"], seen["rebuild"]) == (3, 1, False)
    assert (tmp_path / "graph_windows_3m.csv").is_file()


def test_cli_passes_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Cada argumento llega a su funcion."""
    seen = _fake_build(monkeypatch, [""])
    argv = [
        "graph-windows",
        "--methods",
        "lead_lag",
        "--first-end",
        "2025-01-01",
        "--last-end",
        "2025-05-01",
        "--window-months",
        "2",
        "--step-months",
        "2",
        "--jobs",
        "2",
        "--rebuild",
        "--out-dir",
        str(tmp_path),
    ]
    assert eval_cli.main(argv) == 0
    assert seen["ends"] == [_ts("2025-01-01"), _ts("2025-03-01"), _ts("2025-05-01")]
    assert seen["methods"] == ["lead_lag"]
    assert (seen["window_months"], seen["jobs"], seen["rebuild"]) == (2, 2, True)
    assert (tmp_path / "graph_windows_2m.csv").is_file()


def test_cli_returns_1_when_a_window_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Una ventana fallida da 1 y deja la tabla."""
    _fake_build(monkeypatch, ["", "sin datos"])
    assert eval_cli.main(["graph-windows", "--out-dir", str(tmp_path)]) == 1
    assert (tmp_path / "graph_windows_3m.csv").is_file()


@pytest.mark.parametrize("error", [ValueError, RuntimeError, OSError, MemoryError, ConfigError])
def test_cli_returns_1_on_expected_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: type
) -> None:
    """Un error esperado da 1 sin traceback."""
    _fake_build(monkeypatch, error("x"))
    assert eval_cli.main(["graph-windows", "--out-dir", str(tmp_path)]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["--jobs", "0"],
        ["--window-months", "0"],
        ["--step-months", "0"],
        ["--window-months", "x"],
        ["--methods", "otro"],
        ["--methods"],
        ["--first-end", "2025-01-02"],
        ["--last-end", "2026-02-01"],
        ["--first-end", "2025-03-01", "--last-end", "2025-01-01"],
        ["--first-end", "ayer"],
    ],
)
def test_cli_returns_2_on_bad_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]
) -> None:
    """Argumentos invalidos dan 2 sin calcular."""
    seen = _fake_build(monkeypatch, [""])
    assert eval_cli.main(["graph-windows", "--out-dir", str(tmp_path), *argv]) == 2
    assert seen == {}
