"""Grafos con subconjuntos de semanas (MIAX-096): datos sinteticos, sin red ni cache real."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.beta_study as bs
import miax.eval.graph_windows as gw
import miax.eval.split_graphs as sg
from miax.eval.beta_study import FactorFitError, FoldData
from miax.graph import fold_graph as fg
from miax.graph.contract import FoldGraph, save_fold_graph, validate_fold_graph

SEED = 96
COINS = [f"C{i}" for i in range(6)]
METHODS = ["pcmci", "lead_lag"]


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


START, END = _ts("2022-01-01"), _ts("2022-02-01")


def _returns(freq: str, seed: int = SEED) -> pd.DataFrame:
    """Retornos con factor comun y C0 adelantando una barra a C1."""
    index = pd.date_range(START, END, freq=freq, inclusive="left")
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((len(index), 1)) + rng.standard_normal((len(index), len(COINS)))
    x[1:, 1] += 0.4 * x[:-1, 0]
    return pd.DataFrame(x * 1e-3, index=index, columns=COINS)


R1, R5 = _returns("1min"), _returns("5min")
WEEKS = sg.week_blocks(START, END)
SPLIT = [WEEKS[0], WEEKS[2]]


def _inside(index: pd.DatetimeIndex) -> np.ndarray:
    """Filas de `SPLIT` escritas a mano, sin usar el codigo que se prueba."""
    first = (index >= _ts("2022-01-01")) & (index <= _ts("2022-01-08"))
    third = (index > _ts("2022-01-15")) & (index <= _ts("2022-01-22"))
    return np.asarray(first | third)


def _fold(returns: pd.DataFrame = R1, symbols: list[str] | None = None) -> FoldData:
    kept = list(returns.columns)
    return FoldData(
        "2022-02-01",
        symbols or kept,
        kept,
        pd.Series(1.0, index=kept),
        returns,
        returns.iloc[0:0],
        START,
        END,
        END,
        (),
    )


def _universe(symbols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period_start": [START] * len(symbols),
            "period_end": [_ts("2022-04-01")] * len(symbols),
            "symbol": symbols,
            "first_candle": ["2020-01-01"] * len(symbols),
        }
    )


UNIVERSE = _universe(COINS)


@pytest.fixture
def logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Los loggers de miax no propagan: se les cuelga el handler de caplog."""
    names = ("miax.eval.split_graphs", "miax.eval.graph_windows")
    for name in names:
        logging.getLogger(name).addHandler(caplog.handler)
    yield caplog
    for name in names:
        logging.getLogger(name).removeHandler(caplog.handler)


def _same_graph(a: FoldGraph, b: FoldGraph) -> None:
    assert a.symbols == b.symbols
    for name in ("weight", "corr", "lag"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


# --- week_blocks y block_rows ---


def test_week_blocks_only_whole_weeks() -> None:
    """Bloques de 7 dias seguidos; lo que sobra no entra."""
    assert [b[0] for b in WEEKS] == [_ts(f"2022-01-{d:02d}") for d in (1, 8, 15, 22)]
    assert all(end - start == pd.Timedelta(days=7) for start, end in WEEKS)
    assert WEEKS[-1][1] == _ts("2022-01-29")
    assert sg.week_blocks(START, _ts("2022-01-07")) == []
    assert sg.week_blocks(START, START) == []


@pytest.mark.parametrize(("returns", "per_week"), [(R1, 10080), (R5, 2016)])
def test_block_rows_boundaries_no_repeat_no_loss(returns: pd.DataFrame, per_week: int) -> None:
    """Filas `(start, end]`, con la primera de la serie; contiguos sin repetir ni perder."""
    masks = [sg.block_rows(returns.index, *block) for block in WEEKS]
    assert [int(m.sum()) for m in masks] == [per_week + 1, per_week, per_week, per_week]
    total = sum(m.astype(int) for m in masks)
    assert total.max() == 1
    np.testing.assert_array_equal(total == 1, returns.index <= WEEKS[-1][1])
    second = returns.index[masks[1]]
    step = returns.index[1] - returns.index[0]
    assert second[0] == WEEKS[1][0] + step and second[-1] == WEEKS[1][1]


def test_block_rows_outside_data_and_empty_index() -> None:
    """Un bloque mas alla de los datos o un indice vacio no dan filas."""
    assert not sg.block_rows(R5.index, _ts("2023-01-01"), _ts("2023-01-08")).any()
    assert sg.block_rows(R5.index[:0], *WEEKS[0]).size == 0


# --- subset_returns ---


def test_subset_returns_order_gap_and_regular_index() -> None:
    """Filas en orden, hueco entre tramos separados e indice regular."""
    out = sg.subset_returns(R5, [WEEKS[2], WEEKS[0]], gap_rows=12)
    first = R5.to_numpy()[sg.block_rows(R5.index, *WEEKS[0])]
    third = R5.to_numpy()[sg.block_rows(R5.index, *WEEKS[2])]
    assert len(out) == len(first) + 12 + len(third)
    np.testing.assert_array_equal(out.to_numpy()[: len(first)], first)
    assert out.iloc[len(first) : len(first) + 12].isna().all(axis=None)
    np.testing.assert_array_equal(out.to_numpy()[len(first) + 12 :], third)
    assert out.index[0] == R5.index[0] and list(out.columns) == COINS
    assert (np.diff(out.index.as_unit("ns").asi8) == pd.Timedelta(minutes=5).value).all()


def test_subset_returns_contiguous_blocks_have_no_gap() -> None:
    """Dos semanas seguidas forman un tramo sin filas `NaN`."""
    out = sg.subset_returns(R5, [WEEKS[1], WEEKS[2]], gap_rows=12)
    assert len(out) == 2 * 2016 and out.notna().all(axis=None)


@pytest.mark.parametrize(
    ("blocks", "gap_rows"),
    [([], 1), (SPLIT, -1), ([WEEKS[0], WEEKS[0]], 1)],
)
def test_subset_returns_rejects(blocks: list, gap_rows: int) -> None:
    """Sin bloques, hueco negativo o solape dan `ValueError`."""
    with pytest.raises(ValueError):
        sg.subset_returns(R5, blocks, gap_rows=gap_rows)


def test_subset_returns_window_longer_than_data() -> None:
    """Semanas sin datos dan una serie vacia; las parciales, solo lo que hay."""
    empty = sg.subset_returns(R5, [(_ts("2023-01-01"), _ts("2023-01-08"))], gap_rows=3)
    assert empty.shape == (0, len(COINS))
    short = R5.iloc[:100]
    assert len(sg.subset_returns(short, [WEEKS[0]], gap_rows=3)) == 100


@pytest.mark.parametrize(
    ("method", "vol_window", "max_lag"),
    [("pcmci", fg.CAUSAL_VOL_WINDOW, fg.CAUSAL_TAU_MAX), ("lead_lag", 60, 5)],
)
def test_no_lag_crosses_the_gap(method: str, vol_window: int, max_lag: int) -> None:
    """Antifuga: ningun par a distancia de un retardo une dos tramos separados."""
    gap = sg._gap_rows(method)
    assert gap >= max_lag and gap >= vol_window
    returns = R1 if method == "lead_lag" else R5
    out = sg.subset_returns(returns, SPLIT, gap_rows=gap)
    finite = np.isfinite(out.to_numpy()[:, 0])
    n_first = int(sg.block_rows(returns.index, *SPLIT[0]).sum())
    segment = np.where(np.arange(len(out)) < n_first, 1, 2) * finite
    for lag in range(1, max_lag + 1):
        a, b = segment[:-lag], segment[lag:]
        assert not ((a == 1) & (b == 2)).any()


@pytest.mark.parametrize("returns", [R1, R5])
def test_rows_outside_blocks_do_not_change_subset(returns: pd.DataFrame) -> None:
    """Antifuga: alterar filas de fuera de los bloques no cambia el subconjunto."""
    changed = returns.copy()
    changed.loc[~_inside(returns.index)] = 99.0
    pd.testing.assert_frame_equal(
        sg.subset_returns(changed, SPLIT, gap_rows=12),
        sg.subset_returns(returns, SPLIT, gap_rows=12),
    )


# --- subset_graph ---


def _outside_changed(returns: pd.DataFrame) -> pd.DataFrame:
    inside = _inside(returns.index)
    changed = returns.copy()
    noise = np.random.default_rng(1).standard_normal((int((~inside).sum()), returns.shape[1]))
    changed.loc[~inside] = noise
    return changed


@pytest.fixture(scope="module")
def split_graphs() -> dict[str, FoldGraph]:
    """Un grafo por metodo con dos semanas no contiguas y la configuracion real."""
    return {m: sg.subset_graph(_fold(), m, SPLIT, returns_5m=R5) for m in METHODS}


@pytest.mark.parametrize("method", METHODS)
def test_subset_graph_contract_and_params(split_graphs: dict, method: str) -> None:
    """Contrato, fechas, parametros del montaje y enlace inyectado."""
    graph = split_graphs[method]
    validate_fold_graph(graph)
    assert graph.symbols == tuple(COINS)
    assert graph.lag[0, 1] > 0 and graph.corr[0, 1] > 0.1
    assert (graph.estimation_start, graph.estimation_end, graph.test_start) == (START, END, END)
    assert graph.params["blocks"] == ["2022-01-01", "2022-01-15"]
    assert graph.params["gap_rows"] == {"pcmci": 12, "lead_lag": 60}[method]
    assert graph.params["window_months"] == 1
    assert graph.params["discarded"] == []
    per_week = {"pcmci": 2016, "lead_lag": 10080}[method]
    assert graph.params["n_rows"] == 2 * per_week + 1 + graph.params["gap_rows"]


@pytest.mark.parametrize("method", METHODS)
def test_subset_graph_ignores_rows_outside_blocks(split_graphs: dict, method: str) -> None:
    """Antifuga: alterar filas de fuera no cambia el grafo (y es determinista)."""
    again = sg.subset_graph(
        _fold(_outside_changed(R1)), method, SPLIT, returns_5m=_outside_changed(R5)
    )
    _same_graph(again, split_graphs[method])
    assert dict(again.params) == dict(split_graphs[method].params)


def test_subset_graph_changes_when_inside_rows_change(split_graphs: dict) -> None:
    """Control de la antifuga: alterar filas de dentro si cambia el grafo."""
    other = sg.subset_graph(_fold(), "pcmci", SPLIT, returns_5m=_returns("5min", seed=1))
    assert not np.array_equal(other.corr, split_graphs["pcmci"].corr)


def test_full_block_equals_causal_fold_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un bloque que cubre la ventana da el grafo de `causal_fold_graph`."""
    monkeypatch.setattr(bs, "horizon_returns_from_cache", lambda *a, **k: R5)
    reference = fg.causal_fold_graph(_fold())
    graph = sg.subset_graph(_fold(), "pcmci", [(START, END)], returns_5m=R5)
    assert reference.n_edges >= 1
    _same_graph(graph, reference)
    extra = {"blocks", "gap_rows", "window_months", "max_tick_bps"}
    extra |= {"window_min_valid_share", "discarded"}
    assert {k: v for k, v in graph.params.items() if k not in extra} == dict(reference.params)


def test_full_block_equals_lead_lag_window_graph() -> None:
    """Un bloque que cubre la ventana da el grafo de correlacion del pipeline."""
    reference = gw.lead_lag_window_graph(_fold())
    graph = sg.subset_graph(_fold(), "lead_lag", [(START, END)])
    assert reference.n_edges >= 1
    _same_graph(graph, reference)
    assert graph.params["n_edges_raw"] == reference.params["n_edges_raw"]
    assert graph.params["n_rows"] == reference.params["n_rows"] == len(R1)


def test_subset_graph_reads_5m_returns_when_not_given(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin `returns_5m` se leen las filas de la ventana y de ninguna otra."""
    seen: list[tuple] = []

    def fake(symbols, interval, start_ms, end_ms, *, base_dir):  # noqa: ANN001, ANN202
        seen.append((list(symbols), interval, start_ms, end_ms))
        return R5

    monkeypatch.setattr(sg, "horizon_returns_from_cache", fake)
    sg.subset_graph(_fold(), "pcmci", SPLIT)
    assert seen == [(COINS, "5m", START.value // 10**6, END.value // 10**6)]


def test_subset_graph_bad_method_and_no_data() -> None:
    """Metodo desconocido o semanas sin datos dan `ValueError`."""
    with pytest.raises(ValueError, match="method"):
        sg.subset_graph(_fold(), "pearson", SPLIT)
    with pytest.raises(FactorFitError):
        sg.subset_graph(_fold(), "pcmci", SPLIT, returns_5m=R5 * np.nan)


def test_coin_without_data_is_isolated_and_warned(logs: pytest.LogCaptureFixture) -> None:
    """Una moneda sin datos en las semanas queda aislada, con aviso y en `dropped`."""
    returns = R5.copy()
    returns["C5"] = np.nan
    graph = sg.subset_graph(_fold(symbols=[*COINS, "ZZZ"]), "pcmci", SPLIT, returns_5m=returns)
    assert graph.params["dropped"] == ["C5"]
    assert graph.params["discarded"] == ["ZZZ"]
    assert not graph.lag[5].any() and not graph.lag[:, 5].any()
    assert "nodos aislados: C5" in logs.text


# --- carga y reutilizacion ---


@pytest.fixture
def saved(split_graphs: dict, tmp_path: Path) -> Path:
    """Los dos grafos guardados en `tmp_path`."""
    for graph in split_graphs.values():
        save_fold_graph(graph, cache_dir=sg._cache_dir(tmp_path, "g", "n"))
    return tmp_path


def _load(root: Path, method: str, **changes: object) -> FoldGraph:
    arguments: dict = {
        "blocks": SPLIT,
        "window_months": 1,
        "universe": UNIVERSE,
        "root": root,
        **changes,
    }
    return sg.load_split_graph("g", "n", END, method, **arguments)


@pytest.mark.parametrize("method", METHODS)
def test_load_accepts_same_request(saved: Path, split_graphs: dict, method: str) -> None:
    """Lo pedido igual se carga, tambien con los bloques en otro orden."""
    _same_graph(_load(saved, method, blocks=SPLIT[::-1]), split_graphs[method])
    assert sg.split_graph_path("g", "n", END, method, root=saved).is_file()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "changes",
    [
        {"blocks": [WEEKS[0], WEEKS[1]]},
        {"blocks": [WEEKS[0]]},
        {"window_months": 2},
        {"universe": _universe([*COINS, "NEW"])},
        {"universe": _universe(COINS[:-1])},
        {"universe": _universe([*COINS[:-1], "OTR"])},
    ],
    ids=["bloques", "menos-bloques", "ventana", "universo-mayor", "universo-menor", "monedas"],
)
def test_load_rejects_other_request(saved: Path, method: str, changes: dict) -> None:
    """Bloques, ventana o universo distintos dan `ValueError`."""
    with pytest.raises(ValueError, match="volver a estimarlo"):
        _load(saved, method, **changes)


@pytest.mark.parametrize("method", METHODS)
def test_load_rejects_other_gap(saved: Path, monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    """Otro hueco da `ValueError`."""
    monkeypatch.setattr(sg, "_gap_rows", lambda m: 1)
    with pytest.raises(ValueError, match="volver a estimarlo"):
        _load(saved, method)


@pytest.mark.parametrize(
    ("method", "name", "value"),
    [("pcmci", "CAUSAL_PC_ALPHA", 0.2), ("lead_lag", "DEFAULT_VOL_WINDOW", 30)],
)
def test_load_rejects_other_config(
    saved: Path, monkeypatch: pytest.MonkeyPatch, method: str, name: str, value: float
) -> None:
    """Otra configuracion del estimador da `ValueError`."""
    monkeypatch.setattr(gw, name, value)
    with pytest.raises(ValueError, match="volver a estimarlo"):
        _load(saved, method)


def test_load_missing_file(tmp_path: Path) -> None:
    """Sin fichero da `ValueError`."""
    with pytest.raises(ValueError, match="falta el grafo"):
        _load(tmp_path, "pcmci")


# --- build_split_graphs ---


@pytest.fixture
def fake_data(monkeypatch: pytest.MonkeyPatch) -> list[pd.Timestamp]:
    """Ventana y retornos sinteticos; anota cada montaje de ventana."""
    mounted: list[pd.Timestamp] = []

    def fold(end, *, window_months, universe, base_dir):  # noqa: ANN001, ANN202
        mounted.append(end)
        return _fold()

    monkeypatch.setattr(sg, "window_fold", fold)
    monkeypatch.setattr(sg, "_read_returns_5m", lambda f, base_dir: R5)
    return mounted


NAMED = {"a": SPLIT, "b": [WEEKS[1], WEEKS[3]]}


def _build(root: Path, named: dict | None = None, **kwargs: object) -> pd.DataFrame:
    kwargs.setdefault("jobs", 1)
    kwargs.setdefault("methods", ["pcmci"])
    return sg.build_split_graphs(
        "g",
        {END: 1},
        {END: NAMED if named is None else named},
        universe=UNIVERSE,
        root=root,
        **kwargs,  # type: ignore[arg-type]
    )


def test_build_saves_reuses_and_rebuilds(fake_data: list, tmp_path: Path) -> None:
    """Estima una vez, reutiliza lo igual y reestima con `rebuild` o bloques nuevos."""
    first = _build(tmp_path)
    assert list(first.columns) == sg.STATUS_COLUMNS
    assert first["name"].tolist() == ["a", "b"] and not first["reused"].any()
    assert (first["error"] == "").all() and len(fake_data) == 1
    again = _build(tmp_path)
    assert again["reused"].all() and len(fake_data) == 1
    assert again["n_rows"].tolist() == first["n_rows"].tolist()
    assert not _build(tmp_path, rebuild=True)["reused"].any() and len(fake_data) == 2
    moved = _build(tmp_path, {"a": [WEEKS[0], WEEKS[3]], "b": NAMED["b"]})
    assert dict(zip(moved["name"], moved["reused"], strict=True)) == {"a": False, "b": True}


def test_build_one_failure_does_not_stop_the_rest(
    fake_data: list,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    logs: pytest.LogCaptureFixture,
) -> None:
    """El grafo fallido se anota, avisa y aparta el fichero anterior."""
    _build(tmp_path)
    good = sg.subset_graph

    def flaky(fold, method, blocks, **kwargs):  # noqa: ANN001, ANN003, ANN202
        if list(blocks) == SPLIT:
            raise MemoryError
        return good(fold, method, blocks, **kwargs)

    monkeypatch.setattr(sg, "subset_graph", flaky)
    table = _build(tmp_path, rebuild=True)
    assert table["error"].tolist() == ["MemoryError", ""]
    path = sg.split_graph_path("g", "a", END, "pcmci", root=tmp_path)
    assert not path.is_file() and path.with_name(f"{path.name}.stale").is_file()
    assert "sin estimar: MemoryError" in logs.text


def test_build_window_failure_marks_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Si la ventana no se monta, todos sus grafos quedan con el error."""

    def fail(*args: object, **kwargs: object) -> None:
        raise gw.WindowSkipped("sin datos")

    monkeypatch.setattr(sg, "window_fold", fail)
    table = _build(tmp_path)
    assert table["error"].tolist() == ["sin datos", "sin datos"]
    assert list(tmp_path.rglob("*.npz")) == []


def test_build_chunks_first_of_each_method_first(
    fake_data: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """El primer trozo de cada metodo va antes que el segundo de cualquiera."""
    seen: list[tuple[str, list[str]]] = []

    def chunk(group, method, end, months, wanted, *rest):  # noqa: ANN001, ANN002, ANN202
        seen.append((method, list(wanted)))
        return [sg._status(method, end, name, n_rows=1) for name in wanted]

    monkeypatch.setattr(sg, "_estimate_chunk", chunk)
    _build(tmp_path, methods=["pcmci", "lead_lag", "pcmci"], chunk_size=1)
    assert seen == [("lead_lag", ["a"]), ("pcmci", ["a"]), ("lead_lag", ["b"]), ("pcmci", ["b"])]


@pytest.mark.parametrize(
    "kwargs",
    [{"jobs": 0}, {"chunk_size": 0}, {"methods": []}, {"methods": ["otro"]}],
)
def test_build_bad_arguments(fake_data: list, tmp_path: Path, kwargs: dict) -> None:
    """Argumentos invalidos fallan antes de montar nada."""
    with pytest.raises(ValueError):
        _build(tmp_path, **kwargs)
    assert fake_data == []
