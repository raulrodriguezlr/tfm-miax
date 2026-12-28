"""Tests del contrato B -> C: grafo de un fold, validador y fichero `.npz` (MIAX-074)."""

from __future__ import annotations

import dataclasses
import gc
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.graph import (
    GRAPH_FORMAT_VERSION,
    FoldGraph,
    build_fold_graph,
    graph_path,
    load_fold_graph,
    save_fold_graph,
    validate_fold_graph,
)
from miax.graph import contract as contract_module

DOC = Path(__file__).resolve().parents[2] / "docs" / "datos" / "contrato-b-c.md"
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
EST_START = pd.Timestamp("2024-01-01", tz="UTC")
PARAMS = {"alpha": 0.05, "max_lag": 5, "pvalue_method": "pooled", "engine": "fft"}
KEY = {"method": "lead_lag", "interval": "1m", "factor": "mean"}


def _edges(rows: list[tuple[str, str, int, float]]) -> pd.DataFrame:
    """Aristas tipo `build_edges` a partir de tuplas (source, target, lag, corr)."""
    corr = np.array([r[3] for r in rows], dtype="float64")
    return pd.DataFrame(
        {
            "source": [r[0] for r in rows],
            "target": [r[1] for r in rows],
            "lag": pd.array([r[2] for r in rows], dtype="Int64"),
            "weight": np.abs(corr),
            "corr": corr,
            "sign": pd.array(np.sign(corr).astype("int64"), dtype="Int64"),
        }
    )


def _graph(
    rows: list[tuple[str, str, int, float]] | None = None,
    symbols: tuple[str, ...] = ("C", "A", "B"),
    **kwargs: object,
) -> FoldGraph:
    """Grafo valido construido con `build_fold_graph` a partir de tuplas."""
    if rows is None:
        rows = [("A", "B", 2, 0.30), ("B", "A", 1, -0.25), ("C", "A", 3, 0.50)]
    base: dict[str, object] = {
        "test_start": TEST_START,
        "estimation_start": EST_START,
        "estimation_end": TEST_START,
        **KEY,
        "params": PARAMS,
    }
    base.update(kwargs)
    return build_fold_graph(_edges(rows), symbols, **base)  # type: ignore[arg-type]


def _manual(**changes: object) -> FoldGraph:
    """Un `FoldGraph` valido de 2 nodos con campos cambiados, sin pasar por el constructor."""
    graph = FoldGraph(
        symbols=("A", "B"),
        weight=np.array([[0.0, 0.3], [0.0, 0.0]]),
        corr=np.array([[0.0, -0.3], [0.0, 0.0]]),
        lag=np.array([[0, 2], [0, 0]], dtype="int64"),
        test_start=TEST_START,
        estimation_start=EST_START,
        estimation_end=TEST_START,
        factor="mean",
        method="lead_lag",
        interval="1m",
        params=dict(PARAMS),
    )
    return dataclasses.replace(graph, **changes)


def test_round_trip_is_exact(tmp_path: Path) -> None:
    """Guardar y cargar devuelve los mismos arrays, simbolos, tiempos y metadatos."""
    graph = _graph()
    path = save_fold_graph(graph, cache_dir=tmp_path)
    loaded = load_fold_graph(path)
    assert loaded.symbols == ("C", "A", "B")
    for name in ("weight", "corr", "lag"):
        assert np.array_equal(getattr(loaded, name), getattr(graph, name))
        assert getattr(loaded, name).dtype == getattr(graph, name).dtype
    assert loaded.test_start == graph.test_start
    assert loaded.estimation_start == graph.estimation_start
    assert loaded.estimation_end == graph.estimation_end
    assert loaded.factor == "mean"
    assert loaded.params == PARAMS
    assert (loaded.method, loaded.interval) == ("lead_lag", "1m")
    assert path == graph_path(TEST_START, **KEY, cache_dir=tmp_path)
    assert path.parent == tmp_path / "lead_lag-1m-mean"
    assert path.name == "fold-2025-01-01.npz"


def test_to_edges_reproduces_input_including_sign() -> None:
    """`to_edges` reproduce la tabla de aristas de entrada, con el signo."""
    rows = [("A", "B", 2, 0.30), ("B", "A", 1, -0.25), ("C", "A", 3, 0.50)]
    edges = _edges(rows)
    out = _graph(rows).to_edges()
    expected = edges.sort_values(["weight", "source", "target"], ascending=[False, True, True])
    pd.testing.assert_frame_equal(out, expected.reset_index(drop=True))
    assert list(out["sign"]) == [1, 1, -1]


def test_orientation_row_leads_column() -> None:
    """Una arista A -> B queda en [A, B] y no en [B, A]."""
    graph = _graph([("A", "B", 2, 0.30)])
    a, b = graph.symbols.index("A"), graph.symbols.index("B")
    assert graph.weight[a, b] == 0.30
    assert graph.weight[b, a] == 0.0
    assert graph.lag[a, b] == 2
    assert graph.lag[b, a] == 0
    assert not np.array_equal(graph.weight, graph.weight.T)
    frame = graph.lag_frame()
    assert frame.loc["A", "B"] == 2
    assert pd.isna(frame.loc["B", "A"])
    assert str(frame.dtypes.iloc[0]) == "Int64"


def test_isolated_node_empty_graph_and_single_node(tmp_path: Path) -> None:
    """Nodo aislado, grafo sin aristas y N=1 son validos y sobreviven al fichero."""
    isolated = _graph([("A", "B", 1, 0.2)], symbols=("Z", "B", "A"))
    assert isolated.n_nodes == 3 and isolated.n_edges == 1
    empty = _graph([], symbols=("B", "A"))
    assert empty.n_edges == 0 and empty.to_edges().empty
    single = _graph([], symbols=("A",))
    assert single.weight.shape == (1, 1)
    for graph in (isolated, empty, single):
        loaded = load_fold_graph(save_fold_graph(graph, cache_dir=tmp_path))
        assert np.array_equal(loaded.lag, graph.lag)
        assert loaded.symbols == graph.symbols


def test_symbols_keep_non_alphabetical_order(tmp_path: Path) -> None:
    """El orden de los simbolos se conserva tras guardar y cargar."""
    graph = _graph(symbols=("C", "A", "B"))
    assert load_fold_graph(save_fold_graph(graph, cache_dir=tmp_path)).symbols == ("C", "A", "B")


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"weight": np.zeros((3, 3))}, "weight: forma"),
        ({"weight": np.array([[0.0, np.nan], [0.0, 0.0]])}, "NaN o infinito"),
        ({"corr": np.array([[0.0, np.inf], [0.0, 0.0]])}, "NaN o infinito"),
        ({"weight": np.array([[0.5, 0.3], [0.0, 0.0]])}, "diagonal"),
        ({"weight": np.array([[0.0, 0.2], [0.0, 0.0]])}, "weight != |corr|"),
        ({"lag": np.zeros((2, 2), dtype="int64")}, "sin retardo"),
        ({"lag": np.array([[0, 2], [1, 0]], dtype="int64")}, "pero sin arista"),
        ({"lag": np.array([[0, 9], [0, 0]], dtype="int64")}, "max_lag"),
        ({"lag": np.array([[0, 2], [0, 0]], dtype="int32")}, "dtype"),
        ({"symbols": ("A", "A")}, "duplicados"),
        ({"symbols": ()}, "vacio"),
        ({"estimation_start": TEST_START}, "estimation_start debe ser anterior"),
        ({"test_start": pd.Timestamp("2025-01-01")}, "zona UTC"),
        ({"factor": ""}, "factor"),
        ({"factor": "../mean"}, "factor"),
        ({"factor": "BTCUSDT"}, "factor"),
        ({"method": "granger"}, "method"),
        ({"method": ""}, "method"),
        ({"interval": "1M"}, "interval"),
        ({"interval": "30s"}, "interval"),
        ({"interval": "90s"}, "interval"),
        ({"interval": "0m"}, "interval"),
        ({"interval": "5m\n"}, "interval"),
        ({"interval": 5}, "interval"),
        ({"interval": "60s"}, "interval"),
        ({"interval": "01m"}, "interval"),
        ({"interval": "60m"}, "interval"),
        ({"interval": "xyz"}, "interval"),
        ({"interval": "9" * 30 + "m"}, "interval"),
        ({"symbols": ("A", 1)}, "solo textos"),
        ({"params": {"max_lag": "5"}}, "debe ser numerico"),
    ],
)
def test_each_guarantee_is_enforced(changes: dict[str, object], fragment: str) -> None:
    """Cada garantia del validador salta con un caso que la rompe."""
    with pytest.raises(ValueError, match="contrato B -> C") as info:
        validate_fold_graph(_manual(**changes))
    assert fragment in str(info.value)


def test_message_collects_all_violations() -> None:
    """El mensaje del validador junta todas las violaciones."""
    bad = _manual(
        weight=np.array([[0.0, 0.2], [0.0, 0.0]]),
        lag=np.array([[0, 9], [0, 0]], dtype="int64"),
        estimation_end=TEST_START + pd.Timedelta(days=1),
    )
    with pytest.raises(ValueError) as info:
        validate_fold_graph(bad)
    message = str(info.value)
    assert "weight != |corr|" in message and "max_lag" in message and "fuga" in message


def test_antileak_boundary() -> None:
    """estimation_end == test_start es valido; con un milisegundo mas es fuga."""
    validate_fold_graph(_manual(estimation_end=TEST_START))
    leaking = _manual(estimation_end=TEST_START + pd.Timedelta(milliseconds=1))
    with pytest.raises(ValueError, match="fuga"):
        validate_fold_graph(leaking)
    with pytest.raises(ValueError, match="fuga"):
        _graph(estimation_end=TEST_START + pd.Timedelta(milliseconds=1))
    with pytest.raises(ValueError, match="fuga"):
        save_fold_graph(leaking)


def test_build_rejects_zero_weight_edge() -> None:
    """Una arista con peso 0 se pierde en la matriz y el contrato la rechaza."""
    with pytest.raises(ValueError, match="contrato B -> C"):
        _graph([("A", "B", 1, 0.0)])


def test_load_rejects_other_version(tmp_path: Path) -> None:
    """Una version de formato distinta da ValueError."""
    path = save_fold_graph(_graph(), cache_dir=tmp_path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    meta = json.loads(str(arrays["meta"]))
    meta["format_version"] = GRAPH_FORMAT_VERSION + 1
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="version de formato"):
        load_fold_graph(path)


def test_load_rejects_corrupt_and_missing_meta(tmp_path: Path) -> None:
    """Ficheros truncados, corruptos, ausentes o sin meta dan ValueError."""
    path = save_fold_graph(_graph(), cache_dir=tmp_path)
    truncated = tmp_path / "trunc.npz"
    truncated.write_bytes(path.read_bytes()[:40])
    with pytest.raises(ValueError):
        load_fold_graph(truncated)
    garbage = tmp_path / "garbage.npz"
    garbage.write_bytes(b"no soy un zip")
    with pytest.raises(ValueError):
        load_fold_graph(garbage)
    with pytest.raises(ValueError, match="no existe"):
        load_fold_graph(tmp_path / "nada.npz")
    no_meta = tmp_path / "nometa.npz"
    np.savez_compressed(no_meta, weight=np.zeros((1, 1)), corr=np.zeros((1, 1)))
    with pytest.raises(ValueError, match="faltan los arrays"):
        load_fold_graph(no_meta)


def test_load_rejects_missing_meta_key(tmp_path: Path) -> None:
    """Una clave ausente en meta da ValueError."""
    path = save_fold_graph(_graph(), cache_dir=tmp_path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    meta = json.loads(str(arrays["meta"]))
    del meta["factor"]
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="faltan claves"):
        load_fold_graph(path)


def test_file_has_no_pickle(tmp_path: Path) -> None:
    """El fichero carga con allow_pickle=False y uno con objetos se rechaza."""
    path = save_fold_graph(_graph(), cache_dir=tmp_path)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"weight", "corr", "lag", "meta"}
        assert all(data[key].dtype != object for key in data.files)
    # Mismos nombres que un fichero valido: solo puede fallar por el array de objetos (pickle).
    pickled = tmp_path / "pickled.npz"
    np.savez_compressed(
        pickled,
        weight=np.full((2, 2), None, dtype=object),
        corr=np.zeros((2, 2)),
        lag=np.zeros((2, 2), dtype="int64"),
        meta=np.array("{}"),
    )
    with pytest.raises(ValueError, match="allow_pickle=False"):
        load_fold_graph(pickled)


def test_load_calls_numpy_without_pickle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`load_fold_graph` llama a `np.load` con allow_pickle=False."""
    path = save_fold_graph(_graph(), cache_dir=tmp_path)
    seen: list[object] = []
    real_load = np.load

    def spy(*args: object, **kwargs: object) -> object:
        seen.append(kwargs.get("allow_pickle"))
        return real_load(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(contract_module.np, "load", spy)
    load_fold_graph(path)
    assert seen == [False]


def _rewrite(path: Path, *, meta_changes: dict[str, object], **arrays: np.ndarray) -> None:
    """Reescribe a mano un `.npz` guardado cambiando campos de meta y/o arrays."""
    with np.load(path, allow_pickle=False) as data:
        content = {key: data[key] for key in data.files}
    meta = json.loads(str(content["meta"]))
    meta.update(meta_changes)
    content["meta"] = np.array(json.dumps(meta))
    content.update(arrays)
    np.savez_compressed(path, **content)


def test_load_validates_contract(tmp_path: Path) -> None:
    """Un fichero valido en forma pero con fuga o pesos incoherentes no se carga."""
    leak = save_fold_graph(_graph(), cache_dir=tmp_path / "leak")
    late = (TEST_START + pd.Timedelta(days=1)).isoformat()
    _rewrite(leak, meta_changes={"estimation_end": late})
    with pytest.raises(ValueError, match="fuga"):
        load_fold_graph(leak)

    broken = save_fold_graph(_graph(), cache_dir=tmp_path / "broken")
    with np.load(broken, allow_pickle=False) as data:
        weight, lag = data["weight"].copy(), data["lag"].copy()
    row, col = np.nonzero(weight)[0][0], np.nonzero(weight)[1][0]
    weight[row, col] += 0.1
    lag[row, col] = 0
    _rewrite(broken, meta_changes={}, weight=weight, lag=lag)
    with pytest.raises(ValueError, match="contrato B -> C") as info:
        load_fold_graph(broken)
    assert "weight != |corr|" in str(info.value)


def test_arrays_are_read_only(tmp_path: Path) -> None:
    """Los arrays de un grafo construido o cargado son de solo lectura."""
    built = _graph()
    loaded = load_fold_graph(save_fold_graph(built, cache_dir=tmp_path))
    for graph in (built, loaded):
        for name in ("weight", "corr", "lag"):
            array = getattr(graph, name)
            assert not array.flags.writeable
            with pytest.raises(ValueError):
                array[0, 0] = 1


def test_write_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Si la escritura falla no queda un .npz a medias ni se pisa el anterior."""
    graph = _graph()
    path = save_fold_graph(graph, cache_dir=tmp_path)
    before = path.read_bytes()

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("fallo a mitad")

    monkeypatch.setattr(contract_module.os, "replace", boom)
    other = _graph([("A", "B", 1, 0.9)])
    with pytest.raises(RuntimeError):
        save_fold_graph(other, cache_dir=tmp_path)
    assert path.read_bytes() == before
    assert list(tmp_path.rglob("*.tmp")) == []
    monkeypatch.undo()

    def partial(handle: object, **arrays: object) -> None:
        handle.write(b"PK-a-medias")  # type: ignore[attr-defined]
        raise RuntimeError("fallo escribiendo")

    fresh = tmp_path / "fresh"
    monkeypatch.setattr(contract_module.np, "savez_compressed", partial)
    with pytest.raises(RuntimeError):
        save_fold_graph(graph, cache_dir=fresh)
    assert [item for item in fresh.rglob("*") if item.is_file()] == []


def test_doc_matches_code() -> None:
    """Las claves de meta y los nombres del formato estan documentados."""
    text = DOC.read_text(encoding="utf-8")
    for key in contract_module.META_KEYS:
        assert f"`{key}`" in text, f"meta.{key} no esta documentado"
    for name in ("weight", "corr", "lag", "meta"):
        assert f"`{name}`" in text
    assert f"`GRAPH_FORMAT_VERSION = {GRAPH_FORMAT_VERSION}`" in text
    assert contract_module.GRAPH_DIR in text
    assert contract_module.CONVENTION in text
    written = json.loads(str(_saved_meta()))
    assert tuple(written) == contract_module.META_KEYS


def _saved_meta() -> np.ndarray:
    """Array `meta` de un grafo recien guardado en una carpeta temporal."""
    with tempfile.TemporaryDirectory() as tmp:
        path = save_fold_graph(_graph(), cache_dir=tmp)
        with np.load(path, allow_pickle=False) as data:
            return data["meta"]


def test_methods_of_same_fold_coexist(tmp_path: Path) -> None:
    """Dos grafos del mismo fold van a ficheros distintos y se distinguen al cargar."""
    corr_path = save_fold_graph(_graph(), cache_dir=tmp_path)
    pcmci_path = save_fold_graph(_graph(method="pcmci", interval="5m"), cache_dir=tmp_path)
    assert corr_path != pcmci_path
    assert corr_path.name == pcmci_path.name == "fold-2025-01-01.npz"
    first, second = load_fold_graph(corr_path), load_fold_graph(pcmci_path)
    assert (first.method, first.interval) == ("lead_lag", "1m")
    assert (second.method, second.interval) == ("pcmci", "5m")


@pytest.mark.parametrize("missing", ["method", "interval"])
def test_method_and_interval_are_mandatory(missing: str) -> None:
    """Sin `method` o sin `interval` no se construye el grafo."""
    kwargs: dict[str, object] = {
        "test_start": TEST_START,
        "estimation_start": EST_START,
        "estimation_end": TEST_START,
        **KEY,
    }
    del kwargs[missing]
    with pytest.raises(TypeError, match=missing):
        build_fold_graph(_edges([("A", "B", 1, 0.2)]), ("A", "B"), **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(("interval", "minutes"), [("1m", 1), ("5m", 5), ("15m", 15), ("1h", 60)])
def test_lag_minutes(interval: str, minutes: int) -> None:
    """`lag_minutes` es el retardo por los minutos del intervalo, en int64."""
    graph = _graph(interval=interval)
    assert graph.lag_minutes.dtype == np.int64
    assert np.array_equal(graph.lag_minutes, graph.lag * minutes)


def test_load_rejects_version_1(tmp_path: Path) -> None:
    """Un fichero de la version 1 se rechaza."""
    path = save_fold_graph(_graph(), cache_dir=tmp_path)
    _rewrite(path, meta_changes={"format_version": 1})
    with pytest.raises(ValueError, match="version de formato distinta de 2"):
        load_fold_graph(path)


def test_no_warning_when_rerun_is_identical(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Reejecutar igual no avisa, aunque los `params` lleven tuplas, numpy u otro orden."""
    params = {**PARAMS, "alpha": np.float64(0.05), "max_lag": np.int64(5), "grid": (1, 2)}
    with caplog.at_level(logging.WARNING):
        save_fold_graph(_graph(params=params), cache_dir=tmp_path)
        save_fold_graph(_graph(params=dict(reversed(params.items()))), cache_dir=tmp_path)
    assert "se sustituye" not in caplog.text


@pytest.mark.parametrize(
    ("field", "changes"),
    [
        ("symbols", {"symbols": ("A", "B", "C")}),
        ("estimation_start", {"estimation_start": EST_START + pd.Timedelta(days=1)}),
        ("estimation_end", {"estimation_end": TEST_START - pd.Timedelta(days=1)}),
        ("params", {"params": {**PARAMS, "alpha": 0.01}}),
    ],
)
def test_warns_which_field_changes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, field: str, changes: dict[str, object]
) -> None:
    """Al sustituir un grafo distinto se avisa con el nombre del campo que cambia."""
    save_fold_graph(_graph(), cache_dir=tmp_path)
    with caplog.at_level(logging.WARNING):
        save_fold_graph(_graph(**changes), cache_dir=tmp_path)
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert [message.split("cambian: ")[1] for message in warned] == [field]


# Posicion de cada campo en la cabecera local y en la del directorio central del zip.
@pytest.mark.parametrize(
    ("local", "central", "value"),
    [(8, 10, 99), (6, 8, 1)],
    ids=["compresion_desconocida", "flag_de_cifrado"],
)
def test_damaged_zip_header_is_rejected_and_replaceable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, local: int, central: int, value: int
) -> None:
    """Un zip con compresion o cifrado falsos da ValueError y se puede sustituir."""
    path = save_fold_graph(_graph(), cache_dir=tmp_path)
    content = bytearray(path.read_bytes())
    for offset in (local, content.index(b"PK\x01\x02") + central):
        content[offset] = value
    path.write_bytes(bytes(content))
    with pytest.raises(ValueError, match="corrupto"):
        load_fold_graph(path)
    with caplog.at_level(logging.WARNING):
        save_fold_graph(_graph(), cache_dir=tmp_path)
    assert "ilegible" in caplog.text
    assert load_fold_graph(path).n_edges == 3


def test_unreadable_file_is_replaced_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Un fichero ilegible en la ruta se sustituye y se avisa."""
    path = graph_path(TEST_START, **KEY, cache_dir=tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"no soy un zip")
    with caplog.at_level(logging.WARNING):
        assert save_fold_graph(_graph(), cache_dir=tmp_path) == path
    assert "ilegible" in caplog.text
    assert load_fold_graph(path).n_edges == 3


@pytest.mark.parametrize("name", ["method", "interval", "factor"])
@pytest.mark.parametrize("value", ["../x", "a/b", "a\\b", "..", ""])
def test_graph_path_rejects_unsafe_names(name: str, value: str) -> None:
    """Ninguna parte del nombre de carpeta puede salirse de `cache_dir`."""
    with pytest.raises(ValueError, match=name):
        graph_path(TEST_START, **{**KEY, name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [("interval", v) for v in ("60s", "01m", "60m", "xyz", "9" * 30 + "m")]
    + [("method", "granger")],
)
def test_graph_path_uses_validator_rules(name: str, value: str) -> None:
    """`graph_path` rechaza lo mismo que el validador."""
    with pytest.raises(ValueError, match=name):
        graph_path(TEST_START, **{**KEY, name: value})


@pytest.mark.filterwarnings("error::ResourceWarning")
@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_corrupt_file_is_not_left_open(tmp_path: Path) -> None:
    """Tras fallar la carga, el fichero corrupto se puede borrar."""
    path = save_fold_graph(_graph(), cache_dir=tmp_path)
    for content in (path.read_bytes()[:40], b"no soy un zip"):
        path.write_bytes(content)
        with pytest.raises(ValueError):
            load_fold_graph(path)
        gc.collect()
        path.unlink()
