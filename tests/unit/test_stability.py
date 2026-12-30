"""Parecido entre grafos de lead-lag (MIAX-092): valores calculados a mano."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest

from miax.graph.contract import FoldGraph, validate_fold_graph
from miax.graph.stability import (
    DECAY_COLUMNS,
    OVERLAP_COLUMNS,
    PAIR_COLUMNS,
    coin_overlap,
    degree_probabilities,
    graph_similarity,
    observable_symbols,
    similarity_decay,
    similarity_table,
)

SEED = 92
METRICS = [c for c in PAIR_COLUMNS[5:] if not c.startswith("n_")]


def _graph(
    symbols: str,
    edges: dict[str, tuple[int, float]] | None = None,
    *,
    end: str = "2025-01-01",
    method: str = "pcmci",
    interval: str = "5m",
    factor: str = "mean",
    window_months: int | None = 3,
    dropped: list[str] | None = None,
) -> FoldGraph:
    """Grafo con monedas de una letra; `edges` es {"AB": (retardo, corr)}."""
    names = tuple(symbols)
    n = len(names)
    corr = np.zeros((n, n))
    lag = np.zeros((n, n), dtype=np.int64)
    for pair, (steps, value) in (edges or {}).items():
        i, j = names.index(pair[0]), names.index(pair[1])
        lag[i, j], corr[i, j] = steps, value
    stop = pd.Timestamp(end, tz="UTC")
    params: dict[str, object] = {}
    if window_months is not None:
        params["window_months"] = window_months
    if dropped is not None:
        params["dropped"] = dropped
    graph = FoldGraph(
        names,
        np.abs(corr),
        corr,
        lag,
        stop,
        stop - pd.DateOffset(months=window_months or 3),
        stop,
        factor,
        method,
        interval,
        params,
    )
    validate_fold_graph(graph)
    return graph


def _from_mask(mask: np.ndarray) -> FoldGraph:
    """Grafo con las aristas de una mascara booleana."""
    names = [chr(ord("A") + i) if i < 26 else chr(ord("a") + i - 26) for i in range(len(mask))]
    edges = {names[i] + names[j]: (1, 0.5) for i, j in zip(*np.nonzero(mask), strict=True)}
    return _graph("".join(names), edges)


@pytest.fixture
def logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Los loggers de miax no propagan: se les cuelga el handler de caplog."""
    logger = logging.getLogger("miax.graph.stability")
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


def _all_nan(result: dict, names: list[str]) -> None:
    for name in names:
        assert np.isnan(result[name]), name


FIRST = {"AB": (1, 0.4), "BC": (2, -0.2), "CD": (1, 0.3)}
SECOND = {"AB": (1, 0.2), "BC": (3, 0.2), "DC": (1, 0.3)}


# --- graph_similarity ---


def test_similarity_hand_values() -> None:
    """4 monedas, 3 aristas cada uno, 2 compartidas."""
    result = graph_similarity(_graph("ABCD", FIRST), _graph("ABCD", SECOND))
    assert (result["n_common"], result["n_edges_a"], result["n_edges_b"]) == (4, 3, 3)
    assert result["n_shared"] == 2
    assert result["jaccard"] == pytest.approx(2 / 4)
    # e = 3*3/12 = 0.75; azar = 0.75 / 5.25.
    assert result["jaccard_chance"] == pytest.approx(1 / 7)
    assert result["jaccard_excess"] == pytest.approx(5 / 12)
    assert result["sign_agreement"] == pytest.approx(0.5)
    assert result["lag_agreement"] == pytest.approx(0.5)
    # 0.4*0.2 - 0.2*0.2 = 0.04; normas^2 0.29 y 0.17.
    assert result["cosine"] == pytest.approx(0.04 / np.sqrt(0.29 * 0.17))


def test_sign_and_lag_are_independent() -> None:
    """Signo y retardo se miden por separado sobre las compartidas."""
    a = _graph("ABC", {"AB": (1, 0.3), "BC": (1, 0.3), "CA": (1, 0.3), "AC": (1, 0.3)})
    b = _graph("ABC", {"AB": (1, -0.3), "BC": (2, 0.3), "CA": (2, 0.3), "AC": (2, 0.3)})
    result = graph_similarity(a, b)
    assert result["sign_agreement"] == pytest.approx(3 / 4)
    assert result["lag_agreement"] == pytest.approx(1 / 4)


def test_direction_matters() -> None:
    """A->B no es B->A."""
    result = graph_similarity(_graph("ABC", {"AB": (1, 0.4)}), _graph("ABC", {"BA": (1, 0.4)}))
    assert result["n_shared"] == 0
    assert result["jaccard"] == 0
    assert result["cosine"] == 0
    _all_nan(result, ["sign_agreement", "lag_agreement"])


def test_identical_graphs() -> None:
    """Identicos: todo 1."""
    result = graph_similarity(_graph("ABCD", FIRST), _graph("ABCD", FIRST))
    for name in ("jaccard", "jaccard_excess", "sign_agreement", "lag_agreement", "cosine"):
        assert result[name] == pytest.approx(1), name
    assert result["jaccard_excess_degree"] == pytest.approx(1)


def test_disjoint_reversed_cycle() -> None:
    """Ciclo y ciclo invertido: azar 1/3 en los dos modelos y exceso -0.5."""
    cycle = _graph("ABC", {"AB": (1, 0.3), "BC": (1, 0.3), "CA": (1, 0.3)})
    back = _graph("ABC", {"BA": (1, 0.3), "CB": (1, 0.3), "AC": (1, 0.3)})
    result = graph_similarity(cycle, back)
    assert result["jaccard"] == 0
    for suffix in ("", "_degree"):
        assert result[f"jaccard_chance{suffix}"] == pytest.approx(1 / 3)
        assert result[f"jaccard_excess{suffix}"] == pytest.approx(-0.5, abs=1e-5)


def test_star_forced_by_degrees() -> None:
    """Fila llena: los grados fijan el grafo, azar por grados 1 y su exceso NaN."""
    star = _graph("ABCD", {"AB": (1, 0.3), "AC": (1, 0.3), "AD": (1, 0.3)})
    result = graph_similarity(star, star)
    assert result["jaccard_chance"] == pytest.approx(1 / 7)
    assert result["jaccard_excess"] == pytest.approx(1)
    assert result["jaccard_chance_degree"] == pytest.approx(1)
    assert np.isnan(result["jaccard_excess_degree"])


def test_complete_graph_has_no_excess() -> None:
    """Azar 1: el exceso no esta definido."""
    full = _graph("ABC", {p: (1, 0.2) for p in ("AB", "AC", "BA", "BC", "CA", "CB")})
    result = graph_similarity(full, full)
    assert result["jaccard"] == 1
    assert result["jaccard_chance"] == 1
    _all_nan(result, ["jaccard_excess", "jaccard_excess_degree"])


def test_alignment_by_name() -> None:
    """Orden distinto y monedas de mas: solo cuentan las comunes."""
    a = _graph("ABCDX", {**FIRST, "XA": (1, 0.9)})
    b = _graph("EDCBA", {**SECOND, "EA": (1, 0.9), "BE": (1, 0.9)})
    result = graph_similarity(a, b)
    assert result == graph_similarity(_graph("ABCD", FIRST), _graph("ABCD", SECOND))
    mirrored = graph_similarity(b, a)
    assert mirrored["jaccard"] == result["jaccard"]
    assert mirrored["cosine"] == pytest.approx(result["cosine"])


@pytest.mark.parametrize("which", ["a", "b"])
def test_dropped_in_one_graph_leaves_counts_and_chance(which: str) -> None:
    """Una moneda no usada en un grafo saca sus aristas del recuento y del azar."""
    with_d = _graph("ABCD", FIRST)
    without = _graph("ABCD", {"AB": (1, 0.2), "BC": (3, 0.2)}, dropped=["D"])
    pair = (without, with_d) if which == "a" else (with_d, without)
    result = graph_similarity(*pair)
    assert result["n_common"] == 3
    assert (result["n_edges_a"], result["n_edges_b"], result["n_shared"]) == (2, 2, 2)
    assert result["jaccard"] == 1
    # n = 3: e = 2*2/6; azar = (2/3) / (4 - 2/3) = 0.2.
    assert result["jaccard_chance"] == pytest.approx(0.2)
    assert result["cosine"] == pytest.approx(0.04 / np.sqrt(0.20 * 0.08))


def test_observable_symbols() -> None:
    """Se quitan las de `dropped` sin cambiar el orden."""
    assert observable_symbols(_graph("CAB", dropped=["A"])) == ("C", "B")
    assert observable_symbols(_graph("CAB")) == ("C", "A", "B")


def test_no_edges_at_all() -> None:
    """Sin aristas: conteos a 0 y metricas NaN."""
    result = graph_similarity(_graph("ABC"), _graph("ABC"))
    assert (result["n_common"], result["n_edges_a"], result["n_shared"]) == (3, 0, 0)
    _all_nan(result, METRICS)


@pytest.mark.parametrize("other", ["AXY", "XYZ"])
def test_fewer_than_two_common(other: str) -> None:
    """Con 0 o 1 comunes: conteos validos y metricas NaN."""
    a = _graph("ABC", {"AB": (1, 0.3)})
    b = _graph(other, {other[0] + other[1]: (1, 0.3)})
    result = graph_similarity(a, b)
    assert result["n_common"] == (1 if "A" in other else 0)
    assert (result["n_edges_a"], result["n_edges_b"], result["n_shared"]) == (0, 0, 0)
    _all_nan(result, METRICS)


def test_one_empty_graph() -> None:
    """Uno vacio: jaccard 0, azar 0, coseno y compartidas NaN."""
    result = graph_similarity(_graph("ABCD", FIRST), _graph("ABCD"))
    for name in ("jaccard", "jaccard_chance", "jaccard_excess", "jaccard_excess_degree"):
        assert result[name] == 0, name
    _all_nan(result, ["sign_agreement", "lag_agreement", "cosine"])


@pytest.mark.parametrize(
    ("field", "value"), [("method", "lead_lag"), ("interval", "1m"), ("factor", "pca")]
)
def test_incomparable_graphs(field: str, value: str) -> None:
    """Metodo, intervalo o factor distintos: `ValueError`."""
    with pytest.raises(ValueError, match=field):
        graph_similarity(_graph("ABC"), _graph("ABC", **{field: value}))


def test_inputs_not_modified() -> None:
    """Las matrices de entrada no cambian."""
    a, b = _graph("ABCD", FIRST), _graph("DCBA", SECOND)
    before = [x.copy() for g in (a, b) for x in (g.weight, g.corr, g.lag)]
    graph_similarity(a, b)
    after = [x for g in (a, b) for x in (g.weight, g.corr, g.lag)]
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old, new)


# --- degree_probabilities ---


def _random_mask(n: int, density: float, seed: int) -> np.ndarray:
    mask = np.random.default_rng(seed).random((n, n)) < density
    np.fill_diagonal(mask, False)
    return mask


@pytest.mark.parametrize("seed", range(10))
def test_degree_sums(seed: int) -> None:
    """Filas y columnas suman los grados, diagonal 0 y probabilidades en [0, 1]."""
    mask = _random_mask(12, 0.25, seed)
    probs = degree_probabilities(mask)
    np.testing.assert_allclose(probs.sum(axis=1), mask.sum(axis=1), atol=2e-3)
    np.testing.assert_allclose(probs.sum(axis=0), mask.sum(axis=0), atol=2e-3)
    np.testing.assert_array_equal(np.diag(probs), 0)
    assert probs.min() >= 0 and probs.max() <= 1


def test_degree_cycle_is_uniform() -> None:
    """Ciclo de 3: 0.5 fuera de la diagonal."""
    cycle = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    np.testing.assert_allclose(degree_probabilities(cycle), 0.5 * (1 - np.eye(3)), atol=1e-5)


@pytest.mark.parametrize("axis", ["rows", "columns"])
def test_degree_empty_and_full_lines(axis: str) -> None:
    """Filas y columnas vacias dan 0 y llenas dan 1."""
    mask = _random_mask(8, 0.3, SEED)
    mask[0] = True
    mask[1] = False
    np.fill_diagonal(mask, False)
    if axis == "columns":
        mask = mask.T
    probs = degree_probabilities(mask)
    view = probs if axis == "rows" else probs.T
    np.testing.assert_array_equal(view[0], (np.arange(8) != 0).astype(float))
    np.testing.assert_array_equal(view[1], 0)
    np.testing.assert_allclose(probs.sum(axis=1), mask.sum(axis=1), atol=1e-5)
    np.testing.assert_allclose(probs.sum(axis=0), mask.sum(axis=0), atol=1e-5)


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((4, 4), bool),
        ~np.eye(4, dtype=bool),
        np.zeros((1, 1), bool),
        np.zeros((0, 0), bool),
    ],
    ids=["vacio", "completo", "una", "ninguna"],
)
def test_degree_trivial(mask: np.ndarray) -> None:
    """Vacio, completo y tamanos minimos se devuelven tal cual."""
    np.testing.assert_array_equal(degree_probabilities(mask), mask.astype(float))


def test_degree_ignores_diagonal_and_keeps_input() -> None:
    """La diagonal no cuenta y la entrada no se toca."""
    mask = _random_mask(6, 0.3, SEED)
    dirty = mask | np.eye(6, dtype=bool)
    keep = dirty.copy()
    np.testing.assert_array_equal(degree_probabilities(dirty), degree_probabilities(mask))
    np.testing.assert_array_equal(dirty, keep)


def test_degree_nested_graph_is_fully_forced() -> None:
    """Grafo anidado: hay que pelar filas y columnas varias veces y queda exacto."""
    mask = np.add.outer(np.arange(6), np.arange(6)) <= 5
    np.fill_diagonal(mask, False)
    np.testing.assert_array_equal(degree_probabilities(mask), mask.astype(float))


def test_empty_graphs_give_no_numeric_warnings() -> None:
    """Los NaN salen sin dividir por cero."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph_similarity(_graph("ABC"), _graph("ABC"))
        graph_similarity(_graph("ABCD", FIRST), _graph("ABCD"))


def test_degree_deterministic() -> None:
    """Misma entrada, mismo resultado."""
    mask = _random_mask(15, 0.2, SEED)
    np.testing.assert_array_equal(degree_probabilities(mask), degree_probabilities(mask))


def test_degree_warns_without_convergence(logs: pytest.LogCaptureFixture) -> None:
    """Sin iteraciones suficientes hay aviso; con las de por defecto no."""
    mask = _random_mask(10, 0.3, SEED)
    degree_probabilities(mask)
    assert "sin converger" not in logs.text
    degree_probabilities(mask, max_iter=0)
    assert "sin converger en 0 iteraciones" in logs.text


def _rewired_frequency(mask: np.ndarray, samples: int, swaps: int, seed: int) -> np.ndarray:
    """Frecuencia de cada arista tras intercambiar destinos (grados intactos)."""
    rng = np.random.default_rng(seed)
    edges = [tuple(map(int, e)) for e in np.argwhere(mask)]
    present = set(edges)
    total = np.zeros(mask.shape)
    for step in range(samples * swaps):
        i, j = rng.integers(len(edges), size=2)
        (a, b), (c, d) = edges[i], edges[j]
        if i != j and a != d and c != b and (a, d) not in present and (c, b) not in present:
            present -= {(a, b), (c, d)}
            present |= {(a, d), (c, b)}
            edges[i], edges[j] = (a, d), (c, b)
        if step % swaps == swaps - 1:
            rows, cols = zip(*edges, strict=True)
            total[rows, cols] += 1
    return total / samples


def test_degree_matches_edge_swap_rewiring() -> None:
    """El modelo canonico se parece al recableado que conserva los grados."""
    mask = _random_mask(12, 0.2, SEED)
    frequency = _rewired_frequency(mask, samples=3000, swaps=20, seed=SEED)
    np.testing.assert_array_equal(frequency.sum(axis=1).round(8), mask.sum(axis=1))
    probs = degree_probabilities(mask)
    off = ~np.eye(12, dtype=bool)
    assert np.abs(probs - frequency)[off].mean() < 0.02
    assert np.abs(probs - frequency).max() < 0.10
    uniform = np.full((12, 12), mask.sum() / off.sum())
    assert np.abs(uniform - frequency)[off].mean() > 3 * np.abs(probs - frequency)[off].mean()


def test_shared_hubs_with_independent_pairs() -> None:
    """Mismos hubs y parejas independientes: exceso uniforme > 0, por grados cerca de 0."""
    n = 20
    activity = np.where(np.arange(n) < 4, 3.0, 0.25)
    z = np.outer(activity, activity)
    p = z / (1 + z)
    np.fill_diagonal(p, 0)
    rng = np.random.default_rng(SEED)
    uniform, degree = [], []
    for _ in range(100):
        a = _from_mask(rng.random((n, n)) < p * (1 - np.eye(n)))
        b = _from_mask(rng.random((n, n)) < p * (1 - np.eye(n)))
        result = graph_similarity(a, b)
        uniform.append(result["jaccard_excess"])
        degree.append(result["jaccard_excess_degree"])
    assert np.mean(uniform) > 0.15
    assert abs(np.mean(degree)) < 0.05


# --- similarity_table ---


def test_table_gaps_and_shared_data() -> None:
    """Meses naturales cruzando el ano, con huecos, y entrada desordenada."""
    graphs = [_graph("ABCD", FIRST, end=end) for end in ("2022-05-01", "2021-11-01", "2022-01-01")]
    table = similarity_table(graphs)
    assert list(table.columns) == PAIR_COLUMNS
    assert list(zip(table["end_a"], table["end_b"], strict=True)) == [
        ("2021-11-01", "2022-01-01"),
        ("2021-11-01", "2022-05-01"),
        ("2022-01-01", "2022-05-01"),
    ]
    assert table["gap_months"].tolist() == [2, 6, 4]
    assert table["shared_data"].tolist() == pytest.approx([1 / 3, 0, 0])
    assert (table["method"] == "pcmci").all()


@pytest.mark.parametrize(
    ("window", "gap_shared"),
    [(3, [2 / 3, 1 / 3, 0.0]), (6, [5 / 6, 4 / 6, 3 / 6])],
)
def test_table_shared_data_by_window(window: int, gap_shared: list[float]) -> None:
    """Parte comun segun el largo de la ventana."""
    graphs = [
        _graph("AB", end=end, window_months=window)
        for end in ("2024-12-01", "2025-01-01", "2025-03-01")
    ]
    table = similarity_table(graphs).set_index("gap_months")["shared_data"]
    assert [table[1], table[2], table[3]] == pytest.approx(gap_shared)


def test_table_a_is_the_earlier_graph() -> None:
    """Los conteos `a` son los del grafo anterior."""
    early = _graph("ABCD", {"AB": (1, 0.3)}, end="2025-01-01")
    late = _graph("ABCD", FIRST, end="2025-02-01")
    row = similarity_table([late, early]).iloc[0]
    assert (row["n_edges_a"], row["n_edges_b"]) == (1, 3)


@pytest.mark.parametrize(
    "other",
    [
        {"window_months": 6},
        {"window_months": None},
        {"method": "lead_lag"},
        {"interval": "1m"},
        {"factor": "pca"},
    ],
)
def test_table_rejects_mixtures(other: dict) -> None:
    """Ventana, metodo, intervalo o factor mezclados."""
    with pytest.raises(ValueError):
        similarity_table([_graph("ABC"), _graph("ABC", end="2025-02-01", **other)])


def test_table_rejects_all_without_window() -> None:
    """Sin `window_months` en ninguno."""
    graphs = [_graph("AB", window_months=None), _graph("AB", end="2025-02-01", window_months=None)]
    with pytest.raises(ValueError, match="window_months"):
        similarity_table(graphs)


@pytest.mark.parametrize("count", [0, 1])
def test_table_without_pairs(count: int) -> None:
    """Con menos de 2 grafos la tabla sale vacia con sus columnas."""
    table = similarity_table([_graph("AB")] * count)
    assert table.empty and list(table.columns) == PAIR_COLUMNS


# --- similarity_decay ---


def _pairs(rows: list[tuple[str, int, float, float]]) -> pd.DataFrame:
    """Tabla de pares (metodo, gap, jaccard, exceso); el resto de metricas sale del jaccard."""
    records = []
    for method, gap, jaccard, excess in rows:
        record = dict.fromkeys(PAIR_COLUMNS, 0)
        record.update(method=method, gap_months=gap, end_a="x")
        for name in METRICS:
            record[name] = jaccard / 2
        record.update(jaccard=jaccard, jaccard_excess=excess)
        records.append(record)
    return pd.DataFrame(records, columns=PAIR_COLUMNS)


def test_decay_medians_quartiles_and_counts() -> None:
    """Medianas y cuartiles saltando NaN; `n_valid` cuenta los que tienen exceso."""
    nan = np.nan
    table = _pairs(
        [
            ("pcmci", 1, 0.1, 0.05),
            ("pcmci", 1, 0.2, 0.15),
            ("pcmci", 1, 0.4, 0.35),
            ("pcmci", 1, 0.8, 0.95),
            ("pcmci", 1, nan, nan),
            ("pcmci", 3, 0.6, 0.5),
            ("lead_lag", 1, 0.9, nan),
        ]
    )
    decay = similarity_decay(table)
    assert list(decay.columns) == DECAY_COLUMNS
    assert list(zip(decay["method"], decay["gap_months"], strict=True)) == [
        ("lead_lag", 1),
        ("pcmci", 1),
        ("pcmci", 3),
    ]
    assert decay["n_pairs"].tolist() == [1, 5, 1]
    assert decay["n_valid"].tolist() == [0, 4, 1]
    row = decay.iloc[1]
    assert row["jaccard"] == pytest.approx(0.3)
    assert row["jaccard_q25"] == pytest.approx(0.175)
    assert row["jaccard_q75"] == pytest.approx(0.5)
    assert row["jaccard_excess"] == pytest.approx(0.25)
    for name in METRICS:
        if name not in ("jaccard", "jaccard_excess"):
            assert row[name] == pytest.approx(0.15), name
    assert np.isnan(decay.iloc[0]["jaccard_excess"])


# --- coin_overlap (MIAX-095) ---

# Fila adelanta a columna: B recibe de A y C, C de A, A de D.
OWN_A = {"AB": (1, 0.3), "CB": (1, 0.3), "AC": (1, 0.3), "DA": (1, 0.3)}
# B recibe de A y D, A de C y D.
OWN_B = {"AB": (2, -0.3), "DB": (1, 0.3), "CA": (1, 0.3), "DA": (1, 0.3)}
CATS = {"A": "l1", "B": "l1", "C": "meme", "D": "meme"}


def _counts(table: pd.DataFrame) -> dict[str, list]:
    assert list(table.columns) == OVERLAP_COLUMNS
    return {name: table[name].tolist() for name in OVERLAP_COLUMNS}


@pytest.mark.parametrize(
    ("side", "n_a", "n_b", "shared", "union", "cells"),
    [
        ("in", [1, 2, 1, 0], [2, 2, 0, 0], [1, 1, 0, 0], [2, 3, 1, 0], 3),
        ("out", [2, 0, 1, 1], [1, 0, 1, 2], [1, 0, 0, 1], [2, 0, 2, 2], 3),
        ("within", [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], 1),
    ],
)
def test_coin_overlap_by_hand(
    side: str, n_a: list, n_b: list, shared: list, union: list, cells: int
) -> None:
    """Las tres direcciones calculadas a mano."""
    table = coin_overlap(_graph("ABCD", OWN_A), _graph("ABCD", OWN_B), side=side, categories=CATS)
    got = _counts(table)
    assert got["symbol"] == list("ABCD")
    assert (got["n_a"], got["n_b"]) == (n_a, n_b)
    assert (got["n_shared"], got["n_union"]) == (shared, union)
    assert got["cells"] == [cells] * 4
    expected = [a * b / cells for a, b in zip(n_a, n_b, strict=True)]
    assert got["expected_shared"] == pytest.approx(expected)


def test_coin_overlap_default_side_is_in() -> None:
    """Por defecto, las aristas que se reciben."""
    a, b = _graph("ABCD", OWN_A), _graph("ABCD", OWN_B)
    pd.testing.assert_frame_equal(coin_overlap(a, b), coin_overlap(a, b, side="in"))


@pytest.mark.parametrize("where", ["a", "b"])
def test_coin_overlap_unobservable_counterpart_counts_nowhere(where: str) -> None:
    """D en `dropped` de un grafo: sus aristas no cuentan en ninguno de los dos."""
    dropped = {"a": None, "b": None, where: ["D"]}
    a = _graph("ABCD", OWN_A, dropped=dropped["a"])
    b = _graph("ABCD", OWN_B, dropped=dropped["b"])
    got = _counts(coin_overlap(a, b))
    assert got["symbol"] == list("ABC")
    assert got["n_a"] == [0, 2, 1]
    assert got["n_b"] == [1, 1, 0]
    assert got["n_shared"] == [0, 1, 0]
    assert got["cells"] == [2, 2, 2]


def test_coin_overlap_coin_entering_or_leaving() -> None:
    """D solo esta en el primero y E solo en el segundo; el segundo va en otro orden."""
    a = _graph("ABCD", OWN_A)
    b = _graph("ECBA", {"AB": (1, 0.3), "EB": (1, 0.3), "CA": (1, 0.3), "EA": (1, 0.3)})
    got = _counts(coin_overlap(a, b))
    assert got["symbol"] == list("ABC")
    assert got["n_a"] == [0, 2, 1]
    assert got["n_b"] == [1, 1, 0]
    assert got["n_shared"] == [0, 1, 0]
    assert got["cells"] == [2, 2, 2]


@pytest.mark.parametrize("categories", [None, {"A": "l1", "B": "l1", "C": "meme"}])
def test_coin_overlap_within_needs_categories(categories: dict | None) -> None:
    """Sin categorias completas no hay `within`."""
    graph = _graph("ABCD", OWN_A)
    with pytest.raises(ValueError, match="within"):
        coin_overlap(graph, graph, side="within", categories=categories)


def test_coin_overlap_no_common_coins_is_empty() -> None:
    """Sin monedas comunes, tabla vacia."""
    table = coin_overlap(_graph("AB", {"AB": (1, 0.3)}), _graph("CD", {"CD": (1, 0.3)}))
    assert table.empty and list(table.columns) == OVERLAP_COLUMNS


def test_coin_overlap_rejects_unknown_side() -> None:
    """Lado desconocido."""
    with pytest.raises(ValueError, match="side"):
        coin_overlap(_graph("AB"), _graph("AB"), side="both")


@pytest.mark.parametrize("other", [{"method": "lead_lag"}, {"interval": "1m"}, {"factor": "pca"}])
def test_coin_overlap_rejects_mixtures(other: dict) -> None:
    """Metodo, intervalo o factor distintos."""
    with pytest.raises(ValueError, match="no comparables"):
        coin_overlap(_graph("AB"), _graph("AB", **other))
