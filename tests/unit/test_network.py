"""Tests de las metricas de red del grafo de lead-lag (MIAX-073)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from miax.graph.network import (
    GRAPH_METRIC_COLUMNS,
    NODE_METRIC_COLUMNS,
    graph_metrics,
    node_metrics,
)


def _edges(pairs: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(pairs, columns=["source", "target", "weight"])


STAR = _edges([("C", "A", 0.2), ("C", "B", 0.3), ("C", "D", 0.1)])


def test_star_center_leads() -> None:
    """El centro de una estrella lidera en fuerza de salida, influencia y fuerza neta."""
    m = node_metrics(STAR, ["A", "B", "C", "D"])
    assert list(m.columns) == NODE_METRIC_COLUMNS
    assert m.loc["C", "out_degree"] == 3 and m.loc["C", "in_degree"] == 0
    assert m.loc["C", "out_strength"] == pytest.approx(0.6)
    assert m["out_strength"].idxmax() == "C"
    assert m["influence"].idxmax() == "C"
    assert m["net_strength"].idxmax() == "C"
    assert m["influence"].sum() == pytest.approx(1.0)


def test_chain_influence_order() -> None:
    """En A->B->C la influencia es A > B > C."""
    m = node_metrics(_edges([("A", "B", 0.2), ("B", "C", 0.2)]), ["A", "B", "C"])
    assert m.loc["A", "influence"] > m.loc["B", "influence"] > m.loc["C", "influence"]


def test_reciprocity() -> None:
    """Reciprocidad por nodo y global."""
    edges = _edges([("A", "B", 0.2), ("B", "A", 0.2), ("A", "C", 0.1)])
    m = node_metrics(edges, ["A", "B", "C"])
    assert m.loc["A", "reciprocity"] == pytest.approx(0.5)
    assert m.loc["B", "reciprocity"] == pytest.approx(1.0)
    assert np.isnan(m.loc["C", "reciprocity"])
    assert graph_metrics(edges, ["A", "B", "C"])["reciprocity"] == pytest.approx(2 / 3)


def test_isolated_and_empty_graph() -> None:
    """Los aislados salen con ceros; sin aristas la influencia es uniforme y no falla."""
    m = node_metrics(STAR, ["A", "B", "C", "D", "Z"])
    assert m.loc["Z", ["out_degree", "in_degree", "out_strength"]].tolist() == [0, 0, 0.0]
    assert graph_metrics(STAR, ["A", "B", "C", "D", "Z"])["n_isolated"] == 1
    empty = _edges([])
    m0 = node_metrics(empty, ["A", "B"])
    assert m0["influence"].tolist() == pytest.approx([0.5, 0.5])
    g0 = graph_metrics(empty, ["A", "B"])
    assert list(g0) == GRAPH_METRIC_COLUMNS
    assert g0["n_edges"] == 0 and g0["n_isolated"] == 2 and g0["top_leader"] is None
    assert np.isnan(g0["gini_out_strength"]) and np.isnan(g0["reciprocity"])
    assert node_metrics(empty, []).empty
    assert np.isnan(graph_metrics(empty, ["A"])["density"])


def test_graph_metrics_star() -> None:
    """Densidad, lider y cuota del lider en la estrella."""
    g = graph_metrics(STAR, ["A", "B", "C", "D"])
    assert g["n_nodes"] == 4 and g["n_edges"] == 3
    assert g["density"] == pytest.approx(3 / 12)
    assert g["top_leader"] == "C" and g["top_leader_share"] == pytest.approx(1.0)
    assert g["gini_out_strength"] == pytest.approx(3 / 4)


def test_gini_equal_strengths_is_zero() -> None:
    """Gini 0 si todas las monedas tienen la misma fuerza de salida."""
    ring = _edges([("A", "B", 0.2), ("B", "C", 0.2), ("C", "A", 0.2)])
    assert graph_metrics(ring, ["A", "B", "C"])["gini_out_strength"] == pytest.approx(0.0)


def test_edge_order_is_irrelevant() -> None:
    """Barajar las aristas da exactamente el mismo resultado."""
    edges = _edges([("A", "B", 0.2), ("B", "C", 0.3), ("C", "A", 0.1), ("A", "C", 0.25)])
    shuffled = edges.sample(frac=1.0, random_state=0).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        node_metrics(edges, ["A", "B", "C"]), node_metrics(shuffled, ["C", "A", "B"])
    )
    assert graph_metrics(edges, ["A", "B", "C"]) == graph_metrics(shuffled, ["C", "A", "B"])


def test_tie_for_leader_goes_to_first_symbol() -> None:
    """Con empate de fuerza, el lider es el simbolo ascendente."""
    edges = _edges([("B", "A", 0.2), ("A", "B", 0.2)])
    assert graph_metrics(edges, ["A", "B"])["top_leader"] == "A"


def test_validation_errors() -> None:
    """Columnas, simbolos, duplicados, autoaristas, pesos y damping invalidos."""
    with pytest.raises(ValueError, match="faltan columnas"):
        node_metrics(pd.DataFrame({"source": ["A"]}), ["A"])
    with pytest.raises(ValueError, match="fuera de symbols"):
        node_metrics(_edges([("A", "Z", 0.1)]), ["A"])
    with pytest.raises(ValueError, match="duplicadas"):
        graph_metrics(_edges([("A", "B", 0.1), ("A", "B", 0.2)]), ["A", "B"])
    with pytest.raises(ValueError, match="consigo mismo"):
        node_metrics(_edges([("A", "A", 0.1)]), ["A"])
    with pytest.raises(ValueError, match="weight"):
        node_metrics(_edges([("A", "B", -0.1)]), ["A", "B"])
    with pytest.raises(ValueError, match="repetidos"):
        node_metrics(_edges([]), ["A", "A"])
    for bad in (0.0, 1.0, -0.5, float("nan")):
        with pytest.raises(ValueError, match="damping"):
            node_metrics(STAR, ["A", "B", "C", "D"], damping=bad)


def test_star_leaves_reciprocity_nan_and_center_zero() -> None:
    """Hojas sin salientes: reciprocidad NaN; el centro no tiene recibidas reciprocas."""
    m = node_metrics(STAR, ["A", "B", "C", "D"])
    assert m.loc[["A", "B", "D"], "reciprocity"].isna().all()
    assert m.loc["C", "reciprocity"] == pytest.approx(0.0)
    assert m.loc["C", "net_strength"] == pytest.approx(0.6)
    assert m.loc["A", "net_strength"] == pytest.approx(-0.2)


def test_chain_influence_exact_sum_and_graph_metrics() -> None:
    """Cadena A->B->C: influencia suma 1 y densidad/lider coherentes."""
    edges = _edges([("A", "B", 0.2), ("B", "C", 0.2)])
    m = node_metrics(edges, ["A", "B", "C"])
    assert m["influence"].sum() == pytest.approx(1.0)
    g = graph_metrics(edges, ["A", "B", "C"])
    assert g["density"] == pytest.approx(2 / 6)
    assert g["reciprocity"] == pytest.approx(0.0)
    assert g["top_leader"] == "A" and g["top_leader_share"] == pytest.approx(0.5)


def test_reciprocity_exact_values() -> None:
    """A<->B, B->C, C->D: valores por nodo y global a mano."""
    edges = _edges([("A", "B", 0.1), ("B", "A", 0.1), ("B", "C", 0.1), ("C", "D", 0.1)])
    m = node_metrics(edges, ["A", "B", "C", "D"])
    assert m.loc["A", "reciprocity"] == pytest.approx(1.0)
    assert m.loc["B", "reciprocity"] == pytest.approx(0.5)
    assert m.loc["C", "reciprocity"] == pytest.approx(0.0)
    assert np.isnan(m.loc["D", "reciprocity"])
    assert graph_metrics(edges, ["A", "B", "C", "D"])["reciprocity"] == pytest.approx(0.5)


def test_all_mutual_reciprocity_is_one() -> None:
    """Par totalmente reciproco: reciprocidad global 1."""
    edges = _edges([("A", "B", 0.1), ("B", "A", 0.3)])
    assert graph_metrics(edges, ["A", "B"])["reciprocity"] == pytest.approx(1.0)


def test_empty_symbols_and_single_node() -> None:
    """N=0 y N=1: sin fallos, densidad NaN, sin lider."""
    g0 = graph_metrics(_edges([]), [])
    assert g0["n_nodes"] == 0 and g0["n_edges"] == 0 and g0["n_isolated"] == 0
    assert np.isnan(g0["density"]) and np.isnan(g0["gini_out_strength"])
    assert g0["top_leader"] is None and np.isnan(g0["top_leader_share"])
    g1 = graph_metrics(_edges([]), ["A"])
    assert g1["n_nodes"] == 1 and np.isnan(g1["density"]) and g1["top_leader"] is None
    m1 = node_metrics(_edges([]), ["A"])
    assert m1.loc["A", "influence"] == pytest.approx(1.0)


def test_empty_graph_uniform_influence_n4() -> None:
    """Sin aristas, influencia uniforme 1/N y reciprocidad NaN en todos."""
    m = node_metrics(_edges([]), ["A", "B", "C", "D"])
    assert m["influence"].tolist() == pytest.approx([0.25] * 4)
    assert m["reciprocity"].isna().all()
    assert (m["net_strength"] == 0).all()


def test_gini_one_node_has_everything() -> None:
    """Uno con toda la fuerza: Gini (N-1)/N."""
    edges = _edges([("A", "B", 0.2), ("A", "C", 0.3), ("A", "D", 0.1), ("A", "E", 0.4)])
    g = graph_metrics(edges, ["A", "B", "C", "D", "E"])
    assert g["gini_out_strength"] == pytest.approx(4 / 5)
    assert g["top_leader"] == "A" and g["top_leader_share"] == pytest.approx(1.0)


def test_edge_order_permutation_seeded() -> None:
    """Varias permutaciones con semilla fija dan DataFrames idénticos."""
    edges = _edges(
        [
            ("A", "B", 0.2),
            ("B", "C", 0.3),
            ("C", "A", 0.1),
            ("A", "C", 0.25),
            ("D", "A", 0.15),
            ("C", "D", 0.12),
        ]
    )
    base = node_metrics(edges, ["A", "B", "C", "D"])
    for seed in range(5):
        perm = edges.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        pd.testing.assert_frame_equal(base, node_metrics(perm, ["D", "C", "B", "A"]))


def test_validation_more_errors() -> None:
    """Pesos no finitos, simbolo fuente fuera, columnas en graph_metrics, damping en los bordes."""
    for bad in (float("inf"), float("nan"), float("-inf")):
        with pytest.raises(ValueError, match="weight"):
            node_metrics(_edges([("A", "B", bad)]), ["A", "B"])
        with pytest.raises(ValueError, match="weight"):
            graph_metrics(_edges([("A", "B", bad)]), ["A", "B"])
    with pytest.raises(ValueError, match="fuera de symbols"):
        graph_metrics(_edges([("Z", "A", 0.1)]), ["A"])
    with pytest.raises(ValueError, match="faltan columnas"):
        graph_metrics(pd.DataFrame({"source": ["A"], "target": ["B"]}), ["A", "B"])
    with pytest.raises(ValueError, match="consigo mismo"):
        graph_metrics(_edges([("A", "A", 0.1)]), ["A"])
    with pytest.raises(ValueError, match="repetidos"):
        graph_metrics(_edges([]), ["A", "A"])
    for bad_damping in (-1e-9, 1.0 + 1e-9, 2.0, float("inf")):
        with pytest.raises(ValueError, match="damping"):
            node_metrics(STAR, ["A", "B", "C", "D"], damping=bad_damping)
    for ok in (1e-6, 1 - 1e-6):
        assert node_metrics(STAR, ["A", "B", "C", "D"], damping=ok)["influence"].sum() == (
            pytest.approx(1.0)
        )


def test_pagerank_no_convergence_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si PageRank no converge, node_metrics lanza ValueError."""
    import networkx as nx

    def boom(*args: object, **kwargs: object) -> dict[str, float]:
        raise nx.PowerIterationFailedConvergence(1)

    monkeypatch.setattr(nx, "pagerank", boom)
    with pytest.raises(ValueError, match="PageRank"):
        node_metrics(STAR, ["A", "B", "C", "D"])
