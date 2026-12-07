"""Tests de la poda de aristas del grafo de lead-lag (MIAX-068)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from miax.graph import build_edges, fdr_table, lead_lag_pvalues
from miax.graph.prune import DEFAULT_MAX_IN_DEGREE, DEFAULT_MIN_ABS_CORR, prune_edges


def _edges(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Aristas tipo `build_edges` a partir de tuplas (source, target, weight)."""
    return pd.DataFrame(
        {
            "source": [r[0] for r in rows],
            "target": [r[1] for r in rows],
            "lag": pd.array([1] * len(rows), dtype="Int64"),
            "weight": [r[2] for r in rows],
            "corr": [r[2] for r in rows],
            "sign": [1] * len(rows),
            "q_value": [0.01] * len(rows),
            "n_obs": [1000] * len(rows),
        }
    )


def _pairs(edges: pd.DataFrame) -> list[tuple[str, str]]:
    """Lista de pares (source, target) en el orden de la tabla."""
    return list(zip(edges["source"], edges["target"], strict=True))


def test_floor_is_inclusive() -> None:
    """Una arista con weight igual al suelo se queda; por debajo, no."""
    out = prune_edges(_edges([("A", "B", 0.5), ("B", "C", 0.4999)]), min_abs_corr=0.5)
    assert _pairs(out) == [("A", "B")]


def test_top_k_incoming_keeps_heaviest_with_deterministic_ties() -> None:
    """Cada target queda con k entrantes: los de mayor peso, empate por source ascendente."""
    edges = _edges(
        [
            ("D", "T", 0.3),
            ("C", "T", 0.5),
            ("B", "T", 0.3),
            ("A", "T", 0.1),
            ("A", "U", 0.2),
            ("B", "U", 0.2),
        ]
    )
    out = prune_edges(edges, max_in_degree=2)
    assert out.groupby("target").size().max() <= 2
    assert set(_pairs(out)) == {("C", "T"), ("B", "T"), ("A", "U"), ("B", "U")}
    shuffled = edges.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert prune_edges(shuffled, max_in_degree=2).equals(out)
    only_one = prune_edges(edges.iloc[[0, 2]].reset_index(drop=True), max_in_degree=1)
    assert _pairs(only_one) == [("B", "T")]  # empate D/B: gana B por source ascendente


def test_max_in_degree_above_degree_or_none_changes_nothing() -> None:
    """Un k mayor que el grado y `None` dejan todas las aristas."""
    edges = _edges([("A", "T", 0.5), ("B", "T", 0.4), ("C", "T", 0.3)])
    assert len(prune_edges(edges, max_in_degree=10)) == 3
    assert len(prune_edges(edges, max_in_degree=3)) == 3
    assert len(prune_edges(edges, max_in_degree=None)) == 3


def test_defaults_match_constants() -> None:
    """Con los defaults se aplican exactamente las constantes del modulo."""
    edges = _edges([("A", "T", 0.5), ("B", "T", 0.4), ("C", "T", 0.3), ("D", "U", 0.0)])
    expected = prune_edges(
        edges, min_abs_corr=DEFAULT_MIN_ABS_CORR, max_in_degree=DEFAULT_MAX_IN_DEGREE
    )
    assert prune_edges(edges).equals(expected)
    manual = edges[edges["weight"] >= DEFAULT_MIN_ABS_CORR]
    if DEFAULT_MAX_IN_DEGREE is not None:
        manual = manual.sort_values(["weight", "source"], ascending=[False, True])
        manual = manual.groupby("target").head(DEFAULT_MAX_IN_DEGREE)
    assert set(_pairs(prune_edges(edges))) == set(_pairs(manual))


def test_output_order_index_and_columns_like_build_edges() -> None:
    """Salida en orden peso desc, source, target; RangeIndex y mismas columnas."""
    edges = _edges([("B", "C", 0.2), ("A", "C", 0.2), ("A", "B", 0.9), ("C", "A", 0.2)])
    out = prune_edges(edges.sample(frac=1.0, random_state=3))
    assert _pairs(out) == [("A", "B"), ("A", "C"), ("B", "C"), ("C", "A")]
    assert isinstance(out.index, pd.RangeIndex)
    assert list(out.columns) == list(edges.columns)
    assert out["weight"].is_monotonic_decreasing


def test_reciprocal_edges_survive_together() -> None:
    """Si A->B y B->A pasan los cortes, las dos se quedan."""
    edges = _edges([("A", "B", 0.4), ("B", "A", 0.3), ("C", "B", 0.1), ("C", "A", 0.05)])
    out = prune_edges(edges, min_abs_corr=0.2, max_in_degree=1)
    assert set(_pairs(out)) == {("A", "B"), ("B", "A")}


def test_empty_input_gives_empty_output_with_columns() -> None:
    """Sin aristas sale una tabla vacia con las mismas columnas."""
    edges = _edges([])
    out = prune_edges(edges, min_abs_corr=0.1, max_in_degree=2)
    assert out.empty and list(out.columns) == list(edges.columns)


def test_missing_column_raises() -> None:
    """Falta una columna obligatoria: ValueError."""
    with pytest.raises(ValueError, match="faltan columnas"):
        prune_edges(_edges([("A", "B", 0.5)]).drop(columns=["weight"]))


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_invalid_floor_raises(bad: float) -> None:
    """Un suelo negativo, NaN o infinito es ValueError."""
    with pytest.raises(ValueError, match="min_abs_corr"):
        prune_edges(_edges([("A", "B", 0.5)]), min_abs_corr=bad)


@pytest.mark.parametrize("bad", [0, -1, True, 2.0, 2.5])
def test_invalid_max_in_degree_raises(bad: object) -> None:
    """max_in_degree 0, negativo, bool o float es ValueError."""
    with pytest.raises(ValueError, match="max_in_degree"):
        prune_edges(_edges([("A", "B", 0.5)]), max_in_degree=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [float("nan"), -0.2, float("inf")])
def test_invalid_weight_raises(bad: float) -> None:
    """Un weight NaN, infinito o negativo es ValueError."""
    with pytest.raises(ValueError, match="weight"):
        prune_edges(_edges([("A", "B", 0.5), ("B", "C", bad)]))


def test_input_is_not_modified() -> None:
    """La tabla de entrada queda igual tras podar."""
    edges = _edges([("B", "T", 0.3), ("A", "T", 0.5), ("C", "T", 0.1)])
    before = edges.copy(deep=True)
    prune_edges(edges, min_abs_corr=0.2, max_in_degree=1)
    pd.testing.assert_frame_equal(edges, before)


def test_integration_strong_edge_survives_top_one() -> None:
    """Con y(t)=0.5 x(t-2) y ruido, X -> Y sobrevive a max_in_degree=1."""
    rng = np.random.default_rng(7)
    n = 3000
    data = rng.standard_normal((n, 6))
    data[2:, 1] += 0.5 * data[:-2, 0]
    panel = pd.DataFrame(
        data,
        index=pd.date_range("2024-01-01", periods=n, freq="min"),
        columns=["X", "Y", "N1", "N2", "N3", "N4"],
    )
    kw = {"n_shifts": 100, "min_shift_rows": 200, "min_obs": 100, "vol_window": None}
    edges = build_edges(fdr_table(lead_lag_pvalues(panel, **kw)))
    out = prune_edges(edges, max_in_degree=1)
    assert ("X", "Y") in _pairs(out)
    assert out.groupby("target").size().max() == 1
