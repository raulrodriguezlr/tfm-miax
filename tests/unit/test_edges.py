"""Tests de la lista de aristas dirigidas (MIAX-066)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from miax.graph import build_edges, fdr_table, lead_lag_pvalues

COLS = ["source", "target", "lag", "weight", "corr", "sign", "q_value", "n_obs"]


def _table() -> pd.DataFrame:
    """Tabla tipo `fdr_table` con significativos, no significativos y `<NA>`."""
    return pd.DataFrame(
        {
            "leader": ["A", "B", "A", "C", "B", "C"],
            "follower": ["B", "A", "C", "A", "C", "B"],
            "lag": pd.array([2, 1, 3, 1, 5, 1], dtype="Int64"),
            "corr": [0.30, -0.30, 0.10, 0.50, 0.20, 0.40],
            "sign": [1, -1, 1, 1, 1, 1],
            "n_obs": [1000, 1000, 900, 1000, 1000, 1000],
            "q_value": [0.01, 0.02, 0.9, 0.001, 0.04, np.nan],
            "significant": pd.array([True, True, False, True, True, pd.NA], dtype="boolean"),
        }
    )


def test_filters_significant_and_drops_na() -> None:
    """Solo `significant == True`; falsos y `<NA>` fuera."""
    out = build_edges(_table())
    assert set(zip(out.source, out.target, strict=True)) == {
        ("A", "B"),
        ("B", "A"),
        ("C", "A"),
        ("B", "C"),
    }


def test_min_abs_corr_threshold_includes_boundary() -> None:
    """`|corr| == umbral` se queda; por debajo se descarta."""
    out = build_edges(_table(), min_abs_corr=0.30)
    assert list(zip(out.source, out.target, strict=True)) == [("C", "A"), ("A", "B"), ("B", "A")]
    assert build_edges(_table(), min_abs_corr=0.31).shape[0] == 1


def test_columns_types_order_and_index() -> None:
    """Columnas, tipos, peso = |corr|, orden por peso desc y luego source, target."""
    out = build_edges(_table())
    assert list(out.columns) == COLS
    assert out["lag"].dtype == "Int64"
    assert out["weight"].dtype == "float64"
    assert isinstance(out.index, pd.RangeIndex) and list(out.index) == [0, 1, 2, 3]
    assert (out["weight"] == out["corr"].abs()).all()
    assert list(zip(out.source, out.target, strict=True)) == [
        ("C", "A"),
        ("A", "B"),
        ("B", "A"),
        ("B", "C"),
    ]
    assert out["weight"].is_monotonic_decreasing
    row = out[(out.source == "B") & (out.target == "A")].iloc[0]
    assert row["corr"] == -0.30 and row["sign"] == -1 and row["weight"] == 0.30


def test_keeps_both_directions() -> None:
    """A -> B y B -> A son aristas distintas si ambas son significativas."""
    out = build_edges(_table())
    pairs = set(zip(out.source, out.target, strict=True))
    assert ("A", "B") in pairs and ("B", "A") in pairs


def test_empty_result_keeps_columns() -> None:
    """Sin aristas, DataFrame vacio con las columnas y tipos coherentes."""
    table = _table()
    table["significant"] = pd.array([False] * 6, dtype="boolean")
    out = build_edges(table)
    assert out.empty and list(out.columns) == COLS
    pd.testing.assert_series_equal(out.dtypes, build_edges(_table()).dtypes)
    assert isinstance(out.index, pd.RangeIndex)
    assert build_edges(_table(), min_abs_corr=0.99).empty


def test_errors() -> None:
    """Faltan columnas, umbral invalido o lag nulo en fila significativa."""
    with pytest.raises(ValueError, match="fdr_table"):
        build_edges(_table().drop(columns=["significant"]))
    for bad in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="min_abs_corr"):
            build_edges(_table(), min_abs_corr=bad)
    table = _table()
    table.loc[0, "lag"] = pd.NA
    with pytest.raises(ValueError, match="lag"):
        build_edges(table)
    for bad in (np.nan, np.inf):
        table = _table()
        table.loc[0, "corr"] = bad
        with pytest.raises(ValueError, match="corr"):
            build_edges(table)
    # Un lag nulo en una fila no significativa no molesta.
    table = _table()
    table.loc[2, "lag"] = pd.NA
    assert len(build_edges(table)) == 4


def test_does_not_modify_input() -> None:
    """La tabla de entrada queda intacta."""
    table = _table()
    before = table.copy()
    build_edges(table, min_abs_corr=0.2)
    pd.testing.assert_frame_equal(table, before)


def _tied_table() -> pd.DataFrame:
    """Cuatro aristas significativas con el mismo |corr|, en desorden."""
    return pd.DataFrame(
        {
            "leader": ["C", "A", "B", "A"],
            "follower": ["A", "C", "A", "B"],
            "lag": pd.array([1, 2, 3, 4], dtype="Int64"),
            "corr": [0.25, -0.25, 0.25, -0.25],
            "sign": [1, -1, 1, -1],
            "n_obs": [100, 100, 100, 100],
            "q_value": [0.01, 0.01, 0.01, 0.01],
            "significant": pd.array([True, True, True, True], dtype="boolean"),
        }
    )


def test_ties_in_weight_ordered_by_source_then_target() -> None:
    """Con 3+ aristas de igual peso el orden es source, target; no depende de la entrada."""
    expected = [("A", "B"), ("A", "C"), ("B", "A"), ("C", "A")]
    table = _tied_table()
    out = build_edges(table)
    assert list(zip(out.source, out.target, strict=True)) == expected
    shuffled = table.iloc[[2, 0, 3, 1]].reset_index(drop=True)
    out2 = build_edges(shuffled)
    pd.testing.assert_frame_equal(out, out2)


def test_row_order_of_input_does_not_change_output() -> None:
    """Permutar las filas de la tabla da exactamente la misma lista de aristas."""
    table = _table()
    base = build_edges(table)
    perm = table.iloc[[5, 3, 0, 4, 2, 1]].reset_index(drop=True)
    pd.testing.assert_frame_equal(base, build_edges(perm))


def _iid_panel(seed: int, n: int = 3000, k: int = 6, link: bool = False) -> pd.DataFrame:
    """Panel iid de 6 activos (A-F); con `link`, B sigue a A con 2 retardos."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    if link:
        x[2:, 1] += 0.5 * x[:-2, 0]
    return pd.DataFrame(
        x, index=pd.date_range("2024-01-01", periods=n, freq="min"), columns=list("ABCDEF")
    )


def test_integration_with_pvalues_and_fdr() -> None:
    """Con A -> B a 2 retardos sale esa arista (lag 2, signo +1); sin enlace, ninguna."""
    kw = {"n_shifts": 100, "min_shift_rows": 200, "min_obs": 100, "vol_window": None}
    null = build_edges(fdr_table(lead_lag_pvalues(_iid_panel(21), **kw)))
    assert null.empty and list(null.columns) == COLS
    linked = build_edges(fdr_table(lead_lag_pvalues(_iid_panel(21, link=True), **kw)))
    hit = linked[(linked.source == "A") & (linked.target == "B")]
    assert len(hit) == 1
    assert int(hit["lag"].iloc[0]) == 2 and int(hit["sign"].iloc[0]) == 1
    assert hit["corr"].iloc[0] > 0 and hit["weight"].iloc[0] == abs(hit["corr"].iloc[0])
    assert len(linked) == 1 and linked["weight"].idxmax() == hit.index[0]
