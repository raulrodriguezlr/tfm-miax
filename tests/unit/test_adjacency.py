"""Tests de la matriz de adyacencia ponderada y la matriz de lags (MIAX-067)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from miax.graph import (
    build_adjacency,
    build_edges,
    fdr_table,
    lag_matrix,
    lead_lag_pvalues,
)

SYMBOLS = ["A", "B", "C"]


def _edges(rows: list[tuple[str, str, int, float]] | None = None) -> pd.DataFrame:
    """Aristas tipo `build_edges` a partir de tuplas (source, target, lag, corr)."""
    if rows is None:
        rows = [("A", "B", 2, 0.30), ("B", "A", 1, -0.25), ("C", "A", 3, 0.50)]
    return pd.DataFrame(
        {
            "source": [r[0] for r in rows],
            "target": [r[1] for r in rows],
            "lag": pd.array([r[2] for r in rows], dtype="Int64"),
            "weight": [abs(r[3]) for r in rows],
            "corr": [r[3] for r in rows],
            "sign": [1 if r[3] >= 0 else -1 for r in rows],
            "q_value": [0.01] * len(rows),
            "n_obs": [1000] * len(rows),
        }
    )


def _empty_edges() -> pd.DataFrame:
    """Tabla de aristas con las columnas y cero filas."""
    return _edges().iloc[0:0]


def test_orientation_source_rows_target_columns() -> None:
    """La arista A -> B esta en loc[A, B] y no en loc[B, A]; ejes con nombre."""
    adj = build_adjacency(_edges([("A", "B", 2, 0.3)]), SYMBOLS)
    assert adj.loc["A", "B"] == 0.3
    assert adj.loc["B", "A"] == 0.0
    assert adj.index.name == "source"
    assert adj.columns.name == "target"


def test_index_and_columns_follow_symbols_order() -> None:
    """Indice y columnas son exactamente `symbols`, aunque no sea alfabetico."""
    symbols = ["C", "A", "B"]
    adj = build_adjacency(_edges(), symbols)
    lags = lag_matrix(_edges(), symbols)
    for m in (adj, lags):
        assert list(m.index) == symbols
        assert list(m.columns) == symbols
    assert adj.loc["C", "A"] == 0.5


def test_isolated_node_has_zero_row_and_column() -> None:
    """Un simbolo sin aristas tiene fila y columna de ceros."""
    adj = build_adjacency(_edges(), ["A", "B", "C", "Z"])
    assert (adj.loc["Z"] == 0).all()
    assert (adj["Z"] == 0).all()


def test_weight_vs_signed_values_dtype_and_diagonal() -> None:
    """`weight` por defecto (>= 0), `corr` con signo si `signed`; float64, sin NaN, diagonal 0."""
    w = build_adjacency(_edges(), SYMBOLS)
    s = build_adjacency(_edges(), SYMBOLS, signed=True)
    assert w.loc["B", "A"] == 0.25
    assert s.loc["B", "A"] == -0.25
    assert (w.to_numpy() >= 0).all()
    for m in (w, s):
        assert (m.dtypes == "float64").all()
        assert not m.isna().to_numpy().any()
        assert (np.diag(m.to_numpy()) == 0).all()


def test_negative_zero_is_normalized() -> None:
    """Un corr de -0.0 no deja ningun bit de signo en la matriz."""
    edges = _edges([("A", "B", 1, -0.0), ("B", "C", 1, 0.2)])
    for signed in (False, True):
        adj = build_adjacency(edges, SYMBOLS, signed=signed)
        assert not np.signbit(adj.to_numpy()).any()


def test_both_directions_kept_as_distinct_entries() -> None:
    """A -> B y B -> A conservan cada uno su peso y su lag."""
    edges = _edges([("A", "B", 2, 0.3), ("B", "A", 4, -0.1)])
    adj = build_adjacency(edges, SYMBOLS, signed=True)
    lags = lag_matrix(edges, SYMBOLS)
    assert adj.loc["A", "B"] == 0.3 and adj.loc["B", "A"] == -0.1
    assert lags.loc["A", "B"] == 2 and lags.loc["B", "A"] == 4


def test_lag_matrix_dtype_na_and_values() -> None:
    """Lags Int64, `<NA>` sin arista y en la diagonal, lag correcto donde hay arista."""
    lags = lag_matrix(_edges(), SYMBOLS)
    assert (lags.dtypes == "Int64").all()
    assert lags.loc["A", "B"] == 2 and lags.loc["B", "A"] == 1 and lags.loc["C", "A"] == 3
    assert lags.isna().to_numpy().sum() == 9 - 3
    assert pd.isna(lags.loc["A", "C"])
    assert all(pd.isna(lags.loc[s, s]) for s in SYMBOLS)
    assert lags.index.name == "source" and lags.columns.name == "target"


def test_lag_matrix_accepts_integer_valued_float() -> None:
    """Un lag float con valor entero (2.0) se acepta."""
    edges = _edges([("A", "B", 2, 0.3)])
    edges["lag"] = edges["lag"].astype("float64")
    assert lag_matrix(edges, SYMBOLS).loc["A", "B"] == 2


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda e: e.drop(columns=["corr"]), "faltan columnas"),
        (lambda e: pd.concat([e, e.iloc[[0]]], ignore_index=True), "duplicadas"),
        (lambda e: e.assign(target=e["source"]), "autolazos"),
        (lambda e: e.assign(weight=[-0.1, 0.2, 0.3]), "weight"),
        (lambda e: e.assign(weight=[np.nan, 0.2, 0.3]), "weight"),
        (lambda e: e.assign(weight=[np.inf, 0.2, 0.3]), "weight"),
        (lambda e: e.assign(corr=[np.nan, 0.2, 0.3]), "corr"),
        (lambda e: e.assign(corr=[-np.inf, 0.2, 0.3]), "corr"),
        (lambda e: e.assign(target=["X", "A", "A"]), "no estan en symbols"),
    ],
)
def test_invalid_edges_raise_value_error(
    mutate: Callable[[pd.DataFrame], pd.DataFrame], match: str
) -> None:
    """Cada tabla de aristas invalida da ValueError en ambas funciones."""
    bad = mutate(_edges())
    with pytest.raises(ValueError, match=match):
        build_adjacency(bad, SYMBOLS)
    with pytest.raises(ValueError, match=match):
        lag_matrix(bad, SYMBOLS)


def test_duplicate_symbols_raise_value_error() -> None:
    """`symbols` con duplicados da ValueError."""
    with pytest.raises(ValueError, match="duplicados"):
        build_adjacency(_edges(), ["A", "B", "B", "C"])
    with pytest.raises(ValueError, match="duplicados"):
        lag_matrix(_edges(), ["A", "B", "B", "C"])


def test_symbols_as_str_raises_type_error() -> None:
    """`symbols` como str es un TypeError."""
    with pytest.raises(TypeError):
        build_adjacency(_edges(), "ABC")
    with pytest.raises(TypeError):
        lag_matrix(_edges(), "ABC")


def test_null_lag_only_fails_in_lag_matrix() -> None:
    """Un lag nulo rompe `lag_matrix` pero `build_adjacency` lo acepta."""
    edges = _edges()
    edges.loc[0, "lag"] = pd.NA
    with pytest.raises(ValueError, match="lag nulo"):
        lag_matrix(edges, SYMBOLS)
    assert build_adjacency(edges, SYMBOLS).loc["A", "B"] == 0.3


def test_non_integer_lag_raises_in_lag_matrix() -> None:
    """Un lag no entero (1.5) da ValueError en `lag_matrix`."""
    edges = _edges()
    edges["lag"] = edges["lag"].astype("float64")
    edges.loc[0, "lag"] = 1.5
    with pytest.raises(ValueError, match="no entero"):
        lag_matrix(edges, SYMBOLS)


def test_empty_edges_give_zero_and_na_matrices() -> None:
    """Sin aristas: adyacencia de ceros y lags todo `<NA>`."""
    adj = build_adjacency(_empty_edges(), SYMBOLS)
    lags = lag_matrix(_empty_edges(), SYMBOLS)
    assert adj.shape == (3, 3) and (adj.to_numpy() == 0).all()
    assert (adj.dtypes == "float64").all()
    assert lags.shape == (3, 3) and lags.isna().to_numpy().all()
    assert (lags.dtypes == "Int64").all()


def test_empty_symbols_and_edges_give_0x0() -> None:
    """Sin simbolos ni aristas: matrices 0x0."""
    assert build_adjacency(_empty_edges(), []).shape == (0, 0)
    assert lag_matrix(_empty_edges(), []).shape == (0, 0)


def test_categorical_source_and_target_work_like_strings() -> None:
    """Columnas categoricas con categorias distintas dan el mismo resultado que strings."""
    edges = _edges()
    cat = edges.copy()
    cat["source"] = pd.Categorical(edges["source"], categories=["C", "B", "A", "Q"])
    cat["target"] = pd.Categorical(edges["target"], categories=["A", "B", "C"])
    pd.testing.assert_frame_equal(build_adjacency(cat, SYMBOLS), build_adjacency(edges, SYMBOLS))
    pd.testing.assert_frame_equal(lag_matrix(cat, SYMBOLS), lag_matrix(edges, SYMBOLS))


def test_does_not_modify_input() -> None:
    """La tabla de aristas de entrada queda intacta."""
    edges = _edges()
    before = edges.copy()
    build_adjacency(edges, SYMBOLS, signed=True)
    lag_matrix(edges, SYMBOLS)
    pd.testing.assert_frame_equal(edges, before)


def _fdr_like() -> pd.DataFrame:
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


def test_round_trip_build_edges_to_adjacency() -> None:
    """Cada arista de `build_edges` coincide con su celda y no hay mas entradas no nulas."""
    edges = build_edges(_fdr_like())
    adj = build_adjacency(edges, SYMBOLS)
    lags = lag_matrix(edges, SYMBOLS)
    assert len(edges) == 4
    assert int((adj.to_numpy() != 0).sum()) == len(edges)
    assert int(lags.notna().to_numpy().sum()) == len(edges)
    for row in edges.itertuples():
        assert adj.loc[row.source, row.target] == row.weight
        assert lags.loc[row.source, row.target] == row.lag


def test_integration_lead_lag_to_adjacency() -> None:
    """Con x(t-2) -> y(t) y una serie independiente, la celda x -> y tiene peso > 0 y lag 2."""
    rng = np.random.default_rng(21)
    n = 3000
    data = rng.standard_normal((n, 3))
    data[2:, 1] += 0.5 * data[:-2, 0]
    panel = pd.DataFrame(
        data, index=pd.date_range("2024-01-01", periods=n, freq="min"), columns=["X", "Y", "Z"]
    )
    kw = {"n_shifts": 100, "min_shift_rows": 200, "min_obs": 100, "vol_window": None}
    edges = build_edges(fdr_table(lead_lag_pvalues(panel, **kw)))
    symbols = ["X", "Y", "Z"]
    adj = build_adjacency(edges, symbols)
    lags = lag_matrix(edges, symbols)
    assert adj.loc["X", "Y"] > 0
    assert lags.loc["X", "Y"] == 2
    assert adj.loc["Y", "X"] == 0
    assert (adj["Z"] == 0).all() and (adj.loc["Z"] == 0).all()
