"""Tests del estudio de metricas de red por fold (MIAX-073), sin red ni cache."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.network_study as ns
from miax.eval.network_study import (
    FOLD_COLUMNS,
    LEADER_COLUMNS,
    NODE_COLUMNS,
    NetworkConsistencyError,
    NetworkResult,
    study_network,
    summarize_leaders,
    write_network_tables,
)


def _edges(pairs: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(pairs, columns=["source", "target", "weight"])


def _patch(monkeypatch: pytest.MonkeyPatch, per_fold: dict[str, object]) -> None:
    def fake_load_fold(test_start: pd.Timestamp, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(label=test_start.strftime("%Y-%m-%d"), kept=["A", "B", "C", "D"])

    def fake_fold_edges(fold: SimpleNamespace, *args: object, **kwargs: object) -> pd.DataFrame:
        value = per_fold[fold.label]
        if isinstance(value, Exception):
            raise value
        return value  # type: ignore[return-value]

    monkeypatch.setattr(ns, "load_fold", fake_load_fold)
    monkeypatch.setattr(ns, "fold_edges", fake_fold_edges)


def test_study_leaders_and_error_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cuenta top por fold, ordena lideres y anota el fold con ValueError sin cortar."""
    star = _edges([("C", "A", 0.3), ("C", "B", 0.3), ("C", "D", 0.3), ("A", "B", 0.2)])
    _patch(
        monkeypatch,
        {"2024-01-01": star, "2024-04-01": ValueError("sin datos"), "2024-07-01": star},
    )
    result = study_network(
        ["2024-07-01", "2024-01-01", "2024-04-01"], universe=pd.DataFrame(), top_k=1
    )
    assert list(result.nodes.columns) == NODE_COLUMNS
    assert list(result.folds.columns) == FOLD_COLUMNS
    assert list(result.leaders.columns) == LEADER_COLUMNS
    assert result.folds["fold"].tolist() == ["2024-01-01", "2024-04-01", "2024-07-01"]
    assert result.folds["error"].tolist() == ["", "sin datos", ""]
    assert len(result.nodes) == 8
    first = result.leaders.iloc[0]
    assert first["symbol"] == "C" and first["n_top"] == 2 and first["n_folds"] == 2
    assert result.leaders["n_top"].tolist() == [2, 0, 0, 0]
    ranks = result.nodes[result.nodes["fold"] == "2024-01-01"].set_index("symbol")["rank_out"]
    assert ranks["C"] == 1 and sorted(ranks) == [1, 2, 3, 4]


def test_study_edges_outside_fold_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Una arista a una moneda fuera del fold es error de coherencia, no se anota."""
    _patch(monkeypatch, {"2024-01-01": _edges([("A", "Z", 0.3)])})
    with pytest.raises(NetworkConsistencyError):
        study_network(["2024-01-01"], universe=pd.DataFrame())


def test_study_invalid_parameters_and_no_folds() -> None:
    """Parametros invalidos fallan antes de cargar datos; sin folds salen tablas vacias."""
    for kwargs in ({"top_k": 0}, {"damping": 1.0}, {"alpha": 0.0}, {"n_shifts": 0}):
        with pytest.raises(ValueError):
            study_network([], universe=pd.DataFrame(), **kwargs)  # type: ignore[arg-type]
    result = study_network([], universe=pd.DataFrame())
    assert list(result.nodes.columns) == NODE_COLUMNS and result.nodes.empty
    assert result.leaders.empty and result.folds.empty


def test_summarize_leaders_requires_positive_top_k() -> None:
    """top_k < 1 es un error."""
    with pytest.raises(ValueError):
        summarize_leaders(pd.DataFrame(), top_k=0)


def _result() -> NetworkResult:
    return NetworkResult(
        pd.DataFrame(columns=NODE_COLUMNS),
        pd.DataFrame(columns=FOLD_COLUMNS),
        pd.DataFrame(columns=LEADER_COLUMNS),
    )


def test_write_network_tables(tmp_path: Path) -> None:
    """Escribe los tres CSV con sus columnas."""
    paths = write_network_tables(_result(), out_dir=tmp_path)
    assert [p.name for p in paths] == [
        "network_nodes.csv",
        "network_folds.csv",
        "network_leaders.csv",
    ]
    assert list(pd.read_csv(tmp_path / "network_leaders.csv").columns) == LEADER_COLUMNS


def test_cli_network_metrics_ok(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La CLI llama a study_network con top_k y rebuild y escribe las tablas."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> NetworkResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _result()

    monkeypatch.setattr(cli, "study_network", fake_study)
    argv = ["network-metrics", "--tests", "2024-01-01", "--top-k", "3", "--out-dir", str(tmp_path)]
    assert cli.main(argv) == 0
    assert calls["tests"] == ["2024-01-01"] and calls["kwargs"] == {"top_k": 3, "rebuild": False}
    assert (tmp_path / "network_nodes.csv").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["network-metrics", "--tests", "garbage"],
        ["network-metrics", "--tests", "2024-02-15"],
        ["network-metrics", "--top-k", "0"],
    ],
)
def test_cli_network_metrics_invalid_exit_2(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    """Argumentos invalidos dan 2 sin ejecutar el estudio."""

    def must_not_run(*a: object, **k: object) -> NetworkResult:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_network", must_not_run)
    assert cli.main(argv) == 2


def test_cli_network_metrics_failure_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo del trabajo da 1."""

    def boom(*a: object, **k: object) -> NetworkResult:
        raise RuntimeError("fallo")

    monkeypatch.setattr(cli, "study_network", boom)
    assert cli.main(["network-metrics", "--tests", "2024-01-01"]) == 1


def _node_row(
    fold: str, symbol: str, os_: float, ns: float, infl: float, rank: int
) -> dict[str, object]:
    return {
        "fold": fold,
        "symbol": symbol,
        "out_strength": os_,
        "net_strength": ns,
        "influence": infl,
        "rank_out": rank,
    }


def test_summarize_leaders_values_and_order() -> None:
    """n_top exige out_strength > 0; medianas exactas; orden por n_top y mediana neta."""
    rows = [
        _node_row("f1", "X", 0.5, 0.5, 0.4, 1),
        _node_row("f1", "Z", 0.0, -0.2, 0.3, 2),
        _node_row("f1", "Y", 0.0, -0.3, 0.3, 3),
        _node_row("f2", "Y", 0.4, 0.2, 0.5, 1),
        _node_row("f2", "X", 0.3, 0.1, 0.3, 2),
        _node_row("f2", "Z", 0.0, -0.1, 0.2, 3),
        _node_row("f3", "X", 0.6, 0.6, 0.6, 1),
        _node_row("f3", "Y", 0.1, 0.0, 0.2, 2),
        _node_row("f3", "Z", 0.0, -0.6, 0.2, 3),
    ]
    out = summarize_leaders(pd.DataFrame(rows), top_k=2)
    assert list(out.columns) == LEADER_COLUMNS
    assert out["symbol"].tolist() == ["X", "Y", "Z"]
    x, y, z = (out.set_index("symbol").loc[s] for s in "XYZ")
    assert (x["n_folds"], x["n_top"]) == (3, 3)
    assert x["median_net_strength"] == pytest.approx(0.5)
    assert x["median_influence"] == pytest.approx(0.4)
    assert x["median_rank_out"] == pytest.approx(1.0)
    assert y["n_top"] == 2 and y["median_rank_out"] == pytest.approx(2.0)
    assert y["median_net_strength"] == pytest.approx(0.0)
    assert z["n_top"] == 0 and z["median_net_strength"] == pytest.approx(-0.2)


def test_summarize_leaders_tie_breaks() -> None:
    """Empate en n_top: mediana neta desc; empate total: simbolo asc."""
    rows = [
        _node_row("f1", "D", 0.5, 0.0, 0.1, 1),
        _node_row("f2", "D", 0.5, 0.0, 0.1, 1),
        _node_row("f1", "B", 0.2, 0.1, 0.1, 2),
        _node_row("f1", "A", 0.2, 0.1, 0.1, 3),
        _node_row("f1", "C", 0.2, 0.5, 0.1, 4),
    ]
    out = summarize_leaders(pd.DataFrame(rows), top_k=4)
    assert out["symbol"].tolist() == ["D", "C", "A", "B"]


def test_summarize_leaders_negative_top_k() -> None:
    """top_k negativo es error."""
    with pytest.raises(ValueError):
        summarize_leaders(pd.DataFrame(), top_k=-1)


def test_study_rank_out_ties_by_symbol(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con out_strength empatada, rank_out se rompe por simbolo ascendente."""
    _patch(monkeypatch, {"2024-01-01": _edges([("C", "D", 0.2), ("A", "B", 0.2)])})
    result = study_network(["2024-01-01"], universe=pd.DataFrame())
    ranks = result.nodes.set_index("symbol")["rank_out"].to_dict()
    assert ranks == {"A": 1, "C": 2, "B": 3, "D": 4}


def test_study_pagerank_nonconvergence_annotated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fold sin convergencia se anota con n_nodes = len(kept) y el resto sigue."""
    import networkx as nx

    star = _edges([("C", "A", 0.3), ("C", "B", 0.3)])
    _patch(monkeypatch, {"2024-01-01": star, "2024-04-01": star})
    real = nx.pagerank
    calls = {"n": 0}

    def flaky(*args: object, **kwargs: object) -> dict[str, float]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise nx.PowerIterationFailedConvergence(5)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(nx, "pagerank", flaky)
    result = study_network(["2024-01-01", "2024-04-01"], universe=pd.DataFrame())
    folds = result.folds.set_index("fold")
    assert "PageRank" in folds.loc["2024-01-01", "error"]
    assert folds.loc["2024-01-01", "n_nodes"] == 4
    assert folds.loc["2024-04-01", "error"] == ""
    assert folds.loc["2024-04-01", "n_edges"] == 2
    assert set(result.nodes["fold"]) == {"2024-04-01"}


def test_study_source_outside_fold_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fuente fuera de fold.kept tambien es error de coherencia."""
    _patch(monkeypatch, {"2024-01-01": _edges([("Z", "A", 0.3)])})
    with pytest.raises(NetworkConsistencyError, match="Z"):
        study_network(["2024-01-01"], universe=pd.DataFrame())


def test_study_all_folds_error_gives_empty_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si todos los folds fallan, nodos y lideres vacios con columnas y folds anotados."""
    _patch(monkeypatch, {"2024-01-01": ValueError("x")})
    result = study_network(["2024-01-01"], universe=pd.DataFrame())
    assert result.nodes.empty and list(result.nodes.columns) == NODE_COLUMNS
    assert result.leaders.empty and list(result.leaders.columns) == LEADER_COLUMNS
    assert result.folds["error"].tolist() == ["x"]


def test_study_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dos ejecuciones con las mismas entradas dan tablas identicas."""
    star = _edges([("C", "A", 0.3), ("C", "B", 0.3), ("A", "B", 0.2)])
    _patch(monkeypatch, {"2024-01-01": star})
    a = study_network(["2024-01-01"], universe=pd.DataFrame())
    b = study_network(["2024-01-01"], universe=pd.DataFrame())
    pd.testing.assert_frame_equal(a.nodes, b.nodes)
    pd.testing.assert_frame_equal(a.folds, b.folds)
    pd.testing.assert_frame_equal(a.leaders, b.leaders)


def test_write_network_tables_exact_columns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Los tres CSV traen exactamente sus columnas y las filas del estudio."""
    _patch(monkeypatch, {"2024-01-01": _edges([("C", "A", 0.3), ("C", "B", 0.3)])})
    result = study_network(["2024-01-01"], universe=pd.DataFrame())
    write_network_tables(result, out_dir=tmp_path)
    nodes = pd.read_csv(tmp_path / "network_nodes.csv")
    folds = pd.read_csv(tmp_path / "network_folds.csv")
    leaders = pd.read_csv(tmp_path / "network_leaders.csv")
    assert list(nodes.columns) == NODE_COLUMNS and len(nodes) == 4
    assert list(folds.columns) == FOLD_COLUMNS and len(folds) == 1
    assert list(leaders.columns) == LEADER_COLUMNS and len(leaders) == 4


def test_cli_negative_top_k_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    """--top-k negativo da 2."""
    monkeypatch.setattr(cli, "study_network", lambda *a, **k: _result())
    assert cli.main(["network-metrics", "--tests", "2024-01-01", "--top-k", "-3"]) == 2


def test_cli_value_error_from_study_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un ValueError del estudio (fallo del trabajo) da 1."""

    def boom(*a: object, **k: object) -> NetworkResult:
        raise ValueError("fallo")

    monkeypatch.setattr(cli, "study_network", boom)
    assert cli.main(["network-metrics", "--tests", "2024-01-01"]) == 1
