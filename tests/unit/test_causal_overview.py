"""Tests de la lógica del cuaderno de descubrimiento causal (MIAX-090)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from miax.graph import FoldGraph, build_fold_graph, save_fold_graph
from miax.graph.fdr import benjamini_hochberg
from miax.graph.fold_graph import CAUSAL_FACTOR, CAUSAL_INTERVAL, CAUSAL_METHOD
from miax.graph.pcmci import pcmci_qvalues, run_pcmci
from miax.utils.folds import WALK_FORWARD_TESTS
from miax.viz import causal_overview as co

F1, F2 = "2025-01-01", "2025-04-01"
SEEDS = range(10)
# Cota fijada antes de ejecutar: con tasa de falsos del 5 % (nominal, holgada frente al corte de
# BH), superar 2 de 10 semillas tiene una probabilidad cercana al 1 %.
MAX_FALSE_SEEDS = 2
Maker = Callable[..., pd.DataFrame]
Edge = tuple[str, str, int]


# --- Juguetes ---------------------------------------------------------------


@pytest.mark.parametrize("maker", [co.chain_panel, co.echo_panel])
def test_toy_panel_index_is_utc_five_minutes_and_reproducible(maker: Maker) -> None:
    """Índice UTC de 5 minutos, columnas A, B, C y mismo resultado con la misma semilla."""
    panel = maker(500)
    assert list(panel.columns) == ["A", "B", "C"]
    assert panel.shape == (500, 3)
    assert str(panel.index.tz) == "UTC"
    assert panel.index[0] == pd.Timestamp("2025-01-01", tz="UTC")
    assert set(panel.index[1:] - panel.index[:-1]) == {pd.Timedelta("5min")}
    pd.testing.assert_frame_equal(panel, maker(500))
    assert not np.allclose(panel.to_numpy(), maker(500, seed=1).to_numpy())


@pytest.mark.parametrize("maker", [co.chain_panel, co.echo_panel])
def test_toy_panel_prefix_does_not_depend_on_future(maker: Maker) -> None:
    """Antifuga: alargar la serie no cambia las primeras filas."""
    pd.testing.assert_frame_equal(maker(1000).iloc[:300], maker(300), check_freq=False)


def test_chain_effects_use_only_previous_bar() -> None:
    """Antifuga: B usa A en t-1 y C usa B (ya con A) en t-1; la primera fila es ruido puro."""
    noise = np.random.default_rng(5).standard_normal((200, 3))
    values = co.chain_panel(200, strength=0.7, seed=5).to_numpy()
    np.testing.assert_array_equal(values[0], noise[0])
    np.testing.assert_allclose(values[:, 0], noise[:, 0])
    np.testing.assert_allclose(values[1:, 1] - 0.7 * values[:-1, 0], noise[1:, 1])
    np.testing.assert_allclose(values[1:, 2] - 0.7 * values[:-1, 1], noise[1:, 2])


def test_echo_effect_uses_only_previous_bar() -> None:
    """Antifuga: C usa solo A en t-1; B es A contemporánea más ruido propio."""
    noise = np.random.default_rng(5).standard_normal((200, 3))
    values = co.echo_panel(200, strength=0.7, common=0.6, seed=5).to_numpy()
    np.testing.assert_array_equal(values[0, 2], noise[0, 2])
    np.testing.assert_allclose(values[:, 0], noise[:, 0])
    np.testing.assert_allclose(values[:, 1], 0.6 * noise[:, 0] + 0.8 * noise[:, 1])
    np.testing.assert_allclose(values[1:, 2] - 0.7 * values[:-1, 0], noise[1:, 2])


@pytest.mark.parametrize("common", [0.8, 0.5])
def test_echo_contemporaneous_correlation_is_common(common: float) -> None:
    """La correlación contemporánea entre A y B es la pedida y B conserva varianza 1."""
    panel = co.echo_panel(common=common)
    assert panel["A"].corr(panel["B"]) == pytest.approx(common, abs=0.02)
    assert panel["B"].var() == pytest.approx(1.0, abs=0.04)


def _edges_of(table: pd.DataFrame, column: str) -> set[tuple[str, str, int]]:
    """Aristas `(source, target, lag)` marcadas en una columna."""
    chosen = table[table[column]]
    return set(zip(chosen["source"], chosen["target"], chosen["lag"], strict=True))


@pytest.mark.parametrize(
    ("maker", "truth", "false_edge"),
    [
        (co.chain_panel, {("A", "B", 1), ("B", "C", 1)}, ("A", "C", 2)),
        (co.echo_panel, {("A", "C", 1)}, ("B", "C", 1)),
    ],
)
def test_toy_default_seed_recovers_truth_and_correlation_adds_false_edge(
    maker: Maker, truth: set[Edge], false_edge: Edge
) -> None:
    """PCMCI da exactamente la verdad (con su dirección) y la correlación añade la arista falsa."""
    table = co.toy_comparison(maker(), tau_max=2)
    assert _edges_of(table, "edge_pcmci") == truth
    assert _edges_of(table, "edge_corr") == truth | {false_edge}


@pytest.mark.parametrize(
    ("maker", "truth", "false_edge"),
    [
        (co.chain_panel, {("A", "B", 1), ("B", "C", 1)}, ("A", "C", 2)),
        (co.echo_panel, {("A", "C", 1)}, ("B", "C", 1)),
    ],
)
def test_toy_over_seeds_rarely_keeps_indirect_edge(
    maker: Maker, truth: set[Edge], false_edge: Edge
) -> None:
    """En 10 semillas PCMCI ve siempre la verdad y la arista falsa casi nunca."""
    pcmci_false = 0
    for seed in SEEDS:
        table = co.toy_comparison(maker(5000, seed=seed), tau_max=2)
        assert truth <= _edges_of(table, "edge_pcmci"), seed
        assert false_edge in _edges_of(table, "edge_corr"), seed
        pcmci_false += false_edge in _edges_of(table, "edge_pcmci")
    assert pcmci_false <= MAX_FALSE_SEEDS


def test_toy_comparison_rows_and_values_match_independent_computation() -> None:
    """Una fila por par ordenado y retardo; corr, q y val coinciden con un cálculo aparte."""
    panel = co.chain_panel(1500)[["C", "A", "B"]]
    table = co.toy_comparison(panel, tau_max=3)
    assert list(table.columns) == co.TOY_COLUMNS
    keys = list(zip(table["source"], table["target"], table["lag"], strict=True))
    assert keys == [(s, t, lag) for s in "CAB" for t in "CAB" if s != t for lag in (1, 2, 3)]

    tests = [
        stats.pearsonr(panel[s].to_numpy()[:-lag], panel[t].to_numpy()[lag:]) for s, t, lag in keys
    ]
    np.testing.assert_allclose(table["corr"], [test.statistic for test in tests])
    expected_q = benjamini_hochberg(np.array([test.pvalue for test in tests]))
    np.testing.assert_allclose(table["q_corr"], expected_q)

    result = run_pcmci(panel, tau_max=3, vol_window=None)
    q_pcmci = pcmci_qvalues(result)
    index = [("CAB".index(s), "CAB".index(t), lag) for s, t, lag in keys]
    np.testing.assert_allclose(table["val_pcmci"], [result.val[i] for i in index])
    np.testing.assert_allclose(table["q_pcmci"], [q_pcmci[i] for i in index])


def test_toy_comparison_alpha_is_an_inclusive_threshold() -> None:
    """El corte `alpha` manda en las dos medidas e incluye la igualdad."""
    panel = co.chain_panel(400, strength=0.05)
    base = co.toy_comparison(panel, tau_max=2)
    for method in ("corr", "pcmci"):
        assert (base[f"edge_{method}"] == (base[f"q_{method}"] <= 0.05)).all()
        cut = float(base[f"q_{method}"].sort_values().iloc[8])
        table = co.toy_comparison(panel, tau_max=2, alpha=cut)
        assert (table[f"edge_{method}"] == (table[f"q_{method}"] <= cut)).all()
        assert table[f"edge_{method}"].sum() >= 9


def test_toy_comparison_keeps_negative_sign() -> None:
    """Con efecto negativo, correlación y PCMCI salen negativos en la dirección correcta."""
    table = co.toy_comparison(co.chain_panel(5000, strength=-0.4), tau_max=2)
    rows = table.set_index(["source", "target", "lag"])
    for key in (("A", "B", 1), ("B", "C", 1)):
        assert rows.loc[key, "corr"] < -0.3
        assert rows.loc[key, "val_pcmci"] < -0.3
    assert rows.loc[("A", "C", 2), "corr"] > 0.1
    assert not rows.loc[("B", "A", 1), "edge_pcmci"]
    assert not rows.loc[("C", "B", 1), "edge_pcmci"]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_toy_comparison_rejects_gaps_and_infinities(bad: float) -> None:
    """Un solo NaN o infinito da `ValueError`."""
    panel = co.chain_panel(100)
    panel.iloc[7, 1] = bad
    with pytest.raises(ValueError, match="huecos ni infinitos"):
        co.toy_comparison(panel, tau_max=1)


# --- Lectura de grafos ------------------------------------------------------


def _graph(
    rows: Sequence[tuple[str, str, float]] = (),
    symbols: Sequence[str] = ("A", "B", "C", "D"),
    test: str = F1,
    params: dict | None = None,
) -> FoldGraph:
    """Grafo causal sintético a partir de tuplas `(source, target, corr)`."""
    corr = np.array([r[2] for r in rows], dtype="float64")
    edges = pd.DataFrame(
        {
            "source": pd.Series([r[0] for r in rows], dtype=str),
            "target": pd.Series([r[1] for r in rows], dtype=str),
            "lag": pd.array([1] * len(rows), dtype="Int64"),
            "weight": np.abs(corr),
            "corr": corr,
            "sign": pd.array(np.sign(corr).astype("int64"), dtype="Int64"),
        }
    )
    start = pd.Timestamp(test, tz="UTC")
    return build_fold_graph(
        edges,
        symbols,
        test_start=start,
        estimation_start=start - pd.DateOffset(years=1),
        estimation_end=start,
        factor=CAUSAL_FACTOR,
        method=CAUSAL_METHOD,
        interval=CAUSAL_INTERVAL,
        params=params,
    )


class _FakeBuild:
    """Sustituto de `build_causal_graphs`: guarda grafos sintéticos y apunta las llamadas."""

    def __init__(self, errors: dict[str, str] | None = None) -> None:
        self.errors = errors or {}
        self.calls: list[tuple[list[str], int, Path]] = []

    def __call__(self, tests: list[str], *, jobs: int, cache_dir: Path) -> pd.DataFrame:
        self.calls.append((list(tests), jobs, cache_dir))
        for test in tests:
            if test not in self.errors:
                save_fold_graph(_graph([("B", "A", 0.2)], test=test), cache_dir=cache_dir)
        return pd.DataFrame({"fold": list(tests), "error": [self.errors.get(t, "") for t in tests]})


def _fake(monkeypatch: pytest.MonkeyPatch, errors: dict[str, str] | None = None) -> _FakeBuild:
    """Instala el sustituto para que ningún test calcule folds reales."""
    fake = _FakeBuild(errors)
    monkeypatch.setattr(co, "build_causal_graphs", fake)
    return fake


def _save(tmp_path: Path, *tests: str) -> None:
    """Deja en disco un grafo previo (arista A -> B) por fold."""
    for test in tests:
        save_fold_graph(_graph([("A", "B", 0.3)], test=test), cache_dir=tmp_path)


def test_load_reads_saved_graphs_without_computing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Con todos los grafos en disco no se calcula nada; por defecto son los folds walk-forward."""
    fake = _fake(monkeypatch)
    _save(tmp_path, *WALK_FORWARD_TESTS)
    graphs = co.load_causal_graphs(cache_dir=tmp_path)
    assert fake.calls == []
    assert [f"{g.test_start:%Y-%m-%d}" for g in graphs] == list(WALK_FORWARD_TESTS)


def test_load_computes_only_missing_and_keeps_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Solo se calculan los que faltan, con `jobs` y `cache_dir`; salida en el orden pedido."""
    fake = _fake(monkeypatch)
    _save(tmp_path, F1)
    graphs = co.load_causal_graphs((F2, F1), jobs=3, cache_dir=tmp_path)
    assert fake.calls == [([F2], 3, tmp_path)]
    assert [f"{g.test_start:%Y-%m-%d}" for g in graphs] == [F2, F1]
    assert graphs[0].to_edges()["source"].tolist() == ["B"]
    assert graphs[1].to_edges()["source"].tolist() == ["A"]


def test_load_recompute_rebuilds_all(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Con `recompute` se calculan todos y se leen los nuevos."""
    fake = _fake(monkeypatch)
    _save(tmp_path, F1, F2)
    graphs = co.load_causal_graphs((F1, F2), recompute=True, cache_dir=tmp_path)
    assert fake.calls == [([F1, F2], 1, tmp_path)]
    assert [g.to_edges()["source"].tolist() for g in graphs] == [["B"], ["B"]]


def test_load_partial_failure_raises_with_fold_and_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Un fold que falla da `ValueError` aunque haya un grafo antiguo en disco."""
    _fake(monkeypatch, errors={F2: "sin velas"})
    _save(tmp_path, F2)
    with pytest.raises(ValueError, match="RECOMPUTE=True") as info:
        co.load_causal_graphs((F1, F2), recompute=True, cache_dir=tmp_path)
    assert f"{F2}: sin velas" in str(info.value)
    assert F1 not in str(info.value)


# --- Resumen y líderes ------------------------------------------------------


def test_summary_of_hand_made_graph() -> None:
    """Cifras calculadas a mano; aisladas (E, F) distinto de sin entrantes (A, E, F)."""
    graph = _graph(
        [("A", "B", 0.5), ("A", "C", -0.1), ("A", "D", 0.2)],
        symbols=("A", "B", "C", "D", "E", "F"),
        params={"dropped": ["X"], "factor_excluded": ["PEPE", "SHIB"]},
    )
    table = co.causal_graph_summary([graph])
    assert list(table.columns) == co.SUMMARY_COLUMNS
    row = table.iloc[0]
    assert row["fold"] == F1
    assert (row["n_nodes"], row["n_dropped"], row["n_edges"]) == (6, 1, 3)
    assert row["density"] == pytest.approx(3 / 30)
    assert (row["n_isolated"], row["n_without_in"]) == (2, 3)
    assert row["median_weight"] == pytest.approx(0.2)
    assert row["positive_share"] == pytest.approx(2 / 3)
    assert row["factor_excluded"] == "PEPE, SHIB"


def test_summary_empty_and_single_node_graphs() -> None:
    """Sin aristas, peso y signo son NaN; con un nodo la densidad es 0; una fila por fold."""
    table = co.causal_graph_summary([_graph(test=F2), _graph(symbols=("A",), test=F1)])
    assert table["fold"].tolist() == [F2, F1]
    assert table["n_edges"].tolist() == [0, 0]
    assert table["density"].tolist() == [0.0, 0.0]
    assert table["n_isolated"].tolist() == [4, 1]
    assert table["n_without_in"].tolist() == [4, 1]
    assert table["n_dropped"].tolist() == [0, 0]
    assert table["factor_excluded"].tolist() == ["", ""]
    assert table[["median_weight", "positive_share"]].isna().all().all()
    empty = co.causal_graph_summary([])
    assert empty.empty and list(empty.columns) == co.SUMMARY_COLUMNS


def test_leaders_order_ties_top_and_no_outgoing() -> None:
    """Orden por fuerza de |peso|, empate por nombre, sin salidas fuera y `top` por fold."""
    rows = [
        ("B", "A", 0.6),
        ("C", "A", -0.7),
        ("A", "B", 0.3),
        ("A", "C", -0.3),
        ("D", "A", 0.1),
    ]
    graph = _graph(rows, symbols=("E", "D", "C", "B", "A"))
    table = co.causal_leaders([graph], top=10)
    assert list(table.columns) == co.LEADER_COLUMNS
    assert table["symbol"].tolist() == ["C", "A", "B", "D"]
    assert table["rank"].tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(table["out_strength"], [0.7, 0.6, 0.6, 0.1])
    assert table["out_degree"].tolist() == [1, 2, 1, 1]
    assert table["in_degree"].tolist() == [1, 3, 1, 0]

    two = co.causal_leaders([graph, _graph([("D", "A", 0.2)], test=F2)])
    assert two["fold"].tolist() == [F1, F1, F1, F2]
    assert two["rank"].tolist() == [1, 2, 3, 1]
    assert two["symbol"].tolist() == ["C", "A", "B", "D"]


def test_leaders_of_empty_graph() -> None:
    """Un grafo sin aristas no tiene líderes."""
    table = co.causal_leaders([_graph()])
    assert table.empty and list(table.columns) == co.LEADER_COLUMNS


# --- Cuadre de fuentes ------------------------------------------------------


def _sources() -> dict:
    """Caso coherente de dos folds: tabla de pares, indirectas, sus pares y grafos.

    D -> B está en el grafo pero sin contraste en la tabla (`untested`): no cuenta.
    """
    pairs, folds, steps, graphs = [], [], [], []
    for fold, extra in ((F1, False), (F2, True)):
        rows = [
            ("A", "B", "survives", 0.3),
            ("C", "D", "new", -0.2),
            ("B", "C", "dropped", 0.01),
            ("D", "A", "none", 0.0),
            ("D", "B", "untested", np.nan),
        ]
        edges = [("A", "B", 0.3), ("C", "D", -0.2), ("D", "B", 0.15)]
        if extra:
            rows.append(("B", "D", "new", 0.25))
            edges.append(("B", "D", 0.25))
        pairs += [(fold, *row) for row in rows]
        folds.append((fold, 2.0, 1.0, 3.0 if extra else 2.0))
        steps += [
            (fold, 0.001, "survives"),
            (fold, 0.05, "dropped"),
            (fold, 0.5, "none"),
            (fold, 0.9, "new"),
        ]
        graphs.append(_graph(edges, test=fold))
    return {
        "pairs": pd.DataFrame(pairs, columns=["fold", "source", "target", "status", "val_pcmci"]),
        "indirect_folds": pd.DataFrame(folds, columns=["fold", "n_simple", "n_drop", "n_pcmci"]),
        "indirect_pairs": pd.DataFrame(steps, columns=["fold", "q_simple", "status"]),
        "graphs": graphs,
    }


def _pair_row(sources: dict, fold: str, source: str, target: str) -> int:
    """Posición de un par en la tabla de pares."""
    table = sources["pairs"]
    mask = (table["fold"] == fold) & (table["source"] == source) & (table["target"] == target)
    return int(table.index[mask][0])


def _add_step(sources: dict, fold: str, q: float, status: str) -> None:
    """Añade una fila a los pares de indirectas."""
    sources["indirect_pairs"].loc[len(sources["indirect_pairs"])] = [fold, q, status]


def _problem(sources: dict, **kwargs: float) -> str:
    """Mensaje del `ValueError` del cuadre."""
    with pytest.raises(ValueError) as info:
        co.check_causal_sources(**sources, **kwargs)
    return str(info.value)


def test_check_good_case_returns_counts() -> None:
    """Fuentes coherentes: recuentos por fold, enteros y sin contar el par `untested`."""
    table = co.check_causal_sources(**_sources())
    assert list(table.columns) == co.CHECK_COLUMNS
    assert table["fold"].tolist() == [F1, F2]
    expected = {
        "n_simple_pairs": [2, 2],
        "n_simple_indirect": [2, 2],
        "n_drop_pairs": [1, 1],
        "n_drop_indirect": [1, 1],
        "n_pcmci_pairs": [2, 3],
        "n_pcmci_indirect": [2, 3],
        "n_edges_graph": [3, 4],
        "n_edges_differ": [0, 0],
        "n_simple_q": [2, 2],
        "n_drop_status": [1, 1],
    }
    for column, values in expected.items():
        assert table[column].tolist() == values, column
        assert table[column].dtype == "int64", column
    assert table["max_corr_gap"].tolist() == [0.0, 0.0]


def test_check_accepts_dates_as_fold() -> None:
    """La columna `fold` puede venir como fecha y no como texto."""
    sources = _sources()
    for name in ("pairs", "indirect_folds", "indirect_pairs"):
        sources[name]["fold"] = sources[name]["fold"].map(dt.date.fromisoformat)
    assert co.check_causal_sources(**sources)["fold"].tolist() == [F1, F2]


def test_check_without_causal_edges_has_zero_gap() -> None:
    """Sin aristas comunes el hueco máximo es 0."""
    sources = {
        "pairs": pd.DataFrame(
            [(F1, "A", "B", "none", 0.0)],
            columns=["fold", "source", "target", "status", "val_pcmci"],
        ),
        "indirect_folds": pd.DataFrame(
            [(F1, 0, 0, 0)], columns=["fold", "n_simple", "n_drop", "n_pcmci"]
        ),
        "indirect_pairs": pd.DataFrame([(F1, 0.9, "none")], columns=["fold", "q_simple", "status"]),
        "graphs": [_graph()],
    }
    assert co.check_causal_sources(**sources)["max_corr_gap"].tolist() == [0.0]


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("pairs", "tabla de pares"),
        ("indirect_folds", "tabla de indirectas"),
        ("indirect_pairs", "pares de indirectas"),
        ("graphs", "grafos guardados"),
    ],
)
def test_check_fold_missing_in_one_source(source: str, name: str) -> None:
    """Un fold ausente en cualquier fuente se nombra junto a la fuente."""
    sources = _sources()
    if source == "graphs":
        sources[source] = sources[source][:1]
    else:
        sources[source] = sources[source][sources[source]["fold"] != F2]
    message = _problem(sources)
    assert f"{F2}: falta en {name}" in message
    assert "RECOMPUTE=True" in message
    assert F1 not in message


@pytest.mark.parametrize("column", ["n_simple", "n_drop", "n_pcmci"])
def test_check_count_mismatch_between_pairs_and_indirect(column: str) -> None:
    """Cada recuento distinto entre tabla de pares e indirectas se nombra con su fold."""
    sources = _sources()
    sources["indirect_folds"].loc[1, column] += 1
    # La tabla de pares de indirectas acompaña, para aislar el descuadre.
    if column == "n_simple":
        _add_step(sources, F2, 0.01, "none")
    if column == "n_drop":
        _add_step(sources, F2, 0.5, "dropped")
    message = _problem(sources)
    assert f"{F2}: no cuadra ({column})" in message
    assert F1 not in message


@pytest.mark.parametrize("column", ["n_simple", "n_drop", "n_pcmci"])
def test_check_nan_count_is_a_mismatch(column: str) -> None:
    """Un recuento NaN (fold con error) descuadra."""
    sources = _sources()
    sources["indirect_folds"].loc[1, column] = np.nan
    message = _problem(sources)
    assert f"{F2}: no cuadra ({column}" in message


def test_check_nan_weight_is_a_mismatch() -> None:
    """Un `val_pcmci` NaN en una arista causal descuadra aunque las demás coincidan."""
    sources = _sources()
    sources["pairs"].loc[_pair_row(sources, F2, "C", "D"), "val_pcmci"] = np.nan
    assert f"{F2}: no cuadra (pesos distintos" in _problem(sources)


@pytest.mark.parametrize("value", [0.301, 0.299, -0.3])
def test_check_weight_above_tolerance(value: float) -> None:
    """Peso mayor, menor o con signo cambiado por encima de la tolerancia: error."""
    sources = _sources()
    sources["pairs"].loc[_pair_row(sources, F1, "A", "B"), "val_pcmci"] = value
    assert f"{F1}: no cuadra (pesos distintos" in _problem(sources)


def test_check_weight_within_tolerance_passes() -> None:
    """Por debajo de la tolerancia (o justo en ella) pasa y se informa el máximo."""
    sources = _sources()
    sources["pairs"].loc[_pair_row(sources, F1, "A", "B"), "val_pcmci"] = 0.3 + 1e-8
    table = co.check_causal_sources(**sources)
    assert table["max_corr_gap"].tolist() == pytest.approx([1e-8, 0.0])
    sources["pairs"].loc[_pair_row(sources, F1, "A", "B"), "val_pcmci"] = 0.3 + 0.125
    gap = (0.3 + 0.125) - 0.3
    assert co.check_causal_sources(**sources, corr_tol=gap)["max_corr_gap"].iloc[0] == gap


def test_check_edge_only_in_graph() -> None:
    """Una arista del grafo que no está en la tabla se cuenta."""
    sources = _sources()
    sources["graphs"][0] = _graph(
        [("A", "B", 0.3), ("C", "D", -0.2), ("D", "B", 0.15), ("A", "C", 0.1)]
    )
    assert f"{F1}: no cuadra (1 aristas distintas" in _problem(sources)


def test_check_edge_only_in_table() -> None:
    """Una arista causal de la tabla que no está en el grafo se cuenta."""
    sources = _sources()
    sources["pairs"].loc[_pair_row(sources, F1, "D", "A"), "status"] = "new"
    sources["indirect_folds"].loc[0, "n_pcmci"] = 3
    assert f"{F1}: no cuadra (1 aristas distintas" in _problem(sources)


def test_check_reversed_direction() -> None:
    """Una arista con la dirección invertida son dos aristas distintas."""
    sources = _sources()
    row = _pair_row(sources, F1, "C", "D")
    sources["pairs"].loc[row, ["source", "target"]] = ["D", "C"]
    assert f"{F1}: no cuadra (2 aristas distintas" in _problem(sources)


def test_check_indirect_pairs_incoherent_q() -> None:
    """Los q de los pares de indirectas deben dar `n_simple`, con el corte `alpha`."""
    sources = _sources()
    message = _problem(sources, alpha=0.01)
    assert f"{F1}: no cuadra (n_simple entre las dos tablas de indirectas)" in message
    assert F2 in message


def test_check_indirect_pairs_incoherent_status() -> None:
    """Las caídas de los pares de indirectas deben dar `n_drop`."""
    sources = _sources()
    _add_step(sources, F2, 0.5, "dropped")
    message = _problem(sources)
    assert f"{F2}: no cuadra (n_drop entre las dos tablas de indirectas)" in message
    assert F1 not in message


@pytest.mark.parametrize(
    ("source", "match"),
    [
        ("pairs", "filas repetidas"),
        ("indirect_folds", "repetidos en la tabla de indirectas"),
        ("graphs", "repetidos en los grafos"),
    ],
)
def test_check_duplicates(source: str, match: str) -> None:
    """Folds o pares duplicados dan `ValueError`."""
    sources = _sources()
    if source == "graphs":
        sources[source] = [*sources[source], sources[source][0]]
    else:
        sources[source] = pd.concat([sources[source], sources[source].iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match=match):
        co.check_causal_sources(**sources)


def test_check_without_folds() -> None:
    """Sin ningún fold en ninguna fuente no se da por bueno."""
    sources = _sources()
    for name in ("pairs", "indirect_folds", "indirect_pairs"):
        sources[name] = sources[name].iloc[:0]
    sources["graphs"] = []
    with pytest.raises(ValueError, match="ningún fold"):
        co.check_causal_sources(**sources)
