"""Estabilidad por categoria (MIAX-095): datos sinteticos, sin red ni cache real."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as eval_cli
import miax.eval.category_study as cs
import miax.eval.graph_windows as gw
from miax.graph.contract import FoldGraph, save_fold_graph
from miax.ingest.universe import load_universe

INTERVALS = {"pcmci": "5m", "lead_lag": "1m"}
L1 = "ABCDE"
MEME = "VWXYZ"
COINS = L1 + MEME
CATEGORIES = {**dict.fromkeys(L1, "l1"), **dict.fromkeys(MEME, "meme")}
ENDS = [f"{d:%Y-%m-%d}" for d in pd.date_range("2024-07-01", "2025-06-01", freq="MS")]
TOTALS = ["n_a", "n_b", "n_shared", "expected_shared", "max_shared"]


@pytest.fixture(autouse=True)
def _never_read_the_real_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La carpeta por defecto de los grafos apunta a `tmp_path`."""
    monkeypatch.setattr(gw, "GRAPH_DIR", str(tmp_path / "graphs"))


def _graph(
    mask: np.ndarray,
    end: str,
    *,
    symbols: str = COINS,
    method: str = "pcmci",
    window: int | None = 3,
) -> FoldGraph:
    """Grafo desde una mascara booleana de aristas."""
    corr = np.where(mask, 0.3, 0.0)
    stop = pd.Timestamp(end, tz="UTC")
    return FoldGraph(
        tuple(symbols),
        np.abs(corr),
        corr,
        mask.astype(np.int64),
        stop,
        stop - pd.DateOffset(months=window or 3),
        stop,
        gw.CAUSAL_FACTOR,
        method,
        INTERVALS[method],
        {} if window is None else {"window_months": window},
    )


def _mask(edges: str, symbols: str = COINS) -> np.ndarray:
    """Mascara desde "AB CD" (fila adelanta a columna)."""
    mask = np.zeros((len(symbols), len(symbols)), dtype=bool)
    for pair in edges.split():
        mask[symbols.index(pair[0]), symbols.index(pair[1])] = True
    return mask


def _chain(
    ends: list[str] = ENDS,
    *,
    seed: int = 1,
    method: str = "pcmci",
    keep_l1: float = 0.6,
    keep_meme: float = 0.6,
) -> list[FoldGraph]:
    """Cadena mensual: cada arista sale con probabilidad que depende de una parte fija."""
    rng = np.random.default_rng(seed)
    base = rng.random((10, 10)) < 0.45
    keep = np.array([keep_l1] * 5 + [keep_meme] * 5)
    graphs = []
    for end in ends:
        noise = rng.random((10, 10)) < 0.45
        mask = np.where(rng.random((10, 10)) < keep, base, noise)
        np.fill_diagonal(mask, False)
        graphs.append(_graph(mask, end, method=method))
    return graphs


def _rows(
    values: Callable[[int, int], tuple[float, float, float, float, float]],
    *,
    coins: dict[str, int] | None = None,
    n_dates: int = 9,
    method: str = "pcmci",
    cells: int = 20,
) -> pd.DataFrame:
    """Filas moneda-fecha; `values(moneda, fecha)` da los cinco totales."""
    coins = coins or {"l1": 6, "meme": 6}
    dates = pd.date_range("2024-07-01", periods=n_dates, freq="MS", tz="UTC")
    records = []
    for category, count in coins.items():
        for coin in range(count):
            for index, end in enumerate(dates):
                records.append(
                    {
                        "method": method,
                        "end_a": end,
                        "end_b": end + pd.DateOffset(months=3),
                        "symbol": f"{category}{coin:02d}",
                        "category": category,
                        "cells": cells,
                        **dict(zip(TOTALS, values(coin, index), strict=True)),
                    }
                )
    return pd.DataFrame(records, columns=cs.ROW_COLUMNS)


def _universe(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["period_start", "period_end", "symbol", "category"])
    for name in ("period_start", "period_end"):
        frame[name] = pd.to_datetime(frame[name], utc=True)
    return frame


def _ours() -> pd.DataFrame:
    return _universe([("2023-01-01", "2026-01-01", s, c) for s, c in CATEGORIES.items()])


# --- parejas de ventanas ---


def test_pairs_are_one_window_apart_and_share_no_data() -> None:
    """Antifuga: `b` empieza donde acaba `a`, aunque haya grafos cada mes."""
    rows = cs.coin_date_overlaps(_chain(), CATEGORIES)
    got = sorted(set(zip(rows["end_a"], rows["end_b"], strict=True)))
    expected = [
        (pd.Timestamp(a, tz="UTC"), pd.Timestamp(a, tz="UTC") + pd.DateOffset(months=3))
        for a in ENDS[:-3]
    ]
    assert got == expected
    for end_a, end_b in got:
        assert end_b - pd.DateOffset(months=3) >= end_a
    assert list(rows.columns) == cs.ROW_COLUMNS
    assert len(rows) == len(expected) * 10
    assert (rows["max_shared"] == rows[["n_a", "n_b"]].min(axis=1)).all()


def test_first_start_applies_to_both_windows() -> None:
    """La primera ventana empieza en `first_start` o despues, no solo la segunda."""
    rows = cs.coin_date_overlaps(_chain(), CATEGORIES, first_start="2024-06-01")
    # `a` acaba en 2024-09 (empieza en 2024-06); la de 2024-07 empieza en abril y queda fuera.
    assert rows["end_a"].min() == pd.Timestamp("2024-09-01", tz="UTC")
    aware = cs.coin_date_overlaps(
        _chain(), CATEGORIES, first_start=pd.Timestamp("2024-06-01", tz="UTC")
    )
    pd.testing.assert_frame_equal(rows, aware)
    later = cs.coin_date_overlaps(_chain(), CATEGORIES, first_start="2024-06-02")
    assert later["end_a"].min() == pd.Timestamp("2024-10-01", tz="UTC")


def test_missing_link_drops_only_its_pairs() -> None:
    """Sin el grafo de 2024-10 faltan las parejas que lo usan y no se salta a otro."""
    chain = [g for g in _chain() if g.estimation_end != pd.Timestamp("2024-10-01", tz="UTC")]
    rows = cs.coin_date_overlaps(chain, CATEGORIES)
    ends = sorted({f"{d:%Y-%m}" for d in rows["end_a"]})
    assert ends == ["2024-08", "2024-09", "2024-11", "2024-12", "2025-01", "2025-02", "2025-03"]
    assert ((rows["end_b"] - rows["end_a"]).dt.days < 93).all()


def test_pairs_never_cross_methods_and_order_does_not_matter() -> None:
    """Cada metodo se empareja consigo mismo; la entrada desordenada da lo mismo."""
    graphs = _chain(ENDS[:4]) + _chain(ENDS[:4], method="lead_lag", seed=2)
    rows = cs.coin_date_overlaps(graphs[::-1], CATEGORIES)
    assert rows["method"].value_counts().to_dict() == {"pcmci": 10, "lead_lag": 10}


@pytest.mark.parametrize("window", [6, None])
def test_pairs_reject_mixed_or_missing_window(window: int | None) -> None:
    """Ventanas mezcladas o sin `window_months`."""
    graphs = _chain(ENDS[:4]) + [_graph(_mask("AB"), "2025-01-01", window=window)]
    with pytest.raises(ValueError, match="window_months"):
        cs.coin_date_overlaps(graphs, CATEGORIES)


@pytest.mark.parametrize("graphs", [[], [_graph(_mask("AB"), "2025-01-01")]])
def test_no_pairs_raises(graphs: list[FoldGraph]) -> None:
    """Sin grafos o con uno solo."""
    with pytest.raises(ValueError, match="no hay parejas"):
        cs.coin_date_overlaps(graphs, CATEGORIES)


def test_coin_without_category_raises() -> None:
    """Falta la categoria de una moneda."""
    partial = {s: c for s, c in CATEGORIES.items() if s != "C"}
    with pytest.raises(ValueError, match="sin categoria: C"):
        cs.coin_date_overlaps(_chain(), partial)


def test_within_and_coins_without_cells_are_dropped() -> None:
    """Una moneda sola en su categoria no tiene parejas posibles en `within`."""
    categories = {**CATEGORIES, "A": "solo"}
    rows = cs.coin_date_overlaps(_chain(), categories, side="within")
    assert "A" not in set(rows["symbol"])
    assert set(rows.loc[rows["category"] == "l1", "cells"]) == {3}
    assert set(rows.loc[rows["category"] == "meme", "cells"]) == {4}


# --- categorias ---


def test_universe_categories_by_period() -> None:
    """Solo cuentan los periodos que tocan `[start, end)`."""
    universe = _universe(
        [
            ("2024-01-01", "2024-04-01", "A", "meme"),
            ("2024-04-01", "2024-07-01", "A", "l1"),
            ("2024-07-01", "2024-10-01", "A", "l1"),
            ("2024-07-01", "2024-10-01", "B", "meme"),
            ("2024-10-01", "2025-01-01", "A", "defi"),
        ]
    )
    start, end = pd.Timestamp("2024-04-01", tz="UTC"), pd.Timestamp("2024-10-01", tz="UTC")
    assert cs.universe_categories(universe, start, end) == {"A": "l1", "B": "meme"}
    day = pd.Timedelta(days=1)
    for bounds in ((start - day, end), (start, end + day)):
        with pytest.raises(ValueError, match="mas de una categoria.*A"):
            cs.universe_categories(universe, *bounds)


def test_frozen_universe_has_no_category_changes_in_the_study() -> None:
    """Afirmacion del plan sobre `configs/universe.yaml`: ninguna cambia en 2021T2-2025T4."""
    categories = cs.universe_categories(
        load_universe(),
        pd.Timestamp("2021-04-01", tz="UTC"),
        pd.Timestamp("2026-01-01", tz="UTC"),
    )
    assert {"l1", "meme"} <= set(categories.values())


# --- medidas ---


def _hand_graphs() -> list[FoldGraph]:
    """Dos grafos: A recibe 1 y 1 (comparte 1); B recibe 4 y 2 (comparte 1)."""
    symbols = "ABCDEF"
    first = _graph(_mask("BA AB CB DB EB", symbols), "2024-07-01", symbols=symbols)
    second = _graph(_mask("BA AB FB", symbols), "2024-10-01", symbols=symbols)
    return [first, second]


def test_measures_use_sums_not_mean_of_ratios() -> None:
    """Valores a mano con las sumas de la categoria."""
    categories = {"A": "l1", "B": "l1", **dict.fromkeys("CDEF", "meme")}
    table = cs.category_stability(_hand_graphs(), categories, n_boot=20)
    assert list(table.columns) == cs.CATEGORY_COLUMNS
    row = table.set_index("category").loc["l1"]
    assert (row["n_symbols"], row["n_coin_dates"]) == (2, 2)
    assert (row["n_edges_a"], row["n_edges_b"], row["n_shared"]) == (5, 3, 2)
    assert row["retention"] == pytest.approx(2 / 5)
    assert row["jaccard"] == pytest.approx(1 / 3)
    # azar = 1/5 + 8/5 = 1.8 -> 1.8 / 6.2.
    assert row["jaccard_chance"] == pytest.approx(9 / 31)
    assert row["jaccard_excess"] == pytest.approx(2 / 33)
    # maximo repetible = min(1,1) + min(4,2) = 3.
    assert row["overlap_kappa"] == pytest.approx((2 - 1.8) / (3 - 1.8))
    assert bool(row["few"])
    assert np.isnan(row[["ci_low", "wide_ci_high", "kappa_ci_low"]].astype(float)).all()
    empty = table.set_index("category").loc["meme"]
    assert empty["n_edges_a"] == 0
    assert np.isnan(empty["jaccard_excess"]) and np.isnan(empty["overlap_kappa"])


@pytest.mark.parametrize(
    "totals",
    [
        (5, 5, 5, 5.0, 5),  # la moneda recibe todas las posibles: sin margen
        (3, 3, 2, 2.0 - 1e-12, 2),  # margen de puro redondeo
        (0, 0, 0, 0.0, 0),
    ],
)
def test_kappa_is_nan_without_room(totals: tuple) -> None:
    """Denominador nulo o negativo."""
    assert np.isnan(cs._measures(np.array(totals))["overlap_kappa"])


def test_kappa_ends_of_the_scale() -> None:
    """1 es todo lo posible y 0 el azar."""
    assert cs._measures(np.array([4, 2, 2, 0.4, 2]))["overlap_kappa"] == pytest.approx(1)
    assert cs._measures(np.array([4, 2, 0.4, 0.4, 2]))["overlap_kappa"] == pytest.approx(0)


@pytest.mark.parametrize(("n_coins", "edges", "few"), [(4, 5, False), (3, 10, True), (4, 4, True)])
def test_few_limits(n_coins: int, edges: int, few: bool) -> None:
    """Limite exacto: 4 monedas y 20 aristas en la primera ventana (la segunda no cuenta)."""
    rows = _rows(lambda c, d: (edges, 30, 2, 1.0, 3), coins={"l1": n_coins}, n_dates=1)
    row, samples, wide = cs._summaries(rows, 30, 0)["pcmci", "l1"]
    assert row["few"] is few
    for drawn in (samples, wide):
        assert np.isnan(drawn["jaccard_excess"]).all() == few
    assert np.isnan(row["ci_low"]) == few and np.isnan(row["kappa_wide_ci_high"]) == few


def test_n_boot_must_be_positive() -> None:
    """Sin remuestreos no hay intervalo."""
    with pytest.raises(ValueError, match="n_boot"):
        cs.category_stability(_chain(), CATEGORIES, n_boot=0)


# --- intervalos ---


def test_date_weights_are_circular_blocks() -> None:
    """Cada remuestreo es suma de bloques circulares de 3 y suma el numero de fechas."""
    weights = cs._date_weights(9, 3, 2000, np.random.default_rng(0))
    assert (weights.sum(axis=1) == 9).all()
    blocks = [sum(np.eye(9, dtype=int)[(s + i) % 9] for i in range(3)) for s in range(9)]
    possible = {tuple(a + b + c) for a in blocks for b in blocks for c in blocks}
    assert {tuple(w) for w in weights} <= possible
    # Circular: ninguna fecha de los extremos sale menos que las demas.
    assert weights.mean(axis=0) == pytest.approx(np.ones(9), abs=0.1)
    assert (cs._date_weights(3, 3, 50, np.random.default_rng(0)) == 1).all()
    assert (cs._date_weights(7, 3, 50, np.random.default_rng(0)).sum(axis=1) == 7).all()


def test_date_cube_missing_coin_date_is_zero() -> None:
    """La fecha que falta aporta 0."""
    rows = _rows(lambda c, d: (c + 1, d + 1, 1, 0.5, 1), coins={"l1": 2}, n_dates=3)
    dates = pd.Index(rows["end_a"].unique())
    cube = cs._date_cube(rows.drop(index=1), dates)
    assert cube.shape == (2, 3, 5)
    assert (cube[0, 1] == 0).all()
    assert cube[1, 1].tolist() == [2, 2, 1, 0.5, 1]


def _summary(rows: pd.DataFrame, category: str = "l1", seed: int = 3) -> dict:
    return cs._summaries(rows, 300, seed)["pcmci", category][0]


def test_coin_interval_resamples_whole_coins() -> None:
    """Monedas identicas que solo varian entre fechas: el intervalo de monedas no tiene ancho."""
    rows = _rows(lambda c, d: (10, 10, 1 + (d >= 4) * 7, 5.0, 10))
    row = _summary(rows)
    assert row["ci_high"] - row["ci_low"] < 1e-12
    assert row["kappa_ci_high"] - row["kappa_ci_low"] < 1e-12
    assert row["wide_ci_high"] - row["wide_ci_low"] > 0.05
    assert row["kappa_wide_ci_high"] - row["kappa_wide_ci_low"] > 0.05


def test_wide_interval_also_resamples_coins() -> None:
    """Fechas identicas y monedas distintas: los dos intervalos tienen un ancho parecido."""
    rows = _rows(lambda c, d: (10, 10, 1 + c, 2.0, 10))
    row = _summary(rows)
    coin, wide = row["ci_high"] - row["ci_low"], row["wide_ci_high"] - row["wide_ci_low"]
    assert coin > 0.1
    assert wide == pytest.approx(coin, rel=0.15)
    assert row["ci_low"] < row["jaccard_excess"] < row["ci_high"]
    assert row["kappa_ci_low"] < row["overlap_kappa"] < row["kappa_ci_high"]


def test_wide_blocks_are_shared_by_both_categories() -> None:
    """Dos categorias identicas que solo varian en el tiempo: la diferencia es siempre 0."""
    rows = _rows(lambda c, d: (10, 10, 1 + d, 2.0, 10))
    summaries = cs._summaries(rows, 200, 0)
    l1, meme = summaries["pcmci", "l1"][2], summaries["pcmci", "meme"][2]
    for name in cs.MEASURES:
        assert l1[name].std() > 0.01
        assert np.abs(l1[name] - meme[name]).max() < 1e-12


def test_block_length_follows_the_window() -> None:
    """Con 3 fechas y ventana de 3 meses todos los bloques son el periodo entero."""
    rows = _rows(lambda c, d: (10, 10, 1 + 3 * d, 2.0, 10), n_dates=3)
    row = _summary(rows)
    assert row["wide_ci_high"] - row["wide_ci_low"] < 1e-12
    rows["end_b"] = rows["end_a"] + pd.DateOffset(months=1)
    short = _summary(rows)
    assert short["wide_ci_high"] - short["wide_ci_low"] > 0.05


def test_intervals_are_deterministic_and_independent_of_order() -> None:
    """Misma semilla, mismo resultado."""
    graphs = _chain() + _chain(method="lead_lag", seed=5)
    first = cs.category_contrast(graphs, CATEGORIES, n_boot=100)
    pd.testing.assert_frame_equal(first, cs.category_contrast(graphs, CATEGORIES, n_boot=100))
    table = cs.category_stability(graphs, CATEGORIES, n_boot=100)
    key = ["method", "category"]
    pd.testing.assert_frame_equal(
        table, cs.category_stability(graphs[::-1], CATEGORIES, n_boot=100)
    )
    # Sin el otro metodo cada fila no cambia.
    alone = cs.category_stability(graphs[: len(ENDS)], CATEGORIES, n_boot=100)
    pd.testing.assert_frame_equal(alone, table[table["method"] == "pcmci"].reset_index(drop=True))
    # Renombrar una categoria para que ordene antes no mueve a la otra.
    renamed = {s: ("aaa" if c == "meme" else c) for s, c in CATEGORIES.items()}
    other = cs.category_stability(graphs, renamed, n_boot=100)
    pd.testing.assert_frame_equal(
        table[table["category"] == "l1"].set_index(key),
        other[other["category"] == "l1"].set_index(key),
    )
    changed = cs.category_stability(graphs, CATEGORIES, n_boot=100, seed=1)
    assert not np.allclose(changed["ci_low"], table["ci_low"])
    assert not np.allclose(changed["wide_ci_low"], table["wide_ci_low"])


def test_category_order_in_the_data_does_not_matter() -> None:
    """Barajar las filas no cambia nada."""
    rows = _rows(lambda c, d: (10, 10, 1 + (c + d) % 7, 2.0, 10))
    shuffled = rows.sample(frac=1, random_state=0)
    for name in ("ci_low", "ci_high", "wide_ci_low", "wide_ci_high"):
        assert _summary(rows)[name] == pytest.approx(_summary(shuffled)[name])


# --- contraste y regla de los dos ---


@pytest.mark.parametrize(
    ("bounds", "verdict", "firm"),
    [
        ((0.1, 0.3, 0.05, 0.4), "mas estables", True),
        ((-0.3, -0.1, -0.4, -0.05), "menos estables", True),
        ((0.1, 0.3, -0.05, 0.4), "indicio, no concluyente", False),
        ((-0.3, -0.1, -0.4, 0.05), "indicio, no concluyente", False),
        ((0.1, 0.3, -0.4, -0.1), "indicio, no concluyente", False),
        ((0.1, 0.3, np.nan, np.nan), "indicio, no concluyente", False),
        ((-0.1, 0.1, 0.05, 0.4), "no se ve diferencia", False),
        ((0.0, 0.3, 0.0, 0.4), "no se ve diferencia", False),
        ((-0.3, 0.0, -0.4, 0.0), "no se ve diferencia", False),
        ((np.nan, np.nan, np.nan, np.nan), "sin intervalo", False),
    ],
)
def test_two_interval_rule(bounds: tuple, verdict: str, firm: bool) -> None:
    """Los veredictos y `firm`, con sus bordes."""
    assert cs._decide(*bounds) == verdict
    assert cs._is_firm(*bounds) is firm


@pytest.mark.parametrize(
    ("keep", "verdict", "sign"),
    [((0.95, 0.05), "mas estables", 1), ((0.05, 0.95), "menos estables", -1)],
)
def test_contrast_sign_is_first_minus_second(keep: tuple, verdict: str, sign: int) -> None:
    """La diferencia es L1 menos memecoin."""
    graphs = _chain(keep_l1=keep[0], keep_meme=keep[1])
    table = cs.category_contrast(graphs, CATEGORIES, n_boot=300)
    assert list(table.columns) == cs.CONTRAST_COLUMNS
    row = table.iloc[0]
    assert (row["category_a"], row["category_b"]) == ("l1", "meme")
    for prefix, label in (("", "excess"), ("kappa_", "kappa")):
        assert sign * row[f"{prefix}difference"] > 0.3
        assert row[f"{prefix}difference"] == pytest.approx(row[f"{label}_a"] - row[f"{label}_b"])
        assert row[f"{prefix}ci_low"] <= row[f"{prefix}difference"] <= row[f"{prefix}ci_high"]
        for kind in ("", "wide_"):
            width = row[f"{prefix}{kind}ci_high"] - row[f"{prefix}{kind}ci_low"]
            assert row[f"{prefix}{kind}ci_width"] == pytest.approx(width)
        assert row[f"{prefix}verdict"] == verdict
        assert row[f"{prefix}wide_verdict"] == verdict
    assert bool(row["firm"]) and not bool(row["few"])
    swapped = cs.category_contrast(graphs, CATEGORIES, pair=("meme", "l1"), n_boot=300).iloc[0]
    assert swapped["difference"] == pytest.approx(-row["difference"])


def test_contrast_hint_when_only_the_coin_interval_excludes_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Solo indicio."""

    def noisy(cube: np.ndarray, weights: np.ndarray, rng: np.random.Generator) -> dict:
        return {name: rng.uniform(-2, 2, len(weights)) for name in cs.MEASURES}

    monkeypatch.setattr(cs, "_wide_bootstrap", noisy)
    graphs = _chain(keep_l1=0.95, keep_meme=0.05)
    row = cs.category_contrast(graphs, CATEGORIES, n_boot=300).iloc[0]
    assert row["verdict"] == row["kappa_verdict"] == "indicio, no concluyente"
    assert row["wide_verdict"] == "no se ve diferencia"
    assert not bool(row["firm"])


def test_contrast_few_has_no_interval() -> None:
    """Con pocos datos no hay veredicto."""
    row = cs.category_contrast(
        _hand_graphs(), {**dict.fromkeys("AB", "l1"), **dict.fromkeys("CDEF", "meme")}, n_boot=20
    ).iloc[0]
    assert bool(row["few"]) and not bool(row["firm"])
    assert row["verdict"] == row["kappa_verdict"] == "sin intervalo"
    assert np.isnan(row["ci_width"])


def test_contrast_without_a_category_is_empty() -> None:
    """Falta una categoria del par."""
    only = dict.fromkeys(COINS, "l1")
    table = cs.category_contrast(_chain(), only, n_boot=10)
    assert table.empty and list(table.columns) == cs.CONTRAST_COLUMNS


# --- coverage_check ---


def _coverage_rows(n_a: int = 8, n_b: int = 4) -> pd.DataFrame:
    """Recuentos: 5 monedas por grupo, 9 fechas, `n_a != n_b`."""
    return _rows(
        lambda c, d: (n_a, n_b, 0, 0.0, 0), coins={"l1": 5, "meme": 5}, n_dates=9, cells=20
    )


@pytest.fixture(scope="module")
def coverage() -> pd.DataFrame:
    """Cobertura pequena, calculada una vez."""
    return cs.coverage_check(
        _coverage_rows(), deltas=(0.0, 0.15), shocks=(0.0, 2.0), n_series=60, n_boot=200
    )


def test_coverage_cases_and_truth(coverage: pd.DataFrame) -> None:
    """Choque o kappa solo miden la igualdad; la igualdad es verdadera en cada medida."""
    assert list(coverage.columns) == cs.COVERAGE_COLUMNS
    cases = list(coverage[["measure", "shock", "delta"]].itertuples(index=False, name=None))
    assert cases == [
        ("jaccard_excess", 0.0, 0.0),
        ("jaccard_excess", 0.0, 0.15),
        ("overlap_kappa", 0.0, 0.0),
        ("jaccard_excess", 2.0, 0.0),
        ("overlap_kappa", 2.0, 0.0),
    ]
    equal = coverage[coverage["delta"] == 0]
    # Error de Monte Carlo de la calibracion: mayor con choque fuerte.
    assert equal["true_difference"].abs().max() < 0.05
    assert equal.loc[equal["shock"] == 0, "true_difference"].abs().max() < 0.025
    planted = coverage[coverage["delta"] == 0.15].iloc[0]
    assert planted["true_difference"] == pytest.approx(0.15, abs=0.025)
    excess = coverage[coverage["measure"] == "jaccard_excess"]
    assert excess["true_b"].to_numpy() == pytest.approx([0.15] * 3, abs=0.02)
    # Exceso 0,15 con 8 y 4 aristas de 20: 2,63 compartidas, 1,6 al azar y 4 como mucho.
    calm = coverage[(coverage["measure"] == "overlap_kappa") & (coverage["shock"] == 0)]
    assert calm["true_b"].iloc[0] == pytest.approx(0.43, abs=0.03)
    assert (coverage["pct_excludes_zero_both"] <= coverage["pct_excludes_zero"]).all()
    assert (coverage["pct_detected"] <= coverage["pct_excludes_zero"]).all()
    assert (coverage["pct_detected_both"] <= coverage["pct_detected"]).all()
    assert planted["pct_detected_both"] > equal.iloc[0]["pct_detected_both"] + 20
    assert (coverage[["n_symbols_a", "n_symbols_b"]] == 5).all().all()
    assert (coverage["n_dates"] == 9).all()
    assert (coverage["n_edges_group_a"] == 360).all()


def test_coverage_shock_hurts_the_coin_interval_more(coverage: pd.DataFrame) -> None:
    """El choque comun infla mas las falsas."""
    equal = coverage[(coverage["measure"] == "jaccard_excess") & (coverage["delta"] == 0)]
    calm, hit = equal.set_index("shock").loc[[0.0, 2.0]].iloc
    coins = hit["pct_excludes_zero"] - calm["pct_excludes_zero"]
    both = hit["pct_excludes_zero_both"] - calm["pct_excludes_zero_both"]
    assert coins > 15
    # `detected` es solo a favor de la primera; las falsas salen por los dos lados.
    assert hit["pct_detected"] < hit["pct_excludes_zero"]
    assert both < coins


def test_coverage_passed_only_where_required(coverage: pd.DataFrame) -> None:
    """`passed` es NA donde no se exige."""
    for row in coverage.itertuples():
        if row.delta == 0 and row.shock <= cs.MAX_CHECKED_SHOCK:
            assert row.passed is (row.pct_excludes_zero_both <= cs.MAX_FALSE_PCT)
        else:
            assert row.passed is pd.NA


@pytest.mark.parametrize(("limit", "passed"), [(100.0, True), (-1.0, False)])
def test_coverage_passed_follows_the_limit(
    monkeypatch: pytest.MonkeyPatch, limit: float, passed: bool
) -> None:
    """`passed` compara la regla de los dos."""
    monkeypatch.setattr(cs, "MAX_FALSE_PCT", limit)
    table = cs.coverage_check(_coverage_rows(), deltas=(0.0,), shocks=(0.5,), n_series=2, n_boot=20)
    assert table["passed"].tolist() == [passed, passed]


def test_coverage_uses_only_counts_and_is_deterministic() -> None:
    """Los parecidos reales no entran."""
    options = {"deltas": (0.0,), "shocks": (0.0,), "n_series": 5, "n_boot": 50}
    rows = _coverage_rows()
    other = rows.assign(n_shared=3, expected_shared=99.0, max_shared=1)
    first = cs.coverage_check(rows, **options)
    pd.testing.assert_frame_equal(first, cs.coverage_check(other, **options))


def test_coverage_few_gives_nan_and_na() -> None:
    """Categoria corta: sin cifras."""
    rows = _rows(lambda c, d: (4, 4, 0, 0.0, 0), coins={"l1": 3, "meme": 5}, n_dates=4)
    table = cs.coverage_check(rows, deltas=(0.0,), shocks=(0.0,), n_series=3, n_boot=20)
    assert table["few"].all()
    assert table[["pct_excludes_zero", "pct_detected_both", "median_ci_width"]].isna().all().all()
    assert all(value is pd.NA for value in table["passed"])


@pytest.mark.parametrize(
    "options",
    [
        {"n_series": 0},
        {"n_boot": 0},
        {"coin_sd": -0.1},
        {"shocks": (-0.5,)},
        {"base_excess": 0.0},
        {"deltas": (0.9,)},
        {"pair": ("l1", "defi")},
    ],
)
def test_coverage_rejects_bad_arguments(options: dict) -> None:
    """Argumentos fuera de rango."""
    with pytest.raises(ValueError):
        cs.coverage_check(_coverage_rows(), **options)


# --- estudio y ficheros ---


def _save_chain(method: str = "pcmci", *, first: str = "2024-01-01") -> None:
    ends = [f"{d:%Y-%m-%d}" for d in pd.date_range(first, "2025-04-01", freq="MS")]
    for graph in _chain(ends, method=method):
        save_fold_graph(graph, cache_dir=gw.windows_dir(3))


def test_study_main_period_and_all() -> None:
    """Tramo principal y periodo entero."""
    _save_chain()
    result = cs.study_categories(["pcmci", "pcmci"], universe=_ours())
    for table in (result.table, result.contrast):
        assert table.columns[:3].tolist() == ["period", "side", "first_start"]
        assert (table["side"] == "in").all()
        assert set(table.loc[table["period"] == "main", "first_start"]) == {"2024-04-01"}
        assert table.loc[table["period"] == "all", "first_start"].isna().all()
    dates = result.table.set_index(["period", "category"])["n_coin_dates"]
    # 16 grafos -> 13 parejas; desde abril de 2024 el primer fin es julio -> 7.
    assert (dates["all", "l1"], dates["main", "l1"]) == (13 * 5, 7 * 5)
    assert len(result.contrast) == 2


@pytest.mark.parametrize("methods", ["pcmci", []])
def test_study_rejects_methods(methods: object) -> None:
    """Texto suelto o lista vacia."""
    with pytest.raises(ValueError, match="lista no vacia"):
        cs.study_categories(methods, universe=_ours())


def test_study_coverage_passes_main_period_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """La cobertura usa el tramo principal."""
    _save_chain()
    seen = {}

    def fake(rows: pd.DataFrame, **options: object) -> pd.DataFrame:
        seen.update(options, first=rows["end_a"].min(), sides=len(rows))
        return pd.DataFrame(columns=cs.COVERAGE_COLUMNS)

    monkeypatch.setattr(cs, "coverage_check", fake)
    table = cs.study_coverage(["pcmci"], side="out", n_series=7, universe=_ours())
    assert table.columns[:2].tolist() == ["side", "first_start"]
    assert seen["n_series"] == 7 and seen["window_months"] == 3
    assert seen["first"] == pd.Timestamp("2024-07-01", tz="UTC")


def test_tables_by_side_do_not_overwrite(tmp_path: Path) -> None:
    """Cada `side` tiene sus ficheros."""
    _save_chain()
    out = tmp_path / "a" / "b"
    paths = []
    for side in ("in", "out", "within"):
        result = cs.study_categories(["pcmci"], side=side, universe=_ours())
        paths += cs.write_category_tables(result, window_months=3, out_dir=out)
        coverage = pd.DataFrame({"side": [side], "few": [False]})
        paths.append(cs.write_coverage_table(coverage, window_months=3, out_dir=out))
    assert sorted(p.name for p in out.iterdir()) == sorted(
        f"stability_{name}_3m{suffix}.csv"
        for name in ("categories", "category_contrast", "categories_check")
        for suffix in ("", "_out", "_within")
    )
    assert len(set(paths)) == 9
    assert (pd.read_csv(out / "stability_categories_3m.csv")["side"] == "in").all()
    assert (pd.read_csv(out / "stability_categories_3m_out.csv")["side"] == "out").all()


# --- CLI ---


@pytest.fixture
def cli_universe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Universo sintetico en la CLI."""
    monkeypatch.setattr(cs, "load_universe", _ours)


def _run(out: Path, *extra: str) -> int:
    return eval_cli.main(["stability-categories", "--out-dir", str(out), *extra])


@pytest.mark.usefixtures("cli_universe")
def test_cli_ok(tmp_path: Path) -> None:
    """Codigo 0 y los dos metodos."""
    _save_chain("pcmci")
    _save_chain("lead_lag")
    assert _run(tmp_path / "out") == 0
    contrast = pd.read_csv(tmp_path / "out" / "stability_category_contrast_3m.csv")
    assert set(contrast["method"]) == {"pcmci", "lead_lag"}
    assert set(contrast["period"]) == {"main", "all"}


@pytest.mark.usefixtures("cli_universe")
def test_cli_passes_options(tmp_path: Path) -> None:
    """Metodo, lado y fecha llegan al estudio."""
    _save_chain("lead_lag")
    extra = ("--methods", "lead_lag", "--side", "out", "--first-start", "2024-06-01")
    assert _run(tmp_path, *extra) == 0
    table = pd.read_csv(tmp_path / "stability_categories_3m_out.csv")
    assert set(table["method"]) == {"lead_lag"}
    assert set(table.loc[table["period"] == "main", "first_start"]) == {"2024-06-01"}


@pytest.mark.usefixtures("cli_universe")
@pytest.mark.parametrize("extra", [(), ("--check",), ("--first-start", "2030-01-01")])
def test_cli_returns_1(tmp_path: Path, extra: tuple) -> None:
    """Sin grafos, o sin parejas en el tramo."""
    if "--first-start" in extra:
        _save_chain()
        extra = (*extra, "--methods", "pcmci")
    assert _run(tmp_path / "out", *extra) == 1
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ("--first-start", ""),
        ("--first-start", "NaT"),
        ("--first-start", "ayer"),
        ("--window-months", "0"),
        ("--series", "0"),
    ],
)
def test_cli_returns_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: tuple) -> None:
    """Argumentos invalidos."""

    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("no debe calcular")

    monkeypatch.setattr(eval_cli, "study_categories", never)
    assert _run(tmp_path, *extra) == 2


@pytest.mark.parametrize("extra", [("--side", "otro"), ("--methods", "otro")])
def test_cli_rejects_choices(tmp_path: Path, extra: tuple) -> None:
    """Opcion fuera de la lista."""
    assert _run(tmp_path, *extra) == 2


@pytest.mark.parametrize(
    ("passed", "few", "code"),
    [
        ([True, True], [False, False], 0),
        ([True, pd.NA], [False, False], 0),
        ([True, False], [False, False], 1),
        ([False, False], [False, False], 1),
        ([True, pd.NA], [False, True], 1),
    ],
)
def test_cli_check_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passed: list, few: list, code: int
) -> None:
    """Sale con 1 si algo no pasa o no se comprueba."""
    seen = {}

    def fake(methods: list, **options: object) -> pd.DataFrame:
        seen.update(options)
        table = pd.DataFrame(index=range(2), columns=cs.COVERAGE_COLUMNS)
        table["method"], table["measure"], table["shock"] = "pcmci", "overlap_kappa", 0.0
        table["passed"], table["few"], table["side"] = passed, few, "in"
        return table

    monkeypatch.setattr(eval_cli, "study_coverage", fake)
    assert _run(tmp_path, "--check", "--series", "11") == code
    assert seen["n_series"] == 11
    assert (tmp_path / "stability_categories_check_3m.csv").is_file()
    assert not (tmp_path / "stability_categories_3m.csv").exists()


@pytest.mark.parametrize(
    ("noisy_measure", "firm"), [("overlap_kappa", True), ("jaccard_excess", False)]
)
def test_firm_follows_the_deciding_measure(
    monkeypatch: pytest.MonkeyPatch, noisy_measure: str, firm: bool
) -> None:
    """`firm` es de `jaccard_excess`, no de kappa."""
    real = cs._wide_bootstrap

    def one_noisy(cube: np.ndarray, weights: np.ndarray, rng: np.random.Generator) -> dict:
        drawn = real(cube, weights, rng)
        drawn[noisy_measure] = rng.uniform(-2, 2, len(weights))
        return drawn

    monkeypatch.setattr(cs, "_wide_bootstrap", one_noisy)
    graphs = _chain(keep_l1=0.95, keep_meme=0.05)
    assert bool(cs.category_contrast(graphs, CATEGORIES, n_boot=300).iloc[0]["firm"]) is firm


@pytest.mark.parametrize("short", ["l1", "meme"])
def test_contrast_is_few_if_either_category_is(short: str) -> None:
    """Basta una categoria corta."""
    long = "meme" if short == "l1" else "l1"
    categories = {s: (short if i < 3 else long) for i, s in enumerate(COINS)}
    row = cs.category_contrast(_chain(), categories, n_boot=20).iloc[0]
    assert bool(row["few"]) and row["verdict"] == "sin intervalo"


def test_nineteen_edges_is_few() -> None:
    """Una arista menos del minimo."""
    rows = _rows(lambda c, d: (4 if c == 0 else 5, 30, 2, 1.0, 3), coins={"l1": 4}, n_dates=1)
    assert _summary(rows)["n_edges_a"] == 19
    assert _summary(rows)["few"]


def test_interval_is_95_percent() -> None:
    """Percentiles 2,5 y 97,5 sobre las muestras validas."""
    samples = np.append(np.arange(101.0), [np.nan, np.inf])
    assert cs._interval(samples) == pytest.approx((2.5, 97.5))
    assert np.isnan(cs._interval(np.array([np.nan]))).all()


def test_each_category_and_method_has_its_own_resamples() -> None:
    """Datos identicos no comparten sorteo de monedas."""
    rows = _rows(lambda c, d: (10, 10, 1 + c, 2.0, 10))
    both = pd.concat([rows, rows.assign(method="lead_lag")], ignore_index=True)
    summaries = cs._summaries(both, 100, 0)
    drawn = [summaries[key][1]["jaccard_excess"] for key in sorted(summaries)]
    assert len({d.tobytes() for d in drawn}) == 4


def test_coverage_blocks_are_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """El bloque de fechas de la cobertura es `window_months`."""
    real, blocks = cs._date_weights, []

    def spy(n_dates: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
        blocks.append(block)
        return real(n_dates, block, n_boot, rng)

    monkeypatch.setattr(cs, "_date_weights", spy)
    cs.coverage_check(
        _coverage_rows(), window_months=2, deltas=(0.0,), shocks=(0.0,), n_series=2, n_boot=10
    )
    assert set(blocks) == {2}


def test_coverage_passed_uses_the_two_interval_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un limite entre las dos tasas: pasa aunque el intervalo de monedas lo supere."""
    monkeypatch.setattr(cs, "MAX_FALSE_PCT", 3.0)
    table = cs.coverage_check(
        _coverage_rows(), deltas=(0.0,), shocks=(0.0,), n_series=60, n_boot=200
    )
    assert (table["pct_excludes_zero_both"] < 3).all() and (table["pct_excludes_zero"] > 3).all()
    assert table["passed"].tolist() == [True, True]
