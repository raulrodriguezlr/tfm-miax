"""Duracion de las aristas entre ventanas sin solape (MIAX-093): valores calculados a mano."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from miax.graph.contract import FoldGraph, validate_fold_graph
from miax.graph.persistence import (
    EDGE_COLUMNS,
    RETENTION_COLUMNS,
    SPELL_COLUMNS,
    SURVIVAL_COLUMNS,
    disjoint_chains,
    edge_frequency,
    edge_retention,
    edge_spells,
    spell_survival,
)
from miax.graph.stability import align_common, degree_probabilities, observable_symbols

SEED = 93
QUARTERS = [f"{d:%Y-%m-%d}" for d in pd.date_range("2015-01-01", periods=40, freq="3MS")]


def _graph(
    symbols: str,
    edges: str = "",
    *,
    end: str = "2025-01-01",
    method: str = "pcmci",
    window: int | None = 3,
    dropped: str = "",
) -> FoldGraph:
    """Monedas de una letra; `edges` es "AB+ BC-" (lider, seguidora, signo)."""
    names = tuple(symbols)
    corr = np.zeros((len(names), len(names)))
    lag = np.zeros(corr.shape, dtype=np.int64)
    for token in edges.split():
        i, j = names.index(token[0]), names.index(token[1])
        lag[i, j], corr[i, j] = 1, 0.5 if token[2:] != "-" else -0.5
    stop = pd.Timestamp(end, tz="UTC")
    params: dict[str, object] = {} if window is None else {"window_months": window}
    if dropped:
        params["dropped"] = list(dropped)
    start = stop - pd.DateOffset(months=window or 3)
    graph = FoldGraph(
        names, np.abs(corr), corr, lag, stop, start, stop, "mean", method, "5m", params
    )
    validate_fold_graph(graph)
    return graph


def _chain(*specs: str | tuple[str, str], symbols: str = "ABCD", **kwargs: object) -> list:
    """Cadena trimestral; cada spec son las aristas, o (monedas, aristas)."""
    graphs = []
    for end, spec in zip(QUARTERS, specs, strict=False):
        names, edges = spec if isinstance(spec, tuple) else (symbols, spec)
        graphs.append(_graph(names, edges, end=end, **kwargs))
    return graphs


def _rows(spells: pd.DataFrame) -> list[tuple]:
    """(par, inicio como indice de ventana, largo, truncada, censurada, cambios)."""
    return sorted(
        (
            r.source + r.target,
            QUARTERS.index(r.start),
            int(r.length),
            bool(r.left_truncated),
            bool(r.censored),
            int(r.sign_changes),
        )
        for r in spells.itertuples()
    )


def _spell_table(*rows: tuple, method: str = "pcmci") -> pd.DataFrame:
    """Rachas minimas: (largo, censurada[, truncada])."""
    return pd.DataFrame(
        {
            "method": method,
            "length": [r[0] for r in rows],
            "censored": [r[1] for r in rows],
            "left_truncated": [r[2] if len(r) > 2 else False for r in rows],
        }
    )


def _random_chain(
    n: int, windows: int, *, stay: float, born: float, seed: int = SEED
) -> list[FoldGraph]:
    """Aristas de Markov: siguen con prob. `stay` y nacen con prob. `born`."""
    rng = np.random.default_rng(seed)
    names = tuple(f"S{i:02d}" for i in range(n))
    off = ~np.eye(n, dtype=bool)
    present = (rng.random((n, n)) < born / (born + 1 - stay)) & off
    graphs = []
    for end in QUARTERS[:windows]:
        stop = pd.Timestamp(end, tz="UTC")
        lag = present.astype(np.int64)
        corr = 0.5 * lag
        graphs.append(
            FoldGraph(
                names,
                corr.copy(),
                corr,
                lag,
                stop,
                stop - pd.DateOffset(months=3),
                stop,
                "mean",
                "pcmci",
                "5m",
                {"window_months": 3},
            )
        )
        draw = rng.random((n, n))
        present = np.where(present, draw < stay, draw < born) & off
    return graphs


# --- disjoint_chains ---


def _monthly(n: int, **kwargs: object) -> list[FoldGraph]:
    ends = pd.date_range("2024-01-01", periods=n, freq="MS")
    return [_graph("AB", end=f"{e:%Y-%m-%d}", **kwargs) for e in ends]


def test_chains_phases_of_monthly_graphs() -> None:
    """7 meses con ventana 3: tres cadenas, cada una de 3 en 3 meses y ordenada."""
    graphs = _monthly(7)
    chains = disjoint_chains(graphs[::-1])
    months = sorted(tuple(g.estimation_end.month for g in c) for c in chains)
    assert months == [(1, 4, 7), (2, 5), (3, 6)]


def test_chains_never_share_data() -> None:
    """Antifuga: ninguna ventana de una cadena usa datos de la anterior."""
    graphs = _monthly(14) + _monthly(14, method="lead_lag")
    chains = disjoint_chains(graphs)
    assert sum(len(c) for c in chains) == 28
    for chain in chains:
        assert len({g.method for g in chain}) == 1
        for a, b in pairwise(chain):
            assert b.estimation_start >= a.estimation_end
            assert b.estimation_start == a.estimation_end


def test_chains_two_methods_and_window_six() -> None:
    """Cada metodo tiene sus cadenas; con ventana 6 y grafos trimestrales salen dos."""
    graphs = _chain("", "", "", "", window=6)
    graphs += _chain("", "", "", "", window=6, method="lead_lag")
    chains = disjoint_chains(graphs)
    assert sorted((c[0].method, len(c)) for c in chains) == [
        ("lead_lag", 2),
        ("lead_lag", 2),
        ("pcmci", 2),
        ("pcmci", 2),
    ]


def test_chains_quarterly_step_is_a_single_chain() -> None:
    """step_months=3 con ventana 3."""
    chains = disjoint_chains(_chain("", "", "", "", ""))
    assert [len(c) for c in chains] == [5]


def test_chains_missing_link_raises_but_short_tail_does_not() -> None:
    """Quitar un grafo del medio es un error; quitar el ultimo, no."""
    graphs = _monthly(9)
    assert len(disjoint_chains(graphs[:-1])) == 3
    with pytest.raises(ValueError, match="falta un eslabon"):
        disjoint_chains(graphs[:3] + graphs[4:])


def test_chains_repeated_window_raises() -> None:
    """Dos grafos de la misma ventana son un error."""
    graph = _graph("AB")
    with pytest.raises(ValueError, match="falta un eslabon"):
        disjoint_chains([graph, graph])


@pytest.mark.parametrize(
    "windows", [(3, 6), (None, None), (3, None)], ids=["mezcla", "sin", "una-sin"]
)
def test_chains_reject_window_mix(windows: tuple) -> None:
    """Ventanas distintas o sin declarar."""
    graphs = [_graph("AB", end=end, window=w) for end, w in zip(QUARTERS[:2], windows, strict=True)]
    with pytest.raises(ValueError, match="window_months"):
        disjoint_chains(graphs)


def test_chains_empty() -> None:
    """Sin grafos no hay cadenas."""
    assert disjoint_chains([]) == []


# --- edge_retention ---


def _retention_example() -> list[FoldGraph]:
    """D sale en la tercera ventana."""
    return _chain("AB+ BC+ CD+ DA-", "AB- BC+ AD+", ("ABC", "AB+ CA+"))


def test_retention_by_hand() -> None:
    """Paso 1: 3 de 6 (1 con el mismo signo); paso 2: 1 de 2. D fuera del denominador."""
    table = edge_retention([_retention_example()])
    assert list(table.columns) == RETENTION_COLUMNS
    assert table["step"].tolist() == [1, 2]
    one, two = table.iloc[0], table.iloc[1]
    assert (one["n_at_risk"], one["n_kept"]) == (6, 3)
    assert one["retention"] == pytest.approx(0.5)
    assert one["retention_same_sign"] == pytest.approx(1 / 6)
    # Densidades 3/12 (4 aristas en riesgo) y 2/6 (2 en riesgo).
    assert one["chance"] == pytest.approx((4 * 3 / 12 + 2 * 2 / 6) / 6)
    assert (two["n_at_risk"], two["n_kept"]) == (2, 1)
    assert two["retention"] == two["retention_same_sign"] == pytest.approx(0.5)
    assert two["chance"] == pytest.approx(1 / 3)


def test_retention_chance_degree_weighted_by_edges() -> None:
    """Suma de las probabilidades por grado de las aristas de la primera ventana."""
    g0, g1, g2 = _retention_example()
    first = degree_probabilities(g1.lag > 0)
    second = degree_probabilities(g2.lag > 0)
    expected = first[0, 1] + first[1, 2] + first[2, 3] + first[3, 0] + second[0, 1] + second[1, 2]
    table = edge_retention([[g0, g1, g2]])
    assert table["chance_degree"].iloc[0] == pytest.approx(expected / 6)


def test_retention_chance_degree_by_hand() -> None:
    """El posterior es una estrella de A: probabilidad 1 en la fila A y 0 en el resto."""
    table = edge_retention([_chain("AB+ BC+", "AB+ AC+ AD+")])
    row = table.iloc[0]
    assert row["retention"] == pytest.approx(0.5)
    assert row["chance"] == pytest.approx(0.25)
    assert row["chance_degree"] == pytest.approx(0.5)


def test_retention_direction_matters() -> None:
    """AB y BA son aristas distintas."""
    table = edge_retention([_chain("AB+", "BA+")])
    assert table["n_kept"].iloc[0] == 0


def test_retention_dropped_coin_leaves_denominator() -> None:
    """Una moneda descartada no cuenta."""
    table = edge_retention([_chain("AB+ AC+", "AB+", dropped="")])
    assert table["n_at_risk"].iloc[0] == 2
    g0 = _graph("ABC", "AB+ AC+", end=QUARTERS[0])
    g1 = _graph("ABC", "AB+", end=QUARTERS[1], dropped="C")
    row = edge_retention([[g0, g1]]).iloc[0]
    assert (row["n_at_risk"], row["retention"]) == (1, 1.0)
    # Densidad entre las 2 comunes: 1 arista de 2 pares.
    assert row["chance"] == pytest.approx(0.5)


def test_retention_pools_chains_and_splits_methods() -> None:
    """Dos cadenas del mismo metodo suman conteos; otro metodo va aparte."""
    kept = _chain("AB+ BC+ CD+", "AB+ BC+ CD+")
    lost = _chain("AB+", "")
    other = _chain("AB+", "AB+", method="lead_lag")
    table = edge_retention([kept, lost, other]).set_index("method")
    assert table.loc["pcmci", "retention"] == pytest.approx(3 / 4)
    assert table.loc["pcmci", "chance"] == pytest.approx(3 * (3 / 12) / 4)
    assert table.loc["lead_lag", "retention"] == 1


def test_retention_max_steps() -> None:
    """Ocho pasos por defecto."""
    chain = _chain(*["AB+"] * 12)
    assert edge_retention([chain])["step"].tolist() == list(range(1, 9))
    assert edge_retention([chain], max_steps=2)["step"].tolist() == [1, 2]


def test_retention_empty_graphs() -> None:
    """Sin aristas en riesgo: NaN sin avisos; con posterior vacio: 0."""
    nothing = edge_retention([_chain("", "AB+")]).iloc[0]
    assert nothing["n_at_risk"] == 0
    assert nothing[["retention", "retention_same_sign", "chance", "chance_degree"]].isna().all()
    lost = edge_retention([_chain("AB+", "")]).iloc[0]
    assert (lost["retention"], lost["chance"], lost["chance_degree"]) == (0, 0, 0)


@pytest.mark.parametrize("chains", [[], [[]], [[_graph("AB", "AB+")]]])
def test_retention_without_pairs_is_empty(chains: list) -> None:
    """Sin parejas de ventanas no hay filas."""
    table = edge_retention(chains)
    assert table.empty and list(table.columns) == RETENTION_COLUMNS


def test_retention_stable_graph_is_one() -> None:
    """Grafos identicos: retencion 1."""
    table = edge_retention([_chain(*["AB+ BC- CA+"] * 5)])
    assert (table["retention"] == 1).all()
    assert (table["retention_same_sign"] == 1).all()


def test_retention_independent_graphs_is_chance() -> None:
    """Grafos independientes: como el azar."""
    chain = _random_chain(25, 30, stay=0.15, born=0.15)
    row = edge_retention([chain], max_steps=1).iloc[0]
    assert row["retention"] == pytest.approx(row["chance"], abs=0.02)
    assert row["retention"] == pytest.approx(row["chance_degree"], abs=0.02)
    assert row["retention"] == pytest.approx(0.15, abs=0.02)


# --- edge_spells ---


def test_spells_birth_death_and_return() -> None:
    """Nace, muere y vuelve, con truncada y censurada."""
    chain = _chain("AB+", "AB- BC+", "BC+ CA+", "AB+ BC+")
    spells = edge_spells([chain])
    assert list(spells.columns) == SPELL_COLUMNS
    assert _rows(spells) == [
        ("AB", 0, 2, True, False, 1),
        ("AB", 3, 1, False, True, 0),
        ("BC", 1, 3, False, True, 0),
        ("CA", 2, 1, False, False, 0),
    ]


def test_spells_sign_change_does_not_cut_and_counts_each() -> None:
    """Cada cambio de signo cuenta."""
    spells = edge_spells([_chain("AB+", "AB-", "AB+", "AB+", "")])
    assert _rows(spells) == [("AB", 0, 4, True, False, 2)]


def test_spells_direction_is_part_of_the_pair() -> None:
    """AB y BA son rachas distintas."""
    spells = edge_spells([_chain("AB+", "BA+", "")])
    assert _rows(spells) == [("AB", 0, 1, True, False, 0), ("BA", 1, 1, False, False, 0)]


@pytest.mark.parametrize("how", ["dropped", "absent"])
def test_spells_coin_leaving_censors_and_truncates(how: str) -> None:
    """Sin C observable: la racha de AC queda censurada y su vuelta, truncada."""
    middle = (
        _graph("ABC", "AB+", end=QUARTERS[1], dropped="C")
        if how == "dropped"
        else _graph("AB", "AB+", end=QUARTERS[1])
    )
    chain = [
        _graph("ABC", "AB+ AC+", end=QUARTERS[0]),
        middle,
        _graph("ABC", "AB+ AC+", end=QUARTERS[2]),
        _graph("ABC", "AB+", end=QUARTERS[3]),
    ]
    assert _rows(edge_spells([chain])) == [
        ("AB", 0, 4, True, True, 0),
        ("AC", 0, 1, True, True, 0),
        ("AC", 2, 1, True, False, 0),
    ]


@pytest.mark.parametrize("source", ["A", "C"])
def test_spells_either_end_unobservable_before_truncates(source: str) -> None:
    """Basta un extremo no observable."""
    edge = "AC+" if source == "A" else "CA+"
    chain = [
        _graph("ABC", end=QUARTERS[0], dropped="C"),
        _graph("ABC", edge, end=QUARTERS[1]),
        _graph("ABC", end=QUARTERS[2], dropped="C"),
    ]
    assert _rows(edge_spells([chain])) == [(edge[:2], 1, 1, True, True, 0)]


def test_spells_do_not_cross_chains() -> None:
    """Cada cadena numera y corta por separado, dentro de su metodo."""
    chains = [_chain("AB+"), _chain("AB+"), _chain("AB+", method="lead_lag")]
    spells = edge_spells(chains)
    assert list(zip(spells["method"], spells["chain"], strict=True)) == [
        ("lead_lag", 0),
        ("pcmci", 0),
        ("pcmci", 1),
    ]
    assert (spells["length"] == 1).all()


@pytest.mark.parametrize("chains", [[], [[]], [_chain("", "")]])
def test_spells_empty(chains: list) -> None:
    """Sin aristas: tablas vacias con columnas."""
    spells = edge_spells(chains)
    assert spells.empty and list(spells.columns) == SPELL_COLUMNS
    survival = spell_survival(spells, {})
    assert survival.empty and list(survival.columns) == SURVIVAL_COLUMNS


def test_spells_stable_graph() -> None:
    """Rachas enteras, truncadas y censuradas: sin curva."""
    spells = edge_spells([_chain(*["AB+ BC+"] * 5)])
    assert _rows(spells) == [("AB", 0, 5, True, True, 0), ("BC", 0, 5, True, True, 0)]
    assert spell_survival(spells, {"pcmci": 0.2}).empty


# --- spell_survival ---


def test_survival_kaplan_meier_by_hand() -> None:
    """Curva 2/3, 1/3 que acaba en 2."""
    spells = _spell_table((1, False), (1, True), (2, False), (3, True))
    table = spell_survival(spells, {"pcmci": 0.2})
    assert list(table.columns) == SURVIVAL_COLUMNS
    assert table["length"].tolist() == [1, 2]
    assert table["n_at_risk"].tolist() == [3, 2]
    assert table["n_ended"].tolist() == [1, 1]
    assert table["survival"].tolist() == pytest.approx([2 / 3, 1 / 3])
    assert table["chance_survival"].tolist() == pytest.approx([0.2, 0.04])
    assert (table["median_length"] == 2).all()


def test_survival_born_in_last_window_does_not_raise_s1() -> None:
    """Las censuradas en 1 no informan."""
    base = [(1, False), (2, False)]
    plain = spell_survival(_spell_table(*base), {})
    padded = spell_survival(_spell_table(*base, *[(1, True)] * 10), {})
    pd.testing.assert_frame_equal(plain, padded)
    assert padded["survival"].iloc[0] == pytest.approx(0.5)


def test_survival_ignores_left_truncated() -> None:
    """Solo las rachas vistas nacer."""
    spells = _spell_table((1, False), (2, True), (9, False, True), (1, False, True))
    table = spell_survival(spells, {})
    assert table["n_at_risk"].tolist() == [2]
    assert table["survival"].tolist() == [0.5]


def test_survival_all_censored_at_one_has_no_rows() -> None:
    """Nadie en riesgo: sin filas."""
    table = spell_survival(_spell_table((1, True), (1, True)), {"pcmci": 0.2})
    assert table.empty and list(table.columns) == SURVIVAL_COLUMNS


def test_survival_keeps_flat_steps() -> None:
    """Un largo sin finales conserva la curva y la fila."""
    table = spell_survival(_spell_table((3, False), (3, False)), {})
    assert table["length"].tolist() == [1, 2, 3]
    assert table["survival"].tolist() == [1, 1, 0]
    assert (table["median_length"] == 3).all()


def test_survival_median_at_exactly_half_and_nan() -> None:
    """Mediana con 0,5 justo y sin bajar."""
    half = spell_survival(_spell_table((1, False), (3, True)), {})
    assert (half["median_length"] == 1).all()
    above = spell_survival(_spell_table((1, False), (4, True), (4, True)), {})
    assert above["median_length"].isna().all()
    assert above["survival"].tolist() == pytest.approx([2 / 3] * 3)


def test_survival_methods_are_independent() -> None:
    """Cada metodo tiene su curva y su azar."""
    spells = pd.concat(
        [_spell_table((1, False)), _spell_table((2, False), method="lead_lag")],
        ignore_index=True,
    )
    table = spell_survival(spells, {"pcmci": 0.3}).set_index(["method", "length"]).sort_index()
    assert table.loc[("pcmci", 1), "survival"] == 0
    assert table.loc[("lead_lag", 1), "survival"] == 1
    assert table.loc[("pcmci", 1), "median_length"] == 1
    assert table.loc[("lead_lag", 2), "median_length"] == 2
    assert table.loc[("lead_lag", 1) : ("lead_lag", 2), "chance_survival"].isna().all()


def test_survival_simulated_geometric_with_censoring() -> None:
    """Rachas geometricas cortadas al final: S(L) es p^L."""
    p, horizon, n = 0.6, 8, 100_000
    rng = np.random.default_rng(SEED)
    true = rng.geometric(1 - p, n)
    room = horizon - rng.integers(0, horizon, n)
    spells = pd.DataFrame(
        {
            "method": "pcmci",
            "length": np.minimum(true, room),
            "censored": true >= room,
            "left_truncated": False,
        }
    )
    table = spell_survival(spells, {}).set_index("length")
    for length in range(1, 7):
        assert table.loc[length, "survival"] == pytest.approx(p**length, abs=0.01)


def test_survival_simulated_graphs_end_to_end() -> None:
    """Aristas de Markov: de grafos a curva."""
    chain = _random_chain(20, 30, stay=0.6, born=0.1)
    table = spell_survival(edge_spells([chain]), {}).set_index("length")
    for length in range(1, 6):
        assert table.loc[length, "survival"] == pytest.approx(0.6**length, abs=0.025)


def test_same_seed_same_tables() -> None:
    """Determinismo con la misma semilla."""
    first, second = (_random_chain(10, 8, stay=0.5, born=0.2) for _ in range(2))
    pd.testing.assert_frame_equal(edge_spells([first]), edge_spells([second]))
    pd.testing.assert_frame_equal(edge_retention([first]), edge_retention([second]))
    pd.testing.assert_frame_equal(edge_frequency([first]), edge_frequency([second]))


# --- edge_frequency ---


def _frequency_example() -> list[FoldGraph]:
    """5 ventanas; C sin usar en la ultima."""
    edges = ["AB+ BC+ CA-", "AB- BC+ CA-", "BC- CA-", "CA-"]
    chain = [_graph("ABC", e, end=QUARTERS[i]) for i, e in enumerate(edges)]
    return [*chain, _graph("ABC", end=QUARTERS[4], dropped="C")]


def test_frequency_by_hand_includes_absent_pairs() -> None:
    """Incluye pares que nunca aparecen."""
    table = edge_frequency([_frequency_example()])
    assert list(table.columns) == EDGE_COLUMNS
    assert (table["source"] + table["target"]).tolist() == ["CA", "BC", "AB", "AC", "BA", "CB"]
    assert table["n_observable"].tolist() == [4, 4, 5, 4, 5, 4]
    assert table["n_present"].tolist() == [4, 3, 2, 0, 0, 0]
    assert table["share"].tolist() == pytest.approx([1, 0.75, 0.4, 0, 0, 0])
    assert table["sign"].tolist() == [-1, 1, 0, 0, 0, 0]
    assert table["sign_share"].iloc[:3].tolist() == pytest.approx([1, 2 / 3, 0.5])
    assert table["sign_share"].iloc[3:].isna().all()


@pytest.mark.parametrize(("minimum", "rows"), [(1, 6), (4, 6), (5, 2), (6, 0)])
def test_frequency_min_observable(minimum: int, rows: int) -> None:
    """Filtro por ventanas observables."""
    table = edge_frequency([_frequency_example()], min_observable=minimum)
    assert len(table) == rows


def test_frequency_default_minimum_is_four() -> None:
    """Con 3 ventanas no sale nada; con 4, todo."""
    assert edge_frequency([_chain(*["AB+"] * 3)]).empty
    assert len(edge_frequency([_chain(*["AB+"] * 4)])) == 12


def test_frequency_skips_coins_never_together() -> None:
    """Pares jamas observables fuera."""
    chain = _chain(("AB", "AB+"), ("AC", "AC+"))
    pairs = edge_frequency([chain], min_observable=1)
    assert sorted(pairs["source"] + pairs["target"]) == ["AB", "AC", "BA", "CA"]


def test_frequency_pools_chains_per_method() -> None:
    """Suma cadenas y separa metodos."""
    chains = [_chain("AB+", "AB+"), _chain("", ""), _chain("BA+", "", method="lead_lag")]
    table = edge_frequency(chains, min_observable=2).set_index(["method", "source", "target"])
    assert table.loc[("pcmci", "A", "B"), "n_observable"] == 4
    assert table.loc[("pcmci", "A", "B"), "share"] == pytest.approx(0.5)
    assert table.loc[("lead_lag", "B", "A"), "share"] == pytest.approx(0.5)
    assert table.index.get_level_values("method")[0] == "lead_lag"


def test_frequency_empty() -> None:
    """Sin cadenas: vacia."""
    table = edge_frequency([])
    assert table.empty and list(table.columns) == EDGE_COLUMNS


# --- align_common ---


def test_align_common_matches_previous_inline_code() -> None:
    """Orden distinto, moneda ausente y moneda descartada."""
    a = _graph("ABCDE", "AB+ CD- EA+ DB+", dropped="E")
    b = _graph("DCBFA", "AB+ CD+ DC- BD+", dropped="F")
    common, ix_a, ix_b = align_common(a, b)
    in_b = set(observable_symbols(b))
    expected = [s for s in observable_symbols(a) if s in in_b]
    assert common == expected == list("ABCD")
    for graph, ix in ((a, ix_a), (b, ix_b)):
        position = {s: i for i, s in enumerate(graph.symbols)}
        old = np.ix_(*[np.array([position[s] for s in expected], dtype=int)] * 2)
        for matrix in (graph.lag, graph.corr):
            np.testing.assert_array_equal(matrix[ix], matrix[old])
            by_name = [[matrix[position[r], position[c]] for c in common] for r in common]
            np.testing.assert_array_equal(matrix[ix], by_name)


def test_align_common_without_shared_coins() -> None:
    """Submatriz 0 x 0."""
    common, ix_a, _ = align_common(_graph("AB", "AB+"), _graph("CD", "CD+"))
    assert common == []
    assert _graph("AB", "AB+").lag[ix_a].shape == (0, 0)


def test_retention_without_shared_coins() -> None:
    """Sin monedas comunes: NaN."""
    row = edge_retention([_chain(("AB", "AB+"), ("CD", "CD+"))]).iloc[0]
    assert row["n_at_risk"] == 0 and np.isnan(row["retention"])
