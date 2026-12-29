"""Cuanto dura una arista de lead-lag entre ventanas sin datos compartidos (MIAX-093).

Funciones puras sobre `FoldGraph` ya estimados. Una arista es un par ordenado (lider, seguidora)
y solo es observable en una ventana si las dos monedas estan en `observable_symbols`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
import pandas as pd

from miax.graph.contract import FoldGraph
from miax.graph.stability import align_common, degree_probabilities, observable_symbols

RETENTION_COLUMNS = [
    "method",
    "step",
    "n_at_risk",
    "n_kept",
    "retention",
    "retention_same_sign",
    "chance",
    "chance_degree",
]
SPELL_COLUMNS = [
    "method",
    "chain",
    "source",
    "target",
    "start",
    "length",
    "left_truncated",
    "censored",
    "sign_changes",
]
SURVIVAL_COLUMNS = [
    "method",
    "length",
    "n_at_risk",
    "n_ended",
    "survival",
    "chance_survival",
    "median_length",
]
EDGE_COLUMNS = [
    "method",
    "source",
    "target",
    "n_observable",
    "n_present",
    "share",
    "sign",
    "sign_share",
]


def disjoint_chains(graphs: Sequence[FoldGraph]) -> list[list[FoldGraph]]:
    """Reparte los grafos de cada metodo en cadenas de ventanas contiguas sin solape.

    Salen hasta `window_months` cadenas por metodo, que no son independientes entre si.
    """
    windows = {g.params.get("window_months") for g in graphs}
    if graphs and (len(windows) != 1 or None in windows):
        raise ValueError(f"los grafos deben tener el mismo params['window_months']: {windows}")
    chains: dict[tuple[str, int], list[FoldGraph]] = {}
    for graph in sorted(graphs, key=lambda g: (g.method, g.estimation_end)):
        month = 12 * graph.estimation_end.year + graph.estimation_end.month
        chains.setdefault((graph.method, month % graph.params["window_months"]), []).append(graph)
    for chain in chains.values():
        for previous, current in pairwise(chain):
            # Sin fuga: descriptivo; un paso de `window_months` deja ventanas sin datos comunes.
            step = pd.DateOffset(months=previous.params["window_months"])
            if current.estimation_end != previous.estimation_end + step:
                raise ValueError(
                    f"falta un eslabon en la cadena de {previous.method} entre "
                    f"{previous.estimation_end:%Y-%m-%d} y {current.estimation_end:%Y-%m-%d}"
                )
    return list(chains.values())


def _by_method(chains: Sequence[Sequence[FoldGraph]]) -> dict[str, list[Sequence[FoldGraph]]]:
    """Agrupa las cadenas por el metodo de sus grafos, en orden de llegada."""
    grouped: dict[str, list[Sequence[FoldGraph]]] = {}
    for chain in chains:
        if chain:
            grouped.setdefault(chain[0].method, []).append(chain)
    return grouped


def edge_retention(chains: Sequence[Sequence[FoldGraph]], *, max_steps: int = 8) -> pd.DataFrame:
    """Parte de las aristas de una ventana que siguen `step` ventanas despues, por metodo.

    `chance` es la densidad del grafo posterior y `chance_degree` el azar que conserva los grados.
    """
    rows = []
    for method, group in _by_method(chains).items():
        for step in range(1, max_steps + 1):
            n_pairs = at_risk = kept = same_sign = 0
            chance = chance_degree = 0.0
            for chain in group:
                # Sin fuga: descriptivo; mirar `step` ventanas delante es lo que se mide.
                for a, b in zip(chain, chain[step:], strict=False):
                    n_pairs += 1
                    common, ix_a, ix_b = align_common(a, b)
                    edges_a, edges_b = a.lag[ix_a] > 0, b.lag[ix_b] > 0
                    n_edges = int(edges_a.sum())
                    if not n_edges:
                        continue
                    both = edges_a & edges_b
                    at_risk += n_edges
                    kept += int(both.sum())
                    same_sign += int(
                        np.sum(np.sign(a.corr[ix_a][both]) == np.sign(b.corr[ix_b][both]))
                    )
                    # Con aristas en `a` hay al menos 2 monedas comunes: el divisor no es 0.
                    n = len(common)
                    chance += n_edges * int(edges_b.sum()) / (n * (n - 1))
                    chance_degree += float(degree_probabilities(edges_b)[edges_a].sum())
            if not n_pairs:
                continue
            divisor = at_risk or np.nan
            rows.append(
                {
                    "method": method,
                    "step": step,
                    "n_at_risk": at_risk,
                    "n_kept": kept,
                    "retention": kept / divisor,
                    "retention_same_sign": same_sign / divisor,
                    "chance": chance / divisor,
                    "chance_degree": chance_degree / divisor,
                }
            )
    return pd.DataFrame(rows, columns=RETENTION_COLUMNS)


def _signed_edges(graph: FoldGraph) -> dict[tuple[str, str], int]:
    """Aristas del grafo como `{(lider, seguidora): signo}`."""
    rows, cols = np.nonzero(graph.lag > 0)
    return {
        (graph.symbols[i], graph.symbols[j]): int(np.sign(graph.corr[i, j]))
        for i, j in zip(rows, cols, strict=True)
    }


def edge_spells(chains: Sequence[Sequence[FoldGraph]]) -> pd.DataFrame:
    """Rachas de ventanas consecutivas de cada arista dentro de cada cadena.

    Una racha queda censurada si llega al final o si el par deja de ser observable; `chain` se
    numera dentro de cada metodo y `start` es el fin de su primera ventana.
    """
    rows = []
    for method, group in _by_method(chains).items():
        for number, chain in enumerate(group):
            active: dict[tuple[str, str], dict] = {}
            previous: set[str] = set()
            # Sin fuga: descriptivo; se recorre en orden y cada paso usa la ventana y la anterior.
            for graph in chain:
                observable = set(observable_symbols(graph))
                edges = _signed_edges(graph)
                for pair in list(active):
                    seen = pair[0] in observable and pair[1] in observable
                    if seen and pair in edges:
                        spell = active[pair]
                        spell["length"] += 1
                        spell["sign_changes"] += edges[pair] != spell["sign"]
                        spell["sign"] = edges[pair]
                    else:
                        rows.append({**active.pop(pair), "censored": not seen})
                for pair in sorted(edges.keys() - active.keys()):
                    active[pair] = {
                        "method": method,
                        "chain": number,
                        "source": pair[0],
                        "target": pair[1],
                        "start": f"{graph.estimation_end:%Y-%m-%d}",
                        "length": 1,
                        "left_truncated": not (pair[0] in previous and pair[1] in previous),
                        "sign_changes": 0,
                        "sign": edges[pair],
                    }
                previous = observable
            rows.extend({**spell, "censored": True} for spell in active.values())
    table = pd.DataFrame(rows, columns=SPELL_COLUMNS)
    return table.sort_values(
        ["method", "chain", "start", "source", "target"], kind="stable"
    ).reset_index(drop=True)


def spell_survival(spells: pd.DataFrame, chance: Mapping[str, float]) -> pd.DataFrame:
    """Kaplan-Meier por metodo de las rachas vistas nacer: `survival` = P(durar mas de `length`).

    `chance` es la densidad de cada metodo y `length` va en ventanas; la curva acaba sin riesgo.
    """
    rows = []
    born = spells[~spells["left_truncated"].astype(bool)]
    for method, group in born.groupby("method", sort=False):
        lengths = group["length"].to_numpy(dtype=int)
        ended = ~group["censored"].to_numpy(dtype=bool)
        survival, median, table = 1.0, np.nan, []
        for length in range(1, int(lengths.max()) + 1):
            # De una censurada en `length` no se sabe si dura mas: no cuenta en riesgo en `length`.
            at_risk = int(np.sum((lengths > length) | ((lengths == length) & ended)))
            if not at_risk:
                break
            n_ended = int(np.sum((lengths == length) & ended))
            survival *= 1 - n_ended / at_risk
            if np.isnan(median) and survival <= 0.5 + 1e-12:
                median = length
            table.append(
                {
                    "method": method,
                    "length": length,
                    "n_at_risk": at_risk,
                    "n_ended": n_ended,
                    "survival": survival,
                    "chance_survival": chance.get(method, np.nan) ** length,
                }
            )
        rows.extend({**row, "median_length": median} for row in table)
    return pd.DataFrame(rows, columns=SURVIVAL_COLUMNS)


def edge_frequency(
    chains: Sequence[Sequence[FoldGraph]], *, min_observable: int = 4
) -> pd.DataFrame:
    """En cuantas de las ventanas en que es observable aparece cada par ordenado, aunque nunca.

    Las cadenas se solapan en meses: `share` no es duracion ni son observaciones independientes.
    """
    tables = []
    for method, group in _by_method(chains).items():
        graphs = [graph for chain in group for graph in chain]
        observable = [observable_symbols(graph) for graph in graphs]
        symbols = sorted(set().union(*observable))
        index = {symbol: i for i, symbol in enumerate(symbols)}
        seen = np.zeros((len(symbols), len(symbols)), dtype=int)
        present, positive = np.zeros_like(seen), np.zeros_like(seen)
        for graph, names in zip(graphs, observable, strict=True):
            ix = [index[name] for name in names]
            seen[np.ix_(ix, ix)] += 1
            for (source, target), sign in _signed_edges(graph).items():
                pair = index[source], index[target]
                present[pair] += 1
                positive[pair] += sign > 0
        valid = seen >= min_observable
        np.fill_diagonal(valid, False)
        rows, cols = np.nonzero(valid)
        n_observable, n_present = seen[rows, cols], present[rows, cols]
        n_positive = positive[rows, cols]
        n_negative = n_present - n_positive
        names = np.array(symbols, dtype=object)
        tables.append(
            pd.DataFrame(
                {
                    "method": method,
                    "source": names[rows],
                    "target": names[cols],
                    "n_observable": n_observable,
                    "n_present": n_present,
                    "share": n_present / n_observable,
                    # Signo mayoritario; 0 si hay empate o el par no aparece nunca.
                    "sign": np.sign(n_positive - n_negative),
                    "sign_share": np.divide(
                        np.maximum(n_positive, n_negative),
                        n_present,
                        out=np.full(len(rows), np.nan),
                        where=n_present > 0,
                    ),
                },
                columns=EDGE_COLUMNS,
            )
        )
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=EDGE_COLUMNS)
    return table.sort_values(
        ["method", "share", "n_present", "source", "target"],
        ascending=[True, False, False, True, True],
        kind="stable",
    ).reset_index(drop=True)
