"""Parecido entre grafos de lead-lag de ventanas distintas (MIAX-092).

Funciones puras sobre `FoldGraph` ya estimados: no se reestima nada.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from miax.graph.contract import FoldGraph
from miax.utils.logging import get_logger

log = get_logger(__name__)

# `in`: aristas que recibe la moneda; `out`: las que salen; `within`: recibidas de su categoria.
SIDES = ("in", "out", "within")
OVERLAP_COLUMNS = [
    "symbol",
    "n_a",
    "n_b",
    "n_shared",
    "n_union",
    "expected_shared",
    "cells",
]

_COUNT_FIELDS = ["n_common", "n_edges_a", "n_edges_b", "n_shared"]
_METRIC_FIELDS = [
    "jaccard",
    "jaccard_chance",
    "jaccard_excess",
    "jaccard_chance_degree",
    "jaccard_excess_degree",
    "sign_agreement",
    "lag_agreement",
    "cosine",
]
PAIR_COLUMNS = [
    "method",
    "end_a",
    "end_b",
    "gap_months",
    "shared_data",
    *_COUNT_FIELDS,
    *_METRIC_FIELDS,
]
DECAY_COLUMNS = [
    "method",
    "gap_months",
    "n_pairs",
    "n_valid",
    "jaccard",
    "jaccard_q25",
    "jaccard_q75",
    "jaccard_chance",
    "jaccard_excess",
    "jaccard_chance_degree",
    "jaccard_excess_degree",
    "sign_agreement",
    "lag_agreement",
    "cosine",
]


def degree_probabilities(
    adjacency: np.ndarray, *, tol: float = 1e-6, max_iter: int = 1000
) -> np.ndarray:
    """Probabilidad de cada arista dirigida al azar conservando los grados de entrada y salida.

    Modelo de configuracion dirigido (Squartini y Garlaschelli 2011), diagonal 0.
    """
    edges = np.array(adjacency, dtype=bool)
    np.fill_diagonal(edges, False)
    n = len(edges)
    k_out = edges.sum(axis=1).astype(float)
    k_in = edges.sum(axis=0).astype(float)
    probs = np.zeros((n, n))
    free = ~np.eye(n, dtype=bool)

    # Filas y columnas vacias o llenas se fijan en 0 o 1: su solucion esta en 0 o en infinito.
    changed = True
    while changed:
        changed = False
        # `probs.T`, `free.T` son vistas: la segunda pasada rellena las columnas.
        for p, mask, own, other in ((probs, free, k_out, k_in), (probs.T, free.T, k_in, k_out)):
            room = mask.sum(axis=1)
            full = (room > 0) & (own == room)
            settled = full | ((room > 0) & (own == 0))
            if not settled.any():
                continue
            ones = mask & full[:, None]
            p[ones] = 1.0
            other -= ones.sum(axis=0)
            own[full] = 0
            mask[settled] = False
            changed = True

    if not free.any():
        return probs
    scale = np.sqrt(k_out.sum())
    x, y = k_out / scale, k_in / scale
    for iteration in range(max_iter + 1):
        z = np.outer(x, y) * free
        p_free = z / (1 + z)
        error = max(
            np.abs(p_free.sum(axis=1) - k_out).max(), np.abs(p_free.sum(axis=0) - k_in).max()
        )
        if error < tol or iteration == max_iter:
            break
        # Primero `x` y despues `y` con la `x` nueva: en paralelo puede oscilar.
        denom = (free * y / (1 + z)).sum(axis=1)
        x = np.divide(k_out, denom, out=np.zeros(n), where=denom > 0)
        denom = (free * x[:, None] / (1 + np.outer(x, y))).sum(axis=0)
        y = np.divide(k_in, denom, out=np.zeros(n), where=denom > 0)
    if error >= tol:
        log.warning(
            "Azar por grados sin converger en %d iteraciones: error maximo de grado %.2g",
            max_iter,
            error,
        )
    return probs + p_free


def observable_symbols(graph: FoldGraph) -> tuple[str, ...]:
    """Monedas del grafo que el metodo pudo usar: `symbols` sin `params["dropped"]`."""
    dropped = set(graph.params.get("dropped", []))
    return tuple(s for s in graph.symbols if s not in dropped)


def align_common(
    a: FoldGraph, b: FoldGraph
) -> tuple[list[str], tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Monedas observables comunes, en el orden de `a`, y el indice de su submatriz en cada uno."""
    in_b = set(observable_symbols(b))
    common = [s for s in observable_symbols(a) if s in in_b]
    position_a = {s: i for i, s in enumerate(a.symbols)}
    position_b = {s: i for i, s in enumerate(b.symbols)}
    ix_a = np.ix_(*[np.array([position_a[s] for s in common], dtype=int)] * 2)
    ix_b = np.ix_(*[np.array([position_b[s] for s in common], dtype=int)] * 2)
    return common, ix_a, ix_b


def _check_comparable(a: FoldGraph, b: FoldGraph) -> None:
    """`ValueError` si los dos grafos no comparten metodo, intervalo y factor."""
    for name in ("method", "interval", "factor"):
        if getattr(a, name) != getattr(b, name):
            raise ValueError(
                f"grafos no comparables, {name}: {getattr(a, name)!r} y {getattr(b, name)!r}"
            )


def coin_overlap(
    a: FoldGraph,
    b: FoldGraph,
    *,
    side: str = "in",
    categories: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Aristas propias y compartidas de cada moneda observable comun; `side` es uno de `SIDES`.

    `expected_shared` es el azar `n_a * n_b / cells`; `within` exige `categories`.
    """
    if side not in SIDES:
        raise ValueError(f"side debe ser uno de {SIDES}: {side!r}")
    _check_comparable(a, b)
    common, ix_a, ix_b = align_common(a, b)
    n = len(common)
    allowed = ~np.eye(n, dtype=bool)
    if side == "within":
        if categories is None or not set(common) <= set(categories):
            raise ValueError("side='within' exige la categoria de cada moneda comun")
        labels = np.array([categories[s] for s in common], dtype=object)
        allowed &= labels[:, None] == labels[None, :]
    # Fila adelanta a columna: lo que recibe una moneda esta en su columna.
    axis = 1 if side == "out" else 0
    edges_a = (a.lag[ix_a] > 0) & allowed
    edges_b = (b.lag[ix_b] > 0) & allowed
    n_a, n_b = edges_a.sum(axis=axis), edges_b.sum(axis=axis)
    n_shared = (edges_a & edges_b).sum(axis=axis)
    cells = allowed.sum(axis=axis)
    expected = np.divide(n_a * n_b, cells, out=np.zeros(n), where=cells > 0)
    return pd.DataFrame(
        {
            "symbol": common,
            "n_a": n_a,
            "n_b": n_b,
            "n_shared": n_shared,
            "n_union": n_a + n_b - n_shared,
            "expected_shared": expected,
            "cells": cells,
        },
        columns=OVERLAP_COLUMNS,
    )


def graph_similarity(a: FoldGraph, b: FoldGraph) -> dict[str, float | int]:
    """Parecido de dos grafos en sus monedas observables comunes, alineadas por nombre.

    `jaccard_chance` es una aproximacion: cociente de esperanzas con las aristas puestas al azar.
    `jaccard_chance_degree` es la misma con el azar que conserva los grados de cada moneda.
    """
    _check_comparable(a, b)
    common, ix_a, ix_b = align_common(a, b)
    n = len(common)
    lag_a, lag_b = a.lag[ix_a], b.lag[ix_b]
    # La diagonal es 0 por contrato: no hace falta excluirla.
    edges_a, edges_b = lag_a > 0, lag_b > 0
    shared = edges_a & edges_b
    ma, mb, ms = int(edges_a.sum()), int(edges_b.sum()), int(shared.sum())
    result: dict[str, float | int] = {
        "n_common": n,
        "n_edges_a": ma,
        "n_edges_b": mb,
        "n_shared": ms,
        **dict.fromkeys(_METRIC_FIELDS, np.nan),
    }
    if n < 2:
        return result

    if ma + mb > 0:
        jaccard = ms / (ma + mb - ms)
        result["jaccard"] = jaccard
        for suffix, expected in (
            ("", ma * mb / (n * (n - 1))),
            (
                "_degree",
                float(np.sum(degree_probabilities(edges_a) * degree_probabilities(edges_b))),
            ),
        ):
            chance = expected / (ma + mb - expected)
            result[f"jaccard_chance{suffix}"] = chance
            if chance < 1:
                result[f"jaccard_excess{suffix}"] = (jaccard - chance) / (1 - chance)

    corr_a, corr_b = a.corr[ix_a], b.corr[ix_b]
    if ms:
        result["sign_agreement"] = float(
            np.mean(np.sign(corr_a[shared]) == np.sign(corr_b[shared]))
        )
        result["lag_agreement"] = float(np.mean(lag_a[shared] == lag_b[shared]))
    norm = float(np.linalg.norm(corr_a) * np.linalg.norm(corr_b))
    if norm > 0:
        result["cosine"] = float(np.sum(corr_a * corr_b) / norm)
    return result


def similarity_table(graphs: Sequence[FoldGraph]) -> pd.DataFrame:
    """Una fila por par de grafos (el `a` es el anterior), con su separacion en meses."""
    ordered = sorted(graphs, key=lambda g: g.estimation_end)
    windows = {g.params.get("window_months") for g in ordered}
    if ordered and (len(windows) != 1 or None in windows):
        raise ValueError(f"los grafos deben tener el mismo params['window_months']: {windows}")
    rows = []
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            end_a, end_b = a.estimation_end, b.estimation_end
            gap = 12 * (end_b.year - end_a.year) + end_b.month - end_a.month
            rows.append(
                {
                    "method": a.method,
                    "end_a": f"{end_a:%Y-%m-%d}",
                    "end_b": f"{end_b:%Y-%m-%d}",
                    "gap_months": gap,
                    # Sin fuga: descriptivo; con gap >= ventana los dos grafos no comparten datos.
                    "shared_data": max(0.0, 1 - gap / a.params["window_months"]),
                    **graph_similarity(a, b),
                }
            )
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def similarity_decay(table: pd.DataFrame) -> pd.DataFrame:
    """Resume los pares por metodo y separacion: medianas, que saltan los NaN, y cuartiles.

    `n_pairs` cuenta todos los pares y `n_valid` los que tienen `jaccard_excess`.
    """
    medians = {name: (name, "median") for name in _METRIC_FIELDS}
    decay = (
        table.groupby(["method", "gap_months"])
        .agg(
            n_pairs=("end_a", "size"),
            n_valid=("jaccard_excess", "count"),
            jaccard_q25=("jaccard", lambda s: s.quantile(0.25)),
            jaccard_q75=("jaccard", lambda s: s.quantile(0.75)),
            **medians,
        )
        .reset_index()
    )
    return decay[DECAY_COLUMNS]
