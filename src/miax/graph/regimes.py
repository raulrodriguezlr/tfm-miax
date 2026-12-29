"""Rupturas en la secuencia de grafos de lead-lag (MIAX-094).

Funciones puras: novedad local (Foote 2000) sobre las coincidencias entre ventanas frente al azar.
El umbral no sale de aqui, sino de series sinteticas sin ruptura (`miax.eval.stability_study`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from miax.graph.contract import FoldGraph
from miax.graph.stability import graph_similarity, observable_symbols


def _restrict(graph: FoldGraph, symbols: Sequence[str]) -> FoldGraph:
    """El subgrafo de las monedas pedidas; las que el grafo no tiene se ignoran."""
    wanted = set(symbols)
    keep = [i for i, s in enumerate(graph.symbols) if s in wanted]
    ix = np.ix_(keep, keep)
    return replace(
        graph,
        symbols=tuple(graph.symbols[i] for i in keep),
        weight=graph.weight[ix],
        corr=graph.corr[ix],
        lag=graph.lag[ix],
    )


def lift_matrix(
    graphs: Sequence[FoldGraph], *, symbols: Sequence[str] | None = None
) -> pd.DataFrame:
    """Coincidencias de cada par de ventanas entre las esperadas al azar, en orden y diagonal 0.

    Indexada por `estimation_start`; `attrs["min_common"]` es el menor numero de monedas comunes.
    """
    ordered = sorted(graphs, key=lambda g: g.estimation_end)
    if symbols is not None:
        ordered = [_restrict(g, symbols) for g in ordered]
    n = len(ordered)
    values = np.zeros((n, n))
    empty, common = [], []
    for i in range(n):
        for j in range(i + 1, n):
            # Sin fuga: descriptivo; compara grafos ya estimados, no alimenta ningun modelo.
            row = graph_similarity(ordered[i], ordered[j])
            common.append(row["n_common"])
            edges = row["n_edges_a"] * row["n_edges_b"]
            if not edges:
                a, b = ordered[i].estimation_start, ordered[j].estimation_start
                empty.append(f"{a:%Y-%m-%d}/{b:%Y-%m-%d}")
                continue
            possible = row["n_common"] * (row["n_common"] - 1)
            values[i, j] = values[j, i] = row["n_shared"] * possible / edges
    if empty:
        raise ValueError(f"{len(empty)} pares de ventanas sin aristas: {', '.join(empty[:10])}")
    labels = pd.Index([g.estimation_start for g in ordered])
    frame = pd.DataFrame(values, index=labels, columns=labels)
    frame.attrs["min_common"] = min(common, default=0)
    return frame


def presence_tensors(graphs: Sequence[FoldGraph]) -> tuple[np.ndarray, np.ndarray]:
    """Monedas observables (ventanas x N) y sus aristas (ventanas x N x N) en 0/1, en orden.

    N es la union de monedas de todas las ventanas, ordenadas por nombre.
    """
    ordered = sorted(graphs, key=lambda g: g.estimation_end)
    names = sorted({s for g in ordered for s in g.symbols})
    index = {s: i for i, s in enumerate(names)}
    seen = np.zeros((len(ordered), len(names)))
    edge = np.zeros((len(ordered), len(names), len(names)))
    for window, graph in enumerate(ordered):
        observable = observable_symbols(graph)
        keep = [graph.symbols.index(s) for s in observable]
        position = [index[s] for s in observable]
        seen[window, position] = 1
        edge[window][np.ix_(position, position)] = graph.lag[np.ix_(keep, keep)] > 0
    return seen, edge


def tensor_lift(seen: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """La matriz de `lift_matrix` calculada de una vez desde los tensores, con diagonal 0.

    Un par sin aristas queda en NaN: `change_contrast` solo falla si llega a usarlo.
    """
    n = len(seen)
    flat = edge.reshape(n, -1)
    pairs = (seen[:, :, None] * seen[:, None, :]).reshape(n, -1)
    # `own[i, j]`: aristas de la ventana i entre monedas que tambien estan en la j.
    own = flat @ pairs.T
    common = seen @ seen.T
    expected = own * own.T
    lift = np.divide(
        (flat @ flat.T) * common * (common - 1),
        expected,
        out=np.full((n, n), np.nan),
        where=expected > 0,
    )
    np.fill_diagonal(lift, 0)
    return lift


def plant_break(
    seen: np.ndarray,
    edge: np.ndarray,
    cut: int,
    coins: Sequence[int],
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Desde la ventana `cut` rota entre si las monedas `coins` (indices) en un ciclo al azar.

    Devuelve copias con su presencia y sus aristas cambiadas; las ventanas anteriores no se tocan.
    """
    if len(set(coins)) < 2:
        raise ValueError(f"hacen falta al menos 2 monedas distintas: {len(set(coins))}")
    if not 0 < cut < len(seen):
        raise ValueError(f"cut debe estar entre 1 y {len(seen) - 1}: {cut}")
    order = rng.permutation(np.unique(coins))
    swap = np.arange(seen.shape[1])
    # Un solo ciclo: ninguna moneda pedida se queda en su sitio.
    swap[order] = np.roll(order, 1)
    new_seen, new_edge = seen.copy(), edge.copy()
    # Sin fuga: ruptura inventada para medir deteccion, no se predice nada.
    new_seen[cut:] = seen[cut:][:, swap]
    new_edge[cut:] = edge[cut:][:, swap][:, :, swap]
    return new_seen, new_edge


def change_contrast(lift: np.ndarray, half_width: int) -> np.ndarray:
    """Contraste de cambio en los cortes `half_width..n - half_width`, centrado y en MAD.

    Distancia `-lift` que cruza el corte menos la de dentro de cada lado. Todos los cortes usan
    las mismas separaciones: una deriva constante solo suma una constante, que el centrado quita.
    """
    distance = -np.asarray(lift, dtype=float)
    n = len(distance)
    if half_width < 2 or n < 4 * half_width:
        raise ValueError(f"se exige half_width >= 2 y n >= 4*half_width: {half_width}, {n}")
    inside = np.triu_indices(half_width, 1)
    scores = []
    for cut in range(half_width, n - half_width + 1):
        before, after = slice(cut - half_width, cut), slice(cut, cut + half_width)
        within = (
            distance[before, before][inside].mean() + distance[after, after][inside].mean()
        ) / 2
        scores.append(distance[before, after].mean() - within)
    scores = np.array(scores)
    # Sin fuga: descriptivo; centro y escala usan la serie entera a proposito, no predice nada.
    centred = scores - np.median(scores)
    mad = 1.4826 * np.median(np.abs(centred))
    if not mad > 0:
        raise ValueError(
            "el contraste no varia (MAD 0) o usa pares sin aristas: no se puede escalar"
        )
    return centred / mad


def find_breaks(contrast: np.ndarray, half_width: int, threshold: float) -> list[int]:
    """Cortes que superan `threshold`, de mayor a menor y separados al menos `half_width`.

    Cada posicion es la primera ventana del tramo nuevo; `contrast[0]` es el corte `half_width`.
    """
    if half_width < 1:
        raise ValueError(f"se exige half_width >= 1: {half_width}")
    values = np.asarray(contrast, dtype=float)
    cuts = np.arange(len(values)) + half_width
    free = np.ones(len(values), dtype=bool)
    found: list[int] = []
    while free.any():
        best = int(np.argmax(np.where(free, values, -np.inf)))
        if not values[best] > threshold:
            break
        found.append(int(cuts[best]))
        free &= np.abs(cuts - cuts[best]) >= half_width
    return found
