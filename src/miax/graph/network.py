"""Metricas de red del grafo de lead-lag: grado, fuerza, influencia y reciprocidad (MIAX-073).

Convencion D-47: la arista `source -> target` dice que `source` adelanta a `target`; `weight` es
`|corr|`. Funciones puras sobre aristas ya calculadas: no miran datos, no hay fuga.
"""

from __future__ import annotations

from collections.abc import Sequence

import networkx as nx
import numpy as np
import pandas as pd

_REQUIRED = ["source", "target", "weight"]

NODE_METRIC_COLUMNS = [
    "out_degree",
    "in_degree",
    "out_strength",
    "in_strength",
    "net_strength",
    "influence",
    "reciprocity",
]
GRAPH_METRIC_COLUMNS = [
    "n_nodes",
    "n_edges",
    "density",
    "n_isolated",
    "reciprocity",
    "gini_out_strength",
    "top_leader",
    "top_leader_share",
]


def _validate(edges: pd.DataFrame, symbols: Sequence[str]) -> None:
    """Comprueba columnas, simbolos unicos, pesos validos y aristas sin duplicar ni salirse."""
    missing = [c for c in _REQUIRED if c not in edges.columns]
    if missing:
        raise ValueError(f"faltan columnas {missing}: pasar antes las aristas por build_edges")
    names = [str(s) for s in symbols]
    if len(set(names)) != len(names):
        raise ValueError("symbols tiene valores repetidos")
    weight = edges["weight"].astype("float64")
    if (~np.isfinite(weight)).any() or (weight < 0).any():
        raise ValueError("hay aristas con weight no finito o negativo")
    source = edges["source"].astype(str)
    target = edges["target"].astype(str)
    unknown = (set(source) | set(target)) - set(names)
    if unknown:
        raise ValueError(f"aristas con simbolos fuera de symbols: {sorted(unknown)}")
    if (source == target).any():
        raise ValueError("hay aristas de un simbolo consigo mismo")
    if pd.DataFrame({"s": source, "t": target}).duplicated().any():
        raise ValueError("hay aristas duplicadas (mismo source y target)")


def _graph(edges: pd.DataFrame, names: list[str]) -> nx.DiGraph:
    """Grafo dirigido con nodos y aristas insertados en orden fijo, sin depender del de entrada."""
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(names))
    rows = sorted(
        zip(
            edges["source"].astype(str),
            edges["target"].astype(str),
            edges["weight"].astype("float64"),
            strict=True,
        )
    )
    graph.add_weighted_edges_from(rows)
    return graph


def node_metrics(
    edges: pd.DataFrame,
    symbols: Sequence[str],
    *,
    damping: float = 0.85,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> pd.DataFrame:
    """Metricas por moneda (todas las de `symbols`, tambien las aisladas), indexadas por simbolo.

    `influence` es el PageRank ponderado sobre el grafo invertido, con suma 1; sin aristas sale
    uniforme (1/N). `reciprocity` es NaN si no hay aristas salientes. Si PageRank no converge,
    lanza ValueError.
    """
    if not np.isfinite(damping) or not 0 < damping < 1:
        raise ValueError(f"damping debe estar en (0, 1): {damping}")
    _validate(edges, symbols)
    names = sorted(str(s) for s in symbols)
    graph = _graph(edges, names)
    out = pd.DataFrame(index=pd.Index(names, name="symbol"), columns=NODE_METRIC_COLUMNS)
    out["out_degree"] = [graph.out_degree(n) for n in names]
    out["in_degree"] = [graph.in_degree(n) for n in names]
    out["out_strength"] = [graph.out_degree(n, weight="weight") for n in names]
    out["in_strength"] = [graph.in_degree(n, weight="weight") for n in names]
    out["net_strength"] = out["out_strength"] - out["in_strength"]
    if names:
        # Invertido: quien adelanta a monedas que a su vez adelantan a otras acumula influencia.
        try:
            rank = nx.pagerank(
                graph.reverse(copy=True),
                alpha=damping,
                weight="weight",
                max_iter=max_iter,
                tol=tol,
            )
        except nx.PowerIterationFailedConvergence as exc:
            raise ValueError(f"PageRank no converge en {max_iter} iteraciones: {exc}") from exc
        out["influence"] = [rank[n] for n in names]
    recip = []
    for n in names:
        successors = list(graph.successors(n))
        recip.append(
            sum(graph.has_edge(t, n) for t in successors) / len(successors)
            if successors
            else np.nan
        )
    out["reciprocity"] = recip
    return out.astype(
        {
            "out_degree": "int64",
            "in_degree": "int64",
            **{c: "float64" for c in NODE_METRIC_COLUMNS[2:]},
        }
    )


def _gini(values: np.ndarray) -> float:
    """Gini de valores >= 0 (0 todos iguales, (N-1)/N uno solo con todo); NaN si suman 0."""
    n = values.size
    total = float(values.sum())
    if n == 0 or total <= 0:
        return float("nan")
    ordered = np.sort(values)
    ranks = np.arange(1, n + 1)
    return float(((2 * ranks - n - 1) * ordered).sum() / (n * total))


def graph_metrics(edges: pd.DataFrame, symbols: Sequence[str]) -> dict[str, object]:
    """Resumen del grafo: tamano, densidad, aislados, reciprocidad, desigualdad y lider."""
    _validate(edges, symbols)
    names = sorted(str(s) for s in symbols)
    graph = _graph(edges, names)
    n, m = len(names), graph.number_of_edges()
    strength = pd.Series({k: graph.out_degree(k, weight="weight") for k in names}, dtype="float64")
    total = float(strength.sum())
    row: dict[str, object] = dict.fromkeys(GRAPH_METRIC_COLUMNS, np.nan)
    row.update(
        n_nodes=n,
        n_edges=m,
        n_isolated=sum(graph.degree(k) == 0 for k in names),
        top_leader=None,
    )
    if n >= 2:
        row["density"] = m / (n * (n - 1))
    if m:
        row["reciprocity"] = sum(graph.has_edge(t, s) for s, t in graph.edges) / m
    row["gini_out_strength"] = _gini(strength.to_numpy(dtype="float64"))
    if total > 0:
        # Empate por simbolo ascendente (los nombres ya van ordenados).
        leader = str(strength.idxmax())
        row["top_leader"] = leader
        row["top_leader_share"] = float(strength[leader] / total)
    return row
