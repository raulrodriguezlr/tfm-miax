"""Matrices de adyacencia (pesos y lags) a partir de la lista de aristas del lead-lag."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from miax.utils import get_logger

log = get_logger(__name__)

_REQUIRED = ["source", "target", "lag", "weight", "corr"]


def _positions(
    edges: pd.DataFrame, symbols: Sequence[str], *, need_lag: bool
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Valida aristas y nodos; devuelve simbolos y posiciones fila/columna de cada arista."""
    missing = [c for c in _REQUIRED if c not in edges.columns]
    if missing:
        raise ValueError(f"faltan columnas {missing}: pasar antes la tabla por build_edges")
    if isinstance(symbols, str):
        raise TypeError("symbols debe ser una secuencia de simbolos, no un str")
    nodes = list(symbols)
    if len(set(nodes)) != len(nodes):
        raise ValueError("symbols contiene duplicados")
    # Se pasa a object para que columnas categoricas con categorias distintas sean comparables.
    src = edges["source"].astype(object)
    tgt = edges["target"].astype(object)
    if edges.duplicated(["source", "target"]).any():
        raise ValueError("hay aristas duplicadas (mismo par source, target)")
    if (src == tgt).any():
        raise ValueError("hay autolazos (source == target)")
    weight = edges["weight"].astype("float64")
    if (~np.isfinite(weight) | (weight < 0)).any():
        raise ValueError("hay aristas con weight no finito o negativo")
    if (~np.isfinite(edges["corr"].astype("float64"))).any():
        raise ValueError("hay aristas con corr no finita")
    if need_lag and edges["lag"].isna().any():
        raise ValueError("hay aristas con lag nulo")
    if need_lag:
        lag = edges["lag"].dropna().astype("float64")
        if (lag != np.round(lag)).any():
            raise ValueError("hay aristas con lag no entero")

    index = pd.Index(nodes)
    rows = index.get_indexer(src)
    cols = index.get_indexer(tgt)
    unknown = sorted(set(src[rows < 0]) | set(tgt[cols < 0]), key=str)
    if unknown:
        raise ValueError(f"aristas con simbolos que no estan en symbols: {unknown}")
    n = len(nodes)
    density = len(edges) / (n * (n - 1)) if n > 1 else 0.0
    log.info("adyacencia: %d nodos, %d aristas, densidad %.4f", n, len(edges), density)
    return nodes, rows, cols


def _frame(values: np.ndarray, nodes: list[str]) -> pd.DataFrame:
    """Envuelve una matriz en un DataFrame con indice `source` y columnas `target`."""
    return pd.DataFrame(
        values,
        index=pd.Index(nodes, name="source"),
        columns=pd.Index(nodes, name="target"),
    )


def build_adjacency(
    edges: pd.DataFrame, symbols: Sequence[str], *, signed: bool = False
) -> pd.DataFrame:
    """Matriz con filas=origen y columnas=destino; valor `weight`, o `corr` si `signed`."""
    # Sin fuga: funcion pura sobre aristas ya calculadas dentro del fold.
    nodes, rows, cols = _positions(edges, symbols, need_lag=False)
    values = np.zeros((len(nodes), len(nodes)), dtype="float64")
    column = "corr" if signed else "weight"
    # "+ 0.0" normaliza -0.0 a 0.0.
    values[rows, cols] = edges[column].to_numpy(dtype="float64") + 0.0
    return _frame(values, nodes)


def lag_matrix(edges: pd.DataFrame, symbols: Sequence[str]) -> pd.DataFrame:
    """Matriz de lags con la misma forma que la adyacencia y `<NA>` donde no hay arista."""
    # Sin fuga: funcion pura sobre aristas ya calculadas dentro del fold.
    nodes, rows, cols = _positions(edges, symbols, need_lag=True)
    values = np.zeros((len(nodes), len(nodes)), dtype="int64")
    mask = np.ones((len(nodes), len(nodes)), dtype=bool)
    values[rows, cols] = edges["lag"].to_numpy(dtype="int64")
    mask[rows, cols] = False
    return _frame(values, nodes).astype("Int64").mask(mask)
