"""Metricas de red del grafo de lead-lag en los folds de D-37 (MIAX-073).

Por fold se construye el grafo de D-54 (factor media, BH y poda de D-58) y se miden grado,
fuerza, influencia y reciprocidad. Solo mide: no cambia el grafo ni el pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR, load_fold
from miax.eval.factor_sensitivity import fold_edges
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph import DEFAULT_MAX_IN_DEGREE, DEFAULT_MIN_ABS_CORR, prune_edges
from miax.graph.network import (
    GRAPH_METRIC_COLUMNS,
    NODE_METRIC_COLUMNS,
    graph_metrics,
    node_metrics,
)
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"

NODE_COLUMNS = ["fold", "symbol", *NODE_METRIC_COLUMNS, "rank_out"]
FOLD_COLUMNS = ["fold", *GRAPH_METRIC_COLUMNS, "error"]
LEADER_COLUMNS = [
    "symbol",
    "n_folds",
    "n_top",
    "median_net_strength",
    "median_influence",
    "median_rank_out",
]


class NetworkConsistencyError(RuntimeError):
    """Entradas incoherentes entre si (error de programacion), no un fallo de datos de un fold."""


class NetworkResult(NamedTuple):
    """Metricas por fold y moneda, resumen por fold y tabla de lideres entre folds."""

    nodes: pd.DataFrame
    folds: pd.DataFrame
    leaders: pd.DataFrame


def _fold_nodes(
    label: str, edges: pd.DataFrame, symbols: Sequence[str], damping: float
) -> pd.DataFrame:
    """Tabla por moneda de un fold con las metricas de nodo y `rank_out`."""
    out = node_metrics(edges, symbols, damping=damping).reset_index()
    # Posicion 1 = mayor `out_strength`; los empates se rompen por simbolo ascendente.
    order = out.sort_values(["out_strength", "symbol"], ascending=[False, True], kind="stable")
    out["rank_out"] = pd.Series(np.arange(1, len(out) + 1), index=order.index).reindex(out.index)
    out.insert(0, "fold", label)
    return out[NODE_COLUMNS]


def summarize_leaders(nodes: pd.DataFrame, *, top_k: int = 5) -> pd.DataFrame:
    """Por moneda: folds en los que esta, folds en el top `top_k` por `out_strength` y medianas.

    Una moneda sin fuerza de salida no cuenta como top aunque su posicion sea baja.
    """
    if top_k < 1:
        raise ValueError(f"top_k debe ser >= 1: {top_k}")
    rows: list[dict[str, object]] = []
    for symbol, group in nodes.groupby("symbol", sort=True):
        top = (group["rank_out"] <= top_k) & (group["out_strength"] > 0)
        rows.append(
            {
                "symbol": symbol,
                "n_folds": len(group),
                "n_top": int(top.sum()),
                "median_net_strength": float(group["net_strength"].median()),
                "median_influence": float(group["influence"].median()),
                "median_rank_out": float(group["rank_out"].median()),
            }
        )
    out = pd.DataFrame(rows, columns=LEADER_COLUMNS)
    return out.sort_values(
        ["n_top", "median_net_strength", "symbol"], ascending=[False, False, True], kind="stable"
    ).reset_index(drop=True)


def study_network(
    tests: Sequence[str] = DEFAULT_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    top_k: int = 5,
    damping: float = 0.85,
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    min_abs_corr: float = DEFAULT_MIN_ABS_CORR,
    max_in_degree: int | None = DEFAULT_MAX_IN_DEGREE,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> NetworkResult:
    """Metricas de red del grafo de D-54 (factor media y poda de D-58) en cada fold."""
    # Parametros de la API: se validan antes de cargar datos para no esconderlos como error de fold.
    if top_k < 1:
        raise ValueError(f"top_k debe ser >= 1: {top_k}")
    if not np.isfinite(damping) or not 0 < damping < 1:
        raise ValueError(f"damping debe estar en (0, 1): {damping}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if n_shifts < 1 or min_obs < 2:
        raise ValueError("n_shifts debe ser >= 1 y min_obs >= 2")
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
    node_frames: list[pd.DataFrame] = []
    rows: list[dict[str, object]] = []
    for test_start in starts:
        fold = load_fold(
            test_start,
            universe=frame,
            train_months=train_months,
            test_months=test_months,
            min_train_valid_share=min_train_valid_share,
            rebuild=rebuild,
            base_dir=base_dir,
            cache_dir=cache_dir,
        )
        try:
            raw = fold_edges(
                fold,
                MeanFactor,
                alpha=alpha,
                fdr_method=fdr_method,
                max_lag=max_lag,
                n_shifts=n_shifts,
                min_obs=min_obs,
                min_shift_rows=min_shift_rows,
            )
            edges = prune_edges(raw, min_abs_corr=min_abs_corr, max_in_degree=max_in_degree)
            outside = (set(edges["source"].astype(str)) | set(edges["target"].astype(str))) - set(
                fold.kept
            )
            if outside:
                # RuntimeError: no lo captura el except ValueError y aborta el estudio.
                raise NetworkConsistencyError(
                    f"aristas fuera de las monedas del fold: {sorted(outside)}"
                )
            fold_nodes = _fold_nodes(fold.label, edges, fold.kept, damping)
            row = {"fold": fold.label, **graph_metrics(edges, fold.kept), "error": ""}
        except ValueError as exc:  # FactorFitError, datos insuficientes y PageRank sin converger
            logger.warning("Fold %s sin metricas de red: %s", fold.label, exc)
            row = dict.fromkeys(FOLD_COLUMNS, np.nan)
            row.update(fold=fold.label, n_nodes=len(fold.kept), error=str(exc))
            rows.append(row)
            continue
        node_frames.append(fold_nodes)
        logger.info(
            "Fold %s: n_edges=%s top_leader=%s", fold.label, row["n_edges"], row["top_leader"]
        )
        rows.append(row)
    nodes = (
        pd.concat(node_frames, ignore_index=True)
        if node_frames
        else pd.DataFrame(columns=NODE_COLUMNS)
    )
    leaders = (
        summarize_leaders(nodes, top_k=top_k)
        if len(nodes)
        else pd.DataFrame(columns=LEADER_COLUMNS)
    )
    return NetworkResult(nodes, pd.DataFrame(rows, columns=FOLD_COLUMNS), leaders)


def write_network_tables(result: NetworkResult, *, out_dir: str | Path = TABLES_DIR) -> list[Path]:
    """Escribe `network_nodes.csv`, `network_folds.csv` y `network_leaders.csv`; devuelve rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in (
        ("nodes", result.nodes),
        ("folds", result.folds),
        ("leaders", result.leaders),
    ):
        path = directory / f"network_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas de metricas de red: %s", ", ".join(str(p) for p in paths))
    return paths
