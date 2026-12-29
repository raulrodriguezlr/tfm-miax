"""Estabilidad de los grafos por ventana de la MIAX-091: parecido (092) y duracion (093)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from miax.eval.beta_study import TABLES_DIR
from miax.eval.graph_windows import DEFAULT_WINDOW_MONTHS, WINDOW_METHODS, load_window_graphs
from miax.graph.persistence import (
    disjoint_chains,
    edge_frequency,
    edge_retention,
    edge_spells,
    spell_survival,
)
from miax.graph.stability import similarity_decay, similarity_table
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class SimilarityResult:
    """Todos los pares, la serie temporal y el resumen por separacion."""

    pairs: pd.DataFrame
    series: pd.DataFrame
    decay: pd.DataFrame


def study_similarity(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    cache_dir: str | Path | None = None,
) -> SimilarityResult:
    """Compara los grafos guardados de cada metodo; la serie usa el paso minimo y la ventana."""
    if isinstance(methods, str) or not methods:
        raise ValueError(f"methods debe ser una lista no vacia: {methods!r}")
    tables, series = [], []
    for method in dict.fromkeys(methods):
        graphs = load_window_graphs(method, window_months=window_months, cache_dir=cache_dir)
        table = similarity_table(graphs)
        tables.append(table)
        # Sin fuga: descriptivo; solo el gap = ventana compara ventanas sin datos compartidos.
        series.append(table[table["gap_months"].isin([table["gap_months"].min(), window_months])])
    pairs = pd.concat(tables, ignore_index=True)
    return SimilarityResult(pairs, pd.concat(series, ignore_index=True), similarity_decay(pairs))


def _write_tables(
    tables: dict[str, pd.DataFrame], window_months: int, out_dir: str | Path, label: str
) -> list[Path]:
    """Escribe cada tabla en `stability_{nombre}_{ventana}m.csv` y devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = directory / f"stability_{name}_{window_months}m.csv"
        table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
        logger.info("%s: %s", label, path)
        paths.append(path)
    return paths


def write_similarity_tables(
    result: SimilarityResult,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    out_dir: str | Path = TABLES_DIR,
) -> list[Path]:
    """Escribe pares, serie y resumen en CSV y devuelve sus rutas."""
    tables = {"pairs": result.pairs, "series": result.series, "decay": result.decay}
    return _write_tables(tables, window_months, out_dir, "Tabla de parecido entre grafos")


@dataclass(frozen=True)
class PersistenceResult:
    """Retencion por paso, rachas, supervivencia y frecuencia de cada arista."""

    retention: pd.DataFrame
    spells: pd.DataFrame
    survival: pd.DataFrame
    edges: pd.DataFrame


def study_persistence(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    cache_dir: str | Path | None = None,
) -> PersistenceResult:
    """Mide cuanto duran las aristas de los grafos guardados, en cadenas sin solape."""
    if isinstance(methods, str) or not methods:
        raise ValueError(f"methods debe ser una lista no vacia: {methods!r}")
    chains = []
    for method in dict.fromkeys(methods):
        graphs = load_window_graphs(method, window_months=window_months, cache_dir=cache_dir)
        chains.extend(disjoint_chains(graphs))
    retention = edge_retention(chains)
    spells = edge_spells(chains)
    # El azar de la supervivencia es la densidad a un paso, elevada a la duracion.
    one_step = retention[retention["step"] == 1].set_index("method")["chance"]
    survival = spell_survival(spells, one_step.to_dict())
    return PersistenceResult(retention, spells, survival, edge_frequency(chains))


def write_persistence_tables(
    result: PersistenceResult,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    out_dir: str | Path = TABLES_DIR,
) -> list[Path]:
    """Escribe retencion, rachas, supervivencia y aristas en CSV y devuelve sus rutas."""
    tables = {
        "retention": result.retention,
        "spells": result.spells,
        "survival": result.survival,
        "edges": result.edges,
    }
    return _write_tables(tables, window_months, out_dir, "Tabla de persistencia de aristas")
