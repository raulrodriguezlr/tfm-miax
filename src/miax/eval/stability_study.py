"""Serie temporal del parecido entre los grafos por ventana de la MIAX-091 (MIAX-092)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from miax.eval.beta_study import TABLES_DIR
from miax.eval.graph_windows import DEFAULT_WINDOW_MONTHS, WINDOW_METHODS, load_window_graphs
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


def write_similarity_tables(
    result: SimilarityResult,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    out_dir: str | Path = TABLES_DIR,
) -> list[Path]:
    """Escribe pares, serie y resumen en CSV y devuelve sus rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in (
        ("pairs", result.pairs),
        ("series", result.series),
        ("decay", result.decay),
    ):
        path = directory / f"stability_{name}_{window_months}m.csv"
        table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
        logger.info("Tabla de parecido entre grafos: %s", path)
        paths.append(path)
    return paths
