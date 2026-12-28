"""Grafo causal (PCMCI) de cada fold de D-37, estimado solo con su train (MIAX-087)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph.contract import (
    GRAPH_DIR,
    FoldGraph,
    build_fold_graph,
    graph_path,
    save_fold_graph,
)
from miax.graph.fdr import FdrMethod
from miax.graph.pcmci import pcmci_edges, run_pcmci
from miax.graph.prune import TRAIN_PRUNING, prune_edges
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.config import REPO_ROOT
from miax.utils.folds import WALK_FORWARD_TESTS, check_holdout
from miax.utils.logging import get_logger
from miax.utils.parallel import run_bounded

if TYPE_CHECKING:
    from miax.eval.beta_study import FoldData

log = get_logger(__name__)

# Las tres forman el nombre de la carpeta de los grafos.
CAUSAL_METHOD = "pcmci"
CAUSAL_INTERVAL = "5m"
CAUSAL_FACTOR = "mean"
# Configuracion a 5 min; los valores por defecto de `run_pcmci` son los de 1 min.
CAUSAL_TAU_MAX = 1
CAUSAL_VOL_WINDOW = 12  # D-72
CAUSAL_VOL_MIN_PERIODS = 6  # D-72
CAUSAL_PC_ALPHA = 0.05
CAUSAL_ALPHA = 0.05
CAUSAL_FDR_METHOD: FdrMethod = "bh"
CAUSAL_MIN_VALID_SHARE = 0.5
# D-77: hoy no poda, pero se pasa por `prune_edges` por si la decision cambia.
CAUSAL_MIN_ABS_CORR, CAUSAL_MAX_IN_DEGREE = TRAIN_PRUNING[CAUSAL_METHOD]

# Fallos esperables de un fold: se anotan en su fila y no paran a los demas.
_FOLD_ERRORS = (ValueError, OSError, RuntimeError, MemoryError)
_COUNT_COLUMNS = ["n_nodes", "n_dropped", "n_edges", "n_isolated", "n_rows"]
BUILD_COLUMNS = [
    "fold",
    "n_nodes",
    "n_dropped",
    "dropped",
    "n_edges",
    "density",
    "n_isolated",
    "n_rows",
    "path",
    "error",
]


def causal_fold_graph(
    fold: FoldData,
    *,
    tau_max: int = CAUSAL_TAU_MAX,
    vol_window: int | None = CAUSAL_VOL_WINDOW,
    vol_min_periods: int | None = CAUSAL_VOL_MIN_PERIODS,
    pc_alpha: float = CAUSAL_PC_ALPHA,
    alpha: float = CAUSAL_ALPHA,
    fdr_method: FdrMethod = CAUSAL_FDR_METHOD,
    min_valid_share: float = CAUSAL_MIN_VALID_SHARE,
    min_abs_corr: float = CAUSAL_MIN_ABS_CORR,
    max_in_degree: int | None = CAUSAL_MAX_IN_DEGREE,
    base_dir: str | Path = DEFAULT_BASE_DIR,
) -> FoldGraph:
    """Grafo PCMCI de un fold con los residuos de 5 min de su train; sus nodos son `fold.kept`.

    Las monedas que PCMCI descarta quedan como nodos aislados.
    """
    # Import diferido: `miax.eval` importa `miax.graph`.
    from miax.eval.beta_study import horizon_residuals

    if len(fold.kept) < 2:
        raise ValueError(
            f"Fold {fold.label}: menos de 2 monedas con datos en train ({len(fold.kept)}); "
            "revisa la cache de velas con `python -m miax.ingest sync`"
        )
    # Sin fuga: factor y residuos solo con [train_start, test_start), antes del test (D-05).
    residuals = horizon_residuals(
        fold, MeanFactor, CAUSAL_INTERVAL, part="train", base_dir=base_dir
    )
    # Sin fuga: tau_min=1, cada causa es anterior a su efecto dentro del train.
    result = run_pcmci(
        residuals,
        tau_max=tau_max,
        pc_alpha=pc_alpha,
        vol_window=vol_window,
        vol_min_periods=vol_min_periods,
        min_valid_share=min_valid_share,
        drop_unusable=True,
    )
    if result.dropped:
        log.warning(
            "Fold %s: %d monedas sin datos para PCMCI quedan como nodos aislados: %s",
            fold.label,
            len(result.dropped),
            ", ".join(result.dropped),
        )
    edges = pcmci_edges(result, alpha=alpha, method=fdr_method, one_per_pair=True)
    edges = prune_edges(edges, min_abs_corr=min_abs_corr, max_in_degree=max_in_degree)
    params = {
        "alpha": alpha,
        "fdr_method": fdr_method,
        "max_lag": tau_max,
        "pc_alpha": pc_alpha,
        "vol_window": vol_window,
        "vol_min_periods": vol_min_periods,
        "min_valid_share": min_valid_share,
        "min_abs_corr": min_abs_corr,
        "max_in_degree": max_in_degree,
        "n_rows": len(residuals),
        "dropped": list(result.dropped),
        "factor_excluded": list(fold.factor_excluded),
    }
    # Sin fuga: la estimacion acaba en test_start (limite exclusivo).
    return build_fold_graph(
        edges,
        fold.kept,
        test_start=fold.test_start,
        estimation_start=fold.train_start,
        estimation_end=fold.test_start,
        factor=CAUSAL_FACTOR,
        method=CAUSAL_METHOD,
        interval=CAUSAL_INTERVAL,
        params=params,
    )


def fold_starts(tests: Sequence[str], jobs: int) -> list[pd.Timestamp]:
    """Valida `tests` y `jobs` sin leer datos y da los inicios de test sin repetir y ordenados."""
    # Import diferido: `miax.eval` importa `miax.graph`.
    from miax.eval.beta_study import fold_windows

    if isinstance(jobs, bool) or not isinstance(jobs, Integral) or jobs < 1:
        raise ValueError(f"jobs debe ser un entero >= 1: {jobs!r}")
    if isinstance(tests, str) or not tests:
        raise ValueError(f"tests debe ser una lista no vacia de fechas: {tests!r}")
    starts: list[pd.Timestamp] = []
    for text in tests:
        start = pd.Timestamp(text, tz="UTC")
        if pd.isna(start):
            raise ValueError(f"fecha no valida: {text!r}")
        # Sin fuga: el fold ha de empezar en trimestre y no tocar la reserva de 2026 (D-37).
        check_holdout(start, fold_windows(start)[2], allow_holdout=False)
        starts.append(start)
    return sorted(dict.fromkeys(starts))


def _relative(path: Path) -> str:
    """Ruta relativa a la raiz del repo si cae dentro; si no, tal cual."""
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else str(path)


def _error_text(exc: BaseException) -> str:
    """Texto del error; nunca vacio, porque `error` vacio significa que el fold salio bien."""
    return str(exc) or type(exc).__name__


def _estimate_fold(
    fold: FoldData, base_dir: str | Path, cache_dir: str | Path
) -> dict[str, object]:
    """Estima y guarda el grafo de un fold, o da su error; de modulo para otro proceso."""
    row: dict[str, object] = {"fold": fold.label, "n_nodes": len(fold.kept), "error": ""}
    try:
        graph = causal_fold_graph(fold, base_dir=base_dir)
        # Se guarda ya: un fallo en otro fold no pierde lo hecho.
        path = save_fold_graph(graph, cache_dir=cache_dir)
    except _FOLD_ERRORS as exc:
        row["error"] = _error_text(exc)
        return row
    linked = graph.lag > 0
    n = graph.n_nodes
    dropped = graph.params["dropped"]
    row.update(
        n_dropped=len(dropped),
        dropped=";".join(dropped),
        n_edges=graph.n_edges,
        density=graph.n_edges / (n * (n - 1)) if n >= 2 else 0.0,
        n_isolated=int(np.count_nonzero(~(linked.any(axis=0) | linked.any(axis=1)))),
        n_rows=graph.params["n_rows"],
        path=_relative(path),
    )
    return row


def build_causal_graphs(
    tests: Sequence[str] = WALK_FORWARD_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    jobs: int = 1,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    panel_dir: str | Path = PANEL_DIR,
    cache_dir: str | Path = GRAPH_DIR,
) -> pd.DataFrame:
    """Estima y guarda un grafo causal por fold; da una fila por fold, con `error` si falla."""
    # Import diferido: `miax.eval` importa `miax.graph`.
    from miax.eval.beta_study import load_fold

    starts = fold_starts(tests, jobs)
    frame = load_universe() if universe is None else universe
    failed: dict[pd.Timestamp, str] = {}

    def tasks() -> Iterator[tuple[pd.Timestamp, tuple[object, ...]]]:
        for start in starts:
            try:
                fold = load_fold(
                    start,
                    universe=frame,
                    rebuild=rebuild,
                    base_dir=base_dir,
                    cache_dir=panel_dir,
                )
            except _FOLD_ERRORS as exc:
                failed[start] = _error_text(exc)
                continue
            # Sin fuga: el test no llega al calculo; PCMCI lee su train de la cache de velas.
            fold = fold._replace(
                returns_train=fold.returns_train.iloc[0:0],
                returns_test=fold.returns_test.iloc[0:0],
            )
            yield start, (fold, base_dir, cache_dir)
            del fold  # no retener el fold mientras se espera hueco

    done = run_bounded(_estimate_fold, tasks(), jobs)
    rows: list[dict[str, object]] = []
    for start in starts:
        row = done.get(start) or {"fold": f"{start:%Y-%m-%d}", "error": failed[start]}
        if row["error"]:
            log.warning("Fold %s sin grafo: %s", row["fold"], row["error"])
            previous = graph_path(
                start,
                method=CAUSAL_METHOD,
                interval=CAUSAL_INTERVAL,
                factor=CAUSAL_FACTOR,
                cache_dir=cache_dir,
            )
            if previous.is_file():
                log.warning(
                    "Fold %s: el fichero %s es de una ejecucion anterior", row["fold"], previous
                )
        rows.append(row)
    table = pd.DataFrame(rows, columns=BUILD_COLUMNS)
    table[_COUNT_COLUMNS] = table[_COUNT_COLUMNS].astype("Int64")
    table["density"] = table["density"].astype("float64")
    table[["dropped", "path"]] = table[["dropped", "path"]].fillna("")
    return table
