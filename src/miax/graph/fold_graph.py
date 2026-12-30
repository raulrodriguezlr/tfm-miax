"""Grafos de cada fold de D-37, causal (PCMCI) y de correlacion, solo con su train."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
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
from miax.graph.edges import build_edges
from miax.graph.fdr import FdrMethod, fdr_table
from miax.graph.pcmci import pcmci_edges, run_pcmci
from miax.graph.prune import TRAIN_PRUNING, prune_edges
from miax.graph.significance import Engine, Method, lead_lag_pvalues, placebo_calibration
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

# Grafo de correlacion a 1 min (MIAX-137): los parametros de `lead_lag_pvalues` y del placebo.
CORRELATION_METHOD = "lead_lag"
CORRELATION_INTERVAL = "1m"
CORRELATION_FACTOR = "mean"
CORRELATION_MAX_LAG = 5
CORRELATION_PVALUE_METHOD: Method = "pooled"
CORRELATION_N_SHIFTS = 199
CORRELATION_MIN_SHIFT_ROWS = 1440
CORRELATION_SEED = 64
CORRELATION_MIN_OBS = 1000
CORRELATION_VOL_WINDOW = 60  # D-49
CORRELATION_VOL_MIN_PERIODS = 30
CORRELATION_ENGINE: Engine = "direct"
CORRELATION_ALPHA = 0.05
CORRELATION_FDR_METHOD: FdrMethod = "bh"
CORRELATION_MIN_ABS_CORR, CORRELATION_MAX_IN_DEGREE = TRAIN_PRUNING[CORRELATION_METHOD]
CORRELATION_PLACEBO_LAGS = (61, 62, 63, 64, 65)  # D-50
CORRELATION_PLACEBO_ALPHA = 0.05
CORRELATION_PLACEBO_MAX_FRACTION = 0.10

# Intervalo al que se estima el grafo de cada metodo.
INTERVAL_BY_METHOD: Mapping[str, str] = MappingProxyType(
    {CORRELATION_METHOD: CORRELATION_INTERVAL, CAUSAL_METHOD: CAUSAL_INTERVAL}
)

# Fallos esperables de un fold: se anotan en su fila y no paran a los demas.
_FOLD_ERRORS = (ValueError, OSError, RuntimeError, MemoryError)
_COUNT_COLUMNS = ["n_nodes", "n_dropped", "n_edges_raw", "n_edges", "n_isolated", "n_rows"]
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
CORRELATION_BUILD_COLUMNS = [
    "fold",
    "n_nodes",
    "n_edges_raw",
    "n_edges",
    "density",
    "n_isolated",
    "n_rows",
    "placebo_fraction",
    "placebo_passed",
    "path",
    "error",
]


def _check_coins(fold: FoldData) -> None:
    """`ValueError` si el fold no tiene al menos 2 monedas: no hay pares que estimar."""
    if len(fold.kept) < 2:
        raise ValueError(
            f"Fold {fold.label}: menos de 2 monedas con datos en train ({len(fold.kept)}); "
            "revisa la cache de velas con `python -m miax.ingest sync`"
        )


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

    _check_coins(fold)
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


def correlation_fold_graph(
    fold: FoldData,
    *,
    max_lag: int = CORRELATION_MAX_LAG,
    pvalue_method: Method = CORRELATION_PVALUE_METHOD,
    n_shifts: int = CORRELATION_N_SHIFTS,
    min_shift_rows: int = CORRELATION_MIN_SHIFT_ROWS,
    seed: int = CORRELATION_SEED,
    min_obs: int = CORRELATION_MIN_OBS,
    vol_window: int | None = CORRELATION_VOL_WINDOW,
    vol_min_periods: int | None = CORRELATION_VOL_MIN_PERIODS,
    engine: Engine = CORRELATION_ENGINE,
    alpha: float = CORRELATION_ALPHA,
    fdr_method: FdrMethod = CORRELATION_FDR_METHOD,
    min_abs_corr: float = CORRELATION_MIN_ABS_CORR,
    max_in_degree: int | None = CORRELATION_MAX_IN_DEGREE,
    placebo_lags: Sequence[int] = CORRELATION_PLACEBO_LAGS,
    placebo_alpha: float = CORRELATION_PLACEBO_ALPHA,
    placebo_max_fraction: float = CORRELATION_PLACEBO_MAX_FRACTION,
    base_dir: str | Path = DEFAULT_BASE_DIR,
) -> FoldGraph:
    """Grafo de correlacion con retardo de un fold con los residuos de 1 min de su train.

    El placebo (D-50) queda en `params` y, si no pasa, solo avisa: el grafo sale igual.
    """
    # Import diferido: `miax.eval` importa `miax.graph`.
    from miax.eval.beta_study import horizon_residuals

    # D-50: el placebo toma el maximo entre tantos retardos como el estudio, para pesar igual.
    if len(set(placebo_lags)) != len(placebo_lags) or len(placebo_lags) != max_lag:
        raise ValueError(
            f"placebo_lags debe tener {max_lag} retardos sin repetir (max_lag): "
            f"{list(placebo_lags)!r}"
        )
    _check_coins(fold)
    # Sin fuga: factor y residuos solo con [train_start, test_start), antes del test (D-05).
    residuals = horizon_residuals(
        fold, MeanFactor, CORRELATION_INTERVAL, part="train", base_dir=base_dir
    )
    common = {
        "n_shifts": n_shifts,
        "method": pvalue_method,
        "min_shift_rows": min_shift_rows,
        "seed": seed,
        "min_obs": min_obs,
        "vol_window": vol_window,
        "vol_min_periods": vol_min_periods,
        "engine": engine,
    }
    # Sin fuga: retardos >= 1 y desfases del nulo, todo dentro de los residuos de train.
    table = lead_lag_pvalues(residuals, max_lag, **common)
    raw = build_edges(fdr_table(table, alpha, method=fdr_method))
    edges = prune_edges(raw, min_abs_corr=min_abs_corr, max_in_degree=max_in_degree)
    # Sin fuga: el placebo mira los mismos residuos de train, con retardos mas largos.
    placebo = placebo_calibration(
        residuals,
        placebo_lags,
        alpha=placebo_alpha,
        max_fraction=placebo_max_fraction,
        **common,
    )
    if not placebo.passed:
        log.warning("Fold %s: el placebo no pasa; el grafo se guarda igual", fold.label)
    params = {
        "alpha": alpha,
        "fdr_method": fdr_method,
        "max_lag": max_lag,
        "pvalue_method": pvalue_method,
        "n_shifts": n_shifts,
        "min_obs": min_obs,
        "min_shift_rows": min_shift_rows,
        "vol_window": vol_window,
        "vol_min_periods": vol_min_periods,
        "seed": seed,
        "min_abs_corr": min_abs_corr,
        "max_in_degree": max_in_degree,
        "engine": engine,
        "n_edges_raw": len(raw),
        "n_rows": len(residuals),
        "factor_excluded": list(fold.factor_excluded),
        "placebo_fraction": float(placebo.fraction),
        "placebo_max_fraction": float(placebo.max_fraction),
        "placebo_passed": bool(placebo.passed),
        "placebo_n_pairs": int(placebo.n_pairs),
        "placebo_lags": [int(lag) for lag in placebo_lags],
        "placebo_alpha": float(placebo_alpha),
    }
    # Sin fuga: la estimacion acaba en test_start (limite exclusivo).
    return build_fold_graph(
        edges,
        fold.kept,
        test_start=fold.test_start,
        estimation_start=fold.train_start,
        estimation_end=fold.test_start,
        factor=CORRELATION_FACTOR,
        method=CORRELATION_METHOD,
        interval=CORRELATION_INTERVAL,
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
    method: str, fold: FoldData, base_dir: str | Path, cache_dir: str | Path
) -> dict[str, object]:
    """Estima y guarda el grafo de un fold, o da su error; de modulo para otro proceso."""
    row: dict[str, object] = {"fold": fold.label, "n_nodes": len(fold.kept), "error": ""}
    build = causal_fold_graph if method == CAUSAL_METHOD else correlation_fold_graph
    try:
        graph = build(fold, base_dir=base_dir)
        # Se guarda ya: un fallo en otro fold no pierde lo hecho.
        path = save_fold_graph(graph, cache_dir=cache_dir)
    except _FOLD_ERRORS as exc:
        row["error"] = _error_text(exc)
        return row
    linked = graph.lag > 0
    n = graph.n_nodes
    row.update(
        n_edges=graph.n_edges,
        density=graph.n_edges / (n * (n - 1)) if n >= 2 else 0.0,
        n_isolated=int(np.count_nonzero(~(linked.any(axis=0) | linked.any(axis=1)))),
        n_rows=graph.params["n_rows"],
        path=_relative(path),
    )
    if method == CAUSAL_METHOD:
        dropped = graph.params["dropped"]
        row.update(n_dropped=len(dropped), dropped=";".join(dropped))
    else:
        row.update({k: graph.params[k] for k in ("n_edges_raw", "placebo_fraction")})
        row["placebo_passed"] = graph.params["placebo_passed"]
    return row


def _build_graphs(
    method: str,
    factor: str,
    columns: list[str],
    tests: Sequence[str],
    *,
    keep_train: bool,
    universe: pd.DataFrame | None,
    jobs: int,
    rebuild: bool,
    base_dir: str | Path,
    panel_dir: str | Path,
    cache_dir: str | Path,
) -> pd.DataFrame:
    """Recorre los folds, estima y guarda el grafo de `method` y da una fila por fold."""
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
            # Sin fuga: el test nunca llega al calculo; el train solo va si `keep_train`
            # (PCMCI lee el suyo de la cache de velas).
            fold = fold._replace(returns_test=fold.returns_test.iloc[0:0])
            if not keep_train:
                fold = fold._replace(returns_train=fold.returns_train.iloc[0:0])
            yield start, (method, fold, base_dir, cache_dir)
            del fold  # no retener el fold mientras se espera hueco

    done = run_bounded(_estimate_fold, tasks(), jobs)
    rows: list[dict[str, object]] = []
    for start in starts:
        row = done.get(start) or {"fold": f"{start:%Y-%m-%d}", "error": failed[start]}
        if row["error"]:
            log.warning("Fold %s sin grafo: %s", row["fold"], row["error"])
            previous = graph_path(
                start,
                method=method,
                interval=INTERVAL_BY_METHOD[method],
                factor=factor,
                cache_dir=cache_dir,
            )
            if previous.is_file():
                log.warning(
                    "Fold %s: el fichero %s es de una ejecucion anterior", row["fold"], previous
                )
        rows.append(row)
    table = pd.DataFrame(rows, columns=columns)
    counts = [c for c in _COUNT_COLUMNS if c in columns]
    table[counts] = table[counts].astype("Int64")
    floats = [c for c in ("density", "placebo_fraction") if c in columns]
    table[floats] = table[floats].astype("float64")
    if "placebo_passed" in columns:
        table["placebo_passed"] = table["placebo_passed"].astype("boolean")
    texts = [c for c in ("dropped", "path") if c in columns]
    table[texts] = table[texts].fillna("")
    return table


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
    return _build_graphs(
        CAUSAL_METHOD,
        CAUSAL_FACTOR,
        BUILD_COLUMNS,
        tests,
        keep_train=False,
        universe=universe,
        jobs=jobs,
        rebuild=rebuild,
        base_dir=base_dir,
        panel_dir=panel_dir,
        cache_dir=cache_dir,
    )


def build_correlation_graphs(
    tests: Sequence[str] = WALK_FORWARD_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    jobs: int = 1,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    panel_dir: str | Path = PANEL_DIR,
    cache_dir: str | Path = GRAPH_DIR,
) -> pd.DataFrame:
    """Estima y guarda un grafo de correlacion por fold; una fila por fold, con `error` si falla."""
    return _build_graphs(
        CORRELATION_METHOD,
        CORRELATION_FACTOR,
        CORRELATION_BUILD_COLUMNS,
        tests,
        keep_train=True,
        universe=universe,
        jobs=jobs,
        rebuild=rebuild,
        base_dir=base_dir,
        panel_dir=panel_dir,
        cache_dir=cache_dir,
    )
