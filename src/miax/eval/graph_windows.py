"""Secuencia de grafos de lead-lag por ventana deslizante (MIAX-091).

Un grafo por ventana `[fin - window_days, fin)`, con el mismo pipeline que el de un fold (factor,
p-valor, FDR, poda D-58) y el mismo contrato `FoldGraph`, que se usa desde `fin`. Solo estima y
guarda la serie: medir su estabilidad es de otros tickets.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import fold_symbols, project_fixed
from miax.eval.factor_sensitivity import returns_edges
from miax.features.factor import FactorModel
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR, cached_panel
from miax.graph import (
    DEFAULT_MAX_IN_DEGREE,
    DEFAULT_MIN_ABS_CORR,
    GRAPH_DIR,
    FoldGraph,
    build_fold_graph,
    load_fold_graph,
    prune_edges,
    save_fold_graph,
)
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe, to_ms
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_WINDOW_DAYS = 90
DEFAULT_STEP_DAYS = 30
BASE_HORIZON = "1m"
_QUARTER_MONTHS = 3

Loader = Callable[[pd.Timestamp], pd.DataFrame]


class WindowSkipped(ValueError):
    """La ventana no se puede estimar por falta de datos; la secuencia la salta y lo dice."""


class WindowSequence(NamedTuple):
    """Grafos estimados, ordenados por `fin`, y las ventanas saltadas con su motivo."""

    graphs: list[FoldGraph]
    skipped: list[tuple[pd.Timestamp, str]]


def windows_dir(window_days: int = DEFAULT_WINDOW_DAYS, step_days: int = DEFAULT_STEP_DAYS) -> str:
    """Carpeta de una secuencia, distinta de la de los folds para no pisar sus ficheros."""
    return f"{GRAPH_DIR}/windows-w{window_days}-s{step_days}"


def _check_utc_midnight(stamp: pd.Timestamp, name: str) -> pd.Timestamp:
    """Devuelve `stamp` si es medianoche UTC; `ValueError` si no tiene zona o no es UTC."""
    moment = pd.Timestamp(stamp)
    if moment.tzinfo is None or str(moment.tz) != "UTC":
        raise ValueError(f"{name} debe estar en UTC: {stamp}")
    if moment != moment.normalize():
        raise ValueError(f"{name} debe ser medianoche UTC: {stamp}")
    return moment


def window_ends(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    window_days: int = DEFAULT_WINDOW_DAYS,
    step_days: int = DEFAULT_STEP_DAYS,
) -> list[pd.Timestamp]:
    """Fines (exclusivos) de las ventanas: el primero es `start + window_days`, luego cada paso."""
    if window_days < 1 or step_days < 1:
        raise ValueError(f"window_days y step_days deben ser >= 1: {window_days}, {step_days}")
    first = _check_utc_midnight(start, "start")
    last = _check_utc_midnight(end, "end")
    # Cada fin cae dentro de [start + window_days, end]: ninguna ventana mira mas alla de `end`.
    ends: list[pd.Timestamp] = []
    moment = first + pd.Timedelta(days=window_days)
    while moment <= last:
        ends.append(moment)
        moment = moment + pd.Timedelta(days=step_days)
    return ends


def _check_params(
    *,
    window_days: int,
    step_days: int,
    alpha: float,
    fdr_method: str,
    max_lag: int,
    n_shifts: int,
    min_obs: int,
    min_shift_rows: int,
    engine: str,
    min_abs_corr: float,
    max_in_degree: int | None,
) -> None:
    """`ValueError` (no `WindowSkipped`) si algun parametro de estimacion no es valido."""
    if window_days < 1 or step_days < 1:
        raise ValueError(f"window_days y step_days deben ser >= 1: {window_days}, {step_days}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if fdr_method not in ("bh", "by"):
        raise ValueError(f"fdr_method debe ser 'bh' o 'by': {fdr_method!r}")
    if engine not in ("direct", "fft"):
        raise ValueError(f"engine debe ser 'direct' o 'fft': {engine!r}")
    if max_lag < 1 or n_shifts < 1 or min_obs < 2:
        raise ValueError(f"max_lag, n_shifts >= 1 y min_obs >= 2: {max_lag}, {n_shifts}, {min_obs}")
    if min_shift_rows <= max_lag:
        raise ValueError(f"min_shift_rows ({min_shift_rows}) debe ser > max_lag ({max_lag})")
    if not np.isfinite(min_abs_corr) or min_abs_corr < 0:
        raise ValueError(f"min_abs_corr debe ser finito y >= 0: {min_abs_corr}")
    if max_in_degree is not None and max_in_degree < 1:
        raise ValueError(f"max_in_degree debe ser >= 1 o None: {max_in_degree}")


def _quarter_bounds(moment: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Inicio del trimestre natural que contiene `moment` y el inicio del siguiente (UTC)."""
    month = _QUARTER_MONTHS * ((moment.month - 1) // _QUARTER_MONTHS) + 1
    quarter_start = pd.Timestamp(year=moment.year, month=month, day=1, tz="UTC")
    return quarter_start, quarter_start + pd.DateOffset(months=_QUARTER_MONTHS)


def load_window_returns(
    end: pd.Timestamp,
    *,
    universe: pd.DataFrame,
    window_days: int = DEFAULT_WINDOW_DAYS,
    min_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> pd.DataFrame:
    """Retornos de 1 min de `[end - window_days, end)` de las monedas del trimestre de `end`.

    Solo quedan las monedas con al menos `min_valid_share` de datos validos en la ventana (D-37).
    """
    fin = _check_utc_midnight(end, "end")
    if window_days < 1:
        raise ValueError(f"window_days debe ser >= 1: {window_days}")
    if not 0 < min_valid_share <= 1:
        raise ValueError(f"min_valid_share debe estar en (0, 1]: {min_valid_share}")
    window_start = fin - pd.Timedelta(days=window_days)
    # El universo del trimestre se eligio con volumen anterior a su inicio (D-14), que es <= fin.
    quarter_start, quarter_end = _quarter_bounds(fin)
    try:
        symbols = fold_symbols(universe, quarter_start, quarter_end)
    except ValueError as exc:
        raise WindowSkipped(f"ventana {fin}: {exc}") from exc
    # `cached_panel` clasifica con los limites de toda la cache (solo afecta a los bordes de
    # listado y deslistado), igual que `load_fold`; no se cachea un panel mas ancho.
    panel = cached_panel(
        symbols,
        BASE_HORIZON,
        to_ms(window_start),
        to_ms(fin),
        base_dir=base_dir,
        cache_dir=cache_dir,
        rebuild=rebuild,
    )
    returns = panel.features["return"]
    # Ventana [fin - window_days, fin): la fila `fin` y todo lo posterior quedan fuera.
    in_window = (returns.index >= window_start) & (returns.index < fin)
    valid_share = panel.valid[in_window].mean()
    kept = [s for s in symbols if valid_share[s] >= min_valid_share]
    logger.info("Ventana %s: %d de %d monedas con datos suficientes", fin, len(kept), len(symbols))
    return returns.loc[in_window, kept]


def estimate_window_graph(
    returns: pd.DataFrame,
    end: pd.Timestamp,
    *,
    window_days: int = DEFAULT_WINDOW_DAYS,
    make_model: Callable[[], FactorModel] = MeanFactor,
    factor: str = "mean",
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    engine: str = "fft",
    min_abs_corr: float = DEFAULT_MIN_ABS_CORR,
    max_in_degree: int | None = DEFAULT_MAX_IN_DEGREE,
    extra_params: Mapping[str, object] | None = None,
) -> FoldGraph:
    """Grafo podado de la ventana `[end - window_days, end)`; `WindowSkipped` si faltan datos."""
    fin = _check_utc_midnight(end, "end")
    _check_params(
        window_days=window_days,
        step_days=1,
        alpha=alpha,
        fdr_method=fdr_method,
        max_lag=max_lag,
        n_shifts=n_shifts,
        min_obs=min_obs,
        min_shift_rows=min_shift_rows,
        engine=engine,
        min_abs_corr=min_abs_corr,
        max_in_degree=max_in_degree,
    )
    window_start = fin - pd.Timedelta(days=window_days)
    # Solo filas < fin: aunque quien llama pase retornos posteriores, no entran en el factor ni
    # en los p-valores, asi que el grafo no depende de nada que ocurra desde `fin`.
    window = returns[(returns.index >= window_start) & (returns.index < fin)]
    window = window.dropna(axis=1, how="all")
    if window.shape[1] < 2:
        raise WindowSkipped(f"ventana {fin}: menos de 2 monedas con datos")
    # El factor se ajusta con la propia ventana (acaba antes de `fin`) y se proyecta sobre ella.
    fit = project_fixed(make_model, window, window)
    if fit.n_failed:
        raise WindowSkipped(f"ventana {fin}: ajuste del factor fallido")
    residuals = fit.residuals
    if int((residuals.notna().sum(axis=1) >= 2).sum()) < min_obs:
        raise WindowSkipped(f"ventana {fin}: menos de {min_obs} minutos con al menos 2 monedas")
    # Desfases del nulo posibles en la ventana: si no llegan a `n_shifts` es falta de datos.
    n_candidates = len(residuals) - max_lag - 2 * min_shift_rows + 1
    if n_candidates < n_shifts:
        raise WindowSkipped(
            f"ventana {fin}: {len(residuals)} filas dan {max(n_candidates, 0)} desfases "
            f"posibles y se piden {n_shifts}"
        )
    edges = returns_edges(
        residuals,
        alpha=alpha,
        fdr_method=fdr_method,
        max_lag=max_lag,
        n_shifts=n_shifts,
        min_obs=min_obs,
        min_shift_rows=min_shift_rows,
        engine=engine,
    )
    pruned = prune_edges(edges, min_abs_corr=min_abs_corr, max_in_degree=max_in_degree)
    params: dict[str, object] = {
        "alpha": alpha,
        "fdr_method": fdr_method,
        "max_lag": max_lag,
        "n_shifts": n_shifts,
        "min_obs": min_obs,
        "min_shift_rows": min_shift_rows,
        "engine": engine,
        "min_abs_corr": min_abs_corr,
        "max_in_degree": max_in_degree,
        "window_days": window_days,
        **dict(extra_params or {}),
    }
    # El grafo se usa desde `fin`: estimation_end == test_start, y el validador lo exige (D-05).
    return build_fold_graph(
        pruned,
        list(residuals.columns),
        test_start=fin,
        estimation_start=window_start,
        estimation_end=fin,
        factor=factor,
        params=params,
    )


def _check_save_dir(save_dir: str | Path, window_days: int, step_days: int) -> None:
    """`ValueError` si la carpeta ya tiene grafos que no son de ventanas con estos mismos dias."""
    directory = resolve_repo_path(save_dir)
    for path in sorted(directory.glob("fold-*.npz")):
        params = load_fold_graph(path).params
        found = (params.get("window_days"), params.get("step_days"))
        if found != (window_days, step_days):
            raise ValueError(
                f"{path.name} de {directory} no es de una secuencia w{window_days}-s{step_days} "
                f"(window_days, step_days = {found}): usa otra carpeta o vaciala"
            )


def graph_sequence(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    universe: pd.DataFrame | None = None,
    window_days: int = DEFAULT_WINDOW_DAYS,
    step_days: int = DEFAULT_STEP_DAYS,
    loader: Loader | None = None,
    save_dir: str | Path | None = None,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
    **estimate_kwargs: object,
) -> WindowSequence:
    """Un grafo por ventana entre `start` y `end`; las `WindowSkipped` van a `skipped`."""
    ends = window_ends(start, end, window_days=window_days, step_days=step_days)
    # Parametros invalidos fallan aqui, una vez, y nunca acaban como ventanas saltadas.
    defaults = {
        "alpha": 0.05,
        "fdr_method": "bh",
        "max_lag": 5,
        "n_shifts": 199,
        "min_obs": 1000,
        "min_shift_rows": 1440,
        "engine": "fft",
        "min_abs_corr": DEFAULT_MIN_ABS_CORR,
        "max_in_degree": DEFAULT_MAX_IN_DEGREE,
    }
    known = {k: estimate_kwargs.get(k, v) for k, v in defaults.items()}
    _check_params(window_days=window_days, step_days=step_days, **known)  # type: ignore[arg-type]
    if save_dir is not None:
        _check_save_dir(save_dir, window_days, step_days)
    if loader is None:
        frame = load_universe() if universe is None else universe
        loader = partial(
            load_window_returns,
            universe=frame,
            window_days=window_days,
            rebuild=rebuild,
            base_dir=base_dir,
            cache_dir=cache_dir,
        )
    graphs: list[FoldGraph] = []
    skipped: list[tuple[pd.Timestamp, str]] = []
    for fin in ends:
        try:
            returns = loader(fin)
            graph = estimate_window_graph(
                returns,
                fin,
                window_days=window_days,
                extra_params={"step_days": step_days},
                **estimate_kwargs,  # type: ignore[arg-type]
            )
        except WindowSkipped as exc:
            # Nunca un grafo vacio fingido: la ventana queda fuera y se dice por que. Cualquier
            # otro error (parametros, validador del contrato) se propaga.
            logger.warning("Ventana %s saltada: %s", fin, exc)
            skipped.append((fin, str(exc)))
            continue
        if save_dir is not None:
            save_fold_graph(graph, cache_dir=save_dir)
        graphs.append(graph)
        logger.info("Ventana %s: %d nodos, %d aristas", fin, graph.n_nodes, graph.n_edges)
    return WindowSequence(graphs, skipped)


def load_graph_sequence(cache_dir: str | Path) -> list[FoldGraph]:
    """Lee los grafos de una carpeta, ordenados por `test_start`; `ValueError` si no existe."""
    directory = resolve_repo_path(cache_dir)
    if not directory.is_dir():
        raise ValueError(f"{directory} no existe")
    graphs = [load_fold_graph(path) for path in directory.glob("fold-*.npz")]
    sizes = {graph.params.get("window_days") for graph in graphs}
    if len(sizes) > 1 or None in sizes:
        raise ValueError(f"{directory}: window_days ausente o mezclado en la carpeta: {sizes}")
    return sorted(graphs, key=lambda graph: graph.test_start)
