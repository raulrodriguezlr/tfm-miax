"""Secuencia de grafos de lead-lag por ventana deslizante (MIAX-091).

Un grafo por ventana `[fin - window_months, fin)` en meses naturales, por PCMCI a 5 min y por
correlacion a 1 min. Se usa desde `fin`. Solo estima y guarda la serie.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator, Sequence
from dataclasses import replace
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from miax.eval.beta_study import (
    TABLES_DIR,
    FoldData,
    fold_symbols,
    horizon_residuals,
    warn_missing_history,
)
from miax.eval.factor_sensitivity import returns_edges
from miax.features.factor_mean import MeanFactor
from miax.features.resample import horizon_returns_from_cache
from miax.features.tick import DEFAULT_MAX_TICK_BPS, coarse_tick_symbols
from miax.graph.contract import (
    GRAPH_DIR,
    FoldGraph,
    build_fold_graph,
    graph_path,
    load_fold_graph,
    save_fold_graph,
)
from miax.graph.fdr import FdrMethod
from miax.graph.fold_graph import (
    CAUSAL_ALPHA,
    CAUSAL_FACTOR,
    CAUSAL_FDR_METHOD,
    CAUSAL_INTERVAL,
    CAUSAL_MAX_IN_DEGREE,
    CAUSAL_METHOD,
    CAUSAL_MIN_ABS_CORR,
    CAUSAL_MIN_VALID_SHARE,
    CAUSAL_PC_ALPHA,
    CAUSAL_TAU_MAX,
    CAUSAL_VOL_MIN_PERIODS,
    CAUSAL_VOL_WINDOW,
    causal_fold_graph,
)
from miax.graph.prune import DEFAULT_MAX_IN_DEGREE, DEFAULT_MIN_ABS_CORR, prune_edges
from miax.graph.significance import DEFAULT_VOL_WINDOW
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe, to_ms
from miax.utils.config import REPO_ROOT
from miax.utils.folds import RESERVED_FROM
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.utils.parallel import run_bounded

logger = get_logger(__name__)

DEFAULT_WINDOW_MONTHS = 3
DEFAULT_STEP_MONTHS = 1
FIRST_END = "2021-07-01"
LAST_END = "2026-01-01"
WINDOW_METHODS = ("pcmci", "lead_lag")
WINDOW_MIN_VALID_SHARE = 0.5

_LEAD_LAG_METHOD = "lead_lag"
_LEAD_LAG_INTERVAL = "1m"
_INTERVALS = {CAUSAL_METHOD: CAUSAL_INTERVAL, _LEAD_LAG_METHOD: _LEAD_LAG_INTERVAL}
# Fallos esperables de una ventana: se anotan en su fila y no paran a las demas.
_WINDOW_ERRORS = (ValueError, OSError, RuntimeError, MemoryError)
_COUNT_COLUMNS = ["n_nodes", "n_edges", "n_isolated", "n_rows"]
BUILD_COLUMNS = [
    "method",
    "end",
    "start",
    "n_nodes",
    "n_edges",
    "density",
    "n_isolated",
    "n_rows",
    "factor_excluded",
    "reused",
    "path",
    "error",
]


class WindowSkipped(ValueError):
    """La ventana no se puede estimar por falta de datos."""


def _month_start(value: str | pd.Timestamp, name: str) -> pd.Timestamp:
    """Primer dia de mes a medianoche UTC; un texto sin zona se toma como UTC."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError(f"{name}: fecha no valida: {value!r}")
    if isinstance(value, str) and stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise ValueError(f"{name} debe estar en UTC: {value}")
    if stamp.day != 1 or stamp != stamp.normalize():
        raise ValueError(f"{name} debe ser un primer dia de mes a medianoche: {value}")
    return stamp.tz_convert("UTC")


def _window_end(value: str | pd.Timestamp, name: str = "end") -> pd.Timestamp:
    """Fin de ventana valido: inicio de mes que no entra en la reserva."""
    end = _month_start(value, name)
    # Sin fuga: el fin es exclusivo, asi que con `end <= RESERVED_FROM` no se lee la reserva (D-37).
    if end > RESERVED_FROM:
        raise ValueError(f"{name} {end:%Y-%m-%d} pasa del inicio de la reserva (D-37)")
    return end


def _positive_int(value: object, name: str) -> None:
    """`ValueError` si no es un entero >= 1."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} debe ser un entero >= 1: {value!r}")


def _check_method(method: str) -> None:
    """`ValueError` si el metodo no es uno de `WINDOW_METHODS`."""
    if method not in WINDOW_METHODS:
        raise ValueError(f"method debe ser uno de {WINDOW_METHODS}: {method!r}")


def window_ends(
    first_end: str | pd.Timestamp,
    last_end: str | pd.Timestamp,
    *,
    step_months: int = DEFAULT_STEP_MONTHS,
) -> list[pd.Timestamp]:
    """Fines exclusivos de las ventanas, de `first_end` a `last_end` cada `step_months` meses."""
    _positive_int(step_months, "step_months")
    first = _month_start(first_end, "first_end")
    # Sin fuga: ningun fin pasa de `last_end`, que no entra en la reserva.
    last = _window_end(last_end, "last_end")
    if last < first:
        raise ValueError(f"last_end {last:%Y-%m-%d} es anterior a first_end {first:%Y-%m-%d}")
    return list(pd.date_range(first, last, freq=pd.DateOffset(months=step_months)))


def window_symbols(universe: pd.DataFrame, end: pd.Timestamp) -> list[str]:
    """Monedas del trimestre del universo en el que cae el ultimo dia de la ventana."""
    # Sin fuga: ese trimestre empieza antes de `end` y su lista usa volumen anterior (D-14).
    last_day = end - pd.Timedelta(days=1)
    quarter = pd.Timestamp(
        year=last_day.year, month=3 * ((last_day.month - 1) // 3) + 1, day=1, tz="UTC"
    )
    return fold_symbols(universe, quarter, quarter + pd.DateOffset(months=3))


def window_fold(
    end: str | pd.Timestamp,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    universe: pd.DataFrame,
    min_valid_share: float = WINDOW_MIN_VALID_SHARE,
    max_tick_bps: float | None = DEFAULT_MAX_TICK_BPS,
    base_dir: str | Path = DEFAULT_BASE_DIR,
) -> FoldData:
    """La ventana `[end - window_months, end)` en el sitio del train; el test queda vacio."""
    _positive_int(window_months, "window_months")
    end = _window_end(end)
    if not 0 < min_valid_share <= 1:
        raise ValueError(f"min_valid_share debe estar en (0, 1]: {min_valid_share}")
    start = end - pd.DateOffset(months=window_months)
    try:
        symbols = window_symbols(universe, end)
    except ValueError as exc:
        raise WindowSkipped(f"ventana {end:%Y-%m-%d}: {exc}") from exc
    # Sin fuga: solo filas [start, end); no se cachea panel.
    returns = horizon_returns_from_cache(
        symbols, _LEAD_LAG_INTERVAL, to_ms(start), to_ms(end), base_dir=base_dir
    )
    valid = pd.Series(np.isfinite(returns.to_numpy()).mean(axis=0), index=returns.columns)
    kept = [s for s in symbols if valid[s] >= min_valid_share]
    label = f"{end:%Y-%m-%d}"
    # Solo informa: fechas del universo y primer ms cacheado, no cambia `kept`.
    warn_missing_history(label, universe, symbols, kept, start, base_dir=base_dir)
    discarded = [s for s in symbols if s not in set(kept)]
    if discarded:
        logger.info(
            "Ventana %s: %d monedas sin el minimo de datos: %s",
            label,
            len(discarded),
            ", ".join(discarded),
        )
    if len(kept) < 2:
        raise WindowSkipped(
            f"ventana {end:%Y-%m-%d}: menos de 2 monedas con datos ({len(kept)}); "
            "revisa la cache con `python -m miax.ingest sync`"
        )
    excluded: tuple[str, ...] = ()
    if max_tick_bps is not None:
        # Sin fuga: el salto de precio se mide solo en [start, end) (D-86).
        excluded = coarse_tick_symbols(
            kept, start, end, max_tick_bps=max_tick_bps, base_dir=base_dir
        )
    train = returns[kept]
    return FoldData(
        label,
        symbols,
        kept,
        valid,
        train,
        train.iloc[0:0],
        start,
        end,
        end,
        excluded,
    )


def lead_lag_window_graph(
    fold: FoldData,
    *,
    alpha: float = 0.05,
    fdr_method: FdrMethod = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    min_abs_corr: float = DEFAULT_MIN_ABS_CORR,
    max_in_degree: int | None = DEFAULT_MAX_IN_DEGREE,
    engine: str = "direct",
    base_dir: str | Path = DEFAULT_BASE_DIR,
) -> FoldGraph:
    """Grafo de correlacion adelantada a 1 min de la ventana de `fold`, con la poda de D-58."""
    # Sin fuga: factor y residuos solo con [train_start, test_start), que acaba en `end`.
    residuals = horizon_residuals(
        fold, MeanFactor, _LEAD_LAG_INTERVAL, part="train", base_dir=base_dir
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
        vol_window=DEFAULT_VOL_WINDOW,
    )
    pruned = prune_edges(edges, min_abs_corr=min_abs_corr, max_in_degree=max_in_degree)
    params = {
        "alpha": alpha,
        "fdr_method": fdr_method,
        "max_lag": max_lag,
        "n_shifts": n_shifts,
        "min_obs": min_obs,
        "min_shift_rows": min_shift_rows,
        "engine": engine,
        "vol_window": DEFAULT_VOL_WINDOW,
        "min_abs_corr": min_abs_corr,
        "max_in_degree": max_in_degree,
        "n_edges_raw": len(edges),
        "n_rows": len(residuals),
        "factor_excluded": list(fold.factor_excluded),
    }
    # Sin fuga: estimation_end == test_start == fin de la ventana.
    return build_fold_graph(
        pruned,
        fold.kept,
        test_start=fold.test_start,
        estimation_start=fold.train_start,
        estimation_end=fold.test_start,
        factor=CAUSAL_FACTOR,
        method=_LEAD_LAG_METHOD,
        interval=_LEAD_LAG_INTERVAL,
        params=params,
    )


def window_graph(
    end: str | pd.Timestamp,
    method: str,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    universe: pd.DataFrame,
    base_dir: str | Path = DEFAULT_BASE_DIR,
) -> FoldGraph:
    """Monta la ventana que acaba en `end` y estima su grafo con `method`."""
    _check_method(method)
    fold = window_fold(
        end,
        window_months=window_months,
        universe=universe,
        min_valid_share=WINDOW_MIN_VALID_SHARE,
        max_tick_bps=DEFAULT_MAX_TICK_BPS,
        base_dir=base_dir,
    )
    estimate = causal_fold_graph if method == CAUSAL_METHOD else lead_lag_window_graph
    graph = estimate(fold, base_dir=base_dir)
    params = {
        **graph.params,
        **_window_params(),
        "window_months": window_months,
        "discarded": [s for s in fold.symbols if s not in set(fold.kept)],
    }
    return replace(graph, params=params)


def _window_params() -> dict[str, object]:
    """Escalares del montaje de la ventana que van en `params`."""
    return {
        "max_tick_bps": DEFAULT_MAX_TICK_BPS,
        "window_min_valid_share": WINDOW_MIN_VALID_SHARE,
    }


def _config_params(method: str) -> dict[str, object]:
    """Escalares de estimacion que la configuracion actual deja en `params`."""
    if method == CAUSAL_METHOD:
        return {
            **_window_params(),
            "alpha": CAUSAL_ALPHA,
            "fdr_method": CAUSAL_FDR_METHOD,
            "max_lag": CAUSAL_TAU_MAX,
            "pc_alpha": CAUSAL_PC_ALPHA,
            "vol_window": CAUSAL_VOL_WINDOW,
            "vol_min_periods": CAUSAL_VOL_MIN_PERIODS,
            "min_valid_share": CAUSAL_MIN_VALID_SHARE,
            "min_abs_corr": CAUSAL_MIN_ABS_CORR,
            "max_in_degree": CAUSAL_MAX_IN_DEGREE,
        }
    defaults = inspect.signature(lead_lag_window_graph).parameters
    names = (
        "alpha",
        "fdr_method",
        "max_lag",
        "n_shifts",
        "min_obs",
        "min_shift_rows",
        "engine",
        "min_abs_corr",
        "max_in_degree",
    )
    return {
        **_window_params(),
        **{n: defaults[n].default for n in names},
        "vol_window": DEFAULT_VOL_WINDOW,
    }


def estimation_params(method: str) -> dict[str, object]:
    """Escalares vigentes de la estimacion, sin los del montaje de la ventana."""
    window = _window_params()
    return {k: v for k, v in _config_params(method).items() if k not in window}


def windows_dir(window_months: int = DEFAULT_WINDOW_MONTHS) -> str:
    """Carpeta de los grafos por ventana, distinta de la de los folds."""
    return f"{GRAPH_DIR}/windows-{window_months}m"


def _window_path(end: pd.Timestamp, method: str, cache_dir: str | Path) -> Path:
    """Fichero del grafo de la ventana que acaba en `end`."""
    return graph_path(
        end,
        method=method,
        interval=_INTERVALS[method],
        factor=CAUSAL_FACTOR,
        cache_dir=cache_dir,
    )


def _row(graph: FoldGraph, path: Path, *, reused: bool) -> dict[str, object]:
    """Fila de la tabla de una ventana con grafo."""
    linked = graph.lag > 0
    n = graph.n_nodes
    return {
        "method": graph.method,
        "end": f"{graph.estimation_end:%Y-%m-%d}",
        "start": f"{graph.estimation_start:%Y-%m-%d}",
        "n_nodes": n,
        "n_edges": graph.n_edges,
        "density": graph.n_edges / (n * (n - 1)) if n >= 2 else 0.0,
        "n_isolated": int(np.count_nonzero(~(linked.any(axis=0) | linked.any(axis=1)))),
        "n_rows": graph.params["n_rows"],
        "factor_excluded": ";".join(graph.params["factor_excluded"]),
        "reused": reused,
        "path": path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else str(path),
        "error": "",
    }


def _failed_row(
    end: pd.Timestamp, method: str, window_months: int, error: str
) -> dict[str, object]:
    """Fila de una ventana sin grafo."""
    return {
        "method": method,
        "end": f"{end:%Y-%m-%d}",
        "start": f"{end - pd.DateOffset(months=window_months):%Y-%m-%d}",
        "reused": False,
        "error": error,
    }


def _estimate_window(
    end: pd.Timestamp,
    method: str,
    window_months: int,
    universe: pd.DataFrame,
    base_dir: str | Path,
    cache_dir: str | Path,
) -> dict[str, object]:
    """Estima y guarda el grafo de una ventana, o da su error; de modulo para otro proceso."""
    try:
        graph = window_graph(
            end, method, window_months=window_months, universe=universe, base_dir=base_dir
        )
        # Se guarda ya: un fallo en otra ventana no pierde lo hecho.
        path = save_fold_graph(graph, cache_dir=cache_dir)
    except _WINDOW_ERRORS as exc:
        return _failed_row(end, method, window_months, str(exc) or type(exc).__name__)
    return _row(graph, path, reused=False)


def reusable_window_graph(
    path: Path, end: pd.Timestamp, method: str, window_months: int, universe: pd.DataFrame
) -> FoldGraph | None:
    """El grafo guardado si carga y es de la configuracion y ventana pedidas; si no, `None`."""
    if not path.is_file():
        return None
    try:
        graph = load_fold_graph(path)
    except ValueError as exc:
        logger.warning("Se recalcula: %s", exc)
        return None
    expected = {**_config_params(method), "window_months": window_months}
    changed = [k for k, v in expected.items() if k not in graph.params or graph.params[k] != v]
    if graph.estimation_start != end - pd.DateOffset(months=window_months):
        changed.append("estimation_start")
    if graph.estimation_end != end:
        changed.append("estimation_end")
    if graph.method != method:
        changed.append("method")
    try:
        listed = set(window_symbols(universe, end))
    except ValueError:
        listed = None
    discarded = graph.params.get("discarded")
    if discarded is None or set(graph.symbols) | set(discarded) != listed:
        changed.append("monedas de la ventana")
    if changed:
        logger.warning("Se recalcula %s, cambian: %s", path, ", ".join(changed))
        return None
    return graph


def set_aside_graph(path: Path) -> None:
    """Renombra a `.stale` el grafo anterior de una ventana que falla, para que no se cargue."""
    stale = path.with_name(f"{path.name}.stale")
    try:
        path.replace(stale)
    except OSError as exc:
        logger.warning("No se pudo apartar %s, de una ejecucion anterior: %s", path, exc)
        return
    logger.warning("Fichero de una ejecucion anterior renombrado a %s", stale)


def build_window_graphs(
    ends: Sequence[str | pd.Timestamp],
    *,
    methods: Sequence[str] = WINDOW_METHODS,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    universe: pd.DataFrame | None = None,
    jobs: int = 1,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Estima y guarda un grafo por metodo y ventana; reutiliza los ya guardados salvo `rebuild`."""
    _positive_int(jobs, "jobs")
    _positive_int(window_months, "window_months")
    if isinstance(ends, str) or not ends:
        raise ValueError(f"ends debe ser una lista no vacia de fechas: {ends!r}")
    if isinstance(methods, str) or not methods:
        raise ValueError(f"methods debe ser una lista no vacia: {methods!r}")
    for method in methods:
        _check_method(method)
    stops = sorted(dict.fromkeys(_window_end(e) for e in ends))
    keys = [(method, end) for method in dict.fromkeys(methods) for end in stops]
    frame = load_universe() if universe is None else universe
    directory = windows_dir(window_months) if cache_dir is None else cache_dir

    done: dict[tuple[str, pd.Timestamp], dict[str, object]] = {}

    def tasks() -> Iterator[tuple[tuple[str, pd.Timestamp], tuple[object, ...]]]:
        # Por fecha y luego por metodo, para que una corrida cortada deje los dos igual de lejos.
        for method, end in sorted(keys, key=lambda key: key[1]):
            path = _window_path(end, method, directory)
            graph = (
                None if rebuild else reusable_window_graph(path, end, method, window_months, frame)
            )
            if graph is not None:
                done[method, end] = _row(graph, path, reused=True)
                continue
            yield (method, end), (end, method, window_months, frame, base_dir, directory)

    done.update(run_bounded(_estimate_window, tasks(), jobs))
    rows = []
    for method, end in keys:
        row = done[method, end]
        if row["error"]:
            logger.warning("Ventana %s (%s) sin grafo: %s", row["end"], method, row["error"])
            previous = _window_path(end, method, directory)
            if previous.is_file():
                set_aside_graph(previous)
        rows.append(row)
    table = pd.DataFrame(rows, columns=BUILD_COLUMNS)
    table[_COUNT_COLUMNS] = table[_COUNT_COLUMNS].astype("Int64")
    table["density"] = table["density"].astype("float64")
    table[["factor_excluded", "path"]] = table[["factor_excluded", "path"]].fillna("")
    return table


def load_window_graphs(
    method: str,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    cache_dir: str | Path | None = None,
    first_end: str | pd.Timestamp | None = None,
    last_end: str | pd.Timestamp | None = None,
    step_months: int = DEFAULT_STEP_MONTHS,
) -> list[FoldGraph]:
    """Grafos guardados de un metodo, ordenados por `estimation_end`; `ValueError` si se mezclan."""
    _check_method(method)
    _positive_int(step_months, "step_months")
    directory = resolve_repo_path(windows_dir(window_months) if cache_dir is None else cache_dir)
    folder = _window_path(RESERVED_FROM, method, directory).parent
    first = None if first_end is None else _month_start(first_end, "first_end")
    last = None if last_end is None else _month_start(last_end, "last_end")
    graphs = [load_fold_graph(path) for path in folder.glob("fold-*.npz")]
    graphs = [
        g
        for g in graphs
        if (first is None or g.estimation_end >= first)
        and (last is None or g.estimation_end <= last)
    ]
    if not graphs:
        raise ValueError(f"no hay grafos por ventana en {folder} para el rango pedido")
    graphs.sort(key=lambda g: g.estimation_end)
    wrong = [g for g in graphs if g.params.get("window_months") != window_months]
    if wrong:
        raise ValueError(f"{folder}: hay {len(wrong)} grafos que no son de {window_months} meses")
    names = list(_config_params(method))
    configs = {
        (g.method, g.interval, g.factor, *(repr(g.params.get(n)) for n in names)) for g in graphs
    }
    if len(configs) > 1:
        raise ValueError(f"{folder}: la configuracion de los grafos no es homogenea: {configs}")
    have = {g.estimation_end for g in graphs}
    months = pd.date_range(
        graphs[0].estimation_end,
        graphs[-1].estimation_end,
        freq=pd.DateOffset(months=step_months),
    )
    missing = [f"{m:%Y-%m}" for m in months if m not in have]
    if missing:
        logger.warning("Faltan ventanas intermedias (%s): %s", method, ", ".join(missing))
    return graphs


def write_window_table(
    table: pd.DataFrame, *, window_months: int, out_dir: str | Path = TABLES_DIR
) -> Path:
    """Escribe la tabla de ventanas en CSV y devuelve su ruta."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"graph_windows_{window_months}m.csv"
    table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    logger.info("Tabla de grafos por ventana: %s", path)
    return path
