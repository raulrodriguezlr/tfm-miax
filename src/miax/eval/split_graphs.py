"""Grafos estimados con subconjuntos de semanas de una ventana (MIAX-096).

Factor, residuos, volatilidad y significacion se calculan solo con las semanas elegidas.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from miax.eval.beta_study import (
    FactorFitError,
    FoldData,
    fold_model,
    project_fixed,
)
from miax.eval.graph_windows import (
    WINDOW_METHODS,
    WINDOW_MIN_VALID_SHARE,
    lead_lag_window_graph,
    reusable_window_graph,
    set_aside_graph,
    window_fold,
)
from miax.features.factor_mean import MeanFactor
from miax.features.resample import horizon_returns_from_cache
from miax.features.tick import DEFAULT_MAX_TICK_BPS
from miax.graph.contract import (
    GRAPH_DIR,
    FoldGraph,
    build_fold_graph,
    graph_path,
    save_fold_graph,
)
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
)
from miax.graph.pcmci import pcmci_edges, run_pcmci
from miax.graph.prune import prune_edges
from miax.graph.significance import DEFAULT_VOL_WINDOW
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe, to_ms
from miax.utils.logging import get_logger
from miax.utils.parallel import run_bounded

logger = get_logger(__name__)

SPLITS_DIR = f"{GRAPH_DIR}/splits"
DEFAULT_JOBS = 6
# Grafos por tarea: la ventana se monta una vez para todos.
DEFAULT_CHUNK_SIZE = 7
_BLOCK = pd.Timedelta(days=7)
_INTERVALS = {CAUSAL_METHOD: CAUSAL_INTERVAL, "lead_lag": "1m"}
# Fallos esperables de un grafo: se anotan y no paran a los demas.
_GRAPH_ERRORS = (ValueError, OSError, RuntimeError, MemoryError)
STATUS_COLUMNS = ["method", "end", "name", "n_rows", "reused", "error"]

Block = tuple[pd.Timestamp, pd.Timestamp]


def week_blocks(start: pd.Timestamp, end: pd.Timestamp) -> list[Block]:
    """Bloques de 7 dias seguidos desde `start`; solo los que caben enteros en `[start, end)`."""
    return [(start + _BLOCK * k, start + _BLOCK * (k + 1)) for k in range((end - start) // _BLOCK)]


def block_rows(index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """Mascara de los retornos del bloque: filas en `(start, end]`, y la primera si es `start`."""
    # La fila tau es el retorno de la barra que cierra en tau: la de `end` es del bloque.
    inside = np.asarray((index > start) & (index <= end))
    if len(index) and index[0] == start:
        inside[0] = True
    return inside


def subset_returns(
    returns: pd.DataFrame, blocks: Sequence[Block], *, gap_rows: int
) -> pd.DataFrame:
    """Filas de `blocks` en orden, con `gap_rows` filas `NaN` entre tramos no contiguos.

    El indice es regular y sintetico, desde el primer instante de `returns`.
    """
    if not blocks:
        raise ValueError("hace falta al menos un bloque")
    if gap_rows < 0:
        raise ValueError(f"gap_rows debe ser >= 0: {gap_rows}")
    segments: list[list[pd.Timestamp]] = []
    for start, end in sorted(blocks):
        if segments and start < segments[-1][1]:
            raise ValueError("los bloques no pueden solaparse")
        if segments and start == segments[-1][1]:
            segments[-1][1] = end
        else:
            segments.append([start, end])
    gap = np.full((gap_rows, returns.shape[1]), np.nan)
    parts: list[np.ndarray] = []
    for start, end in segments:
        if parts:
            parts.append(gap)
        # Sin fuga: solo filas de dentro del bloque; el hueco NaN (>= ventana de volatilidad y
        # retardo maximo) impide que la escala o un retardo crucen de un tramo a otro.
        parts.append(returns.to_numpy(dtype="float64")[block_rows(returns.index, start, end)])
    values = np.concatenate(parts)
    index = pd.date_range(
        returns.index[0], periods=len(values), freq=returns.index[1] - returns.index[0]
    )
    return pd.DataFrame(values, index=index, columns=returns.columns)


def _causal_subset_graph(
    fold: FoldData, returns_5m: pd.DataFrame, blocks: Sequence[Block]
) -> FoldGraph:
    """`causal_fold_graph` sobre las filas de `blocks` de los retornos de 5 min."""
    returns = subset_returns(returns_5m, blocks, gap_rows=CAUSAL_VOL_WINDOW)
    # Sin fuga: el factor se ajusta y se proyecta solo con las semanas elegidas, pasadas todas.
    fit = project_fixed(fold_model(fold, MeanFactor), returns, returns)
    if fit.n_failed or fit.residuals.isna().all(axis=None):
        raise FactorFitError("ajuste del factor fallido o sin ningun residuo")
    # Sin fuga: tau_min=1, cada causa es anterior a su efecto y el hueco separa los tramos.
    result = run_pcmci(
        fit.residuals,
        tau_max=CAUSAL_TAU_MAX,
        pc_alpha=CAUSAL_PC_ALPHA,
        vol_window=CAUSAL_VOL_WINDOW,
        vol_min_periods=CAUSAL_VOL_MIN_PERIODS,
        min_valid_share=CAUSAL_MIN_VALID_SHARE,
        drop_unusable=True,
    )
    if result.dropped:
        logger.warning(
            "Ventana %s: %d monedas sin datos para PCMCI quedan como nodos aislados: %s",
            fold.label,
            len(result.dropped),
            ", ".join(result.dropped),
        )
    edges = pcmci_edges(result, alpha=CAUSAL_ALPHA, method=CAUSAL_FDR_METHOD, one_per_pair=True)
    edges = prune_edges(edges, min_abs_corr=CAUSAL_MIN_ABS_CORR, max_in_degree=CAUSAL_MAX_IN_DEGREE)
    params = {
        "alpha": CAUSAL_ALPHA,
        "fdr_method": CAUSAL_FDR_METHOD,
        "max_lag": CAUSAL_TAU_MAX,
        "pc_alpha": CAUSAL_PC_ALPHA,
        "vol_window": CAUSAL_VOL_WINDOW,
        "vol_min_periods": CAUSAL_VOL_MIN_PERIODS,
        "min_valid_share": CAUSAL_MIN_VALID_SHARE,
        "min_abs_corr": CAUSAL_MIN_ABS_CORR,
        "max_in_degree": CAUSAL_MAX_IN_DEGREE,
        "n_rows": len(fit.residuals),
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


def _read_returns_5m(fold: FoldData, base_dir: str | Path) -> pd.DataFrame:
    """Retornos de 5 min de toda la ventana de `fold`."""
    # Sin fuga: solo filas [train_start, test_start).
    return horizon_returns_from_cache(
        fold.kept,
        CAUSAL_INTERVAL,
        to_ms(fold.train_start),
        to_ms(fold.test_start),
        base_dir=base_dir,
    )


def _block_labels(blocks: Sequence[Block]) -> list[str]:
    """Fechas de inicio de los bloques, en orden."""
    return [f"{start:%Y-%m-%d}" for start, _ in sorted(blocks)]


def _gap_rows(method: str) -> int:
    """Filas de hueco de cada metodo: su ventana de volatilidad."""
    return CAUSAL_VOL_WINDOW if method == CAUSAL_METHOD else DEFAULT_VOL_WINDOW


def subset_graph(
    fold: FoldData,
    method: str,
    blocks: Sequence[Block],
    *,
    returns_5m: pd.DataFrame | None = None,
    base_dir: str | Path = DEFAULT_BASE_DIR,
) -> FoldGraph:
    """Grafo de `method` con solo las filas de `blocks`; las monedas son las de la ventana."""
    if method not in WINDOW_METHODS:
        raise ValueError(f"method debe ser uno de {WINDOW_METHODS}: {method!r}")
    if method == CAUSAL_METHOD:
        if returns_5m is None:
            returns_5m = _read_returns_5m(fold, base_dir)
        graph = _causal_subset_graph(fold, returns_5m, blocks)
    else:
        subset = subset_returns(fold.returns_train, blocks, gap_rows=_gap_rows(method))
        graph = lead_lag_window_graph(fold._replace(returns_train=subset), base_dir=base_dir)
    start, end = fold.train_start, fold.test_start
    params = {
        **graph.params,
        "blocks": _block_labels(blocks),
        "gap_rows": _gap_rows(method),
        "window_months": 12 * (end.year - start.year) + end.month - start.month,
        "max_tick_bps": DEFAULT_MAX_TICK_BPS,
        "window_min_valid_share": WINDOW_MIN_VALID_SHARE,
        "discarded": [s for s in fold.symbols if s not in set(fold.kept)],
    }
    return replace(graph, params=params)


def _cache_dir(root: str | Path, group: str, name: str) -> str:
    """Carpeta de un grafo: el fichero solo lleva la fecha, asi que cada reparto tiene la suya."""
    return f"{root}/{group}/{name}"


def split_graph_path(
    group: str, name: str, end: pd.Timestamp, method: str, *, root: str | Path = SPLITS_DIR
) -> Path:
    """Ruta del grafo `name` del grupo `group` de la ventana que acaba en `end`."""
    return graph_path(
        end,
        method=method,
        interval=_INTERVALS[method],
        factor=CAUSAL_FACTOR,
        cache_dir=_cache_dir(root, group, name),
    )


def _reusable_split_graph(
    path: Path,
    end: pd.Timestamp,
    method: str,
    window_months: int,
    universe: pd.DataFrame,
    blocks: Sequence[Block],
) -> FoldGraph | None:
    """El grafo guardado si cuadran configuracion, ventana, monedas, hueco y semanas."""
    graph = reusable_window_graph(path, end, method, window_months, universe)
    if (
        graph is None
        or graph.params.get("blocks") != _block_labels(blocks)
        or graph.params.get("gap_rows") != _gap_rows(method)
    ):
        return None
    return graph


def load_split_graph(
    group: str,
    name: str,
    end: pd.Timestamp,
    method: str,
    *,
    blocks: Sequence[Block],
    window_months: int,
    universe: pd.DataFrame,
    root: str | Path = SPLITS_DIR,
) -> FoldGraph:
    """Carga un grafo guardado; `ValueError` si falta o no es de lo pedido."""
    path = split_graph_path(group, name, end, method, root=root)
    if not path.is_file():
        raise ValueError(f"falta el grafo {path}")
    graph = _reusable_split_graph(path, end, method, window_months, universe, blocks)
    if graph is None:
        raise ValueError(
            f"{path}: no es de la configuracion, ventana, monedas o semanas pedidas; "
            "hay que volver a estimarlo"
        )
    return graph


def _status(method: str, end: pd.Timestamp, name: str, **values: object) -> dict[str, object]:
    """Fila de estado de un grafo; nunca lleva aristas ni parecidos."""
    row = {"method": method, "end": f"{end:%Y-%m-%d}", "name": name, "reused": False, "error": ""}
    return {**row, **values}


def _estimate_chunk(
    group: str,
    method: str,
    end: pd.Timestamp,
    window_months: int,
    wanted: Mapping[str, Sequence[Block]],
    universe: pd.DataFrame,
    base_dir: str | Path,
    root: str | Path,
) -> list[dict[str, object]]:
    """Monta la ventana una vez y estima y guarda sus grafos; de modulo para otro proceso."""
    try:
        fold = window_fold(end, window_months=window_months, universe=universe, base_dir=base_dir)
        returns_5m = _read_returns_5m(fold, base_dir) if method == CAUSAL_METHOD else None
    except _GRAPH_ERRORS as exc:
        error = str(exc) or type(exc).__name__
        return [_status(method, end, name, error=error) for name in wanted]
    rows = []
    for name, blocks in wanted.items():
        try:
            graph = subset_graph(fold, method, blocks, returns_5m=returns_5m, base_dir=base_dir)
            # Se guarda ya: un fallo en otro grafo no pierde lo hecho.
            save_fold_graph(graph, cache_dir=_cache_dir(root, group, name))
        except _GRAPH_ERRORS as exc:
            rows.append(_status(method, end, name, error=str(exc) or type(exc).__name__))
            continue
        rows.append(_status(method, end, name, n_rows=graph.params["n_rows"]))
    return rows


def build_split_graphs(
    group: str,
    windows: Mapping[pd.Timestamp, int],
    splits: Mapping[pd.Timestamp, Mapping[str, Sequence[Block]]],
    *,
    methods: Sequence[str] = WINDOW_METHODS,
    universe: pd.DataFrame | None = None,
    jobs: int = DEFAULT_JOBS,
    rebuild: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    root: str | Path = SPLITS_DIR,
) -> pd.DataFrame:
    """Estima y guarda un grafo por metodo, ventana y reparto; reutiliza los que coinciden.

    `windows` es `{fin: meses}` y `splits` `{fin: {nombre: bloques}}`.
    """
    if jobs < 1 or chunk_size < 1:
        raise ValueError(f"jobs y chunk_size deben ser >= 1: {jobs}, {chunk_size}")
    if not methods or any(m not in WINDOW_METHODS for m in methods):
        raise ValueError(f"methods debe salir de {WINDOW_METHODS}: {methods!r}")
    frame = load_universe() if universe is None else universe
    rows: list[dict[str, object]] = []
    chunks: list[tuple[int, str, pd.Timestamp, dict[str, Sequence[Block]]]] = []
    for method in dict.fromkeys(methods):
        for end, named in splits.items():
            pending: dict[str, Sequence[Block]] = {}
            for name, blocks in named.items():
                path = split_graph_path(group, name, end, method, root=root)
                graph = (
                    None
                    if rebuild
                    else _reusable_split_graph(path, end, method, windows[end], frame, blocks)
                )
                if graph is not None:
                    n_rows = graph.params["n_rows"]
                    rows.append(_status(method, end, name, n_rows=n_rows, reused=True))
                    continue
                pending[name] = blocks
            names = list(pending)
            for first in range(0, len(names), chunk_size):
                part = {n: pending[n] for n in names[first : first + chunk_size]}
                chunks.append((first // chunk_size, method, end, part))
    # Primero el primer trozo de cada metodo y ventana: una corrida cortada deja todos parejos.
    chunks.sort(key=lambda c: (c[0], c[2], c[1]))

    def tasks() -> Iterator[tuple[int, tuple[object, ...]]]:
        for key, (_, method, end, part) in enumerate(chunks):
            yield key, (group, method, end, windows[end], part, frame, base_dir, root)

    for done in run_bounded(_estimate_chunk, tasks(), jobs).values():
        rows.extend(done)
    for row in rows:
        if row["error"]:
            logger.warning(
                "Grafo %s %s %s sin estimar: %s",
                row["method"],
                row["end"],
                row["name"],
                row["error"],
            )
            end = pd.Timestamp(row["end"], tz="UTC")
            previous = split_graph_path(group, row["name"], end, row["method"], root=root)
            if previous.is_file():
                set_aside_graph(previous)
    return pd.DataFrame(rows, columns=STATUS_COLUMNS)
