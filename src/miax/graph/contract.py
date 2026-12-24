"""Contrato de la interfaz B -> C: el grafo de lead-lag de un fold, su validacion y su fichero."""

from __future__ import annotations

import json
import os
import re
import tempfile
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from miax.graph.adjacency import build_adjacency, lag_matrix
from miax.ingest.klines import interval_ms
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

log = get_logger(__name__)

GRAPH_DIR = "data/processed/graphs"
GRAPH_FORMAT_VERSION = 2
CONVENTION = "fila adelanta a columna; lag>0 = fila adelanta"
META_KEYS = (
    "format_version",
    "symbols",
    "test_start",
    "estimation_start",
    "estimation_end",
    "factor",
    "method",
    "interval",
    "params",
    "convention",
    "created_at",
)
_ARRAY_KEYS = ("weight", "corr", "lag", "meta")
METHODS = ("lead_lag", "pcmci")
# Horizontes de D-04: una sola grafia por duracion, para no repartir un grafo entre carpetas.
INTERVALS = ("1m", "5m", "15m", "1h")
_MINUTE_MS = 60_000
# factor forma parte del nombre de la carpeta: sin separadores ni puntos.
_SAFE_NAME = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class FoldGraph:
    """Grafo de lead-lag de un fold: pesos, correlaciones y retardos N x N, y como se estimo."""

    symbols: tuple[str, ...]
    weight: np.ndarray
    corr: np.ndarray
    lag: np.ndarray
    test_start: pd.Timestamp
    estimation_start: pd.Timestamp
    estimation_end: pd.Timestamp
    factor: str
    method: str
    interval: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        """Numero de monedas (nodos) del fold."""
        return len(self.symbols)

    @property
    def n_edges(self) -> int:
        """Numero de aristas dirigidas (casillas con retardo mayor que 0)."""
        return int((self.lag > 0).sum())

    @property
    def lag_minutes(self) -> np.ndarray:
        """Retardos N x N en minutos (int64): `lag` por los minutos de `interval`."""
        return self.lag * (interval_ms(self.interval) // _MINUTE_MS)

    def to_edges(self) -> pd.DataFrame:
        """Tabla `source, target, lag, weight, corr, sign` ordenada como `build_edges` (D-53)."""
        rows, cols = np.nonzero(self.lag > 0)
        names = np.asarray(self.symbols, dtype=object)
        corr = self.corr[rows, cols]
        table = pd.DataFrame(
            {
                "source": names[rows],
                "target": names[cols],
                "lag": pd.array(self.lag[rows, cols], dtype="Int64"),
                "weight": self.weight[rows, cols],
                "corr": corr,
                "sign": pd.array(np.sign(corr).astype("int64"), dtype="Int64"),
            }
        )
        return table.sort_values(
            ["weight", "source", "target"], ascending=[False, True, True], kind="stable"
        ).reset_index(drop=True)

    def lag_frame(self) -> pd.DataFrame:
        """Matriz de retardos como `lag_matrix` (D-57): `Int64` con `<NA>` donde no hay arista."""
        frame = pd.DataFrame(
            self.lag,
            index=pd.Index(self.symbols, name="source"),
            columns=pd.Index(self.symbols, name="target"),
        )
        return frame.astype("Int64").mask(self.lag == 0)


def _is_utc(stamp: object) -> bool:
    """Indica si es un `Timestamp` con zona y desfase cero respecto a UTC."""
    return (
        isinstance(stamp, pd.Timestamp)
        and stamp.tzinfo is not None
        and stamp.utcoffset() == timedelta(0)
    )


def _count(mask: np.ndarray) -> int:
    """Numero de casillas `True` de una mascara."""
    return int(mask.sum())


def _is_safe_name(value: object) -> bool:
    """Indica si es un texto valido como parte de un nombre de carpeta (`[a-z0-9_]+`)."""
    return isinstance(value, str) and _SAFE_NAME.fullmatch(value) is not None


def _key_problems(method: object, interval: object, factor: object) -> list[str]:
    """Fallos de `method`, `interval` y `factor`, los tres que forman el nombre de la carpeta."""
    problems = []
    if not _is_safe_name(factor):
        problems.append(f"factor debe ser un texto [a-z0-9_]+, es {factor!r}")
    if method not in METHODS:
        problems.append(f"method debe ser uno de {METHODS}, es {method!r}")
    if interval not in INTERVALS:
        problems.append(f"interval debe ser uno de {INTERVALS}, es {interval!r}")
    return problems


def validate_fold_graph(graph: FoldGraph) -> None:
    """Comprueba el contrato B -> C del grafo de un fold y lanza un `ValueError` con todo."""
    problems: list[str] = []
    n = len(graph.symbols)

    if n == 0:
        problems.append("symbols esta vacio")
    if not all(isinstance(symbol, str) for symbol in graph.symbols):
        problems.append("symbols debe contener solo textos (str)")
    elif len(set(graph.symbols)) != n:
        problems.append("symbols contiene duplicados")

    shaped = True
    for name, array, dtype in (
        ("weight", graph.weight, np.float64),
        ("corr", graph.corr, np.float64),
        ("lag", graph.lag, np.int64),
    ):
        if not isinstance(array, np.ndarray) or array.shape != (n, n):
            shape = getattr(array, "shape", None)
            problems.append(f"{name}: forma {shape}, debe ser ({n}, {n})")
            shaped = False
        elif array.dtype != dtype:
            problems.append(f"{name}: dtype {array.dtype}, debe ser {np.dtype(dtype)}")
            shaped = False

    if shaped:
        weight, corr, lag = graph.weight, graph.corr, graph.lag
        finite = True
        for name, array in (("weight", weight), ("corr", corr)):
            bad = _count(~np.isfinite(array))
            if bad:
                problems.append(f"{name}: {bad} casillas con NaN o infinito")
                finite = False
        diagonal = np.eye(n, dtype=bool)
        if finite:
            if (weight < 0).any():
                problems.append(f"weight: {_count(weight < 0)} casillas negativas")
            if _count((weight != 0) & diagonal) or _count((corr != 0) & diagonal):
                problems.append("la diagonal de weight y corr debe ser 0 (sin autolazos)")
            mismatch = _count(weight != np.abs(corr))
            if mismatch:
                problems.append(f"weight != |corr| en {mismatch} casillas")
            edge_without_lag = _count((weight > 0) & (lag <= 0))
            if edge_without_lag:
                problems.append(f"{edge_without_lag} aristas (weight > 0) sin retardo (lag > 0)")
        lag_without_edge = _count((lag != 0) & (weight <= 0)) if finite else 0
        if lag_without_edge:
            problems.append(f"{lag_without_edge} casillas con lag pero sin arista (weight = 0)")
        if (lag < 0).any():
            problems.append(f"lag: {_count(lag < 0)} casillas negativas")
        if _count((lag != 0) & diagonal):
            problems.append("la diagonal de lag debe ser 0 (sin autolazos)")
        max_lag = graph.params.get("max_lag") if isinstance(graph.params, dict) else None
        if max_lag is not None and lag.size:
            if isinstance(max_lag, bool) or not isinstance(max_lag, int | float | np.number):
                problems.append(f"params['max_lag'] debe ser numerico, es {max_lag!r}")
            elif int(lag.max()) > max_lag:
                problems.append(
                    f"lag maximo {int(lag.max())} por encima de params['max_lag'] {max_lag}"
                )

    for name in ("test_start", "estimation_start", "estimation_end"):
        if not _is_utc(getattr(graph, name)):
            problems.append(f"{name} debe ser un pd.Timestamp con zona UTC")
    if all(
        _is_utc(getattr(graph, name))
        for name in ("test_start", "estimation_start", "estimation_end")
    ):
        # Antifuga (D-05): el grafo se estima solo con datos anteriores al test del fold.
        if graph.estimation_end > graph.test_start:
            problems.append(
                f"fuga: estimation_end {graph.estimation_end} es posterior a "
                f"test_start {graph.test_start}"
            )
        if graph.estimation_start >= graph.estimation_end:
            problems.append("estimation_start debe ser anterior a estimation_end")

    problems += _key_problems(graph.method, graph.interval, graph.factor)

    if problems:
        raise ValueError("el grafo no cumple el contrato B -> C:\n- " + "\n- ".join(problems))


def build_fold_graph(
    edges: pd.DataFrame,
    symbols: Sequence[str],
    *,
    test_start: pd.Timestamp,
    estimation_start: pd.Timestamp,
    estimation_end: pd.Timestamp,
    factor: str,
    method: str,
    interval: str,
    params: dict[str, Any] | None = None,
) -> FoldGraph:
    """Monta el `FoldGraph` desde las aristas podadas con `build_adjacency` y `lag_matrix`."""
    # Sin fuga: funcion pura sobre aristas ya estimadas; la garantia temporal la fija el validador.
    nodes = tuple(symbols)
    weight = build_adjacency(edges, nodes, signed=False).to_numpy(dtype="float64")
    corr = build_adjacency(edges, nodes, signed=True).to_numpy(dtype="float64")
    lag = lag_matrix(edges, nodes).fillna(0).to_numpy(dtype="int64")
    graph = FoldGraph(
        symbols=nodes,
        weight=weight,
        corr=corr,
        lag=lag,
        test_start=_to_utc(test_start),
        estimation_start=_to_utc(estimation_start),
        estimation_end=_to_utc(estimation_end),
        factor=factor,
        method=method,
        interval=interval,
        params=dict(params or {}),
    )
    validate_fold_graph(graph)
    _freeze(graph)
    log.info(
        "grafo del fold %s: %d nodos, %d aristas", graph.test_start, graph.n_nodes, graph.n_edges
    )
    return graph


def _freeze(graph: FoldGraph) -> None:
    """Marca weight, corr y lag como de solo lectura para que nadie los toque por error."""
    for array in (graph.weight, graph.corr, graph.lag):
        array.setflags(write=False)


def _to_utc(stamp: pd.Timestamp) -> pd.Timestamp:
    """Pasa un `Timestamp` con zona a UTC; sin zona lo deja igual para que el validador falle."""
    stamp = pd.Timestamp(stamp)
    return stamp if stamp.tzinfo is None else stamp.tz_convert("UTC")


def graph_path(
    test_start: pd.Timestamp,
    *,
    method: str,
    interval: str,
    factor: str,
    cache_dir: str | Path = GRAPH_DIR,
) -> Path:
    """Ruta del grafo de un fold: `{cache_dir}/{method}-{interval}-{factor}/fold-YYYY-MM-DD.npz`."""
    problems = _key_problems(method, interval, factor)
    if problems:
        raise ValueError("; ".join(problems))
    moment = _to_utc(test_start)
    if moment.tzinfo is None:
        raise ValueError("test_start debe tener zona horaria")
    stem = moment.strftime("%Y-%m-%d" if moment == moment.normalize() else "%Y-%m-%dT%H%M%S")
    return resolve_repo_path(cache_dir) / f"{method}-{interval}-{factor}" / f"fold-{stem}.npz"


def _native(value: object) -> int | float | bool | str:
    """Convierte escalares de numpy a nativos para `json.dumps`."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} no es serializable en el meta del grafo")


def save_fold_graph(graph: FoldGraph, *, cache_dir: str | Path = GRAPH_DIR) -> Path:
    """Valida y guarda el grafo en un `.npz` sin pickle, con escritura atomica."""
    validate_fold_graph(graph)
    meta = {
        "format_version": GRAPH_FORMAT_VERSION,
        "symbols": list(graph.symbols),
        "test_start": graph.test_start.isoformat(),
        "estimation_start": graph.estimation_start.isoformat(),
        "estimation_end": graph.estimation_end.isoformat(),
        "factor": graph.factor,
        "method": graph.method,
        "interval": graph.interval,
        "params": dict(graph.params),
        "convention": CONVENTION,
        "created_at": datetime.now(UTC).isoformat(),
    }
    # El meta se serializa ANTES de escribir nada: un fallo aqui no deja ficheros a medias.
    meta_text = json.dumps(meta, default=_native)
    target = graph_path(
        graph.test_start,
        method=graph.method,
        interval=graph.interval,
        factor=graph.factor,
        cache_dir=cache_dir,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    # Nombre unico en la misma carpeta: dos procesos a la vez no se pisan el temporal.
    descriptor, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=target.name + ".", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        # Se pasa un fichero abierto: asi numpy no le anade `.npz` al nombre temporal.
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(
                handle,
                weight=graph.weight,
                corr=graph.corr,
                lag=graph.lag,
                meta=np.array(meta_text),
            )
        _warn_if_replacing_other(target, json.loads(meta_text))
        # os.replace es atomico: un lector ve el fichero anterior o el nuevo, nunca uno a medias.
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    log.info("grafo guardado en %s", target)
    return target


def _read_file(target: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Lee `weight`, `corr`, `lag` y `meta` de un `.npz` sin pickle; `ValueError` si no se puede."""
    try:
        # El descriptor lo cierra el `with`: un fichero corrupto no queda abierto.
        with target.open("rb") as handle, np.load(handle, allow_pickle=False) as data:
            missing = [key for key in _ARRAY_KEYS if key not in data.files]
            if missing:
                raise ValueError(f"{target}: faltan los arrays {missing}")
            weight, corr, lag = data["weight"], data["corr"], data["lag"]
            meta_array = data["meta"]
    # NotImplementedError y RuntimeError: zipfile ante compresion desconocida o flag de cifrado.
    except (
        OSError,
        EOFError,
        KeyError,
        RuntimeError,
        zipfile.BadZipFile,
        zlib.error,
    ) as exc:
        raise ValueError(f"{target} esta corrupto o no es un grafo: {exc!r}") from exc
    except ValueError as exc:
        raise ValueError(f"{target} no se puede leer: {exc}") from exc
    try:
        if meta_array.dtype.kind != "U" or meta_array.ndim != 0:
            raise TypeError("meta no es un texto")
        meta = json.loads(str(meta_array))
        if not isinstance(meta, dict):
            raise TypeError("meta no es un objeto JSON")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{target}: meta ilegible: {exc}") from exc
    return weight, corr, lag, meta


def _warn_if_replacing_other(target: Path, meta: dict[str, Any]) -> None:
    """Avisa si el fichero a sustituir cambia monedas, ventana o `params`, o no se puede leer."""
    if not target.exists():
        return
    try:
        previous = _read_file(target)[3]
    except ValueError as exc:
        log.warning("se sustituye un grafo ilegible: %s", exc)
        return
    # Se compara el JSON ordenado: el orden de las claves no cuenta como cambio.
    changed = [
        key
        for key in ("symbols", "estimation_start", "estimation_end", "params")
        if json.dumps(previous.get(key), sort_keys=True) != json.dumps(meta[key], sort_keys=True)
    ]
    if changed:
        log.warning("se sustituye %s, cambian: %s", target, ", ".join(changed))


def load_fold_graph(path: str | Path) -> FoldGraph:
    """Carga un grafo guardado (sin pickle) y lo valida; `ValueError` si no es valido."""
    target = resolve_repo_path(path)
    if not target.is_file():
        raise ValueError(f"{target} no existe")
    weight, corr, lag, meta = _read_file(target)
    if meta.get("format_version") != GRAPH_FORMAT_VERSION:
        raise ValueError(f"{target}: version de formato distinta de {GRAPH_FORMAT_VERSION}")
    absent = [key for key in META_KEYS if key not in meta]
    if absent:
        raise ValueError(f"{target}: faltan claves en meta: {absent}")
    try:
        graph = FoldGraph(
            symbols=tuple(meta["symbols"]),
            weight=weight,
            corr=corr,
            lag=lag,
            test_start=pd.Timestamp(meta["test_start"]),
            estimation_start=pd.Timestamp(meta["estimation_start"]),
            estimation_end=pd.Timestamp(meta["estimation_end"]),
            factor=meta["factor"],
            method=meta["method"],
            interval=meta["interval"],
            params=dict(meta["params"]),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{target}: meta con valores no validos: {exc}") from exc
    validate_fold_graph(graph)
    _freeze(graph)
    log.info("grafo cargado de %s: %d nodos, %d aristas", target, graph.n_nodes, graph.n_edges)
    return graph
