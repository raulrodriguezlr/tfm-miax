"""Grafo de lead-lag SIN residualizar, como anclaje de contraste (MIAX-071).

Pasa los retornos crudos de test por el mismo pipeline de 064 a 068 y mide cuanto lidera BTC,
sin comparar con el grafo residualizado (072) ni calcular metricas de red (073).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR, load_fold
from miax.eval.factor_sensitivity import returns_edges
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.features.panel_store import PANEL_DIR
from miax.graph import prune_edges
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"
_BTC_METRICS = ["btc_out", "btc_out_share", "btc_rank_out", "btc_weight_share", "btc_in"]
BTC_COLUMNS = ["n_edges", *_BTC_METRICS]
FOLD_COLUMNS = [
    "fold",
    "n_symbols",
    "n_edges",
    "density",
    *_BTC_METRICS,
    "btc_top",
    "n_edges_pruned",
    "density_pruned",
    *(f"{name}_pruned" for name in _BTC_METRICS),
    "btc_top_pruned",
    "error",
]
LEADER_COLUMNS = ["fold", "rank", "symbol", "n_out"]


class RawGraphResult(NamedTuple):
    """Tabla por fold (sin podar y podado) y los principales lideres de cada fold."""

    folds: pd.DataFrame
    leaders: pd.DataFrame


def _out_counts(edges: pd.DataFrame, symbols: Sequence[str]) -> pd.Series:
    """Aristas salientes de cada simbolo (0 si no tiene), ordenadas por salientes y nombre."""
    counts = edges["source"].astype(str).value_counts().reindex(list(symbols), fill_value=0)
    ordered = sorted(counts.items(), key=lambda item: (-int(item[1]), str(item[0])))
    return pd.Series({str(k): int(v) for k, v in ordered}, dtype="int64")


def btc_leadership(
    edges: pd.DataFrame, symbols: Sequence[str], anchor: str = "BTCUSDT"
) -> dict[str, float]:
    """Cuanto lidera `anchor`: salientes, cuota sobre N-1, rango por salientes, peso y entrantes."""
    # Funcion pura sobre aristas ya calculadas dentro del fold: no mira otros datos.
    out: dict[str, float] = dict.fromkeys(BTC_COLUMNS, np.nan)
    out["n_edges"] = float(len(edges))
    names = [str(s) for s in symbols]
    if anchor not in names:
        return out
    source = edges["source"].astype(str)
    mask = source == anchor
    n_out = int(mask.sum())
    out["btc_out"] = float(n_out)
    out["btc_in"] = float((edges["target"].astype(str) == anchor).sum())
    if len(names) > 1:
        out["btc_out_share"] = n_out / (len(names) - 1)
    counts = _out_counts(edges, names)
    out["btc_rank_out"] = float(list(counts.index).index(anchor) + 1)
    weight = edges["weight"].astype("float64")
    total = float(weight.sum())
    if total > 0:
        out["btc_weight_share"] = float(weight[mask].sum() / total)
    return out


def _fold_row(
    label: str, symbols: Sequence[str], full: pd.DataFrame, pruned: pd.DataFrame, anchor: str
) -> dict[str, object]:
    """Fila de un fold con las metricas de BTC del grafo sin podar y del podado."""
    n = len(symbols)
    pairs = n * (n - 1)
    row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
    row.update(fold=label, n_symbols=n, error="")
    for suffix, edges in (("", full), ("_pruned", pruned)):
        metrics = btc_leadership(edges, symbols, anchor)
        row[f"n_edges{suffix}"] = int(metrics["n_edges"])
        if pairs:
            row[f"density{suffix}"] = len(edges) / pairs
        for name in _BTC_METRICS:
            row[f"{name}{suffix}"] = metrics[name]
        rank = metrics["btc_rank_out"]
        row[f"btc_top{suffix}"] = bool(rank == 1) if np.isfinite(rank) else False
    return row


def _leader_rows(
    label: str, symbols: Sequence[str], edges: pd.DataFrame, top_k: int
) -> list[dict[str, object]]:
    """Las `top_k` monedas con mas aristas salientes del fold; empate por nombre."""
    counts = _out_counts(edges, symbols)
    return [
        {"fold": label, "rank": i + 1, "symbol": str(name), "n_out": int(n_out)}
        for i, (name, n_out) in enumerate(counts.head(top_k).items())
    ]


def study_raw_graph(
    tests: Sequence[str] = DEFAULT_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    anchor: str = "BTCUSDT",
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    engine: str = "fft",
    top_k: int = 5,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> RawGraphResult:
    """Grafo de lead-lag de los retornos crudos de test en cada fold, y cuanto lidera `anchor`."""
    # Parametros de la API: se validan antes de cargar datos para no esconderlos como error de fold.
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if fdr_method not in ("bh", "by"):
        raise ValueError(f"fdr_method debe ser 'bh' o 'by': {fdr_method!r}")
    if engine not in ("direct", "fft"):
        raise ValueError(f"engine debe ser 'direct' o 'fft': {engine!r}")
    if max_lag < 1:
        raise ValueError(f"max_lag debe ser >= 1: {max_lag}")
    if n_shifts < 1:
        raise ValueError(f"n_shifts debe ser >= 1: {n_shifts}")
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    if min_shift_rows <= max_lag:
        raise ValueError(f"min_shift_rows ({min_shift_rows}) debe ser > max_lag ({max_lag})")
    if top_k < 1:
        raise ValueError(f"top_k debe ser >= 1: {top_k}")
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
    rows: list[dict[str, object]] = []
    leaders: list[dict[str, object]] = []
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
        symbols = [str(c) for c in fold.returns_test.columns]
        try:
            # Entrada = retornos crudos del test, sin factor: no se ajusta nada con datos
            # de test y el nulo solo usa el propio test (igual que D-54).
            full = returns_edges(
                fold.returns_test,
                alpha=alpha,
                fdr_method=fdr_method,
                max_lag=max_lag,
                n_shifts=n_shifts,
                min_obs=min_obs,
                min_shift_rows=min_shift_rows,
                engine=engine,
            )
            pruned = prune_edges(full)
        except ValueError as exc:
            logger.warning("Fold %s sin grafo crudo: %s", fold.label, exc)
            row = dict.fromkeys(FOLD_COLUMNS, np.nan)
            row.update(fold=fold.label, n_symbols=len(symbols), error=str(exc))
            rows.append(row)
            continue
        row = _fold_row(fold.label, symbols, full, pruned, anchor)
        logger.info(
            "Fold %s: n_edges=%s btc_out_share=%s btc_rank_out=%s",
            fold.label,
            row["n_edges"],
            row["btc_out_share"],
            row["btc_rank_out"],
        )
        rows.append(row)
        leaders.extend(_leader_rows(fold.label, symbols, full, top_k))
    return RawGraphResult(
        pd.DataFrame(rows, columns=FOLD_COLUMNS), pd.DataFrame(leaders, columns=LEADER_COLUMNS)
    )


def write_raw_graph_tables(
    result: RawGraphResult, *, out_dir: str | Path = TABLES_DIR
) -> list[Path]:
    """Escribe `raw_graph_folds.csv` y `raw_graph_leaders.csv` con formato fijo; devuelve rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in (("folds", result.folds), ("leaders", result.leaders)):
        path = directory / f"raw_graph_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas del grafo crudo: %s", ", ".join(str(p) for p in paths))
    return paths
