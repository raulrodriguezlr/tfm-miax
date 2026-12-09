"""Grafo crudo frente a grafo residualizado: que elimina la residualizacion (MIAX-072).

Por fold de D-37 se construye el grafo de los retornos crudos de test (071) y el de los residuos
de un factor (056) con el mismo pipeline, y se descompone que desaparece, que se conserva y que
aparece. Descriptivo: no elige factor (D-56) ni calcula metricas de red generales (073).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR, load_fold
from miax.eval.factor_sensitivity import (
    SENSITIVITY_MAKERS,
    compare_edge_sets,
    fold_edges,
    returns_edges,
)
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.features.factor import FactorModel
from miax.features.panel_store import PANEL_DIR
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"
METRIC_COLUMNS = [
    "n_raw",
    "n_resid",
    "n_common",
    "n_removed",
    "n_new",
    "removed_share",
    "jaccard",
    "weight_removed_share",
    "weight_ratio_common",
    "lag_agreement",
    "sign_agreement",
    "lag1_share_raw",
    "lag1_share_resid",
    "hub_in_share_raw",
    "hub_in_share_resid",
    "btc_out_strength_rank_raw",
    "btc_out_strength_rank_resid",
    "strength_spearman",
    "top_leaders_overlap",
]
HUB_COLUMNS = ["hub_in_raw", "hub_in_resid"]
FOLD_COLUMNS = [
    "fold",
    "factor",
    "n_symbols",
    "density_raw",
    "density_resid",
    *METRIC_COLUMNS,
    *HUB_COLUMNS,
    "error",
]
SUMMARY_COLUMNS = ["metric", "n_folds", "median", "min", "max"]
SUMMARY_METRICS = ["density_raw", "density_resid", *METRIC_COLUMNS]


class RawVsResidualResult(NamedTuple):
    """Tabla por fold y resumen (mediana, minimo y maximo entre folds validos) por metrica."""

    folds: pd.DataFrame
    summary: pd.DataFrame


def edge_strengths(edges: pd.DataFrame, symbols: Sequence[str]) -> pd.DataFrame:
    """Fuerza de salida (por `source`) y entrante (por `target`) de cada moneda; 0 si no tiene."""
    # Funcion pura sobre aristas ya calculadas dentro del fold: no mira otros datos.
    names = [str(s) for s in symbols]
    weight = edges["weight"].astype("float64")
    out = weight.groupby(edges["source"].astype(str)).sum().reindex(names, fill_value=0.0)
    inc = weight.groupby(edges["target"].astype(str)).sum().reindex(names, fill_value=0.0)
    return pd.DataFrame({"out_strength": out, "in_strength": inc}, index=pd.Index(names))


def _ranked(strength: pd.Series) -> list[str]:
    """Monedas de mayor a menor fuerza; los empates se rompen por nombre."""
    ordered = sorted(strength.items(), key=lambda item: (-float(item[1]), str(item[0])))
    return [str(name) for name, _ in ordered]


def _lag1_share(edges: pd.DataFrame) -> float:
    """Parte de aristas con retardo 1; NaN si no hay aristas."""
    if not len(edges):
        return float("nan")
    return float((edges["lag"].astype("float64") == 1).mean())


def compare_graphs(
    raw: pd.DataFrame,
    resid: pd.DataFrame,
    symbols: Sequence[str],
    *,
    anchor: str = "BTCUSDT",
    top_k: int = 5,
) -> dict[str, float | str]:
    """Descompone que elimina, conserva y crea la residualizacion entre dos grafos de aristas.

    Funcion pura: NaN donde no hay base para medir, nunca 0.
    """
    # Compara dos grafos ya construidos dentro del mismo fold; no ajusta nada.
    if top_k < 1:
        raise ValueError(f"top_k debe ser >= 1: {top_k}")
    names = [str(s) for s in symbols]
    out: dict[str, float | str] = dict.fromkeys(METRIC_COLUMNS, np.nan)
    out.update(dict.fromkeys(HUB_COLUMNS, ""))
    raw_idx = raw.set_index(["source", "target"])
    resid_idx = resid.set_index(["source", "target"])
    if raw_idx.index.has_duplicates or resid_idx.index.has_duplicates:
        raise ValueError("aristas duplicadas en el grafo crudo o en el residualizado")
    common = raw_idx.index.intersection(resid_idx.index)
    removed = raw_idx.index.difference(resid_idx.index)
    new = resid_idx.index.difference(raw_idx.index)
    n_raw, n_resid = len(raw_idx), len(resid_idx)
    out.update(
        n_raw=n_raw,
        n_resid=n_resid,
        n_common=len(common),
        n_removed=len(removed),
        n_new=len(new),
    )
    if n_raw:
        out["removed_share"] = len(removed) / n_raw
        total = float(raw_idx["weight"].astype("float64").sum())
        if total > 0:
            removed_mass = float(raw_idx.loc[removed, "weight"].astype("float64").sum())
            out["weight_removed_share"] = removed_mass / total
    shared = compare_edge_sets({"raw": raw, "resid": resid}, "raw", top_k=top_k)
    row = shared.set_index("factor").loc["resid"]
    for key in ("jaccard", "sign_agreement", "lag_agreement"):
        out[key] = float(row[key])
    if len(common):
        a = raw_idx.loc[common, "weight"].astype("float64")
        b = resid_idx.loc[common, "weight"].astype("float64")
        positive = a > 0
        if positive.any():
            out["weight_ratio_common"] = float((b[positive] / a[positive]).median())
    out["lag1_share_raw"] = _lag1_share(raw)
    out["lag1_share_resid"] = _lag1_share(resid)
    strengths = {"raw": edge_strengths(raw, names), "resid": edge_strengths(resid, names)}
    for tag, table in strengths.items():
        total_in = float(table["in_strength"].sum())
        if total_in > 0:
            hub = _ranked(table["in_strength"])[0]
            out[f"hub_in_{tag}"] = hub
            out[f"hub_in_share_{tag}"] = float(table.loc[hub, "in_strength"]) / total_in
        if anchor in names and float(table["out_strength"].sum()) > 0:
            out[f"btc_out_strength_rank_{tag}"] = float(
                _ranked(table["out_strength"]).index(anchor) + 1
            )
    if n_raw and n_resid:
        out["strength_spearman"] = float(
            strengths["raw"]["out_strength"].corr(
                strengths["resid"]["out_strength"], method="spearman"
            )
        )
        lead_raw = set(_ranked(strengths["raw"]["out_strength"])[:top_k])
        lead_resid = set(_ranked(strengths["resid"]["out_strength"])[:top_k])
        out["top_leaders_overlap"] = float(len(lead_raw & lead_resid))
    return out


def _failed_row(label: str, factor: str, n_symbols: int, error: str) -> dict[str, object]:
    """Fila de un fold que fallo: todo NaN salvo identificadores y mensaje."""
    row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
    row.update(fold=label, factor=factor, n_symbols=n_symbols, error=error)
    row.update(dict.fromkeys(HUB_COLUMNS, ""))
    return row


def _summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Mediana, minimo y maximo de cada metrica entre los folds sin error."""
    valid = folds[folds["error"] == ""]
    rows: list[dict[str, object]] = []
    for metric in SUMMARY_METRICS:
        column = valid[metric].astype("float64")
        rows.append(
            {
                "metric": metric,
                "n_folds": int(column.notna().sum()),
                "median": float(column.median()) if column.notna().any() else float("nan"),
                "min": float(column.min()) if column.notna().any() else float("nan"),
                "max": float(column.max()) if column.notna().any() else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def study_raw_vs_residual(
    tests: Sequence[str] = DEFAULT_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    factor: str = "mean",
    makers: Mapping[str, Callable[[], FactorModel]] | None = None,
    anchor: str = "BTCUSDT",
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    engine: str = "direct",
    top_k: int = 5,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> RawVsResidualResult:
    """Compara en cada fold el grafo crudo con el residualizado por `factor`, mismo pipeline."""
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
    chosen = dict(SENSITIVITY_MAKERS if makers is None else makers)
    if factor not in chosen:
        raise ValueError(f"el factor {factor!r} no esta entre los disponibles {list(chosen)}")
    make_model = chosen[factor]
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
    pipeline: dict[str, object] = {
        "alpha": alpha,
        "fdr_method": fdr_method,
        "max_lag": max_lag,
        "n_shifts": n_shifts,
        "min_obs": min_obs,
        "min_shift_rows": min_shift_rows,
        "engine": engine,
    }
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
        symbols = [str(c) for c in fold.returns_test.columns]
        try:
            # Crudo: retornos de test sin factor, el nulo usa solo el propio test.
            raw = returns_edges(fold.returns_test, **pipeline)  # type: ignore[arg-type]
            # Residual: factor ajustado solo con train (anterior a test) y proyectado en test
            # sin reajustar (D-03), con el mismo pipeline que el crudo.
            resid = fold_edges(fold, make_model, **pipeline)  # type: ignore[arg-type]
            metrics = compare_graphs(raw, resid, symbols, anchor=anchor, top_k=top_k)
        except ValueError as exc:
            logger.warning("Fold %s sin comparacion: %s", fold.label, exc)
            rows.append(_failed_row(fold.label, factor, len(symbols), str(exc)))
            continue
        n = len(symbols)
        row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
        row.update(fold=fold.label, factor=factor, n_symbols=n, error="")
        row.update(metrics)
        if n > 1:
            row["density_raw"] = len(raw) / (n * (n - 1))
            row["density_resid"] = len(resid) / (n * (n - 1))
        logger.info(
            "Fold %s %s: n_raw=%s n_resid=%s removed_share=%s",
            fold.label,
            factor,
            row["n_raw"],
            row["n_resid"],
            row["removed_share"],
        )
        rows.append(row)
    folds = pd.DataFrame(rows, columns=FOLD_COLUMNS)
    return RawVsResidualResult(folds, _summarize(folds))


def write_raw_vs_residual_tables(
    result: RawVsResidualResult, *, out_dir: str | Path = TABLES_DIR
) -> list[Path]:
    """Escribe `raw_vs_residual_folds.csv` y `raw_vs_residual_summary.csv`; devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in (("folds", result.folds), ("summary", result.summary)):
        path = directory / f"raw_vs_residual_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas de grafo crudo frente a residualizado: %s", ", ".join(map(str, paths)))
    return paths
