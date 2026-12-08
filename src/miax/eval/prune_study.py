"""Calibracion de la poda del grafo de lead-lag (MIAX-068), fuera de los folds de D-37.

Por fold se construye el grafo (066) una vez y se poda con cada combinacion de suelo de peso y
maximo de entrantes. La regla de eleccion esta fijada antes de ver los datos.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR, load_fold
from miax.eval.factor_sensitivity import SENSITIVITY_MAKERS, fold_edges
from miax.features.panel_store import PANEL_DIR
from miax.graph import prune_edges
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"

DEFAULT_MAX_DENSITY = 0.20
DEFAULT_MIN_IN_COVERAGE = 0.90

# Cuatro trimestres de 2022: fuera de los 12 folds de D-37 (2023T1 a 2025T4), para no calibrar
# sobre lo que luego se evalua.
CALIBRATION_TESTS = ("2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01")

METRIC_COLUMNS = [
    "n_nodes",
    "n_edges_raw",
    "n_edges",
    "density",
    "in_coverage",
    "isolated_share",
    "weight_kept",
    "reciprocal_pairs",
]
_COUNT_COLUMNS = ["n_nodes", "n_edges_raw", "n_edges", "reciprocal_pairs"]
FOLD_COLUMNS = ["fold", "min_abs_corr", "max_in_degree", *METRIC_COLUMNS, "error"]
SUMMARY_COLUMNS = ["min_abs_corr", "max_in_degree", "n_folds", *METRIC_COLUMNS]


def _reciprocal_pairs(edges: pd.DataFrame) -> int:
    """Pares no ordenados {a, b} con arista en los dos sentidos."""
    both = edges[["source", "target"]].merge(
        edges[["source", "target"]].rename(columns={"source": "target", "target": "source"}),
        on=["source", "target"],
    )
    return len(both) // 2


def _graph_metrics(raw: pd.DataFrame, pruned: pd.DataFrame, n_nodes: int) -> dict[str, object]:
    """Metricas del grafo podado frente al grafo sin podar de un fold con `n_nodes` nodos."""
    n_edges = len(pruned)
    touched = pd.concat([pruned["source"], pruned["target"]]).nunique()
    raw_weight = float(raw["weight"].sum())
    return {
        "n_nodes": n_nodes,
        "n_edges_raw": len(raw),
        "n_edges": n_edges,
        "density": n_edges / (n_nodes * (n_nodes - 1)) if n_nodes >= 2 else 0.0,
        "in_coverage": pruned["target"].nunique() / n_nodes if n_nodes else np.nan,
        "isolated_share": (n_nodes - touched) / n_nodes if n_nodes else np.nan,
        "weight_kept": float(pruned["weight"].sum()) / raw_weight if len(raw) else np.nan,
        "reciprocal_pairs": _reciprocal_pairs(pruned),
    }


def _typed(table: pd.DataFrame) -> pd.DataFrame:
    """Fija los tipos: `max_in_degree` y los conteos como Int64 (con NA), el resto como float."""
    out = table.copy()
    out["max_in_degree"] = out["max_in_degree"].astype("Int64")
    for column in _COUNT_COLUMNS:
        out[column] = out[column].astype("Int64")
    for column in METRIC_COLUMNS:
        if column not in _COUNT_COLUMNS:
            out[column] = out[column].astype("float64")
    out["min_abs_corr"] = out["min_abs_corr"].astype("float64")
    return out


def study_pruning(
    tests: Sequence[str] = CALIBRATION_TESTS,
    *,
    floors: Sequence[float] = (0.0, 0.01, 0.015, 0.02),
    max_in_degrees: Sequence[int | None] = (3, 5, 8, None),
    universe: pd.DataFrame | None = None,
    factor: str = "mean",
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> pd.DataFrame:
    """Tabla por fold y combinacion (suelo, maximo de entrantes) con las metricas del grafo podado.

    El grafo de cada fold se construye una vez; un fold que falla deja sus filas con `error`.
    """
    if factor not in SENSITIVITY_MAKERS:
        raise ValueError(f"factor {factor!r} no esta entre {list(SENSITIVITY_MAKERS)}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if fdr_method not in ("bh", "by"):
        raise ValueError(f"fdr_method debe ser 'bh' o 'by': {fdr_method!r}")
    if max_lag < 1:
        raise ValueError(f"max_lag debe ser >= 1: {max_lag}")
    if n_shifts < 1:
        raise ValueError(f"n_shifts debe ser >= 1: {n_shifts}")
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    if min_shift_rows <= max_lag:
        raise ValueError(f"min_shift_rows ({min_shift_rows}) debe ser > max_lag ({max_lag})")
    combos = [(f, k) for f in dict.fromkeys(floors) for k in dict.fromkeys(max_in_degrees)]
    if not combos:
        raise ValueError("hacen falta al menos un suelo y un maximo de entrantes")
    probe = pd.DataFrame({"source": [], "target": [], "weight": []})
    for floor, k in combos:  # prune_edges valida cada valor
        prune_edges(probe, min_abs_corr=floor, max_in_degree=k)
    make_model = SENSITIVITY_MAKERS[factor]
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
    rows: list[dict[str, object]] = []
    for test_start in starts:
        label = f"{test_start:%Y-%m-%d}"  # misma etiqueta que construye `load_fold`
        raw, n_nodes, error = None, np.nan, ""
        try:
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
            # El grafo usa un factor ajustado solo con train y aplicado a test (D-03, en
            # `fold_edges`); la poda es una funcion pura sobre esas aristas: no anade fuga.
            raw = fold_edges(
                fold,
                make_model,
                alpha=alpha,
                fdr_method=fdr_method,
                max_lag=max_lag,
                n_shifts=n_shifts,
                min_obs=min_obs,
                min_shift_rows=min_shift_rows,
            )
            n_nodes = len(fold.kept)
        except (ValueError, OSError) as exc:  # OSError incluye FileNotFoundError de la cache
            raw, error = None, str(exc)
            logger.warning("Fold %s sin grafo: %s", label, exc)
        for floor, k in combos:
            row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
            row.update(fold=label, min_abs_corr=floor, max_in_degree=k, error=error)
            if raw is not None:
                pruned = prune_edges(raw, min_abs_corr=floor, max_in_degree=k)
                row.update(_graph_metrics(raw, pruned, n_nodes))
                logger.info(
                    "Fold %s floor=%s k=%s: %d de %d aristas",
                    label,
                    floor,
                    k,
                    len(pruned),
                    len(raw),
                )
            rows.append(row)
    return _typed(pd.DataFrame(rows, columns=FOLD_COLUMNS))


def summarize_pruning(folds: pd.DataFrame) -> pd.DataFrame:
    """Mediana entre folds sin error de cada metrica, por combinacion (suelo, maximo)."""
    rows: list[dict[str, object]] = []
    valid = folds[folds["error"] == ""]
    combos = folds[["min_abs_corr", "max_in_degree"]].drop_duplicates()
    for floor, k in combos.itertuples(index=False):
        same_k = valid["max_in_degree"].isna() if pd.isna(k) else valid["max_in_degree"] == k
        part = valid[(valid["min_abs_corr"] == floor) & same_k]
        row: dict[str, object] = {"min_abs_corr": floor, "max_in_degree": k, "n_folds": len(part)}
        for column in METRIC_COLUMNS:
            row[column] = float(part[column].astype("float64").median()) if len(part) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    out["max_in_degree"] = out["max_in_degree"].astype("Int64")
    return out


def choose_pruning(
    folds: pd.DataFrame,
    *,
    max_density: float = DEFAULT_MAX_DENSITY,
    min_in_coverage: float = DEFAULT_MIN_IN_COVERAGE,
) -> pd.Series | None:
    """Combinacion menos agresiva con densidad y cobertura de entrantes aceptables, o `None`.

    Regla fijada antes de ver datos: sobre las medianas entre folds sin error, candidata si
    density <= max_density e in_coverage >= min_in_coverage; gana la de mas aristas (empate:
    menor suelo y luego mayor k, con `None` como infinito).
    """
    summary = summarize_pruning(folds)
    ok = (summary["density"] <= max_density) & (summary["in_coverage"] >= min_in_coverage)
    candidates = summary[ok.fillna(False)].copy()
    if candidates.empty:
        logger.warning(
            "Ninguna combinacion cumple density <= %s e in_coverage >= %s",
            max_density,
            min_in_coverage,
        )
        return None
    candidates["_k"] = candidates["max_in_degree"].astype("float64").fillna(np.inf)
    best = candidates.sort_values(
        ["n_edges", "min_abs_corr", "_k"], ascending=[False, True, False], kind="stable"
    ).iloc[0]
    return best.drop("_k")


def write_pruning_tables(
    folds: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    prefix: str,
    out_dir: str | Path = TABLES_DIR,
) -> list[Path]:
    """Escribe `prune_{prefix}_folds.csv` y `prune_{prefix}_summary.csv`; devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in (("folds", folds), ("summary", summary)):
        path = directory / f"prune_{prefix}_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas de poda: %s", ", ".join(str(p) for p in paths))
    return paths
