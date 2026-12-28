"""Sensibilidad del grafo de lead-lag al factor elegido (MIAX-056).

Por fold de D-37 se construye el grafo (066) con los residuos de cada factor y se compara con el
de la referencia. No elige factor: dice si la conclusion depende de esa eleccion.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import (
    TABLES_DIR,
    FactorFitError,
    FoldData,
    fold_model,
    load_fold,
    project_fixed,
)
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.features.factor import FactorModel
from miax.features.factor_btc import BtcFactor
from miax.features.factor_lagged import LaggedFactor
from miax.features.factor_loo import LooMeanFactor
from miax.features.factor_mean import MeanFactor
from miax.features.factor_pca import PcaFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph import build_edges, fdr_table, lead_lag_pvalues
from miax.graph.significance import DEFAULT_VOL_WINDOW
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"
_MIN_SPEARMAN_EDGES = 3

SENSITIVITY_MAKERS: dict[str, Callable[[], FactorModel]] = {
    "mean": MeanFactor,
    "pca": PcaFactor,
    "btc": BtcFactor,
    "loo_mean": LooMeanFactor,
    "lagged_mean": lambda: LaggedFactor(MeanFactor()),
}

METRIC_COLUMNS = [
    "n_edges",
    "jaccard",
    "sign_agreement",
    "lag_agreement",
    "weight_spearman",
    "top_leaders_overlap",
]
FOLD_COLUMNS = ["fold", "factor", *METRIC_COLUMNS, "error"]
SUMMARY_COLUMNS = ["factor", "n_folds", *METRIC_COLUMNS, "market_factor", "verdict"]
COMPARE_COLUMNS = ["factor", *METRIC_COLUMNS]


class FactorSensitivityResult(NamedTuple):
    """Tabla por fold y factor, y su resumen (mediana entre folds) con el veredicto."""

    folds: pd.DataFrame
    summary: pd.DataFrame


def _edge_index(edges: pd.DataFrame, name: str) -> pd.DataFrame:
    """Aristas indexadas por el par ordenado (source, target); error si un par se repite."""
    indexed = edges.set_index(["source", "target"])
    if indexed.index.has_duplicates:
        raise ValueError(f"aristas duplicadas en el factor {name!r}")
    return indexed


def _top_leaders(edges: pd.DataFrame, top_k: int) -> set[str]:
    """Las top_k monedas con mas aristas salientes; los empates se rompen por nombre."""
    counts = edges["source"].value_counts()
    ordered = sorted(counts.items(), key=lambda item: (-item[1], str(item[0])))
    return {str(name) for name, _ in ordered[:top_k]}


def compare_edge_sets(
    edges: Mapping[str, pd.DataFrame], reference: str = "mean", *, top_k: int = 5
) -> pd.DataFrame:
    """Compara las aristas de cada factor con las de la referencia, par ordenado a par ordenado.

    La fila de la referencia sale con jaccard 1 (o NaN si no tiene aristas). Funcion pura.
    """
    if reference not in edges:
        raise ValueError(f"la referencia {reference!r} no esta entre los factores {list(edges)}")
    if top_k < 1:
        raise ValueError(f"top_k debe ser >= 1: {top_k}")
    ref = _edge_index(edges[reference], reference)
    ref_leaders = _top_leaders(edges[reference], top_k)
    rows: list[dict[str, object]] = []
    for name, frame in edges.items():
        other = _edge_index(frame, name)
        common = ref.index.intersection(other.index)
        union = ref.index.union(other.index)
        row: dict[str, object] = dict.fromkeys(COMPARE_COLUMNS, np.nan)
        row["factor"] = name
        row["n_edges"] = len(other)
        row["top_leaders_overlap"] = len(ref_leaders & _top_leaders(frame, top_k))
        if len(union):
            row["jaccard"] = len(common) / len(union)
        if len(common):
            a, b = ref.loc[common], other.loc[common]
            row["sign_agreement"] = float((a["sign"] == b["sign"]).mean())
            row["lag_agreement"] = float((a["lag"] == b["lag"]).mean())
        if len(common) >= _MIN_SPEARMAN_EDGES:
            row["weight_spearman"] = float(
                a["weight"].astype("float64").corr(b["weight"].astype("float64"), method="spearman")
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=COMPARE_COLUMNS)


def _verdict(
    jaccard: float,
    sign: float,
    *,
    insensitive_jaccard: float,
    insensitive_sign: float,
    sensitive_jaccard: float,
) -> str:
    """Regla fijada antes de ver los datos, sobre las medianas entre folds."""
    if not np.isfinite(jaccard):
        return "sin datos"
    if jaccard >= insensitive_jaccard and np.isfinite(sign) and sign >= insensitive_sign:
        return "insensible"
    if jaccard < sensitive_jaccard:
        return "sensible"
    return "parcialmente sensible"


def _summarize(
    folds: pd.DataFrame,
    names: Sequence[str],
    reference: str,
    *,
    non_market: Sequence[str],
    insensitive_jaccard: float,
    insensitive_sign: float,
    sensitive_jaccard: float,
) -> pd.DataFrame:
    """Mediana entre folds validos de cada metrica por factor, con `market_factor` y `verdict`."""
    rows: list[dict[str, object]] = []
    for name in names:
        valid = folds[(folds["factor"] == name) & (folds["error"] == "")]
        row: dict[str, object] = {"factor": name, "n_folds": len(valid)}
        for column in METRIC_COLUMNS:
            row[column] = float(valid[column].median()) if len(valid) else float("nan")
        row["market_factor"] = name not in non_market
        row["verdict"] = (
            "referencia"
            if name == reference
            else _verdict(
                float(row["jaccard"]),  # type: ignore[arg-type]
                float(row["sign_agreement"]),  # type: ignore[arg-type]
                insensitive_jaccard=insensitive_jaccard,
                insensitive_sign=insensitive_sign,
                sensitive_jaccard=sensitive_jaccard,
            )
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def returns_edges(
    returns: pd.DataFrame,
    *,
    alpha: float = 0.05,
    fdr_method: str = "bh",
    min_abs_corr: float = 0.0,
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    engine: str = "direct",
    vol_window: int | None = DEFAULT_VOL_WINDOW,
    vol_min_periods: int | None = None,
) -> pd.DataFrame:
    """Aristas de lead-lag (p-valor, FDR y `build_edges`) de unos retornos o residuos dados."""
    # Funcion sobre la matriz recibida: no ajusta nada con otros datos, asi que no hay fuga.
    table = lead_lag_pvalues(
        returns,
        max_lag=max_lag,
        n_shifts=n_shifts,
        min_obs=min_obs,
        min_shift_rows=min_shift_rows,
        engine=engine,  # type: ignore[arg-type]
        vol_window=vol_window,
        vol_min_periods=vol_min_periods,
    )
    return build_edges(
        fdr_table(table, alpha, method=fdr_method),  # type: ignore[arg-type]
        min_abs_corr=min_abs_corr,
    )


def fold_residuals(fold: FoldData, make_model: Callable[[], FactorModel]) -> pd.DataFrame:
    """Residuos de test de un fold con el factor ajustado en train; `FactorFitError` si falla."""
    # El factor se ajusta solo con train (acaba antes de test_start) y test se proyecta
    # sin reajustar (D-03): los residuos de test no ven nada posterior al ajuste.
    fit = project_fixed(fold_model(fold, make_model), fold.returns_train, fold.returns_test)
    if fit.n_failed:
        raise FactorFitError("ajuste del factor fallido")
    return fit.residuals


def fold_edges(
    fold: FoldData,
    make_model: Callable[[], FactorModel],
    *,
    alpha: float = 0.05,
    fdr_method: str = "bh",
    min_abs_corr: float = 0.0,
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    engine: str = "direct",
) -> pd.DataFrame:
    """Aristas de lead-lag de un fold con los residuos de un factor; ValueError si algo falla."""
    return returns_edges(
        fold_residuals(fold, make_model),
        alpha=alpha,
        fdr_method=fdr_method,
        min_abs_corr=min_abs_corr,
        max_lag=max_lag,
        n_shifts=n_shifts,
        min_obs=min_obs,
        min_shift_rows=min_shift_rows,
        engine=engine,
    )


def study_factor_sensitivity(
    tests: Sequence[str] = DEFAULT_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    makers: Mapping[str, Callable[[], FactorModel]] | None = None,
    reference: str = "mean",
    alpha: float = 0.05,
    fdr_method: str = "bh",
    min_abs_corr: float = 0.0,
    top_k: int = 5,
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    insensitive_jaccard: float = 0.5,
    insensitive_sign: float = 0.9,
    sensitive_jaccard: float = 0.3,
    non_market: Sequence[str] = ("btc",),
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> FactorSensitivityResult:
    """Grafo de lead-lag por fold y factor, comparado con el de la referencia en cada fold.

    Las semillas de `lead_lag_pvalues` son las de por defecto y se comparten entre factores. Con
    `btc` el residuo de BTC es NaN (D-34): su grafo no tiene aristas con BTC y su jaccard frente
    a `mean` baja por construccion.
    """
    if not sensitive_jaccard <= insensitive_jaccard:
        raise ValueError("sensitive_jaccard debe ser <= insensitive_jaccard")
    # Parametros de la API: se validan antes de cargar datos para no esconderlos como error de fold.
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if fdr_method not in ("bh", "by"):
        raise ValueError(f"fdr_method debe ser 'bh' o 'by': {fdr_method!r}")
    if max_lag < 1:
        raise ValueError(f"max_lag debe ser >= 1: {max_lag}")
    if not np.isfinite(min_abs_corr) or min_abs_corr < 0:
        raise ValueError(f"min_abs_corr debe ser finito y >= 0: {min_abs_corr}")
    if n_shifts < 1:
        raise ValueError(f"n_shifts debe ser >= 1: {n_shifts}")
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    if min_shift_rows <= max_lag:
        raise ValueError(f"min_shift_rows ({min_shift_rows}) debe ser > max_lag ({max_lag})")
    if top_k < 1:
        raise ValueError(f"top_k debe ser >= 1: {top_k}")
    chosen = dict(SENSITIVITY_MAKERS if makers is None else makers)
    if reference not in chosen:
        raise ValueError(f"la referencia {reference!r} no esta entre los factores {list(chosen)}")
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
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
        graphs: dict[str, pd.DataFrame] = {}
        errors: dict[str, str] = {}
        for name, make_model in chosen.items():
            try:
                graphs[name] = fold_edges(
                    fold,
                    make_model,
                    alpha=alpha,
                    fdr_method=fdr_method,
                    min_abs_corr=min_abs_corr,
                    max_lag=max_lag,
                    n_shifts=n_shifts,
                    min_obs=min_obs,
                    min_shift_rows=min_shift_rows,
                )
            except FactorFitError as exc:
                errors[name] = str(exc)
            except ValueError as exc:
                errors[name] = str(exc)
                logger.warning("Fold %s %s sin grafo: %s", fold.label, name, exc)
        metrics = (
            compare_edge_sets(graphs, reference, top_k=top_k).set_index("factor")
            if reference in graphs
            else pd.DataFrame(columns=METRIC_COLUMNS)
        )
        for name in chosen:
            row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
            row.update(fold=fold.label, factor=name, error="")
            if name in metrics.index:
                row.update(metrics.loc[name].to_dict())
            else:
                row["error"] = errors.get(name, f"referencia {reference!r} sin grafo")
            logger.info(
                "Fold %s %s: n_edges=%s jaccard=%s",
                fold.label,
                name,
                row["n_edges"],
                row["jaccard"],
            )
            rows.append(row)
    folds = pd.DataFrame(rows, columns=FOLD_COLUMNS)
    summary = _summarize(
        folds,
        list(chosen),
        reference,
        non_market=non_market,
        insensitive_jaccard=insensitive_jaccard,
        insensitive_sign=insensitive_sign,
        sensitive_jaccard=sensitive_jaccard,
    )
    return FactorSensitivityResult(folds, summary)


def write_factor_sensitivity_tables(
    result: FactorSensitivityResult, *, out_dir: str | Path = TABLES_DIR
) -> list[Path]:
    """Escribe las dos tablas en CSV con orden y formato numerico fijos; devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in (("folds", result.folds), ("summary", result.summary)):
        path = directory / f"factor_sensitivity_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas de sensibilidad al factor: %s", ", ".join(str(p) for p in paths))
    return paths
