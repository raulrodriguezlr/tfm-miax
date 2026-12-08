"""Control del efecto Epps en las aristas de lead-lag de 1 min (MIAX-070).

Mide arista a arista si la correlacion de retardo 1 cae cuando el seguidor opera mucho y si la
arista sobrevive a 5 min. Solo mide y acota: no cambia el grafo ni el pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR, FoldData, load_fold, project_fixed
from miax.eval.factor_sensitivity import FactorFitError, fold_edges
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.features.resample import horizon_returns_from_cache
from miax.graph import build_edges, fdr_table, lead_lag_pvalues, scale_by_past_volatility
from miax.graph.significance import DEFAULT_VOL_MIN_PERIODS, DEFAULT_VOL_WINDOW
from miax.ingest.store import DEFAULT_BASE_DIR, load_klines
from miax.ingest.universe import load_universe, to_ms
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"
_MINUTE_MS = 60_000

SPLIT_COLUMNS = ["corr_low", "corr_high", "n_low", "n_high", "ratio"]
EDGE_COLUMNS = [
    "fold",
    "source",
    "target",
    "lag",
    "corr",
    "weight",
    *SPLIT_COLUMNS,
    "survives_5m",
    "upper",
    "lower",
]
FOLD_COLUMNS = [
    "fold",
    "n_edges",
    "n_lag1",
    "n_ratio_nan",
    "n_edges_5m",
    "n_upper",
    "n_lower",
    "frac_upper",
    "frac_lower",
    "weight_frac_upper",
    "weight_frac_lower",
    "error",
]


class EppsConsistencyError(RuntimeError):
    """Entradas incoherentes entre si (error de programacion), no un fallo de datos de un fold."""


class EppsResult(NamedTuple):
    """Tabla por arista (con su clasificacion) y resumen por fold."""

    edges: pd.DataFrame
    folds: pd.DataFrame


def activity_thresholds(trades_train: pd.DataFrame, quantile: float = 0.5) -> pd.Series:
    """Umbral de operaciones por minuto de cada moneda: cuantil de sus minutos con operaciones."""
    if not 0 < quantile < 1:
        raise ValueError(f"quantile debe estar en (0, 1): {quantile}")
    # Solo recibe train (lo garantiza quien llama): el test no entra en el umbral.
    values = {}
    for symbol in trades_train.columns:
        column = trades_train[symbol].to_numpy(dtype="float64")
        column = column[np.isfinite(column) & (column > 0)]
        values[symbol] = float(np.quantile(column, quantile)) if column.size else np.nan
    return pd.Series(values, dtype="float64")


def _pearson(x: np.ndarray, y: np.ndarray, min_obs: int) -> float:
    """Correlacion de Pearson de dos vectores sin NaN; NaN si hay pocos puntos o varianza nula."""
    if x.size < min_obs:
        return float("nan")
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    if denom <= 0:
        return float("nan")
    return float((xc * yc).sum() / denom)


def follower_activity_split(
    edges: pd.DataFrame,
    residuals: pd.DataFrame,
    trades: pd.DataFrame,
    thresholds: pd.Series,
    *,
    min_obs: int = 500,
    min_abs_corr_low: float = 1e-3,
) -> pd.DataFrame:
    """Recalcula `corr(e_i(t-l), e_j(t))` con `j` poco y muy activo en el minuto t-1 de su cierre.

    Devuelve las aristas con `corr_low`, `corr_high`, `n_low`, `n_high` y `ratio = high / low`.
    """
    # `ratio` es NaN si algun grupo tiene menos de `min_obs`, si `|corr_low| < min_abs_corr_low` o
    # si los signos difieren. `trades` va alineado a `residuals` (operaciones de cada barra).
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    if not np.isfinite(min_abs_corr_low) or min_abs_corr_low <= 0:
        raise ValueError(f"min_abs_corr_low debe ser finito y > 0: {min_abs_corr_low}")
    # Incoherencias entre entradas: error de programacion, no de datos; `study_epps` no las captura.
    if not trades.index.equals(residuals.index):
        raise EppsConsistencyError("trades y residuals deben tener el mismo indice")
    out = edges.copy()
    names = set(residuals.columns)
    rows: list[dict[str, float]] = []
    for edge in edges.itertuples(index=False):
        source, target, lag = str(edge.source), str(edge.target), int(edge.lag)
        if lag < 1:
            raise EppsConsistencyError(f"el retardo debe ser >= 1: {lag}")
        if source not in names or target not in names:
            raise EppsConsistencyError(f"arista {source}->{target} fuera de los residuos")
        if target not in trades.columns or target not in thresholds.index:
            raise EppsConsistencyError(f"faltan operaciones o umbral de {target}")
        n = len(residuals)
        x = np.full(n, np.nan)
        g = np.full(n, np.nan)
        # x(t) = e_i(t-l): solo pasado de la fuente; g(t) = operaciones de j en la barra que cierra
        # en t-1, ya conocida en t. Ninguno de los dos mira al futuro.
        if lag < n:
            x[lag:] = residuals[source].to_numpy(dtype="float64")[: n - lag]
        g[1:] = trades[target].to_numpy(dtype="float64")[: n - 1]
        y = residuals[target].to_numpy(dtype="float64")
        threshold = float(thresholds[target])
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(g) & np.isfinite(threshold)
        low = valid & (g < threshold)
        high = valid & (g >= threshold)
        corr_low = _pearson(x[low], y[low], min_obs)
        corr_high = _pearson(x[high], y[high], min_obs)
        ratio = float("nan")
        if (
            np.isfinite(corr_low)
            and np.isfinite(corr_high)
            and abs(corr_low) >= min_abs_corr_low
            and np.sign(corr_low) == np.sign(corr_high)
        ):
            ratio = corr_high / corr_low
        rows.append(
            {
                "corr_low": corr_low,
                "corr_high": corr_high,
                "n_low": float(low.sum()),
                "n_high": float(high.sum()),
                "ratio": ratio,
            }
        )
    stats = pd.DataFrame(rows, columns=SPLIT_COLUMNS, index=out.index)
    for column in SPLIT_COLUMNS:
        out[column] = stats[column]
    out["n_low"] = out["n_low"].astype("int64")
    out["n_high"] = out["n_high"].astype("int64")
    return out


def horizon_survival(edges_1m: pd.DataFrame, edges_5m: pd.DataFrame) -> pd.Series:
    """Por arista de 1 min, True si el mismo par `i -> j` es arista de 5 min con el mismo signo."""
    # Funcion pura sobre aristas ya calculadas dentro del fold: no hay nada que filtrar.
    sign_5m = {
        (str(s), str(t)): np.sign(c)
        for s, t, c in zip(edges_5m["source"], edges_5m["target"], edges_5m["corr"], strict=True)
    }
    flags = [
        sign_5m.get((str(s), str(t))) == np.sign(c)
        for s, t, c in zip(edges_1m["source"], edges_1m["target"], edges_1m["corr"], strict=True)
    ]
    return pd.Series(flags, index=edges_1m.index, dtype="bool")


def classify_epps(
    edges: pd.DataFrame, *, max_ratio: float = 0.5, epps_lag: int = 1
) -> pd.DataFrame:
    """Marca `upper` (lag Epps y ratio < max_ratio) y `lower` (ademas no sobrevive a 5 min).

    Necesita `lag`, `ratio` y `survives_5m`; un `ratio` NaN nunca se clasifica como Epps.
    """
    if not np.isfinite(max_ratio) or max_ratio <= 0:
        raise ValueError(f"max_ratio debe ser finito y > 0: {max_ratio}")
    if epps_lag < 1:
        raise ValueError(f"epps_lag debe ser >= 1: {epps_lag}")
    missing = [c for c in ("lag", "ratio", "survives_5m") if c not in edges.columns]
    if missing:
        raise EppsConsistencyError(f"faltan columnas {missing}")
    out = edges.copy()
    ratio = out["ratio"].astype("float64")
    upper = (out["lag"].astype("int64") == epps_lag) & (ratio < max_ratio)  # NaN < x es False
    out["upper"] = upper.astype("bool")
    out["lower"] = (upper & ~out["survives_5m"].astype("bool")).astype("bool")
    return out


def _fold_row(
    label: str, classified: pd.DataFrame, n_edges_5m: int, epps_lag: int
) -> dict[str, object]:
    """Resumen de un fold: aristas, cotas por numero y por peso |corr|."""
    n = len(classified)
    weight = classified["weight"].astype("float64")
    total = float(weight.sum())
    row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
    lag1 = classified["lag"].astype("int64") == epps_lag
    row.update(
        fold=label,
        n_edges=n,
        n_lag1=int(lag1.sum()),
        n_ratio_nan=int((lag1 & classified["ratio"].isna()).sum()),
        n_edges_5m=n_edges_5m,
        n_upper=int(classified["upper"].sum()),
        n_lower=int(classified["lower"].sum()),
        error="",
    )
    if n:
        row["frac_upper"] = float(classified["upper"].mean())
        row["frac_lower"] = float(classified["lower"].mean())
    if total > 0:
        row["weight_frac_upper"] = float(weight[classified["upper"]].sum() / total)
        row["weight_frac_lower"] = float(weight[classified["lower"]].sum() / total)
    return row


def load_trades_grid(
    symbols: Sequence[str],
    index: pd.DatetimeIndex,
    *,
    base_dir: str | Path = DEFAULT_BASE_DIR,
) -> pd.DataFrame:
    """Operaciones por minuto alineadas a `index`: la fila t lleva la barra que cierra en t."""
    start_ms = to_ms(index[0]) - _MINUTE_MS
    end_ms = to_ms(index[-1]) - _MINUTE_MS
    columns: dict[str, pd.Series] = {}
    for symbol in symbols:
        frame = load_klines(
            symbol,
            "1m",
            base_dir=base_dir,
            start_ms=start_ms,
            end_ms=end_ms,
            columns=["num_trades"],
        )
        # La barra que abre en t-1 min cierra en t: se etiqueta con su cierre, como los retornos.
        closes = pd.DatetimeIndex(
            (frame["open_time"].to_numpy(dtype="int64") + _MINUTE_MS).astype("datetime64[ms]"),
            tz="UTC",
        )
        columns[symbol] = pd.Series(
            frame["num_trades"].to_numpy(dtype="float64"), index=closes
        ).reindex(index)
    return pd.DataFrame(columns, index=index, dtype="float64")


def _edges_5m(
    fold: FoldData,
    *,
    alpha: float,
    n_shifts: int,
    min_obs: int,
    min_shift_rows: int,
    base_dir: str | Path,
) -> pd.DataFrame:
    """Aristas de lag 1 (5 min) con el factor media ajustado en train a 5 min, BH y poda 0."""
    # Train a 5 min = [train_start, test_start) y test = [test_start, test_end): el ajuste acaba
    # antes del test y cada retorno de 5 min solo usa barras anteriores a su fila.
    train = horizon_returns_from_cache(
        fold.kept, "5m", to_ms(fold.train_start), to_ms(fold.test_start), base_dir=base_dir
    )
    test = horizon_returns_from_cache(
        fold.kept, "5m", to_ms(fold.test_start), to_ms(fold.test_end), base_dir=base_dir
    )
    fit = project_fixed(MeanFactor, train, test)
    if fit.n_failed:
        raise FactorFitError("ajuste del factor a 5 min fallido")
    table = lead_lag_pvalues(
        fit.residuals,
        max_lag=1,
        lags=[1],
        n_shifts=n_shifts,
        min_obs=min_obs,
        min_shift_rows=min_shift_rows,
    )
    return build_edges(fdr_table(table, alpha, method="bh"))


def _fold_epps(
    fold: FoldData,
    *,
    quantile: float,
    max_ratio: float,
    epps_lag: int,
    min_group_obs: int,
    min_abs_corr_low: float,
    alpha: float,
    n_shifts: int,
    min_obs: int,
    min_shift_rows: int,
    base_dir: str | Path,
) -> tuple[pd.DataFrame, int]:
    """Aristas de 1 min de un fold con su split por actividad, supervivencia y clasificacion."""
    edges_1m = fold_edges(
        fold,
        MeanFactor,
        alpha=alpha,
        n_shifts=n_shifts,
        min_obs=min_obs,
        min_shift_rows=min_shift_rows,
    )
    edges_5m = _edges_5m(
        fold,
        alpha=alpha,
        n_shifts=n_shifts,
        min_obs=min_obs,
        min_shift_rows=min_shift_rows,
        base_dir=base_dir,
    )
    fit = project_fixed(MeanFactor, fold.returns_train, fold.returns_test)
    # El mismo escalado causal que usa `lead_lag_pvalues` para las aristas (solo minutos pasados).
    scaled = scale_by_past_volatility(
        fit.residuals, DEFAULT_VOL_WINDOW, min_periods=DEFAULT_VOL_MIN_PERIODS
    )
    trades_all = load_trades_grid(
        fold.kept,
        fold.returns_train.index.append(fold.returns_test.index),
        base_dir=base_dir,
    )
    n_train = len(fold.returns_train)
    # Umbral solo con train; el test solo aporta el split de cada arista.
    thresholds = activity_thresholds(trades_all.iloc[:n_train], quantile)
    split = follower_activity_split(
        edges_1m,
        scaled,
        trades_all.iloc[n_train:],
        thresholds,
        min_obs=min_group_obs,
        min_abs_corr_low=min_abs_corr_low,
    )
    split["survives_5m"] = horizon_survival(split, edges_5m)
    classified = classify_epps(split, max_ratio=max_ratio, epps_lag=epps_lag)
    classified.insert(0, "fold", fold.label)
    return classified[EDGE_COLUMNS], len(edges_5m)


def study_epps(
    tests: Sequence[str] = DEFAULT_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    quantile: float = 0.5,
    max_ratio: float = 0.5,
    epps_lag: int = 1,
    min_group_obs: int = 500,
    min_abs_corr_low: float = 1e-3,
    alpha: float = 0.05,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> EppsResult:
    """Cota superior e inferior del lead-lag espurio por Epps en cada fold, con el factor media."""
    # Parametros de la API: se validan antes de cargar datos para no esconderlos como error de fold.
    if not 0 < quantile < 1:
        raise ValueError(f"quantile debe estar en (0, 1): {quantile}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if not np.isfinite(max_ratio) or max_ratio <= 0:
        raise ValueError(f"max_ratio debe ser finito y > 0: {max_ratio}")
    if epps_lag < 1:
        raise ValueError(f"epps_lag debe ser >= 1: {epps_lag}")
    if min_group_obs < 2 or min_obs < 2 or n_shifts < 1:
        raise ValueError("min_group_obs y min_obs deben ser >= 2 y n_shifts >= 1")
    if not np.isfinite(min_abs_corr_low) or min_abs_corr_low <= 0:
        raise ValueError(f"min_abs_corr_low debe ser finito y > 0: {min_abs_corr_low}")
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
    edge_frames: list[pd.DataFrame] = []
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
        try:
            classified, n_5m = _fold_epps(
                fold,
                quantile=quantile,
                max_ratio=max_ratio,
                epps_lag=epps_lag,
                min_group_obs=min_group_obs,
                min_abs_corr_low=min_abs_corr_low,
                alpha=alpha,
                n_shifts=n_shifts,
                min_obs=min_obs,
                min_shift_rows=min_shift_rows,
                base_dir=base_dir,
            )
        except ValueError as exc:  # FactorFitError y datos insuficientes; EppsConsistencyError no
            logger.warning("Fold %s sin analisis de Epps: %s", fold.label, exc)
            row = dict.fromkeys(FOLD_COLUMNS, np.nan)
            row.update(fold=fold.label, error=str(exc))
            rows.append(row)
            continue
        edge_frames.append(classified)
        row = _fold_row(fold.label, classified, n_5m, epps_lag)
        logger.info(
            "Fold %s: n_edges=%s n_upper=%s n_lower=%s",
            fold.label,
            row["n_edges"],
            row["n_upper"],
            row["n_lower"],
        )
        rows.append(row)
    edges = (
        pd.concat(edge_frames, ignore_index=True)
        if edge_frames
        else pd.DataFrame(columns=EDGE_COLUMNS)
    )
    return EppsResult(edges, pd.DataFrame(rows, columns=FOLD_COLUMNS))


def write_epps_tables(result: EppsResult, *, out_dir: str | Path = TABLES_DIR) -> list[Path]:
    """Escribe `epps_folds.csv` y `epps_edges.csv` con formato numerico fijo; devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in (("folds", result.folds), ("edges", result.edges)):
        path = directory / f"epps_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas del control de Epps: %s", ", ".join(str(p) for p in paths))
    return paths
