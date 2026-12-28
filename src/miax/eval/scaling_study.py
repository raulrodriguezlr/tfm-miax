"""Aguante del escalado por volatilidad pasada (D-49) ante saltos bruscos (MIAX-236).

Sobre los residuos de test de los trimestres de 2022 se repite el placebo de D-50 y el grafo de
lead-lag con varias ventanas de escalado. La regla de decision esta fijada antes de ver los datos.
No cambia ningun valor por defecto.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR, FoldData, fold_windows, load_fold
from miax.eval.factor_sensitivity import (
    SENSITIVITY_MAKERS,
    compare_edge_sets,
    fold_residuals,
    returns_edges,
)
from miax.eval.prune_study import CALIBRATION_TESTS
from miax.features.panel_store import PANEL_DIR
from miax.graph.significance import DEFAULT_VOL_WINDOW, placebo_calibration, scale_residuals
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.utils.parallel import run_bounded

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"

WINDOWS = (60, 30, 15)
REFERENCE_WINDOW = DEFAULT_VOL_WINDOW
# Retardos lejanos del placebo (D-50).
PLACEBO_LAGS = (61, 62, 63, 64, 65)
# Desde aqui hay folds de evaluacion (D-37): la ventana no se elige mirandolos.
SELECTION_LIMIT = pd.Timestamp("2023-01-01", tz="UTC")
# Apertura de las velas, inicio incluido y fin excluido (UTC). Descriptivo: fuera de la regla.
EVENTS = {
    "LUNA": ("2022-05-07", "2022-05-14"),
    "FTX": ("2022-11-06", "2022-11-13"),
}

_COMPARE_METRICS = ["jaccard", "sign_agreement", "lag_agreement", "weight_spearman"]
FOLD_COLUMNS = [
    "fold",
    "vol_window",
    "placebo",
    "n_pairs",
    "row_share",
    "n_edges",
    *_COMPARE_METRICS,
    "error",
]
EVENT_COLUMNS = ["event", "vol_window", "placebo", "n_pairs", "n_rows", "error"]
DECISION_COLUMNS = ["criterion", "value", "limit", "passed", "detail"]


class ScalingResult(NamedTuple):
    """Tabla por fold y ventana, placebo en los eventos y decision de la regla."""

    folds: pd.DataFrame
    events: pd.DataFrame
    decision: pd.DataFrame


def min_periods_for(window: int) -> int:
    """Minimo de minutos para escalar con una ventana: la mitad redondeada hacia arriba."""
    return (window + 1) // 2


def _events_in(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """Eventos que empiezan dentro del trimestre `[start, end)`."""
    return [
        name for name, (first, _) in EVENTS.items() if start <= pd.Timestamp(first, tz="UTC") < end
    ]


def _failed_rows(
    label: str, events: Sequence[str], windows: Sequence[int], error: str
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Filas de un fold sin residuos: valores vacios y el mensaje en `error`."""
    folds = [{"fold": label, "vol_window": w, "error": error} for w in windows]
    measured = [
        {"event": name, "vol_window": w, "error": error} for name in events for w in windows
    ]
    return folds, measured


def _fold_task(
    fold: FoldData,
    factor: str,
    windows: Sequence[int],
    events: Sequence[str],
    edge_params: dict[str, object],
    placebo_params: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Filas por ventana y por evento de un fold; es funcion de modulo para otro proceso."""
    try:
        # Sin fuga: factor ajustado solo con train y proyectado en test sin reajustar (D-03).
        residuals = fold_residuals(fold, SENSITIVITY_MAKERS[factor])
    except (ValueError, OSError) as exc:
        logger.warning("Fold %s sin residuos: %s", fold.label, exc)
        return _failed_rows(fold.label, events, windows, str(exc))

    finite = int(np.isfinite(residuals.to_numpy()).sum())
    rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    graphs: dict[str, pd.DataFrame] = {}
    for window in windows:
        row: dict[str, object] = {"fold": fold.label, "vol_window": window, "error": ""}
        rows.append(row)
        # Sin fuga: la volatilidad de t sale solo de los minutos anteriores (shift de 1). Se escala
        # el trimestre entero, antes de recortar eventos, para no perder el arranque de cada uno.
        scaled = scale_residuals(residuals, window, min_periods_for(window))
        row["row_share"] = np.isfinite(scaled.to_numpy()).sum() / finite if finite else np.nan
        try:
            # Sin fuga: la serie ya va escalada (`vol_window=None`) y los retardos 61..65 solo
            # enfrentan el pasado del lider con el presente del seguidor.
            placebo = placebo_calibration(
                scaled,
                PLACEBO_LAGS,
                vol_window=None,
                **placebo_params,  # type: ignore[arg-type]
            )
            row.update(placebo=placebo.fraction, n_pairs=placebo.n_pairs)
            # Sin fuga: retardos positivos y escalado causal sobre los mismos residuos.
            edges = returns_edges(
                residuals,
                vol_window=window,
                vol_min_periods=min_periods_for(window),
                **edge_params,  # type: ignore[arg-type]
            )
            graphs[str(window)] = edges
            row["n_edges"] = len(edges)
        except (ValueError, OSError) as exc:
            row["error"] = str(exc)
            logger.warning("Fold %s ventana %d: %s", fold.label, window, exc)
        for name in events:
            first, last = (pd.Timestamp(text, tz="UTC") for text in EVENTS[name])
            # Sin fuga: serie ya escalada solo con su pasado. La fila es el cierre de la vela:
            # (first, last] son las velas que abren en [first, last).
            part = scaled[(scaled.index > first) & (scaled.index <= last)]
            event_row: dict[str, object] = {
                "event": name,
                "vol_window": window,
                "n_rows": len(part),
                "error": "",
            }
            try:
                placebo = placebo_calibration(
                    part,
                    PLACEBO_LAGS,
                    vol_window=None,
                    **placebo_params,  # type: ignore[arg-type]
                )
                event_row.update(placebo=placebo.fraction, n_pairs=placebo.n_pairs)
            except (ValueError, OSError) as exc:
                event_row["error"] = str(exc)
                logger.warning("Evento %s ventana %d sin placebo: %s", name, window, exc)
            event_rows.append(event_row)

    reference = str(REFERENCE_WINDOW)
    if reference in graphs:
        metrics = compare_edge_sets(graphs, reference).set_index("factor")
        for row in rows:
            name = str(row["vol_window"])
            if name in metrics.index:
                row.update(metrics.loc[name, _COMPARE_METRICS].to_dict())
    else:
        for row in rows:
            row["error"] = row["error"] or f"ventana de referencia {reference} sin grafo"
    return rows, event_rows


def _typed(rows: list[dict[str, object]], columns: list[str]) -> pd.DataFrame:
    """Tabla con las columnas fijas: conteos como Int64 (con NA) y metricas como float."""
    out = pd.DataFrame(rows, columns=columns)
    for column in columns:
        if column in ("vol_window", "n_pairs", "n_edges", "n_rows"):
            out[column] = out[column].astype("Int64")
        elif column not in ("fold", "event", "error"):
            out[column] = out[column].astype("float64")
    return out


def _criterion(
    folds: pd.DataFrame, window: int, column: str, labels: Sequence[str]
) -> tuple[pd.Series | None, str]:
    """Valor de `column` por fold con esa ventana, o `None` y el motivo si falta alguno."""
    part = folds[folds["vol_window"] == window].set_index("fold")
    if not labels:
        return None, "sin folds"
    if part.index.has_duplicates:
        return None, f"ventana {window}: folds repetidos"
    missing = [label for label in labels if label not in part.index]
    if missing:
        return None, f"ventana {window}: faltan los folds {', '.join(missing)}"
    part = part.loc[list(labels)]
    errors = part.index[part["error"] != ""]
    if len(errors):
        return None, f"ventana {window}: folds con error {', '.join(errors)}"
    values = part[column].astype("float64")
    empty = values.index[~np.isfinite(values)]
    if len(empty):
        return None, f"ventana {window}: sin {column} en {', '.join(empty)}"
    return values, ""


def decide_scaling(
    folds: pd.DataFrame,
    *,
    candidate: int = 15,
    max_placebo: float = 0.10,
    max_gain: float = 0.03,
    min_jaccard: float = 0.5,
    min_sign: float = 0.9,
    nominal: float = 0.05,
    required: Sequence[str] = CALIBRATION_TESTS,
) -> pd.DataFrame:
    """Regla fijada antes de ver los datos: una fila por criterio.

    Se evalua sobre los folds de `required` (el resto se ignora); si falta alguno o tiene error
    o NaN, el criterio no se cumple.
    """
    labels = list(dict.fromkeys(required))
    folds = folds[folds["fold"].isin(labels)]
    ref_placebo, ref_why = _criterion(folds, REFERENCE_WINDOW, "placebo", labels)
    cand_placebo, cand_why = _criterion(folds, candidate, "placebo", labels)
    jaccard, jaccard_why = _criterion(folds, candidate, "jaccard", labels)
    sign, sign_why = _criterion(folds, candidate, "sign_agreement", labels)
    gain = None
    if ref_placebo is not None and cand_placebo is not None:
        gain = (ref_placebo - nominal).abs() - (cand_placebo - nominal).abs()

    # (criterio, valores por fold, motivo si faltan, resumen, limite, si es un maximo).
    rules = (
        ("placebo", ref_placebo, ref_why, "max", max_placebo, True),
        ("gain", gain, ref_why or cand_why, "max", max_gain, True),
        # Medianas en jaccard y signo, como en D-56, de donde salen los limites.
        ("jaccard", jaccard, jaccard_why, "median", min_jaccard, False),
        ("sign", sign, sign_why, "median", min_sign, False),
    )
    rows: list[dict[str, object]] = []
    for name, values, why, how, limit, is_ceiling in rules:
        if values is None:
            value, passed, detail = np.nan, False, why
        else:
            value = float(values.agg(how))
            passed = value <= limit if is_ceiling else value >= limit
            detail = ";".join(f"{fold}:{v:.6g}" for fold, v in values.items())
        rows.append(
            {"criterion": name, "value": value, "limit": limit, "passed": passed, "detail": detail}
        )
    return pd.DataFrame(rows, columns=DECISION_COLUMNS)


def scaling_verdict(decision: pd.DataFrame) -> bool:
    """Veredicto global: `True` solo si hay criterios y todos se cumplen."""
    return bool(len(decision) and decision["passed"].all())


def study_scaling(
    tests: Sequence[str] = CALIBRATION_TESTS,
    *,
    windows: Sequence[int] = WINDOWS,
    factor: str = "mean",
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    engine: str = "direct",
    jobs: int = 1,
    universe: pd.DataFrame | None = None,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> ScalingResult:
    """Placebo y grafo de cada fold de 2022 con cada ventana de escalado, y la decision.

    Un fold o una ventana que falla deja su fila con `error`; con `jobs > 1` cada fold va en un
    proceso.
    """
    names = list(dict.fromkeys(windows))
    if len(names) < 2 or REFERENCE_WINDOW not in names:
        raise ValueError(
            f"windows necesita >= 2 ventanas y la referencia {REFERENCE_WINDOW}: {list(windows)}"
        )
    if any(min_periods_for(w) < 2 for w in names):
        raise ValueError(f"las ventanas deben ser >= 3: {names}")
    if factor not in SENSITIVITY_MAKERS:
        raise ValueError(f"factor {factor!r} no esta entre {list(SENSITIVITY_MAKERS)}")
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
    top_lag = max(max_lag, *PLACEBO_LAGS)
    if min_shift_rows <= top_lag:
        raise ValueError(f"min_shift_rows ({min_shift_rows}) debe ser > {top_lag}")
    if jobs < 1:
        raise ValueError(f"jobs debe ser >= 1: {jobs}")
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    if not starts:
        raise ValueError("hace falta al menos un trimestre")
    # Sin fuga: elegir la ventana con un fold de evaluacion seria mirar el examen.
    late = [f"{s:%Y-%m-%d}" for s in starts if s >= SELECTION_LIMIT]
    if late:
        raise ValueError(f"solo trimestres anteriores a {SELECTION_LIMIT:%Y-%m-%d}: {late}")
    frame = load_universe() if universe is None else universe
    edge_params: dict[str, object] = {
        "alpha": alpha,
        "fdr_method": fdr_method,
        "max_lag": max_lag,
        "n_shifts": n_shifts,
        "min_obs": min_obs,
        "min_shift_rows": min_shift_rows,
        "engine": engine,
    }
    placebo_params: dict[str, object] = {
        "n_shifts": n_shifts,
        "min_obs": min_obs,
        "min_shift_rows": min_shift_rows,
        "engine": engine,
    }
    labels: list[str] = []
    events: dict[str, list[str]] = {}
    failed: dict[str, str] = {}

    def tasks() -> Iterator[tuple[str, tuple[object, ...]]]:
        for test_start in starts:
            label = f"{test_start:%Y-%m-%d}"  # misma etiqueta que construye `load_fold`
            labels.append(label)
            try:
                _, start, end = fold_windows(
                    test_start, train_months=train_months, test_months=test_months
                )
                events[label] = _events_in(start, end)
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
            except (ValueError, OSError) as exc:
                failed[label] = str(exc)
                logger.warning("Fold %s sin datos: %s", label, exc)
                continue
            yield label, (fold, factor, names, events[label], edge_params, placebo_params)
            del fold  # no retener los retornos mientras se espera hueco

    outputs = run_bounded(_fold_task, tasks(), jobs)
    fold_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    for label in labels:
        rows, measured = outputs.get(label) or _failed_rows(
            label, events.get(label, []), names, failed.get(label, "")
        )
        fold_rows.extend(rows)
        event_rows.extend(measured)
    folds = _typed(fold_rows, FOLD_COLUMNS)
    return ScalingResult(folds, _typed(event_rows, EVENT_COLUMNS), decide_scaling(folds))


def write_scaling_tables(result: ScalingResult, *, out_dir: str | Path = TABLES_DIR) -> list[Path]:
    """Escribe `scaling_{folds,events,decision}.csv` y devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    tables = (("folds", result.folds), ("events", result.events), ("decision", result.decision))
    for name, table in tables:
        path = directory / f"scaling_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas del escalado: %s", ", ".join(map(str, paths)))
    return paths
