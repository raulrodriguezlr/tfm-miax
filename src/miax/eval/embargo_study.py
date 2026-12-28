"""Hace falta embargo ademas de la purga (MIAX-133): autocorrelacion de la respuesta y huecos.

La parte A describe cuanto se parece la respuesta a la de horas despues, solo con train. La parte
B mide en 2022 si ajustar mas cerca del test ayuda. La regla de decision esta fijada antes de ver
los datos.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR
from miax.eval.prune_study import CALIBRATION_TESTS
from miax.features.panel_store import PANEL_DIR
from miax.ingest.klines import interval_ms
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.models.dataset import FoldDataset, load_fold_dataset
from miax.utils.folds import DEFAULT_PURGE, WALK_FORWARD_TESTS
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.utils.parallel import run_bounded

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"

DEFAULT_HORIZONS: tuple[str, ...] = ("5m", "15m", "1h")
# Retardos fijos que siguen al primero (`purga + H`).
_LATER_LAGS = tuple(pd.Timedelta(hours=hours) for hours in (2, 6, 12, 24, 48, 72, 168, 336))
# La purga actual (1 h) y los huecos de contraste.
DEFAULT_GAPS = (DEFAULT_PURGE, *(pd.Timedelta(days=days) for days in (1, 7, 14)))
# Hueco que la regla compara con la purga.
_LONG_GAP = pd.Timedelta(days=7)
# Ventana de ajuste -> longitud; `None` es todo el train que deja el hueco.
# Limite conocido: la de 12 meses apenas cambia al quitar 7 dias, asi que la que puede detectar algo
# es la de 30 dias; y el factor se ajusta con todo el train aunque haya hueco.
FIT_WINDOWS: dict[str, pd.Timedelta | None] = {"12m": None, "30d": pd.Timedelta(days=30)}
SPANS = ("first_day", "first_week", "rest")

ACF_COLUMNS = [
    "fold",
    "horizon",
    "lag_minutes",
    "n_coins",
    "direction_abs_median",
    "direction_abs_p90",
    "size_median",
]
GAP_COLUMNS = [
    "fold",
    "horizon",
    "window",
    "gap_hours",
    "span",
    "ic",
    "n_hours",
    "n_coins",
]
DECISION_COLUMNS = [
    "criterion",
    "horizon",
    "window",
    "n_folds",
    "n_folds_over",
    "median_value",
    "median_rest",
    "threshold",
    "fold_values",
    "met",
]


class EmbargoResult(NamedTuple):
    """Autocorrelaciones, notas por hueco y decision de la regla."""

    acf: pd.DataFrame
    gaps: pd.DataFrame
    decision: pd.DataFrame


def _step(horizon: str) -> pd.Timedelta:
    """Duracion de un horizonte ya validado."""
    return pd.Timedelta(milliseconds=interval_ms(horizon))


def default_lags(horizon: str, purge: pd.Timedelta = DEFAULT_PURGE) -> list[pd.Timedelta]:
    """Retardos de la parte A: `purga + H` y los fijos que sean mayores."""
    # La distancia mas corta entre una muestra de train (t + purga < corte) y una de test.
    first = purge + _step(horizon)
    return [first, *(lag for lag in _LATER_LAGS if lag > first)]


def _column_correlation(a: np.ndarray, b: np.ndarray, min_obs: int) -> np.ndarray:
    """Pearson por columna sobre las filas finitas en `a` y `b`; `NaN` si hay pocas o es fija."""
    valid = np.isfinite(a) & np.isfinite(b)
    count = valid.sum(axis=0)
    centered = []
    usable = count >= min_obs
    for values in (a, b):
        filled = np.where(valid, values, 0.0)
        mean = np.divide(filled.sum(axis=0), count, out=np.zeros(len(count)), where=count > 0)
        centered.append(np.where(valid, values - mean, 0.0))
        low = np.min(values, axis=0, where=valid, initial=np.inf)
        high = np.max(values, axis=0, where=valid, initial=-np.inf)
        usable &= high > low
    da, db = centered
    norm = np.sqrt((da**2).sum(axis=0) * (db**2).sum(axis=0))
    out = np.full(len(count), np.nan)
    return np.divide((da * db).sum(axis=0), norm, out=out, where=usable & (norm > 0))


def answer_autocorrelation(
    dataset: FoldDataset, lags: Sequence[pd.Timedelta], *, min_obs: int = 1000
) -> pd.DataFrame:
    """Autocorrelacion de `y` y de `|y|` del train en cada retardo, resumida entre monedas."""
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    step = _step(dataset.horizon)
    if any(lag <= pd.Timedelta(0) or lag % step != pd.Timedelta(0) for lag in lags):
        raise ValueError(f"los retardos deben ser multiplos positivos de {dataset.horizon}")
    # Sin fuga: solo filas de decision del train; los dos extremos de cada par son de train. La
    # mascara es un tramo contiguo, asi que desplazar filas es desplazar tiempo.
    y = dataset.y[dataset.decision_mask("train")]
    size = np.abs(y)
    rows: list[dict[str, object]] = []
    for lag in lags:
        shift = int(lag / step)
        direction = np.abs(_column_correlation(y[:-shift], y[shift:], min_obs))
        magnitude = _column_correlation(size[:-shift], size[shift:], min_obs)
        direction = direction[np.isfinite(direction)]
        magnitude = magnitude[np.isfinite(magnitude)]
        rows.append(
            {
                "fold": dataset.fold,
                "horizon": dataset.horizon,
                "lag_minutes": lag / pd.Timedelta(minutes=1),
                "n_coins": len(direction),
                "direction_abs_median": np.median(direction) if direction.size else np.nan,
                "direction_abs_p90": np.percentile(direction, 90) if direction.size else np.nan,
                "size_median": np.median(magnitude) if magnitude.size else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=ACF_COLUMNS)


def _fit_predict(
    dataset: FoldDataset, fit: np.ndarray, test: np.ndarray, eligible: np.ndarray | None = None
) -> np.ndarray:
    """Minimos cuadrados con pendientes comunes y un termino por moneda; prediccion del test.

    Las monedas fuera de `eligible` o sin muestras de ajuste no ajustan y quedan en `NaN`.
    """
    x = dataset.x[fit].astype("float64")
    y = dataset.y[fit]
    used = np.isfinite(y)
    if eligible is not None:
        used &= eligible
    count = used.sum(axis=0)
    coins = np.flatnonzero(count)
    n_coins, n_features = len(dataset.symbols), x.shape[2]
    out = np.full((len(test), n_coins), np.nan)
    if not coins.size:
        return out
    # Sin fuga: media y desviacion salen solo de las muestras de ajuste, anteriores al test.
    samples = x[used]
    present = np.isfinite(samples)
    total = present.sum(axis=0)
    mean = np.divide(
        np.where(present, samples, 0.0).sum(axis=0),
        total,
        out=np.zeros(n_features),
        where=total > 0,
    )
    spread = np.where(present, (samples - mean) ** 2, 0.0).sum(axis=0)
    std = np.sqrt(np.divide(spread, total, out=np.zeros(n_features), where=total > 0))
    std[std == 0] = 1.0
    del samples, present

    # Restar la media de cada moneda equivale a ajustar su termino independiente.
    designs, answers = [], []
    means_x = np.zeros((n_coins, n_features))
    means_y = np.zeros(n_coins)
    for i in coins:
        z = np.nan_to_num((x[used[:, i], i] - mean) / std, nan=0.0)
        target = y[used[:, i], i]
        means_x[i], means_y[i] = z.mean(axis=0), target.mean()
        designs.append(z - means_x[i])
        answers.append(target - means_y[i])
    beta = np.linalg.lstsq(np.vstack(designs), np.concatenate(answers), rcond=None)[0]
    intercept = means_y - means_x @ beta

    z_test = np.nan_to_num((dataset.x[test].astype("float64") - mean) / std, nan=0.0)
    out[:, coins] = z_test[:, coins] @ beta + intercept[coins]
    return out


def _hourly_ic(pred: np.ndarray, target: np.ndarray, min_coins: int) -> np.ndarray:
    """Spearman entre monedas de cada fila; `NaN` con pocas monedas o una serie constante."""
    valid = np.isfinite(pred) & np.isfinite(target)
    count = valid.sum(axis=1)
    centered = []
    for values in (pred, target):
        ranks = pd.DataFrame(np.where(valid, values, np.nan)).rank(axis=1).to_numpy()
        # El rango medio de `count` valores es (count + 1) / 2, tambien con empates.
        centered.append(np.where(valid, ranks - (count[:, None] + 1) / 2, 0.0))
    a, b = centered
    norm = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    out = np.full(len(count), np.nan)
    return np.divide((a * b).sum(axis=1), norm, out=out, where=(count >= min_coins) & (norm > 0))


def _check_gap_test(test_start: pd.Timestamp) -> None:
    """`ValueError` si el trimestre no es uno de calibracion (2022)."""
    # Sin fuga: decidir con un trimestre del walk-forward o de la reserva seria mirar el examen.
    label = f"{test_start:%Y-%m-%d}"
    if label not in CALIBRATION_TESTS:
        raise ValueError(
            f"los huecos solo se miden en los trimestres de calibracion "
            f"{CALIBRATION_TESTS}: {label}"
        )


def gap_scores(
    dataset: FoldDataset,
    gaps: Sequence[pd.Timedelta] = DEFAULT_GAPS,
    windows: Sequence[str] = tuple(FIT_WINDOWS),
    *,
    min_coins: int = 5,
    min_fit_share: float = 0.5,
) -> pd.DataFrame:
    """IC del modelo lineal en el test para cada ventana de ajuste y cada hueco antes del corte."""
    _check_gap_test(dataset.test_start)
    if not 0 < min_fit_share <= 1:
        raise ValueError(f"min_fit_share debe estar en (0, 1]: {min_fit_share}")
    unknown = [name for name in windows if name not in FIT_WINDOWS]
    if unknown:
        raise ValueError(f"windows debe ser un subconjunto de {list(FIT_WINDOWS)}: {unknown}")
    test_mask = dataset.decision_mask("test")
    test = np.flatnonzero(test_mask)
    since = dataset.times[test_mask] - dataset.test_start
    spans = {
        "first_day": np.asarray(since < pd.Timedelta(days=1)),
        "first_week": np.asarray(since < pd.Timedelta(days=7)),
        "rest": np.asarray(since >= pd.Timedelta(days=7)),
    }
    target = dataset.y[test]
    fits: dict[tuple[pd.Timedelta, str], np.ndarray] = {}
    eligible = {window: np.ones(len(dataset.symbols), dtype=bool) for window in windows}
    for gap in gaps:
        # Sin fuga: la regla de purga del dataset con el hueco como franja; una muestra de ajuste
        # entra solo si t + max(H, hueco) < test_start.
        allowed = np.flatnonzero(replace(dataset, purge=gap).decision_mask("train"))
        for window in windows:
            length = FIT_WINDOWS[window]
            # Sin fuga: las ultimas filas de las que ya deja el hueco, todas anteriores al corte.
            fit = allowed if length is None else allowed[-int(length / _step(dataset.horizon)) :]
            fits[gap, window] = fit
            # Sin fuga: el filtro mira solo las muestras de ajuste, anteriores al corte.
            finite = np.isfinite(dataset.y[fit]).sum(axis=0)
            eligible[window] &= (finite > 0) & (finite >= min_fit_share * len(fit))
    for window, coins in eligible.items():
        if coins.sum() < min_coins:
            logger.warning(
                "Fold %s a %s, ventana %s: solo %d monedas con ajuste suficiente; IC sin medir",
                dataset.fold,
                dataset.horizon,
                window,
                coins.sum(),
            )
    rows: list[dict[str, object]] = []
    for gap in gaps:
        for window in windows:
            pred = _fit_predict(dataset, fits[gap, window], test, eligible[window])
            ic = _hourly_ic(pred, target, min_coins)
            for span in SPANS:
                values = ic[spans[span]]
                values = values[np.isfinite(values)]
                rows.append(
                    {
                        "fold": dataset.fold,
                        "horizon": dataset.horizon,
                        "window": window,
                        "gap_hours": gap / pd.Timedelta(hours=1),
                        "span": span,
                        "ic": values.mean() if values.size else np.nan,
                        "n_hours": values.size,
                        "n_coins": int(eligible[window].sum()),
                    }
                )
    return pd.DataFrame(rows, columns=GAP_COLUMNS)


def _fold_values(values: pd.Series) -> str:
    """`fold:valor` de cada trimestre, para dejar en la tabla lo que se uso."""
    return ";".join(f"{fold}:{value:.6g}" for fold, value in values.items())


def _direction_row(
    acf: pd.DataFrame, horizon: str, tests: Sequence[str], max_acf: float, min_folds: int
) -> dict[str, object]:
    """Criterio 1 de un horizonte: folds cuyo maximo `|acf|` mediano supera `max_acf`."""
    part = acf[acf["horizon"] == horizon]
    values = part["direction_abs_median"].astype("float64")
    by_fold = values.groupby(part["fold"])
    worst = by_fold.max().reindex(list(tests))
    complete = by_fold.apply(lambda v: bool(v.notna().all())).reindex(list(tests), fill_value=False)
    over = int((worst > max_acf).sum())
    # Con `min_folds` ya por encima, lo que falte no puede quitar el criterio.
    if over >= min_folds:
        met: object = True
    elif not complete.all():
        met = pd.NA
    else:
        met = False
    return {
        "criterion": "direction",
        "horizon": horizon,
        "window": "",
        "n_folds": int(complete.sum()),
        "n_folds_over": over,
        "median_value": worst.median(),
        "median_rest": np.nan,
        "threshold": max_acf,
        "fold_values": _fold_values(worst.dropna()),
        "met": met,
    }


def _proximity_row(
    gaps: pd.DataFrame,
    horizon: str,
    window: str,
    tests: Sequence[str],
    short_gap: pd.Timedelta,
    long_gap: pd.Timedelta,
    max_ic_loss: float,
    min_folds: int,
) -> dict[str, object]:
    """Criterio 2 de un horizonte y ventana: IC que se pierde al pasar al hueco largo."""
    part = gaps[(gaps["horizon"] == horizon) & (gaps["window"] == window)]

    def ic(gap: pd.Timedelta, span: str) -> pd.Series:
        rows = part[(part["gap_hours"] == gap / pd.Timedelta(hours=1)) & (part["span"] == span)]
        return rows.set_index("fold")["ic"].astype("float64").reindex(list(tests))

    first = ic(short_gap, "first_week") - ic(long_gap, "first_week")
    rest = ic(short_gap, "rest") - ic(long_gap, "rest")
    complete = first.notna() & rest.notna()
    over = int((first > 0).sum())
    if not complete.all():
        met: object = pd.NA
    else:
        met = bool(
            first.median() > max_ic_loss and over >= min_folds and first.median() > rest.median()
        )
    return {
        "criterion": "proximity",
        "horizon": horizon,
        "window": window,
        "n_folds": int(complete.sum()),
        "n_folds_over": over,
        "median_value": first.median(),
        "median_rest": rest.median(),
        "threshold": max_ic_loss,
        "fold_values": _fold_values(first.dropna()),
        "met": met,
    }


def decide_embargo(
    acf: pd.DataFrame,
    gaps: pd.DataFrame,
    *,
    horizons: Sequence[str] = DEFAULT_HORIZONS,
    windows: Sequence[str] = tuple(FIT_WINDOWS),
    tests: Sequence[str] = CALIBRATION_TESTS,
    max_acf: float = 0.05,
    max_ic_loss: float = 0.01,
    min_folds: int = 3,
    short_gap: pd.Timedelta = DEFAULT_PURGE,
    long_gap: pd.Timedelta = _LONG_GAP,
) -> pd.DataFrame:
    """Regla fijada antes de ver los datos: una fila por criterio, horizonte y ventana.

    Solo mira `tests` (2022); con datos incompletos `met` es `<NA>`, salvo que ya se cumpla.
    """
    rows = [_direction_row(acf, horizon, tests, max_acf, min_folds) for horizon in horizons]
    rows += [
        _proximity_row(gaps, horizon, window, tests, short_gap, long_gap, max_ic_loss, min_folds)
        for horizon in horizons
        for window in windows
    ]
    out = pd.DataFrame(rows, columns=DECISION_COLUMNS)
    out["met"] = out["met"].astype("boolean")
    return out


def embargo_verdict(decision: pd.DataFrame) -> bool | None:
    """Veredicto global: `True` si algun criterio se cumple y `None` si queda sin decidir."""
    met = decision["met"].astype("boolean")
    if met.fillna(False).any():
        return True
    return None if met.empty or met.isna().any() else False


def _failed_tables(
    label: str,
    horizon: str,
    lags: Sequence[pd.Timedelta],
    with_gaps: bool,
    error: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Las filas de un fold que fallo: valores `NaN` y el mensaje en `error`."""
    acf = pd.DataFrame(
        [
            {"fold": label, "horizon": horizon, "lag_minutes": lag / pd.Timedelta(minutes=1)}
            for lag in lags
        ],
        columns=ACF_COLUMNS,
    )
    gaps = pd.DataFrame(
        [
            {
                "fold": label,
                "horizon": horizon,
                "window": window,
                "gap_hours": gap / pd.Timedelta(hours=1),
                "span": span,
            }
            for gap in DEFAULT_GAPS
            for window in FIT_WINDOWS
            for span in SPANS
            if with_gaps
        ],
        columns=GAP_COLUMNS,
    )
    return acf.assign(error=error), gaps.assign(error=error)


def _fold_task(
    test_start: pd.Timestamp,
    horizon: str,
    with_gaps: bool,
    min_obs: int,
    load_options: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga un fold y calcula A y, si toca, B; es funcion de modulo para otro proceso."""
    label = f"{test_start:%Y-%m-%d}"
    lags = default_lags(horizon)
    try:
        dataset = load_fold_dataset(test_start, horizon, **load_options)  # type: ignore[arg-type]
        acf = answer_autocorrelation(dataset, lags, min_obs=min_obs)
        gaps = gap_scores(dataset) if with_gaps else pd.DataFrame(columns=GAP_COLUMNS)
    except (ValueError, OSError, RuntimeError, MemoryError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("Fold %s a %s sin estudio de embargo: %s", label, horizon, error)
        return _failed_tables(label, horizon, lags, with_gaps, error)
    logger.info("Fold %s a %s medido", label, horizon)
    return acf.assign(error=""), gaps.assign(error="")


def study_embargo(
    horizons: Sequence[str] = DEFAULT_HORIZONS,
    *,
    gap_tests: Sequence[str] = CALIBRATION_TESTS,
    acf_tests: Sequence[str] = WALK_FORWARD_TESTS,
    universe: pd.DataFrame | None = None,
    jobs: int = 1,
    min_obs: int = 1000,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> EmbargoResult:
    """Parte A en `gap_tests` y `acf_tests`, parte B solo en `gap_tests`, y la decision.

    Un fold que falla deja sus filas con `error`; cada fold ocupa 2-4 GB, de ahi `jobs=1`.
    """
    names = list(dict.fromkeys(horizons))
    if not names or any(name not in DEFAULT_HORIZONS for name in names):
        raise ValueError(
            f"horizons debe ser un subconjunto de {DEFAULT_HORIZONS}: {list(horizons)}"
        )
    if jobs < 1:
        raise ValueError(f"jobs debe ser >= 1: {jobs}")
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    with_gaps = {pd.Timestamp(text, tz="UTC") for text in gap_tests}
    for test_start in sorted(with_gaps):
        _check_gap_test(test_start)  # antes de cargar ningun dato
    starts = sorted(with_gaps | {pd.Timestamp(text, tz="UTC") for text in acf_tests})
    load_options: dict[str, object] = {
        "universe": load_universe() if universe is None else universe,
        "base_dir": base_dir,
        "cache_dir": cache_dir,
    }

    def tasks() -> Iterator[tuple[tuple[pd.Timestamp, str], tuple[object, ...]]]:
        # Horizonte por fuera: dos procesos a la vez no construyen el panel del mismo fold.
        for horizon in names:
            for start in starts:
                yield (start, horizon), (start, horizon, start in with_gaps, min_obs, load_options)

    outputs = run_bounded(_fold_task, tasks(), jobs)
    ordered = [outputs[(start, horizon)] for start in starts for horizon in names]
    acf = pd.concat([part[0] for part in ordered], ignore_index=True)
    measured = [part[1] for part in ordered if len(part[1])]
    gaps = (
        pd.concat(measured, ignore_index=True)
        if measured
        else pd.DataFrame(columns=[*GAP_COLUMNS, "error"])
    )
    return EmbargoResult(acf, gaps, decide_embargo(acf, gaps))


def write_embargo_tables(result: EmbargoResult, *, out_dir: str | Path = TABLES_DIR) -> list[Path]:
    """Escribe `embargo_{acf,gap,decision}.csv` y devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    tables = (("acf", result.acf), ("gap", result.gaps), ("decision", result.decision))
    for name, table in tables:
        path = directory / f"embargo_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas del embargo: %s", ", ".join(map(str, paths)))
    return paths
