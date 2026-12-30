"""Tarea de prediccion (MIAX-101): objetivo por horizonte y tabla larga de predicciones."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from miax.graph.contract import INTERVALS, is_safe_name
from miax.graph.fold_graph import INTERVAL_BY_METHOD
from miax.ingest.klines import interval_ms
from miax.utils.io import read_parquet, resolve_repo_path, write_parquet
from miax.utils.logging import get_logger

log = get_logger(__name__)

PREDICTIONS_DIR = "data/processed/predictions"
# Los horizontes de D-04, con la misma grafia que los intervalos del grafo.
HORIZONS: tuple[str, ...] = INTERVALS
# Se fijan antes de entrenar, para no elegir despues el que mejor salga.
PRIMARY_HORIZON = "5m"
ECONOMIC_HORIZONS: tuple[str, ...] = ("15m", "1h")
# (metodo, intervalo) del grafo que recibe el modelo de cada horizonte.
GRAPH_FOR_HORIZON: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        horizon: (method, INTERVAL_BY_METHOD[method])
        for horizon, method in (
            ("1m", "lead_lag"),
            ("5m", "pcmci"),
            ("15m", "pcmci"),
            ("1h", "pcmci"),
        )
    }
)
PREDICTION_COLUMNS: tuple[str, ...] = (
    "fold",
    "model",
    "seed",
    "horizon",
    "symbol",
    "decision_time",
    "y_pred",
    "y_true",
)
_TEXT_COLUMNS = ("fold", "model", "horizon", "symbol")
_VALUE_COLUMNS = ("y_pred", "y_true")
# Columnas que identifican una tanda: un fichero y una rejilla por cada combinacion.
_RUN_COLUMNS = ["fold", "model", "seed", "horizon"]
_FOLD_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")


def _step_ms(horizon: str) -> int:
    """Duracion del horizonte en ms; `ValueError` si no es uno de `HORIZONS`."""
    step = interval_ms(horizon) if horizon in HORIZONS else None
    if step is None:
        raise ValueError(f"horizon debe ser uno de {HORIZONS}, es {horizon!r}")
    return step


def _check_seed(seed: object) -> None:
    """`ValueError` si la semilla no es un entero no negativo (`bool` no cuenta)."""
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
        raise ValueError(f"seed debe ser un entero >= 0, es {seed!r}")


def _is_utc_index(index: pd.Index) -> bool:
    """Indica si es un `DatetimeIndex` en UTC."""
    return isinstance(index, pd.DatetimeIndex) and str(index.tz) == "UTC"


def forward_target(residuals: pd.DataFrame, horizon: str) -> pd.DataFrame:
    """Objetivo `y(t) = residuals(t + H)` sobre una rejilla UTC contigua de paso H.

    Quita la ultima fila, que no tiene respuesta.
    """
    step = pd.Timedelta(milliseconds=_step_ms(horizon))
    index = residuals.index
    if not _is_utc_index(index):
        raise ValueError("residuals debe tener un DatetimeIndex en UTC")
    if len(index) < 2:
        raise ValueError(f"residuals necesita al menos 2 filas, tiene {len(index)}")
    if not (index[1:] - index[:-1] == step).all():
        raise ValueError(f"residuals debe ser una rejilla contigua de paso {horizon}")
    if index[0].floor(step) != index[0]:
        raise ValueError(f"las horas de residuals deben ser multiplos de {horizon}")
    # Unico desplazamiento hacia delante del proyecto. No es fuga: es la respuesta a predecir
    # (retorno en (t, t + H]), nunca una entrada del modelo.
    return residuals.astype("float64").shift(-1).iloc[:-1]


def build_predictions(
    pred: pd.DataFrame,
    target: pd.DataFrame,
    *,
    fold: str,
    model: str,
    horizon: str,
    seed: int = 0,
    test_months: int = 3,
) -> pd.DataFrame:
    """Pasa dos tablas anchas (hora x moneda) a la tabla larga de predicciones, ya validada."""
    if not pred.index.equals(target.index) or not pred.columns.equals(target.columns):
        raise ValueError("pred y target deben tener las mismas filas y columnas, en el mismo orden")
    _check_seed(seed)
    bad = [name for name in target.columns if not isinstance(name, str)]
    if bad:
        raise ValueError(f"las columnas (monedas) deben ser str, hay {bad[:5]}")
    if not _is_utc_index(target.index):
        raise ValueError("pred y target deben tener un DatetimeIndex en UTC")
    times = target.index.as_unit("ms")
    if not (times == target.index).all():
        raise ValueError("las horas no pueden tener precision menor que el milisegundo")
    n_times, n_symbols = target.shape
    rows = n_times * n_symbols
    repeated = np.zeros(rows, dtype="int64")

    def constant(value: str) -> pd.Index:
        return pd.Index([value], dtype="str").take(repeated)

    table = pd.DataFrame(
        {
            "fold": constant(fold),
            "model": constant(model),
            "seed": np.full(rows, seed, dtype="int64"),
            "horizon": constant(horizon),
            "symbol": pd.Index(target.columns, dtype="str").take(
                np.tile(np.arange(n_symbols), n_times)
            ),
            "decision_time": times.repeat(n_symbols),
            # ravel por filas: mismo orden que (hora repetida, moneda en bucle).
            "y_pred": pred.to_numpy(dtype="float64").ravel(),
            "y_true": target.to_numpy(dtype="float64").ravel(),
        }
    )
    validate_predictions(table, test_months=test_months)
    return table


def _raise_invalid(problems: list[str]) -> None:
    """Lanza el `ValueError` de la tabla de predicciones con todos los fallos juntos."""
    if problems:
        raise ValueError("la tabla de predicciones no es valida:\n- " + "\n- ".join(problems))


def _column_problems(table: pd.DataFrame) -> tuple[list[str], set[str]]:
    """Fallos de tipo y de nulos por columna, y las columnas que se pueden seguir revisando."""
    problems: list[str] = []
    usable: set[str] = set()
    for name in PREDICTION_COLUMNS:
        dtype = table[name].dtype
        if name in _TEXT_COLUMNS:
            expected, ok = "texto (str)", isinstance(dtype, pd.StringDtype)
        elif name == "seed":
            expected, ok = "int64", dtype == np.dtype("int64")
        elif name in _VALUE_COLUMNS:
            expected, ok = "float64", dtype == np.dtype("float64")
        else:
            expected = "datetime64[ms, UTC]"
            ok = (
                isinstance(dtype, pd.DatetimeTZDtype)
                and dtype.unit == "ms"
                and str(dtype.tz) == "UTC"
            )
        if not ok:
            problems.append(f"{name}: dtype {dtype}, debe ser {expected}")
            continue
        if name not in _VALUE_COLUMNS and table[name].isna().any():
            problems.append(f"{name}: tiene nulos")
            continue
        usable.add(name)
    return problems, usable


def _quarter_start(fold: str) -> pd.Timestamp | None:
    """Inicio del trimestre de prueba en UTC, o `None` si `fold` no lo es."""
    if _FOLD_PATTERN.fullmatch(fold) is None:
        return None
    try:
        start = pd.Timestamp(fold, tz="UTC")
    except ValueError:
        return None
    return start if start.is_quarter_start else None


def decision_grid(fold: str, horizon: str, *, test_months: int = 3) -> pd.DatetimeIndex:
    """Horas de decision de un fold: `[test_start, test_end - H)` a paso H."""
    step = pd.Timedelta(milliseconds=_step_ms(horizon))
    start = _quarter_start(fold)
    if start is None:
        raise ValueError(f"fold debe ser el inicio de un trimestre AAAA-MM-DD, es {fold!r}")
    end = start + pd.DateOffset(months=test_months)
    # Antifuga: en t < test_end - H la respuesta (t, t + H] no llega a la fila de test_end.
    return pd.date_range(start, end - step, freq=step, inclusive="left").as_unit("ms")


def _family_problems(
    table: pd.DataFrame, group: np.ndarray, symbol: np.ndarray, time: np.ndarray
) -> list[str]:
    """Fallos de monedas o de `y_true` distintos entre tandas del mismo (fold, horizon)."""
    fold, _ = pd.factorize(table["fold"])
    horizon, horizons = pd.factorize(table["horizon"])
    family = pd.factorize(fold * len(horizons) + horizon)[0]
    group_family = np.empty(int(group.max()) + 1, dtype="int64")
    group_family[group] = family
    shared = np.bincount(group_family) > 1
    if not shared.any():
        return []
    rows = np.flatnonzero(shared[family])
    group, symbol, time, family = group[rows], symbol[rows], time[rows], family[rows]
    problems = []
    n_symbols = int(symbol.max()) + 1
    in_group = pd.unique(group * n_symbols + symbol) // n_symbols
    in_family = pd.unique(family * n_symbols + symbol) // n_symbols
    per_group = np.bincount(in_group, minlength=len(group_family))
    per_family = np.bincount(in_family, minlength=len(shared))
    used = per_group > 0
    different = int((per_group[used] != per_family[group_family[used]]).sum())
    if different:
        problems.append(f"monedas distintas entre tandas del mismo (fold, horizon): {different}")
    key = pd.factorize((family * n_symbols + symbol) * (int(time.max()) + 1) + time)[0]
    values = table["y_true"].to_numpy()[rows]
    reference = np.empty(int(key.max()) + 1)
    reference[key] = values
    reference = reference[key]
    changed = int(((values != reference) & ~(np.isnan(values) & np.isnan(reference))).sum())
    if changed:
        problems.append(f"y_true distinto entre tandas del mismo (fold, horizon): {changed} filas")
    return problems


def _grid_problems(
    table: pd.DataFrame, hours: np.ndarray | None, *, compare_values: bool
) -> list[str]:
    """Fallos de clave repetida, rejilla por tanda y coherencia entre tandas.

    `hours` es, por fila, el numero de horas de decision de su (fold, horizon).
    """
    # Todo con codigos enteros: con millones de filas no se puede agrupar fila a fila.
    group = np.zeros(len(table), dtype="int64")
    for name in _RUN_COLUMNS:
        codes, uniques = pd.factorize(table[name])
        group = pd.factorize(group * len(uniques) + codes)[0]
    symbol, symbols = pd.factorize(table["symbol"])
    time, times = pd.factorize(table["decision_time"])
    n_groups = int(group.max()) + 1
    pair = group * len(symbols) + symbol
    pair_code, pairs = pd.factorize(pair)
    key = pd.Series(pair_code * len(times) + time)
    repeated = int(key.duplicated().sum())
    if repeated:
        return [f"clave repetida en {repeated} filas (fold, model, seed, horizon, symbol, hora)"]
    group_time = pd.unique(group * len(times) + time)
    n_symbols = np.bincount(pairs // len(symbols), minlength=n_groups)
    n_times = np.bincount(group_time // len(times), minlength=n_groups)
    holes = int((n_symbols * n_times != np.bincount(group, minlength=n_groups)).sum())
    if holes:
        return [f"rejilla incompleta en {holes} tandas: faltan filas (moneda, hora)"]
    if hours is not None:
        expected = np.empty(n_groups, dtype="int64")
        expected[group] = hours
        short = int((n_times != expected).sum())
        if short:
            return [f"rejilla incompleta en {short} tandas: no son todas las horas del test"]
    return _family_problems(table, group, symbol, time) if compare_values else []


def validate_predictions(table: pd.DataFrame, *, test_months: int = 3) -> None:
    """Comprueba la tabla larga de predicciones y lanza un `ValueError` con todos los fallos."""
    columns = list(table.columns)
    problems: list[str] = []
    missing = [name for name in PREDICTION_COLUMNS if name not in columns]
    extra = [name for name in columns if name not in PREDICTION_COLUMNS]
    if missing:
        problems.append(f"faltan las columnas {missing}")
    if extra:
        problems.append(f"sobran las columnas {extra}")
    if not missing and not extra and columns != list(PREDICTION_COLUMNS):
        problems.append(f"las columnas deben ser, en orden, {list(PREDICTION_COLUMNS)}")
    if table.empty:
        problems.append("la tabla esta vacia")
    if missing or table.empty or table.columns.has_duplicates:
        _raise_invalid(problems)

    type_problems, usable = _column_problems(table)
    problems += type_problems

    for name in _VALUE_COLUMNS:
        if name in usable:
            infinite = int(np.isinf(table[name].to_numpy()).sum())
            if infinite:
                problems.append(f"{name}: {infinite} valores infinitos")

    if "seed" in usable:
        negative = int((table["seed"] < 0).sum())
        if negative:
            problems.append(f"seed: {negative} valores negativos")

    if "symbol" in usable:
        blank = int((table["symbol"] == "").sum())
        if blank:
            problems.append(f"symbol: {blank} valores vacios")

    if "model" in usable:
        bad = [value for value in table["model"].unique() if not is_safe_name(value)]
        if bad:
            problems.append(f"model debe ser un texto [a-z0-9_]+, hay {bad[:5]}")

    steps = starts = ends = hours = None
    if "horizon" in usable:
        codes, uniques = pd.factorize(table["horizon"])
        bad = [value for value in uniques if value not in HORIZONS]
        if bad:
            problems.append(f"horizon debe ser uno de {HORIZONS}, hay {bad[:5]}")
        else:
            steps = np.array([_step_ms(value) for value in uniques], dtype="int64")[codes]
    if "fold" in usable:
        codes, uniques = pd.factorize(table["fold"])
        quarters = [_quarter_start(value) for value in uniques]
        bad = [value for value, start in zip(uniques, quarters, strict=True) if start is None]
        if bad:
            problems.append(f"fold debe ser el inicio de un trimestre AAAA-MM-DD, hay {bad[:5]}")
        else:
            offset = pd.DateOffset(months=test_months)
            starts = pd.DatetimeIndex(quarters).as_unit("ms").asi8[codes]
            ends = pd.DatetimeIndex([s + offset for s in quarters]).as_unit("ms").asi8[codes]

    if starts is not None and steps is not None:
        hours = (ends - starts) // steps - 1

    if "decision_time" in usable and steps is not None:
        stamps = table["decision_time"].array.asi8
        off_grid = int((stamps % steps != 0).sum())
        if off_grid:
            problems.append(f"decision_time: {off_grid} horas que no son multiplo del horizonte")
        if starts is not None:
            # Antifuga: se decide dentro del test y la respuesta (t, t + H] acaba antes de
            # test_end, cuya fila ya es del trimestre siguiente (D-19).
            early = int((stamps < starts).sum())
            late = int((stamps + steps >= ends).sum())
            if early:
                problems.append(f"decision_time: {early} horas anteriores al inicio del fold")
            if late:
                problems.append(f"decision_time: {late} horas con t + H fuera del fold")

    if usable.issuperset([*_RUN_COLUMNS, "symbol", "decision_time"]):
        problems += _grid_problems(table, hours, compare_values="y_true" in usable)

    _raise_invalid(problems)


def to_wide(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """Tabla ancha (hora x moneda) de `y_pred` o `y_true` para una sola tanda.

    Las horas salen ordenadas y las monedas en orden de aparicion.
    """
    if column not in _VALUE_COLUMNS:
        raise ValueError(f"column debe ser una de {_VALUE_COLUMNS}, es {column!r}")
    needed = [*_RUN_COLUMNS, "symbol", "decision_time", column]
    missing = [name for name in needed if name not in table.columns]
    if missing:
        raise ValueError(f"faltan las columnas {missing}")
    if table.empty:
        raise ValueError("la tabla esta vacia")
    mixed = [name for name in _RUN_COLUMNS if table[name].nunique(dropna=False) > 1]
    if mixed:
        raise ValueError(f"to_wide admite una sola tanda, hay varios valores en {mixed}")
    nulls = [name for name in ("symbol", "decision_time") if table[name].isna().any()]
    if nulls:
        raise ValueError(f"hay nulos en {nulls}")
    time, times = pd.factorize(table["decision_time"], sort=True)
    symbol, symbols = pd.factorize(table["symbol"])
    if pd.Series(time * len(symbols) + symbol).duplicated().any():
        raise ValueError("hay filas repetidas para la misma moneda y hora")
    values = np.full((len(times), len(symbols)), np.nan)
    values[time, symbol] = table[column].to_numpy(dtype="float64")
    return pd.DataFrame(
        values,
        index=pd.DatetimeIndex(times, name="decision_time"),
        columns=pd.Index(symbols, name="symbol"),
    )


def prediction_path(
    fold: str,
    model: str,
    horizon: str,
    seed: int = 0,
    *,
    cache_dir: str | Path = PREDICTIONS_DIR,
) -> Path:
    """Ruta de una tanda: `{cache_dir}/{model}/{horizon}/{fold}-s{seed}.parquet`."""
    if not is_safe_name(model):
        raise ValueError(f"model debe ser un texto [a-z0-9_]+, es {model!r}")
    _step_ms(horizon)
    _check_seed(seed)
    if _quarter_start(fold) is None:
        raise ValueError(f"fold debe ser el inicio de un trimestre AAAA-MM-DD, es {fold!r}")
    return resolve_repo_path(cache_dir) / model / horizon / f"{fold}-s{int(seed)}.parquet"


def save_predictions(
    table: pd.DataFrame, *, cache_dir: str | Path = PREDICTIONS_DIR, test_months: int = 3
) -> Path:
    """Valida y guarda en Parquet, con escritura atomica, la tabla de una sola tanda."""
    validate_predictions(table, test_months=test_months)
    mixed = [name for name in _RUN_COLUMNS if table[name].nunique() > 1]
    if mixed:
        raise ValueError(f"se guarda una tanda por fichero, hay varios valores en {mixed}")
    first = table.iloc[0]
    target = prediction_path(
        first["fold"], first["model"], first["horizon"], first["seed"], cache_dir=cache_dir
    )
    write_parquet(table.reset_index(drop=True), target)
    log.info("predicciones guardadas en %s: %d filas", target, len(table))
    return target


def load_predictions(path: str | Path, *, test_months: int = 3) -> pd.DataFrame:
    """Carga la tanda de un fichero y la valida; `ValueError` si no vale o no casa con la ruta."""
    target = resolve_repo_path(path)
    if not target.is_file():
        raise ValueError(f"{target} no existe")
    try:
        table = read_parquet(target)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{target} esta corrupto o no es un Parquet: {exc}") from exc
    validate_predictions(table, test_months=test_months)
    mixed = [name for name in _RUN_COLUMNS if table[name].nunique() > 1]
    if mixed:
        raise ValueError(f"{target} debe tener una sola tanda, hay varios valores en {mixed}")
    first = table.iloc[0]
    expected = prediction_path(first["fold"], first["model"], first["horizon"], first["seed"])
    if target.parts[-3:] != expected.parts[-3:]:
        where = "/".join(expected.parts[-3:])
        raise ValueError(f"{target} no casa con su contenido, deberia acabar en {where}")
    log.info("predicciones cargadas de %s: %d filas", target, len(table))
    return table
