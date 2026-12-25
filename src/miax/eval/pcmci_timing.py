"""Banco de tiempos de PCMCI por tamano de universo (MIAX-084).

La regla de viabilidad (12 folds en 8 h con 6 a la vez) se fijo antes de medir. Los casos que no
caben en `max_seconds` se estiman con una ley de potencias `coef * N**b * T**c` por grupo. Con
recorte (MIAX-083), los candidatos son la linea base con los mismos retardos `1..tau_max` que PCMCI.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from importlib import import_module
from numbers import Integral
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR, fold_windows, horizon_residuals, load_fold
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph.edges import build_edges
from miax.graph.fdr import fdr_table
from miax.graph.pcmci import PcmciResult, pcmci_edges, run_pcmci
from miax.graph.significance import lead_lag_pvalues
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.utils.parallel import run_bounded

logger = get_logger(__name__)


class HorizonConfig(NamedTuple):
    """Escalado por volatilidad (en barras) y barras por dia de un horizonte."""

    vol_window: int
    vol_min_periods: int
    rows_per_day: int


# 5 min segun D-72 y 1 min segun D-49.
HORIZON_CONFIGS = {"5m": HorizonConfig(12, 6, 288), "1m": HorizonConfig(60, 30, 1440)}


class Group(NamedTuple):
    """Casos que comparten ajuste: cambian solo el numero de monedas y de filas."""

    horizon: str
    tau_max: int
    restricted: bool


class PowerLaw(NamedTuple):
    """`segundos = coef * n_symbols**exp_symbols * n_rows**exp_rows`."""

    coef: float
    exp_symbols: float
    exp_rows: float


class PcmciTimingResult(NamedTuple):
    """Una fila por caso y una por grupo con su ajuste."""

    cases: pd.DataFrame
    groups: pd.DataFrame


class PcmciCaseError(ValueError):
    """`run_pcmci` no ha podido con un caso."""


CASE_COLUMNS = [
    "fold",
    "horizon",
    "tau_max",
    "restricted",
    "n_requested",
    "n_symbols",
    "n_rows",
    "row_share",
    "kind",
    "seconds",
    "seconds_baseline",
    "seconds_pcmci",
    "n_candidates",
    "n_pairs",
    "hours_all_folds",
    "fits",
    "note",
]
GROUP_COLUMNS = [
    "horizon",
    "tau_max",
    "restricted",
    "jobs",
    "n_measured",
    "n_estimated",
    "exp_symbols",
    "exp_rows",
    "holdout_ratio",
]
_NUMBER_FORMAT = "%.10g"
_NO_CANDIDATES_NOTE = "sin candidatos: PCMCI no se ejecuta y no entra en el ajuste"
_NO_FIT_NOTE = "sin ajuste: menos de 3 casos medidos o diseno sin rango 3"


def fit_power_law(
    n_symbols: Sequence[float], n_rows: Sequence[float], seconds: Sequence[float]
) -> PowerLaw:
    """Minimos cuadrados de `log(seconds) = a + b log(N) + c log(T)`; `coef` es `exp(a)`."""
    data = np.array([n_symbols, n_rows, seconds], dtype="float64")
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError("hacen falta al menos 3 puntos")
    if not (np.isfinite(data) & (data > 0)).all():
        raise ValueError("los valores deben ser finitos y positivos")
    logs = np.log(data)
    design = np.column_stack([np.ones(data.shape[1]), logs[0], logs[1]])
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("el diseno no tiene rango 3: faltan tamanos o filas distintas")
    a, b, c = np.linalg.lstsq(design, logs[2], rcond=None)[0]
    return PowerLaw(float(np.exp(a)), float(b), float(c))


def predict_seconds(law: PowerLaw, n_symbols: float, n_rows: float) -> float:
    """Segundos que predice el ajuste para `n_symbols` monedas y `n_rows` filas."""
    return float(law.coef * n_symbols**law.exp_symbols * n_rows**law.exp_rows)


def time_case(
    residuals: pd.DataFrame,
    *,
    tau_max: int,
    restricted: bool,
    vol_window: int,
    vol_min_periods: int,
    rows_per_day: int,
    alpha: float = 0.05,
    n_shifts: int = 199,
    seed: int = 64,
    min_obs: int = 1000,
    clock: Callable[[], float] = time.perf_counter,
    runner: Callable[..., PcmciResult] = run_pcmci,
) -> dict[str, object]:
    """Cronometra una ejecucion de PCMCI; con `restricted`, tambien la linea base previa.

    `PcmciCaseError` si `run_pcmci` lanza `ValueError`.
    """
    seconds_baseline = 0.0
    n_candidates: int | float = float("nan")
    candidates = None
    if restricted:
        start = clock()
        # Sin fuga: retardos >= 1 y nulo circular sobre los mismos residuos de train que PCMCI.
        table = lead_lag_pvalues(
            residuals,
            lags=list(range(1, tau_max + 1)),
            n_shifts=n_shifts,
            min_shift_rows=rows_per_day,
            seed=seed,
            min_obs=min_obs,
            vol_window=vol_window,
            vol_min_periods=vol_min_periods,
        )
        candidates = build_edges(fdr_table(table, alpha))
        seconds_baseline = clock() - start
        n_candidates = len(candidates)
    out: dict[str, object] = {
        "n_symbols": residuals.shape[1],
        "n_rows": len(residuals),
        "seconds_baseline": seconds_baseline,
        "seconds_pcmci": 0.0,
        "seconds": seconds_baseline,
        "n_candidates": n_candidates,
        "n_pairs": 0,
    }
    if candidates is not None and candidates.empty:
        return out
    start = clock()
    try:
        # Sin fuga: PCMCI usa retardos >= 1 dentro del train que recibe.
        result = runner(
            residuals,
            tau_max=tau_max,
            vol_window=vol_window,
            vol_min_periods=vol_min_periods,
            drop_unusable=True,
            candidates=candidates,
        )
    except ValueError as exc:
        raise PcmciCaseError(str(exc)) from exc
    seconds_pcmci = clock() - start
    out.update(
        n_symbols=len(result.symbols),
        seconds_pcmci=seconds_pcmci,
        seconds=seconds_baseline + seconds_pcmci,
        n_pairs=len(pcmci_edges(result, alpha=alpha, one_per_pair=True)),
    )
    return out


def _fit_cases(cases: Sequence[dict[str, object]]) -> PowerLaw | None:
    """Ajuste de los casos dados, o `None` si no dan para ajustar."""
    try:
        return fit_power_law(
            [c["n_symbols"] for c in cases],
            [c["n_rows"] for c in cases],
            [c["seconds"] for c in cases],
        )
    except ValueError:
        return None


def _usable(cases: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """Casos medidos en los que PCMCI se ejecuto, los unicos que entran en un ajuste."""
    return [c for c in cases if c["kind"] == "measured" and c["seconds_pcmci"] > 0]


def time_group(
    residuals: pd.DataFrame,
    group: Group,
    *,
    sizes: Sequence[int],
    row_shares: Sequence[float],
    max_seconds: float,
    alpha: float = 0.05,
    n_shifts: int = 199,
    seed: int = 64,
    min_obs: int = 1000,
    clock: Callable[[], float] = time.perf_counter,
    runner: Callable[..., PcmciResult] = run_pcmci,
) -> list[dict[str, object]]:
    """Mide o estima los casos de un grupo, de menor a mayor `N**2 * T`. `sizes` 0 = todas."""
    if group.horizon not in HORIZON_CONFIGS:
        raise ValueError(f"horizonte sin configuracion: {group.horizon!r}")
    config = HORIZON_CONFIGS[group.horizon]
    available = residuals.shape[1]
    n_values = dict.fromkeys(available if n == 0 else min(n, available) for n in sizes)
    plan = [(n, share, round(share * len(residuals))) for n in n_values for share in row_shares]
    plan = sorted(dict.fromkeys(plan), key=lambda case: (case[0] ** 2 * case[2], case[0]))

    cases: list[dict[str, object]] = []
    for n, share, rows in plan:
        case: dict[str, object] = {
            **group._asdict(),
            "n_requested": n,
            "n_symbols": n,
            "n_rows": rows,
            "row_share": share,
            "kind": "estimated",
            "seconds": float("nan"),
            "seconds_baseline": float("nan"),
            "seconds_pcmci": float("nan"),
            "n_candidates": float("nan"),
            "n_pairs": float("nan"),
            "note": "",
        }
        cases.append(case)
        measured = _usable(cases[:-1])
        law = _fit_cases(measured)
        expected = None
        if law is not None:
            expected = predict_seconds(law, n, rows)
        elif measured:
            # Cota prudente sin ajuste: cubica en monedas y lineal en filas.
            last = measured[-1]
            expected = last["seconds"] * (n / last["n_symbols"]) ** 3 * rows / last["n_rows"]
        if expected is not None and expected > max_seconds:
            continue
        # Sin fuga: ultimas filas contiguas del train y primeras n monedas del universo.
        block = residuals.iloc[len(residuals) - rows :, :n]
        try:
            case.update(
                time_case(
                    block,
                    tau_max=group.tau_max,
                    restricted=group.restricted,
                    vol_window=config.vol_window,
                    vol_min_periods=config.vol_min_periods,
                    rows_per_day=config.rows_per_day,
                    alpha=alpha,
                    n_shifts=n_shifts,
                    seed=seed,
                    min_obs=min_obs,
                    clock=clock,
                    runner=runner,
                ),
                kind="measured",
            )
        except PcmciCaseError as exc:
            logger.warning("Caso %s N=%d T=%d fallido: %s", group, n, rows, exc)
            case.update(kind="failed", note=str(exc))
        else:
            if group.restricted and case["n_candidates"] == 0:
                case["note"] = _NO_CANDIDATES_NOTE
            logger.info("Caso %s N=%d T=%d: %.1f s", group, n, rows, case["seconds"])

    law = _fit_cases(_usable(cases))
    for case in cases:
        if case["kind"] != "estimated":
            continue
        if law is None:
            case["note"] = _NO_FIT_NOTE
        else:
            case["seconds"] = predict_seconds(law, case["n_symbols"], case["n_rows"])
    return cases


def _group_row(group: Group, cases: Sequence[dict[str, object]], jobs: int) -> dict[str, object]:
    """Exponentes del grupo y prediccion/real del caso mas caro ajustando sin el."""
    measured = _usable(cases)
    law = _fit_cases(measured)
    holdout = float("nan")
    if measured:
        top = max(range(len(measured)), key=lambda k: measured[k]["seconds"])
        rest = _fit_cases(measured[:top] + measured[top + 1 :])
        if rest is not None:
            case = measured[top]
            holdout = predict_seconds(rest, case["n_symbols"], case["n_rows"]) / case["seconds"]
    return {
        **group._asdict(),
        "jobs": jobs,
        "n_measured": sum(c["kind"] == "measured" for c in cases),
        "n_estimated": sum(c["kind"] == "estimated" for c in cases),
        "exp_symbols": float("nan") if law is None else law.exp_symbols,
        "exp_rows": float("nan") if law is None else law.exp_rows,
        "holdout_ratio": holdout,
    }


def _time_group_task(
    residuals: pd.DataFrame, group: Group, params: dict[str, object]
) -> list[dict[str, object]]:
    """Tarea de un proceso: un grupo entero; es de modulo para poder serializarse."""
    # `run_pcmci` importa tigramite al llamarla: se carga antes para no cronometrar el import.
    import_module("tigramite.independence_tests.parcorr")
    import_module("tigramite.pcmci")
    return time_group(residuals, group, **params)  # type: ignore[arg-type]


def _cases_table(
    cases: list[dict[str, object]], *, n_folds: int, folds_in_parallel: int, budget_hours: float
) -> pd.DataFrame:
    """Tabla de casos con las horas de todos los folds, solo para el train entero."""
    table = pd.DataFrame(cases).reindex(columns=CASE_COLUMNS)
    rounds = math.ceil(n_folds / folds_in_parallel)
    hours = (rounds * table["seconds"].astype("float64") / 3600).where(table["row_share"] == 1.0)
    table["hours_all_folds"] = hours
    table["fits"] = (hours <= budget_hours).astype("boolean").mask(hours.isna())
    for column in ("n_candidates", "n_pairs"):
        table[column] = table[column].astype("Int64")
    return table


def study_pcmci_timing(
    test: str = "2025-01-01",
    *,
    horizons: Sequence[str] = ("5m", "1m"),
    tau_maxs: Sequence[int] = (1, 5),
    sizes: Sequence[int] = (10, 20, 30, 0),
    row_shares: Sequence[float] = (0.25, 1.0),
    restricted: Sequence[bool] = (False, True),
    max_seconds: float = 900.0,
    jobs: int = 1,
    n_folds: int = 12,
    folds_in_parallel: int = 6,
    budget_hours: float = 8.0,
    alpha: float = 0.05,
    n_shifts: int = 199,
    universe: pd.DataFrame | None = None,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> PcmciTimingResult:
    """Tiempos de PCMCI sobre el train de un fold, un grupo por tarea (`jobs` procesos)."""
    horizons = list(dict.fromkeys(horizons))
    tau_maxs = list(dict.fromkeys(tau_maxs))
    modes = list(dict.fromkeys(restricted))
    if not horizons or any(h not in HORIZON_CONFIGS for h in horizons):
        raise ValueError(f"horizons debe salir de {list(HORIZON_CONFIGS)}: {horizons}")
    if not tau_maxs or any(not isinstance(t, Integral) or t < 1 for t in tau_maxs):
        raise ValueError(f"tau_maxs debe tener enteros >= 1: {tau_maxs}")
    if not sizes or any(not isinstance(n, Integral) or (n != 0 and n < 2) for n in sizes):
        raise ValueError(f"sizes debe tener 0 (todas) o enteros >= 2: {list(sizes)}")
    if not row_shares or any(not 0 < share <= 1 for share in row_shares):
        raise ValueError(f"row_shares debe estar en (0, 1]: {list(row_shares)}")
    if not modes:
        raise ValueError("restricted no puede estar vacio")
    if not max_seconds > 0 or not budget_hours > 0:
        raise ValueError(f"max_seconds y budget_hours deben ser > 0: {max_seconds}, {budget_hours}")
    if jobs < 1 or n_folds < 1 or folds_in_parallel < 1 or n_shifts < 1:
        raise ValueError("jobs, n_folds, folds_in_parallel y n_shifts deben ser >= 1")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if jobs != folds_in_parallel:
        logger.warning(
            "Se mide con %d procesos y la regla supone %d folds a la vez: los tiempos no son "
            "los de esa carga",
            jobs,
            folds_in_parallel,
        )
    start = pd.Timestamp(test, tz="UTC")
    fold_windows(start, train_months=train_months, test_months=test_months)

    fold = load_fold(
        start,
        universe=load_universe() if universe is None else universe,
        train_months=train_months,
        test_months=test_months,
        min_train_valid_share=min_train_valid_share,
        rebuild=rebuild,
        base_dir=base_dir,
        cache_dir=cache_dir,
    )
    # Sin fuga: solo el train del fold, con el factor ajustado en el.
    residuals = {h: horizon_residuals(fold, MeanFactor, h, base_dir=base_dir) for h in horizons}
    groups = [Group(h, t, r) for h in horizons for t in tau_maxs for r in modes]
    params: dict[str, object] = {
        "sizes": list(sizes),
        "row_shares": list(row_shares),
        "max_seconds": max_seconds,
        "alpha": alpha,
        "n_shifts": n_shifts,
    }
    # Las de 1 min primero, que son las largas.
    queue = sorted(groups, key=lambda group: group.horizon != "1m")
    outputs = run_bounded(
        _time_group_task,
        ((group, (residuals[group.horizon], group, params)) for group in queue),
        jobs,
    )
    cases = [{"fold": fold.label, **case} for group in groups for case in outputs[group]]
    return PcmciTimingResult(
        _cases_table(
            cases,
            n_folds=n_folds,
            folds_in_parallel=folds_in_parallel,
            budget_hours=budget_hours,
        ),
        pd.DataFrame([_group_row(g, outputs[g], jobs) for g in groups], columns=GROUP_COLUMNS),
    )


def write_pcmci_timing_tables(
    result: PcmciTimingResult, *, out_dir: str | Path = TABLES_DIR
) -> list[Path]:
    """Escribe `pcmci_timing_{cases,groups}.csv` y devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in result._asdict().items():
        path = directory / f"pcmci_timing_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas de tiempos de PCMCI: %s", ", ".join(map(str, paths)))
    return paths
