"""p-valor del lead-lag por desplazamiento circular, con la seleccion del maximo (MIAX-064)."""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from miax.graph.lead_lag import (
    LagBlocks,
    lag_sweep,
    lagged_correlation_matrix,
    peak_lag,
    scale_by_past_volatility,
    select_peak_lags,
    standardize,
)
from miax.utils import get_logger

log = get_logger(__name__)

Method = Literal["pooled", "per_pair"]


def null_shifts(
    n_rows: int, max_lag: int, n_shifts: int, *, min_shift_rows: int, seed: int
) -> np.ndarray:
    """Desfases sin repeticion en `[min_shift_rows, n_rows - max_lag - min_shift_rows]`."""
    if min_shift_rows <= max_lag:
        raise ValueError(f"min_shift_rows ({min_shift_rows}) debe ser > max_lag ({max_lag})")
    upper = n_rows - max_lag - min_shift_rows
    if upper < min_shift_rows:
        raise ValueError(f"{n_rows} filas no bastan para desfases entre {min_shift_rows} y {upper}")
    candidates = np.arange(min_shift_rows, upper + 1)
    if n_shifts > candidates.size:
        raise ValueError(
            f"n_shifts ({n_shifts}) supera los desfases posibles ({candidates.size}) "
            f"entre {min_shift_rows} y {upper}"
        )
    return np.random.default_rng(seed).choice(candidates, size=n_shifts, replace=False)


def _null_peaks(blocks: list[LagBlocks], shifts: np.ndarray, n: int, min_obs: int) -> np.ndarray:
    """Estadistico nulo `|corr del pico|` por desfase: array `(B, N, N)`, `NaN` sin dato."""
    out = np.empty((len(shifts), n, n))
    cube = np.empty((n, n, len(blocks)))
    for b, shift in enumerate(shifts):
        for k, block in enumerate(blocks):
            # Mismo desfase para todos los retardos de una tirada; modulo la longitud del bloque.
            cube[:, :, k] = lagged_correlation_matrix(block, int(shift) % block.length, min_obs)[0]
        out[b] = np.abs(peak_lag(cube)[1])
    return out


def _per_pair_pvalues(stat: np.ndarray, null: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`p = (1 + #{S^b >= S}) / (B + 1)` por par con los `B` nulos finitos; y esos `B`."""
    finite = np.isfinite(null)
    n_null = finite.sum(axis=0)
    with np.errstate(invalid="ignore"):
        exceed = (finite & (null >= stat)).sum(axis=0)
    p = (1.0 + exceed) / (n_null + 1.0)
    return np.where(np.isfinite(stat) & (n_null > 0), p, np.nan), n_null


def _pooled_pvalues(
    stat: np.ndarray, null: np.ndarray, off: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Nulo comun de los estadisticos divididos por la mediana nula de su par: `p`, escala y `M`."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # pares sin ningun nulo finito
        scale = np.nanmedian(null, axis=0)
    ok = np.isfinite(scale) & (scale > 0) & off
    safe = np.where(ok, scale, 1.0)
    scaled = np.where(ok & np.isfinite(null), null / safe, np.nan)
    pool = np.sort(scaled[np.isfinite(scaled)])
    m = int(pool.size)
    z = stat / safe
    valid = ok & np.isfinite(stat) & (m > 0)
    # Cuenta de nulos >= z: M menos los estrictamente menores.
    exceed = m - np.searchsorted(pool, np.where(valid, z, 0.0), side="left")
    p = (1.0 + exceed) / (m + 1.0)
    return np.where(valid, p, np.nan), np.where(ok, scale, np.nan), m


def lead_lag_pvalues(
    residuals: pd.DataFrame,
    max_lag: int = 5,
    *,
    n_shifts: int = 199,
    method: Method = "pooled",
    min_shift_rows: int = 1440,
    seed: int = 64,
    min_obs: int = 1000,
    vol_window: int | None = 60,
    vol_min_periods: int | None = None,
    lags: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Tabla de `select_peak_lags` con el p-valor de cada par por desplazamiento circular.

    Cada desfase pasa por el mismo `peak_lag` y con `vol_window` la serie se escala antes por su
    volatilidad pasada (`vol_min_periods` None: `min(30, vol_window)`). `lags` None usa 1..max_lag.
    """
    if method not in ("pooled", "per_pair"):
        raise ValueError(f"method debe ser 'pooled' o 'per_pair': {method!r}")
    if n_shifts < 1:
        raise ValueError(f"n_shifts debe ser >= 1: {n_shifts}")
    start = time.perf_counter()
    if vol_window is not None:
        # Escalado causal (solo minutos anteriores); observado y nulo parten de la misma serie.
        min_periods = min(30, vol_window) if vol_min_periods is None else vol_min_periods
        residuals = scale_by_past_volatility(residuals, vol_window, min_periods=min_periods)
    # Validaciones de entrada y observado: las mismas que `lag_sweep` + `select_peak_lags`.
    sweep = lag_sweep(residuals, max_lag, min_obs=min_obs, lags=lags)
    table = select_peak_lags(sweep)

    n = len(sweep.symbols)
    z, mask = standardize(residuals.to_numpy(dtype="float64"))
    blocks = [LagBlocks(z, mask, int(lag)) for lag in sweep.lags]
    # Los desfases solo dependen de `seed` y del tamano, no de los valores; se llama con el train
    # de cada fold (D-05), asi que el nulo no ve el test.
    shifts = null_shifts(
        len(residuals), int(sweep.lags.max()), n_shifts, min_shift_rows=min_shift_rows, seed=seed
    )
    null = _null_peaks(blocks, shifts, n, min_obs)

    stat_all = np.abs(peak_lag(sweep.corr)[1])
    off = ~np.eye(n, dtype=bool)
    if method == "per_pair":
        p_all, n_null_all = _per_pair_pvalues(stat_all, null)
        scale_all = np.full((n, n), np.nan)
    else:
        p_all, scale_all, m = _pooled_pvalues(stat_all, null, off)
        n_null_all = np.full((n, n), m, dtype="int64")
    # Mismo orden C sin diagonal que `select_peak_lags`.
    table["stat"] = stat_all[off]
    table["null_scale"] = scale_all[off]
    table["p_value"] = p_all[off]
    table["n_null"] = n_null_all[off].astype("int64")
    log.info(
        "p-valores de lead-lag: metodo=%s, vol_window=%s, %d desfases, %d monedas, %.1f s",
        method,
        vol_window,
        n_shifts,
        n,
        time.perf_counter() - start,
    )
    return table


@dataclass(frozen=True)
class PlaceboResult:
    """Calibracion del p-valor en retardos sin lead-lag esperable (MIAX-229)."""

    fraction: float
    n_pairs: int
    alpha: float
    max_fraction: float
    passed: bool
    table: pd.DataFrame


def placebo_calibration(
    residuals: pd.DataFrame,
    lags: Sequence[int] = (61, 62, 63, 64, 65),
    *,
    alpha: float = 0.05,
    max_fraction: float = 0.10,
    n_shifts: int = 199,
    method: Method = "pooled",
    min_shift_rows: int = 1440,
    seed: int = 64,
    min_obs: int = 1000,
    vol_window: int | None = 60,
    vol_min_periods: int | None = None,
) -> PlaceboResult:
    """Fraccion de pares con p < alpha en retardos lejanos, donde no debe haber lead-lag.

    Avisa por log si supera `max_fraction` (el p-valor sale demasiado optimista); no lanza error.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if not 0 < max_fraction < 1:
        raise ValueError(f"max_fraction debe estar en (0, 1): {max_fraction}")
    # Mismos pasos que el estudio real pero con retardos lejanos: sin lectura del futuro.
    table = lead_lag_pvalues(
        residuals,
        n_shifts=n_shifts,
        method=method,
        min_shift_rows=min_shift_rows,
        seed=seed,
        min_obs=min_obs,
        vol_window=vol_window,
        vol_min_periods=vol_min_periods,
        lags=lags,
    )
    p = table["p_value"].to_numpy()
    p = p[np.isfinite(p)]
    if p.size == 0:
        raise ValueError("ningun par tiene p-valor finito: no se puede calibrar")
    fraction = float((p < alpha).mean())
    passed = fraction <= max_fraction
    if not passed:
        log.warning(
            "placebo de calibracion fuera de umbral: %.1f %% de pares con p < %g (maximo %.1f %%)",
            100 * fraction,
            alpha,
            100 * max_fraction,
        )
    return PlaceboResult(
        fraction=fraction,
        n_pairs=int(p.size),
        alpha=alpha,
        max_fraction=max_fraction,
        passed=passed,
        table=table,
    )
