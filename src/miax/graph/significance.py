"""p-valor del lead-lag por desplazamiento circular, con la seleccion del maximo (MIAX-064)."""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import fft as scipy_fft
from scipy import stats

from miax.graph.lead_lag import (
    LagBlocks,
    correlation_from_sums,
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
Engine = Literal["direct", "fft"]

DEFAULT_VOL_WINDOW = 60  # ventana por defecto del escalado por volatilidad pasada
DEFAULT_VOL_MIN_PERIODS = 30  # minimo de minutos para escalar (se recorta a la ventana)

# Sumas (n, sx, sxx, sy, syy, sxy) como (serie pasada, presente): 0 mascara, 1 valor, 2 valor^2.
_FFT_TERMS = ((0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (1, 1))


def scale_residuals(
    residuals: pd.DataFrame, vol_window: int | None, vol_min_periods: int | None = None
) -> pd.DataFrame:
    """Escala por la volatilidad pasada (min. `min(30, vol_window)`); `None` no toca nada."""
    if vol_window is None:
        return residuals
    min_periods = (
        min(DEFAULT_VOL_MIN_PERIODS, vol_window) if vol_min_periods is None else vol_min_periods
    )
    # Sin fuga: `scale_by_past_volatility` usa en t solo minutos anteriores a t.
    return scale_by_past_volatility(residuals, vol_window, min_periods=min_periods)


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


def _null_peaks_fft(
    blocks: list[LagBlocks], shifts: np.ndarray, n: int, min_obs: int, pair_block: int = 8
) -> np.ndarray:
    """Igual que `_null_peaks` pero con correlaciones cruzadas circulares por FFT.

    Las seis sumas de cada par son funcion del desfase; se leen solo en `shifts % T`. Se procesan
    `pair_block` x `pair_block` pares a la vez para acotar la memoria.
    """
    if pair_block < 1:
        raise ValueError(f"pair_block debe ser >= 1: {pair_block}")
    # Sin fuga: circular sobre el mismo train, desfases independientes de los datos (D-05).
    out = np.full((len(shifts), n, n), np.nan)
    for block in blocks:
        length = block.length
        # Mismo desfase que el camino directo: modulo la longitud del bloque de este retardo.
        idx = np.asarray(shifts, dtype="int64") % length
        past = np.stack([block.past_mask, block.past, block.past * block.past])
        now = np.stack([block.now_mask, block.now, block.now * block.now])
        # (3, N, F): mascara, valor y valor^2 de cada moneda en el dominio de la frecuencia.
        fpast = scipy_fft.rfft(past.transpose(0, 2, 1), axis=-1, workers=-1)
        fnow = scipy_fft.rfft(now.transpose(0, 2, 1), axis=-1, workers=-1)
        del past, now
        for i0 in range(0, n, pair_block):
            i1 = min(i0 + pair_block, n)
            for j0 in range(0, n, pair_block):
                j1 = min(j0 + pair_block, n)
                sums = []
                for a, b in _FFT_TERMS:
                    # r[s] = sum_u x[u] y[u+s] = sum_t roll(x, s)[t] y[t] (circular).
                    prod = np.conj(fpast[a, i0:i1, None, :]) * fnow[b, None, j0:j1, :]
                    corr_s = scipy_fft.irfft(prod, n=length, axis=-1, workers=-1)
                    sums.append(corr_s[:, :, idx].transpose(2, 0, 1))
                sums[0] = np.rint(sums[0])  # n es un conteo entero
                corr = correlation_from_sums(*sums, min_obs)[0]
                # fmax ignora NaN: maximo de |corr| entre retardos, NaN si ninguno tiene dato.
                out[:, i0:i1, j0:j1] = np.fmax(out[:, i0:i1, j0:j1], np.abs(corr))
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
    vol_window: int | None = DEFAULT_VOL_WINDOW,
    vol_min_periods: int | None = None,
    lags: Sequence[int] | None = None,
    engine: Engine = "direct",
    pair_block: int = 8,
) -> pd.DataFrame:
    """Tabla de `select_peak_lags` con el p-valor de cada par por desplazamiento circular.

    Cada desfase pasa por el mismo `peak_lag` y con `vol_window` la serie se escala antes por su
    volatilidad pasada (`vol_min_periods` None: `min(30, vol_window)`). `lags` None usa 1..max_lag.
    `engine="fft"` da el mismo nulo que `"direct"` por FFT, mucho mas rapido con muchos desfases.
    """
    if method not in ("pooled", "per_pair"):
        raise ValueError(f"method debe ser 'pooled' o 'per_pair': {method!r}")
    if engine not in ("direct", "fft"):
        raise ValueError(f"engine debe ser 'direct' o 'fft': {engine!r}")
    if n_shifts < 1:
        raise ValueError(f"n_shifts debe ser >= 1: {n_shifts}")
    start = time.perf_counter()
    # Escalado causal (solo minutos anteriores); observado y nulo parten de la misma serie.
    residuals = scale_residuals(residuals, vol_window, vol_min_periods)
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
    if engine == "fft":
        null = _null_peaks_fft(blocks, shifts, n, min_obs, pair_block)
    else:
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
        "p-valores de lead-lag: metodo=%s, motor=%s, vol_window=%s, %d desfases, "
        "%d monedas, %.1f s",
        method,
        engine,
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
    engine: Engine = "direct",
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
        engine=engine,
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


@dataclass(frozen=True)
class MethodComparison:
    """Validacion del p-valor `pooled` contra el exacto por pareja con FFT (MIAX-228)."""

    table: pd.DataFrame
    spearman: float
    fraction_05_pooled: float
    fraction_05_exact: float
    fraction_01_pooled: float
    fraction_01_exact: float
    n_agree_01: int
    n_disagree_01: int
    max_log10_diff: float
    min_spearman: float
    max_fraction_gap: float
    passed: bool


def compare_pvalue_methods(
    residuals: pd.DataFrame,
    max_lag: int = 5,
    *,
    n_shifts_exact: int = 9999,
    n_shifts_pooled: int = 199,
    min_spearman: float = 0.9,
    max_fraction_gap: float = 0.03,
    min_shift_rows: int = 1440,
    seed: int = 64,
    min_obs: int = 1000,
    vol_window: int | None = 60,
    vol_min_periods: int | None = None,
    lags: Sequence[int] | None = None,
    pair_block: int = 8,
) -> MethodComparison:
    """Compara `pooled` (directo) con `per_pair` (FFT) y dice si el primero es fiable.

    Pasa si Spearman >= `min_spearman` y la fraccion con p < 0,05 difiere <= `max_fraction_gap`.
    """
    if not -1 <= min_spearman <= 1:
        raise ValueError(f"min_spearman debe estar en [-1, 1]: {min_spearman}")
    if max_fraction_gap < 0:
        raise ValueError(f"max_fraction_gap debe ser >= 0: {max_fraction_gap}")
    # `lags` puede ser un iterador de un solo uso y se pasa a dos llamadas.
    lags = None if lags is None else list(lags)
    # Mismas entradas en ambos: solo cambian el metodo, el motor y el numero de desfases.
    common = {
        "max_lag": max_lag,
        "min_shift_rows": min_shift_rows,
        "seed": seed,
        "min_obs": min_obs,
        "vol_window": vol_window,
        "vol_min_periods": vol_min_periods,
        "lags": lags,
    }
    pooled = lead_lag_pvalues(
        residuals, n_shifts=n_shifts_pooled, method="pooled", engine="direct", **common
    )
    exact = lead_lag_pvalues(
        residuals,
        n_shifts=n_shifts_exact,
        method="per_pair",
        engine="fft",
        pair_block=pair_block,
        **common,
    )
    table = pooled[["leader", "follower"]].copy()
    table["p_pooled"] = pooled["p_value"].to_numpy()
    table["p_exact"] = exact["p_value"].to_numpy()
    both = table.dropna(subset=["p_pooled", "p_exact"])
    if len(both) < 3:
        raise ValueError(
            f"solo {len(both)} pares con p-valor en ambos metodos: no se puede comparar"
        )
    p_pooled, p_exact = both["p_pooled"].to_numpy(), both["p_exact"].to_numpy()
    rho = float(stats.spearmanr(p_pooled, p_exact).statistic)
    # Suelo 1/(B+1) con el B real de cada par (nulos finitos): ahi la diferencia en log10 informa.
    keep = table[["p_pooled", "p_exact"]].notna().all(axis=1).to_numpy()
    n_null_exact = exact["n_null"].to_numpy()[keep]
    above = p_exact > (1.0 + 1e-9) / (n_null_exact + 1.0)
    max_diff = (
        float(np.abs(np.log10(p_pooled[above]) - np.log10(p_exact[above])).max())
        if above.any()
        else float("nan")
    )
    f05_pooled, f05_exact = float((p_pooled < 0.05).mean()), float((p_exact < 0.05).mean())
    f01_pooled, f01_exact = float((p_pooled < 0.01).mean()), float((p_exact < 0.01).mean())
    n_disagree_01 = int(((p_pooled < 0.01) != (p_exact < 0.01)).sum())
    n_agree_01 = int(len(both) - n_disagree_01)
    passed = bool(
        np.isfinite(rho) and rho >= min_spearman and abs(f05_pooled - f05_exact) <= max_fraction_gap
    )
    log.info(
        "pooled vs exacto: spearman=%.3f, p<0,05 %.3f vs %.3f, p<0,01 %.3f vs %.3f, "
        "max |dlog10 p|=%.2f, %d pares, %s",
        rho,
        f05_pooled,
        f05_exact,
        f01_pooled,
        f01_exact,
        max_diff,
        len(both),
        "cumple" if passed else "NO cumple",
    )
    return MethodComparison(
        table=table,
        spearman=rho,
        fraction_05_pooled=f05_pooled,
        fraction_05_exact=f05_exact,
        fraction_01_pooled=f01_pooled,
        fraction_01_exact=f01_exact,
        n_agree_01=n_agree_01,
        n_disagree_01=n_disagree_01,
        max_log10_diff=max_diff,
        min_spearman=min_spearman,
        max_fraction_gap=max_fraction_gap,
        passed=passed,
    )
