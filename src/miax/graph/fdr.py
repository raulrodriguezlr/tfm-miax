"""Correccion de contrastes multiples por FDR de Benjamini-Hochberg y Yekutieli (MIAX-065)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from miax.utils import get_logger

log = get_logger(__name__)

FdrMethod = Literal["bh", "by"]


def benjamini_hochberg(p_values: np.ndarray, *, method: FdrMethod = "bh") -> np.ndarray:
    """Q-valores de BH (o BY) de cualquier forma de array; los `NaN` quedan fuera y siguen `NaN`."""
    if method not in ("bh", "by"):
        raise ValueError(f"method debe ser 'bh' o 'by': {method!r}")
    p = np.asarray(p_values, dtype="float64")
    flat = p.ravel()
    # Sin dato no es p = 1 (D-02): los NaN no cuentan en `m` ni se rellenan.
    present = ~np.isnan(flat)
    values = flat[present]
    if values.size and (values.min() < 0.0 or values.max() > 1.0):
        raise ValueError("los p-valores deben estar en [0, 1]")
    out = np.full(flat.shape, np.nan)
    m = values.size
    if m:
        order = np.argsort(values, kind="stable")
        ranks = np.arange(1, m + 1)
        factor = 1.0 if method == "bh" else float((1.0 / ranks).sum())
        adjusted = values[order] * m * factor / ranks
        # Acumulado minimo desde la cola: el q de un rango nunca supera el de los rangos mayores.
        q_sorted = np.minimum(np.minimum.accumulate(adjusted[::-1])[::-1], 1.0)
        q = np.empty(m)
        q[order] = q_sorted
        out[present] = q
    return out.reshape(p.shape)


def fdr_table(
    table: pd.DataFrame, alpha: float = 0.05, *, method: FdrMethod = "bh"
) -> pd.DataFrame:
    """Copia de la tabla con `q_value` y `significant` (`q_value <= alpha`) sobre `p_value`."""
    if "p_value" not in table.columns:
        raise ValueError("la tabla no tiene la columna 'p_value'")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    p = table["p_value"].to_numpy(dtype="float64", na_value=np.nan)
    q = benjamini_hochberg(p, method=method)
    out = table.copy()
    out["q_value"] = q
    significant = pd.array(q <= alpha, dtype="boolean")
    significant[np.isnan(q)] = pd.NA
    out["significant"] = pd.Series(significant, index=out.index)
    m = int((~np.isnan(p)).sum())
    if m and "n_null" in table.columns:
        n_null = table["n_null"].to_numpy(dtype="float64", na_value=np.nan)
        n_null = n_null[np.isfinite(n_null) & (n_null > 0)]
        if n_null.size:
            min_p = 1.0 / (n_null.max() + 1.0)
            if min_p > alpha / m:
                log.warning(
                    "el p minimo alcanzable 1/(B+1)=%.3g supera alpha/m=%.3g (m=%d): el corte es "
                    "grueso y solo pasan contrastes si muchos pares empatan en el p minimo "
                    "(con BH puede pasar un bloque grande de golpe; con BY y alphas pequenos "
                    "probablemente ninguno); sube n_shifts o usa method='pooled'",
                    min_p,
                    alpha / m,
                    m,
                )
    log.info("FDR %s: m=%d, alpha=%s, %d significativos", method, m, alpha, int(significant.sum()))
    return out
