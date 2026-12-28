"""Lista de aristas dirigidas del grafo de lead-lag a partir de lo significativo."""

from __future__ import annotations

import numpy as np
import pandas as pd

from miax.utils import get_logger

log = get_logger(__name__)

EDGE_COLUMNS = ["source", "target", "lag", "weight", "corr", "sign", "q_value", "n_obs"]
_REQUIRED = ["leader", "follower", "lag", "corr", "sign", "n_obs", "q_value", "significant"]


def build_edges(table: pd.DataFrame, *, min_abs_corr: float = 0.0) -> pd.DataFrame:
    """Convierte la tabla de `fdr_table` en aristas `source -> target` con lag y peso `|corr|`."""
    if not np.isfinite(min_abs_corr) or min_abs_corr < 0:
        raise ValueError(f"min_abs_corr debe ser finito y >= 0, recibido {min_abs_corr}")
    missing = [c for c in _REQUIRED if c not in table.columns]
    if missing:
        raise ValueError(f"faltan columnas {missing}: pasar antes la tabla por fdr_table")

    # Sin fuga: funcion pura sobre una tabla ya calculada dentro del fold.
    sig = table["significant"].fillna(False).astype(bool)
    corr = table["corr"].astype("float64")
    if (sig & ~np.isfinite(corr)).any():
        raise ValueError("hay filas significativas con corr no finita")
    keep = sig & (corr.abs() >= min_abs_corr)
    sel = table.loc[keep]
    if sel["lag"].isna().any():
        raise ValueError("hay filas significativas con lag nulo")

    out = pd.DataFrame(
        {
            "source": sel["leader"].reset_index(drop=True),
            "target": sel["follower"].reset_index(drop=True),
            "lag": sel["lag"].astype("Int64").to_numpy(),
            "weight": corr.loc[keep].abs().to_numpy(),
            "corr": corr.loc[keep].to_numpy(),
            "sign": sel["sign"].to_numpy(),
            "q_value": sel["q_value"].astype("float64").to_numpy(),
            "n_obs": sel["n_obs"].to_numpy(),
        },
        columns=EDGE_COLUMNS,
    )
    out["lag"] = out["lag"].astype("Int64")
    out = out.sort_values(
        ["weight", "source", "target"], ascending=[False, True, True], kind="stable"
    ).reset_index(drop=True)
    log.info("aristas: %d de %d pares", len(out), len(table))
    return out
