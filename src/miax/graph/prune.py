"""Poda de las aristas del grafo de lead-lag: umbral de peso y maximo de entrantes por nodo."""

from __future__ import annotations

import numpy as np
import pandas as pd

from miax.utils import get_logger

log = get_logger(__name__)

# Calibrados con los trimestres de 2022, que no son test de ningun fold de D-37 (MIAX-068).
# Suelo recalibrado en MIAX-231 con la cache completa: la misma regla elige 0,010 (antes 0,015).
DEFAULT_MIN_ABS_CORR: float = 0.010
DEFAULT_MAX_IN_DEGREE: int | None = 8

# (suelo, maximo de entrantes) de los grafos de 12 meses de train, por metodo. Calibrados en
# MIAX-235 con los trains de 2022 y la regla de D-58; el de PCMCI ya sale ralo y no se poda.
# El de lead_lag se recalibro en MIAX-246, sin las monedas de precio a saltos en el factor.
TRAIN_PRUNING: dict[str, tuple[float, int | None]] = {
    "lead_lag": (0.0, 5),
    "pcmci": (0.0, None),
}

_REQUIRED = ["source", "target", "weight"]


def prune_edges(
    edges: pd.DataFrame,
    *,
    min_abs_corr: float = DEFAULT_MIN_ABS_CORR,
    max_in_degree: int | None = DEFAULT_MAX_IN_DEGREE,
) -> pd.DataFrame:
    """Poda las aristas de `build_edges` con un suelo de peso y un maximo de entrantes por nodo.

    Se quedan las aristas con `weight >= min_abs_corr` y, por cada `target`, las `max_in_degree`
    de mayor peso (empate por `source` ascendente). Las reciprocas no se tocan.
    """
    if not np.isfinite(min_abs_corr) or min_abs_corr < 0:
        raise ValueError(f"min_abs_corr debe ser finito y >= 0, recibido {min_abs_corr}")
    if max_in_degree is not None and (
        isinstance(max_in_degree, bool)
        or not isinstance(max_in_degree, int | np.integer)
        or max_in_degree < 1
    ):
        raise ValueError(f"max_in_degree debe ser un entero >= 1 o None, recibido {max_in_degree}")
    missing = [c for c in _REQUIRED if c not in edges.columns]
    if missing:
        raise ValueError(f"faltan columnas {missing}: pasar antes las aristas por build_edges")
    weight = edges["weight"].astype("float64")
    if (~np.isfinite(weight)).any() or (weight < 0).any():
        raise ValueError("hay aristas con weight no finito o negativo")

    # Sin fuga: funcion pura sobre aristas ya calculadas dentro del fold; no mira otros datos.
    out = edges.loc[weight >= min_abs_corr].copy()
    out = out.sort_values(
        ["weight", "source", "target"], ascending=[False, True, True], kind="stable"
    )
    if max_in_degree is not None:
        # Dentro de cada target el orden ya es peso desc y source asc: cumcount es el ranking.
        rank = out.groupby("target", sort=False).cumcount()
        out = out.loc[rank < max_in_degree]
    out = out.reset_index(drop=True)
    log.info("poda: %d aristas antes, %d despues", len(edges), len(out))
    return out
