"""Adaptador de los residuos de un fold al formato de `tigramite` (MIAX-078)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from miax.graph.lead_lag import check_regular_index
from miax.utils.logging import get_logger

if TYPE_CHECKING:
    from tigramite.data_processing import DataFrame as TigramiteFrame

log = get_logger(__name__)

# Centinela de hueco: mucho mayor que cualquier residuo; tigramite lo vuelve NaN por dentro.
MISSING_FLAG = 1e30


@dataclass(frozen=True)
class TigramiteInput:
    """Panel listo para PCMCI: `DataFrame` de tigramite, simbolos, indice temporal y descartados."""

    dataframe: TigramiteFrame
    symbols: tuple[str, ...]
    index: pd.DatetimeIndex
    dropped: tuple[str, ...] = ()


def _unusable(values: np.ndarray, min_valid_share: float) -> np.ndarray:
    """Mascara de columnas con pocos datos finitos o constantes (maximo igual a minimo)."""
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    # Constante = max == min exacto sobre los finitos: la varianza falla con 0,1 o 1/3 por redondeo.
    high = np.where(finite, values, -np.inf).max(axis=0)
    low = np.where(finite, values, np.inf).min(axis=0)
    # Una columna casi constante (1 + 1e-12 * arange) no es constante y se acepta.
    return (count < min_valid_share * values.shape[0]) | (high == low)


def _is_utc(tz: object) -> bool:
    """Indica si la zona horaria es UTC (`UTC`, `Etc/UTC` o `datetime.timezone.utc`)."""
    return tz == UTC or str(tz) in ("UTC", "Etc/UTC")


def to_tigramite(
    residuals: pd.DataFrame,
    *,
    min_valid_share: float = 0.5,
    drop_unusable: bool = False,
    remove_missing_upto_maxlag: bool = False,
) -> TigramiteInput:
    """Convierte residuos `tiempo x simbolo` al `DataFrame` de tigramite, huecos como NaN (D-02).

    Las columnas con menos de `min_valid_share` de filas finitas o constantes dan `ValueError`.
    """
    from tigramite.data_processing import DataFrame

    # Sin fuga: la conversion es por filas, no desplaza ni estima nada ni mira otras filas.
    check_regular_index(residuals.index)
    tz = residuals.index.tz
    if tz is None:
        raise ValueError("el indice de los residuos esta sin zona horaria: debe ser UTC")
    if not _is_utc(tz):
        raise ValueError(f"el indice de los residuos esta en {tz}, no en UTC")
    if not 0 < min_valid_share <= 1:
        raise ValueError("min_valid_share debe estar en (0, 1]")
    symbols = [str(c) for c in residuals.columns]
    if len(set(symbols)) != len(symbols):
        raise ValueError("los simbolos de los residuos no pueden repetirse")
    if residuals.shape[0] < 1 or residuals.shape[1] < 2:
        raise ValueError("hacen falta al menos 1 fila y 2 simbolos")
    try:
        values = residuals.to_numpy(dtype="float64", copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("los residuos deben ser numericos") from exc
    if np.isinf(values).any():
        raise ValueError("los residuos no pueden contener inf")
    if (values == MISSING_FLAG).any():
        raise ValueError(f"los residuos contienen el valor centinela {MISSING_FLAG}")

    bad = _unusable(values, min_valid_share)
    dropped = tuple(s for s, b in zip(symbols, bad, strict=True) if b)
    if dropped and not drop_unusable:
        raise ValueError(f"columnas inutilizables (pocos datos o constantes): {list(dropped)}")
    if dropped:
        log.warning("to_tigramite descarta %d columnas inutilizables: %s", len(dropped), dropped)
        values = values[:, ~bad]
        symbols = [s for s, b in zip(symbols, bad, strict=True) if not b]
        if len(symbols) < 2:
            raise ValueError("tras descartar columnas inutilizables quedan menos de 2 simbolos")

    # remove_missing_upto_maxlag=True falla en tigramite 5.2.10.1 con IndexError si hay NaN en las
    # ultimas 2*tau_max+1 filas (ver D-?? de MIAX-078 en ESTADO); por eso el defecto es False.
    # El centinela sustituye a los NaN en la copia; tigramite lo convierte otra vez en NaN.
    shown = np.ascontiguousarray(np.where(np.isnan(values), MISSING_FLAG, values))
    frame = DataFrame(
        shown,
        var_names=symbols,
        missing_flag=MISSING_FLAG,
        remove_missing_upto_maxlag=remove_missing_upto_maxlag,
    )
    return TigramiteInput(
        dataframe=frame,
        symbols=tuple(symbols),
        index=residuals.index.copy(),
        dropped=dropped,
    )
