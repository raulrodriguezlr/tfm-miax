"""Baseline AR(p) por activo (MIAX-104): cada moneda se predice solo con su propio residuo."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from miax.models.splits import FoldSplit
from miax.utils.logging import get_logger

logger = get_logger(__name__)

AR = "ar"


def predict_ar(split: FoldSplit, *, order: int = 5, min_obs: int = 1000) -> pd.DataFrame:
    """Ajusta por moneda un AR(`order`) con constante en los 12 meses de train y predice el test.

    Una moneda con menos de `min_obs` filas con respuesta o sin varianza queda a `NaN`.
    """
    if order < 1 or min_obs < 1:
        raise ValueError(f"order y min_obs deben ser >= 1: {order}, {min_obs}")
    dataset = split.dataset
    if "residual" not in dataset.features:
        raise ValueError(f"el AR necesita la feature residual: {dataset.features}")
    k = dataset.features.index("residual")
    # Sin fuga: solo horas de ajuste y validacion, cuya respuesta acaba antes del test.
    train = dataset.times.get_indexer(split.fit_times.append(split.validation_times))
    # Las primeras horas de la rejilla no tienen los `order` retardos completos.
    train = train[train >= order - 1]
    test = dataset.times.get_indexer(split.test_times)
    # Con menos filas que coeficientes el ajuste no esta determinado.
    needed = max(min_obs, order + 1)

    pred = np.full((len(test), len(dataset.symbols)), np.nan)
    for j, symbol in enumerate(dataset.symbols):
        # Los huecos de las entradas van a 0, como en los demas modelos (D-79).
        r = np.nan_to_num(dataset.x[:, j, k].astype(np.float64))
        padded = np.concatenate([np.zeros(order - 1), r])
        # Sin fuga: la fila t son r(t), ..., r(t-order+1), todo conocido en t. Las primeras horas
        # del test usan retardos del train, que son pasado.
        lags = sliding_window_view(padded, order)[:, ::-1]
        rows = train[~np.isnan(dataset.y[train, j])]
        inputs, answer = lags[rows], dataset.y[rows, j]
        if len(rows) < needed or np.ptp(inputs) == 0 or np.ptp(answer) == 0:
            logger.warning(
                "Fold %s: %s sin AR(%d), %d filas utiles (minimo %d) o sin varianza",
                dataset.fold,
                symbol,
                order,
                len(rows),
                needed,
            )
            continue
        design = np.column_stack([np.ones(len(rows)), inputs])
        coef = np.linalg.lstsq(design, answer, rcond=None)[0]
        pred[:, j] = coef[0] + lags[test] @ coef[1:]
    return pd.DataFrame(
        pred,
        index=split.test_times,
        columns=pd.Index(dataset.symbols, name="symbol"),
    )
