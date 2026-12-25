"""Walk-forward por bloques temporales (MIAX-131): 12 meses de train y el trimestre siguiente."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import pairwise
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.ingest.klines import interval_ms
from miax.models.dataset import FoldDataset, load_fold_dataset
from miax.models.task import HORIZONS
from miax.utils.folds import WALK_FORWARD_TESTS, check_holdout


class FoldSplit(NamedTuple):
    """Dataset de un fold y sus horas de decision de ajuste, validacion y test."""

    dataset: FoldDataset
    fit_times: pd.DatetimeIndex
    validation_times: pd.DatetimeIndex
    test_times: pd.DatetimeIndex


def _check_validation_months(validation_months: int) -> None:
    """`ValueError` si los meses de validacion no son un entero en [0, 12)."""
    if (
        isinstance(validation_months, bool)
        or not isinstance(validation_months, int | np.integer)
        or not 0 <= validation_months < 12
    ):
        raise ValueError(f"validation_months debe ser un entero en [0, 12): {validation_months!r}")


def split_fold(dataset: FoldDataset, *, validation_months: int = 2) -> FoldSplit:
    """Parte el train en ajuste y validacion (sus ultimos meses) y deja el test como esta."""
    _check_validation_months(validation_months)
    validation_start = dataset.test_start - pd.DateOffset(months=int(validation_months))
    # El factor se ajusto con todo el train, validacion incluida: no hay fuga al test, pero la
    # validacion sale algo optimista.
    train = dataset.decision_mask("train")
    # Sin fuga: la franja purgada del ajuste acaba antes de validation_start.
    fit = dataset.ends_before(validation_start)
    # Sin fuga: validacion es train (acaba antes de test_start) y va despues de todo el ajuste.
    validation = train & (dataset.times >= validation_start)
    if not fit.any():
        raise ValueError(
            f"validation_months={validation_months} no deja horas de ajuste en {dataset.fold}"
        )
    if validation_months > 0 and not validation.any():
        raise ValueError(
            f"validation_months={validation_months} con purge={dataset.purge} "
            f"no deja horas de validacion en {dataset.fold}"
        )
    split = FoldSplit(
        dataset=dataset,
        fit_times=dataset.times[fit],
        validation_times=dataset.times[validation],
        test_times=dataset.times[dataset.decision_mask("test")],
    )
    check_no_overlap(split)
    return split


def check_no_overlap(split: FoldSplit) -> None:
    """`ValueError` si ajuste, validacion y test no quedan separados por `max(H, purge)`.

    Cuenta sobre las horas ya elegidas, sin usar las mascaras del dataset.
    """
    dataset = split.dataset
    horizon = pd.Timedelta(milliseconds=interval_ms(dataset.horizon))
    gap = max(horizon, dataset.purge)
    fit, validation, test = split.fit_times, split.validation_times, split.test_times
    # Sin fuga: la ultima franja de cada tramo debe acabar antes de la primera hora del siguiente.
    if len(validation) and not fit.max() + gap < validation.min():
        raise ValueError(f"el ajuste de {dataset.fold} llega a la validacion")
    # `test_start` aparte: un `test` recortado por delante no relaja la regla.
    if not fit.append(validation).max() + gap < min(test.min(), dataset.test_start):
        raise ValueError(f"el train de {dataset.fold} llega al test")


def _test_starts(tests: Sequence[str], allow_holdout: bool) -> list[pd.Timestamp]:
    """Inicios de test en UTC; `ValueError` si alguno no vale, desordena, repite o usa 2026."""
    # Import diferido: `miax.eval` importara `miax.models` al evaluar (MIAX-139).
    from miax.eval.beta_study import fold_windows

    starts = [pd.Timestamp(test, tz="UTC") for test in tests]
    if not starts:
        raise ValueError("tests no puede estar vacio")
    for start in starts:
        check_holdout(start, fold_windows(start)[2], allow_holdout)
    if any(later <= earlier for earlier, later in pairwise(starts)):
        raise ValueError(f"tests debe ir en orden creciente y sin repetidos: {list(tests)}")
    return starts


def _splits(
    starts: list[pd.Timestamp],
    horizon: str,
    validation_months: int,
    allow_holdout: bool,
    load_kwargs: dict,
) -> Iterator[FoldSplit]:
    """Carga y parte los folds de uno en uno."""
    for start in starts:
        # Sin variable local: el generador no retiene un fold mientras carga el siguiente.
        yield split_fold(
            load_fold_dataset(start, horizon, allow_holdout=allow_holdout, **load_kwargs),
            validation_months=validation_months,
        )


def walk_forward(
    horizon: str,
    *,
    tests: Sequence[str] = WALK_FORWARD_TESTS,
    validation_months: int = 2,
    allow_holdout: bool = False,
    **load_kwargs: object,
) -> Iterator[FoldSplit]:
    """Da los folds en orden y bajo demanda, validando los argumentos al llamar.

    Quien lo recorra debe hacer `del split` al acabar cada vuelta o habra dos folds en memoria.
    """
    if horizon not in HORIZONS:
        raise ValueError(f"horizon debe ser uno de {HORIZONS}, es {horizon!r}")
    _check_validation_months(validation_months)
    if isinstance(tests, str):
        raise ValueError(f"tests debe ser una secuencia de fechas, no una cadena: {tests!r}")  # noqa: TRY004
    tests = list(tests)
    starts = _test_starts(tests, allow_holdout)
    return _splits(starts, horizon, validation_months, allow_holdout, load_kwargs)
