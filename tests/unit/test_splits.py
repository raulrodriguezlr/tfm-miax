"""Tests del walk-forward (MIAX-131): folds sinteticos, sin red ni cache real."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pandas as pd
import pytest

from miax.eval import beta_study as study_module
from miax.eval.beta_study import fold_windows
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.models import (
    FoldDataset,
    decision_grid,
    iter_batches,
    load_fold_dataset,
    split_fold,
    walk_forward,
)
from miax.models import dataset as dataset_module
from miax.models import splits as module
from miax.utils.folds import RESERVED_FROM, WALK_FORWARD_TESTS, check_holdout
from miax.viz import factor_comparison


def _step(horizon: str) -> pd.Timedelta:
    return pd.Timedelta(horizon.replace("m", "min"))


def _dataset(test_start: pd.Timestamp, horizon: str) -> FoldDataset:
    """Fold de ventanas reales (12 + 3 meses) con una moneda y todo ceros."""
    train_start, start, test_end = fold_windows(test_start)
    times = pd.date_range(train_start, test_end, freq=_step(horizon), inclusive="left")
    return FoldDataset(
        fold=f"{start:%Y-%m-%d}",
        horizon=horizon,
        symbols=("A",),
        features=("residual",),
        times=times.as_unit("ms"),
        x=np.zeros((len(times), 1, 1), dtype="float32"),
        y=np.zeros((len(times), 1)),
        train_start=train_start,
        test_start=start,
        test_end=test_end,
    )


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, dict]]:
    """Sustituye la carga por folds sinteticos y apunta cada llamada."""
    calls: list[tuple[str, str, dict]] = []

    def fake(test_start: pd.Timestamp, horizon: str, **kwargs: object) -> FoldDataset:
        calls.append((f"{test_start:%Y-%m-%d}", horizon, kwargs))
        return _dataset(test_start, horizon)

    monkeypatch.setattr(module, "load_fold_dataset", fake)
    return calls


def test_shared_constants_keep_their_values() -> None:
    """Los estudios y el visor usan las mismas fechas que el walk-forward."""
    assert DEFAULT_TESTS is WALK_FORWARD_TESTS
    assert factor_comparison.RESERVED_FROM is RESERVED_FROM
    assert RESERVED_FROM == pd.Timestamp("2026-01-01", tz="UTC")


def test_twelve_folds_in_order_and_contiguous(loads: list) -> None:
    """Salen los 12 folds de D-37, cada test empieza donde acaba el anterior."""
    previous_end = pd.Timestamp("2023-01-01", tz="UTC")
    folds = []
    for split in walk_forward("1h"):
        dataset = split.dataset
        folds.append(dataset.fold)
        assert dataset.test_start == previous_end
        assert dataset.train_start == dataset.test_start - pd.DateOffset(months=12)
        assert split.fit_times[0] == dataset.train_start
        previous_end = dataset.test_end
    assert folds == list(WALK_FORWARD_TESTS) == [call[0] for call in loads]
    assert len(folds) == 12 and folds[0] == "2023-01-01" and folds[-1] == "2025-10-01"
    assert previous_end == RESERVED_FROM


@pytest.mark.parametrize("horizon", ["5m", "1h"])
def test_test_parts_cover_three_years_but_one_bar_per_quarter(horizon: str) -> None:
    """Los 12 test no se repiten y solo falta la ultima barra de cada trimestre."""
    step = _step(horizon)
    served = decision_grid(WALK_FORWARD_TESTS[0], horizon)
    for fold in WALK_FORWARD_TESTS[1:]:
        served = served.append(decision_grid(fold, horizon))
    assert served.is_unique and served.is_monotonic_increasing
    start = pd.Timestamp("2023-01-01", tz="UTC")
    bars = pd.date_range(start, RESERVED_FROM, freq=step, inclusive="left")
    ends = pd.DatetimeIndex(
        [fold_windows(pd.Timestamp(f, tz="UTC"))[2] for f in WALK_FORWARD_TESTS]
    )
    # La barra que abre en test_end - H tiene su respuesta en test_end, ya fuera del fold.
    assert bars.difference(served).equals(ends - step)


@pytest.mark.parametrize("horizon", ["1m", "5m", "15m", "1h"])
def test_fit_then_validation_then_test_without_overlap(horizon: str) -> None:
    """Ni las horas ni las respuestas de un tramo alcanzan el siguiente."""
    step = _step(horizon)
    dataset = _dataset(pd.Timestamp("2024-04-01", tz="UTC"), horizon)
    split = split_fold(dataset)
    validation_start = pd.Timestamp("2024-02-01", tz="UTC")
    assert split.dataset is dataset
    assert split.fit_times[0] == dataset.train_start
    assert split.fit_times[-1] + step == validation_start - step
    assert split.validation_times[0] == validation_start
    assert split.validation_times[-1] + step == dataset.test_start - step
    assert split.test_times.equals(decision_grid(dataset.fold, horizon))
    assert split.test_times[0] == dataset.test_start
    train = dataset.times[dataset.decision_mask("train")]
    assert split.fit_times.isin(train).all() and split.validation_times.isin(train).all()
    # Entre ajuste y validacion solo falta la franja cuya respuesta cae en validation_start.
    used = split.fit_times.append(split.validation_times)
    assert train.difference(used).equals(pd.DatetimeIndex([validation_start - step]))


def test_parts_work_as_times_of_the_train_loader() -> None:
    """Ajuste y validacion entran tal cual en `iter_batches` como `times` de train."""
    split = split_fold(_dataset(pd.Timestamp("2024-04-01", tz="UTC"), "1h"))
    for times in (split.fit_times, split.validation_times):
        batches = iter_batches(split.dataset, "train", lookback=1, batch_size=5000, times=times)
        assert [t for batch in batches for t in batch.times] == list(times)


def test_without_validation_the_fit_is_the_whole_train() -> None:
    """Con 0 meses la validacion queda vacia."""
    dataset = _dataset(pd.Timestamp("2024-04-01", tz="UTC"), "1h")
    split = split_fold(dataset, validation_months=0)
    assert split.fit_times.equals(dataset.times[dataset.decision_mask("train")])
    assert len(split.validation_times) == 0


@pytest.mark.parametrize("months", [-1, 12, 24])
def test_bad_validation_months(months: int) -> None:
    """Negativo, o tan largo que no queda ajuste."""
    dataset = _dataset(pd.Timestamp("2024-04-01", tz="UTC"), "1h")
    with pytest.raises(ValueError, match="validation_months"):
        split_fold(dataset, validation_months=months)


def test_negative_validation_months_fails_before_loading(loads: list) -> None:
    """No hace falta cargar un fold para saber que el argumento no vale."""
    with pytest.raises(ValueError, match="validation_months"):
        walk_forward("1h", validation_months=-1)
    assert not loads


@pytest.mark.parametrize(
    ("tests", "match"),
    [
        (["2025-10-01", "2026-01-01"], "reserva"),
        (["2024-01-01", "2024-02-01"], "trimestre"),
        (["2024-01-01", "no-es-fecha"], "no-es-fecha"),
        (["2024-04-01", "2024-01-01"], "orden"),
        (["2024-01-01", "2024-01-01"], "orden"),
        ([], "vacio"),
    ],
)
def test_bad_dates_fail_on_call_without_loading(loads: list, tests: list, match: str) -> None:
    """El error salta al llamar, no al pedir el primer fold."""
    with pytest.raises(ValueError, match=match):
        walk_forward("1h", tests=tests)
    assert not loads


def test_holdout_only_on_request(loads: list) -> None:
    """2025T4 acaba justo en la reserva y vale; 2026T1 solo con `allow_holdout`."""
    assert next(walk_forward("1h", tests=["2025-10-01"])).dataset.fold == "2025-10-01"
    split = next(walk_forward("1h", tests=["2026-01-01"], allow_holdout=True))
    assert split.dataset.fold == "2026-01-01"


def test_folds_load_on_demand_with_the_load_arguments(loads: list) -> None:
    """No se carga nada hasta pedirlo, y los argumentos llegan a la carga."""
    folds = walk_forward("1h", validation_months=1, base_dir="x", min_bar_valid_share=0.7)
    assert not loads
    first = next(folds)
    assert loads == [
        ("2023-01-01", "1h", {"allow_holdout": False, "base_dir": "x", "min_bar_valid_share": 0.7})
    ]
    assert first.validation_times[0] == pd.Timestamp("2022-12-01", tz="UTC")
    next(folds)
    assert [call[0] for call in loads] == ["2023-01-01", "2023-04-01"]


def test_previous_fold_is_freed_before_loading_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    """El generador no retiene el fold anterior si quien lo consume ya lo ha soltado."""
    loaded: list[weakref.ref] = []
    alive: list[bool] = []

    def fake(test_start: pd.Timestamp, horizon: str, **_: object) -> FoldDataset:
        gc.collect()
        alive.extend(ref() is not None for ref in loaded)
        dataset = _dataset(test_start, horizon)
        loaded.append(weakref.ref(dataset))
        return dataset

    monkeypatch.setattr(module, "load_fold_dataset", fake)
    for split in walk_forward("1h", tests=WALK_FORWARD_TESTS[:3]):
        del split
    assert alive == [False, False, False]


class _Read(Exception):
    """Marca que la carga ha llegado a leer datos."""


def _fail_on_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cualquier lectura de universo o de fold lanza `_Read`."""

    def read(*_: object, **__: object) -> None:
        raise _Read

    monkeypatch.setattr(dataset_module, "load_universe", read)
    monkeypatch.setattr(study_module, "load_fold_with_panel", read)


def test_load_blocks_the_holdout_before_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """2026 no se lee sin `allow_holdout`; 2025T4 y el permiso explicito si llegan a leer."""
    _fail_on_read(monkeypatch)
    holdout = pd.Timestamp("2026-01-01", tz="UTC")
    with pytest.raises(ValueError, match="reserva"):
        load_fold_dataset(holdout, "1h")
    with pytest.raises(_Read):
        load_fold_dataset(holdout, "1h", allow_holdout=True)
    with pytest.raises(_Read):
        load_fold_dataset(pd.Timestamp("2025-10-01", tz="UTC"), "1h")


def test_walk_forward_passes_the_holdout_permission_to_the_load(loads: list) -> None:
    """La carga recibe el mismo `allow_holdout` que `walk_forward`."""
    next(walk_forward("1h", tests=["2026-01-01"], allow_holdout=True))
    assert loads[0][2] == {"allow_holdout": True}


@pytest.mark.parametrize("months", [-1, 12, 1.5, 2.0, True, "2", None])
def test_validation_months_must_be_an_integer_in_range(loads: list, months: object) -> None:
    """Se rechaza al llamar, sin cargar nada."""
    with pytest.raises(ValueError, match="validation_months"):
        walk_forward("1h", validation_months=months)
    assert not loads


@pytest.mark.parametrize("months", [0, np.int64(2), 11])
def test_validation_months_accepts_integers(loads: list, months: int) -> None:
    """Valen los enteros de Python y de numpy en [0, 12)."""
    split = next(walk_forward("1h", validation_months=months))
    assert (len(split.validation_times) > 0) == (months > 0)


@pytest.mark.parametrize(
    ("horizon", "tests", "match"),
    [("2m", ["2024-01-01"], "horizon"), ("1h", "2024-01-01", "cadena")],
)
def test_bad_horizon_or_single_string_fail_on_call(
    loads: list, horizon: str, tests: object, match: str
) -> None:
    """Horizonte desconocido o una fecha suelta en `tests`."""
    with pytest.raises(ValueError, match=match):
        walk_forward(horizon, tests=tests)
    assert not loads


def test_tests_can_be_a_one_shot_iterable(loads: list) -> None:
    """Un generador se consume una sola vez y el error de orden sigue mostrando las fechas."""
    dates = ["2024-01-01", "2024-04-01"]
    folds = walk_forward("1h", tests=(date for date in dates))
    assert [split.dataset.fold for split in folds] == dates
    with pytest.raises(ValueError, match="2024-04-01"):
        walk_forward("1h", tests=(date for date in reversed(dates)))


def test_validation_does_not_change_the_dataset() -> None:
    """La validacion solo elige horas: residuos y respuesta son los del train completo."""
    dataset = _dataset(pd.Timestamp("2024-04-01", tz="UTC"), "1h")
    assert all(split_fold(dataset, validation_months=m).dataset is dataset for m in (0, 4))


def test_default_validation_is_the_last_two_months_of_train(loads: list) -> None:
    """Sin argumentos, `walk_forward` valida con los 2 meses anteriores al test."""
    split = next(walk_forward("1h"))
    assert split.validation_times[0] == split.dataset.test_start - pd.DateOffset(months=2)


def test_train_shorter_than_validation_raises() -> None:
    """Un train de 1 mes no deja ajuste con 2 meses de validacion."""
    start = pd.Timestamp("2024-04-01", tz="UTC")
    train_start = pd.Timestamp("2024-03-01", tz="UTC")
    end = pd.Timestamp("2024-07-01", tz="UTC")
    times = pd.date_range(train_start, end, freq="1h", inclusive="left")
    full = _dataset(start, "1h")
    short = FoldDataset(
        fold=full.fold,
        horizon="1h",
        symbols=("A",),
        features=("residual",),
        times=times.as_unit("ms"),
        x=np.zeros((len(times), 1, 1), dtype="float32"),
        y=np.zeros((len(times), 1)),
        train_start=train_start,
        test_start=start,
        test_end=end,
    )
    with pytest.raises(ValueError, match="no deja horas de ajuste"):
        split_fold(short)


def test_holdout_looks_at_the_end_of_the_test() -> None:
    """Un test que empieza antes de 2026 y acaba dentro tambien entra en la reserva."""
    start = pd.Timestamp("2025-12-01", tz="UTC")
    end = pd.Timestamp("2026-03-01", tz="UTC")
    with pytest.raises(ValueError, match="reserva"):
        check_holdout(start, end, False)
    check_holdout(start, end, True)
