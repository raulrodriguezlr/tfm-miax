"""Tests de la purga entre tramos (MIAX-132): folds sinteticos, sin red ni cache real."""

from __future__ import annotations

import dataclasses
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.eval import beta_study as study_module
from miax.ingest.klines import interval_ms
from miax.models import (
    HORIZONS,
    FoldDataset,
    FoldSplit,
    check_no_overlap,
    decision_grid,
    iter_batches,
    load_fold_dataset,
    split_fold,
    target_frame,
)
from miax.models import dataset as dataset_module
from miax.utils.folds import DEFAULT_PURGE
from tests.unit.synthetic_fold import (
    ONE_MIN,
    TEST_START,
    altered,
    load_short,
    step_of,
    synthetic_data,
    write_cache,
    zero_fold,
)

HOUR = pd.Timedelta(hours=1)
NO_PURGE = pd.Timedelta(0)
VALIDATION_START = pd.Timestamp("2024-02-01", tz="UTC")
# La fila `t` cierra en `t`: la de test_start, que ya es test, usa la vela que abre un minuto antes.
FIRST_TEST_CANDLE = TEST_START - ONE_MIN


@pytest.fixture(scope="module")
def folds() -> dict[str, FoldDataset]:
    """Un fold de 12 + 3 meses a ceros por horizonte."""
    return {horizon: zero_fold(TEST_START, horizon) for horizon in HORIZONS}


@pytest.fixture(scope="module")
def contaminated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple]:
    """Por horizonte, el dataset limpio y el que tiene basura desde la primera fila de test."""
    data = synthetic_data()
    clean = write_cache(tmp_path_factory.mktemp("clean"), data)
    dirty = write_cache(tmp_path_factory.mktemp("dirty"), altered(data, FIRST_TEST_CANDLE))
    return {h: (load_short(clean, h), load_short(dirty, h)) for h in HORIZONS}


def _train(dataset: FoldDataset) -> pd.DatetimeIndex:
    return dataset.times[dataset.decision_mask("train")]


def _assert_uncontaminated(before: FoldDataset, after: FoldDataset, mask: np.ndarray) -> None:
    """Ni `x` ni `y` de las muestras de `mask` cambian, y las de test si."""
    np.testing.assert_array_equal(before.x[mask], after.x[mask])
    np.testing.assert_array_equal(before.y[mask], after.y[mask])
    test = before.decision_mask("test")
    assert not np.array_equal(before.x[test], after.x[test], equal_nan=True)
    assert not np.array_equal(before.y[test], after.y[test], equal_nan=True)


def test_default_purge_is_the_longest_horizon() -> None:
    """La purga por defecto se ata a los horizontes de D-04."""
    assert DEFAULT_PURGE == max(pd.Timedelta(interval_ms(h), "ms") for h in HORIZONS)


@pytest.mark.parametrize(
    ("horizon", "fit_end", "train_end", "removed"),
    [
        ("1m", "2024-01-31 22:59", "2024-03-31 22:59", 59),
        ("5m", "2024-01-31 22:55", "2024-03-31 22:55", 11),
        ("15m", "2024-01-31 22:45", "2024-03-31 22:45", 3),
        ("1h", "2024-01-31 22:00", "2024-03-31 22:00", 0),
    ],
)
def test_last_hours_and_removed_samples(
    folds: dict[str, FoldDataset], horizon: str, fit_end: str, train_end: str, removed: int
) -> None:
    """Ultima hora de ajuste y de train a mano, y muestras de mas que quita la purga por corte."""
    dataset = folds[horizon]
    split = split_fold(dataset)
    assert split.fit_times[-1] == pd.Timestamp(fit_end, tz="UTC")
    assert split.validation_times[-1] == pd.Timestamp(train_end, tz="UTC")
    assert _train(dataset)[-1] == pd.Timestamp(train_end, tz="UTC")
    without = split_fold(dataclasses.replace(dataset, purge=NO_PURGE))
    assert len(without.fit_times) - len(split.fit_times) == removed
    assert len(without.validation_times) - len(split.validation_times) == removed


@pytest.mark.parametrize("horizon", HORIZONS)
def test_the_stretch_is_the_same_for_every_horizon(
    folds: dict[str, FoldDataset], horizon: str
) -> None:
    """El train es exactamente lo anterior a una hora antes del corte."""
    dataset = folds[horizon]
    assert _train(dataset).equals(dataset.times[dataset.times < TEST_START - HOUR])
    split = split_fold(dataset)
    assert split.fit_times.equals(dataset.times[dataset.times < VALIDATION_START - HOUR])


@pytest.mark.parametrize("horizon", HORIZONS)
def test_longer_purge_removes_exactly_what_it_touches(
    folds: dict[str, FoldDataset], horizon: str
) -> None:
    """Con 3 h salen las barras de 2 h mas, en ajuste y en train."""
    longer = dataclasses.replace(folds[horizon], purge=3 * HOUR)
    split = split_fold(longer)
    assert _train(longer).equals(longer.times[longer.times < TEST_START - 3 * HOUR])
    assert split.fit_times.equals(longer.times[longer.times < VALIDATION_START - 3 * HOUR])
    assert len(_train(folds[horizon])) - len(_train(longer)) == 2 * HOUR / step_of(horizon)


def test_purge_shorter_than_the_horizon_changes_nothing(folds: dict[str, FoldDataset]) -> None:
    """Manda `H`: con 0 o 30 min a 1 h sale lo mismo y la respuesta no llega al corte."""
    expected = _train(folds["1h"])
    for purge in (NO_PURGE, HOUR / 2):
        dataset = dataclasses.replace(folds["1h"], purge=purge)
        assert _train(dataset).equals(expected)
        assert _train(dataset)[-1] + HOUR < TEST_START


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("purge", [NO_PURGE, DEFAULT_PURGE, pd.Timedelta(days=30)])
def test_the_test_loses_nothing(
    folds: dict[str, FoldDataset], horizon: str, purge: pd.Timedelta
) -> None:
    """La purga quita train, nunca test."""
    dataset = dataclasses.replace(folds[horizon], purge=purge)
    grid = decision_grid(dataset.fold, horizon)
    assert dataset.times[dataset.decision_mask("test")].equals(grid)


def test_loader_and_target_frame_use_the_dataset_purge(folds: dict[str, FoldDataset]) -> None:
    """Una hora purgada no se puede pedir al cargador ni sale en `target_frame`."""
    purged = pd.DatetimeIndex([TEST_START - HOUR / 2])
    with pytest.raises(ValueError, match="no son de train"):
        iter_batches(folds["5m"], "train", lookback=1, batch_size=1, times=purged)
    assert not target_frame(folds["5m"], "train").index.isin(purged).any()
    free = dataclasses.replace(folds["5m"], purge=NO_PURGE)
    batch = next(iter_batches(free, "train", lookback=1, batch_size=1, times=purged))
    assert batch.times.equals(purged.as_unit("ms"))
    assert target_frame(free, "train").index.isin(purged).any()


# --- contaminacion ------------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", HORIZONS)
def test_garbage_in_test_does_not_reach_fit_or_validation(
    contaminated: dict[str, tuple], horizon: str
) -> None:
    """Con basura en precios y volumenes del test, el train (ajuste y validacion) no cambia."""
    before, after = contaminated[horizon]
    split = split_fold(before, validation_months=0)
    assert split.fit_times.equals(_train(before))
    _assert_uncontaminated(before, after, before.decision_mask("train"))
    # Sin purga: la hora de margen no tapa una fuga menor de 1 h.
    unpurged = dataclasses.replace(before, purge=NO_PURGE)
    _assert_uncontaminated(before, after, unpurged.decision_mask("train"))


@pytest.mark.parametrize("horizon", HORIZONS)
def test_contamination_check_catches_a_mask_without_horizon(
    contaminated: dict[str, tuple], horizon: str
) -> None:
    """Control: con `t < test_start`, sin `H`, la respuesta usa la fila de test y se detecta."""
    before, after = contaminated[horizon]
    with pytest.raises(AssertionError):
        _assert_uncontaminated(before, after, np.asarray(before.times < TEST_START))


# --- check_no_overlap ---------------------------------------------------------------------------


def _add(times: pd.DatetimeIndex, *moments: pd.Timestamp) -> pd.DatetimeIndex:
    return times.append(pd.DatetimeIndex(moments).as_unit("ms"))


@pytest.mark.parametrize(
    ("part", "moment", "match"),
    [
        # La respuesta llega justo a validation_start.
        ("fit_times", VALIDATION_START - HOUR, "ajuste"),
        # Solape: una hora de validacion metida tambien en el ajuste.
        ("fit_times", VALIDATION_START, "ajuste"),
        ("validation_times", TEST_START - HOUR, "test"),
        ("validation_times", TEST_START, "test"),
    ],
)
def test_check_no_overlap_catches_bad_splits(
    folds: dict[str, FoldDataset], part: str, moment: pd.Timestamp, match: str
) -> None:
    """Cada regla salta con una sola hora mal puesta; el reparto bueno pasa."""
    split = split_fold(folds["5m"])
    check_no_overlap(split)
    bad = split._replace(**{part: _add(getattr(split, part), moment)})
    with pytest.raises(ValueError, match=match):
        check_no_overlap(bad)


def test_check_no_overlap_without_validation(folds: dict[str, FoldDataset]) -> None:
    """Sin validacion se sigue vigilando el ajuste contra el test."""
    split = split_fold(folds["5m"], validation_months=0)
    bad = split._replace(fit_times=_add(split.fit_times, TEST_START - HOUR))
    with pytest.raises(ValueError, match="train"):
        check_no_overlap(bad)


def test_check_no_overlap_looks_at_test_start(folds: dict[str, FoldDataset]) -> None:
    """Un test recortado por delante no deja que el train llegue a `test_start`."""
    split = split_fold(folds["5m"])
    late = split.test_times[split.test_times >= TEST_START + 24 * HOUR]
    check_no_overlap(split._replace(test_times=late))
    bad = split._replace(
        validation_times=_add(split.validation_times, TEST_START - HOUR), test_times=late
    )
    with pytest.raises(ValueError, match="train"):
        check_no_overlap(bad)


@pytest.mark.parametrize("months", [0, 2])
def test_check_no_overlap_looks_at_test_times(folds: dict[str, FoldDataset], months: int) -> None:
    """Una hora de test anterior a `test_start`, dentro del train, tambien salta."""
    split = split_fold(folds["5m"], validation_months=months)
    last = split.validation_times[-1] if months else split.fit_times[-1]
    bad = split._replace(test_times=_add(split.test_times, last))
    with pytest.raises(ValueError, match="train"):
        check_no_overlap(bad)


def test_split_fold_rejects_an_empty_validation(folds: dict[str, FoldDataset]) -> None:
    """Una purga de 60 dias se come los 2 meses de validacion de 2024T2."""
    dataset = dataclasses.replace(folds["1h"], purge=pd.Timedelta(days=60))
    with pytest.raises(ValueError, match="no deja horas de validacion"):
        split_fold(dataset, validation_months=2)
    assert len(split_fold(dataset, validation_months=0).fit_times)


@pytest.mark.parametrize(("horizon", "purge"), [("1m", HOUR), ("1h", NO_PURGE)])
def test_check_no_overlap_uses_the_larger_of_horizon_and_purge(
    folds: dict[str, FoldDataset], horizon: str, purge: pd.Timedelta
) -> None:
    """A 1 min manda la purga y con purga 0 manda `H`."""
    dataset = dataclasses.replace(folds[horizon], purge=purge)
    last = TEST_START - HOUR
    split = FoldSplit(
        dataset=dataset,
        fit_times=dataset.times[dataset.times <= last],
        validation_times=dataset.times[:0],
        test_times=dataset.times[dataset.times >= TEST_START],
    )
    with pytest.raises(ValueError, match="train"):
        check_no_overlap(split)


@pytest.mark.parametrize("months", [0, 2])
def test_split_fold_calls_the_check(
    folds: dict[str, FoldDataset], monkeypatch: pytest.MonkeyPatch, months: int
) -> None:
    """Si la regla pierde la franja, `split_fold` falla en vez de repartir."""
    monkeypatch.setattr(FoldDataset, "ends_before", lambda self, cut: np.asarray(self.times < cut))
    with pytest.raises(ValueError, match="llega"):
        split_fold(folds["5m"], validation_months=months)


# --- argumentos ---------------------------------------------------------------------------------


@pytest.mark.parametrize("purge", [-ONE_MIN, pd.NaT, None, "1h", 3600, datetime.timedelta(hours=1)])
def test_bad_purge(
    folds: dict[str, FoldDataset], monkeypatch: pytest.MonkeyPatch, purge: object
) -> None:
    """No vale en el dataset ni en la carga, que falla antes de leer nada."""
    with pytest.raises(ValueError, match="purge"):
        dataclasses.replace(folds["1h"], purge=purge)

    def read(*_: object, **__: object) -> None:
        raise AssertionError("se han leido datos")

    monkeypatch.setattr(dataset_module, "load_universe", read)
    monkeypatch.setattr(study_module, "load_fold_with_panel", read)
    with pytest.raises(ValueError, match="purge"):
        load_fold_dataset(TEST_START, "1h", purge=purge)


def test_load_passes_the_purge_to_the_dataset(tmp_path: Path) -> None:
    """La purga pedida a la carga es la que queda en el dataset."""
    cache = write_cache(tmp_path, synthetic_data())
    assert load_short(cache, "1h", purge=3 * HOUR).purge == 3 * HOUR
