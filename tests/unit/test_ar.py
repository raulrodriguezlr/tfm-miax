"""Tests del baseline AR(p) por moneda (MIAX-104): datos sinteticos, sin red ni cache real."""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.models import FoldDataset, FoldSplit, load_predictions, predict_ar, split_fold
from miax.models import __main__ as cli
from miax.models import ar as ar_module
from miax.models import splits as splits_module
from miax.utils import io as io_module
from tests.unit.synthetic_fold import (
    TEST_START,
    altered,
    load_short,
    synthetic_data,
    write_cache,
    zero_fold,
)

COINS = ("CCC", "AAA", "BBB")
FOLD = "2024-04-01"
START = pd.Timestamp(FOLD, tz="UTC")
HOUR = pd.Timedelta(hours=1)
NAN = float("nan")
# Constante y coeficientes de r(t), r(t-1), r(t-2): distintos para que el orden importe.
CONST = 0.4
PHI = np.array([0.5, -0.3, 0.2])


class _ListHandler(logging.Handler):
    """Guarda los mensajes de aviso del AR."""

    def __init__(self) -> None:
        super().__init__()
        self.warnings: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Guarda el mensaje si es un aviso."""
        if record.levelno == logging.WARNING:
            self.warnings.append(record.getMessage())


@pytest.fixture
def logs() -> Iterator[_ListHandler]:
    """Engancha un handler al logger del AR mientras dura el test."""
    handler = _ListHandler()
    ar_module.logger.addHandler(handler)
    yield handler
    ar_module.logger.removeHandler(handler)


@pytest.fixture(autouse=True)
def root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Lleva la raiz del repo a una carpeta temporal: ningun test escribe en `data/`."""
    monkeypatch.setattr(io_module, "REPO_ROOT", tmp_path)
    return tmp_path


def _lagged_answer(r: np.ndarray) -> np.ndarray:
    """`CONST + PHI . (r(t), r(t-1), r(t-2))` por columna, con ceros antes del primer dato."""
    out = np.full(r.shape, CONST)
    for lag, phi in enumerate(PHI):
        shifted = np.zeros(r.shape)
        shifted[lag:] = r[: len(r) - lag]
        out += phi * shifted
    return out


def _fold(*, seed: int = 104, noise: float = 0.0, horizon: str = "1h") -> FoldDataset:
    """Fold de tres monedas con residuo aleatorio e `y` AR(3) conocida, mas ruido opcional."""
    base = zero_fold(START, horizon)
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (len(base.times), len(COINS), 1)).astype("float32")
    y = _lagged_answer(x[..., 0].astype("float64"))
    y += noise * rng.normal(0.0, 1.0, y.shape)
    return dataclasses.replace(base, symbols=COINS, x=x, y=y)


def _train_rows(split: FoldSplit) -> np.ndarray:
    """Posiciones de las horas de ajuste y validacion."""
    return split.dataset.times.get_indexer(split.fit_times.append(split.validation_times))


def _spy_fits(monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """Apunta el diseno y la respuesta de cada ajuste por minimos cuadrados."""
    fits: list[tuple[np.ndarray, np.ndarray]] = []
    real = np.linalg.lstsq

    def spy(a: np.ndarray, b: np.ndarray, **kwargs: object) -> tuple:
        fits.append((a.copy(), b.copy()))
        return real(a, b, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", spy)
    return fits


# --- Camino feliz ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", [3, 5])
def test_recovers_known_coefficients_in_lag_order(order: int) -> None:
    """Con `y` AR(3) sin ruido la prediccion es exacta, tambien en las primeras horas del test."""
    dataset = _fold()
    split = split_fold(dataset)
    pred = predict_ar(split, order=order)
    test = dataset.times.get_indexer(split.test_times)
    assert pred.index.equals(split.test_times)
    assert list(pred.columns) == list(COINS)
    assert pred.columns.name == "symbol"
    assert (pred.dtypes == np.dtype("float64")).all()
    np.testing.assert_allclose(pred.to_numpy(), dataset.y[test], atol=1e-9)


def test_design_columns_go_from_newest_to_oldest_lag(monkeypatch: pytest.MonkeyPatch) -> None:
    """El diseno es `[1, r(t), r(t-1), r(t-2)]`; la prediccion sola no distingue el orden."""
    dataset = _fold()
    split = split_fold(dataset)
    rows = _train_rows(split)
    rows = rows[rows >= 2]
    fits = _spy_fits(monkeypatch)
    predict_ar(split, order=3)
    assert len(fits) == len(COINS)
    for j, (design, answer) in enumerate(list(fits)):
        r = dataset.x[:, j, 0].astype("float64")
        expected = np.column_stack([np.ones(len(rows)), r[rows], r[rows - 1], r[rows - 2]])
        np.testing.assert_array_equal(design, expected)
        np.testing.assert_array_equal(answer, dataset.y[rows, j])
        coef = np.linalg.lstsq(design, answer, rcond=None)[0]
        np.testing.assert_allclose(coef, [CONST, *PHI], atol=1e-9)


def test_too_short_order_does_not_recover_the_series() -> None:
    """Control del test anterior: con `order=2` falta el tercer retardo y la prediccion falla."""
    dataset = _fold()
    split = split_fold(dataset)
    test = dataset.times.get_indexer(split.test_times)
    error = np.abs(predict_ar(split, order=2).to_numpy() - dataset.y[test])
    assert error.mean() > 0.05


def test_simulated_ar_process_is_recovered() -> None:
    """Sobre un AR(2) simulado (`y(t) = r(t+1)`) la prediccion se acerca a la media teorica."""
    base = zero_fold(START, "1h")
    rng = np.random.default_rng(7)
    r = np.zeros(len(base.times) + 1)
    for t in range(2, len(r)):
        r[t] = 0.5 * r[t - 1] - 0.3 * r[t - 2] + rng.normal()
    x = r[:-1].astype("float32").reshape(-1, 1, 1)
    dataset = dataclasses.replace(base, x=x, y=r[1:].reshape(-1, 1))
    split = split_fold(dataset)
    test = dataset.times.get_indexer(split.test_times)
    expected = 0.5 * r[test] - 0.3 * r[test - 1]
    np.testing.assert_allclose(predict_ar(split, order=2)["A"], expected, atol=0.1)


def test_uses_the_residual_column_wherever_it_is() -> None:
    """Con otra feature delante, el AR sigue usando solo `residual`."""
    dataset = _fold(noise=0.1)
    other = np.random.default_rng(1).normal(size=dataset.x.shape).astype("float32")
    wider = dataclasses.replace(
        dataset,
        features=("realized_vol", "residual"),
        x=np.concatenate([other, dataset.x], axis=2),
    )
    pd.testing.assert_frame_equal(predict_ar(split_fold(dataset)), predict_ar(split_fold(wider)))


def test_each_coin_is_fitted_alone() -> None:
    """Un solo activo da lo mismo que esa columna dentro del fold de tres."""
    dataset = _fold(noise=0.1)
    alone = dataclasses.replace(dataset, symbols=("AAA",), x=dataset.x[:, 1:2], y=dataset.y[:, 1:2])
    pd.testing.assert_frame_equal(
        predict_ar(split_fold(alone)), predict_ar(split_fold(dataset))[["AAA"]]
    )


def test_coins_without_temporal_overlap() -> None:
    """Dos monedas con datos en tramos disjuntos del train se ajustan cada una con el suyo."""
    dataset = _fold()
    x, y = dataset.x.copy(), dataset.y.copy()
    middle = len(dataset.times) // 3
    first_test = int(dataset.times.get_loc(START))
    x[middle:first_test, 0], y[middle:first_test, 0] = NAN, NAN
    x[:middle, 1], y[:middle, 1] = NAN, NAN
    # Las dos primeras respuestas del segundo tramo dependen de retardos que ya son huecos.
    y[middle : middle + 2, 1] = NAN
    pred = predict_ar(split_fold(dataclasses.replace(dataset, x=x, y=y)))
    assert np.isfinite(pred.to_numpy()).all()
    test = dataset.times.get_indexer(pred.index)
    # Pasadas las primeras horas, los retardos ya son todos de test y no tocan los huecos.
    np.testing.assert_allclose(pred.to_numpy()[5:], dataset.y[test][5:], atol=1e-6)


def test_same_input_same_output_and_input_untouched() -> None:
    """Determinismo: dos llamadas dan lo mismo y el dataset no cambia."""
    dataset = _fold(noise=0.1)
    x, y = dataset.x.copy(), dataset.y.copy()
    split = split_fold(dataset)
    pd.testing.assert_frame_equal(predict_ar(split), predict_ar(split), check_exact=True)
    np.testing.assert_array_equal(dataset.x, x)
    np.testing.assert_array_equal(dataset.y, y)


# --- Fuga de datos --------------------------------------------------------------------------


def test_fit_and_prediction_ignore_every_answer_outside_train() -> None:
    """Sin fuga: cambiar `y` de test y de las franjas purgadas no cambia nada."""
    dataset = _fold(noise=0.1)
    split = split_fold(dataset)
    outside = np.ones(len(dataset.times), dtype=bool)
    outside[_train_rows(split)] = False
    # La hora anterior a test_start tiene como respuesta el primer residuo del test.
    assert outside[dataset.times.get_loc(START - HOUR)]
    y = dataset.y.copy()
    y[outside] = y[outside] * -50.0 + 9.0
    changed = split_fold(dataclasses.replace(dataset, y=y))
    pd.testing.assert_frame_equal(predict_ar(split), predict_ar(changed), check_exact=True)


def test_prediction_does_change_with_train_answers() -> None:
    """Control: las `y` de train si entran en el ajuste, hasta la ultima hora de validacion."""
    dataset = _fold(noise=0.1)
    split = split_fold(dataset)
    y = dataset.y.copy()
    y[_train_rows(split)[-1]] += 1000.0
    changed = split_fold(dataclasses.replace(dataset, y=y))
    assert not np.allclose(predict_ar(split), predict_ar(changed))


def test_fit_ignores_every_test_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin fuga: cambiar todas las entradas desde test_start deja igual diseno y respuesta."""
    dataset = _fold(noise=0.1)
    x = dataset.x.copy()
    first = int(dataset.times.get_loc(START))
    x[first:] = x[first:] * 30.0 + 5.0
    fits = _spy_fits(monkeypatch)
    predict_ar(split_fold(dataset))
    predict_ar(split_fold(dataclasses.replace(dataset, x=x)))
    assert len(fits) == 2 * len(COINS)
    for before, after in zip(fits[: len(COINS)], fits[len(COINS) :], strict=True):
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])


@pytest.mark.parametrize("offset", [0, 1, 500])
def test_prediction_at_t_ignores_inputs_and_answers_after_t(offset: int) -> None:
    """Sin fuga: alterar `x` posterior a t e `y` desde t no cambia las predicciones hasta t."""
    dataset = _fold(noise=0.1)
    split = split_fold(dataset)
    cut = int(dataset.times.get_loc(split.test_times[offset]))
    x, y = dataset.x.copy(), dataset.y.copy()
    x[cut + 1 :] = x[cut + 1 :] * -20.0 + 7.0
    y[cut:] = y[cut:] * -20.0 + 7.0
    changed = split_fold(dataclasses.replace(dataset, x=x, y=y))
    before, after = predict_ar(split), predict_ar(changed)
    pd.testing.assert_frame_equal(
        before.iloc[: offset + 1], after.iloc[: offset + 1], check_exact=True
    )
    # Control: despues de t si cambian.
    assert not np.allclose(before.iloc[offset + 1 :], after.iloc[offset + 1 :])


@pytest.mark.parametrize("hours", [0, 7])
def test_real_dataset_ignores_candles_after_t(tmp_path: Path, hours: int) -> None:
    """Sin fuga con el cargador real: alterar las velas desde `cut` no cambia nada hasta `cut`."""
    data = synthetic_data()
    cut = TEST_START + pd.Timedelta(hours=hours)

    def run(name: str, candles: dict) -> pd.DataFrame:
        dataset = load_short(write_cache(tmp_path / name, candles), "15m")
        return predict_ar(split_fold(dataset, validation_months=0), order=3, min_obs=50)

    before, after = run("before", data), run("after", altered(data, cut))
    past = before.index <= cut
    assert past.any() and np.isfinite(before.to_numpy()).all()
    pd.testing.assert_frame_equal(before[past], after[past], check_exact=True)
    assert not np.allclose(before[~past], after[~past])


# --- Casos borde ----------------------------------------------------------------------------


def _with_rows(n_rows: int) -> FoldDataset:
    """Fold en el que la primera moneda solo tiene `n_rows` respuestas en train."""
    dataset = _fold(noise=0.1)
    rows = _train_rows(split_fold(dataset))
    y = dataset.y.copy()
    y[rows[100 + n_rows :], 0] = NAN
    y[: rows[100], 0] = NAN
    return dataclasses.replace(dataset, y=y)


@pytest.mark.parametrize(("n_rows", "is_nan"), [(199, True), (200, False)])
def test_min_obs_limit(logs: _ListHandler, n_rows: int, is_nan: bool) -> None:
    """Con menos de `min_obs` filas la columna queda a NaN con aviso; con justo `min_obs`, no."""
    pred = predict_ar(split_fold(_with_rows(n_rows)), min_obs=200)
    assert pred["CCC"].isna().all() == is_nan
    assert np.isfinite(pred[["AAA", "BBB"]].to_numpy()).all()
    assert len(logs.warnings) == int(is_nan)
    if is_nan:
        assert "CCC" in logs.warnings[0] and f"{n_rows} filas" in logs.warnings[0]


def test_default_min_obs_is_1000(logs: _ListHandler) -> None:
    """Por defecto 999 filas no bastan."""
    assert predict_ar(split_fold(_with_rows(999)))["CCC"].isna().all()
    assert np.isfinite(predict_ar(split_fold(_with_rows(1000)))["CCC"]).all()


@pytest.mark.parametrize(("n_rows", "is_nan"), [(5, True), (6, False)])
def test_needs_more_rows_than_coefficients(n_rows: int, is_nan: bool) -> None:
    """Aunque `min_obs=1`, un AR(5) con constante pide al menos 6 filas."""
    pred = predict_ar(split_fold(_with_rows(n_rows)), order=5, min_obs=1)
    assert pred["CCC"].isna().all() == is_nan


@pytest.mark.parametrize(("array", "value"), [("x", NAN), ("x", 2.5), ("y", NAN), ("y", 2.5)])
def test_empty_or_flat_series_is_nan_with_warning(
    logs: _ListHandler, array: str, value: float
) -> None:
    """Una moneda sin datos o sin varianza en entradas o respuesta queda a NaN con aviso."""
    dataset = _fold(noise=0.1)
    changed = getattr(dataset, array).copy()
    changed[:, 0] = value
    pred = predict_ar(split_fold(dataclasses.replace(dataset, **{array: changed})))
    assert pred["CCC"].isna().all()
    assert np.isfinite(pred[["AAA", "BBB"]].to_numpy()).all()
    assert len(logs.warnings) == 1 and "CCC" in logs.warnings[0]


def test_all_coins_empty(logs: _ListHandler) -> None:
    """Todo NaN: tabla entera a NaN y un aviso por moneda."""
    dataset = _fold()
    empty = dataclasses.replace(
        dataset, x=np.full_like(dataset.x, NAN), y=np.full_like(dataset.y, NAN)
    )
    assert predict_ar(split_fold(empty)).isna().all().all()
    assert len(logs.warnings) == len(COINS)


@pytest.mark.parametrize("order", [9_000, 20_000])
def test_order_longer_than_the_data(logs: _ListHandler, order: int) -> None:
    """Una ventana mas larga que el train o que toda la rejilla da NaN con aviso, sin romper."""
    split = split_fold(_fold())
    assert order > len(_train_rows(split))
    pred = predict_ar(split, order=order)
    assert pred.shape == (len(split.test_times), len(COINS))
    assert pred.isna().all().all()
    assert len(logs.warnings) == len(COINS)


def test_input_holes_count_as_zero() -> None:
    """Un hueco de entrada en train o test predice lo mismo que un 0, sin NaN."""
    dataset = _fold(noise=0.1)
    first = int(dataset.times.get_loc(START))
    holes, zeros = dataset.x.copy(), dataset.x.copy()
    for x, value in ((holes, NAN), (zeros, 0.0)):
        x[500:520, 0] = value
        x[first - 2 : first + 3, 1] = value
        x[first + 50, 2] = value
    pred = predict_ar(split_fold(dataclasses.replace(dataset, x=holes)))
    assert np.isfinite(pred.to_numpy()).all()
    pd.testing.assert_frame_equal(
        pred, predict_ar(split_fold(dataclasses.replace(dataset, x=zeros))), check_exact=True
    )


@pytest.mark.parametrize("kwargs", [{"order": 0}, {"order": -1}, {"min_obs": 0}])
def test_bad_arguments_raise(kwargs: dict) -> None:
    """`order` y `min_obs` deben ser >= 1."""
    with pytest.raises(ValueError, match="order y min_obs"):
        predict_ar(split_fold(_fold()), **kwargs)


def test_missing_residual_feature_raises() -> None:
    """Sin la feature `residual` no hay AR."""
    dataset = dataclasses.replace(_fold(), features=("realized_vol",))
    with pytest.raises(ValueError, match="residual"):
        predict_ar(split_fold(dataset))


# --- CLI ------------------------------------------------------------------------------------


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[functools.partial, dict]]:
    """Sustituye `run_walk_forward` y apunta cada llamada."""
    calls: list[tuple[functools.partial, dict]] = []

    def fake(predict: functools.partial, **kwargs: object) -> pd.DataFrame:
        calls.append((predict, kwargs))
        return pd.DataFrame()

    monkeypatch.setattr(cli, "run_walk_forward", fake)
    return calls


@pytest.mark.parametrize("value", ["0", "-1", "2.5", "abc"])
def test_cli_bad_order_returns_two(runs: list, value: str) -> None:
    """Un `--order` no valido sale con 2 sin recorrer nada."""
    assert cli.main(["ar", "--order", value]) == 2
    assert runs == []


@pytest.mark.parametrize(("argv", "order"), [([], 5), (["--order", "3"], 3)])
def test_cli_order_reaches_predict_ar(
    monkeypatch: pytest.MonkeyPatch, runs: list, argv: list, order: int
) -> None:
    """`--order` llega a `predict_ar`, con modelo `ar` y solo el residuo."""
    seen: list[int] = []
    monkeypatch.setattr(cli, "predict_ar", lambda split, *, order: seen.append(order))
    assert cli.main(["ar", "--horizons", "1h", *argv]) == 0
    ((predict, kwargs),) = runs
    predict(None)
    assert seen == [order]
    assert kwargs["model"] == "ar"
    assert kwargs["features"] == ("residual",)


def test_cli_end_to_end(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """`ar` carga el fold, ajusta, predice y guarda el Parquet con las predicciones exactas."""
    calls: list[dict] = []

    def fake(test_start: pd.Timestamp, horizon: str, **kwargs: object) -> FoldDataset:
        calls.append(kwargs)
        return _fold(horizon=horizon)

    monkeypatch.setattr(splits_module, "load_fold_dataset", fake)
    argv = ["ar", "--horizons", "1h", "--tests", FOLD, "--order", "3"]
    assert cli.main(argv) == 0
    assert calls == [{"allow_holdout": False, "features": ("residual",)}]
    path = root / f"data/processed/predictions/ar/1h/{FOLD}-s0.parquet"
    table = load_predictions(path)
    assert table["model"].unique().tolist() == ["ar"]
    answered = table["y_true"].notna()
    assert answered.any()
    np.testing.assert_allclose(
        table.loc[answered, "y_pred"], table.loc[answered, "y_true"], atol=1e-9
    )
    first = table.copy()
    assert cli.main(argv) == 0
    pd.testing.assert_frame_equal(first, load_predictions(path), check_exact=True)
