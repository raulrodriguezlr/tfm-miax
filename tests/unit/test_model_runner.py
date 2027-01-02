"""Tests del recorrido comun y de la martingala (MIAX-103): folds sinteticos, sin cache real."""

from __future__ import annotations

import dataclasses
import gc
import weakref
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.models import (
    HORIZONS,
    MARTINGALE,
    FoldDataset,
    FoldSplit,
    decision_grid,
    load_predictions,
    predict_martingale,
    run_walk_forward,
    split_fold,
    target_frame,
    to_wide,
)
from miax.models import splits as splits_module
from miax.models.runner import check_run
from miax.utils import io as io_module
from miax.utils.folds import WALK_FORWARD_TESTS
from tests.unit.synthetic_fold import zero_fold

# En orden no alfabetico: detecta que alguien reordene las monedas.
COINS = ("CCC", "AAA", "BBB")
FOLD = "2024-04-01"
NAN = float("nan")


def coin_fold(test_start: pd.Timestamp, horizon: str, *, seed: int = 103) -> FoldDataset:
    """Fold de tres monedas con `x` e `y` aleatorios y huecos conocidos en `y`."""
    base = zero_fold(test_start, horizon)
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 0.01, (len(base.times), len(COINS)))
    first = int(base.times.searchsorted(base.test_start))
    y[:7, :] = NAN  # huecos del train: no cuentan en el test
    y[first : first + 5, 0] = NAN
    y[first + 10 : first + 13, 2] = NAN
    x = rng.normal(0.0, 1.0, (len(base.times), len(COINS), 1)).astype("float32")
    return dataclasses.replace(base, symbols=COINS, x=x, y=y)


N_HOLES = 8


@pytest.fixture(autouse=True)
def root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Lleva la raiz del repo a una carpeta temporal: ningun test escribe en `data/`."""
    monkeypatch.setattr(io_module, "REPO_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, dict]]:
    """Sustituye la carga por folds sinteticos y apunta cada llamada."""
    calls: list[tuple[str, str, dict]] = []

    def fake(test_start: pd.Timestamp, horizon: str, **kwargs: object) -> FoldDataset:
        calls.append((f"{test_start:%Y-%m-%d}", horizon, kwargs))
        return coin_fold(test_start, horizon)

    monkeypatch.setattr(splits_module, "load_fold_dataset", fake)
    return calls


def _files(root: Path) -> list[str]:
    """Parquet escritos bajo `root`, en rutas relativas."""
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*.parquet"))


def _run(predict: Callable = predict_martingale, **kwargs: object) -> pd.DataFrame:
    """`run_walk_forward` de un fold a 1h, con lo que se quiera cambiar."""
    args = {"model": MARTINGALE, "horizon": "1h", "tests": [FOLD], "predictions_dir": "preds"}
    return run_walk_forward(predict, **{**args, **kwargs})


@pytest.mark.parametrize("horizon", HORIZONS)
def test_martingale_is_zero_on_the_decision_grid(horizon: str) -> None:
    """Todo 0.0 float64 en las horas del test y las monedas en su orden, haya o no respuesta."""
    split = split_fold(coin_fold(pd.Timestamp(FOLD, tz="UTC"), horizon))
    pred = predict_martingale(split)
    assert pred.index.equals(decision_grid(FOLD, horizon))
    assert list(pred.columns) == list(COINS)
    assert (pred.dtypes == np.dtype("float64")).all()
    assert (pred.to_numpy() == 0.0).all()


@pytest.mark.parametrize("horizon", HORIZONS)
def test_martingale_saved_table_keeps_missing_answers(
    loads: list, root: Path, horizon: str
) -> None:
    """En la tabla guardada `y_pred` es 0 donde `y` es NaN, y `y_true` sigue NaN."""
    summary = _run(horizon=horizon)
    table = load_predictions(summary.loc[0, "path"])
    missing = table["y_true"].isna()
    assert int(missing.sum()) == N_HOLES
    assert (table.loc[missing, "y_pred"] == 0.0).all()
    assert (table["y_pred"] == 0.0).all()
    assert table["y_pred"].dtype == np.dtype("float64")


def test_martingale_ignores_every_input_and_answer() -> None:
    """Sin fuga: cambiar todos los `x` e `y` de train y test no cambia la prediccion."""
    start = pd.Timestamp(FOLD, tz="UTC")
    original = coin_fold(start, "1h")
    changed = dataclasses.replace(
        original, x=original.x * 50.0 + 3.0, y=np.nan_to_num(original.y, nan=1.0) * -9.0 + 2.0
    )
    pd.testing.assert_frame_equal(
        predict_martingale(split_fold(original)), predict_martingale(split_fold(changed))
    )


@pytest.mark.parametrize("horizon", HORIZONS)
def test_saved_answers_are_the_test_target(loads: list, root: Path, horizon: str) -> None:
    """Sin fuga: `y_true` es `target_frame` del test y sus horas no salen de la rejilla."""
    summary = _run(horizon=horizon)
    table = load_predictions(summary.loc[0, "path"])
    target = target_frame(coin_fold(pd.Timestamp(FOLD, tz="UTC"), horizon), "test")
    np.testing.assert_array_equal(table["y_true"].to_numpy(), target.to_numpy().ravel())
    wide = to_wide(table, "y_true")
    assert wide.index.equals(decision_grid(FOLD, horizon))
    assert list(wide.columns) == list(COINS)


@pytest.mark.parametrize("seed", [0, 7])
def test_one_file_per_fold_with_the_seed_in_table_and_path(
    loads: list, root: Path, seed: int
) -> None:
    """Un Parquet por fold en `{dir}/{model}/{horizon}/{fold}-s{seed}` con esa semilla."""
    tests = ["2024-01-01", FOLD]
    summary = _run(tests=tests, seed=seed)
    expected = [f"preds/{MARTINGALE}/1h/{fold}-s{seed}.parquet" for fold in tests]
    assert _files(root) == expected
    assert list(summary["path"]) == expected
    for fold, path in zip(tests, expected, strict=True):
        table = load_predictions(path)
        assert table["seed"].unique().tolist() == [seed]
        assert table["fold"].unique().tolist() == [fold]
        assert table["model"].unique().tolist() == [MARTINGALE]
        assert table["horizon"].unique().tolist() == ["1h"]


@pytest.mark.parametrize(("n_missing_pred", "value"), [(0, 0.0), (2, 0.5)])
def test_summary_counts(loads: list, root: Path, n_missing_pred: int, value: float) -> None:
    """El resumen cuenta monedas, horas, filas y huecos de respuesta y prediccion por separado."""

    def predict(split: FoldSplit) -> pd.DataFrame:
        pred = predict_martingale(split) + value
        pred.iloc[20 : 20 + n_missing_pred, 1] = NAN
        return pred

    summary = _run(predict, horizon="1h")
    n_times = 91 * 24 - 1  # abril a junio de 2024, menos la ultima hora
    assert len(summary) == 1
    row = summary.iloc[0].to_dict()
    assert row == {
        "fold": FOLD,
        "horizon": "1h",
        "n_symbols": 3,
        "n_times": n_times,
        "n_rows": 3 * n_times,
        "missing_true_share": pytest.approx(N_HOLES / (3 * n_times)),
        "missing_pred_share": pytest.approx(n_missing_pred / (3 * n_times)),
        "path": f"preds/{MARTINGALE}/1h/{FOLD}-s0.parquet",
    }


@pytest.mark.parametrize("horizon", ["15m", "1h"])
def test_same_seed_same_result(loads: list, root: Path, horizon: str) -> None:
    """Dos recorridos con la misma semilla dan la misma tabla y el mismo resumen."""

    def predict(split: FoldSplit) -> pd.DataFrame:
        noise = np.random.default_rng(11).normal(size=(len(split.test_times), len(COINS)))
        return predict_martingale(split) + noise

    first = _run(predict, horizon=horizon, seed=11, predictions_dir="a")
    second = _run(predict, horizon=horizon, seed=11, predictions_dir="b")
    pd.testing.assert_frame_equal(first.drop(columns="path"), second.drop(columns="path"))
    pd.testing.assert_frame_equal(
        load_predictions(first.loc[0, "path"]), load_predictions(second.loc[0, "path"])
    )


def test_load_arguments_reach_the_dataset_and_not_the_predictions(loads: list, root: Path) -> None:
    """`cache_dir`, `base_dir` y `features` van a la carga, no a la carpeta de predicciones."""
    kwargs = {"cache_dir": "panel_cache", "base_dir": "klines", "features": ("residual",)}
    _run(**kwargs)
    assert loads == [(FOLD, "1h", {"allow_holdout": False, **kwargs})]
    assert _files(root) == [f"preds/{MARTINGALE}/1h/{FOLD}-s0.parquet"]


def test_default_tests_are_the_twelve_folds(loads: list, root: Path) -> None:
    """Sin `tests` recorre los 12 folds de D-37, en orden."""
    summary = run_walk_forward(
        predict_martingale, model=MARTINGALE, horizon="1h", predictions_dir="preds"
    )
    assert list(summary["fold"]) == list(WALK_FORWARD_TESTS) == [call[0] for call in loads]
    assert len(_files(root)) == 12


def test_generator_of_tests_runs_all_folds(loads: list, root: Path) -> None:
    """Un generador de fechas se recorre entero aunque se valide antes."""
    summary = _run(tests=(t for t in ["2024-01-01", FOLD]))
    assert list(summary["fold"]) == ["2024-01-01", FOLD]


@pytest.mark.parametrize("horizon", ["15m", "1h"])
def test_no_two_folds_alive(monkeypatch: pytest.MonkeyPatch, horizon: str) -> None:
    """Al cargar un fold ya se han liberado el dataset y la prediccion anteriores."""
    refs: list[weakref.ref] = []
    alive: list[bool] = []

    def fake(test_start: pd.Timestamp, horizon: str, **_: object) -> FoldDataset:
        alive.extend(ref() is not None for ref in refs)
        dataset = coin_fold(test_start, horizon)
        refs.append(weakref.ref(dataset))
        return dataset

    def predict(split: FoldSplit) -> pd.DataFrame:
        pred = predict_martingale(split)
        refs.append(weakref.ref(pred))
        return pred

    monkeypatch.setattr(splits_module, "load_fold_dataset", fake)
    enabled = gc.isenabled()
    gc.disable()
    try:
        _run(predict, horizon=horizon, tests=WALK_FORWARD_TESTS[:3])
    finally:
        if enabled:
            gc.enable()
    # Antes del 2.o fold hay 2 referencias y antes del 3.o, 4: ninguna viva.
    assert alive == [False] * 6


def _drop_coin(pred: pd.DataFrame) -> pd.DataFrame:
    return pred.iloc[:, :-1]


def _swap_coins(pred: pd.DataFrame) -> pd.DataFrame:
    return pred[list(pred.columns[::-1])]


def _reverse_hours(pred: pd.DataFrame) -> pd.DataFrame:
    return pred.iloc[::-1]


def _drop_hour(pred: pd.DataFrame) -> pd.DataFrame:
    return pred.iloc[1:]


def _naive_hours(pred: pd.DataFrame) -> pd.DataFrame:
    return pred.set_axis(pred.index.tz_localize(None), axis=0)


def _plus_inf(pred: pd.DataFrame) -> pd.DataFrame:
    pred.iloc[3, 1] = np.inf
    return pred


def _minus_inf(pred: pd.DataFrame) -> pd.DataFrame:
    pred.iloc[-1, -1] = -np.inf
    return pred


@pytest.mark.parametrize(
    ("spoil", "match"),
    [
        (_drop_coin, "mismas filas y columnas"),
        (_swap_coins, "mismas filas y columnas"),
        (_reverse_hours, "mismas filas y columnas"),
        (_drop_hour, "mismas filas y columnas"),
        (_naive_hours, "mismas filas y columnas"),
        (_plus_inf, "infinitos"),
        (_minus_inf, "infinitos"),
        (lambda pred: pred.to_numpy(), "DataFrame, no ndarray"),
        (lambda pred: None, "DataFrame, no NoneType"),
        (lambda pred: pred.iloc[:, 0], "DataFrame, no Series"),
    ],
)
def test_bad_predictions_are_not_saved(
    loads: list, root: Path, spoil: Callable, match: str
) -> None:
    """Una salida desalineada, infinita o que no es DataFrame da `ValueError` y no se escribe."""
    with pytest.raises(ValueError, match=match):
        _run(lambda split: spoil(predict_martingale(split)))
    assert _files(root) == []


@pytest.mark.parametrize("function", ["check_run", "run_walk_forward"])
@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"model": "Bad-Name"}, "model"),
        ({"model": ""}, "model"),
        ({"model": "../fuera"}, "model"),
        ({"horizon": "2h"}, "horizon"),
        ({"seed": -1}, "seed"),
        ({"seed": 1.5}, "seed"),
        ({"tests": []}, "vacio"),
        ({"tests": [FOLD, "2024-01-01"]}, "orden"),
        ({"tests": [FOLD, FOLD]}, "orden"),
        ({"tests": FOLD}, "cadena"),
        ({"tests": ["2026-01-01"]}, "reserva"),
        ({"tests": ["2025-10-01", "2026-01-01"]}, "reserva"),
    ],
)
def test_bad_arguments_fail_before_loading(
    loads: list, root: Path, function: str, changes: dict, match: str
) -> None:
    """Los argumentos malos saltan sin cargar ningun fold ni escribir nada."""
    args = {"model": MARTINGALE, "horizon": "1h", "tests": [FOLD], "seed": 0, **changes}
    model, horizon = args.pop("model"), args.pop("horizon")
    with pytest.raises(ValueError, match=match):
        if function == "check_run":
            check_run(model, horizon, **args)
        else:
            run_walk_forward(
                predict_martingale, model=model, horizon=horizon, predictions_dir="p", **args
            )
    assert loads == [] and _files(root) == []


def test_generator_of_tests_with_bad_model_fails_before_loading(loads: list, root: Path) -> None:
    """Con un generador tambien se valida el modelo antes de cargar."""
    with pytest.raises(ValueError, match="model"):
        _run(model="Bad-Name", tests=(t for t in [FOLD]))
    assert loads == []


def test_check_run_returns_folds_without_loading_them(loads: list) -> None:
    """Validar no carga datos: los folds llegan al recorrer el resultado."""
    folds = check_run(MARTINGALE, "1h", tests=[FOLD])
    assert loads == []
    assert next(folds).dataset.fold == FOLD


def test_failure_in_second_fold_keeps_the_first(loads: list, root: Path) -> None:
    """Si falla el segundo fold, el primero queda guardado y el error se propaga."""

    def predict(split: FoldSplit) -> pd.DataFrame:
        if split.dataset.fold == FOLD:
            raise RuntimeError("fallo simulado")
        return predict_martingale(split)

    with pytest.raises(RuntimeError, match="fallo simulado"):
        _run(predict, tests=["2024-01-01", FOLD, "2024-07-01"])
    assert _files(root) == [f"preds/{MARTINGALE}/1h/2024-01-01-s0.parquet"]
    assert [call[0] for call in loads] == ["2024-01-01", FOLD]
    assert len(load_predictions(_files(root)[0])) > 0
