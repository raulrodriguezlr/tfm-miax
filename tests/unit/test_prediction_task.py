"""Tarea de prediccion (MIAX-101): objetivo sin fuga, contrato de la tabla y fichero."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.graph import INTERVALS, METHODS
from miax.models import (
    ECONOMIC_HORIZONS,
    GRAPH_FOR_HORIZON,
    HORIZONS,
    PREDICTION_COLUMNS,
    PRIMARY_HORIZON,
    build_predictions,
    decision_grid,
    forward_target,
    load_predictions,
    prediction_path,
    save_predictions,
    to_wide,
    validate_predictions,
)

SYMBOLS = ["ETHUSDT", "BTCUSDT", "SOLUSDT"]
FOLD = "2025-01-01"
Change = Callable[[pd.DataFrame], pd.DataFrame]


def _wide(
    start: str = "2025-01-01", periods: int = 6, freq: str = "5min", seed: int = 0
) -> pd.DataFrame:
    index = pd.date_range(start, periods=periods, freq=freq, tz="UTC").as_unit("ms")
    values = np.random.default_rng(seed).normal(size=(periods, len(SYMBOLS)))
    return pd.DataFrame(values, index=index, columns=SYMBOLS)


def _grid(seed: int = 0, fold: str = FOLD, horizon: str = "1h") -> pd.DataFrame:
    """Tabla ancha con todas las horas de decision del fold."""
    index = decision_grid(fold, horizon)
    values = np.random.default_rng(seed).normal(size=(len(index), len(SYMBOLS)))
    return pd.DataFrame(values, index=index, columns=SYMBOLS)


def _table(**kwargs: object) -> pd.DataFrame:
    args = {"fold": FOLD, "model": "martingale", "horizon": "1h"} | kwargs
    return build_predictions(_grid(seed=1), _grid(seed=2), **args)


def test_constants_match_graph_contract() -> None:
    """Los grafos de cada horizonte existen en el contrato B -> C."""
    assert set(GRAPH_FOR_HORIZON) == set(HORIZONS)
    assert all(m in METHODS and i in INTERVALS for m, i in GRAPH_FOR_HORIZON.values())
    assert PRIMARY_HORIZON in HORIZONS
    assert set(ECONOMIC_HORIZONS) <= set(HORIZONS)


@pytest.mark.parametrize(("horizon", "freq"), [("1m", "1min"), ("5m", "5min"), ("1h", "1h")])
def test_forward_target_takes_next_bar(horizon: str, freq: str) -> None:
    """El objetivo en t es el residuo de t + H."""
    residuals = _wide(periods=4, freq=freq)
    residuals.iloc[2, 0] = np.nan
    target = forward_target(residuals, horizon)
    expected = pd.DataFrame(residuals.to_numpy()[1:], index=residuals.index[:-1], columns=SYMBOLS)
    pd.testing.assert_frame_equal(target, expected)


def test_forward_target_only_uses_bar_t_plus_h() -> None:
    """Antifuga: y(t) ignora todo hasta t y depende de t + H."""
    residuals = _wide(periods=8)
    base = forward_target(residuals, "5m")
    t = 3
    past = residuals.copy()
    past.iloc[: t + 1] += 100.0
    pd.testing.assert_series_equal(forward_target(past, "5m").iloc[t], base.iloc[t])
    future = residuals.copy()
    future.iloc[t + 1] += 100.0
    assert (forward_target(future, "5m").iloc[t] != base.iloc[t]).all()


@pytest.mark.parametrize(
    ("residuals", "horizon", "message"),
    [
        (_wide().drop(_wide().index[2]), "5m", "contigua"),
        (_wide(), "15m", "contigua"),
        (_wide().iloc[::-1], "5m", "contigua"),
        (_wide(start="2025-01-01 00:01"), "5m", "multiplos"),
        (_wide().tz_localize(None), "5m", "UTC"),
        (_wide().tz_convert("Europe/Madrid"), "5m", "UTC"),
        (_wide().iloc[:1], "5m", "2 filas"),
        (_wide(), "2m", "horizon"),
    ],
)
def test_forward_target_rejects(residuals: pd.DataFrame, horizon: str, message: str) -> None:
    """Rejillas y horizontes que no valen."""
    with pytest.raises(ValueError, match=message):
        forward_target(residuals, horizon)


def test_build_predictions_layout() -> None:
    """Cada fila lleva la moneda, la hora y los valores que le tocan."""
    pred, target = _grid(seed=1), _grid(seed=2)
    table = build_predictions(pred, target, fold=FOLD, model="gnn_v1", horizon="1h", seed=7)
    assert tuple(table.columns) == PREDICTION_COLUMNS
    assert len(table) == target.size
    row = table.iloc[len(SYMBOLS) + 1]
    assert (row["symbol"], row["decision_time"]) == ("BTCUSDT", target.index[1])
    assert (row["y_pred"], row["y_true"]) == (pred.iloc[1, 1], target.iloc[1, 1])
    assert (table["seed"] == 7).all()


@pytest.mark.parametrize(
    "pred",
    [_wide().iloc[:-1], _wide()[SYMBOLS[::-1]], _wide()[SYMBOLS[:2]], _wide(start="2025-02-01")],
)
def test_build_predictions_needs_same_grid(pred: pd.DataFrame) -> None:
    """La prediccion y el objetivo comparten filas y columnas."""
    with pytest.raises(ValueError, match="mismas filas"):
        build_predictions(pred, _wide(), fold=FOLD, model="m", horizon="5m")


def test_nan_is_allowed_in_both_values() -> None:
    """`NaN` vale en y_pred y en y_true."""
    pred, target = _grid(seed=1), _grid(seed=2)
    pred.iloc[0, 0] = np.nan
    target.iloc[1, 1] = np.nan
    table = build_predictions(pred, target, fold=FOLD, model="m", horizon="1h")
    assert table[["y_pred", "y_true"]].isna().sum().tolist() == [1, 1]


def test_empty_table_and_missing_columns() -> None:
    """Tabla vacia o sin columnas da `ValueError`."""
    with pytest.raises(ValueError, match="vacia"):
        validate_predictions(_table().iloc[:0])
    with pytest.raises(ValueError, match="faltan las columnas"):
        validate_predictions(_table().drop(columns=["fold", "y_true"]))
    with pytest.raises(ValueError, match="faltan las columnas"):
        validate_predictions(pd.DataFrame())


def _set(column: str, value: object, row: int = 0) -> Change:
    def change(table: pd.DataFrame) -> pd.DataFrame:
        table.loc[row, column] = value
        return table

    return change


def _cast(column: str, dtype: str) -> Change:
    return lambda table: table.astype({column: dtype})


def _shift_time(delta: str) -> Change:
    def change(table: pd.DataFrame) -> pd.DataFrame:
        shifted = table["decision_time"] + pd.Timedelta(delta)
        table["decision_time"] = shifted.dt.as_unit("ms")
        return table

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.assign(extra=1), "sobran"),
        (lambda t: t[list(t.columns[::-1])], "en orden"),
        (_cast("seed", "int32"), "seed: dtype"),
        (_cast("y_pred", "float32"), "y_pred: dtype"),
        (_cast("symbol", "category"), "symbol: dtype"),
        (_cast("decision_time", "datetime64[ns, UTC]"), "decision_time: dtype"),
        (_set("symbol", None), "symbol: tiene nulos"),
        (_set("decision_time", pd.NaT), "decision_time: tiene nulos"),
        (_set("y_pred", np.inf), "y_pred: 1 valores infinitos"),
        (_set("y_true", -np.inf), "y_true: 1 valores infinitos"),
        (lambda t: t.assign(model="Mi-Modelo"), "model debe"),
        (lambda t: t.assign(model="../x"), "model debe"),
        (lambda t: t.assign(horizon="60s"), "horizon debe"),
        (lambda t: t.assign(fold="2025-02-01"), "fold debe"),
        (lambda t: t.assign(fold="2025-13-01"), "fold debe"),
        (lambda t: t.assign(fold="2025T1"), "fold debe"),
        (_shift_time("1min"), "multiplo"),
        (_shift_time("-1h"), "anteriores al inicio"),
        (_shift_time("90D"), "fuera del fold"),
        (lambda t: pd.concat([t, t.iloc[[0]]], ignore_index=True), "clave repetida"),
        (lambda t: t.drop(index=4), "rejilla incompleta"),
    ],
)
def test_validation_rules(change: Change, message: str) -> None:
    """Cada regla de la validacion tiene su fallo."""
    with pytest.raises(ValueError, match=message):
        validate_predictions(change(_table()))


def test_validation_reports_all_problems_together() -> None:
    """Los fallos se informan juntos."""
    table = _table().assign(model="A", horizon="2m")
    table.loc[0, "y_pred"] = np.inf
    with pytest.raises(ValueError) as error:
        validate_predictions(table)
    assert all(word in str(error.value) for word in ("model", "horizon", "infinitos"))


def test_last_valid_decision_time_of_fold() -> None:
    """La respuesta acaba antes del final del fold."""
    # El trimestre acaba en 2025-04-01 00:00: con H = 1h la ultima decision es 22:00.
    ok = _grid()
    assert ok.index[-1] == pd.Timestamp("2025-03-31 22:00", tz="UTC")
    validate_predictions(build_predictions(ok, ok, fold=FOLD, model="m", horizon="1h"))
    late = ok.reindex(ok.index.append(ok.index[-1:] + pd.Timedelta("1h")))
    with pytest.raises(ValueError, match="fuera del fold"):
        build_predictions(late, late, fold=FOLD, model="m", horizon="1h")


def test_to_wide_round_trip_keeps_order() -> None:
    """Ida y vuelta exacta entre ancha y larga."""
    pred, target = _grid(seed=1), _grid(seed=2)
    pred.iloc[0, 0] = np.nan
    table = build_predictions(pred, target, fold=FOLD, model="m", horizon="1h")
    for column, original in (("y_pred", pred), ("y_true", target)):
        pd.testing.assert_frame_equal(
            to_wide(table, column), original, check_exact=True, check_freq=False, check_names=False
        )


def test_to_wide_rejects() -> None:
    """`to_wide` solo admite una tanda bien formada."""
    both = pd.concat([_table(), _table(model="other")], ignore_index=True)
    with pytest.raises(ValueError, match="una sola tanda"):
        to_wide(both, "y_pred")
    with pytest.raises(ValueError, match="column debe"):
        to_wide(_table(), "seed")
    with pytest.raises(ValueError, match="faltan las columnas"):
        to_wide(_table().drop(columns="symbol"), "y_pred")
    with pytest.raises(ValueError, match="vacia"):
        to_wide(_table().iloc[:0], "y_pred")


def test_concatenated_folds_and_models_validate() -> None:
    """Varias tandas juntas siguen siendo validas."""
    second = _grid(fold="2025-04-01")[SYMBOLS[:2]]
    tables = [
        _table(),
        _table(model="other", seed=3),
        build_predictions(second, second, fold="2025-04-01", model="martingale", horizon="1h"),
    ]
    validate_predictions(pd.concat(tables, ignore_index=True))


def test_save_and_load(tmp_path: Path) -> None:
    """El fichero devuelve la misma tabla."""
    table = _table(seed=2)
    path = save_predictions(table, cache_dir=tmp_path)
    assert path == tmp_path / "martingale" / "1h" / f"{FOLD}-s2.parquet"
    assert path == prediction_path(FOLD, "martingale", "1h", 2, cache_dir=tmp_path)
    pd.testing.assert_frame_equal(load_predictions(path), table, check_exact=True)
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_save_and_load_reject(tmp_path: Path) -> None:
    """Nada invalido se guarda ni se carga."""
    both = pd.concat([_table(), _table(model="other")], ignore_index=True)
    with pytest.raises(ValueError, match="una tanda por fichero"):
        save_predictions(both, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="infinitos"):
        save_predictions(_set("y_pred", np.inf)(_table()), cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="no existe"):
        load_predictions(tmp_path / "none.parquet")
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not a parquet")
    with pytest.raises(ValueError, match="corrupto"):
        load_predictions(broken)
    _table().drop(columns="y_true").to_parquet(broken)
    with pytest.raises(ValueError, match="faltan las columnas"):
        load_predictions(broken)


def test_decision_grid_must_be_complete() -> None:
    """Cada tanda cubre todas las horas de decision, sin huecos ni recortes."""
    grid = decision_grid(FOLD, "5m")
    assert grid[0] == pd.Timestamp(FOLD, tz="UTC")
    assert grid[-1] == pd.Timestamp("2025-03-31 23:50", tz="UTC")
    assert len(grid) == 90 * 288 - 1
    table = _table()
    hours = table["decision_time"]
    for cut in (hours != hours.iloc[30], hours != hours.iloc[0], hours != hours.iloc[-1]):
        with pytest.raises(ValueError, match="todas las horas"):
            validate_predictions(table[cut])


def test_build_predictions_uses_test_months() -> None:
    """`test_months` llega a la validacion."""
    index = decision_grid(FOLD, "1h", test_months=6)
    wide = pd.DataFrame(0.0, index=index, columns=SYMBOLS)
    args = {"fold": FOLD, "model": "m", "horizon": "1h"}
    assert len(build_predictions(wide, wide, test_months=6, **args)) == wide.size
    with pytest.raises(ValueError, match="fuera del fold"):
        build_predictions(wide, wide, **args)


def test_runs_share_symbols_and_y_true() -> None:
    """Las tandas del mismo (fold, horizon) comparten monedas y `y_true`."""
    target = _grid(seed=2)
    target.iloc[1, 1] = np.nan
    args = {"fold": FOLD, "horizon": "1h"}
    first = build_predictions(target, target, model="a", **args)
    second = build_predictions(target * 0, target, model="b", **args)
    validate_predictions(pd.concat([first, second], ignore_index=True))
    fewer = second[second["symbol"] != SYMBOLS[0]]
    with pytest.raises(ValueError, match="monedas distintas"):
        validate_predictions(pd.concat([first, fewer], ignore_index=True))
    for value in (123.0, np.nan):
        changed = second.copy()
        changed.loc[0, "y_true"] = value
        with pytest.raises(ValueError, match="y_true distinto"):
            validate_predictions(pd.concat([first, changed], ignore_index=True))


def test_load_checks_path_and_single_run(tmp_path: Path) -> None:
    """El fichero tiene una sola tanda y su ruta casa con el contenido."""
    path = save_predictions(_table(), cache_dir=tmp_path)
    other = tmp_path / "other" / "1h" / path.name
    other.parent.mkdir(parents=True)
    other.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="no casa"):
        load_predictions(other)
    pd.concat([_table(), _table(model="other")], ignore_index=True).to_parquet(path)
    with pytest.raises(ValueError, match="una sola tanda"):
        load_predictions(path)


@pytest.mark.parametrize("seed", [-1, True, 1.9, "7", np.nan])
def test_seed_must_be_non_negative_integer(seed: object) -> None:
    """La semilla es un entero >= 0; los enteros de numpy valen."""
    with pytest.raises(ValueError, match="seed debe"):
        _table(seed=seed)
    with pytest.raises(ValueError, match="seed debe"):
        prediction_path(FOLD, "m", "1h", seed)
    assert prediction_path(FOLD, "m", "1h", np.int64(3)).name == f"{FOLD}-s3.parquet"
    with pytest.raises(ValueError, match="valores negativos"):
        validate_predictions(_table().assign(seed=-1))


def test_to_wide_sorts_hours_and_rejects_nulls() -> None:
    """Horas crecientes aunque la tabla venga barajada; monedas en orden de aparicion."""
    table = _table()
    shuffled = table.sample(frac=1, random_state=3)
    wide = to_wide(shuffled, "y_true")
    assert wide.index.is_monotonic_increasing
    assert list(wide.columns) == list(shuffled["symbol"].unique())
    pd.testing.assert_frame_equal(
        wide[SYMBOLS], _grid(seed=2), check_exact=True, check_freq=False, check_names=False
    )
    for column, value in (("symbol", None), ("decision_time", pd.NaT)):
        with pytest.raises(ValueError, match="nulos"):
            to_wide(_set(column, value)(table.copy()), "y_true")


def test_symbols_must_be_non_empty_text() -> None:
    """No vale una moneda vacia ni columnas que no sean `str`."""
    with pytest.raises(ValueError, match="valores vacios"):
        validate_predictions(_table().replace({"symbol": {SYMBOLS[0]: ""}}))
    wide = _grid().set_axis([1, 2, 3], axis=1)
    with pytest.raises(ValueError, match="deben ser str"):
        build_predictions(wide, wide, fold=FOLD, model="m", horizon="1h")


def test_constants_are_the_decided_ones() -> None:
    """Horizontes y grafos se fijan antes de entrenar: cambiarlos es otra decision."""
    assert HORIZONS == ("1m", "5m", "15m", "1h")
    assert PRIMARY_HORIZON == "5m"
    assert ECONOMIC_HORIZONS == ("15m", "1h")
    assert dict(GRAPH_FOR_HORIZON) == {
        "1m": ("lead_lag", "1m"),
        "5m": ("pcmci", "5m"),
        "15m": ("pcmci", "5m"),
        "1h": ("pcmci", "5m"),
    }


def test_forward_target_returns_float64() -> None:
    """El objetivo sale en float64 aunque los residuos vengan en otro tipo."""
    target = forward_target(_wide().astype("float32"), "5m")
    assert (target.dtypes == np.dtype("float64")).all()


@pytest.mark.parametrize("index", [_grid().index.tz_localize(None), pd.RangeIndex(len(_grid()))])
def test_build_predictions_needs_utc_index(index: pd.Index) -> None:
    """Sin indice temporal en UTC no se construye la tabla."""
    wide = _grid().set_axis(index, axis=0)
    with pytest.raises(ValueError, match="DatetimeIndex en UTC"):
        build_predictions(wide, wide, fold=FOLD, model="m", horizon="1h")


def test_build_predictions_rejects_sub_millisecond_hours() -> None:
    """Las horas no se truncan en silencio."""
    wide = _grid()
    wide.index = wide.index.as_unit("ns") + pd.Timedelta(1, "ns")
    with pytest.raises(ValueError, match="milisegundo"):
        build_predictions(wide, wide, fold=FOLD, model="m", horizon="1h")


def test_validation_needs_utc_and_reports_types_with_values() -> None:
    """Otra zona horaria no vale; los fallos de tipo y de valor salen juntos."""
    table = _table()
    table["decision_time"] = table["decision_time"].dt.tz_convert("Europe/Madrid")
    with pytest.raises(ValueError, match="decision_time: dtype"):
        validate_predictions(table)
    table.loc[0, "y_pred"] = np.inf
    with pytest.raises(ValueError, match="infinitos") as error:
        validate_predictions(table)
    assert "decision_time: dtype" in str(error.value)


def test_horizons_of_same_fold_are_independent() -> None:
    """Dos horizontes del mismo fold no comparten `y_true` ni monedas."""
    other = _grid(seed=3, horizon="15m")[SYMBOLS[:2]]
    second = build_predictions(other, other, fold=FOLD, model="martingale", horizon="15m")
    validate_predictions(pd.concat([_table(), second], ignore_index=True))


def test_to_wide_rejects_duplicated_rows() -> None:
    """Una fila repetida no se pisa en silencio."""
    table = _table()
    with pytest.raises(ValueError, match="repetidas"):
        to_wide(pd.concat([table, table.iloc[[0]]], ignore_index=True), "y_pred")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((FOLD, "../x", "1h"), "model debe"),
        ((FOLD, "m", "../x"), "horizon debe"),
        (("../x", "m", "1h"), "fold debe"),
    ],
)
def test_prediction_path_rejects(args: tuple[str, str, str], message: str) -> None:
    """Nada raro entra en la ruta."""
    with pytest.raises(ValueError, match=message):
        prediction_path(*args)


def test_save_and_load_use_test_months(tmp_path: Path) -> None:
    """`test_months` llega a guardar y a cargar."""
    index = decision_grid(FOLD, "1h", test_months=6)
    wide = pd.DataFrame(0.0, index=index, columns=SYMBOLS)
    table = build_predictions(wide, wide, fold=FOLD, model="m", horizon="1h", test_months=6)
    with pytest.raises(ValueError, match="fuera del fold"):
        save_predictions(table, cache_dir=tmp_path)
    path = save_predictions(table, cache_dir=tmp_path, test_months=6)
    assert len(load_predictions(path, test_months=6)) == len(table)
    with pytest.raises(ValueError, match="fuera del fold"):
        load_predictions(path)
