"""Tests del dataset y cargador comunes (MIAX-109): cache sintetica, sin red ni cache real."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.eval import beta_study as study_module
from miax.eval.beta_study import horizon_residuals, load_fold
from miax.features.factor_lagged import LaggedFactor
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import cached_panel
from miax.ingest import save_klines
from miax.ingest.klines import KLINE_COLUMNS, KLINE_DTYPES
from miax.ingest.universe import to_ms
from miax.models import (
    FEATURES,
    FoldDataset,
    build_predictions,
    decision_grid,
    iter_batches,
    load_fold_dataset,
    target_frame,
)
from miax.models import dataset as dataset_module

SEED = 109
ONE_MIN = pd.Timedelta(minutes=1)
TEST_START = pd.Timestamp("2024-04-01", tz="UTC")
TEST_END = pd.Timestamp("2024-07-01", tz="UTC")
# El fold real pide 12 meses de train y 3 de test; aqui se acortan a dias para ir rapido.
TRAIN_START = pd.Timestamp("2024-03-24", tz="UTC")
SHORT_END = pd.Timestamp("2024-04-04", tz="UTC")
# Actividad relativa: base de 7 dias anteriores, asi que las velas empiezan antes del train.
DATA_START = TRAIN_START - pd.Timedelta(days=8)
N_MINUTES = int((SHORT_END + pd.Timedelta(days=1) - DATA_START) // ONE_MIN)
SYMBOLS = ["BTCUSDT", "CCCUSDT", "AAAUSDT"]
UNIVERSE = pd.DataFrame({"period_start": TEST_START, "period_end": SHORT_END, "symbol": SYMBOLS})
GAP_COIN = "CCCUSDT"
# Minutos sin velas de una moneda, dentro del train.
GAP = (TRAIN_START + pd.Timedelta(days=2), TRAIN_START + pd.Timedelta(days=2, minutes=40))
HORIZONS = ["1m", "5m", "15m", "1h"]


def _short_windows(
    test_start: pd.Timestamp, *, train_months: int = 12, test_months: int = 3
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Ventanas de un fold de juguete: 8 dias de train y 3 de test."""
    return TRAIN_START, test_start, SHORT_END


def _factor() -> MeanFactor:
    """El factor media con un minimo de filas acorde al train de juguete."""
    return MeanFactor(min_periods=100)


def _minute(moment: pd.Timestamp) -> int:
    """Posicion de la vela que abre en `moment`."""
    return int((moment - DATA_START) // ONE_MIN)


def _data() -> dict[str, dict[str, np.ndarray]]:
    """Cierre, volumen y operaciones por minuto de cada moneda."""
    rng = np.random.default_rng(SEED)
    factor = rng.normal(0.0, 0.001, N_MINUTES)
    return {
        symbol: {
            "close": 100.0
            * np.exp(np.cumsum((0.7 + 0.2 * k) * factor + rng.normal(0.0, 0.001, N_MINUTES))),
            "quote": np.exp(rng.normal(5.0, 0.5, N_MINUTES)),
            "trades": rng.integers(1, 100, N_MINUTES),
        }
        for k, symbol in enumerate(SYMBOLS)
    }


def _write_cache(base_dir: Path, data: dict[str, dict[str, np.ndarray]]) -> Path:
    """Guarda las velas de 1 min, sin las del hueco de `GAP_COIN`."""
    for symbol, values in data.items():
        keep = np.ones(N_MINUTES, dtype=bool)
        if symbol == GAP_COIN:
            keep[_minute(GAP[0]) : _minute(GAP[1])] = False
        rows = np.flatnonzero(keep)
        open_times = to_ms(DATA_START) + rows * 60_000
        n = len(rows)
        close = values["close"][rows]
        frame = pd.DataFrame(
            {
                "open_time": open_times,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": [1.0] * n,
                "close_time": open_times + 59_999,
                "quote_asset_volume": values["quote"][rows],
                "num_trades": values["trades"][rows],
                "taker_buy_base": [0.5] * n,
                "taker_buy_quote": [5.0] * n,
                "ignore": [0.0] * n,
            },
            columns=KLINE_COLUMNS,
        ).astype(KLINE_DTYPES)
        save_klines(frame, symbol, "1m", base_dir=base_dir)
    return base_dir


def _altered(
    data: dict[str, dict[str, np.ndarray]], start: pd.Timestamp
) -> dict[str, dict[str, np.ndarray]]:
    """Las mismas velas salvo las que abren desde `start`, alteradas en precio y actividad."""
    rng = np.random.default_rng(SEED + 1)
    lo = _minute(start)
    out = {}
    for symbol, values in data.items():
        copy = {name: array.copy() for name, array in values.items()}
        copy["close"][lo:] *= np.exp(rng.normal(0.0, 0.3, N_MINUTES - lo))
        copy["quote"][lo:] *= np.exp(rng.normal(0.0, 2.0, N_MINUTES - lo))
        copy["trades"][lo:] = copy["trades"][lo:] * 7 + 3
        out[symbol] = copy
    return out


def _load(
    base_dir: Path, horizon: str, universe: pd.DataFrame = UNIVERSE, **kwargs: object
) -> FoldDataset:
    """`load_fold_dataset` con las ventanas cortas."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_module, "fold_windows", _short_windows)
        return load_fold_dataset(
            TEST_START,
            horizon,
            universe=universe,
            base_dir=base_dir,
            cache_dir=base_dir / "panel",
            make_model=_factor,
            **kwargs,
        )


@pytest.fixture(scope="module")
def data() -> dict[str, dict[str, np.ndarray]]:
    """Velas sinteticas compartidas."""
    return _data()


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory, data: dict) -> Path:
    """Cache sintetica sin alterar."""
    return _write_cache(tmp_path_factory.mktemp("klines"), data)


@pytest.fixture(scope="module")
def datasets(cache: Path) -> dict[str, FoldDataset]:
    """Un dataset por horizonte."""
    return {horizon: _load(cache, horizon) for horizon in HORIZONS}


@pytest.fixture(scope="module")
def ds(datasets: dict[str, FoldDataset]) -> FoldDataset:
    """El horizonte principal."""
    return datasets["5m"]


def _manual_dataset(t_train: int = 20, t_test: int = 8) -> FoldDataset:
    """Dataset a mano: `x[t, i, f] = 100 t + 10 i + f` e `y[t, i] = t + i / 10`."""
    step = pd.Timedelta(minutes=5)
    total = t_train + t_test
    start = TEST_START - t_train * step
    t, i, f = np.meshgrid(np.arange(total), np.arange(2), np.arange(2), indexing="ij")
    y = (t[..., 0] + i[..., 0] / 10).astype("float64")
    y[-1] = np.nan
    return FoldDataset(
        fold="2024-04-01",
        horizon="5m",
        symbols=("A", "B"),
        features=("residual", "realized_vol"),
        times=pd.date_range(start, periods=total, freq=step).as_unit("ms"),
        x=(100 * t + 10 * i + f).astype("float32"),
        y=y,
        train_start=start,
        test_start=TEST_START,
        test_end=TEST_START + t_test * step,
    )


def _with(dataset: FoldDataset, **changes: object) -> FoldDataset:
    return dataclasses.replace(dataset, **changes)


def _all_times(dataset: FoldDataset, part: str, **kwargs: object) -> list[pd.Timestamp]:
    kwargs.setdefault("lookback", 3)
    kwargs.setdefault("batch_size", 4)
    return [t for batch in iter_batches(dataset, part, **kwargs) for t in batch.times]


# --- antifuga -----------------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", HORIZONS)
def test_x_up_to_t_ignores_every_later_candle(
    datasets: dict[str, FoldDataset], data: dict, tmp_path: Path, horizon: str
) -> None:
    """Alterar las velas que abren desde `cut` no cambia `x` en ninguna hora <= `cut`."""
    cut = TEST_START + pd.Timedelta(hours=7)
    before = datasets[horizon]
    after = _load(_write_cache(tmp_path, _altered(data, cut)), horizon)
    past = np.asarray(before.times <= cut)
    np.testing.assert_array_equal(before.x[past], after.x[past])
    # Control: cada feature si cambia despues del corte.
    for k in range(len(FEATURES)):
        assert not np.array_equal(before.x[~past, :, k], after.x[~past, :, k], equal_nan=True)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_changing_test_changes_nothing_of_train(
    datasets: dict[str, FoldDataset], data: dict, tmp_path: Path, horizon: str
) -> None:
    """Alterar desde test_start deja igual `x`, `y` y las betas de train."""
    before = datasets[horizon]
    base = _write_cache(tmp_path, _altered(data, TEST_START))
    after = _load(base, horizon)
    train = before.decision_mask("train")
    np.testing.assert_array_equal(before.x[train], after.x[train])
    np.testing.assert_array_equal(before.y[train], after.y[train])
    # La fila que cierra en test_start solo usa velas de train: tampoco cambia.
    boundary = before.times.get_loc(TEST_START)
    np.testing.assert_array_equal(before.x[: boundary + 1], after.x[: boundary + 1])
    assert not np.array_equal(before.y[~train], after.y[~train], equal_nan=True)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_split_never_lets_train_reach_test(datasets: dict[str, FoldDataset], horizon: str) -> None:
    """Ninguna respuesta de train llega a test_start y test es la rejilla de 101."""
    dataset = datasets[horizon]
    step = pd.Timedelta(horizon.replace("m", "min"))
    train, test = dataset.decision_mask("train"), dataset.decision_mask("test")
    assert dataset.times[train][-1] + step == TEST_START - step
    assert dataset.times[train][0] == TRAIN_START
    assert not (train & test).any()
    assert dataset.times[test][0] == TEST_START
    assert dataset.times[test][-1] == SHORT_END - 2 * step


@pytest.mark.parametrize("horizon", HORIZONS)
def test_test_mask_is_the_decision_grid(horizon: str) -> None:
    """Con el fold completo, el test coincide exactamente con `decision_grid`."""
    step = pd.Timedelta(horizon.replace("m", "min"))
    start = TEST_START - 3 * step
    times = pd.date_range(start, TEST_END, freq=step, inclusive="left").as_unit("ms")
    dataset = FoldDataset(
        fold="2024-04-01",
        horizon=horizon,
        symbols=("A",),
        features=("residual",),
        times=times,
        x=np.zeros((len(times), 1, 1), dtype="float32"),
        y=np.zeros((len(times), 1)),
        train_start=start,
        test_start=TEST_START,
        test_end=TEST_END,
    )
    grid = decision_grid("2024-04-01", horizon)
    assert dataset.times[dataset.decision_mask("test")].equals(grid)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_y_is_the_next_residual_and_not_in_its_window(
    datasets: dict[str, FoldDataset], horizon: str
) -> None:
    """`y[t]` es el residuo de la fila `t + H`; la ventana de `t` no la contiene."""
    dataset = datasets[horizon]
    residual = dataset.x[..., 0]
    np.testing.assert_array_equal(residual[1:], dataset.y[:-1].astype("float32"))
    assert np.isnan(dataset.y[-1]).all()
    for batch in iter_batches(dataset, "train", lookback=4, batch_size=5000):
        window = batch.x[..., 0]
        present = batch.mask[:, :, :, 0]
        own = batch.y.astype("float32")[:, None, :]
        assert not ((window == own) & present).any()


def test_window_holds_past_rows_only() -> None:
    """La muestra `t` son las filas `t-L+1..t`, con train como pasado de las primeras de test."""
    dataset = _manual_dataset()
    first = next(iter_batches(dataset, "train", lookback=3, batch_size=2))
    np.testing.assert_array_equal(first.x[0, :, 0, 0], [0, 100, 200])
    np.testing.assert_array_equal(first.x[1, :, 1, 1], [111, 211, 311])
    np.testing.assert_array_equal(first.y[0], [2.0, 2.1])
    assert first.times[0] == dataset.times[2]
    test = next(iter_batches(dataset, "test", lookback=3, batch_size=2))
    np.testing.assert_array_equal(test.x[0, :, 0, 0], [1800, 1900, 2000])
    assert test.times[0] == TEST_START
    assert first.x.shape == (2, 3, 2, 2) == first.mask.shape


# --- valores ------------------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", HORIZONS)
def test_features_match_the_one_minute_panel(
    datasets: dict[str, FoldDataset], cache: Path, horizon: str
) -> None:
    """Residuo, volatilidad y media de actividad de la barra `(t - H, t]`, a mano."""
    dataset = datasets[horizon]
    panel = cached_panel(
        SYMBOLS,
        "1m",
        to_ms(TRAIN_START),
        to_ms(SHORT_END),
        base_dir=cache,
        cache_dir=cache / "panel",
    )
    minutes = int(pd.Timedelta(horizon.replace("m", "min")) / ONE_MIN)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_module, "fold_windows", _short_windows)
        fold = load_fold(TEST_START, universe=UNIVERSE, base_dir=cache, cache_dir=cache / "panel")
    residual = horizon_residuals(fold, _factor, horizon, part="all", base_dir=cache)
    np.testing.assert_array_equal(dataset.x[..., 0], residual.to_numpy(dtype="float32"))
    vol = panel.features["realized_vol"].loc[dataset.times, list(dataset.symbols)]
    np.testing.assert_array_equal(dataset.x[..., 1], vol.to_numpy(dtype="float32"))
    # Barras alrededor del hueco (con pocos minutos y con bastantes) y la primera de la rejilla.
    positions = [0, 1, len(dataset.times) - 1]
    around = dataset.times.get_indexer(
        pd.date_range(GAP[0], GAP[1] + pd.Timedelta(hours=2), freq=f"{minutes}min")
    )
    positions += [p for p in around if p >= 0]
    for k, name in ((2, "rel_volume"), (3, "rel_trades")):
        source = panel.features[name]
        for position in positions:
            t = dataset.times[position]
            rows = source[(source.index > t - minutes * ONE_MIN) & (source.index <= t)]
            for j, symbol in enumerate(dataset.symbols):
                values = rows[symbol].dropna()
                expected = values.mean() if len(values) / minutes >= 0.5 else np.nan
                np.testing.assert_allclose(dataset.x[position, j, k], expected, rtol=1e-6)


def test_one_minute_activity_is_the_panel(datasets: dict[str, FoldDataset], cache: Path) -> None:
    """Con H = 1 min la agregacion no cambia nada, NaN incluidos."""
    dataset = datasets["1m"]
    panel = cached_panel(
        SYMBOLS,
        "1m",
        to_ms(TRAIN_START),
        to_ms(SHORT_END),
        base_dir=cache,
        cache_dir=cache / "panel",
    )
    for k, name in ((2, "rel_volume"), (3, "rel_trades")):
        expected = panel.features[name][list(dataset.symbols)].to_numpy(dtype="float32")
        np.testing.assert_array_equal(dataset.x[..., k], expected)
    assert np.isnan(dataset.x[..., 2]).any()


def test_dropped_coin_in_the_middle_does_not_shift_columns(cache: Path) -> None:
    """Con una moneda sin velas en medio del universo, cada columna sigue siendo la suya."""
    symbols = [SYMBOLS[0], "ZZZUSDT", *SYMBOLS[1:]]
    universe = pd.DataFrame(
        {"period_start": TEST_START, "period_end": SHORT_END, "symbol": symbols}
    )
    dataset = _load(cache, "1m", universe=universe)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_module, "fold_windows", _short_windows)
        fold = load_fold(TEST_START, universe=universe, base_dir=cache, cache_dir=cache / "panel")
    assert "ZZZUSDT" in fold.symbols and "ZZZUSDT" not in fold.kept
    assert dataset.symbols == tuple(fold.kept)
    panel = cached_panel(
        fold.symbols,
        "1m",
        to_ms(TRAIN_START),
        to_ms(SHORT_END),
        base_dir=cache,
        cache_dir=cache / "panel",
    )
    for j, symbol in enumerate(dataset.symbols):
        for k, name in enumerate(FEATURES[1:], start=1):
            expected = panel.features[name][symbol].to_numpy(dtype="float32")
            np.testing.assert_array_equal(dataset.x[:, j, k], expected)


def test_first_bar_without_enough_minutes_is_nan(
    datasets: dict[str, FoldDataset], cache: Path
) -> None:
    """La barra que cierra en train_start solo tiene un minuto: entra segun el umbral sobre H."""
    assert np.isnan(datasets["5m"].x[0, :, 2:]).all()
    low = _load(cache, "5m", min_bar_valid_share=0.2)
    assert np.isfinite(low.x[0, :, 2:]).all()
    high = _load(cache, "5m", min_bar_valid_share=0.21)
    assert np.isnan(high.x[0, :, 2:]).all()


def test_bar_threshold_counts_minutes_of_the_bar(datasets: dict[str, FoldDataset]) -> None:
    """Una barra de 1 h con 20 minutos validos queda en NaN y con 40 no."""
    dataset = datasets["1h"]
    coin = dataset.symbols.index(GAP_COIN)
    hour = pd.Timedelta(hours=1)
    # El hueco son 40 minutos de actividad: la barra (GAP, GAP + 1 h] pierde 40 de 60.
    assert np.isnan(dataset.x[dataset.times.get_loc(GAP[0] + hour), coin, 2])
    assert np.isfinite(dataset.x[dataset.times.get_loc(GAP[0]), coin, 2])


def test_missing_values_become_zero_with_mask_and_y_is_untouched(ds: FoldDataset) -> None:
    """`x` sin NaN, `mask` marca solo lo que falta, `y` conserva sus NaN."""
    position = {t: k for k, t in enumerate(ds.times)}
    missing = 0
    y_nan = 0
    for batch in iter_batches(ds, "train", lookback=3, batch_size=256):
        rows = np.array([position[t] for t in batch.times])
        raw = ds.x[rows[:, None] + np.arange(-2, 1)]
        assert not np.isnan(batch.x).any()
        np.testing.assert_array_equal(batch.mask, ~np.isnan(raw))
        np.testing.assert_array_equal(batch.x[batch.mask], raw[batch.mask])
        assert (batch.x[~batch.mask] == 0).all()
        np.testing.assert_array_equal(batch.y, ds.y[rows])
        missing += int((~batch.mask).sum())
        y_nan += int(np.isnan(batch.y).sum())
    assert missing > 0
    assert y_nan > 0


def test_dataset_types_and_read_only(ds: FoldDataset) -> None:
    """float32 / float64, monedas en el orden del universo y arrays no modificables."""
    assert ds.x.dtype == np.float32 and ds.y.dtype == np.float64
    assert ds.symbols == tuple(SYMBOLS)
    assert ds.features == FEATURES
    assert ds.fold == "2024-04-01"
    with pytest.raises(ValueError):
        ds.x[0, 0, 0] = 1.0
    with pytest.raises(ValueError):
        ds.y[0, 0] = 1.0
    batch = next(iter_batches(ds, "train", lookback=2, batch_size=3))
    before = ds.x[:4].copy(), ds.y[:4].copy()
    batch.x[:] = 9.0
    batch.y[:] = 9.0
    np.testing.assert_array_equal(ds.x[:4], before[0])
    np.testing.assert_array_equal(ds.y[:4], before[1])


def test_features_subset_and_order(cache: Path, ds: FoldDataset) -> None:
    """Se pueden pedir menos features y en otro orden; `y` no cambia."""
    other = _load(cache, "5m", features=("rel_trades", "residual"))
    np.testing.assert_array_equal(other.x[..., 0], ds.x[..., 3])
    np.testing.assert_array_equal(other.x[..., 1], ds.x[..., 0])
    np.testing.assert_array_equal(other.y, ds.y)


@pytest.mark.parametrize("features", [(), ("residual", "residual"), ("return",)])
def test_bad_features(cache: Path, features: tuple[str, ...]) -> None:
    """Features vacias, repetidas o desconocidas."""
    with pytest.raises(ValueError, match="features"):
        _load(cache, "5m", features=features)


@pytest.mark.parametrize(("horizon", "share"), [("2m", 0.5), ("5m", 0.0), ("5m", 1.5)])
def test_bad_load_arguments(cache: Path, horizon: str, share: float) -> None:
    """Horizonte o umbral no validos."""
    with pytest.raises(ValueError):
        _load(cache, horizon, min_bar_valid_share=share)


@pytest.mark.parametrize("lags", [0, 3])
@pytest.mark.parametrize("horizon", ["1m", "5m"])
def test_residuals_all_is_train_plus_test(cache: Path, horizon: str, lags: int) -> None:
    """`part="all"` es exactamente la union de train y test."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_module, "fold_windows", _short_windows)
        fold = load_fold(TEST_START, universe=UNIVERSE, base_dir=cache, cache_dir=cache / "panel")
    bar = pd.Timedelta(horizon.replace("m", "min"))

    def make_model() -> MeanFactor | LaggedFactor:
        if not lags:
            return _factor()
        return LaggedFactor(_factor(), lags=lags, bar=bar, min_periods=100)

    parts = [
        horizon_residuals(fold, make_model, horizon, part=part, base_dir=cache)
        for part in ("train", "test")
    ]
    whole = horizon_residuals(fold, make_model, horizon, part="all", base_dir=cache)
    pd.testing.assert_frame_equal(whole, pd.concat(parts), check_exact=True)
    if lags:
        # Los retardos no cruzan la frontera: las primeras filas de test no tienen pasado.
        assert whole.loc[whole.index >= TEST_START].iloc[:lags].isna().all(axis=None)


# --- lotes --------------------------------------------------------------------------------------


def test_test_part_serves_every_decision_in_order(ds: FoldDataset) -> None:
    """Todas las horas de test, en orden, aunque no tengan ninguna `y`."""
    y = ds.y.copy()
    y[ds.decision_mask("test")] = np.nan
    empty = _with(ds, y=y)
    served = _all_times(empty, "test", lookback=12, batch_size=64)
    assert served == list(ds.times[ds.decision_mask("test")])


def test_train_skips_short_history_and_samples_without_y() -> None:
    """En train faltan las primeras `L - 1` horas y las que no tienen ninguna `y`."""
    dataset = _manual_dataset()
    y = dataset.y.copy()
    y[5] = np.nan
    y[6, 0] = np.nan
    dataset = _with(dataset, y=y)
    expected = [dataset.times[k] for k in range(19) if k >= 2 and k != 5]
    assert _all_times(dataset, "train") == expected
    assert [len(b.times) for b in iter_batches(dataset, "train", lookback=3, batch_size=7)] == [
        7,
        7,
        2,
    ]


def test_shuffle_is_reproducible_and_only_reorders() -> None:
    """La misma semilla da el mismo orden, otra da otro y las muestras son las mismas."""
    dataset = _manual_dataset()
    ordered = _all_times(dataset, "train")
    first = _all_times(dataset, "train", shuffle=True, seed=1)
    assert first == _all_times(dataset, "train", shuffle=True, seed=1)
    assert first != _all_times(dataset, "train", shuffle=True, seed=2)
    assert first != ordered
    assert sorted(first) == ordered
    for batch in iter_batches(dataset, "train", lookback=3, batch_size=4, shuffle=True, seed=1):
        np.testing.assert_array_equal(
            batch.y[:, 0], [dataset.times.get_loc(t) for t in batch.times]
        )


@pytest.mark.parametrize(
    ("part", "kwargs", "match"),
    [
        ("test", {"shuffle": True, "seed": 1}, "shuffle"),
        ("train", {"shuffle": True}, "seed"),
        ("train", {"lookback": 0}, "lookback"),
        ("train", {"batch_size": 0}, "batch_size"),
        ("test", {"lookback": 22}, "lookback"),
        ("val", {}, "part"),
    ],
)
def test_bad_batch_arguments(part: str, kwargs: dict, match: str) -> None:
    """Los argumentos no validos fallan al llamar, sin consumir lotes."""
    arguments = {"lookback": 3, "batch_size": 4, **kwargs}
    with pytest.raises(ValueError, match=match):
        iter_batches(_manual_dataset(), part, **arguments)


def test_times_selects_a_subset_of_the_part() -> None:
    """Un subconjunto de `part` se sirve en orden cronologico."""
    dataset = _manual_dataset()
    chosen = dataset.times[[9, 1, 4]]
    assert _all_times(dataset, "train", times=chosen) == list(dataset.times[[4, 9]])


@pytest.mark.parametrize(
    ("part", "rows"),
    [
        # La 19 es la franja cuya respuesta cae en test_start; la 20 ya es test.
        ("train", [5, 19]),
        ("train", [20]),
        ("test", [19]),
        ("test", [27]),
        ("train", [5, 5]),
    ],
)
def test_times_outside_part_raise(part: str, rows: list[int]) -> None:
    """Una hora fuera de `part`, o repetida, es un error."""
    dataset = _manual_dataset()
    with pytest.raises(ValueError, match="times"):
        iter_batches(dataset, part, lookback=3, batch_size=4, times=dataset.times[rows])


@pytest.mark.parametrize(
    "times",
    [pd.DatetimeIndex(["2023-01-01"], tz="UTC"), pd.DatetimeIndex(["2024-03-31 23:00"])],
)
def test_unknown_or_naive_times_raise(times: pd.DatetimeIndex) -> None:
    """Horas que no estan en la rejilla o sin zona."""
    with pytest.raises(ValueError, match="times"):
        iter_batches(_manual_dataset(), "train", lookback=3, batch_size=4, times=times)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: {"x": d.x.astype("float64")},
        lambda d: {"x": d.x[:-1]},
        lambda d: {"y": d.y[:, :1]},
        lambda d: {"symbols": ("A", "A")},
        lambda d: {"times": d.times[::-1]},
        lambda d: {"test_end": d.test_end + pd.Timedelta(minutes=5)},
        lambda d: {"x": np.full(d.x.shape, np.inf, dtype="float32")},
        lambda d: {"y": np.full(d.y.shape, -np.inf)},
        lambda d: {"y": d.y.astype("float32")},
        # Infinitos en una sola feature que no es la primera.
        lambda d: {"x": np.where(np.arange(2) == 1, np.float32(np.inf), d.x)},
        lambda d: {"symbols": (), "x": d.x[:, :0], "y": d.y[:, :0]},
        lambda d: {"features": ("residual", "return")},
        lambda d: {"times": list(d.times)},
        lambda d: {"times": d.times.tz_convert("Europe/Madrid")},
        lambda d: {"times": d.times[:0], "x": d.x[:0], "y": d.y[:0]},
        # Fechas desordenadas con una rejilla por lo demas correcta.
        lambda d: {"test_start": d.train_start},
        lambda d: {"test_start": d.test_end},
        lambda d: {"test_start": d.train_start - pd.Timedelta(minutes=5)},
        lambda d: {"train_start": d.train_start - pd.Timedelta(minutes=5)},
        lambda d: {"times": d.times.delete(3), "x": np.delete(d.x, 3, 0), "y": d.y[1:]},
        # Toda la rejilla desplazada un minuto: deja de ser multiplo del paso.
        lambda d: {
            name: getattr(d, name) + pd.Timedelta(minutes=1)
            for name in ("times", "train_start", "test_start", "test_end")
        },
    ],
)
def test_invalid_dataset(change: object) -> None:
    """Formas, tipos, rejilla, monedas repetidas e infinitos."""
    dataset = _manual_dataset()
    with pytest.raises(ValueError):
        _with(dataset, **change(dataset))


def test_horizon_outside_the_task_raises() -> None:
    """Solo valen los horizontes de 101, y el error lo dice."""
    with pytest.raises(ValueError, match="horizon"):
        _with(_manual_dataset(), horizon="3m")


def test_dataset_freezes_views_and_stores_tuples() -> None:
    """Las listas acaban en tupla y los arrays del que llama siguen siendo suyos."""
    base = _manual_dataset()
    x, y = base.x.copy(), base.y.copy()
    dataset = _with(base, symbols=["A", "B"], features=["residual", "realized_vol"], x=x, y=y)
    assert dataset.symbols == ("A", "B")
    assert dataset.features == ("residual", "realized_vol")
    assert not dataset.x.flags.writeable and not dataset.y.flags.writeable
    assert x.flags.writeable and y.flags.writeable


@pytest.mark.parametrize("seed", [True, -1, 1.5])
def test_shuffle_rejects_bad_seed(seed: object) -> None:
    """Ni booleanos, ni negativos, ni reales."""
    with pytest.raises(ValueError, match="exige una seed"):
        iter_batches(_manual_dataset(), "train", lookback=3, batch_size=4, shuffle=True, seed=seed)


def test_shuffle_accepts_numpy_seed() -> None:
    """Una semilla de numpy vale lo mismo que la entera."""
    dataset = _manual_dataset()
    expected = _all_times(dataset, "train", shuffle=True, seed=7)
    assert _all_times(dataset, "train", shuffle=True, seed=np.int64(7)) == expected


def test_times_in_another_zone_raise() -> None:
    """Las mismas horas en otra zona no se aceptan."""
    dataset = _manual_dataset()
    local = dataset.times[[4, 9]].tz_convert("Europe/Madrid")
    with pytest.raises(ValueError, match="UTC"):
        iter_batches(dataset, "train", lookback=3, batch_size=4, times=local)


def test_longest_lookback_that_fits_in_test() -> None:
    """Con 20 barras antes del test, `lookback=21` cabe justo y empieza en la fila 0."""
    batch = next(iter_batches(_manual_dataset(), "test", lookback=21, batch_size=1))
    np.testing.assert_array_equal(batch.x[0, :, 0, 0], 100 * np.arange(21))


def test_batches_do_not_share_memory() -> None:
    """Guardar todos los lotes en una lista no pisa los anteriores."""
    batches = list(iter_batches(_manual_dataset(), "train", lookback=3, batch_size=4))
    np.testing.assert_array_equal(batches[0].x[0, :, 0, 0], [0, 100, 200])
    np.testing.assert_array_equal(batches[0].y[0], [2.0, 2.1])


def test_bar_mean_divides_by_the_minutes_present() -> None:
    """Barra con un hueco: la media es de los minutos validos, no del tamano de la barra."""
    # factor = 3: la barra 0 es la fila 0 y la barra 1 las filas 1..3.
    values = np.array([[5.0], [1.0], [np.nan], [3.0], [9.0], [9.0]])
    out = dataset_module._bar_mean(values, 3, 0.5)
    np.testing.assert_array_equal(out, [[np.nan], [2.0]])


def test_full_bars_pass_a_threshold_of_one(cache: Path, ds: FoldDataset) -> None:
    """`min_bar_valid_share=1` es valido y conserva las barras completas."""
    strict = _load(cache, "5m", min_bar_valid_share=1.0)
    present = np.isfinite(strict.x[..., 2])
    assert present.any()
    np.testing.assert_array_equal(strict.x[..., 2][present], ds.x[..., 2][present])


def test_panel_and_residual_grid_mismatch_raises(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Si los residuos no casan con el panel se corta antes de montar `x`."""

    def short(*args: object, **kwargs: object) -> pd.DataFrame:
        return horizon_residuals(*args, **kwargs).iloc[1:]

    monkeypatch.setattr(study_module, "horizon_residuals", short)
    with pytest.raises(RuntimeError, match="no casan"):
        _load(cache, "5m")


def test_target_frame_follows_the_part() -> None:
    """Cada `part` da sus horas, con los nombres de ejes de 101."""
    dataset = _manual_dataset()
    for part in ("train", "test"):
        frame = target_frame(dataset, part)
        mask = dataset.decision_mask(part)
        assert frame.index.equals(dataset.times[mask])
        np.testing.assert_array_equal(frame.to_numpy(), dataset.y[mask])
        assert (frame.index.name, frame.columns.name) == ("decision_time", "symbol")


def test_predictions_round_trip(tmp_path: Path, data: dict) -> None:
    """`target_frame` del test entra tal cual en `build_predictions` de un trimestre."""
    step = pd.Timedelta(hours=1)
    start = TEST_START - 3 * step
    times = pd.date_range(start, TEST_END, freq=step, inclusive="left").as_unit("ms")
    rng = np.random.default_rng(SEED)
    y = rng.normal(size=(len(times), 2))
    y[10, 1] = np.nan
    dataset = FoldDataset(
        fold="2024-04-01",
        horizon="1h",
        symbols=("A", "B"),
        features=("residual",),
        times=times,
        x=np.zeros((len(times), 2, 1), dtype="float32"),
        y=y,
        train_start=start,
        test_start=TEST_START,
        test_end=TEST_END,
    )
    target = target_frame(dataset, "test")
    served = np.concatenate(
        [b.y for b in iter_batches(dataset, "test", lookback=2, batch_size=100)]
    )
    np.testing.assert_array_equal(served, target.to_numpy())
    pred = pd.DataFrame(0.0, index=target.index, columns=target.columns)
    table = build_predictions(pred, target, fold=dataset.fold, model="zero", horizon="1h")
    np.testing.assert_array_equal(table["y_true"].to_numpy(), target.to_numpy().ravel())
