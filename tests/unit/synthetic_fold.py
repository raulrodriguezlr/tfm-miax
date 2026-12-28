"""Folds sinteticos compartidos por los tests de modelos: sin red ni cache real."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.eval import beta_study as study_module
from miax.eval.beta_study import fold_windows
from miax.features.factor_mean import MeanFactor
from miax.ingest import save_klines
from miax.ingest.klines import KLINE_COLUMNS, KLINE_DTYPES
from miax.ingest.universe import to_ms
from miax.models import FoldDataset, load_fold_dataset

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


def short_windows(
    test_start: pd.Timestamp, *, train_months: int = 12, test_months: int = 3
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Ventanas de un fold de juguete: 8 dias de train y 3 de test."""
    return TRAIN_START, test_start, SHORT_END


def mean_factor() -> MeanFactor:
    """El factor media con un minimo de filas acorde al train de juguete."""
    return MeanFactor(min_periods=100)


def _minute(moment: pd.Timestamp) -> int:
    """Posicion de la vela que abre en `moment`."""
    return int((moment - DATA_START) // ONE_MIN)


def synthetic_data() -> dict[str, dict[str, np.ndarray]]:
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


def write_cache(base_dir: Path, data: dict[str, dict[str, np.ndarray]]) -> Path:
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


def altered(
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


def load_short(
    base_dir: Path, horizon: str, universe: pd.DataFrame = UNIVERSE, **kwargs: object
) -> FoldDataset:
    """`load_fold_dataset` con las ventanas cortas."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_module, "fold_windows", short_windows)
        return load_fold_dataset(
            TEST_START,
            horizon,
            universe=universe,
            base_dir=base_dir,
            cache_dir=base_dir / "panel",
            make_model=mean_factor,
            **kwargs,
        )


def step_of(horizon: str) -> pd.Timedelta:
    """Duracion de un horizonte."""
    return pd.Timedelta(horizon.replace("m", "min"))


def zero_fold(test_start: pd.Timestamp, horizon: str) -> FoldDataset:
    """Fold de ventanas reales (12 + 3 meses) con una moneda y todo ceros."""
    train_start, start, test_end = fold_windows(test_start)
    times = pd.date_range(train_start, test_end, freq=step_of(horizon), inclusive="left")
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
