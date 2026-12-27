"""Tests del salto minimo de precio y de la exclusion del factor que decide (MIAX-246)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.eval import beta_study
from miax.eval.beta_study import FoldData, load_fold
from miax.features.tick import coarse_tick_symbols, monthly_tick_bps, price_tick_share
from miax.ingest import save_klines
from miax.ingest.klines import KLINE_COLUMNS, KLINE_DTYPES
from miax.ingest.universe import to_ms

SEED = 246
ONE_MIN = pd.Timedelta(minutes=1)


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _save(base_dir: Path, symbol: str, times: pd.DatetimeIndex, close: np.ndarray) -> None:
    """Guarda velas de 1 min con esos cierres en `times`."""
    open_times = np.array([to_ms(t) for t in times], dtype="int64")
    n = len(times)
    frame = pd.DataFrame(
        {
            "open_time": open_times,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": [1.0] * n,
            "close_time": open_times + 59_999,
            "quote_asset_volume": [100.0] * n,
            "num_trades": [5] * n,
            "taker_buy_base": [0.5] * n,
            "taker_buy_quote": [5.0] * n,
            "ignore": [0.0] * n,
        },
        columns=KLINE_COLUMNS,
    ).astype(KLINE_DTYPES)
    save_klines(frame, symbol, "1m", base_dir=base_dir)


def _save_months(base_dir: Path, symbol: str, months: dict[str, list[float]]) -> None:
    """Unas pocas velas al principio de cada mes."""
    times: list[pd.Timestamp] = []
    close: list[float] = []
    for month, values in months.items():
        times += list(pd.date_range(f"{month}-01", periods=len(values), freq="min", tz="UTC"))
        close += values
    _save(base_dir, symbol, pd.DatetimeIndex(times), np.array(close))


FINE = [100.0, 100.01, 100.0, 100.01, 100.0]  # salto de 1 pb
COARSE = [1.0, 1.01, 1.0, 1.01, 1.0]  # salto de 100 pb
YEAR = [f"2023-{m:02d}" for m in range(1, 13)]


# --- la medida -------------------------------------------------------------------------------


def test_one_bad_month_out_of_twelve_excludes_even_with_small_median(tmp_path: Path) -> None:
    """Un solo mes por encima del limite basta, aunque la mediana de los meses sea de 1 pb."""
    _save_months(tmp_path, "AAAUSDT", {m: COARSE if m == "2023-07" else FINE for m in YEAR})
    _save_months(tmp_path, "BBBUSDT", {m: FINE for m in YEAR})
    symbols = ["AAAUSDT", "BBBUSDT"]
    start, end = _ts("2023-01-01"), _ts("2024-01-01")
    median = price_tick_share(symbols, start, end, base_dir=tmp_path)
    assert median["AAAUSDT"] == pytest.approx(1.0, rel=1e-3)
    assert coarse_tick_symbols(symbols, start, end, base_dir=tmp_path) == ("AAAUSDT",)
    monthly = monthly_tick_bps(symbols, start, end, base_dir=tmp_path)
    assert len(monthly) == 12
    assert int((monthly["AAAUSDT"] > 50).sum()) == 1


def test_limit_is_strict_and_keeps_input_order(tmp_path: Path) -> None:
    """Exactamente 50 pb no sale; un poco por encima, si; el orden es el de entrada."""
    # Mediana 200 y salto 1: 50 pb exactos.
    _save_months(tmp_path, "EXACTUSDT", {"2023-01": [200.0, 200.0, 201.0, 200.0, 200.0]})
    _save_months(tmp_path, "ZOVERUSDT", {"2023-01": [200.0, 200.0, 201.01, 200.0, 200.0]})
    _save_months(tmp_path, "AOVERUSDT", {"2023-01": COARSE})
    symbols = ["ZOVERUSDT", "EXACTUSDT", "AOVERUSDT"]
    start, end = _ts("2023-01-01"), _ts("2023-02-01")
    monthly = monthly_tick_bps(symbols, start, end, base_dir=tmp_path)
    assert monthly["EXACTUSDT"].iloc[0] == 50.0
    assert monthly["ZOVERUSDT"].iloc[0] == pytest.approx(50.5)
    out = coarse_tick_symbols(symbols, start, end, base_dir=tmp_path)
    assert out == ("ZOVERUSDT", "AOVERUSDT")
    assert out == coarse_tick_symbols(symbols, start, end, base_dir=tmp_path)  # determinista


def test_window_is_half_open(tmp_path: Path) -> None:
    """Cuenta `[start, end)`: la vela que abre en `start` si, la que abre en `end` no."""
    times = pd.DatetimeIndex(
        [_ts("2023-01-09 23:59"), _ts("2023-01-10 00:00"), _ts("2023-01-10 00:01")]
    ).append(pd.DatetimeIndex([_ts("2023-01-20 00:00")]))
    _save(tmp_path, "AAAUSDT", times, np.array([2.0, 1.0, 1.0, 1.01]))
    start = _ts("2023-01-10")
    # Antes de `start` hay un salto de 1.0 y en `end` uno de 0.01: ninguno cuenta.
    assert coarse_tick_symbols(["AAAUSDT"], start, _ts("2023-01-20"), base_dir=tmp_path) == ()
    after = _ts("2023-01-20 00:01")
    assert coarse_tick_symbols(["AAAUSDT"], start, after, base_dir=tmp_path) == ("AAAUSDT",)


def test_no_data_no_steps_and_empty_input(tmp_path: Path) -> None:
    """Sin velas, sin saltos (precio constante), todo NaN o sin monedas: no se excluye a nadie."""
    _save_months(tmp_path, "FLATUSDT", {"2023-01": [1.0] * 5})
    _save_months(tmp_path, "NANUSDT", {"2023-01": [np.nan] * 5})
    start, end = _ts("2023-01-01"), _ts("2023-02-01")
    symbols = ["FLATUSDT", "NANUSDT", "MISSINGUSDT"]
    assert coarse_tick_symbols(symbols, start, end, base_dir=tmp_path) == ()
    assert price_tick_share(symbols, start, end, base_dir=tmp_path).isna().all()
    assert coarse_tick_symbols([], start, end, base_dir=tmp_path) == ()


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_limit_raises(tmp_path: Path, limit: float) -> None:
    """Un limite que no es finito y positivo es ValueError."""
    with pytest.raises(ValueError, match="max_tick_bps"):
        coarse_tick_symbols(
            ["AAAUSDT"], _ts("2023-01-01"), _ts("2023-02-01"), max_tick_bps=limit, base_dir=tmp_path
        )


# --- fuga: load_fold real sobre velas sinteticas ---------------------------------------------

SYMBOLS = ["FINEUSDT", "FLATUSDT", "LASTUSDT"]
# (inicio de train, inicio de test, fin de test). Con test a principio de mes, el test cae en un
# mes aparte; a mitad de mes, comparte mes con el final del train.
WINDOWS = {
    "quarter": (_ts("2024-03-24"), _ts("2024-04-01"), _ts("2024-04-04")),
    "mid_month": (_ts("2024-04-07"), _ts("2024-04-15"), _ts("2024-04-18")),
}


def _fold_cache(base_dir: Path, window: tuple, *, alter_test: bool) -> Path:
    """FINE con saltos finos, FLAT constante y LAST con un solo salto en la ultima vela de train."""
    train_start, test_start, test_end = window
    times = pd.date_range(
        train_start - pd.Timedelta(days=8), test_end, freq="min", inclusive="left"
    )
    n = len(times)
    rng = np.random.default_rng(SEED)
    closes = {
        "FINEUSDT": 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, n))),
        "FLATUSDT": np.ones(n),
        "LASTUSDT": np.ones(n),
    }
    closes["LASTUSDT"][times >= test_start - ONE_MIN] = 1.01
    if alter_test:
        test = np.asarray(times >= test_start)
        # La primera vela alterada es la que abre justo en test_start.
        jumps = np.where(np.arange(int(test.sum())) % 2 == 0, 2.0, 1.0)
        for close in closes.values():
            close[test] = jumps
    for symbol, close in closes.items():
        _save(base_dir, symbol, times, close)
    return base_dir


def _load(base_dir: Path, window: tuple, **kwargs: object) -> FoldData:
    _, test_start, test_end = window
    universe = pd.DataFrame({"period_start": test_start, "period_end": test_end, "symbol": SYMBOLS})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(beta_study, "fold_windows", lambda start, **kw: window)
        return load_fold(
            test_start, universe=universe, base_dir=base_dir, cache_dir=base_dir / "panel", **kwargs
        )


@pytest.mark.parametrize("name", list(WINDOWS))
def test_load_fold_exclusion_ignores_the_test_period(tmp_path: Path, name: str) -> None:
    """Saltos enormes en test (desde `test_start`) no cambian `factor_excluded`."""
    window = WINDOWS[name]
    base = _load(_fold_cache(tmp_path / "base", window, alter_test=False), window)
    altered = _load(_fold_cache(tmp_path / "altered", window, alter_test=True), window)
    assert base.kept == altered.kept == SYMBOLS
    # LAST sale solo por la ultima vela del train.
    assert base.factor_excluded == ("LASTUSDT",)
    assert altered.factor_excluded == base.factor_excluded
    pd.testing.assert_frame_equal(base.returns_train, altered.returns_train, check_exact=True)
    # Control: la alteracion si llega al test.
    assert not base.returns_test.equals(altered.returns_test)


def test_load_fold_max_tick_bps_parameter(tmp_path: Path) -> None:
    """`None` no excluye a nadie, el limite se respeta y un valor invalido es ValueError."""
    window = WINDOWS["quarter"]
    cache = _fold_cache(tmp_path, window, alter_test=False)
    none = _load(cache, window, max_tick_bps=None)
    assert none.factor_excluded == () and none.kept == SYMBOLS
    assert _load(cache, window, max_tick_bps=200.0).factor_excluded == ()
    with pytest.raises(ValueError, match="max_tick_bps"):
        _load(cache, window, max_tick_bps=0.0)
