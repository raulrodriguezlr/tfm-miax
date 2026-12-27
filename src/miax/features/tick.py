"""Salto minimo de precio de cada moneda, relativo a su precio, medido mes natural a mes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from miax.ingest.store import DEFAULT_BASE_DIR, load_klines
from miax.ingest.universe import to_ms

DEFAULT_MAX_TICK_BPS = 50.0


def monthly_tick_bps(
    symbols: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    rel_tolerance: float = 1e-9,
) -> pd.DataFrame:
    """Salto minimo no nulo entre cierres entre el cierre mediano, mes UTC x moneda, en pb.

    Un salto menor que `rel_tolerance` veces la mediana es redondeo; `NaN` sin saltos o sin datos.
    """
    columns: list[dict[pd.Period, float]] = []
    for symbol in symbols:
        # Sin fuga: ventana `[start, end)` que fija quien llama; `end - 1` deja fuera la vela
        # que abre en `end`.
        candles = load_klines(
            symbol,
            "1m",
            base_dir=base_dir,
            start_ms=to_ms(start),
            end_ms=to_ms(end) - 1,
            columns=["close"],
        )
        candles = candles[np.isfinite(candles["close"]) & (candles["close"] > 0)]
        # Por mes: Binance cambia el salto a mitad de trimestre y el fino taparia al resto.
        month = pd.to_datetime(candles["open_time"], unit="ms").dt.to_period("M")
        shares: dict[pd.Period, float] = {}
        for period, values in candles["close"].groupby(month):
            close = values.to_numpy(dtype="float64")
            median = float(np.median(close))
            steps = np.abs(np.diff(close))
            steps = steps[steps > rel_tolerance * median]
            shares[period] = float(steps.min()) / median * 1e4 if steps.size else np.nan
        columns.append(shares)
    months = pd.PeriodIndex(sorted(set().union(*columns)), freq="M", name="month")
    data = np.full((len(months), len(columns)), np.nan)
    for j, shares in enumerate(columns):
        data[:, j] = [shares.get(month, np.nan) for month in months]
    return pd.DataFrame(data, index=months, columns=pd.Index(list(symbols), name="symbol"))


def price_tick_share(
    symbols: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    rel_tolerance: float = 1e-9,
) -> pd.Series:
    """Mediana por meses UTC de `[start, end)` del salto minimo no nulo entre el cierre mediano, pb.

    Un salto menor que `rel_tolerance` veces la mediana es redondeo; `NaN` sin ningun salto.
    """
    monthly = monthly_tick_bps(symbols, start, end, base_dir=base_dir, rel_tolerance=rel_tolerance)
    out = pd.Series(np.nan, index=pd.Index(list(symbols), name="symbol"), name="tick_bps")
    for j in range(monthly.shape[1]):
        shares = monthly.iloc[:, j].dropna().to_numpy()
        if shares.size:
            out.iloc[j] = float(np.median(shares))
    return out


def coarse_tick_symbols(
    symbols: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    max_tick_bps: float = DEFAULT_MAX_TICK_BPS,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    rel_tolerance: float = 1e-9,
) -> tuple[str, ...]:
    """Monedas cuyo salto supera (`>`) `max_tick_bps` en algun mes de `[start, end)`."""
    if not np.isfinite(max_tick_bps) or max_tick_bps <= 0:
        raise ValueError(f"max_tick_bps debe ser finito y > 0: {max_tick_bps}")
    monthly = monthly_tick_bps(symbols, start, end, base_dir=base_dir, rel_tolerance=rel_tolerance)
    # Un mes sin dato (NaN) no supera el limite.
    over = (monthly > max_tick_bps).any(axis=0).to_numpy()
    return tuple(symbol for symbol, is_over in zip(symbols, over, strict=True) if is_over)
