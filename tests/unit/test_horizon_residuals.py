"""Tests de `horizon_residuals` (MIAX-082): cache sintetica, sin red ni cache real."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.eval import beta_study as study_module
from miax.eval import epps_control as epps
from miax.eval import factor_sensitivity, horizon_residuals, project_fixed
from miax.eval.beta_study import FactorFitError, FoldData
from miax.features.factor_mean import MeanFactor
from miax.features.resample import horizon_returns_from_cache
from miax.features.returns import returns_from_cache
from miax.graph import build_edges, fdr_table, lead_lag_pvalues, run_pcmci
from miax.ingest import save_klines
from miax.ingest.klines import KLINE_COLUMNS, KLINE_DTYPES
from miax.ingest.universe import to_ms

SEED = 82
MIN_MS = 60_000
ONE_MIN = pd.Timedelta(minutes=1)
STEP = pd.Timedelta(minutes=5)
DATA_START = pd.Timestamp("2024-01-01", tz="UTC")
TRAIN_START = pd.Timestamp("2024-01-02", tz="UTC")
TEST_START = pd.Timestamp("2024-01-08", tz="UTC")
TEST_END = pd.Timestamp("2024-01-10", tz="UTC")
# Un dia de velas posterior a test_end, para poder alterar tambien lo que hay despues del test.
N_MINUTES = 10 * 1440
# A proposito sin orden alfabetico: las columnas deben salir en el orden de `kept`.
SYMBOLS = ["BTCUSDT", "CCCUSDT", "AAAUSDT", "BBBUSDT"]
LEADER, FOLLOWER = "AAAUSDT", "BBBUSDT"
PARTS = ["train", "test"]


def _closes() -> dict[str, np.ndarray]:
    """Cierres de 1 min con factor comun y `LEADER` adelantando 5 min a `FOLLOWER`."""
    rng = np.random.default_rng(SEED)
    factor = rng.normal(0.0, 0.001, N_MINUTES)
    noise = {s: rng.normal(0.0, 0.001, N_MINUTES) for s in SYMBOLS}
    # La causa es anterior al efecto: el seguidor en t usa el ruido del lider en t-5.
    noise[FOLLOWER][5:] += 0.9 * noise[LEADER][:-5]
    return {
        s: 100.0 * np.exp(np.cumsum((0.7 + 0.2 * k) * factor + noise[s]))
        for k, s in enumerate(SYMBOLS)
    }


def _minute(moment: pd.Timestamp) -> int:
    """Posicion de la vela que abre en `moment`."""
    return int((moment - DATA_START) // ONE_MIN)


def _write_cache(
    base_dir: Path, closes: dict[str, np.ndarray], drop: dict[str, slice] | None = None
) -> Path:
    """Guarda las velas de 1 min de cada simbolo, sin las filas de `drop`."""
    for symbol, close in closes.items():
        keep = np.ones(len(close), dtype=bool)
        if drop and symbol in drop:
            keep[drop[symbol]] = False
        rows = np.flatnonzero(keep)
        open_times = to_ms(DATA_START) + rows * MIN_MS
        n = len(rows)
        frame = pd.DataFrame(
            {
                "open_time": open_times,
                "open": close[rows],
                "high": close[rows],
                "low": close[rows],
                "close": close[rows],
                "volume": [1.0] * n,
                "close_time": open_times + MIN_MS - 1,
                "quote_asset_volume": [100.0] * n,
                "num_trades": [5] * n,
                "taker_buy_base": [0.5] * n,
                "taker_buy_quote": [5.0] * n,
                "ignore": [0.0] * n,
            },
            columns=KLINE_COLUMNS,
        ).astype(KLINE_DTYPES)
        save_klines(frame, symbol, "1m", base_dir=base_dir)
    return base_dir


def _perturbed(
    base_dir: Path, closes: dict[str, np.ndarray], start: pd.Timestamp, end: pd.Timestamp
) -> Path:
    """Cache igual salvo las velas que abren en `[start, end)`, alteradas brutalmente."""
    rng = np.random.default_rng(SEED + 1)
    lo, hi = _minute(start), _minute(end)
    changed = {}
    for symbol, close in closes.items():
        out = close.copy()
        out[lo:hi] *= np.exp(rng.normal(0.0, 0.3, hi - lo))
        changed[symbol] = out
    return _write_cache(base_dir, changed)


def _data_end() -> pd.Timestamp:
    return DATA_START + N_MINUTES * ONE_MIN


def _make_fold(base_dir: Path) -> FoldData:
    """Fold con los retornos de 1 min leidos de la cache."""
    returns = [
        returns_from_cache(SYMBOLS, "1m", to_ms(start), to_ms(end), base_dir=base_dir)
        for start, end in ((TRAIN_START, TEST_START), (TEST_START, TEST_END))
    ]
    return FoldData(
        "2024-01-08",
        list(SYMBOLS),
        list(SYMBOLS),
        pd.Series(1.0, index=SYMBOLS),
        returns[0],
        returns[1],
        TRAIN_START,
        TEST_START,
        TEST_END,
    )


@pytest.fixture(scope="module")
def closes() -> dict[str, np.ndarray]:
    """Cierres sinteticos compartidos."""
    return _closes()


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory, closes: dict[str, np.ndarray]) -> Path:
    """Cache sintetica sin alterar."""
    return _write_cache(tmp_path_factory.mktemp("klines"), closes)


@pytest.fixture(scope="module")
def fold(cache: Path) -> FoldData:
    """Fold sobre la cache sintetica."""
    return _make_fold(cache)


def _run(fold: FoldData, base_dir: Path, part: str, horizon: str = "5m") -> pd.DataFrame:
    return horizon_residuals(fold, MeanFactor, horizon, part=part, base_dir=base_dir)


# --- fuga de datos ------------------------------------------------------------------------------


@pytest.mark.parametrize("first_changed", [TEST_START - STEP, TEST_START])
def test_train_residuals_ignore_everything_from_test_start(
    fold: FoldData,
    cache: Path,
    closes: dict[str, np.ndarray],
    tmp_path: Path,
    first_changed: pd.Timestamp,
) -> None:
    """Alterar desde test_start (o la barra que cierra en el) no cambia ni un bit del train."""
    altered = _perturbed(tmp_path, closes, first_changed, _data_end())
    before = _run(fold, cache, "train")
    after = _run(fold, altered, "train")
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    # Control: la alteracion si llega a la cache, el test cambia.
    assert not _run(fold, cache, "test").equals(_run(fold, altered, "test"))


def test_default_part_is_train(fold: FoldData, cache: Path) -> None:
    """Sin `part` se devuelven los residuos del train."""
    out = horizon_residuals(fold, MeanFactor, base_dir=cache)
    pd.testing.assert_frame_equal(out, _run(fold, cache, "train"), check_exact=True)


@pytest.mark.parametrize(
    "cut",
    [TEST_START + pd.Timedelta(hours=7, minutes=5), TEST_START + pd.Timedelta(days=1, hours=3)],
)
def test_test_residuals_up_to_t_ignore_later_candles(
    fold: FoldData,
    cache: Path,
    closes: dict[str, np.ndarray],
    tmp_path: Path,
    cut: pd.Timestamp,
) -> None:
    """La fila tau cierra en tau: alterar velas que abren desde t no cambia las filas <= t."""
    altered = _perturbed(tmp_path, closes, cut, _data_end())
    before = _run(fold, cache, "test")
    after = _run(fold, altered, "test")
    pd.testing.assert_frame_equal(before.loc[:cut], after.loc[:cut], check_exact=True)
    later_before = before[before.index > cut]
    later_after = after[after.index > cut]
    assert len(later_before) > 0
    # Control positivo: desde la primera fila posterior cambia todo.
    assert (later_before.iloc[0] != later_after.iloc[0]).all()
    assert ((later_before - later_after).abs() > 0).to_numpy().mean() > 0.99


def test_changing_train_changes_test_residuals(
    fold: FoldData, cache: Path, closes: dict[str, np.ndarray], tmp_path: Path
) -> None:
    """Las betas salen del train: alterarlo mueve residuos de test cuyos retornos no cambian."""
    altered = _perturbed(tmp_path, closes, TRAIN_START, TEST_START - pd.Timedelta(hours=1))
    before = _run(fold, cache, "test")
    after = _run(fold, altered, "test")
    assert ((before - after).abs() > 1e-6).to_numpy().mean() > 0.9


def test_train_part_never_reads_past_test_start(
    fold: FoldData, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Con part='train' ninguna lectura de retornos acaba despues de test_start."""
    calls: list[tuple[int, int]] = []

    def spy(symbols, horizon, start_ms, end_ms, **kwargs):  # noqa: ANN001, ANN003, ANN202
        calls.append((start_ms, end_ms))
        return horizon_returns_from_cache(symbols, horizon, start_ms, end_ms, **kwargs)

    monkeypatch.setattr(study_module, "horizon_returns_from_cache", spy)
    _run(fold, cache, "train")
    assert calls == [(to_ms(TRAIN_START), to_ms(TEST_START))]


# --- indices, valores y huecos ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("part", "start", "end"),
    [("train", TRAIN_START, TEST_START), ("test", TEST_START, TEST_END)],
)
def test_index_and_columns(
    fold: FoldData, cache: Path, part: str, start: pd.Timestamp, end: pd.Timestamp
) -> None:
    """Rejilla UTC de 5 min en [inicio, fin), un quinto de las filas de 1 min, columnas = kept."""
    order = list(reversed(SYMBOLS))
    out = _run(fold._replace(kept=order), cache, part)
    grid = pd.date_range(start, end, freq="5min", inclusive="left")
    assert str(out.index.tz) == "UTC"
    np.testing.assert_array_equal(out.index.to_numpy(), grid.to_numpy())
    one_minute = fold.returns_train if part == "train" else fold.returns_test
    assert len(out) * 5 == len(one_minute)
    assert list(out.columns) == order


def _manual_returns(
    closes: dict[str, np.ndarray], start: pd.Timestamp, end: pd.Timestamp
) -> np.ndarray:
    """Retorno log de 5 min a mano: la fila tau usa los cierres de las velas tau-1m y tau-6m."""
    taus = pd.date_range(start, end, freq="5min", inclusive="left")
    last = ((taus - DATA_START) // ONE_MIN).to_numpy() - 1
    return np.column_stack([np.log(closes[s][last] / closes[s][last - 5]) for s in SYMBOLS])


@pytest.mark.parametrize("part", PARTS)
def test_values_match_manual_computation(
    fold: FoldData, cache: Path, closes: dict[str, np.ndarray], part: str
) -> None:
    """Coincide con r - beta*media calculado a mano, con beta = cov/var solo del train."""
    train = _manual_returns(closes, TRAIN_START, TEST_START)
    mean = train.mean(axis=1)
    centered = mean - mean.mean()
    betas = centered @ (train - train.mean(axis=0)) / (centered @ centered)
    target = train if part == "train" else _manual_returns(closes, TEST_START, TEST_END)
    expected = target - target.mean(axis=1)[:, None] * betas[None, :]
    out = _run(fold, cache, part)
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("part", PARTS)
def test_one_minute_uses_fold_returns_without_cache(
    fold: FoldData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str
) -> None:
    """A 1m no se lee la cache y el resultado es el de `project_fixed` sobre el fold."""

    def forbidden(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("a 1m no se debe leer la cache")

    monkeypatch.setattr(study_module, "horizon_returns_from_cache", forbidden)
    target = fold.returns_train if part == "train" else fold.returns_test
    expected = project_fixed(MeanFactor, fold.returns_train, target).residuals
    out = _run(fold, tmp_path / "no-existe", part, horizon="1m")
    pd.testing.assert_frame_equal(out, expected, check_exact=True)


@pytest.mark.parametrize(
    ("part", "gap_start"),
    [
        ("train", TRAIN_START + pd.Timedelta(days=2)),
        ("test", TEST_START + pd.Timedelta(hours=10)),
    ],
)
def test_gaps_stay_nan(
    closes: dict[str, np.ndarray], tmp_path: Path, part: str, gap_start: pd.Timestamp
) -> None:
    """30 minutos sin velas dejan NaN en 7 filas de esa moneda (6 barras y la siguiente)."""
    first = _minute(gap_start)
    base = _write_cache(tmp_path, closes, drop={LEADER: slice(first, first + 30)})
    out = _run(_make_fold(base), base, part)
    expected = pd.date_range(gap_start + STEP, periods=7, freq="5min")
    missing = out.index[out[LEADER].isna()]
    np.testing.assert_array_equal(missing.to_numpy(), expected.to_numpy())
    others = out.drop(columns=LEADER)
    assert others.notna().all().all()
    assert not (out == 0).any().any()


# --- errores, contrato y determinismo -----------------------------------------------------------


@pytest.mark.parametrize("part", ["", "Train", "val", "both"])
def test_invalid_part_fails_before_reading(
    fold: FoldData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: str
) -> None:
    """Un `part` desconocido lanza ValueError sin leer la cache ni crear el modelo."""

    def forbidden(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("no se debe llegar aqui")

    monkeypatch.setattr(study_module, "horizon_returns_from_cache", forbidden)
    for horizon in ("1m", "5m"):
        with pytest.raises(ValueError, match="part"):
            horizon_residuals(fold, forbidden, horizon, part=part, base_dir=tmp_path)


@pytest.mark.parametrize("horizon", ["abc", "90s", "1M", ""])
def test_invalid_horizon_raises(fold: FoldData, cache: Path, horizon: str) -> None:
    """Un horizonte que no es un multiplo de 1 min lanza ValueError."""
    with pytest.raises(ValueError):
        _run(fold, cache, "train", horizon=horizon)


class _BrokenFit(MeanFactor):
    """Modelo cuyo ajuste siempre falla."""

    def _fit(self, returns: pd.DataFrame) -> None:
        raise ValueError("ajuste imposible")


@pytest.mark.parametrize("horizon", ["1m", "5m"])
@pytest.mark.parametrize("part", PARTS)
def test_failed_fit_raises_factor_fit_error(
    fold: FoldData, cache: Path, part: str, horizon: str
) -> None:
    """Un ajuste fallido no devuelve un panel de NaN: lanza FactorFitError."""
    with pytest.raises(FactorFitError, match=f"ajuste del factor a {horizon} fallido"):
        horizon_residuals(fold, _BrokenFit, horizon, part=part, base_dir=cache)


@pytest.mark.parametrize("horizon", ["1m", "5m"])
@pytest.mark.parametrize("part", PARTS)
def test_all_nan_residuals_raise_factor_fit_error(
    fold: FoldData, cache: Path, part: str, horizon: str
) -> None:
    """Un train con menos filas que `min_periods` deja todo NaN y lanza FactorFitError."""

    def short_train() -> MeanFactor:
        return MeanFactor(min_periods=len(fold.returns_train) + 1)

    with pytest.raises(FactorFitError, match="sin ningun dato"):
        horizon_residuals(fold, short_train, horizon, part=part, base_dir=cache)


@pytest.mark.parametrize("part", PARTS)
def test_one_coin_without_beta_does_not_raise(
    closes: dict[str, np.ndarray], tmp_path: Path, part: str
) -> None:
    """Una moneda sin beta (train casi vacio) queda en NaN y las demas siguen validas."""
    # Solo le queda el ultimo dia de train: 288 barras de 5 min, menos que las 1000 del minimo.
    missing = slice(_minute(TRAIN_START), _minute(TEST_START - pd.Timedelta(days=1)))
    base = _write_cache(tmp_path, closes, drop={LEADER: missing})
    out = _run(_make_fold(base), base, part)
    assert out[LEADER].isna().all()
    assert out.drop(columns=LEADER).notna().all().all()


def test_factor_fit_error_is_one_value_error() -> None:
    """La excepcion movida es la misma desde los dos modulos y sigue siendo ValueError."""
    assert factor_sensitivity.FactorFitError is study_module.FactorFitError
    assert issubclass(FactorFitError, ValueError)


@pytest.mark.parametrize("horizon", ["1m", "5m"])
@pytest.mark.parametrize("part", PARTS)
def test_deterministic_and_does_not_mutate_fold(
    fold: FoldData, cache: Path, part: str, horizon: str
) -> None:
    """Dos llamadas dan lo mismo bit a bit y el fold queda intacto."""
    frames = (fold.returns_train.copy(), fold.returns_test.copy(), fold.train_valid.copy())
    symbols, kept = list(fold.symbols), list(fold.kept)
    first = _run(fold, cache, part, horizon=horizon)
    second = _run(fold, cache, part, horizon=horizon)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    pd.testing.assert_frame_equal(fold.returns_train, frames[0], check_exact=True)
    pd.testing.assert_frame_equal(fold.returns_test, frames[1], check_exact=True)
    pd.testing.assert_series_equal(fold.train_valid, frames[2], check_exact=True)
    assert (fold.symbols, fold.kept) == (symbols, kept)


# --- consumidores -------------------------------------------------------------------------------


def test_edges_5m_matches_previous_recipe(fold: FoldData, cache: Path) -> None:
    """`_edges_5m` da lo mismo que leer train y test a 5 min y proyectar a mano."""
    train, test = (
        horizon_returns_from_cache(SYMBOLS, "5m", to_ms(start), to_ms(end), base_dir=cache)
        for start, end in ((TRAIN_START, TEST_START), (TEST_START, TEST_END))
    )
    residuals = project_fixed(MeanFactor, train, test).residuals
    params = {"n_shifts": 19, "min_obs": 200, "min_shift_rows": 50}
    table = lead_lag_pvalues(residuals, max_lag=1, lags=[1], **params)
    expected = build_edges(fdr_table(table, 0.5, method="bh"))
    out = epps._edges_5m(fold, alpha=0.5, base_dir=cache, **params)
    assert len(expected) > 0
    pd.testing.assert_frame_equal(out, expected, check_exact=True)


def test_output_feeds_pcmci_and_recovers_lead(fold: FoldData, cache: Path) -> None:
    """Los residuos a 5 min entran en PCMCI y recuperan el adelanto de una barra."""
    result = run_pcmci(_run(fold, cache, "train"), tau_max=1)
    assert result.symbols == tuple(SYMBOLS)
    i, j = result.symbols.index(LEADER), result.symbols.index(FOLLOWER)
    assert result.val[i, j, 1] > 0.3
    assert result.p_value[i, j, 1] < 1e-10
    assert result.val[i, j, 1] > abs(result.val[j, i, 1]) + 0.2


class _EmptyOn:
    """Modelo de juguete cuyo residuo es todo NaN en el tramo que empieza en `start`."""

    def __init__(self, start: pd.Timestamp) -> None:
        self.start = start

    def fit(self, returns: pd.DataFrame) -> None:
        """No ajusta nada."""

    def excluding(self, symbols: object) -> _EmptyOn:
        return self

    def transform(self, returns: pd.DataFrame) -> pd.DataFrame:
        return returns * (np.nan if returns.index[0] == self.start else 1.0)

    def factors(self, returns: pd.DataFrame) -> pd.DataFrame:
        return returns.iloc[:, :1]


@pytest.mark.parametrize("start", [TRAIN_START, TEST_START])
def test_all_fails_if_either_part_has_no_residuals(
    fold: FoldData, tmp_path: Path, start: pd.Timestamp
) -> None:
    """Con `part="all"` basta un tramo sin ningun residuo para lanzar FactorFitError."""
    with pytest.raises(FactorFitError, match="sin ningun dato"):
        horizon_residuals(
            fold, lambda: _EmptyOn(start), "1m", part="all", base_dir=tmp_path / "no-existe"
        )
