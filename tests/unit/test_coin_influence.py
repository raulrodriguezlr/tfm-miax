"""Tests de la influencia de cada moneda en el grafo (MIAX-237), sin red."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from os import environ
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.coin_influence as ci
from miax.eval.beta_study import FoldData, drop_symbols
from miax.eval.coin_influence import (
    COIN_COLUMNS,
    FOLD_COLUMNS,
    MONTH_COLUMNS,
    CoinInfluenceResult,
    price_tick_share,
    study_coin_influence,
    study_monthly_influence,
    write_coin_influence_tables,
    write_monthly_influence_table,
)
from miax.eval.factor_sensitivity import fold_edges
from miax.features.factor_mean import MeanFactor
from miax.graph.significance import DEFAULT_VOL_WINDOW, scale_residuals
from miax.ingest.klines import KLINE_COLUMNS
from miax.ingest.store import save_klines

COINS = [f"C{k}USDT" for k in range(12)]
# Parametros pequenos para que el calculo corra rapido.
FAST: dict[str, object] = {"n_shifts": 99, "min_obs": 200, "min_shift_rows": 50}
TESTS = ["2023-01-01", "2023-04-01"]
ROWS = 2500


def _returns(seed: int, start: pd.Timestamp, bounce: float, rows: int = ROWS) -> pd.DataFrame:
    """Mercado comun, dos relaciones reales (C1->C2, C3->C4) y C0 rebotando con `bounce`."""
    rng = np.random.default_rng(seed)
    idio = rng.normal(size=(rows, len(COINS)))
    idio[1:, 2] += 0.3 * idio[:-1, 1]
    idio[1:, 4] += 0.3 * idio[:-1, 3]
    data = idio + 2.0 * rng.normal(size=(rows, 1))
    # Rebote: ruido de precio que se deshace al minuto siguiente (autocorrelacion -0,5).
    noise = rng.normal(size=rows + 1)
    data[:, 0] += bounce * np.diff(noise)
    index = pd.date_range(start, periods=rows, freq="1min")
    return pd.DataFrame(data, index=index, columns=COINS)


def _fold(start: pd.Timestamp, bounce: float = 12.0) -> FoldData:
    return FoldData(
        f"{start:%Y-%m-%d}",
        COINS,
        COINS,
        pd.Series(1.0, index=COINS),
        _returns(start.month, start - pd.Timedelta(days=30), bounce),
        _returns(start.month + 100, start, bounce),
        start - pd.DateOffset(months=12),
        start,
        start + pd.DateOffset(months=3),
    )


def _fake_ticks(symbols: list[str], *args: object, **kwargs: object) -> pd.Series:
    ticks = {s: float(len(COINS) - k) for k, s in enumerate(COINS)}
    index = pd.Index(list(symbols), name="symbol")
    return pd.Series([ticks[s] for s in index], index=index, name="tick_bps", dtype="float64")


@pytest.fixture
def fake_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye la carga y el salto de precio (solo en el proceso padre)."""
    monkeypatch.setattr(ci, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(ci, "price_tick_share", _fake_ticks)


def _run(tests: list[str] = TESTS[:1], **kwargs: object) -> CoinInfluenceResult:
    base: dict[str, object] = {"universe": pd.DataFrame(), **FAST}
    return study_coin_influence(tests, **{**base, **kwargs})  # type: ignore[arg-type]


def test_bouncing_coin_has_the_largest_influence(fake_data: None) -> None:
    """Quitar la que rebota elimina las aristas espurias que el factor copia a las demas."""
    result = _run()
    coins = result.coins.set_index("symbol")
    assert list(result.coins.columns) == COIN_COLUMNS
    assert list(result.folds.columns) == FOLD_COLUMNS
    bouncing = coins.loc["C0USDT"]
    assert bouncing["drop_share"] > 0.7
    assert bouncing["autocorr_1"] < -0.3  # el rebote es autocorrelacion negativa
    assert bouncing["drop_share"] > coins["drop_share"].drop("C0USDT").max() + 0.3
    assert bouncing["n_others_without"] >= 2  # las dos relaciones reales siguen
    # Con todas las monedas, el grafo es el de `fold_edges`.
    edges = fold_edges(_fold(pd.Timestamp(TESTS[0], tz="UTC")), MeanFactor, **FAST)  # type: ignore[arg-type]
    assert (coins["n_edges"] == len(edges)).all()
    others = ~((edges["source"] == "C0USDT") | (edges["target"] == "C0USDT"))
    assert bouncing["n_others_with"] == others.sum()
    assert bouncing["drop_share"] == pytest.approx(
        1 - bouncing["n_others_without"] / bouncing["n_others_with"]
    )
    fold = result.folds.iloc[0]
    assert fold["top_symbol"] == "C0USDT" and fold["n_tested"] == len(COINS)
    assert fold["top_drop_share"] >= fold["second_drop_share"]
    assert np.isfinite(fold["spearman_tick"]) and np.isfinite(fold["spearman_autocorr"])
    assert (result.coins["error"] == "").all() and result.coins["residual_vol"].gt(0).all()


def test_without_bounce_no_coin_has_influence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin rebote quedan las relaciones reales y quitar una moneda apenas cambia nada."""
    monkeypatch.setattr(ci, "load_fold", lambda start, **kw: _fold(start, bounce=0.0))
    monkeypatch.setattr(ci, "price_tick_share", _fake_ticks)
    result = _run(symbols=[COINS[k] for k in (0, 1, 2, 3, 5, 7)])
    assert (result.coins["n_others_with"] >= 1).all()
    assert result.coins["drop_share"].abs().max() <= 0.35
    assert result.coins["drop_share"].median() == pytest.approx(0.0, abs=0.1)


def test_symbols_limit_and_absent_warning(fake_data: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Solo se prueban las pedidas; la ausente en todos se avisa; con menos de 5 no hay Spearman."""
    messages: list[str] = []
    monkeypatch.setattr(ci.logger, "warning", lambda text, *args: messages.append(text % args))
    result = _run(symbols=["C1USDT", "C0USDT", "PEPEUSDT"])
    assert result.coins["symbol"].tolist() == ["C0USDT", "C1USDT"]
    assert any("PEPEUSDT" in m and "C0USDT" not in m for m in messages)
    assert result.folds[["spearman_tick", "spearman_autocorr"]].isna().all().all()
    assert result.folds["n_symbols"].tolist() == [len(COINS)]
    assert result.folds["n_tested"].tolist() == [2]
    two = _run(symbols=["C1USDT", "C0USDT"], min_coins_spearman=2)
    assert two.folds["spearman_tick"].notna().all()


def test_jobs_2_equals_jobs_1(fake_data: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Con procesos sale lo mismo y el entorno de hilos queda como estaba."""
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    before = dict(environ)
    kwargs = {"symbols": ["C0USDT", "C3USDT"]}
    for a, b in zip(_run(TESTS, **kwargs), _run(TESTS, jobs=2, **kwargs), strict=True):
        pd.testing.assert_frame_equal(a, b)
    assert dict(environ) == before


def test_unexpected_error_stops_preparing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con `jobs > 1`, un fallo inesperado corta antes de cargar el fold siguiente."""
    loaded: list[pd.Timestamp] = []

    def load(start: pd.Timestamp, **kwargs: object) -> FoldData:
        loaded.append(start)
        return _fold(start)

    def boom(*args: object) -> None:
        raise RuntimeError("fallo inesperado")

    monkeypatch.setattr(ci, "load_fold", load)
    monkeypatch.setattr(ci, "price_tick_share", _fake_ticks)
    # Con hilos el sustituto de `_graph_task` tambien vale dentro del pool.
    monkeypatch.setattr(ci, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(ci, "_graph_task", boom)
    before = dict(environ)
    with pytest.raises(RuntimeError, match="fallo inesperado"):
        _run(TESTS, jobs=2)
    assert len(loaded) == 1
    assert dict(environ) == before


@pytest.mark.parametrize("jobs", [1, 2])
def test_fold_error_does_not_break(monkeypatch: pytest.MonkeyPatch, jobs: int) -> None:
    """Un fold sin filas suficientes queda con error; el otro sale normal."""

    def short_first(start: pd.Timestamp, **kwargs: object) -> FoldData:
        fold = _fold(start)
        if start.month == 1:
            fold = fold._replace(returns_test=fold.returns_test.iloc[:40])
        return fold

    monkeypatch.setattr(ci, "load_fold", short_first)
    monkeypatch.setattr(ci, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(ci, "price_tick_share", _fake_ticks)
    result = _run(TESTS, symbols=["C0USDT"], jobs=jobs)
    assert result.folds["error"].ne("").tolist() == [True, False]
    assert result.coins["drop_share"].isna().tolist() == [True, False]
    assert result.coins["tick_bps"].notna().all()


@pytest.mark.parametrize("failing_size", [len(COINS), len(COINS) - 1])
def test_factor_failure_is_recorded(
    fake_data: None, monkeypatch: pytest.MonkeyPatch, failing_size: int
) -> None:
    """Un ajuste fallido (con todas o sin una) queda en `error` sin parar el estudio."""
    original = ci.fold_residuals

    def residuals(fold: FoldData, make_model: object) -> pd.DataFrame:
        if len(fold.kept) == failing_size:
            raise ValueError("ajuste del factor fallido")
        return original(fold, make_model)  # type: ignore[arg-type]

    monkeypatch.setattr(ci, "fold_residuals", residuals)
    result = _run(symbols=["C0USDT"])
    assert result.coins["error"].tolist() == ["ajuste del factor fallido"]
    assert result.coins["drop_share"].isna().all()
    assert (result.folds["error"].iloc[0] != "") is (failing_size == len(COINS))


def _captured(
    monkeypatch: pytest.MonkeyPatch, fold: FoldData
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Residuos que llegan a cada grafo (con todas y sin C0) y la tabla de monedas."""
    seen: list[pd.DataFrame] = []

    def record(residuals: pd.DataFrame, params: object) -> tuple[pd.DataFrame, str]:
        seen.append(residuals)
        return pd.DataFrame(columns=["source", "target"]), ""

    monkeypatch.setattr(ci, "load_fold", lambda start, **kw: fold)
    monkeypatch.setattr(ci, "price_tick_share", _fake_ticks)
    monkeypatch.setattr(ci, "_graph_task", record)
    return seen, _run(symbols=["C0USDT"]).coins


def test_factor_is_not_fitted_on_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Antifuga: cambiar el futuro del test no cambia los residuos anteriores."""
    fold = _fold(pd.Timestamp(TESTS[0], tz="UTC"))
    changed = fold.returns_test.copy()
    half = ROWS // 2
    changed.iloc[half:, 1] = 5.0 * changed.iloc[half:, 1] + 3.0 * changed.iloc[half:, 2]
    before, _ = _captured(monkeypatch, fold)
    after, _ = _captured(monkeypatch, fold._replace(returns_test=changed))
    assert len(before) == len(after) == 2  # con todas y sin C0
    for a, b in zip(before, after, strict=True):
        pd.testing.assert_frame_equal(a.iloc[:half], b.iloc[:half])
        assert not a.iloc[half:].equals(b.iloc[half:])


def test_coin_stats_come_from_test_residuals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Autocorrelacion del residuo de test escalado y volatilidad sin escalar."""
    seen, coins = _captured(monkeypatch, _fold(pd.Timestamp(TESTS[0], tz="UTC")))
    residual = seen[0][["C0USDT"]]
    scaled = scale_residuals(residual, DEFAULT_VOL_WINDOW)["C0USDT"]
    assert coins["autocorr_1"].iloc[0] == pytest.approx(scaled.autocorr(1), rel=1e-9)
    assert coins["residual_vol"].iloc[0] == pytest.approx(residual["C0USDT"].std(), rel=1e-9)


def test_drop_symbols_removes_from_kept_and_returns() -> None:
    """Sale de `kept`, train y test; un simbolo que no esta se ignora."""
    fold = drop_symbols(_fold(pd.Timestamp(TESTS[0], tz="UTC")), ["C0USDT", "PEPEUSDT"])
    assert fold.kept == COINS[1:]
    assert list(fold.returns_train.columns) == list(fold.returns_test.columns) == COINS[1:]


def test_price_tick_share_by_hand(tmp_path: Path) -> None:
    """Salto minimo entre la mediana, con precios diminutos, ruido de coma flotante y periodo."""
    start = pd.Timestamp("2023-01-15", tz="UTC")
    end = start + pd.Timedelta(minutes=6)
    first = int(start.timestamp() * 1000) - 60_000
    # La primera y la ultima vela quedan fuera del periodo y traerian un salto menor.
    closes = [1.000001e-6, 1.00e-6, 1.01e-6, 1.01e-6 * (1 + 1e-15), 1.04e-6, 1.02e-6, 1.01e-6]
    closes.append(1.010001e-6)
    tiny = [value * 1e-4 for value in closes]
    for symbol, values in (("AUSDT", closes), ("BUSDT", [5.0] * 8), ("DUSDT", tiny)):
        frame = pd.DataFrame(0, index=range(8), columns=KLINE_COLUMNS)
        frame["open_time"] = [first + 60_000 * k for k in range(8)]
        frame["close"] = values
        save_klines(frame, symbol, "1m", base_dir=tmp_path)
    symbols = ["AUSDT", "BUSDT", "CUSDT", "DUSDT"]
    out = price_tick_share(symbols, start, end, base_dir=tmp_path)
    assert out["AUSDT"] == pytest.approx(0.01 / 1.01 * 1e4)
    assert out["DUSDT"] == pytest.approx(out["AUSDT"])
    assert out[["BUSDT", "CUSDT"]].isna().all()


def _save_months(base_dir: Path, months: dict[str, list[float]]) -> None:
    """Cachea AUSDT con unos cierres por minuto desde el dia 1 de cada mes."""
    for month, closes in months.items():
        first = int(pd.Timestamp(f"{month}-01", tz="UTC").timestamp() * 1000)
        frame = pd.DataFrame(0, index=range(len(closes)), columns=KLINE_COLUMNS)
        frame["open_time"] = [first + 60_000 * k for k in range(len(closes))]
        frame["close"] = closes
        save_klines(frame, "AUSDT", "1m", base_dir=base_dir)


def test_price_tick_share_takes_the_median_of_the_months(tmp_path: Path) -> None:
    """Un cambio de salto a mitad de trimestre no deja el fino; el mes sin saltos no cuenta."""
    _save_months(
        tmp_path,
        {
            "2023-01": [10.0, 10.1, 10.0],
            "2023-02": [10.0, 10.1, 10.0],
            "2023-03": [10.0, 10.001, 10.0],
            "2023-04": [10.0, 10.0, 10.0],
        },
    )
    start = pd.Timestamp("2023-01-01", tz="UTC")
    out = price_tick_share(["AUSDT"], start, start + pd.DateOffset(months=4), base_dir=tmp_path)
    assert out["AUSDT"] == pytest.approx(0.1 / 10.0 * 1e4)


def test_coin_row_without_other_edges_has_no_drop_share() -> None:
    """Si todas las aristas tocan a la moneda no hay proporcion que calcular."""
    edges = pd.DataFrame({"source": ["C0USDT"], "target": ["C1USDT"]})
    row = ci._coin_row("f", "C0USDT", (edges, ""), (edges.iloc[:0], ""))
    assert row["n_others_with"] == 0 and row["n_others_without"] == 0
    assert np.isnan(row["drop_share"])  # type: ignore[arg-type]


def test_spearman_autocorr_is_positive_when_influence_follows_bounce() -> None:
    """Mas influencia con autocorrelacion mas negativa da Spearman +1."""
    coins = pd.DataFrame(
        {
            "symbol": COINS[:5],
            "drop_share": [0.5, 0.4, 0.3, 0.2, 0.1],
            "autocorr_1": [-0.5, -0.4, -0.3, -0.2, -0.1],
            "tick_bps": [1.0, 2.0, 3.0, 4.0, 50.0],
        }
    )
    edges = pd.DataFrame({"source": ["C0USDT"], "target": ["C1USDT"]})
    row = ci._fold_row("f", 5, (edges, ""), coins, 5)
    assert row["spearman_autocorr"] == pytest.approx(1.0)
    assert row["spearman_tick"] == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "kwargs",
    [{"jobs": 0}, {"alpha": 0.0}, {"fdr_method": "x"}, {"max_lag": 0}, {"symbols": "PEPEUSDT"}],
)
def test_study_validates_before_loading(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Los parametros invalidos fallan antes de cargar datos."""

    def must_not_load(*a: object, **k: object) -> None:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(ci, "load_fold", must_not_load)
    monkeypatch.setattr(ci, "load_universe", must_not_load)
    with pytest.raises((TypeError, ValueError)):
        _run(**kwargs)


def _empty() -> CoinInfluenceResult:
    return CoinInfluenceResult(
        pd.DataFrame(columns=COIN_COLUMNS), pd.DataFrame(columns=FOLD_COLUMNS)
    )


def test_write_tables(tmp_path: Path) -> None:
    """Escribe los dos CSV con sus columnas."""
    paths = write_coin_influence_tables(_empty(), out_dir=tmp_path)
    assert [p.name for p in paths] == ["coin_influence_coins.csv", "coin_influence_folds.csv"]
    assert list(pd.read_csv(paths[0]).columns) == COIN_COLUMNS


def test_cli_ok_passes_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La CLI pasa `--tests`, `--symbols`, `--jobs` y `--rebuild` y escribe las tablas."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> CoinInfluenceResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _empty()

    monkeypatch.setattr(cli, "study_coin_influence", fake_study)
    argv = ["coin-influence", "--tests", "2024-01-01", "--symbols", "PEPEUSDT", "--jobs", "3"]
    assert cli.main([*argv, "--rebuild", "--out-dir", str(tmp_path)]) == 0
    assert calls == {
        "tests": ["2024-01-01"],
        "kwargs": {"symbols": ["PEPEUSDT"], "jobs": 3, "n_shifts": 199, "rebuild": True},
    }
    assert (tmp_path / "coin_influence_folds.csv").exists()


@pytest.mark.parametrize(
    ("argv", "code"),
    [
        (["--tests", "2024-02-15"], 2),
        (["--tests"], 2),
        (["--jobs", "0"], 2),
        (["--symbols"], 2),
        ([], 1),
    ],
)
def test_cli_error_codes(argv: list[str], code: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos dan 2 sin ejecutar; un fallo del trabajo da 1, no un traceback."""

    def boom(*a: object, **k: object) -> CoinInfluenceResult:
        raise RuntimeError("fallo")

    monkeypatch.setattr(cli, "study_coin_influence", boom)
    assert cli.main(["coin-influence", *argv]) == code


MONTHS = ["2023-01", "2023-02", "2023-03"]
MONTH_ROWS = 1200


def _month_fold(bouncing: str = "2023-02") -> FoldData:
    """Test de tres meses (un bloque al inicio de cada uno) con rebote solo en `bouncing`."""
    blocks = [
        _returns(
            200 + k, pd.Timestamp(f"{m}-01", tz="UTC"), 12.0 if m == bouncing else 0.0, MONTH_ROWS
        )
        for k, m in enumerate(MONTHS)
    ]
    fold = _fold(pd.Timestamp(TESTS[0], tz="UTC"))
    return fold._replace(returns_test=pd.concat(blocks))


def _patch_month(monkeypatch: pytest.MonkeyPatch, fold: FoldData) -> None:
    monkeypatch.setattr(ci, "load_fold", lambda start, **kw: fold)
    monkeypatch.setattr(ci, "price_tick_share", _fake_ticks)


def _monthly(symbols: list[str], **kwargs: object) -> pd.DataFrame:
    base: dict[str, object] = {"universe": pd.DataFrame(), **FAST}
    return study_monthly_influence(TESTS[0], symbols, **{**base, **kwargs})  # type: ignore[arg-type]


def test_monthly_influence_only_in_the_bouncing_month(monkeypatch: pytest.MonkeyPatch) -> None:
    """La caida al quitar la moneda es alta solo en el mes en que rebota."""
    _patch_month(monkeypatch, _month_fold())
    out = _monthly(["C0USDT"])
    assert list(out.columns) == MONTH_COLUMNS
    assert out["month"].tolist() == MONTHS
    drop = out.set_index("month")["drop_share"]
    assert drop["2023-02"] > 0.7
    assert drop[["2023-01", "2023-03"]].max() < 0.4
    autocorr = out.set_index("month")["autocorr_1"]
    assert autocorr["2023-02"] < -0.2 < autocorr["2023-01"]
    assert (out["error"] == "").all() and out["residual_vol"].gt(0).all()


def test_monthly_cuts_and_single_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cortes sin solape ni filas perdidas, `[inicio, fin)`, y un ajuste por moneda, no por mes."""
    fold = _fold(pd.Timestamp(TESTS[0], tz="UTC"))
    edges = ["2023-02-01", "2023-03-01", "2023-04-01"]
    index = pd.DatetimeIndex([pd.Timestamp("2023-01-01", tz="UTC")])
    for text in edges:
        cut = pd.Timestamp(text, tz="UTC")
        index = index.append(pd.date_range(cut - pd.Timedelta("2min"), periods=4, freq="1min"))
    test = fold.returns_test.iloc[: len(index)].set_axis(index)
    _patch_month(monkeypatch, fold._replace(returns_test=test))
    seen: list[pd.DataFrame] = []
    fits: list[int] = []
    original = ci.fold_residuals

    def residuals(data: FoldData, make_model: object) -> pd.DataFrame:
        fits.append(len(data.kept))
        return original(data, make_model)  # type: ignore[arg-type]

    def record(part: pd.DataFrame, params: object) -> tuple[pd.DataFrame, str]:
        seen.append(part)
        return pd.DataFrame(columns=["source", "target"]), ""

    monkeypatch.setattr(ci, "fold_residuals", residuals)
    monkeypatch.setattr(ci, "_graph_task", record)
    _monthly(["C0USDT"])
    assert fits == [len(COINS), len(COINS) - 1]
    assert len(seen) == 6
    for parts in (seen[:3], seen[3:]):  # con todas y sin C0
        joined = pd.concat(parts)
        assert joined.index.equals(index[index < fold.test_end])
        assert [sorted(set(p.index.month)) for p in parts] == [[1], [2], [3]]


def test_monthly_tick_uses_each_month_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """El salto de precio se pide una vez por mes y solo con su ventana `[inicio, fin)`."""
    _patch_month(monkeypatch, _month_fold())
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def ticks(
        symbols: list[str], start: pd.Timestamp, end: pd.Timestamp, **kwargs: object
    ) -> pd.Series:
        windows.append((start, end))
        return _fake_ticks(symbols)

    monkeypatch.setattr(ci, "price_tick_share", ticks)
    monkeypatch.setattr(
        ci, "_graph_task", lambda *a: (pd.DataFrame(columns=["source", "target"]), "")
    )
    _monthly(["C0USDT"])
    cuts = [pd.Timestamp(f"2023-0{m}-01", tz="UTC") for m in (1, 2, 3, 4)]
    assert windows == list(pairwise(cuts))


def test_monthly_is_not_fitted_on_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Antifuga: cambiar el ultimo mes del test no cambia los residuos de los anteriores."""
    fold = _month_fold()
    changed = fold.returns_test.copy()
    last = 2 * MONTH_ROWS
    changed.iloc[last:, 1] = 5.0 * changed.iloc[last:, 2] + 3.0
    runs: list[list[pd.DataFrame]] = []
    for data in (fold, fold._replace(returns_test=changed)):
        seen: list[pd.DataFrame] = []

        def record(
            part: pd.DataFrame, params: object, seen: list[pd.DataFrame] = seen
        ) -> tuple[pd.DataFrame, str]:
            seen.append(part)
            return pd.DataFrame(columns=["source", "target"]), ""

        _patch_month(monkeypatch, data)
        monkeypatch.setattr(ci, "_graph_task", record)
        _monthly(["C0USDT"])
        runs.append(seen)
    for position, (a, b) in enumerate(zip(*runs, strict=True)):
        assert a.equals(b) is (position % 3 != 2)


def test_monthly_jobs_2_equals_jobs_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repartir los grafos (aqui con hilos) no cambia la tabla."""
    _patch_month(monkeypatch, _month_fold())
    monkeypatch.setattr(ci, "ProcessPoolExecutor", ThreadPoolExecutor)
    pd.testing.assert_frame_equal(_monthly(["C0USDT"]), _monthly(["C0USDT"], jobs=2))


def test_monthly_failures_are_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un mes sin filas suficientes o sin filas queda con error; los demas salen."""
    fold = _month_fold()
    _patch_month(monkeypatch, fold._replace(returns_test=fold.returns_test.iloc[: MONTH_ROWS + 40]))
    out = _monthly(["C0USDT"])
    assert out["error"].ne("").tolist() == [False, True, True]
    assert out["drop_share"].isna().tolist() == [False, True, True]

    def fail(*args: object) -> pd.DataFrame:
        raise ValueError("ajuste del factor fallido")

    monkeypatch.setattr(ci, "fold_residuals", fail)
    out = _monthly(["C0USDT", "C1USDT"])
    assert len(out) == 6 and (out["error"] == "ajuste del factor fallido").all()


def test_monthly_absent_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    """La ausente se avisa y se salta; sin ninguna en el fold, `ValueError`."""
    _patch_month(monkeypatch, _month_fold())
    monkeypatch.setattr(
        ci, "_graph_task", lambda *a: (pd.DataFrame(columns=["source", "target"]), "")
    )
    messages: list[str] = []
    monkeypatch.setattr(ci.logger, "warning", lambda text, *args: messages.append(text % args))
    assert set(_monthly(["C0USDT", "PEPEUSDT"])["symbol"]) == {"C0USDT"}
    assert any("PEPEUSDT" in m for m in messages)
    with pytest.raises(ValueError, match="ningun simbolo"):
        _monthly(["PEPEUSDT"])


@pytest.mark.parametrize("kwargs", [{"jobs": 0}, {"n_shifts": 0}, {"symbols": "PEPEUSDT"}])
def test_monthly_validates_before_loading(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Los parametros invalidos fallan antes de cargar datos."""

    def must_not_load(*a: object, **k: object) -> None:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(ci, "load_fold", must_not_load)
    monkeypatch.setattr(ci, "load_universe", must_not_load)
    with pytest.raises((TypeError, ValueError)):
        _monthly(**{"symbols": ["C0USDT"], **kwargs})


def test_cli_by_month(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`--by-month` llama al estudio mensual, escribe su CSV y da 1 si falla."""
    calls: list[tuple[object, ...]] = []

    def fake(test: str, symbols: list[str], **kwargs: object) -> pd.DataFrame:
        calls.append((test, symbols, kwargs))
        return pd.DataFrame(columns=MONTH_COLUMNS)

    monkeypatch.setattr(cli, "study_monthly_influence", fake)
    argv = ["coin-influence", "--by-month", "--tests", "2024-01-01", "--symbols", "PEPEUSDT"]
    assert cli.main([*argv, "--n-shifts", "9", "--out-dir", str(tmp_path)]) == 0
    assert calls == [("2024-01-01", ["PEPEUSDT"], {"jobs": 1, "n_shifts": 9, "rebuild": False})]
    path = tmp_path / "coin_influence_months.csv"
    assert list(pd.read_csv(path).columns) == MONTH_COLUMNS
    assert write_monthly_influence_table(pd.read_csv(path), out_dir=tmp_path) == path

    def boom(*a: object, **k: object) -> pd.DataFrame:
        raise ValueError("ningun simbolo")

    monkeypatch.setattr(cli, "study_monthly_influence", boom)
    assert cli.main(argv) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["--by-month", "--symbols", "PEPEUSDT"],
        ["--by-month", "--tests", "2024-01-01"],
        ["--by-month", "--tests", "2024-01-01", "2024-04-01", "--symbols", "PEPEUSDT"],
        ["--n-shifts", "0"],
    ],
)
def test_cli_by_month_argument_errors(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos dan 2 sin ejecutar nada."""

    def must_not_run(*a: object, **k: object) -> None:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_coin_influence", must_not_run)
    monkeypatch.setattr(cli, "study_monthly_influence", must_not_run)
    assert cli.main(["coin-influence", *argv]) == 2


@pytest.mark.parametrize("monthly", [False, True])
def test_influence_studies_keep_every_coin_in_the_factor(
    monkeypatch: pytest.MonkeyPatch, monthly: bool
) -> None:
    """Los dos estudios cargan el fold con `max_tick_bps=None` (MIAX-246)."""
    seen: list[dict[str, object]] = []

    def load(start: pd.Timestamp, **kwargs: object) -> FoldData:
        seen.append(kwargs)
        return _month_fold() if monthly else _fold(start)

    monkeypatch.setattr(ci, "load_fold", load)
    monkeypatch.setattr(ci, "price_tick_share", _fake_ticks)
    monkeypatch.setattr(ci, "_graph_task", lambda residuals, params: (None, "sin grafo de prueba"))
    if monthly:
        _monthly([COINS[0]])
    else:
        _run(symbols=[COINS[0]])
    assert len(seen) == 1
    assert seen[0]["max_tick_bps"] is None
