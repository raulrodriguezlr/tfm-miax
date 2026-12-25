"""Tests del control de liquidez (MIAX-217): medidas, decision, estudio y CLI, sin red."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import combinations
from os import environ
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.liquidity_control as lc
from miax.eval.beta_study import FoldData
from miax.eval.factor_sensitivity import fold_edges
from miax.eval.liquidity_control import (
    COIN_COLUMNS,
    DECISION_COLUMNS,
    FOLD_COLUMNS,
    LiquidityResult,
    coin_liquidity,
    decide_liquidity,
    fold_graph,
    liquidity_direction,
    liquidity_measures,
    pair_asymmetry,
    permutation_pvalue,
    study_liquidity,
    write_liquidity_tables,
)
from miax.features.factor_mean import MeanFactor
from miax.ingest.klines import KLINE_COLUMNS
from miax.ingest.store import save_klines
from miax.utils.parallel import BLAS_VARIABLES, limited_blas_threads

COINS = [f"C{k}USDT" for k in range(10)]
# La primera es la mas liquida.
LIQUIDITY = pd.Series(np.arange(10, 0, -1, dtype="float64"), index=COINS)
# Parametros pequenos para que el calculo corra rapido.
FAST: dict[str, object] = {"n_shifts": 19, "min_obs": 200, "min_shift_rows": 50}
TESTS = ["2023-01-01", "2023-04-01"]


def _graph(reverse: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Aristas y pares en los que lidera la moneda mas liquida (o la menos, con `reverse`)."""
    edges, pairs = [], []
    net = dict.fromkeys(COINS, 0.0)
    for a, b in combinations(COINS, 2):
        source, target = (b, a) if reverse else (a, b)
        gap = abs(float(LIQUIDITY[a] - LIQUIDITY[b]))
        edges.append((source, target, 0.1))
        pairs += [(source, target, 0.1 + 0.01 * gap), (target, source, 0.1)]
        net[source] += 0.1
        net[target] -= 0.1
    return (
        pd.DataFrame(edges, columns=["source", "target", "weight"]),
        pd.DataFrame(pairs, columns=["source", "target", "corr"]),
        pd.Series(net),
    )


@pytest.mark.parametrize(("reverse", "sign"), [(False, 1.0), (True, -1.0)])
def test_measures_follow_the_direction(reverse: bool, sign: float) -> None:
    """Si lidera el liquido todo sale +1 con p minimo; al reves, -1."""
    out = liquidity_measures(*_graph(reverse), LIQUIDITY)
    assert out["excess"] == pytest.approx(sign)
    assert out["share_count"] == pytest.approx((sign + 1) / 2)
    assert out["share_weight"] == pytest.approx((sign + 1) / 2)
    assert (out["n_used"], out["n_ties"], out["n_missing"], out["n_pairs"]) == (45, 0, 0, 45)
    assert out["p_excess"] == pytest.approx(1 / 1000)
    assert out["asym_spearman"] * sign > 0.8 and out["p_asym"] == pytest.approx(1 / 1000)
    assert out["net_spearman"] == pytest.approx(sign) and out["p_net"] < 0.01


def test_random_graph_is_not_significant() -> None:
    """Direcciones y correlaciones al azar: ningun p significativo."""
    rng = np.random.default_rng(1)
    edges, pairs, _ = _graph()
    flip = rng.random(len(edges)) < 0.5
    edges.loc[flip, ["source", "target"]] = edges.loc[flip, ["target", "source"]].to_numpy()
    pairs["corr"] = rng.random(len(pairs))
    net = pd.Series(rng.normal(size=10), index=COINS)
    out = liquidity_measures(edges, pairs, net, LIQUIDITY)
    assert min(out["p_excess"], out["p_asym"], out["p_net"]) > 0.05


def test_ties_do_not_count() -> None:
    """Una arista entre monedas de igual liquidez sale del numerador y del denominador."""
    liquidity = pd.Series({"A": 2.0, "B": 2.0, "C": 1.0, "D": 4.0})
    edges = pd.DataFrame(
        [("A", "B", 0.9), ("A", "C", 0.3), ("C", "D", 0.1)],
        columns=["source", "target", "weight"],
    )
    out = liquidity_direction(edges, liquidity)
    assert (out["n_used"], out["n_ties"]) == (2, 1)
    assert out["share_count"] == pytest.approx(0.5)
    assert out["share_weight"] == pytest.approx(0.75)
    assert out["excess"] == pytest.approx(0.5)
    all_tied = liquidity_direction(edges, liquidity * 0 + 1)
    assert all_tied["n_used"] == 0 and np.isnan(all_tied["excess"])


def test_coin_without_liquidity_is_left_out_and_counted() -> None:
    """La moneda sin dato no cuenta en ninguna medida y suma en `n_missing`."""
    edges, pairs, net = _graph()
    liquidity = LIQUIDITY.copy()
    liquidity["C0USDT"] = np.nan
    out = liquidity_measures(edges, pairs, net, liquidity, n_perm=99)
    assert (out["n_missing"], out["n_used"], out["n_pairs"]) == (1, 36, 36)
    assert out["excess"] == pytest.approx(1.0)


def test_measures_do_not_depend_on_order() -> None:
    """Barajar filas de aristas, pares y monedas no cambia nada."""
    edges, pairs, net = _graph()
    rng = np.random.default_rng(5)
    edges["weight"] = rng.random(len(edges))
    pairs["corr"] = rng.random(len(pairs))
    shuffled = (
        edges.sample(frac=1, random_state=1),
        pairs.sample(frac=1, random_state=2),
        net.sample(frac=1, random_state=3),
        LIQUIDITY.sample(frac=1, random_state=4),
    )
    a = liquidity_measures(edges, pairs, net, LIQUIDITY, n_perm=99)
    b = liquidity_measures(*shuffled, n_perm=99)
    assert a == pytest.approx(b)


def test_pair_asymmetry_does_not_depend_on_pair_orientation() -> None:
    """Renombrar las monedas (cambia el sentido de cada par) no cambia el Spearman."""
    _, pairs, _ = _graph()
    pairs["corr"] = np.random.default_rng(7).random(len(pairs))
    rename = dict(zip(COINS, COINS[::-1], strict=True))
    renamed = pairs.replace({"source": rename, "target": rename})
    a = pair_asymmetry(pairs, LIQUIDITY)
    b = pair_asymmetry(renamed, LIQUIDITY.rename(rename))
    assert a == pytest.approx(b)


def test_permutation_pvalue() -> None:
    """Dos colas, con los empates como extremos y los nulos NaN fuera."""
    null = np.array([0.5, -0.5, 0.1, np.nan])
    assert permutation_pvalue(0.5, null) == pytest.approx(3 / 4)
    assert permutation_pvalue(-0.9, null) == pytest.approx(1 / 4)
    assert np.isnan(permutation_pvalue(float("nan"), null))


def test_coin_liquidity_uses_traded_minutes_of_the_period(tmp_path: Path) -> None:
    """Mediana solo de velas con operaciones dentro de `[start, end)`; sin velas, NaN."""
    start = pd.Timestamp("2023-01-01", tz="UTC")
    end = start + pd.Timedelta(minutes=4)
    first = int(start.timestamp() * 1000) - 60_000
    frame = pd.DataFrame(0, index=range(6), columns=KLINE_COLUMNS)
    frame["open_time"] = [first + 60_000 * k for k in range(6)]
    frame["num_trades"] = [1000, 2, 0, 4, 6, 1000]
    frame["quote_asset_volume"] = [9e9, 10.0, 0.0, 30.0, 80.0, 9e9]
    save_klines(frame, "AUSDT", "1m", base_dir=tmp_path)
    out = coin_liquidity(["AUSDT", "BUSDT"], start, end, base_dir=tmp_path)
    assert out.loc["AUSDT"].to_dict() == {"quote_volume": 30.0, "trades": 4.0}
    assert out.loc["BUSDT"].isna().all()


def _folds(excess: list[float], p: list[float]) -> pd.DataFrame:
    rows = []
    for measure in lc.LIQUIDITY_MEASURES:
        for k, (value, p_value) in enumerate(zip(excess, p, strict=True)):
            row = dict.fromkeys(FOLD_COLUMNS, 0.0)
            row.update(fold=str(k), measure=measure, excess=value, p_excess=p_value, error="")
            rows.append(row)
    return pd.DataFrame(rows, columns=FOLD_COLUMNS)


@pytest.mark.parametrize(
    ("excess", "p", "verdict"),
    [
        # 9 significativos positivos y mediana justo 0,5.
        ([0.5] * 9 + [0.0] * 3, [0.01] * 9 + [0.5] * 3, "la liquidez explica la direccion"),
        ([0.9] * 8 + [0.6] * 4, [0.01] * 8 + [0.05] * 4, "en parte"),
        ([0.49] * 12, [0.01] * 12, "en parte"),
        ([0.9] * 12, [0.01] * 3 + [0.5] * 9, "no la explica"),
        ([0.9] * 12, [0.01] * 4 + [0.5] * 8, "en parte"),
        ([0.09] * 12, [0.01] * 12, "no la explica"),
        ([0.1] * 12, [0.01] * 12, "en parte"),
        # Significativos pero negativos: no cuentan para "explica".
        ([-0.9] * 12, [0.01] * 12, "en parte"),
    ],
)
def test_decision_rule_edges(excess: list[float], p: list[float], verdict: str) -> None:
    """Bordes de la regla fijada: 9 y 3 folds, medianas 0,5 y 0,1 y p estricto."""
    out = decide_liquidity(_folds(excess, p))
    assert list(out.columns) == DECISION_COLUMNS
    assert out["verdict"].tolist() == [verdict, verdict]
    assert (out["note"] == "").all()


def test_decision_says_when_folds_are_missing() -> None:
    """Con menos de 12 folds validos se anota; sin ninguno, `sin datos`."""
    out = decide_liquidity(_folds([0.9, float("nan")], [0.01, float("nan")]))
    assert (out["n_folds"] == 1).all()
    assert (out["note"] == "solo 1 de 12 folds validos").all()
    empty = decide_liquidity(_folds([], []))
    assert (empty["verdict"] == "sin datos").all()


@pytest.mark.parametrize(
    ("n_folds", "value", "p_value", "verdict"),
    [
        (1, 1.0, 0.01, "sin datos suficientes"),
        (1, 0.0, 0.5, "sin datos suficientes"),
        # 11 folds: el que falta aun podria ser significativo.
        (11, 0.05, 0.01, "sin datos suficientes"),
        (11, 0.9, 0.01, "la liquidez explica la direccion"),
        (11, 0.3, 0.5, "no la explica"),
        (12, 0.05, 0.01, "no la explica"),
    ],
)
def test_decision_with_missing_folds(
    n_folds: int, value: float, p_value: float, verdict: str
) -> None:
    """Con folds de menos solo se concluye lo que los que faltan no pueden cambiar."""
    out = decide_liquidity(_folds([value] * n_folds, [p_value] * n_folds))
    assert out["verdict"].tolist() == [verdict, verdict]


@pytest.mark.parametrize(("n_sig", "verdict"), [(2, "no la explica"), (3, "sin datos suficientes")])
def test_decision_count_rule_adds_missing_folds(n_sig: int, verdict: str) -> None:
    """Con 11 folds, los significativos mas el que falta no pueden pasar de 3."""
    p = [0.01] * n_sig + [0.5] * (11 - n_sig)
    out = decide_liquidity(_folds([0.3] * 11, p))
    assert out["verdict"].tolist() == [verdict, verdict]


def _returns(seed: int, start: pd.Timestamp, columns: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(3000, len(columns))) + rng.normal(size=(3000, 1))
    data[1:, 1] += 0.3 * data[:-1, 0]
    data[1:, 2] += 0.3 * data[:-1, 1]
    index = pd.date_range(start, periods=3000, freq="1min")
    return pd.DataFrame(data, index=index, columns=columns)


def _fold(start: pd.Timestamp) -> FoldData:
    columns = COINS[:5]
    return FoldData(
        f"{start:%Y-%m-%d}",
        columns,
        columns,
        pd.Series(1.0, index=columns),
        _returns(start.month, start - pd.Timedelta(days=30), columns),
        _returns(start.month + 100, start, columns),
        start - pd.DateOffset(months=12),
        start,
        start + pd.DateOffset(months=3),
    )


def _fake_liquidity(symbols: list[str], *args: object, **kwargs: object) -> pd.DataFrame:
    values = LIQUIDITY.loc[list(symbols)]
    return pd.DataFrame({"quote_volume": values, "trades": values * 2})


@pytest.fixture
def fake_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye la carga y la liquidez (solo en el proceso padre) por series sinteticas."""
    monkeypatch.setattr(lc, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(lc, "coin_liquidity", _fake_liquidity)


def _run(tests: list[str] = TESTS, **kwargs: object) -> LiquidityResult:
    base: dict[str, object] = {"universe": pd.DataFrame(), "n_perm": 99, **FAST}
    return study_liquidity(tests, **{**base, **kwargs})  # type: ignore[arg-type]


def test_fold_graph_edges_are_those_of_fold_edges() -> None:
    """Una sola pasada de p-valores da las mismas aristas que `fold_edges` y todos los pares."""
    fold = _fold(pd.Timestamp(TESTS[0], tz="UTC"))
    edges, pairs = fold_graph(fold, **FAST)  # type: ignore[arg-type]
    assert len(edges) and len(pairs) == 20
    pd.testing.assert_frame_equal(edges, fold_edges(fold, MeanFactor, **FAST))  # type: ignore[arg-type]


def test_fold_graph_pairs_go_from_leader_to_follower() -> None:
    """`source` es la que adelanta (D-47): en la serie sintetica C0 adelanta a C1."""
    _, pairs = fold_graph(_fold(pd.Timestamp(TESTS[0], tz="UTC")), **FAST)  # type: ignore[arg-type]
    corr = pairs.set_index(["source", "target"])["corr"].abs()
    assert corr["C0USDT", "C1USDT"] > corr["C1USDT", "C0USDT"]


@pytest.mark.parametrize(("exclude", "warned"), [(["PEPEUSDT"], True), (["C4USDT"], False)])
def test_study_warns_about_unused_exclude(
    fake_data: None, monkeypatch: pytest.MonkeyPatch, exclude: list[str], warned: bool
) -> None:
    """Un simbolo de `exclude` que no se quita en ningun fold se avisa en el log."""
    messages: list[str] = []
    monkeypatch.setattr(lc.logger, "warning", lambda text, *args: messages.append(text % args))
    _run(TESTS[:1], exclude=exclude)
    assert any("PEPEUSDT" in message for message in messages) is warned


def test_study_unexpected_error_stops_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con `jobs > 1`, un fallo inesperado de un fold corta antes de cargar los siguientes."""
    loaded: list[pd.Timestamp] = []

    def load(start: pd.Timestamp, **kwargs: object) -> FoldData:
        loaded.append(start)
        return _fold(start)

    def boom(*args: object) -> None:
        raise RuntimeError("fallo inesperado")

    monkeypatch.setattr(lc, "load_fold", load)
    monkeypatch.setattr(lc, "coin_liquidity", _fake_liquidity)
    # Con hilos el sustituto de `_fold_task` tambien vale dentro del pool.
    monkeypatch.setattr(lc, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(lc, "_fold_task", boom)
    with pytest.raises(RuntimeError, match="fallo inesperado"):
        _run([*TESTS, "2023-07-01", "2023-10-01"], jobs=2)
    assert len(loaded) == 2


def test_study_end_to_end(fake_data: None) -> None:
    """Dos folds y dos medidas, con la liquidez y la fuerza de cada moneda."""
    result = _run()
    assert list(result.folds.columns) == FOLD_COLUMNS
    assert list(result.coins.columns) == COIN_COLUMNS
    assert result.folds["fold"].tolist() == [t for t in TESTS for _ in range(2)]
    assert result.folds["measure"].tolist() == ["quote_volume", "trades"] * 2
    assert (result.folds["error"] == "").all() and (result.folds["n_symbols"] == 5).all()
    assert len(result.coins) == 10 and result.coins["quote_volume"].notna().all()
    assert result.decision["note"].str.contains("2 de 12").all()


def test_study_jobs_2_equals_jobs_1(fake_data: None) -> None:
    """Con procesos sale lo mismo y el entorno de hilos queda como estaba."""
    before = dict(environ)
    for a, b in zip(_run(), _run(jobs=2), strict=True):
        pd.testing.assert_frame_equal(a, b)
    assert dict(environ) == before


def test_study_exclude_removes_before_the_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Excluir una moneda equivale a que no estuviera en el fold; si no esta, no es error."""
    monkeypatch.setattr(lc, "coin_liquidity", _fake_liquidity)

    def without(start: pd.Timestamp, **kwargs: object) -> FoldData:
        fold = _fold(start)
        kept = fold.kept[:4]
        return fold._replace(
            kept=kept,
            returns_train=fold.returns_train[kept],
            returns_test=fold.returns_test[kept],
        )

    monkeypatch.setattr(lc, "load_fold", lambda start, **kw: _fold(start))
    excluded = _run(TESTS[:1], exclude=["C4USDT", "PEPEUSDT"])
    monkeypatch.setattr(lc, "load_fold", without)
    plain = _run(TESTS[:1])
    pd.testing.assert_frame_equal(excluded.coins, plain.coins)
    pd.testing.assert_frame_equal(
        excluded.folds.drop(columns="excluded"), plain.folds.drop(columns="excluded")
    )
    assert (excluded.folds["excluded"] == "C4USDT").all()
    assert (excluded.decision["excluded"] == "C4USDT;PEPEUSDT").all()


@pytest.mark.parametrize("jobs", [1, 2])
def test_study_fold_error_does_not_break(monkeypatch: pytest.MonkeyPatch, jobs: int) -> None:
    """Un fold sin filas suficientes queda con error; el otro sale normal."""

    def short_first(start: pd.Timestamp, **kwargs: object) -> FoldData:
        fold = _fold(start)
        if start.month == 1:
            fold = fold._replace(returns_test=fold.returns_test.iloc[:40])
        return fold

    monkeypatch.setattr(lc, "load_fold", short_first)
    monkeypatch.setattr(lc, "coin_liquidity", _fake_liquidity)
    result = _run(jobs=jobs)
    assert result.folds["error"].ne("").tolist() == [True, True, False, False]
    assert result.folds["excess"].iloc[:2].isna().all()
    assert set(result.coins["fold"]) == {TESTS[1]}
    assert (result.decision["n_folds"] <= 1).all()


@pytest.mark.parametrize(
    "kwargs",
    [{"jobs": 0}, {"n_perm": 0}, {"alpha": 0.0}, {"fdr_method": "x"}, {"exclude": "PEPEUSDT"}],
)
def test_study_validates_before_loading(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Los parametros invalidos fallan antes de cargar datos."""

    def must_not_load(*a: object, **k: object) -> None:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(lc, "load_fold", must_not_load)
    monkeypatch.setattr(lc, "load_universe", must_not_load)
    with pytest.raises((TypeError, ValueError)):
        _run(**kwargs)


def _result() -> LiquidityResult:
    return LiquidityResult(
        pd.DataFrame(columns=FOLD_COLUMNS),
        pd.DataFrame(columns=DECISION_COLUMNS),
        pd.DataFrame(columns=COIN_COLUMNS),
    )


def test_write_tables(tmp_path: Path) -> None:
    """Escribe los tres CSV con sus columnas."""
    paths = write_liquidity_tables(_result(), out_dir=tmp_path)
    assert [p.name for p in paths] == [
        f"liquidity_{name}.csv" for name in ("folds", "decision", "coins")
    ]
    assert list(pd.read_csv(paths[2]).columns) == COIN_COLUMNS


def test_cli_ok_passes_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La CLI pasa `--tests`, `--exclude`, `--jobs` y `--rebuild` y escribe las tablas."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> LiquidityResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _result()

    monkeypatch.setattr(cli, "study_liquidity", fake_study)
    argv = ["liquidity-control", "--tests", "2024-01-01", "--exclude", "PEPEUSDT", "--jobs", "3"]
    assert cli.main([*argv, "--rebuild", "--out-dir", str(tmp_path)]) == 0
    assert calls == {
        "tests": ["2024-01-01"],
        "kwargs": {"exclude": ["PEPEUSDT"], "jobs": 3, "rebuild": True},
    }
    assert (tmp_path / "liquidity_decision.csv").exists()


@pytest.mark.parametrize(
    "argv",
    [["--tests", "2024-02-15"], ["--tests"], ["--jobs", "0"], ["--exclude"]],
)
def test_cli_invalid_arguments_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos dan 2 sin ejecutar el estudio."""

    def must_not_run(*a: object, **k: object) -> LiquidityResult:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_liquidity", must_not_run)
    assert cli.main(["liquidity-control", *argv]) == 2


def test_cli_failure_exit_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo del trabajo da 1, no un traceback."""

    def boom(*a: object, **k: object) -> LiquidityResult:
        raise RuntimeError("fallo")

    monkeypatch.setattr(cli, "study_liquidity", boom)
    assert cli.main(["liquidity-control", "--tests", "2024-01-01"]) == 1


def test_seed_changes_the_permutations() -> None:
    """La semilla pedida es la que se usa: otra semilla da otros p."""
    edges, pairs, _ = _graph()
    flip = np.random.default_rng(1).random(len(edges)) < 0.5
    edges.loc[flip, ["source", "target"]] = edges.loc[flip, ["target", "source"]].to_numpy()
    net = pd.Series(np.random.default_rng(2).normal(size=10), index=COINS)
    p = [liquidity_measures(edges, pairs, net, LIQUIDITY, seed=s)["p_net"] for s in (1, 2, 1)]
    assert p[0] == p[2] != p[1]


def test_study_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Liquidez del test, grafo podado con los parametros pedidos, su fuerza neta, n_perm y seed."""
    windows: list[tuple[pd.Timestamp, ...]] = []
    calls: list[tuple[pd.DataFrame, pd.Series, dict[str, object]]] = []
    real = lc.liquidity_measures

    def liquidity(
        symbols: list[str], start: pd.Timestamp, end: pd.Timestamp, **kwargs: object
    ) -> pd.DataFrame:
        windows.append((start, end))
        return _fake_liquidity(symbols)

    def measures(
        edges: pd.DataFrame, pairs: pd.DataFrame, net: pd.Series, *args: object, **kw: object
    ) -> dict[str, float]:
        calls.append((edges, net, kw))
        return real(edges, pairs, net, *args, **kw)

    monkeypatch.setattr(lc, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(lc, "coin_liquidity", liquidity)
    monkeypatch.setattr(lc, "liquidity_measures", measures)
    result = _run(TESTS[:1], max_in_degree=1, min_abs_corr=0.0, n_perm=37, seed=5)

    fold = _fold(pd.Timestamp(TESTS[0], tz="UTC"))
    assert windows == [(fold.test_start, fold.test_end)]
    significant = fold_edges(fold, MeanFactor, **FAST)  # type: ignore[arg-type]
    expected = lc.prune_edges(significant, min_abs_corr=0.0, max_in_degree=1)
    nodes = lc.node_metrics(expected, fold.kept)
    assert len(expected) < len(significant)
    assert (result.folds["n_edges_significant"] == len(significant)).all()
    assert (result.folds["n_edges"] == len(expected)).all()
    for edges, net, kwargs in calls:
        pd.testing.assert_frame_equal(edges, expected)
        pd.testing.assert_series_equal(net, nodes["net_strength"])
        assert kwargs == {"n_perm": 37, "seed": 5}
    np.testing.assert_allclose(result.coins["net_strength"], nodes["net_strength"])
    assert nodes["net_strength"].abs().sum() > 0


def test_fold_residuals_do_not_see_later_test_data() -> None:
    """Antifuga: cambiar el final del test no mueve las betas, asi que el principio no cambia."""
    fold = _fold(pd.Timestamp(TESTS[0], tz="UTC"))
    changed = fold.returns_test.copy()
    changed.iloc[1500:] *= np.arange(1.0, 6.0)
    before = lc.fold_residuals(fold, MeanFactor)
    after = lc.fold_residuals(fold._replace(returns_test=changed), MeanFactor)
    pd.testing.assert_frame_equal(before.iloc[:1500], after.iloc[:1500])


@pytest.mark.parametrize("fail", [False, True])
def test_limited_blas_threads_restores_the_environment(
    fail: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dentro valen los hilos pedidos; al salir, aun con error, vuelve lo que habia."""
    first, *others = BLAS_VARIABLES
    monkeypatch.setenv(first, "7")
    for name in others:
        monkeypatch.delenv(name, raising=False)
    before = dict(environ)
    with pytest.raises(RuntimeError) if fail else nullcontext(), limited_blas_threads(3):
        assert [environ[name] for name in BLAS_VARIABLES] == ["3"] * 3
        if fail:
            raise RuntimeError("fallo")
    assert dict(environ) == before
