"""Tests del grafo sin residualizar (MIAX-071): metricas de BTC, estudio, tablas y CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.raw_graph as study
from miax.eval.beta_study import FoldData
from miax.eval.factor_sensitivity import fold_edges, returns_edges
from miax.eval.raw_graph import (
    FOLD_COLUMNS,
    LEADER_COLUMNS,
    RawGraphResult,
    btc_leadership,
    study_raw_graph,
    write_raw_graph_tables,
)
from miax.features.factor_mean import MeanFactor
from miax.graph.edges import EDGE_COLUMNS

N_ROWS, N_COINS = 1500, 6
SYMS = ["BTCUSDT"] + [f"S{i}USDT" for i in range(N_COINS - 1)]
TESTS = ["2023-01-01", "2023-04-01"]
# Parametros pequenos para que el calculo corra rapido sobre 1500 minutos.
FAST: dict[str, object] = {"n_shifts": 20, "min_obs": 200, "min_shift_rows": 50}


def _edges(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Aristas minimas: (source, target, corr con signo), retardo 1."""
    return pd.DataFrame(
        {
            "source": [r[0] for r in rows],
            "target": [r[1] for r in rows],
            "lag": pd.array([1] * len(rows), dtype="Int64"),
            "weight": [abs(r[2]) for r in rows],
            "corr": [r[2] for r in rows],
            "sign": [1 if r[2] > 0 else -1 for r in rows],
            "q_value": [0.01] * len(rows),
            "n_obs": [100] * len(rows),
        },
        columns=EDGE_COLUMNS,
    )


def _panel(seed: int, *, btc_leads: bool = True, start: str = "2023-02-01") -> pd.DataFrame:
    """Factor comun en todas las monedas y, si `btc_leads`, BTC adelantando 1 min a las demas."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=N_ROWS, freq="min", tz="UTC")
    common = rng.normal(0, 1e-3, N_ROWS)
    data = common[:, None] + rng.normal(0, 1e-3, (N_ROWS, N_COINS))
    if btc_leads:
        # El ruido de BTC entra en las demas un minuto despues: lead-lag propio de BTC.
        lead = data[:, 0].copy()
        data[1:, 1:] += 1.5 * lead[:-1, None]
    return pd.DataFrame(data, index=idx, columns=SYMS)


# --- btc_leadership ---

HAND = _edges(
    [
        ("BTCUSDT", "A", 0.30),
        ("BTCUSDT", "B", 0.20),
        ("A", "BTCUSDT", -0.10),
        ("A", "B", 0.40),
    ]
)


def test_btc_leadership_by_hand() -> None:
    """Salientes, cuota sobre N-1, rango, peso y entrantes de BTC calculados a mano."""
    out = btc_leadership(HAND, ["BTCUSDT", "A", "B", "C"])
    assert out["n_edges"] == 4
    assert out["btc_out"] == 2
    assert out["btc_out_share"] == pytest.approx(2 / 3)  # N-1 = 3, no N = 4
    assert out["btc_rank_out"] == 2  # BTC y A empatan a 2 salientes: "A" < "BTCUSDT" va antes
    assert out["btc_weight_share"] == pytest.approx(0.5 / 1.0)
    assert out["btc_in"] == 1


def test_btc_leadership_tie_goes_to_name() -> None:
    """Con empate a salientes, el rango lo decide el nombre ascendente."""
    edges = _edges([("BTCUSDT", "A", 0.3), ("A", "B", 0.2)])
    # BTC y A tienen 1 saliente cada uno; "A" < "BTCUSDT" asi que A es 1 y BTC es 2.
    assert btc_leadership(edges, ["BTCUSDT", "A", "B"])["btc_rank_out"] == 2
    edges = _edges([("BTCUSDT", "Z", 0.3), ("Z", "B", 0.2)])
    # Aqui "BTCUSDT" < "Z": BTC es el primero.
    assert btc_leadership(edges, ["BTCUSDT", "Z", "B"])["btc_rank_out"] == 1


def test_btc_leadership_counts_outgoing_not_incoming() -> None:
    """Si BTC solo recibe aristas, no lidera: salientes 0, entrantes > 0."""
    edges = _edges([("A", "BTCUSDT", 0.3), ("B", "BTCUSDT", 0.2)])
    out = btc_leadership(edges, ["BTCUSDT", "A", "B"])
    assert out["btc_out"] == 0 and out["btc_in"] == 2
    assert out["btc_out_share"] == 0 and out["btc_rank_out"] == 3
    assert out["btc_weight_share"] == 0


def test_btc_leadership_missing_anchor_is_nan() -> None:
    """Sin BTC entre los simbolos todo es NaN salvo el numero de aristas."""
    out = btc_leadership(HAND, ["A", "B", "C"])
    assert out["n_edges"] == 4
    assert all(np.isnan(out[k]) for k in out if k != "n_edges")


def test_btc_leadership_empty_edges() -> None:
    """Sin aristas BTC tiene 0 salientes, cuota 0 y peso NaN (peso total 0)."""
    out = btc_leadership(_edges([]), ["BTCUSDT", "A", "B"])
    assert out["n_edges"] == 0 and out["btc_out"] == 0 and out["btc_out_share"] == 0
    assert np.isnan(out["btc_weight_share"])
    assert out["btc_rank_out"] == 3  # todos con 0: orden por nombre, "BTCUSDT" va el ultimo


# --- comportamiento pedido: en crudo BTC lidera, residualizado no ---


def test_btc_leads_raw_but_not_residualized() -> None:
    """Con factor comun y BTC adelantando, el crudo pone a BTC primero y el residuo ya no."""
    test = _panel(1)
    train = _panel(2, start="2022-02-01")
    raw = returns_edges(test, **FAST)  # type: ignore[arg-type]
    fold = FoldData(
        "f", SYMS, SYMS, pd.Series(1.0, index=SYMS), train, test,
        test.index[0] - pd.Timedelta(days=365), test.index[0], test.index[-1],
    )  # fmt: skip
    resid = fold_edges(fold, lambda: MeanFactor(min_periods=100), **FAST)  # type: ignore[arg-type]
    raw_m = btc_leadership(raw, SYMS)
    resid_m = btc_leadership(resid, SYMS)
    assert raw_m["btc_rank_out"] == 1
    assert raw_m["btc_out_share"] >= 0.8
    assert resid_m["btc_out_share"] < raw_m["btc_out_share"]


# --- refactor de 056 ---


def test_returns_edges_matches_fold_edges() -> None:
    """`fold_edges` delega en `returns_edges`: mismas aristas sobre los residuos."""
    from miax.eval.beta_study import project_fixed

    test, train = _panel(5), _panel(6, start="2022-02-01")
    fold = FoldData(
        "f", SYMS, SYMS, pd.Series(1.0, index=SYMS), train, test,
        test.index[0] - pd.Timedelta(days=365), test.index[0], test.index[-1],
    )  # fmt: skip

    def maker() -> MeanFactor:
        return MeanFactor(min_periods=100)

    fit = project_fixed(maker, train, test)
    direct = returns_edges(fit.residuals, **FAST)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(direct, fold_edges(fold, maker, **FAST))  # type: ignore[arg-type]


# --- study_raw_graph ---


def _fold(test_start: pd.Timestamp) -> FoldData:
    """Fold sintetico: solo el test importa para el grafo crudo."""
    test = _panel(100 + test_start.month)
    return FoldData(
        f"{test_start:%Y-%m-%d}", SYMS, SYMS, pd.Series(1.0, index=SYMS), test.iloc[:10], test,
        test_start - pd.Timedelta(days=365), test_start, test_start + pd.Timedelta(days=90),
    )  # fmt: skip


@pytest.fixture
def fake_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye `load_fold` por folds sinteticos sin red ni cache."""
    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))


def _run(**kwargs: object) -> RawGraphResult:
    base: dict[str, object] = {"universe": pd.DataFrame(), **FAST}
    return study_raw_graph(TESTS, **{**base, **kwargs})  # type: ignore[arg-type]


def test_study_end_to_end(fake_folds: None) -> None:
    """Salen 2 folds con las columnas fijas, BTC primero en crudo y lideres por fold."""
    result = _run(top_k=3)
    assert list(result.folds.columns) == FOLD_COLUMNS
    assert list(result.leaders.columns) == LEADER_COLUMNS
    assert len(result.folds) == 2 and (result.folds["error"] == "").all()
    assert (result.folds["n_symbols"] == N_COINS).all()
    assert (result.folds["btc_rank_out"] == 1).all() and result.folds["btc_top"].all()
    assert (result.folds["n_edges_pruned"] <= result.folds["n_edges"]).all()
    assert len(result.leaders) == 2 * 3
    assert (result.leaders[result.leaders["rank"] == 1]["symbol"] == "BTCUSDT").all()


def test_study_engines_agree(fake_folds: None) -> None:
    """El motor FFT da las mismas aristas que el directo (D-51)."""
    a, b = _run(engine="fft"), _run(engine="direct")
    pd.testing.assert_frame_equal(a.folds, b.folds)


def test_study_is_deterministic(fake_folds: None) -> None:
    """Dos ejecuciones dan las mismas tablas (semillas fijas)."""
    a, b = _run(), _run()
    pd.testing.assert_frame_equal(a.folds, b.folds)
    pd.testing.assert_frame_equal(a.leaders, b.leaders)


def test_study_ignores_train_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Alterar por completo el train no cambia las tablas: solo el test entra en el grafo."""

    def run_with(train_scale: float) -> RawGraphResult:
        def load(start: pd.Timestamp, **kw: object) -> FoldData:
            fold = _fold(start)
            return fold._replace(returns_train=_panel(999, start="2022-02-01") * train_scale)

        monkeypatch.setattr(study, "load_fold", load)
        return _run()

    base, altered = run_with(1.0), run_with(25.0)
    pd.testing.assert_frame_equal(base.folds, altered.folds)
    pd.testing.assert_frame_equal(base.leaders, altered.leaders)


def test_study_uses_raw_returns_not_residuals(fake_folds: None) -> None:
    """Con factor comun y BTC adelantando, el estudio da a BTC como lider casi total en crudo."""
    result = _run()
    assert result.folds["btc_top"].all()
    assert (result.folds["btc_out_share"] >= 0.8).all()


def test_study_fold_error_does_not_break(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fold con datos insuficientes queda con `error` y el otro sale normal."""

    def load(start: pd.Timestamp, **kw: object) -> FoldData:
        fold = _fold(start)
        if start.month == 1:
            return fold._replace(returns_test=fold.returns_test.iloc[:20])
        return fold

    monkeypatch.setattr(study, "load_fold", load)
    result = _run()
    assert result.folds["error"].ne("").tolist() == [True, False]
    assert set(result.leaders["fold"]) == {"2023-04-01"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0.0},
        {"fdr_method": "x"},
        {"engine": "gpu"},
        {"max_lag": 0},
        {"n_shifts": 0},
        {"min_obs": 1},
        {"min_shift_rows": 5},
        {"top_k": 0},
    ],
)
def test_study_validates_before_loading(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Los parametros invalidos fallan antes de cargar datos."""

    def must_not_load(*a: object, **k: object) -> None:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(study, "load_fold", must_not_load)
    monkeypatch.setattr(study, "load_universe", must_not_load)
    with pytest.raises(ValueError):
        _run(**kwargs)


# --- tablas y CLI ---


def _result() -> RawGraphResult:
    row = dict.fromkeys(FOLD_COLUMNS, 1.0)
    row.update(fold="2023-01-01", error="")
    leader = {"fold": "2023-01-01", "rank": 1, "symbol": "BTCUSDT", "n_out": 5}
    return RawGraphResult(
        pd.DataFrame([row], columns=FOLD_COLUMNS), pd.DataFrame([leader], columns=LEADER_COLUMNS)
    )


def test_write_tables(tmp_path: Path) -> None:
    """Escribe los dos CSV con las columnas fijas."""
    paths = write_raw_graph_tables(_result(), out_dir=tmp_path)
    assert [p.name for p in paths] == ["raw_graph_folds.csv", "raw_graph_leaders.csv"]
    assert list(pd.read_csv(paths[0]).columns) == FOLD_COLUMNS
    assert list(pd.read_csv(paths[1]).columns) == LEADER_COLUMNS


def test_cli_ok(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La CLI es una capa fina: parsea, llama al estudio y escribe las tablas."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> RawGraphResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _result()

    monkeypatch.setattr(cli, "study_raw_graph", fake_study)
    code = cli.main(
        ["raw-graph", "--tests", "2024-01-01", "--engine", "direct", "--out-dir", str(tmp_path)]
    )
    assert code == 0
    assert calls["tests"] == ["2024-01-01"]
    assert calls["kwargs"] == {"anchor": "BTCUSDT", "engine": "direct", "rebuild": False}
    assert (tmp_path / "raw_graph_folds.csv").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["raw-graph", "--tests", "garbage"],
        ["raw-graph", "--tests", "2024-02-15"],
        ["raw-graph", "--tests"],
        ["raw-graph", "--engine", "gpu"],
        ["raw-graph", "--anchor", ""],
    ],
)
def test_cli_invalid_arguments_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos dan 2 sin ejecutar el estudio."""

    def must_not_run(*a: object, **k: object) -> RawGraphResult:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_raw_graph", must_not_run)
    assert cli.main(argv) == 2


def test_cli_job_failure_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo del trabajo da 1."""

    def boom(*a: object, **k: object) -> RawGraphResult:
        raise RuntimeError("fallo")

    monkeypatch.setattr(cli, "study_raw_graph", boom)
    assert cli.main(["raw-graph", "--tests", "2024-01-01"]) == 1


# --- casos limite adicionales ---


def test_btc_leadership_single_symbol_has_nan_share() -> None:
    """Con un solo simbolo no hay N-1: la cuota es NaN y BTC es el primero sin aristas."""
    out = btc_leadership(_edges([]), ["BTCUSDT"])
    assert np.isnan(out["btc_out_share"])
    assert out["btc_out"] == 0 and out["btc_rank_out"] == 1


def test_btc_leadership_custom_anchor() -> None:
    """El ancla es configurable: con anchor="A" se cuentan las salientes de A."""
    out = btc_leadership(HAND, ["BTCUSDT", "A", "B", "C"], anchor="A")
    assert out["btc_out"] == 2 and out["btc_in"] == 1
    assert out["btc_weight_share"] == pytest.approx(0.5 / 1.0)  # A: 0.10 + 0.40 sobre 1.0


def test_btc_leadership_full_leader() -> None:
    """Si BTC adelanta a todas las demas, cuota 1, rango 1 y todo el peso."""
    edges = _edges([("BTCUSDT", "A", 0.3), ("BTCUSDT", "B", -0.2)])
    out = btc_leadership(edges, ["BTCUSDT", "A", "B"])
    assert out["btc_out_share"] == 1 and out["btc_rank_out"] == 1
    assert out["btc_weight_share"] == pytest.approx(1.0) and out["btc_in"] == 0


def test_write_tables_content_and_creates_dir(tmp_path: Path) -> None:
    """Crea el directorio, escribe una fila por fold y usa el formato numerico fijo."""
    out_dir = tmp_path / "nuevo" / "tablas"
    paths = write_raw_graph_tables(_result(), out_dir=out_dir)
    folds = pd.read_csv(paths[0])
    assert folds.loc[0, "fold"] == "2023-01-01" and len(folds) == 1
    assert pd.read_csv(paths[1]).loc[0, "symbol"] == "BTCUSDT"
    assert "\r" not in paths[0].read_text(encoding="utf-8")


def test_cli_anchor_passed_through(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`--anchor` y `--rebuild` llegan al estudio."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> RawGraphResult:
        calls.update(kwargs)
        return _result()

    monkeypatch.setattr(cli, "study_raw_graph", fake_study)
    argv = ["raw-graph", "--tests", "2024-01-01", "--anchor", "ETHUSDT", "--rebuild"]
    assert cli.main([*argv, "--out-dir", str(tmp_path)]) == 0
    assert calls["anchor"] == "ETHUSDT" and calls["rebuild"] is True


def test_cli_write_failure_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un OSError al escribir las tablas da 1, no un traceback."""
    monkeypatch.setattr(cli, "study_raw_graph", lambda tests, **kw: _result())

    def bad_write(*a: object, **k: object) -> list[Path]:
        raise OSError("disco")

    monkeypatch.setattr(cli, "write_raw_graph_tables", bad_write)
    assert cli.main(["raw-graph", "--tests", "2024-01-01"]) == 1
