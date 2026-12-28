"""Tests de grafo crudo frente a residualizado (MIAX-072): descomposicion, estudio, tablas y CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.raw_vs_residual as study
from miax.eval.beta_study import FoldData
from miax.eval.factor_sensitivity import FactorFitError, fold_edges, returns_edges
from miax.eval.raw_vs_residual import (
    FOLD_COLUMNS,
    METRIC_COLUMNS,
    SUMMARY_COLUMNS,
    RawVsResidualResult,
    compare_graphs,
    edge_strengths,
    study_raw_vs_residual,
    write_raw_vs_residual_tables,
)
from miax.features.factor import FactorModel
from miax.features.factor_mean import MeanFactor
from miax.graph.edges import EDGE_COLUMNS

N_ROWS, N_COINS = 1500, 6
SYMS = [f"S{i}USDT" for i in range(N_COINS)]
TESTS = ["2023-01-01", "2023-04-01"]
# Parametros pequenos para que el calculo corra rapido sobre 1500 minutos.
FAST: dict[str, object] = {"n_shifts": 20, "min_obs": 200, "min_shift_rows": 50}


def _edges(rows: list[tuple[str, str, float, int]]) -> pd.DataFrame:
    """Aristas minimas: (source, target, corr con signo, retardo)."""
    return pd.DataFrame(
        {
            "source": [r[0] for r in rows],
            "target": [r[1] for r in rows],
            "lag": pd.array([r[3] for r in rows], dtype="Int64"),
            "weight": [abs(r[2]) for r in rows],
            "corr": [r[2] for r in rows],
            "sign": [1 if r[2] > 0 else -1 for r in rows],
            "q_value": [0.01] * len(rows),
            "n_obs": [100] * len(rows),
        },
        columns=EDGE_COLUMNS,
    )


RAW = _edges([("A", "B", 0.4, 1), ("A", "C", 0.2, 1), ("B", "C", -0.3, 2), ("C", "A", 0.1, 1)])
RESID = _edges([("A", "B", 0.2, 1), ("B", "C", 0.3, 1), ("C", "B", 0.5, 1)])
NAMES = ["A", "B", "C"]


# --- edge_strengths ---


def test_edge_strengths_direction_and_zeros() -> None:
    """Salida suma por `source`, entrada por `target`; sin aristas da 0 y el orden es el dado."""
    table = edge_strengths(RAW, ["C", "A", "B", "D"])
    assert list(table.index) == ["C", "A", "B", "D"]
    assert table["out_strength"].to_dict() == pytest.approx(
        {"C": 0.1, "A": 0.6, "B": 0.3, "D": 0.0}
    )
    assert table["in_strength"].to_dict() == pytest.approx({"C": 0.5, "A": 0.1, "B": 0.4, "D": 0.0})


def test_edge_strengths_empty() -> None:
    """Sin aristas todas las fuerzas son 0."""
    table = edge_strengths(_edges([]), NAMES)
    assert (table.to_numpy() == 0).all() and list(table.index) == NAMES


# --- compare_graphs a mano ---


def test_compare_graphs_by_hand() -> None:
    """Comunes A->B y B->C; solo crudo A->C y C->A; solo residual C->B; todo a mano."""
    out = compare_graphs(RAW, RESID, NAMES, anchor="A", top_k=1)
    assert (out["n_raw"], out["n_resid"], out["n_common"]) == (4, 3, 2)
    assert (out["n_removed"], out["n_new"]) == (2, 1)
    assert out["n_common"] + out["n_removed"] == out["n_raw"]
    assert out["n_common"] + out["n_new"] == out["n_resid"]
    assert out["removed_share"] == pytest.approx(0.5)
    assert out["jaccard"] == pytest.approx(2 / 5)  # union = 5 aristas dirigidas
    assert out["weight_removed_share"] == pytest.approx(0.3 / 1.0)  # 0,2 + 0,1 sobre 1,0
    assert out["weight_ratio_common"] == pytest.approx(0.75)  # mediana de 0,2/0,4 y 0,3/0,3
    assert out["lag_agreement"] == pytest.approx(0.5)  # B->C pasa de retardo 2 a 1
    assert out["sign_agreement"] == pytest.approx(0.5)  # B->C cambia de signo
    assert out["lag1_share_raw"] == pytest.approx(0.75)
    assert out["lag1_share_resid"] == pytest.approx(1.0)


def test_compare_graphs_concentration_and_leaders() -> None:
    """Hub receptor, posicion del ancla por fuerza de salida, Spearman y solapamiento."""
    out = compare_graphs(RAW, RESID, NAMES, anchor="A", top_k=1)
    assert (out["hub_in_raw"], out["hub_in_resid"]) == ("C", "B")
    assert out["hub_in_share_raw"] == pytest.approx(0.5)
    assert out["hub_in_share_resid"] == pytest.approx(0.7)
    # Fuerza de salida cruda A 0,6 > B 0,3 > C 0,1; residual C 0,5 > B 0,3 > A 0,2.
    assert out["btc_out_strength_rank_raw"] == 1
    assert out["btc_out_strength_rank_resid"] == 3
    assert out["strength_spearman"] == pytest.approx(-1.0)
    assert out["top_leaders_overlap"] == 0  # {A} frente a {C}
    assert compare_graphs(RAW, RESID, NAMES, anchor="A", top_k=2)["top_leaders_overlap"] == 1


def test_compare_graphs_identical() -> None:
    """Grafos identicos: jaccard 1, nada eliminado ni nuevo, acuerdos totales."""
    out = compare_graphs(RAW, RAW.copy(), NAMES)
    assert out["jaccard"] == 1 and out["n_removed"] == 0 and out["n_new"] == 0
    assert out["removed_share"] == 0 and out["weight_removed_share"] == 0
    assert out["weight_ratio_common"] == 1
    assert out["lag_agreement"] == 1 and out["sign_agreement"] == 1
    assert out["strength_spearman"] == pytest.approx(1.0)


def test_compare_graphs_disjoint() -> None:
    """Grafos disjuntos: jaccard 0, todo eliminado y sin base para los acuerdos."""
    other = _edges([("B", "A", 0.2, 1)])
    out = compare_graphs(RAW, other, NAMES)
    assert out["jaccard"] == 0 and out["removed_share"] == 1 and out["n_common"] == 0
    assert out["weight_removed_share"] == pytest.approx(1.0)
    for key in ("weight_ratio_common", "lag_agreement", "sign_agreement"):
        assert np.isnan(out[key])


def test_compare_graphs_directed_not_symmetric() -> None:
    """A->B y B->A son aristas distintas: el jaccard no las confunde."""
    out = compare_graphs(_edges([("A", "B", 0.2, 1)]), _edges([("B", "A", 0.2, 1)]), NAMES)
    assert out["jaccard"] == 0 and out["n_common"] == 0


def test_compare_graphs_empty_is_nan_not_zero() -> None:
    """Sin aristas no hay base: las razones son NaN y no hay hub ni ranking."""
    out = compare_graphs(_edges([]), _edges([]), NAMES)
    assert out["n_raw"] == 0 and out["n_resid"] == 0 and out["n_removed"] == 0
    for key in METRIC_COLUMNS:
        if not key.startswith("n_"):
            assert np.isnan(out[key]), key
    assert out["hub_in_raw"] == "" and out["hub_in_resid"] == ""
    only_raw = compare_graphs(RAW, _edges([]), NAMES)
    assert only_raw["removed_share"] == 1 and only_raw["n_new"] == 0
    assert np.isnan(only_raw["strength_spearman"]) and only_raw["jaccard"] == 0


def test_compare_graphs_missing_anchor_is_nan() -> None:
    """Con el ancla fuera de los simbolos, su posicion es NaN pero el resto se calcula."""
    out = compare_graphs(RAW, RESID, NAMES, anchor="BTCUSDT")
    assert np.isnan(out["btc_out_strength_rank_raw"])
    assert np.isnan(out["btc_out_strength_rank_resid"])
    assert out["n_raw"] == 4


def test_compare_graphs_ties_break_by_name() -> None:
    """Con fuerzas iguales, el hub y la posicion del ancla se deciden por nombre."""
    tied = _edges([("B", "A", 0.2, 1), ("C", "A", 0.2, 1), ("A", "B", 0.2, 1), ("A", "C", 0.2, 1)])
    out = compare_graphs(tied, tied.copy(), ["C", "B", "A"], anchor="C", top_k=1)
    assert out["hub_in_raw"] == "A"  # entrada: A 0,4 > B = C 0,2
    assert out["btc_out_strength_rank_raw"] == 3  # salida: A 0,4; B = C 0,2 -> B antes que C
    flat = _edges([("A", "B", 0.2, 1), ("B", "C", 0.2, 1), ("C", "A", 0.2, 1)])
    out = compare_graphs(flat, flat.copy(), ["C", "B", "A"], anchor="C", top_k=1)
    assert out["hub_in_raw"] == "A" and out["btc_out_strength_rank_raw"] == 3


def test_compare_graphs_top_k_larger_than_coins() -> None:
    """Con `top_k` mayor que el numero de monedas, el solapamiento es el de todas."""
    out = compare_graphs(RAW, RESID, NAMES, anchor="A", top_k=10)
    assert out["top_leaders_overlap"] == len(NAMES)


def test_compare_graphs_rejects_bad_input() -> None:
    """`top_k` invalido o aristas duplicadas son ValueError."""
    with pytest.raises(ValueError):
        compare_graphs(RAW, RESID, NAMES, top_k=0)
    with pytest.raises(ValueError):
        compare_graphs(pd.concat([RAW, RAW]), RESID, NAMES)


# --- comportamiento pedido, sintetico ---


def _panel(seed: int, *, link: bool, start: str = "2023-02-01") -> pd.DataFrame:
    """Factor comun AR(1) en todas las monedas y, si `link`, S0 adelantando 1 min a S1."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=N_ROWS, freq="min", tz="UTC")
    noise = rng.normal(0, 1e-3, N_ROWS)
    common = np.zeros(N_ROWS)
    for t in range(1, N_ROWS):
        common[t] = 0.6 * common[t - 1] + noise[t]
    data = 2 * common[:, None] + rng.normal(0, 3e-4, (N_ROWS, N_COINS))
    if link:
        # El ruido de S0 entra en S1 un minuto despues: lead-lag idiosincratico inyectado.
        data[1:, 1] += 1.5 * data[:-1, 0] - 1.5 * 2 * common[:-1]
    return pd.DataFrame(data, index=idx, columns=SYMS)


def _maker() -> FactorModel:
    return MeanFactor(min_periods=100)


def _fold(test_start: pd.Timestamp, *, train_seed: int = 7) -> FoldData:
    """Fold sintetico con test (factor comun + enlace S0->S1) y un train del mismo proceso."""
    test = _panel(100 + test_start.month, link=True)
    train = _panel(train_seed, link=False, start="2022-02-01")
    return FoldData(
        f"{test_start:%Y-%m-%d}", SYMS, SYMS, pd.Series(1.0, index=SYMS), train, test,
        test_start - pd.Timedelta(days=365), test_start, test_start + pd.Timedelta(days=90),
    )  # fmt: skip


@pytest.fixture
def fake_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye `load_fold` por folds sinteticos sin red ni cache."""
    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))


def _run(**kwargs: object) -> RawVsResidualResult:
    base: dict[str, object] = {"universe": pd.DataFrame(), "makers": {"mean": _maker}, **FAST}
    return study_raw_vs_residual(TESTS, **{**base, **kwargs})  # type: ignore[arg-type]


def test_factor_removal_keeps_injected_link(fake_folds: None) -> None:
    """Con factor comun fuerte, el crudo es casi completo y el residual conserva S0->S1."""
    fold = _fold(pd.Timestamp("2023-01-01", tz="UTC"))
    raw = returns_edges(fold.returns_test, **FAST)  # type: ignore[arg-type]
    resid = fold_edges(fold, _maker, **FAST)  # type: ignore[arg-type]
    row = _run().folds.iloc[0]
    assert len(raw) >= 0.8 * N_COINS * (N_COINS - 1)
    assert row["n_raw"] == len(raw) and row["n_resid"] == len(resid)
    assert row["removed_share"] > 0.5
    link = ("S0USDT", "S1USDT")
    assert link in set(zip(raw["source"], raw["target"], strict=True))
    assert link in set(zip(resid["source"], resid["target"], strict=True))


# --- study_raw_vs_residual ---


def test_study_end_to_end(fake_folds: None) -> None:
    """Salen 2 folds con las columnas fijas, sin error, e invariantes de conteo."""
    result = _run()
    assert list(result.folds.columns) == FOLD_COLUMNS
    assert list(result.summary.columns) == SUMMARY_COLUMNS
    assert len(result.folds) == 2 and (result.folds["error"] == "").all()
    assert (result.folds["factor"] == "mean").all()
    assert (result.folds["n_symbols"] == N_COINS).all()
    folds = result.folds
    assert (folds["n_common"] + folds["n_removed"] == folds["n_raw"]).all()
    assert (folds["n_common"] + folds["n_new"] == folds["n_resid"]).all()
    assert (folds["density_raw"] == folds["n_raw"] / (N_COINS * (N_COINS - 1))).all()
    assert result.summary.set_index("metric").loc["n_raw", "n_folds"] == 2


def test_study_is_deterministic(fake_folds: None) -> None:
    """Dos ejecuciones dan las mismas tablas (semillas fijas)."""
    a, b = _run(), _run()
    pd.testing.assert_frame_equal(a.folds, b.folds)
    pd.testing.assert_frame_equal(a.summary, b.summary)


def test_study_engines_agree(fake_folds: None) -> None:
    """El motor FFT da las mismas aristas que el directo (D-51)."""
    a, b = _run(engine="fft"), _run(engine="direct")
    pd.testing.assert_frame_equal(a.folds, b.folds)


def test_study_fits_factor_only_with_train(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cambiar el train altera el grafo residual pero no el crudo, que solo usa el test."""

    def run_with(train_seed: int) -> pd.DataFrame:
        # Train sin factor comun: la beta ajustada sale ~0 y el residuo se parece al crudo.
        rng = np.random.default_rng(train_seed)

        def load(start: pd.Timestamp, **kw: object) -> FoldData:
            fold = _fold(start)
            noise = pd.DataFrame(
                rng.normal(0, 1e-3, fold.returns_train.shape),
                index=fold.returns_train.index,
                columns=SYMS,
            )
            return fold._replace(returns_train=noise if train_seed else fold.returns_train)

        monkeypatch.setattr(study, "load_fold", load)
        return _run().folds

    base, altered = run_with(0), run_with(5)
    assert (base["n_raw"] == altered["n_raw"]).all()
    assert (base["n_resid"] != altered["n_resid"]).any()


def test_study_fold_error_does_not_break(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fold con datos insuficientes queda con `error` y NaN, y el otro sale normal."""

    def load(start: pd.Timestamp, **kw: object) -> FoldData:
        fold = _fold(start)
        if start.month == 1:
            return fold._replace(returns_test=fold.returns_test.iloc[:20])
        return fold

    monkeypatch.setattr(study, "load_fold", load)
    result = _run()
    assert result.folds["error"].ne("").tolist() == [True, False]
    bad = result.folds.iloc[0]
    assert np.isnan(bad["n_raw"]) and np.isnan(bad["jaccard"]) and bad["hub_in_raw"] == ""
    assert result.summary.set_index("metric").loc["n_raw", "n_folds"] == 1


@pytest.mark.parametrize("error", [FactorFitError("ajuste fallido"), ValueError("sin datos")])
def test_study_fold_edges_failure_is_a_fold_error(
    monkeypatch: pytest.MonkeyPatch, error: ValueError
) -> None:
    """Si `fold_edges` falla, el fold queda con error y NaN sin tumbar el estudio."""

    def broken(*args: object, **kwargs: object) -> pd.DataFrame:
        raise error

    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(study, "fold_edges", broken)
    result = _run()
    assert (result.folds["error"] != "").all()
    assert result.folds["n_raw"].isna().all() and result.folds["jaccard"].isna().all()
    assert len(result.folds) == len(TESTS)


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
        {"factor": "desconocido"},
    ],
)
def test_study_validates_before_loading(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Los parametros invalidos y un factor desconocido fallan antes de cargar datos."""

    def must_not_load(*a: object, **k: object) -> None:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(study, "load_fold", must_not_load)
    monkeypatch.setattr(study, "load_universe", must_not_load)
    with pytest.raises(ValueError):
        _run(**kwargs)


# --- tablas y CLI ---


def _result() -> RawVsResidualResult:
    row = dict.fromkeys(FOLD_COLUMNS, 1.0)
    row.update(fold="2023-01-01", factor="mean", hub_in_raw="APEUSDT", hub_in_resid="", error="")
    summary = [
        {"metric": "n_raw", "n_folds": 1, "median": 1.0, "min": 1.0, "max": 1.0},
    ]
    return RawVsResidualResult(
        pd.DataFrame([row], columns=FOLD_COLUMNS), pd.DataFrame(summary, columns=SUMMARY_COLUMNS)
    )


def test_write_tables(tmp_path: Path) -> None:
    """Crea el directorio, escribe los dos CSV con columnas fijas y fin de linea LF."""
    out_dir = tmp_path / "nuevo" / "tablas"
    paths = write_raw_vs_residual_tables(_result(), out_dir=out_dir)
    assert [p.name for p in paths] == ["raw_vs_residual_folds.csv", "raw_vs_residual_summary.csv"]
    assert list(pd.read_csv(paths[0]).columns) == FOLD_COLUMNS
    assert list(pd.read_csv(paths[1]).columns) == SUMMARY_COLUMNS
    assert "\r" not in paths[0].read_text(encoding="utf-8")


def test_cli_ok_passes_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La CLI parsea, llama al estudio con `--factor` y `--anchor` y escribe las tablas."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> RawVsResidualResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _result()

    monkeypatch.setattr(cli, "study_raw_vs_residual", fake_study)
    argv = ["raw-vs-residual", "--tests", "2024-01-01", "--factor", "pca", "--anchor", "ETHUSDT"]
    assert cli.main([*argv, "--engine", "direct", "--rebuild", "--out-dir", str(tmp_path)]) == 0
    assert calls["tests"] == ["2024-01-01"]
    assert calls["kwargs"] == {
        "factor": "pca",
        "anchor": "ETHUSDT",
        "engine": "direct",
        "rebuild": True,
    }
    assert (tmp_path / "raw_vs_residual_folds.csv").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["raw-vs-residual", "--tests", "garbage"],
        ["raw-vs-residual", "--tests", "2024-02-15"],
        ["raw-vs-residual", "--tests"],
        ["raw-vs-residual", "--engine", "gpu"],
        ["raw-vs-residual", "--factor", "nada"],
        ["raw-vs-residual", "--anchor", ""],
    ],
)
def test_cli_invalid_arguments_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos dan 2 sin ejecutar el estudio."""

    def must_not_run(*a: object, **k: object) -> RawVsResidualResult:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_raw_vs_residual", must_not_run)
    assert cli.main(argv) == 2


def test_cli_failures_exit_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo del trabajo o un OSError al escribir dan 1, no un traceback."""

    def boom(*a: object, **k: object) -> RawVsResidualResult:
        raise RuntimeError("fallo")

    monkeypatch.setattr(cli, "study_raw_vs_residual", boom)
    assert cli.main(["raw-vs-residual", "--tests", "2024-01-01"]) == 1

    def bad_write(*a: object, **k: object) -> list[Path]:
        raise OSError("disco")

    monkeypatch.setattr(cli, "study_raw_vs_residual", lambda tests, **kw: _result())
    monkeypatch.setattr(cli, "write_raw_vs_residual_tables", bad_write)
    assert cli.main(["raw-vs-residual", "--tests", "2024-01-01"]) == 1
