"""Tests de PCMCI frente a correlacion cruzada (MIAX-085): contrastes, estudio, tablas y CLI."""

from __future__ import annotations

from os import environ
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from tigramite.independence_tests.parcorr import ParCorr

import miax.eval.__main__ as cli
import miax.eval.beta_study as beta
import miax.eval.pcmci_vs_corr as study
from miax.eval.beta_study import FoldData
from miax.eval.pcmci_vs_corr import (
    FOLD_COLUMNS,
    PAIR_COLUMNS,
    PAIR_TABLE_COLUMNS,
    SUMMARY_COLUMNS,
    PcmciVsCorrResult,
    compare_pairs,
    pair_table,
    simple_corr_pvalues,
    study_pcmci_vs_corr,
    write_pcmci_vs_corr_tables,
)
from miax.graph.fdr import benjamini_hochberg
from miax.graph.significance import lead_lag_pvalues, scale_residuals

SYMS = ["AUSDT", "BUSDT", "CUSDT"]
TESTS = ["2023-01-01", "2023-04-01"]
# Parametros pequenos para que el calculo corra rapido.
FAST: dict[str, object] = {"n_shifts": 49, "min_obs": 200, "min_shift_rows": 50}


def _frame(data: np.ndarray, columns: list[str], start: str = "2022-01-01") -> pd.DataFrame:
    index = pd.date_range(start, periods=len(data), freq="5min", tz="UTC")
    return pd.DataFrame(data, index=index, columns=columns)


def _chain(n: int = 3000, seed: int = 3) -> pd.DataFrame:
    """Cadena A -> B -> C a 1 barra con A autocorrelada.

    Sin autocorrelacion en A no habria correlacion A(t-1), C(t): A llega a C en dos barras. Con
    A persistente, A(t-1) se parece a A(t-2), que mueve C(t) a traves de B(t-1).
    """
    data = np.random.default_rng(seed).normal(size=(n, 3))
    for t in range(1, n):
        data[t, 0] += 0.7 * data[t - 1, 0]
        data[t, 1] += 0.6 * data[t - 1, 0]
        data[t, 2] += 0.6 * data[t - 1, 1]
    return _frame(data, SYMS)


def _edges(table: pd.DataFrame, method: str) -> set[tuple[str, str]]:
    chosen = table[table[f"edge_{method}"]]
    return set(zip(chosen["source"], chosen["target"], strict=True))


def _status(table: pd.DataFrame, source: str, target: str) -> str:
    row = table[(table["source"] == source) & (table["target"] == target)]
    return str(row["status"].iloc[0])


# --- p analitico ---


def test_simple_pvalues_match_pearsonr() -> None:
    """Sin escalado ni huecos, r y p coinciden con `scipy.stats.pearsonr` de x(t-1) e y(t)."""
    frame = _chain(600)
    table = simple_corr_pvalues(frame, vol_window=None, vol_min_periods=None, min_obs=100)
    assert len(table) == 6
    for row in table.itertuples():
        ref = stats.pearsonr(frame[row.source].to_numpy()[:-1], frame[row.target].to_numpy()[1:])
        assert row.n_obs == 599
        assert row.corr == pytest.approx(ref.statistic, rel=1e-9)
        assert row.p_value == pytest.approx(ref.pvalue, rel=1e-6)


def test_simple_pvalues_perfect_correlation_and_missing() -> None:
    """Con |r| = 1 da p = 0 sin avisos; sin filas suficientes, p es NaN."""
    ramp = np.arange(50, dtype="float64")
    frame = _frame(np.column_stack([ramp, ramp]), ["AUSDT", "BUSDT"])
    table = simple_corr_pvalues(frame, vol_window=None, vol_min_periods=None, min_obs=10)
    assert table["p_value"].tolist() == pytest.approx([0.0, 0.0], abs=1e-12)
    short = simple_corr_pvalues(frame, vol_window=None, vol_min_periods=None, min_obs=100)
    assert short["p_value"].isna().all()


# --- pair_table ---


def test_chain_indirect_edge_falls_in_pcmci() -> None:
    """A -> C es arista en correlacion y cae al condicionar; las directas sobreviven."""
    table = pair_table(_chain(), **FAST)  # type: ignore[arg-type]
    assert list(table.columns) == PAIR_TABLE_COLUMNS
    assert _status(table, "AUSDT", "CUSDT") == "dropped"
    assert _status(table, "AUSDT", "BUSDT") == "survives"
    assert _status(table, "BUSDT", "CUSDT") == "survives"
    assert ("AUSDT", "CUSDT") in _edges(table, "perm")


def test_noise_has_no_edges() -> None:
    """Ruido blanco: ningun metodo da aristas."""
    noise = np.random.default_rng(11).normal(size=(2000, 4))
    table = pair_table(_frame(noise, [*SYMS, "DUSDT"]), **FAST)  # type: ignore[arg-type]
    assert not table[["edge_perm", "edge_simple", "edge_pcmci"]].to_numpy().any()
    assert (table["status"] == "none").all() and len(table) == 12


def test_dropped_coin_leaves_all_methods() -> None:
    """La moneda que PCMCI descarta no esta en ningun contraste y el resto no cambia."""
    frame = _chain()
    table = pair_table(frame.assign(DEADUSDT=np.nan), **FAST)  # type: ignore[arg-type]
    assert len(table) == 6
    assert "DEADUSDT" not in set(table["source"]) | set(table["target"])
    pd.testing.assert_frame_equal(table, pair_table(frame, **FAST))  # type: ignore[arg-type]


def _gappy(n: int = 3000, seed: int = 5) -> pd.DataFrame:
    """Acoplamiento debil (p repartidos), volatilidad cambiante y huecos."""
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, 4))
    data[1:, 1] += 0.04 * data[:-1, 0]
    data *= np.exp(np.sin(np.arange(n) / 40.0))[:, None]
    data[rng.random(data.shape) < 0.03] = np.nan
    return _frame(data, [*SYMS, "DUSDT"])


def test_three_methods_share_series_and_params_with_gaps() -> None:
    """Con huecos, simple y permutacion usan la serie escalada y los parametros por defecto."""
    frame = _gappy()
    table = pair_table(frame, n_shifts=49, min_obs=200)
    scaled = scale_residuals(frame, 12, 6)
    test = ParCorr(significance="analytic")
    for row in table.itertuples():
        x = scaled[row.source].to_numpy()[:-1]
        y = scaled[row.target].to_numpy()[1:]
        full = np.isfinite(x) & np.isfinite(y)
        val, p_value = test.run_test_raw(x[full, None], y[full, None])[:2]
        assert row.n_obs == full.sum()
        assert row.corr == pytest.approx(val, rel=1e-9)
        assert row.p_simple == pytest.approx(p_value, rel=1e-6)
    perm = lead_lag_pvalues(
        frame,
        lags=[1],
        n_shifts=49,
        min_obs=200,
        vol_window=12,
        vol_min_periods=6,
        min_shift_rows=288,
        seed=64,
    )
    assert table["p_perm"].tolist() == pytest.approx(perm["p_value"].tolist(), rel=1e-12)


def test_untested_pair_leaves_the_three_families(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si falta un p, el par sale de las tres familias de BH y de los conteos."""

    def one_missing(*args: object, **kwargs: object) -> pd.DataFrame:
        out = lead_lag_pvalues(*args, **kwargs)  # type: ignore[arg-type]
        out.loc[0, "p_value"] = np.nan
        return out

    monkeypatch.setattr(study, "lead_lag_pvalues", one_missing)
    table = pair_table(_chain(), **FAST)  # type: ignore[arg-type]
    first, rest = table.iloc[0], table.iloc[1:]
    assert first["status"] == "untested"
    for method in ("perm", "simple", "pcmci"):
        assert np.isnan(first[f"p_{method}"]) and np.isnan(first[f"q_{method}"])
        assert not first[f"edge_{method}"]
        expected = benjamini_hochberg(rest[f"p_{method}"].to_numpy())
        np.testing.assert_allclose(rest[f"q_{method}"].to_numpy(), expected)
    out = compare_pairs(table)
    assert (out["n_pairs"], out["n_untested"]) == (5, 1)


def test_val_pcmci_follows_direction() -> None:
    """`val_pcmci` es alto en el sentido de la cadena y casi nulo en el contrario."""
    table = pair_table(_chain(), **FAST)  # type: ignore[arg-type]
    val = table.set_index(["source", "target"])["val_pcmci"]
    for source, target in (("AUSDT", "BUSDT"), ("BUSDT", "CUSDT")):
        assert val[source, target] > 0.3
        assert abs(val[target, source]) < 0.1


def test_status_new_when_only_pcmci_has_the_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un par sin arista simple y con arista PCMCI queda como `new`."""

    def weak_first(*args: object, **kwargs: object) -> pd.DataFrame:
        out = simple_corr_pvalues(*args, **kwargs)  # type: ignore[arg-type]
        out.loc[0, "p_value"] = 0.9
        return out

    monkeypatch.setattr(study, "simple_corr_pvalues", weak_first)
    table = pair_table(_chain(), **FAST)  # type: ignore[arg-type]
    assert table.iloc[0][["source", "target"]].tolist() == ["AUSDT", "BUSDT"]
    assert _status(table, "AUSDT", "BUSDT") == "new"


# --- compare_pairs ---


def _hand_table() -> pd.DataFrame:
    """Cinco pares: dos sobreviven, uno cae, uno nuevo y uno sin arista."""
    return pd.DataFrame(
        {
            "corr": [0.4, -0.2, 0.1, 0.05, 0.01],
            "val_pcmci": [0.2, 0.1, 0.02, 0.06, 0.0],
            "edge_perm": [True, False, False, False, False],
            "edge_simple": [True, True, True, False, False],
            "edge_pcmci": [True, True, False, True, False],
            "status": ["survives", "survives", "dropped", "new", "none"],
        }
    )


def test_compare_pairs_by_hand() -> None:
    """Conteos, fracciones, peso, signo y jaccard calculados a mano."""
    out = compare_pairs(_hand_table())
    assert (out["n_pairs"], out["n_perm"], out["n_simple"], out["n_pcmci"]) == (5, 1, 3, 3)
    assert (out["n_survive"], out["n_drop"], out["n_new"]) == (2, 1, 1)
    assert out["survive_share"] == pytest.approx(2 / 3)
    assert out["drop_share"] == pytest.approx(1 / 3)
    assert out["new_share"] == pytest.approx(1 / 3)
    assert out["weight_removed_share"] == pytest.approx(0.1 / 0.7)
    assert out["sign_agreement"] == pytest.approx(0.5)
    assert out["median_val_ratio"] == pytest.approx(0.5)
    assert out["jaccard_perm_simple"] == pytest.approx(1 / 3)
    assert out["jaccard_simple_pcmci"] == pytest.approx(0.5)
    assert out["median_abs_corr_drop"] == pytest.approx(0.1)
    assert out["median_abs_corr_survive"] == pytest.approx(0.3)


def test_compare_pairs_shares_use_their_own_base() -> None:
    """Con 3 aristas simples y 4 de PCMCI: sobreviven y caen sobre simple, nuevas sobre PCMCI."""
    table = _hand_table()
    extra = table.iloc[[3]]
    out = compare_pairs(pd.concat([table, extra], ignore_index=True))
    assert (out["n_simple"], out["n_pcmci"]) == (3, 4)
    assert out["survive_share"] == pytest.approx(2 / 3)
    assert out["drop_share"] == pytest.approx(1 / 3)
    assert out["new_share"] == pytest.approx(2 / 4)


def test_compare_pairs_without_edges_is_nan() -> None:
    """Sin aristas los conteos son 0 y las razones NaN."""
    table = _hand_table().assign(edge_perm=False, edge_simple=False, edge_pcmci=False)
    out = compare_pairs(table)
    assert out["n_simple"] == 0 and out["n_drop"] == 0
    for key in ("drop_share", "new_share", "sign_agreement", "jaccard_simple_pcmci"):
        assert np.isnan(out[key]), key


# --- estudio ---


def _fold(start: pd.Timestamp) -> FoldData:
    empty = pd.DataFrame()
    return FoldData(
        f"{start:%Y-%m-%d}", SYMS, SYMS, pd.Series(1.0, index=SYMS), empty, empty,
        start - pd.DateOffset(months=12), start, start + pd.DateOffset(months=3),
    )  # fmt: skip


def _fake_residuals(fold: FoldData, *args: object, **kwargs: object) -> pd.DataFrame:
    return _chain(seed=fold.test_start.month)


@pytest.fixture
def fake_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye la carga y los residuos (solo en el proceso padre) por series sinteticas."""
    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(study, "horizon_residuals", _fake_residuals)


def _run(**kwargs: object) -> PcmciVsCorrResult:
    base: dict[str, object] = {"universe": pd.DataFrame(), **FAST}
    return study_pcmci_vs_corr(TESTS, **{**base, **kwargs})  # type: ignore[arg-type]


def test_study_end_to_end(fake_folds: None) -> None:
    """Dos folds sin error, con todos los pares y el resumen."""
    result = _run()
    assert list(result.folds.columns) == FOLD_COLUMNS
    assert list(result.pairs.columns) == PAIR_COLUMNS
    assert list(result.summary.columns) == SUMMARY_COLUMNS
    assert result.folds["fold"].tolist() == TESTS
    assert (result.folds["error"] == "").all() and (result.folds["n_dropped"] == 0).all()
    assert (result.folds["n_pairs"] == 6).all() and len(result.pairs) == 12
    assert (result.folds["n_untested"] == 0).all()
    assert result.summary.set_index("metric").loc["n_pcmci", "n_folds"] == 2


def test_study_jobs_2_equals_jobs_1(fake_folds: None) -> None:
    """Con procesos sale lo mismo y el entorno de hilos queda como estaba."""
    before = dict(environ)
    one, two = _run(), _run(jobs=2)
    for a, b in zip(one, two, strict=True):
        pd.testing.assert_frame_equal(a, b)
    assert dict(environ) == before


def test_study_restores_threads_after_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo no esperado se propaga y las variables de hilos vuelven a su valor previo."""

    def boom(*args: object, **kwargs: object) -> FoldData:
        raise RuntimeError("fallo de carga")

    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.setattr(study, "load_fold", boom)
    with pytest.raises(RuntimeError, match="fallo de carga"):
        _run(jobs=2)
    assert environ.get("OMP_NUM_THREADS") == "7"
    assert "MKL_NUM_THREADS" not in environ


def test_study_ignores_data_from_test_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Antifuga: cambiar los retornos desde `test_start` no cambia ninguna salida."""
    start = pd.Timestamp(TESTS[0], tz="UTC")
    train_start = start - pd.Timedelta(days=10)
    fold = _fold(start)._replace(train_start=train_start, test_end=start + pd.Timedelta(days=3))
    frame = _chain(13 * 288)
    frame.index = pd.date_range(train_start, periods=len(frame), freq="5min")
    changed = frame.copy()
    later = changed.index >= start
    changed.loc[later] = np.random.default_rng(99).normal(scale=50.0, size=(later.sum(), 3))

    def run(source: pd.DataFrame) -> PcmciVsCorrResult:
        def returns(
            symbols: list[str], horizon: str, start_ms: int, end_ms: int, **kw: object
        ) -> pd.DataFrame:
            index_ms = source.index.as_unit("ms").asi8
            return source.loc[(index_ms >= start_ms) & (index_ms < end_ms), symbols]

        monkeypatch.setattr(beta, "horizon_returns_from_cache", returns)
        return study_pcmci_vs_corr(
            TESTS[:1],
            universe=pd.DataFrame(),
            **FAST,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(study, "load_fold", lambda test_start, **kw: fold)
    base, after = run(frame), run(changed)
    assert base.folds["n_rows"].tolist() == [10 * 288]
    for a, b in zip(base, after, strict=True):
        pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("jobs", [1, 2])
def test_study_fold_error_does_not_break(monkeypatch: pytest.MonkeyPatch, jobs: int) -> None:
    """Un fold sin filas suficientes queda con error y NaN; el otro sale normal."""
    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(
        study,
        "horizon_residuals",
        lambda fold, *a, **kw: _chain(40 if fold.test_start.month == 1 else 3000),
    )
    result = _run(jobs=jobs)
    assert result.folds["error"].ne("").tolist() == [True, False]
    assert np.isnan(result.folds.iloc[0]["n_pcmci"])
    assert set(result.pairs["fold"]) == {"2023-04-01"}


def test_study_residuals_failure_is_a_fold_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si el factor no ajusta, todos los folds quedan con error y sin pares."""

    def broken(*args: object, **kwargs: object) -> pd.DataFrame:
        raise beta.FactorFitError("ajuste fallido")

    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(study, "horizon_residuals", broken)
    result = _run()
    assert (result.folds["error"] == "ajuste fallido").all()
    assert list(result.pairs.columns) == PAIR_COLUMNS and result.pairs.empty


def test_study_reads_only_train(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con `horizon_residuals` real, cada lectura de 5 min acaba donde empieza el test."""
    ranges: list[tuple[int, int]] = []

    def fake_returns(
        symbols: list[str], horizon: str, start_ms: int, end_ms: int, **kw: object
    ) -> pd.DataFrame:
        ranges.append((start_ms, end_ms))
        return _chain()

    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(beta, "horizon_returns_from_cache", fake_returns)
    assert (_run().folds["error"] == "").all()
    limits = [int(pd.Timestamp(text, tz="UTC").timestamp() * 1000) for text in TESTS]
    assert [end for _, end in ranges] == limits


@pytest.mark.parametrize(
    "kwargs",
    [
        {"jobs": 0},
        {"alpha": 0.0},
        {"pc_alpha": 1.0},
        {"vol_min_periods": 20},
        {"n_shifts": 0},
        {"min_obs": 2},
        {"min_shift_rows": 1},
        {"min_valid_share": 0.0},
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


def _result() -> PcmciVsCorrResult:
    row = dict.fromkeys(FOLD_COLUMNS, 1.0)
    return PcmciVsCorrResult(
        pd.DataFrame([row], columns=FOLD_COLUMNS),
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(columns=SUMMARY_COLUMNS),
    )


def test_write_tables(tmp_path: Path) -> None:
    """Escribe los tres CSV con columnas fijas y fin de linea LF."""
    paths = write_pcmci_vs_corr_tables(_result(), out_dir=tmp_path / "tablas")
    assert [p.name for p in paths] == [
        f"pcmci_vs_corr_{name}.csv" for name in ("folds", "pairs", "summary")
    ]
    assert list(pd.read_csv(paths[1]).columns) == PAIR_COLUMNS
    assert "\r" not in paths[0].read_text(encoding="utf-8")


def test_cli_ok_passes_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La CLI pasa `--tests`, `--jobs` y `--rebuild` y escribe las tablas."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> PcmciVsCorrResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _result()

    monkeypatch.setattr(cli, "study_pcmci_vs_corr", fake_study)
    argv = ["pcmci-vs-corr", "--tests", "2024-01-01", "--jobs", "4", "--rebuild"]
    assert cli.main([*argv, "--out-dir", str(tmp_path)]) == 0
    assert calls == {"tests": ["2024-01-01"], "kwargs": {"jobs": 4, "rebuild": True}}
    assert (tmp_path / "pcmci_vs_corr_pairs.csv").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["pcmci-vs-corr", "--tests", "2024-02-15"],
        ["pcmci-vs-corr", "--tests"],
        ["pcmci-vs-corr", "--jobs", "0"],
        ["pcmci-vs-corr", "--jobs", "x"],
    ],
)
def test_cli_invalid_arguments_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos dan 2 sin ejecutar el estudio."""

    def must_not_run(*a: object, **k: object) -> PcmciVsCorrResult:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_pcmci_vs_corr", must_not_run)
    assert cli.main(argv) == 2


def test_cli_failure_exit_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo del trabajo da 1, no un traceback."""

    def boom(*a: object, **k: object) -> PcmciVsCorrResult:
        raise RuntimeError("fallo")

    monkeypatch.setattr(cli, "study_pcmci_vs_corr", boom)
    assert cli.main(["pcmci-vs-corr", "--tests", "2024-01-01"]) == 1
