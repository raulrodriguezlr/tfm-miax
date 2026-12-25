"""Tests del banco de tiempos de PCMCI (MIAX-084): ajuste, medicion, tablas, estudio y CLI.

Ningun test depende del reloj de la maquina: `clock` y `runner` son falsos donde importan los
segundos.
"""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as cli
import miax.eval.beta_study as beta
import miax.eval.pcmci_timing as timing
from miax.eval.beta_study import FoldData
from miax.eval.pcmci_timing import (
    CASE_COLUMNS,
    GROUP_COLUMNS,
    Group,
    PcmciCaseError,
    PcmciTimingResult,
    PowerLaw,
    fit_power_law,
    predict_seconds,
    study_pcmci_timing,
    time_case,
    time_group,
    write_pcmci_timing_tables,
)
from miax.graph.edges import build_edges
from miax.graph.fdr import fdr_table
from miax.graph.pcmci import PcmciResult
from miax.graph.significance import lead_lag_pvalues

SYMS = ["AUSDT", "BUSDT", "CUSDT", "DUSDT"]
CASE_KW: dict[str, object] = {"vol_window": 12, "vol_min_periods": 6, "rows_per_day": 288}


def _frame(data: np.ndarray, columns: list[str] = SYMS) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(data), freq="5min", tz="UTC")
    return pd.DataFrame(data, index=index, columns=columns)


def _coupled(n: int = 2000, seed: int = 3) -> pd.DataFrame:
    """Cuatro series con adelanto A -> B -> C a una barra; D es ruido."""
    data = np.random.default_rng(seed).normal(size=(n, 4))
    for t in range(1, n):
        data[t, 1] += 0.6 * data[t - 1, 0]
        data[t, 2] += 0.6 * data[t - 1, 1]
    return _frame(data)


class _Clock:
    """Reloj falso: solo avanza cuando alguien lo mueve."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _result(symbols: list[str], tau_max: int = 1) -> PcmciResult:
    """Resultado sin ninguna arista."""
    n = len(symbols)
    val = np.zeros((n, n, tau_max + 1))
    p_value = np.ones((n, n, tau_max + 1))
    val[:, :, 0] = p_value[:, :, 0] = np.nan
    return PcmciResult(val, p_value, tuple(symbols), tau_max, 0.05, 12, ())


class _Runner:
    """`run_pcmci` falso: tarda `cost(n, filas)` segundos del reloj falso y guarda las llamadas."""

    def __init__(
        self,
        clock: _Clock,
        cost: Callable[[int, int], float],
        fail: tuple[tuple[int, int], ...] = (),
    ) -> None:
        self.clock, self.cost, self.fail = clock, cost, fail
        self.blocks: list[pd.DataFrame] = []
        self.kwargs: list[dict[str, object]] = []

    def __call__(self, block: pd.DataFrame, **kwargs: object) -> PcmciResult:
        self.blocks.append(block)
        self.kwargs.append(kwargs)
        shape = (block.shape[1], len(block))
        if shape in self.fail:
            raise ValueError(f"sin filas en {shape}")
        self.clock.now += self.cost(*shape)
        return _result(list(block.columns), int(kwargs["tau_max"]))  # type: ignore[call-overload]

    @property
    def shapes(self) -> list[tuple[int, int]]:
        return [(b.shape[1], len(b)) for b in self.blocks]


def _wide(n_rows: int = 1000, n_cols: int = 6) -> pd.DataFrame:
    data = np.arange(n_rows * n_cols, dtype="float64").reshape(n_rows, n_cols)
    return _frame(data, [f"S{k}USDT" for k in range(n_cols)])


def _group_run(
    cost: Callable[[int, int], float],
    *,
    sizes: list[int],
    row_shares: list[float],
    max_seconds: float = 1e12,
    fail: tuple[tuple[int, int], ...] = (),
    group: Group | None = None,
    residuals: pd.DataFrame | None = None,
) -> tuple[list[dict[str, object]], _Runner]:
    clock = _Clock()
    runner = _Runner(clock, cost, fail)
    cases = time_group(
        _wide() if residuals is None else residuals,
        group or Group("5m", 1, False),
        sizes=sizes,
        row_shares=row_shares,
        max_seconds=max_seconds,
        clock=clock,
        runner=runner,
    )
    return cases, runner


def _sizes_of(cases: list[dict[str, object]]) -> list[tuple[object, object]]:
    return [(c["n_symbols"], c["n_rows"]) for c in cases]


def _law_of(cases: list[dict[str, object]]) -> PowerLaw:
    return fit_power_law(
        [c["n_symbols"] for c in cases],  # type: ignore[misc]
        [c["n_rows"] for c in cases],  # type: ignore[misc]
        [c["seconds"] for c in cases],  # type: ignore[misc]
    )


# --- ajuste ---


def test_fit_recovers_exact_power_law() -> None:
    """Con datos de una ley exacta se recuperan coeficiente, exponentes y predicciones."""
    n = [10, 20, 30, 10, 20]
    t = [1000, 1000, 2000, 4000, 4000]
    seconds = [2e-4 * a**2.5 * b**1.2 for a, b in zip(n, t, strict=True)]
    law = fit_power_law(n, t, seconds)
    assert law == pytest.approx((2e-4, 2.5, 1.2), rel=1e-9)
    assert predict_seconds(law, 40, 8000) == pytest.approx(2e-4 * 40**2.5 * 8000**1.2, rel=1e-9)
    assert predict_seconds(PowerLaw(2.0, 3.0, 1.0), 2, 5) == 80.0


@pytest.mark.parametrize(
    ("n", "t", "s", "message"),
    [
        ([], [], [], "3 puntos"),
        ([2, 3], [10, 20], [1, 2], "3 puntos"),
        ([2, 3, 4], [10, 20, 30], [1, 0, 2], "positivos"),
        ([2, -3, 4], [10, 20, 30], [1, 1, 2], "positivos"),
        ([2, 3, 4], [10, 0, 30], [1, 1, 2], "positivos"),
        ([2, 3, 4], [10, 20, 30], [1, math.nan, 2], "positivos"),
        ([2, 3, 4], [10, 20, 30], [1, math.inf, 2], "positivos"),
        ([2, 3, 4], [10, 10, 10], [1, 2, 3], "rango 3"),
        ([2, 2, 2], [10, 20, 30], [1, 2, 3], "rango 3"),
    ],
)
def test_fit_rejects_bad_input(
    n: list[float], t: list[float], s: list[float], message: str
) -> None:
    """Pocos puntos, no positivos, NaN o diseno sin rango 3."""
    with pytest.raises(ValueError, match=message):
        fit_power_law(n, t, s)


# --- time_case ---


def test_time_case_unrestricted_exact_seconds_and_params() -> None:
    """Sin restringir: sin linea base, segundos exactos y parametros tal cual a `run_pcmci`."""
    clock = _Clock()
    runner = _Runner(clock, lambda n, rows: 7.5)
    frame = _coupled(300)
    out = time_case(
        frame,
        tau_max=3,
        restricted=False,
        clock=clock,
        runner=runner,
        **CASE_KW,  # type: ignore
    )
    assert (out["seconds"], out["seconds_pcmci"], out["seconds_baseline"]) == (7.5, 7.5, 0.0)
    assert (out["n_symbols"], out["n_rows"], out["n_pairs"]) == (4, 300, 0)
    assert math.isnan(out["n_candidates"])  # type: ignore[arg-type]
    assert runner.blocks[0] is frame
    assert runner.kwargs == [
        {
            "tau_max": 3,
            "vol_window": 12,
            "vol_min_periods": 6,
            "drop_unusable": True,
            "candidates": None,
        }
    ]


def test_time_case_restricted_times_baseline_and_passes_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """La linea base se cronometra aparte y sus aristas son los candidatos de PCMCI."""
    frame = _coupled()
    table = lead_lag_pvalues(
        frame,
        lags=[1, 2],
        n_shifts=49,
        min_shift_rows=288,
        seed=7,
        min_obs=200,
        vol_window=12,
        vol_min_periods=6,
    )
    expected = build_edges(fdr_table(table, 0.1))
    assert 0 < len(expected) < 12

    clock = _Clock()
    seen: dict[str, object] = {}

    def slow_baseline(*args: object, **kwargs: object) -> pd.DataFrame:
        seen.update(kwargs)
        clock.now += 3.0
        return lead_lag_pvalues(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(timing, "lead_lag_pvalues", slow_baseline)
    runner = _Runner(clock, lambda n, rows: 5.0)
    out = time_case(
        frame,
        tau_max=2,
        restricted=True,
        alpha=0.1,
        n_shifts=49,
        seed=7,
        min_obs=200,
        clock=clock,
        runner=runner,
        **CASE_KW,  # type: ignore[arg-type]
    )
    assert (out["seconds_baseline"], out["seconds_pcmci"], out["seconds"]) == (3.0, 5.0, 8.0)
    assert out["n_candidates"] == len(expected)
    assert seen == {
        "lags": [1, 2],
        "n_shifts": 49,
        "min_shift_rows": 288,
        "seed": 7,
        "min_obs": 200,
        "vol_window": 12,
        "vol_min_periods": 6,
    }
    pd.testing.assert_frame_equal(runner.kwargs[0]["candidates"], expected)  # type: ignore

    again = time_case(
        frame,
        tau_max=2,
        restricted=True,
        alpha=0.1,
        n_shifts=49,
        seed=7,
        min_obs=200,
        clock=clock,
        runner=runner,
        **CASE_KW,  # type: ignore[arg-type]
    )
    assert again == out
    pd.testing.assert_frame_equal(runner.kwargs[1]["candidates"], expected)  # type: ignore


def test_time_case_without_candidates_skips_pcmci(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin ningun candidato no se llama a PCMCI y el coste es solo el de la linea base."""
    clock = _Clock()

    def baseline(*args: object, **kwargs: object) -> pd.DataFrame:
        clock.now += 2.0
        return pd.DataFrame()

    monkeypatch.setattr(timing, "lead_lag_pvalues", baseline)
    monkeypatch.setattr(timing, "fdr_table", lambda table, alpha: table)
    monkeypatch.setattr(timing, "build_edges", lambda table: pd.DataFrame())
    runner = _Runner(clock, lambda n, rows: 99.0)
    out = time_case(
        _coupled(100),
        tau_max=1,
        restricted=True,
        clock=clock,
        runner=runner,
        **CASE_KW,  # type: ignore[arg-type]
    )
    assert runner.blocks == []
    assert (out["seconds"], out["seconds_baseline"], out["seconds_pcmci"]) == (2.0, 2.0, 0.0)
    assert (out["n_candidates"], out["n_pairs"], out["n_symbols"]) == (0, 0, 4)


def test_time_case_counts_pairs_and_dropped_coins() -> None:
    """`n_pairs` cuenta pares (no retardos) y `n_symbols` las monedas que quedan."""

    def runner(block: pd.DataFrame, **kwargs: object) -> PcmciResult:
        result = _result(SYMS[:3], tau_max=2)
        for i, j, lag in ((0, 1, 1), (0, 1, 2), (1, 2, 1)):
            result.val[i, j, lag], result.p_value[i, j, lag] = 0.5, 1e-9
        return result

    out = time_case(
        _coupled(100),
        tau_max=2,
        restricted=False,
        clock=_Clock(),
        runner=runner,
        **CASE_KW,  # type: ignore[arg-type]
    )
    assert (out["n_symbols"], out["n_pairs"]) == (3, 2)


def test_time_case_real_pcmci_drops_all_nan_coin() -> None:
    """Con el `run_pcmci` real, una moneda toda NaN se descarta y no cuenta."""
    frame = _coupled(400).assign(DUSDT=np.nan)
    out = time_case(
        frame,
        tau_max=1,
        restricted=False,
        clock=_Clock(),
        **CASE_KW,  # type: ignore[arg-type]
    )
    assert out["n_symbols"] == 3 and out["n_pairs"] >= 2
    with pytest.raises(PcmciCaseError):
        time_case(
            frame * np.nan,
            tau_max=1,
            restricted=False,
            clock=_Clock(),
            **CASE_KW,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("error", "expected"), [(ValueError, PcmciCaseError), (RuntimeError, RuntimeError)]
)
def test_time_case_error_mapping(error: type[Exception], expected: type[Exception]) -> None:
    """`ValueError` de `run_pcmci` pasa a `PcmciCaseError`; el resto se propaga."""

    def runner(*args: object, **kwargs: object) -> PcmciResult:
        raise error("mal")

    with pytest.raises(expected, match="mal"):
        time_case(
            _coupled(50),
            tau_max=1,
            restricted=False,
            clock=_Clock(),
            runner=runner,
            **CASE_KW,  # type: ignore[arg-type]
        )
    frame = _wide()
    group = Group("5m", 1, False)
    kwargs: dict[str, object] = {"sizes": [2], "row_shares": [1.0], "max_seconds": 1.0}
    if error is RuntimeError:
        with pytest.raises(RuntimeError, match="mal"):
            time_group(frame, group, clock=_Clock(), runner=runner, **kwargs)  # type: ignore


# --- time_group ---


def test_group_order_block_and_columns() -> None:
    """Orden por N^2*T (empate por N), ultimas filas contiguas y primeras columnas."""
    frame = _wide()
    original = frame.copy()
    cases, runner = _group_run(
        lambda n, rows: 1.0, sizes=[4, 2], row_shares=[1.0, 0.25], residuals=frame
    )
    expected = [(2, 250), (2, 1000), (4, 250), (4, 1000)]
    assert runner.shapes == expected == _sizes_of(cases)
    for (n, rows), block in zip(expected, runner.blocks, strict=True):
        pd.testing.assert_frame_equal(block, original.iloc[-rows:, :n])
    assert [c["row_share"] for c in cases] == [0.25, 1.0, 0.25, 1.0]
    assert all(c["kind"] == "measured" and c["note"] == "" for c in cases)
    pd.testing.assert_frame_equal(frame, original)


def test_group_sizes_clipped_without_duplicates() -> None:
    """0 es todas, lo que pasa del total se recorta y no se repite."""
    _, runner = _group_run(lambda n, rows: 1.0, sizes=[0, 2, 10, 6, 2], row_shares=[1.0, 1.0])
    assert runner.shapes == [(2, 1000), (6, 1000)]


@pytest.mark.parametrize(
    ("horizon", "window", "min_periods", "per_day"), [("5m", 12, 6, 288), ("1m", 60, 30, 1440)]
)
def test_group_scaling_per_horizon(
    horizon: str,
    window: int,
    min_periods: int,
    per_day: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cada horizonte usa su escalado y su minimo desfase del nulo."""
    seen: dict[str, object] = {}

    def baseline(*args: object, **kwargs: object) -> pd.DataFrame:
        seen.update(kwargs)
        return pd.DataFrame()

    edges = pd.DataFrame({"source": ["S0USDT"], "target": ["S1USDT"]})
    monkeypatch.setattr(timing, "lead_lag_pvalues", baseline)
    monkeypatch.setattr(timing, "fdr_table", lambda table, alpha: table)
    monkeypatch.setattr(timing, "build_edges", lambda table: edges)
    _, runner = _group_run(
        lambda n, rows: 1.0, sizes=[2], row_shares=[1.0], group=Group(horizon, 5, True)
    )
    assert (seen["vol_window"], seen["vol_min_periods"]) == (window, min_periods)
    assert (seen["min_shift_rows"], seen["lags"]) == (per_day, [1, 2, 3, 4, 5])
    kwargs = runner.kwargs[0]
    assert (kwargs["vol_window"], kwargs["vol_min_periods"]) == (window, min_periods)
    assert kwargs["tau_max"] == 5 and kwargs["candidates"] is edges


def test_group_unknown_horizon() -> None:
    """Un horizonte sin configuracion es un error."""
    with pytest.raises(ValueError, match="horizonte"):
        _group_run(lambda n, rows: 1.0, sizes=[2], row_shares=[1.0], group=Group("1h", 1, False))


def test_group_without_fit_uses_cubic_bound_and_first_is_measured() -> None:
    """Sin ajuste decide la cota N^3*T desde el ultimo medido; el igual todavia se mide."""
    costs = {(2, 250): 10.0, (2, 1000): 17.0, (4, 250): 1.0}

    def run(max_seconds: float) -> list[tuple[int, int]]:
        _, runner = _group_run(
            lambda n, rows: costs.get((n, rows), 1.0),
            sizes=[2, 4],
            row_shares=[0.25, 1.0],
            max_seconds=max_seconds,
        )
        return runner.shapes

    # (2, 1000): 10 * 1 * 4 = 40. El primero se mide aunque ya pase del limite.
    assert run(40.0)[:2] == [(2, 250), (2, 1000)]
    assert (2, 1000) not in run(math.nextafter(40.0, 0.0))
    assert run(1e-9) == [(2, 250)]
    # (4, 250) desde el ultimo medido (2, 1000): 17 * 8 / 4 = 34.
    assert run(40.0)[2] == (4, 250)
    # Sin (2, 1000), (4, 250) sale de (2, 250): 10 * 8 = 80.
    assert (4, 250) not in run(39.0)


def test_group_decision_with_fit_boundary() -> None:
    """Con ajuste decide su prediccion: igual a `max_seconds` se mide, por encima no."""

    def cost(n: int, rows: int) -> float:
        return n * rows**2 * 1e-6

    kwargs: dict[str, object] = {"sizes": [2, 3, 4], "row_shares": [0.25, 0.5, 1.0]}
    full, _ = _group_run(cost, **kwargs)  # type: ignore[arg-type]
    assert _sizes_of(full)[:4] == [(2, 250), (2, 500), (3, 250), (2, 1000)]
    limit = predict_seconds(_law_of(full[:3]), 2, 1000)
    # La cota cubica daria (3, 250) -> (2, 1000): 0.1875 * 8/27 * 4, muy por debajo del limite.
    assert limit == pytest.approx(2.0)
    measured, _ = _group_run(cost, max_seconds=limit, **kwargs)  # type: ignore[arg-type]
    assert measured[3]["kind"] == "measured"
    skipped, _ = _group_run(
        cost,
        max_seconds=math.nextafter(limit, 0.0),
        **kwargs,  # type: ignore[arg-type]
    )
    assert [c["kind"] for c in skipped[:4]] == ["measured"] * 3 + ["estimated"]


def test_group_estimates_use_final_fit() -> None:
    """Los estimados se rellenan con el ajuste de todos los medidos, no con el provisional."""
    noise = {(2, 250): 1.0, (3, 250): 1.3, (2, 1000): 0.8, (4, 250): 1.9, (6, 250): 0.6}
    cases, _ = _group_run(
        lambda n, rows: (rows / 250) ** 4 * n**0.5 * noise[(n, rows)],
        sizes=[2, 3, 4, 6],
        row_shares=[0.25, 1.0],
        max_seconds=300.0,
    )
    measured = [c for c in cases if c["kind"] == "measured"]
    estimated = [c for c in cases if c["kind"] == "estimated"]
    assert _sizes_of(measured) == [(2, 250), (3, 250), (2, 1000), (4, 250), (6, 250)]
    assert _sizes_of(estimated) == [(3, 1000), (4, 1000), (6, 1000)]
    final = _law_of(measured)
    for case in estimated:
        assert case["seconds"] == predict_seconds(final, case["n_symbols"], case["n_rows"])
        assert math.isnan(case["seconds_pcmci"]) and math.isnan(case["seconds_baseline"])
        assert case["note"] == ""
    provisional = predict_seconds(_law_of(measured[:4]), 3, 1000)
    assert estimated[0]["seconds"] != pytest.approx(provisional, rel=1e-3)


def test_group_estimate_without_fit_is_nan_with_note() -> None:
    """Sin ajuste posible el estimado queda NaN con nota."""
    cases, _ = _group_run(lambda n, rows: 5.0, sizes=[2, 4], row_shares=[1.0], max_seconds=1.0)
    assert [c["kind"] for c in cases] == ["measured", "estimated"]
    assert math.isnan(cases[1]["seconds"])  # type: ignore[arg-type]
    assert "sin ajuste" in str(cases[1]["note"])


def test_group_failed_case_is_noted_and_left_out_of_fit() -> None:
    """El caso fallido queda con nota y no estropea el ajuste de los demas."""

    def cost(n: int, rows: int) -> float:
        return n**2 * rows * 1e-3

    cases, _ = _group_run(
        cost,
        sizes=[2, 3, 4, 6],
        row_shares=[0.25, 1.0],
        max_seconds=20.0,
        fail=((3, 250),),
    )
    by_size = {(c["n_symbols"], c["n_rows"]): c for c in cases}
    failed = by_size[(3, 250)]
    assert failed["kind"] == "failed" and "sin filas" in str(failed["note"])
    assert math.isnan(failed["seconds"])  # type: ignore[arg-type]
    estimated = [c for c in cases if c["kind"] == "estimated"]
    assert estimated
    for case in estimated:
        assert case["seconds"] == pytest.approx(cost(case["n_symbols"], case["n_rows"]))
    row = timing._group_row(Group("5m", 1, False), cases, 6)
    assert row["n_measured"] == sum(c["kind"] == "measured" for c in cases)
    assert row["n_estimated"] == len(estimated)
    assert row["n_measured"] + row["n_estimated"] == len(cases) - 1
    assert (row["exp_symbols"], row["exp_rows"]) == pytest.approx((2.0, 1.0))


@pytest.mark.parametrize("frame", [_wide(0, 3), _wide(100, 3) * np.nan, _wide(3, 3)])
def test_group_degenerate_series_fail_without_breaking(frame: pd.DataFrame) -> None:
    """Serie vacia, toda NaN o mas corta que los retardos: casos `failed`, sin excepcion."""
    cases = time_group(
        frame,
        Group("5m", 5, False),
        sizes=[2, 0],
        row_shares=[1.0],
        max_seconds=1e9,
        clock=_Clock(),
    )
    assert cases and all(c["kind"] == "failed" and c["note"] for c in cases)


def test_group_row_holdout_by_hand() -> None:
    """Prediccion/real del medido mas caro, ajustando sin el y con una ley no exacta."""
    points = [(10, 1000, 2.0), (20, 1000, 9.0), (10, 4000, 7.0), (30, 4000, 200.0)]
    cases = [
        {"kind": "measured", "n_symbols": n, "n_rows": t, "seconds": s, "seconds_pcmci": s / 2}
        for n, t, s in points
    ]
    cases.append({"kind": "estimated", "n_symbols": 40, "n_rows": 4000, "seconds": 1e9})
    cases[-1]["seconds_pcmci"] = math.nan
    design = np.array([[1.0, math.log(n), math.log(t)] for n, t, _ in points[:3]])
    a, b, c = np.linalg.solve(design, [math.log(s) for _, _, s in points[:3]])
    expected = math.exp(a) * 30**b * 4000**c / 200.0
    row = timing._group_row(Group("1m", 5, True), cases, 6)
    assert row["holdout_ratio"] == pytest.approx(expected, rel=1e-9)
    assert expected != pytest.approx(1.0, abs=0.05)
    assert (row["n_measured"], row["n_estimated"]) == (4, 1)
    assert (row["horizon"], row["tau_max"], row["restricted"]) == ("1m", 5, True)
    # Con solo tres medidos no queda ajuste al quitar el mas caro.
    short = timing._group_row(Group("1m", 5, True), cases[:3], 6)
    assert math.isnan(short["holdout_ratio"])  # type: ignore[arg-type]
    assert not math.isnan(short["exp_symbols"])  # type: ignore[arg-type]
    empty = timing._group_row(Group("1m", 5, True), [], 6)
    assert math.isnan(empty["holdout_ratio"]) and math.isnan(empty["exp_rows"])  # type: ignore


def test_group_keeps_requested_size_when_coins_drop() -> None:
    """`n_requested` es la talla pedida y `n_symbols` la que queda tras descartar."""

    def runner(block: pd.DataFrame, **kwargs: object) -> PcmciResult:
        return _result(list(block.columns[:-1]))

    cases = time_group(
        _wide(),
        Group("5m", 1, False),
        sizes=[3, 0],
        row_shares=[1.0],
        max_seconds=1e12,
        clock=_Clock(),
        runner=runner,
    )
    assert [(c["n_requested"], c["n_symbols"]) for c in cases] == [(3, 2), (6, 5)]
    table = _table([{"fold": "f", **case} for case in cases])
    assert table["n_requested"].tolist() == [3, 6]
    assert table["n_symbols"].tolist() == [2, 5]


def test_group_case_without_candidates_is_left_out_of_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sin candidatos: medido y con nota, pero fuera del ajuste, del holdout y de la cota."""
    clock = _Clock()
    empty_shapes = {(3, 250), (4, 250)}

    def baseline(block: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
        shape = (block.shape[1], len(block))
        clock.now += 500.0 if shape in empty_shapes else 0.0
        columns = [] if shape in empty_shapes else list(block.columns[:2])
        return pd.DataFrame({"source": columns[:1], "target": columns[1:]})

    monkeypatch.setattr(timing, "lead_lag_pvalues", baseline)
    monkeypatch.setattr(timing, "fdr_table", lambda table, alpha: table)
    monkeypatch.setattr(timing, "build_edges", lambda table: table)

    def cost(n: int, rows: int) -> float:
        return n**2 * rows * 1e-3

    runner = _Runner(clock, cost)
    group = Group("5m", 1, True)
    cases = time_group(
        _wide(),
        group,
        sizes=[2, 3, 4, 6],
        row_shares=[0.25, 1.0],
        max_seconds=20.0,
        clock=clock,
        runner=runner,
    )
    by_size = {(c["n_symbols"], c["n_rows"]): c for c in cases}
    for shape in empty_shapes:
        case = by_size[shape]
        assert (case["kind"], case["seconds"], case["n_candidates"]) == ("measured", 500.0, 0)
        assert "sin candidatos" in str(case["note"])
        assert shape not in runner.shapes
    others = [c for c in cases if c["kind"] == "measured" and c["n_candidates"]]
    assert others and all(c["note"] == "" for c in others)
    estimated = [c for c in cases if c["kind"] == "estimated"]
    assert estimated
    for case in estimated:
        assert case["seconds"] == pytest.approx(cost(case["n_symbols"], case["n_rows"]))
    row = timing._group_row(group, cases, 6)
    assert (row["exp_symbols"], row["exp_rows"]) == pytest.approx((2.0, 1.0))
    assert row["holdout_ratio"] == pytest.approx(1.0)
    assert row["n_measured"] == len(others) + 2


@pytest.mark.parametrize(
    ("jobs", "parallel", "warns"), [(1, 6, True), (6, 6, False), (3, 3, False)]
)
def test_study_warns_and_records_jobs(
    jobs: int, parallel: int, warns: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Avisa si `jobs` no es `folds_in_parallel` y anota `jobs` en cada grupo."""
    messages: list[str] = []
    monkeypatch.setattr(timing.logger, "warning", lambda msg, *args: messages.append(msg % args))
    monkeypatch.setattr(timing, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(timing, "horizon_residuals", lambda *a, **kw: _wide(10, 4))
    monkeypatch.setattr(
        timing,
        "run_bounded",
        lambda func, tasks, jobs: {g: _canned(g, 1.0) for g, _ in tasks},
    )
    result = study_pcmci_timing(universe=pd.DataFrame(), jobs=jobs, folds_in_parallel=parallel)
    assert (result.groups["jobs"] == jobs).all() and len(result.groups) == 8
    assert bool(messages) is warns
    if warns:
        assert f"{jobs} procesos" in messages[0] and f"{parallel} folds" in messages[0]


# --- tabla ---


def _case(seconds: float, row_share: float = 1.0, **extra: object) -> dict[str, object]:
    return {"seconds": seconds, "row_share": row_share, "note": "", **extra}


def _table(cases: list[dict[str, object]], n_folds: int = 12) -> pd.DataFrame:
    return timing._cases_table(cases, n_folds=n_folds, folds_in_parallel=6, budget_hours=8.0)


def test_cases_table_hours_and_fits() -> None:
    """Horas solo con el train entero; el borde del presupuesto cabe; NaN queda como <NA>."""
    cases = [
        _case(14400.0, n_pairs=3, n_candidates=5),
        _case(14401.0, n_pairs=math.nan),
        _case(math.nan),
        _case(10.0, row_share=0.25),
    ]
    table = _table(cases)
    assert list(table.columns) == CASE_COLUMNS
    assert table["hours_all_folds"].iloc[0] == 8.0
    assert table["hours_all_folds"].iloc[2:].isna().all()
    assert str(table["fits"].dtype) == "boolean"
    assert table["fits"].iloc[:2].tolist() == [True, False]
    assert table["fits"].iloc[2:].isna().all()
    assert str(table["n_pairs"].dtype) == str(table["n_candidates"].dtype) == "Int64"
    assert table["n_pairs"].iloc[0] == 3 and table["n_pairs"].iloc[1:].isna().all()


@pytest.mark.parametrize(("n_folds", "rounds"), [(1, 1), (6, 1), (7, 2), (13, 3)])
def test_cases_table_rounds_up(n_folds: int, rounds: int) -> None:
    """Una tanda incompleta cuenta entera."""
    assert _table([_case(3600.0)], n_folds)["hours_all_folds"].iloc[0] == rounds


# --- estudio ---


def _fold(start: pd.Timestamp, n_train: int = 0, seed: int = 1) -> FoldData:
    """Fold con `n_train` minutos de train y un dia de test."""
    train_start = start - pd.Timedelta(minutes=n_train)
    index = pd.date_range(train_start, periods=n_train + 1440, freq="1min")
    data = np.random.default_rng(seed).normal(scale=1e-3, size=(len(index), 4))
    data[1:, 1] += 0.5 * data[:-1, 0]
    returns = pd.DataFrame(data, index=index, columns=SYMS)
    return FoldData(
        f"{start:%Y-%m-%d}", SYMS, SYMS, pd.Series(1.0, index=SYMS),
        returns.iloc[:n_train], returns.iloc[n_train:],
        train_start, start, start + pd.DateOffset(months=3),
    )  # fmt: skip


def _must_not_load(*args: object, **kwargs: object) -> None:
    raise AssertionError("no debe cargar datos")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizons": []},
        {"horizons": ["1h"]},
        {"tau_maxs": []},
        {"tau_maxs": [0]},
        {"tau_maxs": [1.5]},
        {"sizes": []},
        {"sizes": [1]},
        {"sizes": [-2]},
        {"sizes": [2.5]},
        {"row_shares": []},
        {"row_shares": [0.0]},
        {"row_shares": [1.01]},
        {"row_shares": [math.nan]},
        {"restricted": []},
        {"max_seconds": 0.0},
        {"max_seconds": math.nan},
        {"budget_hours": 0.0},
        {"jobs": 0},
        {"n_folds": 0},
        {"folds_in_parallel": 0},
        {"n_shifts": 0},
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"test": "2025-02-01"},
        {"train_months": 0},
    ],
)
def test_study_validates_before_loading(
    kwargs: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cada parametro invalido da `ValueError` sin llegar a cargar nada."""
    monkeypatch.setattr(timing, "load_fold", _must_not_load)
    monkeypatch.setattr(timing, "load_universe", _must_not_load)
    with pytest.raises(ValueError):
        study_pcmci_timing(**kwargs)  # type: ignore[arg-type]


def _canned(group: Group, seconds: float) -> list[dict[str, object]]:
    return [
        {
            **group._asdict(),
            "n_requested": 4,
            "n_symbols": 4,
            "n_rows": 100,
            "row_share": 1.0,
            "kind": "measured",
            "seconds": seconds,
            "seconds_pcmci": seconds,
            "note": "",
        }
    ]


def test_study_parallel_dispatch_and_stable_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un grupo por tarea, los de 1 min primero; la salida no depende de quien acaba antes."""
    queued: list[tuple[Group, int]] = []

    def fake_bounded(func: Callable, tasks: object, jobs: int) -> dict:
        items = list(tasks)  # type: ignore[call-overload]
        assert func is timing._time_group_task and jobs == 3
        for group, (residuals, task_group, params) in items:
            assert task_group == group and params["sizes"] == [3, 0]
            assert (params["max_seconds"], params["n_shifts"], params["alpha"]) == (7.0, 9, 0.1)
            assert residuals.attrs["horizon"] == group.horizon
            queued.append((group, jobs))
        # Acaban al reves de como se enviaron.
        return {g: _canned(g, 3600.0 * g.tau_max) for g, _ in reversed(items)}

    def residuals(fold: FoldData, make: object, horizon: str, **kwargs: object) -> pd.DataFrame:
        out = _wide(10, 4)
        out.attrs["horizon"] = horizon
        return out

    monkeypatch.setattr(timing, "run_bounded", fake_bounded)
    monkeypatch.setattr(timing, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(timing, "horizon_residuals", residuals)
    result = study_pcmci_timing(
        universe=pd.DataFrame(),
        horizons=["5m", "1m", "5m"],
        tau_maxs=[5, 1, 5],
        restricted=[True, False, True],
        sizes=[3, 0],
        jobs=3,
        max_seconds=7.0,
        n_shifts=9,
        alpha=0.1,
        n_folds=13,
        budget_hours=10.0,
    )
    order = [(h, t, r) for h in ("5m", "1m") for t in (5, 1) for r in (True, False)]
    assert [tuple(g) for g, _ in queued] == order[4:] + order[:4]
    cases, groups = result
    assert list(cases.columns) == CASE_COLUMNS and list(groups.columns) == GROUP_COLUMNS
    keys = ["horizon", "tau_max", "restricted"]
    assert list(cases[keys].itertuples(index=False, name=None)) == order
    assert list(groups[keys].itertuples(index=False, name=None)) == order
    assert (cases["fold"] == "2025-01-01").all()
    # 13 folds de 6 en 6 son 3 tandas: 15 h con tau 5 (no caben en 10) y 3 h con tau 1.
    assert cases["hours_all_folds"].tolist() == [15.0, 15.0, 3.0, 3.0] * 2
    assert cases["fits"].tolist() == [False, False, True, True] * 2
    assert (groups["jobs"] == 3).all()


def test_group_task_is_picklable() -> None:
    """La tarea tiene que poder enviarse a otro proceso."""
    assert pickle.loads(pickle.dumps(timing._time_group_task)) is timing._time_group_task


def test_study_uses_only_train(monkeypatch: pytest.MonkeyPatch) -> None:
    """Antifuga: cambiar todo lo que hay desde `test_start` no cambia los residuos medidos."""
    start = pd.Timestamp("2025-01-01", tz="UTC")
    fold = _fold(start, n_train=8000)
    source = pd.concat([fold.returns_train, fold.returns_test])
    seen: dict[str, pd.DataFrame] = {}

    def fake_bounded(func: Callable, tasks: object, jobs: int) -> dict:
        out = {}
        for group, (residuals, _, _) in tasks:  # type: ignore[attr-defined]
            seen[group.horizon] = residuals.copy()
            out[group] = []
        out_first = next(iter(out))
        out[out_first] = _canned(out_first, 1.0)
        return out

    def run(data: pd.DataFrame, test: pd.DataFrame) -> dict[str, pd.DataFrame]:
        def returns(
            symbols: list[str], horizon: str, start_ms: int, end_ms: int, **kw: object
        ) -> pd.DataFrame:
            assert end_ms <= int(start.timestamp() * 1000), "se ha leido el test"
            index_ms = data.index.as_unit("ms").asi8
            chosen = data.loc[(index_ms >= start_ms) & (index_ms < end_ms), symbols]
            return chosen.resample("5min").sum()

        monkeypatch.setattr(beta, "horizon_returns_from_cache", returns)
        monkeypatch.setattr(
            timing, "load_fold", lambda test_start, **kw: fold._replace(returns_test=test)
        )
        study_pcmci_timing(universe=pd.DataFrame(), tau_maxs=[1], restricted=[False])
        return dict(seen)

    monkeypatch.setattr(timing, "run_bounded", fake_bounded)
    base = run(source, fold.returns_test)
    changed = source.copy()
    changed.loc[changed.index >= start] = 1e6
    after = run(changed, fold.returns_test * 0 + 1e6)
    assert sorted(base) == ["1m", "5m"]
    for horizon in base:
        assert base[horizon].index.max() < start
        assert base[horizon].notna().any(axis=None)
        pd.testing.assert_frame_equal(base[horizon], after[horizon])


def test_study_asks_only_train_residuals(monkeypatch: pytest.MonkeyPatch) -> None:
    """`horizon_residuals` se pide sin `part` o con `part='train'`."""
    parts: list[object] = []

    def residuals(*args: object, **kwargs: object) -> pd.DataFrame:
        parts.append(kwargs.get("part", "train"))
        return _wide(10, 4)

    monkeypatch.setattr(timing, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(timing, "horizon_residuals", residuals)
    monkeypatch.setattr(
        timing,
        "run_bounded",
        lambda func, tasks, jobs: {g: _canned(g, 1.0) for g, _ in tasks},
    )
    study_pcmci_timing(universe=pd.DataFrame())
    assert parts == ["train", "train"]


def test_study_end_to_end_and_write(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Con datos sinteticos y el `run_pcmci` real corre entero, es determinista y se escribe."""

    def residuals(*args: object, **kwargs: object) -> pd.DataFrame:
        return _coupled(3200)

    monkeypatch.setattr(timing, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(timing, "horizon_residuals", residuals)

    def run() -> PcmciTimingResult:
        return study_pcmci_timing(
            universe=pd.DataFrame(),
            tau_maxs=[1],
            sizes=[3, 0],
            row_shares=[0.95, 1.0],
            max_seconds=1e9,
            n_shifts=19,
        )

    result = run()
    cases, groups = result
    assert len(cases) == 16 and len(groups) == 4
    assert (cases["kind"] == "measured").all(), cases["note"].tolist()
    assert (cases["seconds"] == cases["seconds_baseline"] + cases["seconds_pcmci"]).all()
    restricted = cases[cases["restricted"]]
    assert (restricted["n_candidates"] > 0).all() and (cases["n_pairs"] >= 2).all()
    assert cases[~cases["restricted"]]["n_candidates"].isna().all()
    assert (groups["n_measured"] == 4).all() and (groups["n_estimated"] == 0).all()
    stable = ["horizon", "restricted", "n_symbols", "n_rows", "n_candidates", "n_pairs"]
    pd.testing.assert_frame_equal(cases[stable], run().cases[stable])

    paths = write_pcmci_timing_tables(result, out_dir=tmp_path / "tablas")
    assert [p.name for p in paths] == ["pcmci_timing_cases.csv", "pcmci_timing_groups.csv"]
    read_cases, read_groups = pd.read_csv(paths[0]), pd.read_csv(paths[1])
    assert list(read_cases.columns) == CASE_COLUMNS and len(read_cases) == 16
    assert list(read_groups.columns) == GROUP_COLUMNS and len(read_groups) == 4
    assert read_cases["fits"].dropna().tolist() == [True] * 8
    assert all(b"\r" not in p.read_bytes() for p in paths)


# --- CLI ---


def _tiny_result() -> PcmciTimingResult:
    return PcmciTimingResult(_table([_case(1.0)]), pd.DataFrame(columns=GROUP_COLUMNS))


def _fake_study(calls: list[tuple[str, dict[str, object]]]) -> Callable[..., PcmciTimingResult]:
    def fake(test: str, **kwargs: object) -> PcmciTimingResult:
        calls.append((test, kwargs))
        return _tiny_result()

    return fake


def test_cli_passes_arguments_and_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Los argumentos llegan al estudio y las tablas se escriben en `--out-dir`."""
    calls: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(cli, "study_pcmci_timing", _fake_study(calls))
    argv = ["pcmci-timing", "--test", "2024-04-01", "--sizes", "5", "0", "--horizons", "1m"]
    argv += ["--tau-maxs", "2", "3", "--max-seconds", "30", "--jobs", "4", "--rebuild"]
    argv += ["--budget-hours", "2.5", "--folds-in-parallel", "3", "--row-shares", "0.05", "1"]
    assert cli.main([*argv, "--out-dir", str(tmp_path)]) == 0
    assert cli.main(["pcmci-timing", "--out-dir", str(tmp_path)]) == 0
    assert calls[0] == (
        "2024-04-01",
        {
            "horizons": ["1m"],
            "tau_maxs": [2, 3],
            "sizes": [5, 0],
            "row_shares": [0.05, 1.0],
            "max_seconds": 30.0,
            "jobs": 4,
            "budget_hours": 2.5,
            "folds_in_parallel": 3,
            "rebuild": True,
        },
    )
    assert calls[1] == (
        "2025-01-01",
        {
            "horizons": ["5m", "1m"],
            "tau_maxs": [1, 5],
            "sizes": [10, 20, 30, 0],
            "row_shares": [0.25, 1.0],
            "max_seconds": 900.0,
            "jobs": 1,
            "budget_hours": 8.0,
            "folds_in_parallel": 6,
            "rebuild": False,
        },
    )
    assert (tmp_path / "pcmci_timing_cases.csv").exists()
    assert (tmp_path / "pcmci_timing_groups.csv").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--test", "2025-02-01"],
        ["--test", "ayer"],
        ["--sizes", "1"],
        ["--sizes", "x"],
        ["--sizes"],
        ["--horizons", "1h"],
        ["--tau-maxs", "0"],
        ["--row-shares", "0"],
        ["--row-shares", "1.5"],
        ["--row-shares", "nan"],
        ["--max-seconds", "0"],
        ["--max-seconds", "nan"],
        ["--budget-hours", "-1"],
        ["--jobs", "0"],
        ["--folds-in-parallel", "0"],
    ],
)
def test_cli_invalid_arguments_exit_2(extra: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos dan 2 sin ejecutar el estudio."""
    monkeypatch.setattr(cli, "study_pcmci_timing", _must_not_load)
    assert cli.main(["pcmci-timing", *extra]) == 2


@pytest.mark.parametrize("error", [ValueError, RuntimeError, OSError, cli.ConfigError])
def test_cli_failure_exit_1(error: type[Exception], monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo esperado del trabajo da 1, no un traceback."""

    def boom(*args: object, **kwargs: object) -> PcmciTimingResult:
        raise error("fallo")

    monkeypatch.setattr(cli, "study_pcmci_timing", boom)
    assert cli.main(["pcmci-timing"]) == 1
