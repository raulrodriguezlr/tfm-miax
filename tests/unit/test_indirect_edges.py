"""Tests de las aristas indirectas (MIAX-086): pasos, motivos, placebo, estudio, tablas y CLI."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import miax.eval.__main__ as cli
import miax.eval.beta_study as beta
import miax.eval.indirect_edges as study
from miax.eval.beta_study import FoldData
from miax.eval.indirect_edges import (
    FOLD_COLUMNS,
    PAIR_COLUMNS,
    PAIR_TABLE_COLUMNS,
    SUMMARY_COLUMNS,
    SUMMARY_METRICS,
    IndirectEdgesResult,
    decompose_pairs,
    study_indirect_edges,
    summarize_pairs,
    write_indirect_edges_tables,
)
from miax.graph.fdr import benjamini_hochberg
from miax.graph.pcmci import pcmci_qvalues, run_pcmci
from miax.graph.significance import scale_residuals

# Parametros pequenos para que el calculo corra rapido.
FAST: dict[str, object] = {"min_obs": 200, "min_shift_rows": 50}
RAW: dict[str, object] = {**FAST, "vol_window": None, "vol_min_periods": None}
STEPS = ("rows", "own", "others", "full", "placebo")
REASONS = ("rows", "own_past", "others")
TESTS = ["2023-01-01", "2023-04-01", "2024-01-01"]


def _frame(data: np.ndarray, columns: list[str]) -> pd.DataFrame:
    index = pd.date_range("2022-01-01", periods=len(data), freq="5min", tz="UTC")
    return pd.DataFrame(data, index=index, columns=columns)


def _common_cause(n: int = 3000, seed: int = 3) -> pd.DataFrame:
    """Z mueve X a 1 barra e Y a 2: X(t-1) e Y(t) se parecen solo por Z(t-2)."""
    data = np.random.default_rng(seed).normal(size=(n, 3))
    data[1:, 1] += 0.8 * data[:-1, 0]
    data[2:, 2] += 0.8 * data[:-2, 0]
    return _frame(data, ["ZUSDT", "XUSDT", "YUSDT"])


def _autocorrelated(n: int = 3000, seed: int = 7) -> pd.DataFrame:
    """X e Y persistentes con choques simultaneos: el adelanto sale solo de la autocorrelacion."""
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, 3))
    data[:, 1] = 0.6 * data[:, 0] + 0.8 * data[:, 1]
    for t in range(1, n):
        data[t, :2] += 0.7 * data[t - 1, :2]
    return _frame(data, ["XUSDT", "YUSDT", "WUSDT"])


def _rows_case(n: int = 4000, seed: int = 9) -> pd.DataFrame:
    """X -> Y solo en el primer 45 %, justo donde falta W, que despues es causa de Y."""
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, 3))
    cut = int(0.45 * n)
    data[1:cut, 1] += 0.35 * data[: cut - 1, 0]
    data[cut:, 1] += 0.8 * data[cut - 1 : -1, 2]
    data[:cut, 2] = np.nan
    return _frame(data, ["XUSDT", "YUSDT", "WUSDT"])


def _gappy(n: int = 3000, seed: int = 5, holes: tuple[float, ...] | None = None) -> pd.DataFrame:
    """Causa comun, autocorrelacion y enlaces debiles; con `holes`, huecos distintos por moneda."""
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, 4))
    for t in range(2, n):
        data[t, 0] += 0.3 * data[t - 1, 0]
        data[t, 1] += 0.5 * data[t - 1, 0] + 0.3 * data[t - 1, 1]
        data[t, 2] += 0.5 * data[t - 2, 0] + 0.04 * data[t - 1, 3]
        data[t, 3] += 0.05 * data[t - 1, 1] + 0.3 * data[t - 1, 3]
    if holes is not None:
        data[rng.random(data.shape) < np.array(holes)] = np.nan
    return _frame(data, ["AUSDT", "BUSDT", "CUSDT", "DUSDT"])


HOLES = (0.02, 0.08, 0.15, 0.25)


def _by_pair(table: pd.DataFrame) -> pd.DataFrame:
    return table.set_index(["source", "target"])


def _reference(
    frame: pd.DataFrame,
    *,
    vol_window: int | None = 12,
    seed: int = 64,
    min_shift_rows: int = 50,
) -> pd.DataFrame:
    """Recalculo independiente de cada paso con regresiones y los padres de PCMCI."""
    vol_min = None if vol_window is None else 6
    result = run_pcmci(
        frame, tau_max=1, vol_window=vol_window, vol_min_periods=vol_min, drop_unusable=True
    )
    scaled = scale_residuals(frame.astype("float64"), vol_window, vol_min)
    symbols = list(result.symbols)
    out = []
    for i, x in enumerate(symbols):
        for j, y in enumerate(symbols):
            if i == j:
                continue
            cond = [node for node in result.parents[y] if node != (x, 1)]
            cond += [(s, lag + 1) for s, lag in result.parents[x] if (s, lag + 1) not in cond]
            cols = {"x": scaled[x].shift(1), "y": scaled[y]}
            cols.update({f"{s}@{lag}": scaled[s].shift(lag) for s, lag in cond})
            block = pd.DataFrame(cols).iloc[2:].dropna()
            n = len(block)
            own = [f"{s}@{lag}" for s, lag in cond if s in (x, y)]
            others = [f"{s}@{lag}" for s, lag in cond if s not in (x, y)]
            row: dict[str, object] = {
                "source": x,
                "target": y,
                "n_rows": n,
                "n_own": len(own),
                "n_others": len(others),
            }
            sets = {"rows": [], "own": own, "others": others, "full": own + others}
            blocks = {step: (block, given) for step, given in sets.items()}
            if n >= 2 * min_shift_rows:
                rng = np.random.default_rng([seed, i, j])
                shift = int(rng.integers(min_shift_rows, n - min_shift_rows + 1))
                rotated = block.copy()
                for name in others:
                    rotated[name] = np.roll(block[name].to_numpy(), shift)
                blocks["placebo"] = (rotated, own + others)
            for step in STEPS:
                if step not in blocks:
                    row[f"val_{step}"] = row[f"p_{step}"] = np.nan
                    continue
                data, given = blocks[step]
                design = np.column_stack([np.ones(n), data[given].to_numpy()])
                ends = data[["x", "y"]].to_numpy()
                rest = ends - design @ np.linalg.lstsq(design, ends, rcond=None)[0]
                val = float(np.corrcoef(rest.T)[0, 1])
                dof = n - 2 - len(given)
                t_value = abs(val) * np.sqrt(dof / (1 - val**2))
                row[f"val_{step}"] = val
                row[f"p_{step}"] = 2 * stats.t.sf(t_value, dof)
            out.append(row)
    return pd.DataFrame(out)


def _q_from_p(p_value: pd.Series) -> np.ndarray:
    """BH con los contrastes sin hacer contando como p = 1 y quedando `NaN`."""
    missing = p_value.isna().to_numpy()
    q_value = benjamini_hochberg(np.where(missing, 1.0, p_value.to_numpy()))
    q_value[missing] = np.nan
    return q_value


def _assert_consistent_reasons(table: pd.DataFrame) -> None:
    """Cada caida tiene motivo en los dos ordenes, el resto no, y los motivos suman `n_drop`."""
    dropped = table["status"] == "dropped"
    out = summarize_pairs(table)
    assert out["n_drop"] == dropped.sum()
    for suffix, column in (("", "reason"), ("_alt", "reason_alt")):
        assert table.loc[dropped, column].isin(REASONS).all()
        assert (table.loc[~dropped, column] == "").all()
        assert sum(out[f"drop_{r}{suffix}"] for r in REASONS) == out["n_drop"]


# --- decompose_pairs ---


@pytest.mark.parametrize("holes", [None, HOLES])
def test_full_step_reproduces_pcmci(holes: tuple[float, ...] | None) -> None:
    """`full` da el mismo val y q que PCMCI, con y sin huecos distintos por moneda."""
    frame = _gappy(holes=holes)
    table, gap = decompose_pairs(frame, **FAST)  # type: ignore[arg-type]
    assert list(table.columns) == PAIR_TABLE_COLUMNS
    result = run_pcmci(frame, tau_max=1, vol_window=12, vol_min_periods=6)
    off = np.nonzero(~np.eye(4, dtype=bool))
    assert gap < 1e-9
    np.testing.assert_allclose(table["val_full"], result.val[:, :, 1][off], atol=1e-9)
    np.testing.assert_allclose(table["val_pcmci"], result.val[:, :, 1][off], atol=0)
    q_ref = pcmci_qvalues(result)[:, :, 1][off]
    np.testing.assert_allclose(table["q_pcmci"], q_ref, rtol=1e-12)
    np.testing.assert_allclose(table["q_full"], q_ref, rtol=1e-6)
    # La comparacion de q no es trivial: hay valores intermedios.
    assert ((table["q_full"] > 1e-4) & (table["q_full"] < 0.99)).any()


@pytest.mark.parametrize("holes", [None, HOLES])
def test_every_step_matches_an_independent_regression(holes: tuple[float, ...] | None) -> None:
    """Filas, tamano de cada bloque, val y q de cada paso (placebo incluido) contra regresiones."""
    frame = _gappy(holes=holes)
    table, _ = decompose_pairs(frame, **FAST)  # type: ignore[arg-type]
    ref = _reference(frame)
    for name in ("source", "target", "n_rows", "n_own", "n_others"):
        assert table[name].tolist() == ref[name].tolist(), name
    assert (table["n_own"] > 0).any() and (table["n_others"] > 0).any()
    for step in STEPS:
        np.testing.assert_allclose(table[f"val_{step}"], ref[f"val_{step}"], atol=1e-9)
        np.testing.assert_allclose(table[f"q_{step}"], _q_from_p(ref[f"p_{step}"]), rtol=1e-6)


@pytest.mark.parametrize("frame", [_gappy(), _gappy(holes=HOLES), _common_cause(), _rows_case()])
def test_reasons_add_up_to_drops(frame: pd.DataFrame) -> None:
    """En los dos ordenes los motivos suman las caidas y lo que no cae no tiene motivo."""
    table, _ = decompose_pairs(frame, **FAST)  # type: ignore[arg-type]
    _assert_consistent_reasons(table)


def test_common_cause_is_others_and_placebo_keeps_it() -> None:
    """X -> Y por causa comun cae por `others` en los dos ordenes; el placebo no la quita."""
    table, _ = decompose_pairs(_common_cause(), **RAW)  # type: ignore[arg-type]
    pair = _by_pair(table).loc[("XUSDT", "YUSDT")]
    assert pair["status"] == "dropped"
    assert (pair["reason"], pair["reason_alt"]) == ("others", "others")
    assert pair["val_own"] > 0.3 and abs(pair["val_full"]) < 0.1
    assert pair["q_placebo"] <= 0.05 and pair["val_placebo"] > 0.3
    direct = _by_pair(table).loc[("ZUSDT", "XUSDT")]
    assert (direct["status"], direct["reason"], direct["reason_alt"]) == ("survives", "", "")
    out = summarize_pairs(table)
    assert out["lost_real"] > 0 and out["lost_placebo"] == 0
    assert out["median_shrink"] < 0.2


def test_own_autocorrelation_is_own_past() -> None:
    """Sin enlace y con autocorrelacion, la arista cae por el pasado propio."""
    table, _ = decompose_pairs(_autocorrelated(), **RAW)  # type: ignore[arg-type]
    for key in (("XUSDT", "YUSDT"), ("YUSDT", "XUSDT")):
        pair = _by_pair(table).loc[key]
        assert pair["status"] == "dropped"
        assert (pair["reason"], pair["reason_alt"]) == ("own_past", "own_past")
        assert pair["val_rows"] > 0.2 and abs(pair["val_own"]) < 0.1


def test_edge_lost_with_the_rows_is_rows() -> None:
    """Si la arista vive en filas donde falta un condicionante, el motivo es `rows`."""
    table, _ = decompose_pairs(_rows_case(), **RAW)  # type: ignore[arg-type]
    pair = _by_pair(table).loc[("XUSDT", "YUSDT")]
    assert pair["n_rows"] < 0.6 * pair["n_obs"]
    assert pair["q_simple"] <= 0.05 < pair["q_rows"]
    assert (pair["status"], pair["reason"], pair["reason_alt"]) == ("dropped", "rows", "rows")


def test_classification_with_non_monotonic_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """El motivo es el primer paso sin arista de cada orden, aunque luego reaparezca."""
    # Por par: (rows, own, others) con arista si/no.
    cases = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 0, 0), (1, 1, 1)]
    expected = [
        ("rows", "rows"),
        ("rows", "rows"),
        ("own_past", "own_past"),
        ("others", "others"),
        ("own_past", "others"),
        ("others", "own_past"),
    ]
    edge = dict(zip(("rows", "own", "others"), np.array(cases).T, strict=True))
    edge["full"] = np.zeros(6)
    edge["placebo"] = np.ones(6)
    queue = [1.0 - edge[step] for step in STEPS]
    real_simple, real_pcmci = study.simple_corr_pvalues, study.run_pcmci

    def all_simple(*args: object, **kwargs: object) -> pd.DataFrame:
        return real_simple(*args, **kwargs).assign(p_value=0.0)  # type: ignore[arg-type]

    def no_pcmci(*args: object, **kwargs: object) -> object:
        out = real_pcmci(*args, **kwargs)  # type: ignore[arg-type]
        return dataclasses.replace(out, p_value=np.ones_like(out.p_value))

    monkeypatch.setattr(study, "simple_corr_pvalues", all_simple)
    monkeypatch.setattr(study, "run_pcmci", no_pcmci)
    monkeypatch.setattr(study, "_student_pvalues", lambda val, dof: queue.pop(0))
    table, _ = decompose_pairs(_common_cause(), **FAST)  # type: ignore[arg-type]
    assert (table["status"] == "dropped").all()
    assert list(zip(table["reason"], table["reason_alt"], strict=True)) == expected
    _assert_consistent_reasons(table)


def test_untested_pair_leaves_every_family(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin p en un paso, el par sale de la familia de BH de todos los pasos."""
    real = study.simple_corr_pvalues

    def one_missing(*args: object, **kwargs: object) -> pd.DataFrame:
        out = real(*args, **kwargs)  # type: ignore[arg-type]
        out.loc[0, "p_value"] = np.nan
        return out

    monkeypatch.setattr(study, "simple_corr_pvalues", one_missing)
    frame = _gappy(holes=HOLES)
    table, _ = decompose_pairs(frame, **FAST)  # type: ignore[arg-type]
    ref = _reference(frame)
    first = table.iloc[0]
    assert (first["status"], first["reason"], first["reason_alt"]) == ("untested", "", "")
    for step in ("simple", *STEPS, "pcmci"):
        assert np.isnan(first[f"q_{step}"]), step
    for step in STEPS:
        np.testing.assert_allclose(
            table[f"q_{step}"].iloc[1:], _q_from_p(ref[f"p_{step}"].iloc[1:]), rtol=1e-6
        )


def test_dropped_coin_leaves_the_pairs() -> None:
    """Una moneda inutilizable no aparece y el resto no cambia."""
    frame = _common_cause()
    table, _ = decompose_pairs(frame.assign(DEADUSDT=np.nan), **FAST)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(table, decompose_pairs(frame, **FAST)[0])  # type: ignore[arg-type]


# --- placebo ---


def test_placebo_is_deterministic_per_seed_and_touches_nothing_else() -> None:
    """Misma semilla, mismo placebo; otra semilla solo cambia el placebo."""
    frame = _gappy(holes=HOLES)
    one, _ = decompose_pairs(frame, **FAST)  # type: ignore[arg-type]
    two, _ = decompose_pairs(frame, **FAST)  # type: ignore[arg-type]
    other, _ = decompose_pairs(frame, seed=1, **FAST)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(one, two)
    assert not np.allclose(one["val_placebo"], other["val_placebo"])
    cols = [c for c in PAIR_TABLE_COLUMNS if not c.endswith("placebo")]
    pd.testing.assert_frame_equal(one[cols], other[cols])


def test_placebo_without_room_is_nan_and_keeps_bh_size() -> None:
    """Sin sitio para desplazar queda NaN; la m de BH del placebo sigue siendo la de todos."""
    frame = _gappy(holes=HOLES)
    base, _ = decompose_pairs(frame, **FAST)  # type: ignore[arg-type]
    limit = int(base["n_rows"].median()) // 2
    params = {**FAST, "min_shift_rows": limit}
    some, _ = decompose_pairs(frame, **params)  # type: ignore[arg-type]
    fits = some["n_rows"] >= 2 * limit
    assert fits.any() and (~fits).any()
    assert some.loc[fits, "val_placebo"].notna().all()
    assert some.loc[~fits, ["val_placebo", "q_placebo"]].isna().all().all()
    ref = _reference(frame, min_shift_rows=limit)
    np.testing.assert_allclose(some["q_placebo"], _q_from_p(ref["p_placebo"]), rtol=1e-6)
    none, _ = decompose_pairs(frame, **{**FAST, "min_shift_rows": 5000})  # type: ignore[arg-type]
    assert none[["val_placebo", "q_placebo"]].isna().all().all()
    cols = [c for c in PAIR_TABLE_COLUMNS if not c.endswith("placebo")]
    pd.testing.assert_frame_equal(none[cols], base[cols])
    for key in ("lost_real", "lost_placebo"):
        assert np.isnan(summarize_pairs(none)[key])


# --- val_tol ---


def _shift_val(monkeypatch: pytest.MonkeyPatch, amount: float) -> None:
    real = study.run_pcmci

    def shifted(residuals: pd.DataFrame, **kwargs: object) -> object:
        out = real(residuals, **kwargs)  # type: ignore[arg-type]
        # Solo el fold con la moneda Z.
        if "ZUSDT" not in out.symbols:
            return out
        return dataclasses.replace(out, val=out.val + amount)

    monkeypatch.setattr(study, "run_pcmci", shifted)


def test_val_tol_exceeded_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si `full` no reproduce PCMCI se lanza; con tolerancia suficiente no."""
    _shift_val(monkeypatch, 1e-3)
    with pytest.raises(ValueError, match="no reproduce PCMCI"):
        decompose_pairs(_common_cause(), **FAST)  # type: ignore[arg-type]
    _, gap = decompose_pairs(_common_cause(), val_tol=0.01, **FAST)  # type: ignore[arg-type]
    assert gap == pytest.approx(1e-3, rel=1e-6)


# --- summarize_pairs ---


def _hand_table() -> pd.DataFrame:
    """Ocho pares; 1 = arista."""
    edges = {
        #          0  1  2  3  4  5  6  7
        "simple": [1, 1, 1, 1, 1, 1, 0, 1],
        "rows": [1, 1, 1, 1, 0, 1, 1, 1],
        "own": [1, 1, 1, 1, 1, 0, 1, 1],
        "others": [1, 0, 0, 1, 1, 1, 1, 1],
        "full": [1, 0, 0, 0, 0, 0, 1, 1],
        "placebo": [1, 1, 0, 1, 1, 1, 1, 0],
        "pcmci": [1, 0, 0, 0, 0, 0, 1, 1],
    }
    table = pd.DataFrame({f"q_{k}": np.where(v, 0.01, 0.5) for k, v in edges.items()})
    table.loc[3, "q_placebo"] = np.nan
    table["reason"] = ["", "others", "others", "others", "rows", "own_past", "", ""]
    table["reason_alt"] = ["", "others", "others", "own_past", "rows", "own_past", "", ""]
    table["val_own"] = [0.5, -0.4, 0.2, 0.0, 0.3, 0.3, 0.3, 0.3]
    table["val_full"] = [0.5, 0.1, -0.1, 0.05, 0.0, 0.0, 0.3, 0.3]
    table["n_obs"] = [100, 100, 100, 200, 100, 0, 100, 100]
    table["n_rows"] = [10, 20, 30, 80, 50, 0, 100, 90]
    return table


def test_summarize_pairs_by_hand() -> None:
    """Conteos, proporciones, control y encogimiento calculados a mano."""
    out = summarize_pairs(_hand_table())
    assert (out["n_simple"], out["n_pcmci"], out["n_drop"]) == (7, 3, 5)
    assert (out["drop_rows"], out["drop_own_past"], out["drop_others"]) == (1, 1, 3)
    assert (out["drop_rows_alt"], out["drop_own_past_alt"], out["drop_others_alt"]) == (1, 2, 2)
    assert out["others_share_of_drop"] == pytest.approx(3 / 5)
    assert out["others_share_of_simple"] == pytest.approx(3 / 7)
    assert out["others_share_of_drop_alt"] == pytest.approx(2 / 5)
    assert out["others_share_of_simple_alt"] == pytest.approx(2 / 7)
    # Base comun: pares 0, 1, 2 y 7 (el 3 no tiene placebo). Full quita 1 y 2; placebo, 2 y 7.
    assert out["lost_real"] == pytest.approx(2 / 4)
    assert out["lost_placebo"] == pytest.approx(2 / 4)
    # Pares 1 y 2 (el 3 tiene val_own = 0): 0.25 y 0.5.
    assert out["median_shrink"] == pytest.approx(0.375)
    # Juzgables: 7 aristas simples menos la que cae por filas.
    assert out["others_share_of_judged"] == pytest.approx(3 / 6)
    assert out["others_share_of_judged_alt"] == pytest.approx(2 / 6)
    # Aristas simples con n_obs > 0 (0-4 y 7): 0.1, 0.2, 0.3, 0.4, 0.5 y 0.9.
    assert out["median_row_share"] == pytest.approx(0.35)


def test_judged_and_row_share_without_denominator() -> None:
    """Si todas las aristas simples caen por filas, o no hay `n_obs`, queda `NaN`."""
    table = _hand_table().assign(q_rows=0.9, q_pcmci=0.9, reason="rows", reason_alt="rows")
    table.loc[6, ["reason", "reason_alt"]] = ""
    out = summarize_pairs(table)
    assert out["n_simple"] == out["drop_rows"] == 7
    assert np.isnan(out["others_share_of_judged"])
    assert np.isnan(out["others_share_of_judged_alt"])
    assert np.isnan(summarize_pairs(_hand_table().assign(n_obs=0))["median_row_share"])


def test_lost_real_and_placebo_share_the_base() -> None:
    """Un par sin placebo sale del numerador y del denominador de las dos cifras."""
    table = _hand_table()
    table.loc[[1, 2], "q_placebo"] = np.nan
    out = summarize_pairs(table)
    # Sin placebo en 1, 2 y 3 la base queda en 0 y 7: full no quita ninguno y el placebo, el 7.
    assert out["lost_real"] == 0
    assert out["lost_placebo"] == pytest.approx(1 / 2)
    none = summarize_pairs(table.assign(q_placebo=np.nan))
    assert np.isnan(none["lost_real"]) and np.isnan(none["lost_placebo"])


def test_summarize_pairs_respects_alpha() -> None:
    """`alpha` es el corte de todas las q."""
    out = summarize_pairs(_hand_table(), alpha=0.6)
    assert (out["n_simple"], out["n_pcmci"], out["n_drop"]) == (8, 8, 0)


def test_summarize_pairs_without_base_is_nan() -> None:
    """Sin aristas los conteos son 0 y las razones NaN."""
    table = _hand_table().assign(q_simple=0.9, reason="", reason_alt="")
    out = summarize_pairs(table)
    assert out["n_simple"] == 0 and out["n_drop"] == 0 and out["drop_others"] == 0
    for key in (*study._PROPORTIONS, "median_shrink", "median_row_share"):
        assert np.isnan(out[key]), key


# --- estudio ---

_FAKE = {1: _common_cause, 4: _autocorrelated}


def _fold(start: pd.Timestamp) -> FoldData:
    empty = pd.DataFrame()
    symbols = ["AUSDT", "BUSDT", "CUSDT"]
    return FoldData(
        f"{start:%Y-%m-%d}", symbols, symbols, pd.Series(1.0, index=symbols), empty, empty,
        start - pd.DateOffset(months=12), start, start + pd.DateOffset(months=3),
    )  # fmt: skip


def _fake_residuals(fold: FoldData, *args: object, **kwargs: object) -> pd.DataFrame:
    if fold.test_start.year == 2024:
        return _gappy()
    return _FAKE[fold.test_start.month]()


@pytest.fixture
def fake_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye la carga y los residuos (solo en el proceso padre) por series sinteticas."""
    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(study, "horizon_residuals", _fake_residuals)


def _run(tests: list[str] = TESTS, **kwargs: object) -> IndirectEdgesResult:
    base: dict[str, object] = {"universe": pd.DataFrame(), **RAW}
    return study_indirect_edges(tests, **{**base, **kwargs})  # type: ignore[arg-type]


def test_study_scopes_and_pooled(fake_folds: None) -> None:
    """`without_pepe` excluye 2024T1 y `pooled` es suma entre suma, no media."""
    result = _run()
    folds, pairs = result.folds, result.pairs
    assert list(folds.columns) == FOLD_COLUMNS
    assert list(pairs.columns) == PAIR_COLUMNS
    assert list(result.summary.columns) == SUMMARY_COLUMNS
    assert folds["fold"].tolist() == TESTS and (folds["error"] == "").all()
    assert len(pairs) == 6 + 6 + 12
    summary = result.summary.set_index(["scope", "metric"])
    for scope, chosen in (("all", folds), ("without_pepe", folds.iloc[:2])):
        assert summary.loc[scope].index.tolist() == SUMMARY_METRICS
        drop = summary.loc[(scope, "n_drop")]
        values = chosen["n_drop"].astype(float)
        assert drop["n_folds"] == len(chosen) and np.isnan(drop["pooled"])
        assert (drop["median"], drop["min"], drop["max"]) == (
            values.median(),
            values.min(),
            values.max(),
        )
        pooled = summary.loc[(scope, "others_share_of_drop"), "pooled"]
        assert pooled == pytest.approx(chosen["drop_others"].sum() / chosen["n_drop"].sum())
        expected = summarize_pairs(pairs[pairs["fold"].isin(chosen["fold"])])
        for metric in study._PROPORTIONS:
            assert summary.loc[(scope, metric), "pooled"] == pytest.approx(expected[metric])
    for suffix in ("", "_alt"):
        name = f"others_share_of_judged{suffix}"
        judged = folds["n_simple"] - folds[f"drop_rows{suffix}"]
        assert summary.loc[("all", name), "pooled"] == pytest.approx(
            folds[f"drop_others{suffix}"].sum() / judged.sum()
        )
    shares = pairs["n_rows"] / pairs["n_obs"]
    for label, row in folds.set_index("fold").iterrows():
        simple = (pairs["fold"] == label) & (pairs["q_simple"] <= 0.05)
        assert row["median_row_share"] == pytest.approx(shares[simple].median())
    assert np.isnan(summary.loc[("all", "median_row_share"), "pooled"])
    ratios = folds["others_share_of_drop"].iloc[:2]
    row = summary.loc[("without_pepe", "others_share_of_drop")]
    assert row["pooled"] != pytest.approx(ratios.mean())


def test_study_order_of_folds_and_completion(fake_folds: None) -> None:
    """Orden cronologico aunque se pidan al reves, y lo mismo con procesos en paralelo."""
    one = _run()
    other = _run(TESTS[::-1] + TESTS[:1], jobs=3)
    for a, b in zip(one, other, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_study_val_tol_gives_error_row_and_goes_on(
    fake_folds: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """El fold que no reproduce PCMCI queda con error; los demas salen."""
    _shift_val(monkeypatch, 1e-3)
    result = _run()
    assert "no reproduce PCMCI" in result.folds["error"].iloc[0]
    assert (result.folds["error"].iloc[1:] == "").all()
    assert np.isnan(result.folds["n_drop"].iloc[0])
    assert set(result.pairs["fold"]) == set(TESTS[1:])
    summary = result.summary.set_index(["scope", "metric"])
    assert summary.loc[("all", "n_drop"), "n_folds"] == 2


def test_study_residuals_failure_is_a_fold_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si el factor no ajusta, todos los folds quedan con error, sin pares y sin fallar."""

    def broken(*args: object, **kwargs: object) -> pd.DataFrame:
        raise beta.FactorFitError("ajuste fallido")

    monkeypatch.setattr(study, "load_fold", lambda start, **kw: _fold(start))
    monkeypatch.setattr(study, "horizon_residuals", broken)
    result = _run()
    assert (result.folds["error"] == "ajuste fallido").all()
    assert list(result.pairs.columns) == PAIR_COLUMNS and result.pairs.empty
    assert (result.summary["n_folds"] == 0).all()


def test_study_ignores_data_from_test_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Antifuga: cambiar los retornos desde `test_start` no cambia ninguna salida."""
    start = pd.Timestamp(TESTS[0], tz="UTC")
    train_start = start - pd.Timedelta(days=10)
    fold = _fold(start)._replace(train_start=train_start, test_end=start + pd.Timedelta(days=3))
    # Seis monedas: con tres, los residuos de suma cero hacen colineal el condicionante entero.
    frame = _common_cause(13 * 288)
    noise = np.random.default_rng(4).normal(size=(len(frame), 3))
    frame[["AUSDT", "BUSDT", "CUSDT"]] = noise
    fold = fold._replace(symbols=list(frame.columns), kept=list(frame.columns))
    frame.index = pd.date_range(train_start, periods=len(frame), freq="5min")
    changed = frame.copy()
    later = changed.index >= start
    changed.loc[later] = np.random.default_rng(99).normal(scale=50.0, size=(later.sum(), 6))

    def run(source: pd.DataFrame) -> IndirectEdgesResult:
        def returns(
            symbols: list[str], horizon: str, start_ms: int, end_ms: int, **kw: object
        ) -> pd.DataFrame:
            index_ms = source.index.as_unit("ms").asi8
            return source.loc[(index_ms >= start_ms) & (index_ms < end_ms), symbols]

        monkeypatch.setattr(beta, "horizon_returns_from_cache", returns)
        return _run(TESTS[:1])

    monkeypatch.setattr(study, "load_fold", lambda test_start, **kw: fold)
    base, after = run(frame), run(changed)
    assert (base.folds["error"] == "").all()
    assert base.pairs["n_obs"].max() == 10 * 288 - 1
    for a, b in zip(base, after, strict=True):
        pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"jobs": 0},
        {"alpha": 0.0},
        {"alpha": 1.0},
        {"pc_alpha": 1.0},
        {"vol_window": 12, "vol_min_periods": 20},
        {"vol_window": 12, "vol_min_periods": 1},
        {"min_obs": 2},
        {"min_shift_rows": 0},
        {"min_valid_share": 0.0},
        {"seed": -1},
        {"val_tol": -1.0},
        {"val_tol": float("nan")},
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
        _run(universe=None, **kwargs)


# --- tablas y CLI ---


def _result() -> IndirectEdgesResult:
    row = {**dict.fromkeys(FOLD_COLUMNS, 1.0), "error": ""}
    return IndirectEdgesResult(
        pd.DataFrame([row], columns=FOLD_COLUMNS),
        pd.DataFrame(columns=PAIR_COLUMNS),
        pd.DataFrame(columns=SUMMARY_COLUMNS),
    )


def test_write_tables_round_trip(fake_folds: None, tmp_path: Path) -> None:
    """Los tres CSV se releen con las mismas columnas y valores, con fin de linea LF."""
    result = _run()
    paths = write_indirect_edges_tables(result, out_dir=tmp_path / "tablas")
    assert [p.name for p in paths] == [
        f"indirect_edges_{name}.csv" for name in ("folds", "pairs", "summary")
    ]
    for path, table in zip(paths, result, strict=True):
        assert b"\r" not in path.read_bytes()
        again = pd.read_csv(path, keep_default_na=False, na_values={})
        assert list(again.columns) == list(table.columns)
        for column in table.columns:
            if pd.api.types.is_numeric_dtype(table[column]):
                values = pd.to_numeric(again[column].replace("", np.nan))
                np.testing.assert_allclose(values, table[column].astype(float), rtol=1e-9)
            else:
                assert again[column].astype(str).tolist() == table[column].astype(str).tolist()


def test_cli_ok_passes_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La CLI pasa `--tests`, `--jobs` y `--rebuild` y escribe las tablas."""
    calls: dict[str, object] = {}

    def fake_study(tests: list[str], **kwargs: object) -> IndirectEdgesResult:
        calls["tests"], calls["kwargs"] = tests, kwargs
        return _result()

    monkeypatch.setattr(cli, "study_indirect_edges", fake_study)
    argv = ["indirect-edges", "--tests", "2024-01-01", "--jobs", "4", "--rebuild"]
    assert cli.main([*argv, "--out-dir", str(tmp_path)]) == 0
    assert calls == {"tests": ["2024-01-01"], "kwargs": {"jobs": 4, "rebuild": True}}
    assert (tmp_path / "indirect_edges_pairs.csv").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["indirect-edges", "--tests", "2024-02-15"],
        ["indirect-edges", "--tests", "ayer"],
        ["indirect-edges", "--tests"],
        ["indirect-edges", "--jobs", "0"],
        ["indirect-edges", "--jobs", "x"],
    ],
)
def test_cli_invalid_arguments_exit_2(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Argumentos invalidos dan 2 sin ejecutar el estudio."""

    def must_not_run(*a: object, **k: object) -> IndirectEdgesResult:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "study_indirect_edges", must_not_run)
    assert cli.main(argv) == 2


def test_cli_fold_error_writes_tables_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Con un fold con `error` las tablas se escriben igual, pero la salida es 1."""
    good = _result()
    bad = good.folds.assign(fold="2024-04-01", error="sin filas")
    result = good._replace(folds=pd.concat([good.folds, bad], ignore_index=True))
    monkeypatch.setattr(cli, "study_indirect_edges", lambda *a, **k: result)
    argv = ["indirect-edges", "--tests", "2024-01-01", "--out-dir", str(tmp_path)]
    assert cli.main(argv) == 1
    written = pd.read_csv(tmp_path / "indirect_edges_folds.csv")
    assert written["error"].iloc[1] == "sin filas"
    assert (tmp_path / "indirect_edges_summary.csv").exists()


@pytest.mark.parametrize("error", [RuntimeError, OSError, ValueError])
def test_cli_failure_exit_1(error: type[Exception], monkeypatch: pytest.MonkeyPatch) -> None:
    """Un fallo del trabajo da 1, no un traceback."""

    def boom(*a: object, **k: object) -> IndirectEdgesResult:
        raise error("fallo")

    monkeypatch.setattr(cli, "study_indirect_edges", boom)
    assert cli.main(["indirect-edges", "--tests", "2024-01-01"]) == 1
