"""Tests de la correccion FDR de Benjamini-Hochberg (MIAX-065)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from miax.graph import benjamini_hochberg, fdr_table, lead_lag_pvalues


def _p_with_nan(seed: int, n: int = 200) -> np.ndarray:
    """P uniformes con empates y algunos `NaN`."""
    rng = np.random.default_rng(seed)
    p = np.round(rng.random(n), 2)
    p[rng.random(n) < 0.1] = np.nan
    return p


@pytest.mark.parametrize("method", ["bh", "by"])
@pytest.mark.parametrize("seed", range(20))
def test_matches_statsmodels(seed: int, method: str) -> None:
    """Igual que `multipletests` sobre los finitos, con empates y `NaN` devueltos como `NaN`."""
    p = _p_with_nan(seed)
    finite = np.isfinite(p)
    ref = multipletests(p[finite], alpha=0.05, method=f"fdr_{method}")[1]
    got = benjamini_hochberg(p, method=method)  # type: ignore[arg-type]
    np.testing.assert_allclose(got[finite], ref, atol=1e-12)
    assert np.isnan(got[~finite]).all()


def test_properties() -> None:
    """`q >= p`, `q <= 1`, monotono en el orden de los p y equivariante a la permutacion."""
    rng = np.random.default_rng(1)
    p = rng.random(500) ** 3
    q = benjamini_hochberg(p)
    assert (q >= p - 1e-15).all() and (q <= 1.0).all()
    order = np.argsort(p, kind="stable")
    assert (np.diff(q[order]) >= -1e-15).all()
    perm = rng.permutation(p.size)
    np.testing.assert_allclose(benjamini_hochberg(p[perm]), q[perm], atol=1e-15)


def test_single_test_equals_p() -> None:
    """Con un solo contraste `q = p` (BH y BY)."""
    for method in ("bh", "by"):
        np.testing.assert_allclose(
            benjamini_hochberg(np.array([0.03]), method=method),  # type: ignore[arg-type]
            [0.03],
        )


def test_empty_and_all_nan() -> None:
    """Vacio y todo `NaN` devuelven `NaN` de la misma forma."""
    assert benjamini_hochberg(np.array([])).shape == (0,)
    out = benjamini_hochberg(np.full(4, np.nan))
    assert out.shape == (4,) and np.isnan(out).all()


def test_2d_shape_and_input_untouched() -> None:
    """Un array 2-D conserva su forma y la entrada no se modifica."""
    p = np.array([[0.001, 0.2, np.nan], [0.04, 0.5, 0.01]])
    before = p.copy()
    q = benjamini_hochberg(p)
    assert q.shape == p.shape
    np.testing.assert_array_equal(p, before)
    finite = np.isfinite(p)
    ref = multipletests(p[finite], method="fdr_bh")[1]  # m = 5: el NaN no cuenta
    np.testing.assert_allclose(q[finite], ref, atol=1e-12)
    assert np.isnan(q[~finite]).all()


def test_nan_not_counted_in_m() -> None:
    """Los `NaN` no entran en `m`: [0.01, NaN] da q = 0.01, no 0.02."""
    np.testing.assert_allclose(benjamini_hochberg(np.array([0.01, np.nan])), [0.01, np.nan])


def test_tail_minimum_is_applied() -> None:
    """Un p bajo despues de uno alto baja el q del alto (acumulado minimo por la cola)."""
    p = np.array([0.01, 0.04, 0.03])
    # Sin acumulado: q(0.04)=0.04 y q(0.03)=0.03*3/2=0.045; con acumulado ambos 0.04.
    np.testing.assert_allclose(benjamini_hochberg(p), [0.03, 0.04, 0.04])


def test_by_never_exceeds_bh_in_rejections() -> None:
    """BY da q mayores o iguales que BH."""
    p = np.random.default_rng(2).random(300) ** 4
    assert (benjamini_hochberg(p, method="by") >= benjamini_hochberg(p) - 1e-15).all()


def test_errors() -> None:
    """P fuera de [0, 1] y metodo desconocido dan `ValueError`."""
    with pytest.raises(ValueError, match="0, 1"):
        benjamini_hochberg(np.array([0.1, 1.2]))
    with pytest.raises(ValueError, match="0, 1"):
        benjamini_hochberg(np.array([-0.1, 0.5]))
    with pytest.raises(ValueError, match="method"):
        benjamini_hochberg(np.array([0.1]), method="x")  # type: ignore[arg-type]


def test_ticket_criterion_pure_null() -> None:
    """25 000 p uniformes: sin corregir ~1 250 bajan de 0,05; con FDR casi ninguno."""
    n_sig = []
    for seed in range(20):
        p = np.random.default_rng(seed).random(25_000)
        table = fdr_table(pd.DataFrame({"p_value": p}))
        n_sig.append(int(table["significant"].sum()))
        if seed == 0:
            assert 1_000 < (p < 0.05).sum() < 1_500
    assert max(n_sig) <= 5
    assert np.mean(n_sig) <= 1.0


def test_ticket_criterion_with_real_effects() -> None:
    """Con 250 efectos reales entre 25 000, se recuperan muchos y los falsos rondan el 5 %."""
    fdp, recall = [], []
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        p = rng.random(25_000)
        p[:250] = rng.random(250) ** 20  # Beta(0,05, 1): p muy pequenos
        sig = fdr_table(pd.DataFrame({"p_value": p}))["significant"].to_numpy(dtype=bool)
        fdp.append(sig[250:].sum() / max(sig.sum(), 1))
        recall.append(sig[:250].mean())
    # BH garantiza E[FDP] <= 0,05 (~0,0495 aqui); con 20 semillas el promedio tiene ruido.
    assert np.mean(fdp) <= 0.06
    assert np.mean(recall) >= 0.6


def test_fdr_table_adds_only_two_columns() -> None:
    """Conserva columnas, orden e indice; `<NA>` donde `p` es `NaN`; no toca la entrada."""
    table = pd.DataFrame(
        {"leader": list("ABCD"), "p_value": [0.5, np.nan, 0.001, 0.2]}, index=[7, 3, 5, 1]
    )
    before = table.copy()
    out = fdr_table(table)
    pd.testing.assert_frame_equal(table, before)
    assert list(out.columns) == ["leader", "p_value", "q_value", "significant"]
    assert list(out.index) == [7, 3, 5, 1]
    assert out["q_value"].dtype == "float64"
    assert out["significant"].dtype == "boolean"
    assert out["significant"].isna().tolist() == [False, True, False, False]
    assert out["significant"].iloc[2]
    assert np.isnan(out["q_value"].iloc[1])


def test_alpha_boundary_is_significant() -> None:
    """`q == alpha` cuenta como significativo."""
    out = fdr_table(pd.DataFrame({"p_value": [0.05]}), alpha=0.05)
    assert out["q_value"].iloc[0] == 0.05
    assert bool(out["significant"].iloc[0])


def test_fdr_table_errors() -> None:
    """Falta de `p_value` y `alpha` invalido dan `ValueError`."""
    with pytest.raises(ValueError, match="p_value"):
        fdr_table(pd.DataFrame({"x": [0.1]}))
    for alpha in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="alpha"):
            fdr_table(pd.DataFrame({"p_value": [0.1]}), alpha=alpha)


def test_by_marks_no_more_than_bh() -> None:
    """BY nunca marca mas que BH."""
    p = np.random.default_rng(3).random(1000) ** 5
    table = pd.DataFrame({"p_value": p})
    bh = fdr_table(table)["significant"].sum()
    by = fdr_table(table, method="by")["significant"].sum()
    assert 0 < by <= bh


def _warnings(table: pd.DataFrame, caplog: pytest.LogCaptureFixture) -> list[str]:
    """Avisos que emite `fdr_table` sobre la tabla."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="miax.graph.fdr"):
        fdr_table(table)
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_warns_only_when_resolution_cannot_reach_threshold(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Avisa si `1/(n_null.max()+1) > alpha/m`; sin `n_null` o con resolucion fina, no."""
    p = np.random.default_rng(0).random(552)
    coarse = pd.DataFrame({"p_value": p, "n_null": 199})
    msgs = _warnings(coarse, caplog)
    assert len(msgs) == 1 and "n_shifts" in msgs[0]
    assert "nada puede ser significativo" not in msgs[0]
    fine = pd.DataFrame({"p_value": p, "n_null": 100_000})
    assert _warnings(fine, caplog) == []
    assert _warnings(pd.DataFrame({"p_value": p}), caplog) == []


def test_warns_even_when_ties_at_minimum_p_pass_bh(caplog: pytest.LogCaptureFixture) -> None:
    """552 p empatados en 0,005 con B=199: BH(0,05) marca todos, BY(0,01) ninguno; siempre avisa."""
    table = pd.DataFrame({"p_value": np.full(552, 0.005), "n_null": 199})
    cases = (("bh", 0.05, 552), ("by", 0.01, 0))  # q_BY = 0,005 * H_552 ~ 0,034 > 0,01
    for method, alpha, expected in cases:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="miax.graph.fdr"):
            out = fdr_table(table, method=method, alpha=alpha)  # type: ignore[arg-type]
        warns = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert int(out["significant"].sum()) == expected
        assert len(warns) == 1


def test_fdr_table_accepts_nullable_float() -> None:
    """Un `p_value` `Float64` con `pd.NA` se trata como `NaN`."""
    table = pd.DataFrame({"p_value": pd.array([0.01, pd.NA, 0.5], dtype="Float64")})
    out = fdr_table(table)
    assert np.isnan(out["q_value"].iloc[1])
    assert out["significant"].isna().tolist() == [False, True, False]
    assert out["q_value"].iloc[0] == pytest.approx(0.02)


def _iid_panel(seed: int, n: int = 3000, k: int = 6, link: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    if link:
        x[2:, 1] += 0.5 * x[:-2, 0]
    return pd.DataFrame(
        x, index=pd.date_range("2024-01-01", periods=n, freq="min"), columns=list("ABCDEF")
    )


def test_integration_with_lead_lag_pvalues() -> None:
    """Sin enlaces nada es significativo; con A -> B a 2 retardos, ese par lo es."""
    kw = {"n_shifts": 100, "min_shift_rows": 200, "min_obs": 100, "vol_window": None}
    null = fdr_table(lead_lag_pvalues(_iid_panel(21), **kw))
    assert len(null) == 30 and not null["significant"].any()
    linked = fdr_table(lead_lag_pvalues(_iid_panel(21, link=True), **kw))
    hit = linked[linked["significant"].astype(bool)]
    assert ((hit.leader == "A") & (hit.follower == "B")).any()
    assert len(hit) <= 2
