"""Tests de las aristas dirigidas a partir de una ejecucion de PCMCI (MIAX-081)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from miax.graph import (
    PcmciResult,
    build_adjacency,
    build_edges,
    fdr_table,
    lag_matrix,
    lead_lag_pvalues,
    pcmci_edges,
    pcmci_qvalues,
    prune_edges,
    run_pcmci,
)

SEED = 81
COLS = ["source", "target", "lag", "weight", "corr", "sign", "q_value"]

# Extremo a extremo: x1(t) = 0,4 * x0(t-1) + e y x3(t) = -0,4 * x2(t-3) + e.
N_OBS = 1500
COEF = 0.4
SYMBOLS = ("SOLUSDT", "BTCUSDT", "XRPUSDT", "ADAUSDT")
LINKS = {("SOLUSDT", "BTCUSDT", 1): 1, ("XRPUSDT", "ADAUSDT", 3): -1}
LINK_Q_MAX = 1e-8
# Cota fijada antes de ejecutar: 34 contrastes nulos con FDR 0,05, casi nunca mas de 2 falsos.
MAX_FALSE_EDGES = 2


def blank(n: int, tau_max: int) -> tuple[np.ndarray, np.ndarray]:
    """`val` y `p_value` sin nada significativo, con la diagonal y el retardo 0 como trampa."""
    val = np.full((n, n, tau_max + 1), 0.9)
    p = np.ones((n, n, tau_max + 1))
    p[:, :, 0] = 0.0
    p[np.arange(n), np.arange(n), :] = 0.0
    return val, p


def make_result(val: np.ndarray, p: np.ndarray, symbols: tuple[str, ...]) -> PcmciResult:
    """`PcmciResult` a mano con esas matrices."""
    return PcmciResult(
        val=val,
        p_value=p,
        symbols=symbols,
        tau_max=p.shape[2] - 1,
        pc_alpha=0.05,
        vol_window=None,
        dropped=(),
    )


def small_result() -> PcmciResult:
    """Tres monedas, `tau_max=2` (12 contrastes) y tres enlaces sin sus reciprocos."""
    val, p = blank(3, 2)
    for cell, value, p_value in [
        ((0, 1, 2), 0.2, 0.001),
        ((2, 0, 1), -0.5, 0.003),
        ((1, 2, 1), 0.3, 0.008),
    ]:
        val[cell] = value
        p[cell] = p_value
    return make_result(val, p, ("AAA", "BBB", "CCC"))


def multi_lag_result() -> PcmciResult:
    """Pares con varios retardos significativos, el mayor `|val|` sin significacion y empates."""
    val, p = blank(2, 4)
    # A -> B: el q mas pequeno es el del retardo 1 y el mayor |val| (retardo 4) no es significativo.
    val[0, 1, 1:] = [0.2, -0.4, 0.3, 0.8]
    p[0, 1, 1:] = [1e-6, 1e-3, 1e-4, 0.9]
    # B -> A: empate de |val| entre los retardos 2 y 3, con el q menor en el 3.
    val[1, 0, 1:] = [0.1, -0.25, 0.25, 0.9]
    p[1, 0, 1:] = [1e-3, 1e-3, 1e-5, 0.9]
    return make_result(val, p, ("AAA", "BBB"))


def two_coins(p01: float, p10: float = 1.0) -> PcmciResult:
    """Dos monedas y un retardo: `m=2`, asi que `q = 2 * p` para el p pequeno."""
    val, p = blank(2, 1)
    p[0, 1, 1] = p01
    p[1, 0, 1] = p10
    return make_result(val, p, ("AAA", "BBB"))


def keys(edges: pd.DataFrame) -> list[tuple[str, str, int]]:
    """Lista `(source, target, lag)` en el orden de la tabla."""
    return [(s, t, int(lag)) for s, t, lag in zip(edges.source, edges.target, edges.lag)]


def test_full_table_of_small_asymmetric_case() -> None:
    """Tabla literal: direccion, lag, peso `|val|`, signo, q, columnas, tipos y orden."""
    result = small_result()
    expected = pd.DataFrame(
        {
            "source": pd.Series(["CCC", "BBB", "AAA"], dtype=str),
            "target": pd.Series(["AAA", "CCC", "BBB"], dtype=str),
            "lag": pd.array([1, 1, 2], dtype="Int64"),
            "weight": [0.5, 0.3, 0.2],
            "corr": [-0.5, 0.3, 0.2],
            "sign": [-1, 1, 1],
            # BH con m=12: 0,003*12/2, 0,008*12/3 y 0,001*12/1.
            "q_value": [0.018, 0.032, 0.012],
        }
    )

    out = pcmci_edges(result)

    assert list(out.columns) == COLS
    pd.testing.assert_frame_equal(out, expected, rtol=1e-12, atol=0)
    q = pcmci_qvalues(result)
    assert out["q_value"].tolist() == [q[2, 0, 1], q[1, 2, 1], q[0, 1, 2]]


def test_q_equal_to_alpha_enters_and_just_above_does_not() -> None:
    """El corte es `q <= alpha`."""
    exact = two_coins(0.025)
    above = two_coins(float(np.nextafter(0.025, 1.0)))
    assert pcmci_qvalues(exact)[0, 1, 1] == 0.05
    assert pcmci_qvalues(above)[0, 1, 1] > 0.05

    assert keys(pcmci_edges(exact)) == [("AAA", "BBB", 1)]
    assert pcmci_edges(above).empty


def test_alpha_and_method_change_the_result() -> None:
    """`alpha` mueve el corte y BY (q=0,06) descarta lo que BH (q=0,04) deja."""
    result = two_coins(0.02)

    assert len(pcmci_edges(result)) == 1
    assert len(pcmci_edges(result, method="bh")) == 1
    assert pcmci_edges(result, method="by").empty
    assert len(pcmci_edges(result, method="by", alpha=0.07)) == 1
    assert pcmci_edges(result, alpha=0.03).empty
    assert pcmci_edges(result, method="by", alpha=0.07)["q_value"].iloc[0] == pytest.approx(0.06)


@pytest.mark.parametrize("alpha", [0.05, 0.999999])
def test_nan_diagonal_and_lag_zero_are_never_edges(alpha: float) -> None:
    """Ni un contraste sin hacer, ni un autorretardo, ni el retardo 0 salen aunque su p sea 0."""
    val, p = blank(3, 2)
    p[:, :, 1:] = np.where(p[:, :, 1:] == 1.0, np.nan, p[:, :, 1:])
    p[0, 1, 2] = 1e-6
    val[2, 0, 1] = np.nan
    result = make_result(val, p, ("AAA", "BBB", "CCC"))

    assert keys(pcmci_edges(result, alpha=alpha)) == [("AAA", "BBB", 2)]


def test_one_row_per_significant_lag_by_default() -> None:
    """Sin `one_per_pair` salen todos los retardos significativos de cada par."""
    out = pcmci_edges(multi_lag_result())

    assert keys(out) == [
        ("AAA", "BBB", 2),
        ("AAA", "BBB", 3),
        ("BBB", "AAA", 2),
        ("BBB", "AAA", 3),
        ("AAA", "BBB", 1),
        ("BBB", "AAA", 1),
    ]


def test_one_per_pair_keeps_largest_abs_val_among_significant() -> None:
    """Gana el mayor `|val|` significativo (no el menor q) y en empate el retardo corto."""
    result = multi_lag_result()

    out = pcmci_edges(result, one_per_pair=True)

    assert keys(out) == [("AAA", "BBB", 2), ("BBB", "AAA", 2)]
    assert out["corr"].tolist() == [-0.4, -0.25]
    assert out["weight"].tolist() == [0.4, 0.25]
    assert out["sign"].tolist() == [-1, -1]
    q = pcmci_qvalues(result)
    assert out["q_value"].tolist() == [q[0, 1, 2], q[1, 0, 2]]
    assert list(out.index) == [0, 1]


def test_order_is_deterministic_with_tied_weights() -> None:
    """Empates de peso: por nombre de source, de target y lag, no por posicion en la matriz."""
    val, p = blank(3, 2)
    val[:] = 0.3
    val[:, :, 2] = -0.3
    p[~np.eye(3, dtype=bool)] = [0.0, 1e-6, 1e-6]
    names = ("CCC", "AAA", "BBB")
    result = make_result(val, p, names)

    out = pcmci_edges(result)

    expected = sorted((s, t, lag) for s in names for t in names for lag in (1, 2) if s != t)
    assert keys(out) == expected
    pd.testing.assert_frame_equal(out, pcmci_edges(result))


@pytest.mark.parametrize("one_per_pair", [False, True])
def test_no_edges_keeps_columns_dtypes_and_zero_adjacency(one_per_pair: bool) -> None:
    """Sin aristas la tabla tiene las mismas columnas y tipos, y la adyacencia es cero."""
    val, p = blank(3, 2)
    names = ("AAA", "BBB", "CCC")

    empty = pcmci_edges(make_result(val, p, names), one_per_pair=one_per_pair)

    assert empty.empty and list(empty.columns) == COLS
    pd.testing.assert_series_equal(empty.dtypes, pcmci_edges(small_result()).dtypes)
    assert isinstance(empty.index, pd.RangeIndex)
    adjacency = build_adjacency(empty, names)
    assert adjacency.shape == (3, 3) and (adjacency.to_numpy() == 0).all()
    assert lag_matrix(empty, names).isna().to_numpy().all()


def test_dtypes_match_those_of_build_edges() -> None:
    """Los mismos tipos que una salida real de `build_edges`, sin `n_obs`."""
    data = np.random.default_rng(SEED).standard_normal((N_OBS, 3))
    data[1:, 1] += 0.5 * data[:-1, 0]
    frame = pd.DataFrame(
        data,
        index=pd.date_range("2025-01-01", periods=N_OBS, freq="min", tz="UTC"),
        columns=["AAA", "BBB", "CCC"],
    )
    table = lead_lag_pvalues(frame, max_lag=2, n_shifts=99, min_shift_rows=100)
    real = build_edges(fdr_table(table))
    assert not real.empty

    out = pcmci_edges(small_result())

    assert list(out.columns) == [c for c in real.columns if c != "n_obs"]
    pd.testing.assert_series_equal(out.dtypes, real.dtypes.drop("n_obs"))


def test_one_per_pair_feeds_prune_and_adjacency() -> None:
    """Con `one_per_pair` pasa por `prune_edges`, `build_adjacency` y `lag_matrix`."""
    names = ("AAA", "BBB")
    edges = prune_edges(pcmci_edges(multi_lag_result(), one_per_pair=True))

    weights = build_adjacency(edges, names)
    signed = build_adjacency(edges, names, signed=True)
    lags = lag_matrix(edges, names)

    np.testing.assert_array_equal(weights.to_numpy(), [[0.0, 0.4], [0.25, 0.0]])
    np.testing.assert_array_equal(signed.to_numpy(), [[0.0, -0.4], [-0.25, 0.0]])
    assert lags.loc["AAA", "BBB"] == 2 and lags.loc["BBB", "AAA"] == 2
    assert lags.isna().to_numpy().sum() == 2


def test_repeated_pairs_are_rejected_by_adjacency() -> None:
    """Sin `one_per_pair` y con varios retardos por par, la adyacencia avisa de duplicadas."""
    edges = pcmci_edges(multi_lag_result())

    with pytest.raises(ValueError, match="duplicadas"):
        build_adjacency(edges, ("AAA", "BBB"))


@pytest.mark.parametrize("one_per_pair", [False, True])
def test_result_is_not_mutated(one_per_pair: bool) -> None:
    """No cambia `val`, `p_value` ni `symbols`."""
    result = multi_lag_result()
    val, p = result.val.copy(), result.p_value.copy()
    result.val.setflags(write=False)
    result.p_value.setflags(write=False)

    pcmci_edges(result, one_per_pair=one_per_pair)

    np.testing.assert_array_equal(result.val, val)
    np.testing.assert_array_equal(result.p_value, p)
    assert result.symbols == ("AAA", "BBB")


@pytest.mark.parametrize("alpha", [0, 1, 0.0, 1.0, -0.1, 1.5, np.nan, np.inf, None, "0.05"])
def test_invalid_alpha_raises(alpha: object) -> None:
    """`alpha` tiene que ser un numero en `(0, 1)`."""
    with pytest.raises(ValueError, match="alpha"):
        pcmci_edges(small_result(), alpha=alpha)  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["BH", "bonferroni", "", None])
def test_invalid_method_raises(method: str | None) -> None:
    """Un metodo que no es `bh` ni `by` da `ValueError`."""
    with pytest.raises(ValueError, match="method"):
        pcmci_edges(small_result(), method=method)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_val_in_significant_cell_raises(bad: float) -> None:
    """Un contraste significativo sin `val` finito es un resultado roto."""
    result = small_result()
    result.val[0, 1, 2] = bad

    with pytest.raises(ValueError, match="no finito"):
        pcmci_edges(result)


@pytest.mark.parametrize("shape", [(3, 3, 2), (3, 3, 4), (2, 2, 3)])
def test_val_and_p_shapes_must_match(shape: tuple[int, int, int]) -> None:
    """`val` con otra forma que `p_value` da `ValueError`."""
    good = small_result()

    with pytest.raises(ValueError, match="forma"):
        pcmci_edges(make_result(np.zeros(shape), good.p_value, good.symbols))


def test_end_to_end_recovers_injected_links() -> None:
    """Sobre `run_pcmci` los dos enlaces salen con su direccion, retardo y signo."""
    data = np.random.default_rng(SEED).standard_normal((N_OBS, len(SYMBOLS)))
    # Sin fuga: cada efecto en t usa la causa en t-lag, anterior.
    data[1:, 1] += COEF * data[:-1, 0]
    data[3:, 3] -= COEF * data[:-3, 2]
    frame = pd.DataFrame(
        data,
        index=pd.date_range("2025-01-01", periods=N_OBS, freq="min", tz="UTC"),
        columns=list(SYMBOLS),
    )
    result = run_pcmci(frame, tau_max=3)

    out = pcmci_edges(result)
    single = pcmci_edges(result, one_per_pair=True)

    found = dict(zip(keys(out), out["sign"], strict=True))
    for link, sign in LINKS.items():
        assert found[link] == sign
        for table in (out, single):
            row = table[[k == link for k in keys(table)]]
            assert len(row) == 1
            assert row["q_value"].iloc[0] <= LINK_Q_MAX
            assert np.sign(row["corr"].iloc[0]) == sign
    assert len(set(found) - set(LINKS)) <= MAX_FALSE_EDGES
    assert not single.duplicated(["source", "target"]).any()
    pd.testing.assert_frame_equal(out, pcmci_edges(run_pcmci(frame, tau_max=3)))
