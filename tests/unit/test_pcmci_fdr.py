"""Tests de los q-valores FDR de una ejecucion de PCMCI (MIAX-080)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, false_discovery_control

from miax.graph import PcmciResult, pcmci_qvalues, run_pcmci

SEED = 80
ALPHA = 0.05

# Cotas fijadas antes de ejecutar. Con nulo global y p uniformes independientes, BH rechaza algo
# con probabilidad exactamente ALPHA; cada cola de la binomial tiene probabilidad < 0,001.
N_REPS = 400
TAIL = 0.001
MIN_HITS = int(binom.ppf(TAIL, N_REPS, ALPHA))
MAX_HITS = int(binom.isf(TAIL, N_REPS, ALPHA))

# Enlace inyectado x1(t) = 0,5 * x0(t-2) + e: con 1500 filas el p esperado es << 1e-10.
N_OBS = 1500
COEF = 0.5
LINK = (0, 1, 2)
LINK_Q_MAX = 1e-8


def make_result(p_value: np.ndarray, tau_max: int | None = None) -> PcmciResult:
    """`PcmciResult` a mano con esos p-valores."""
    n = p_value.shape[0]
    return PcmciResult(
        val=np.zeros_like(p_value),
        p_value=p_value,
        symbols=tuple(f"S{i}USDT" for i in range(n)),
        tau_max=p_value.shape[2] - 1 if tau_max is None else tau_max,
        pc_alpha=ALPHA,
        vol_window=None,
        dropped=(),
    )


def family_mask(shape: tuple[int, ...]) -> np.ndarray:
    """Contrastes con `i != j` y retardo >= 1."""
    n = shape[0]
    mask = np.broadcast_to(~np.eye(n, dtype=bool)[:, :, None], shape).copy()
    mask[:, :, 0] = False
    return mask


def random_p(n: int = 4, tau_max: int = 2, seed: int = SEED) -> np.ndarray:
    """P-valores con bastantes pequenos, finitos en todas las celdas."""
    return np.random.default_rng(seed).random((n, n, tau_max + 1)) ** 3


def small_p() -> np.ndarray:
    """Caso `N=2`, `tau_max=2`: cuatro contrastes, con la diagonal y el retardo 0 diminutos."""
    p = np.full((2, 2, 3), 1e-9)
    p[0, 1, 1:] = [0.01, 0.04]
    p[1, 0, 1:] = [0.03, 0.5]
    return p


@pytest.mark.parametrize(
    ("method", "q01", "q10"),
    [
        # BH: p*4/rango = 0,04 0,06 0,16/3 0,5 y minimo acumulado desde la cola.
        ("bh", [0.04, 0.16 / 3], [0.16 / 3, 0.5]),
        # BY: los de BH por 1 + 1/2 + 1/3 + 1/4 = 25/12, con tope 1.
        ("by", [1 / 12, 1 / 9], [1 / 9, 1.0]),
    ],
)
def test_hand_computed_values_in_their_cell(
    method: str, q01: list[float], q10: list[float]
) -> None:
    """Q-valores calculados a mano, cada uno en su celda `[i, j, lag]`."""
    expected = np.full((2, 2, 3), np.nan)
    expected[0, 1, 1:] = q01
    expected[1, 0, 1:] = q10

    q = pcmci_qvalues(make_result(small_p()), method=method)  # type: ignore[arg-type]

    np.testing.assert_allclose(q, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("method", ["bh", "by"])
def test_single_family_over_pairs_and_lags(method: str) -> None:
    """Una sola FDR con todos los pares y retardos, ni por retardo ni por par."""
    p = random_p()
    mask = family_mask(p.shape)

    q = pcmci_qvalues(make_result(p), method=method)  # type: ignore[arg-type]

    np.testing.assert_allclose(q[mask], false_discovery_control(p[mask], method=method))
    assert np.isnan(q[~mask]).all()
    per_lag = np.full(p.shape, np.nan)
    for lag in range(1, p.shape[2]):
        keep = mask[:, :, lag]
        per_lag[:, :, lag][keep] = false_discovery_control(p[:, :, lag][keep], method=method)
    per_pair = np.full(p.shape, np.nan)
    for i, j in np.argwhere(mask[:, :, 1]):
        per_pair[i, j, 1:] = false_discovery_control(p[i, j, 1:], method=method)
    assert not np.allclose(q[mask], per_lag[mask])
    assert not np.allclose(q[mask], per_pair[mask])


@pytest.mark.parametrize("filler", [0.0, 1e-300, 1e-12, 1.0, np.nan])
def test_diagonal_and_lag_zero_have_no_influence(filler: float) -> None:
    """Cambiar los p de la diagonal o del retardo 0 no cambia ningun q."""
    base = random_p()
    mask = family_mask(base.shape)
    changed = base.copy()
    changed[~mask] = filler

    q = pcmci_qvalues(make_result(changed))

    np.testing.assert_array_equal(q, pcmci_qvalues(make_result(base)))
    assert np.isnan(q[~mask]).all()


@pytest.mark.parametrize("method", ["bh", "by"])
def test_nan_stays_nan_and_does_not_count_in_m(method: str) -> None:
    """Un contraste sin hacer queda `NaN` y es como si no existiera, no como `p = 1`."""
    p = random_p()
    holes = [(0, 1, 1), (2, 3, 2), (3, 0, 1), (1, 2, 2)]
    for cell in holes:
        p[cell] = np.nan
    mask = family_mask(p.shape) & ~np.isnan(p)

    q = pcmci_qvalues(make_result(p), method=method)  # type: ignore[arg-type]

    np.testing.assert_allclose(q[mask], false_discovery_control(p[mask], method=method))
    assert np.isnan(q[~mask]).all()
    as_one = np.where(np.isnan(p), 1.0, p)
    q_one = pcmci_qvalues(make_result(as_one), method=method)  # type: ignore[arg-type]
    assert not np.allclose(q[mask], q_one[mask])


@pytest.mark.filterwarnings("error")
def test_all_nan_gives_all_nan() -> None:
    """Sin ningun contraste hecho la salida es toda `NaN`, sin error ni avisos."""
    q = pcmci_qvalues(make_result(np.full((3, 3, 5), np.nan)))

    assert q.shape == (3, 3, 5)
    assert np.isnan(q).all()


def test_input_not_mutated_dtype_shape_and_determinism() -> None:
    """No toca `result.p_value`, devuelve `float64` con su forma y siempre lo mismo."""
    p = random_p(n=3, tau_max=4).astype("float32")
    p[0, 1, 1] = np.nan
    original = p.copy()
    p.setflags(write=False)
    result = make_result(p)

    q = pcmci_qvalues(result)

    np.testing.assert_array_equal(result.p_value, original)
    assert result.p_value.dtype == np.float32
    assert q.dtype == np.float64 and q.shape == (3, 3, 5)
    assert not np.shares_memory(q, p)
    np.testing.assert_array_equal(q, pcmci_qvalues(result))


def test_float64_input_is_not_mutated() -> None:
    """Con `float64`, donde no hay conversion que copie, la entrada tampoco cambia."""
    p = random_p()
    original = p.copy()

    q = pcmci_qvalues(make_result(p))

    np.testing.assert_array_equal(p, original)
    assert not np.shares_memory(q, p)


def test_default_method_is_bh() -> None:
    """Sin `method` se usa BH, que difiere de BY en este caso."""
    result = make_result(small_p())

    default = pcmci_qvalues(result)

    np.testing.assert_array_equal(default, pcmci_qvalues(result, method="bh"))
    assert not np.allclose(default, pcmci_qvalues(result, method="by"), equal_nan=True)


@pytest.mark.parametrize("method", ["BH", "fdr_bh", "bonferroni", "", None])
def test_invalid_method_raises(method: str | None) -> None:
    """Un metodo que no es `bh` ni `by` da `ValueError`."""
    with pytest.raises(ValueError, match="method"):
        pcmci_qvalues(make_result(small_p()), method=method)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [-0.1, 1.5, np.inf, -np.inf])
def test_p_out_of_range_raises(bad: float) -> None:
    """Un p de la familia fuera de `[0, 1]` da `ValueError`."""
    p = small_p()
    p[0, 1, 1] = bad

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        pcmci_qvalues(make_result(p))


@pytest.mark.parametrize(
    ("shape", "tau_max"),
    [((2, 2, 3), 1), ((2, 2, 3), 3), ((2, 3, 3), 2), ((3, 2, 3), 2)],
)
def test_wrong_shape_raises(shape: tuple[int, int, int], tau_max: int) -> None:
    """Una forma que no cuadra con los simbolos y `tau_max` da `ValueError`."""
    with pytest.raises(ValueError, match="forma"):
        pcmci_qvalues(make_result(np.full(shape, 0.5), tau_max=tau_max))


def test_fdr_controlled_under_global_null() -> None:
    """Sin ningun enlace real, algun `q <= alpha` en cerca de una fraccion `alpha` de casos."""
    rng = np.random.default_rng(SEED)
    hits = 0
    for _ in range(N_REPS):
        p = rng.random((4, 4, 4))
        # Autorretardos muy significativos, como en datos reales: no pueden aflojar el corte.
        p[np.arange(4), np.arange(4), :] = 1e-12
        q = pcmci_qvalues(make_result(p))
        hits += bool((q[family_mask(q.shape)] <= ALPHA).any())

    assert MIN_HITS <= hits <= MAX_HITS


def test_end_to_end_with_run_pcmci() -> None:
    """Sobre `run_pcmci`, el enlace inyectado tiene el q mas pequeno en su `[i, j, lag]`."""
    rng = np.random.default_rng(SEED)
    data = rng.standard_normal((N_OBS, 3))
    cause, effect, lag = LINK
    # La causa es anterior al efecto: x1(t) usa x0(t-2).
    data[lag:, effect] += COEF * data[:-lag, cause]
    frame = pd.DataFrame(
        data,
        index=pd.date_range("2025-01-01", periods=N_OBS, freq="min", tz="UTC"),
        columns=["ETHUSDT", "BTCUSDT", "ADAUSDT"],
    )
    result = run_pcmci(frame, tau_max=3)
    before = result.p_value.copy()

    q = pcmci_qvalues(result)

    mask = family_mask(q.shape)
    assert q.shape == (3, 3, 4)
    np.testing.assert_array_equal(np.isfinite(q), mask)
    assert q[LINK] <= LINK_Q_MAX
    assert np.unravel_index(np.nanargmin(q), q.shape) == LINK
    assert (q[mask] >= result.p_value[mask] - 1e-15).all()
    np.testing.assert_allclose(q[mask], false_discovery_control(result.p_value[mask]))
    np.testing.assert_array_equal(result.p_value, before)
