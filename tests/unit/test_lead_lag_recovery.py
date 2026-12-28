"""Recuperacion de un retardo conocido y ausencia de aristas en ruido puro (MIAX-075).

El camino bajo prueba es el real: `build_edges(fdr_table(lead_lag_pvalues(...)))`.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from miax.graph import (
    build_edges,
    fdr_table,
    lag_sweep,
    lead_lag_pvalues,
    select_peak_lags,
)
from miax.graph.significance import DEFAULT_VOL_WINDOW

# Cotas fijadas ANTES de ver resultados (no se ajustan para que pasen; si fallan, es un hallazgo):
# - BH a alpha=0,05 controla P(alguna arista) <= 0,05 bajo el nulo global: paneles con aristas
#   ~ Binomial(40; 0,05), P(X > 7) < 0,001. Con 20 paneles, P(X >= 5) ~ 0,003 (cota 4).
# - Aristas falsas en los 30 paneles con enlace (sorteos de ruido independientes por caso):
#   esperado <~ 1,5, cota Poisson ~99,5 % (lambda=1,5, P(X >= 6) ~ 0,0045): 5.
# - Arista inversa B -> A (con A blanca el nulo es exacto): probabilidad por panel < 1 %.
MAX_NULL_PANELS_40 = 7
MAX_NULL_PANELS_20 = 4
MAX_FALSE_EDGES = 5

SYMBOLS = list("ABCDE")
KW = {"n_shifts": 99, "min_shift_rows": 200, "min_obs": 500}
Link = tuple[str, str, int, float]  # (origen, destino, retardo, coeficiente)


def _panel(
    seed: int,
    n: int = 3000,
    k: int = 5,
    links: Sequence[Link] = (),
    noise: str = "gauss",
    missing: float = 0.0,
    vol_sigma: float = 0.08,
) -> pd.DataFrame:
    """Panel de `k` monedas con ruido `gauss`, `t3`, `ar1` o `common_vol` y enlaces inyectados.

    Los enlaces se aplican EN ORDEN sobre `x` ya modificado: en una cadena (A,B) debe ir antes que
    (B,C) para que exista el indirecto A -> C (B ya lleva la huella de A cuando se copia a C).
    """
    rng = np.random.default_rng(seed)
    if noise == "t3":
        x = rng.standard_t(3, size=(n, k))
    else:
        x = rng.standard_normal((n, k))
    if noise == "ar1":
        phis = np.linspace(0.0, 0.6, k)
        for j in range(k):
            x[:, j] = lfilter([1.0], [1.0, -phis[j]], x[:, j])
    elif noise == "common_vol":
        log_vol = lfilter([1.0], [1.0, -0.998], rng.standard_normal(n) * vol_sigma)
        x = x * np.exp(log_vol)[:, None]
    cols = SYMBOLS[:k]
    for src, dst, lag, coef in links:
        i, j = cols.index(src), cols.index(dst)
        x[lag:, j] += coef * x[:-lag, i]
    frame = pd.DataFrame(x, index=pd.date_range("2024-01-01", periods=n, freq="min"), columns=cols)
    return frame.mask(rng.random(frame.shape) < missing) if missing else frame


def _edges(panel: pd.DataFrame, **kw: object) -> pd.DataFrame:
    """Aristas del pipeline real: p-valores, BH a 0,05 y `build_edges`."""
    args = {**KW, "max_lag": 5, **kw}
    return build_edges(fdr_table(lead_lag_pvalues(panel, **args), alpha=0.05))


def _has(
    edges: pd.DataFrame, src: str, dst: str, lag: int | None = None, sign: int | None = None
) -> bool:
    """Dice si hay arista `src -> dst` (con ese retardo y signo si se piden)."""
    sel = edges[(edges.source == src) & (edges.target == dst)]
    if lag is not None:
        sel = sel[sel.lag == lag]
    if sign is not None:
        sel = sel[sel.sign == sign]
    return len(sel) > 0


@cache
def _recovery(lag: int, sign: int, rep: int) -> pd.DataFrame:
    """Aristas de un panel gaussiano con A -> B a `lag`, coef `0,5 * sign` (en cache).

    La semilla sale de `(lag, sign, rep)` con `SeedSequence`: cada caso tiene su propio ruido.
    """
    seed = int(np.random.SeedSequence([lag, 0 if sign > 0 else 1, rep]).generate_state(1)[0])
    return _edges(_panel(seed, links=[("A", "B", lag, 0.5 * sign)]))


RECOVERY_REPS = (0, 1, 2)
RECOVERY_CASES = [(lag, sign) for lag in range(1, 6) for sign in (1, -1)]


@pytest.mark.parametrize(("lag", "sign"), RECOVERY_CASES)
def test_injected_link_recovered_exactly(lag: int, sign: int) -> None:
    """En cada panel sale la arista A -> B con el retardo y el signo exactos."""
    for rep in RECOVERY_REPS:
        assert _has(_recovery(lag, sign, rep), "A", "B", lag, sign), (lag, sign, rep)


def test_reverse_direction_never_appears() -> None:
    """Con A blanca, la arista inversa B -> A no aparece en ninguno de los 30 paneles."""
    for lag, sign in RECOVERY_CASES:
        for rep in RECOVERY_REPS:
            assert not _has(_recovery(lag, sign, rep), "B", "A"), (lag, sign, rep)


def test_false_edges_bounded_in_link_panels() -> None:
    """Las aristas distintas de A -> B suman como mucho 5 en los 30 paneles."""
    total = 0
    for lag, sign in RECOVERY_CASES:
        for rep in RECOVERY_REPS:
            e = _recovery(lag, sign, rep)
            total += int(len(e) - _has(e, "A", "B"))
    assert total <= MAX_FALSE_EDGES, total


def _panels_with_edges(
    noise: str, n_panels: int, seed0: int, vol_sigma: float = 0.08, **kw: object
) -> int:
    """Numero de paneles sin enlaces (semillas `seed0..`) con al menos una arista."""
    return sum(
        len(_edges(_panel(seed0 + s, noise=noise, vol_sigma=vol_sigma), **kw)) > 0
        for s in range(n_panels)
    )


def test_pure_noise_gaussian_no_edges() -> None:
    """40 paneles gaussianos iid: como mucho 7 con alguna arista."""
    assert _panels_with_edges("gauss", 40, 1000) <= MAX_NULL_PANELS_40


VIOLENT_VOL_REASON = (
    "limite conocido: saltos bruscos de volatilidad (064 Ojo (b), D-49/D-50). Con log-AR(1) "
    "phi 0,998 y sigma 0,08 el escalado por volatilidad pasada de 60 min no basta (6/20 paneles "
    "con arista). MIAX-236: con 200 semillas de exploracion, la ventana de 60 da un 31 % de "
    "paneles con arista, la de 15 un 9 % y dividir por la volatilidad verdadera un 8,5 %. "
    "Limite aceptado (D-89): con datos reales de 2022, LUNA y FTX incluidos, el placebo sale bien. "
    "Ver docs/datos/escalado-volatilidad.md. No se cambian ni el generador ni la cota."
)


@pytest.mark.parametrize(
    ("noise", "seed0"),
    [
        ("t3", 2000),
        ("ar1", 3000),
        pytest.param(
            "common_vol", 4000, marks=pytest.mark.xfail(strict=True, reason=VIOLENT_VOL_REASON)
        ),
    ],
)
def test_pure_noise_variants_no_edges(noise: str, seed0: int) -> None:
    """Colas pesadas, AR(1) y volatilidad comun muy violenta: <= 4 de 20 paneles (escalado D-49)."""
    assert _panels_with_edges(noise, 20, seed0) <= MAX_NULL_PANELS_20


def test_pure_noise_realistic_common_volatility_no_edges() -> None:
    """Volatilidad comun mas realista (sigma 0,02, mismo phi): <= 4 de 20 paneles con escalado.

    Caso AÑADIDO tras ver fallar el de sigma 0,08 (no fijado antes de los resultados); la cota
    es la de las demas variantes.
    """
    assert _panels_with_edges("common_vol", 20, 6000, vol_sigma=0.02) <= MAX_NULL_PANELS_20


def test_violent_common_volatility_with_short_window() -> None:
    """MIAX-236: mismo caso violento con ventana 15 (minimo 8): <= 4 de 20 paneles.

    Semillas 23600..23619 y cota fijadas antes de ejecutar.
    """
    hits = _panels_with_edges("common_vol", 20, 23600, vol_window=15, vol_min_periods=8)
    assert hits <= MAX_NULL_PANELS_20, hits


@pytest.mark.parametrize(("lag", "sign"), [(1, 1), (3, -1), (5, 1)])
def test_injected_link_recovered_with_short_window(lag: int, sign: int) -> None:
    """MIAX-236: la ventana 15 no pierde el enlace de coef 0,5 (mismas semillas que `_recovery`)."""
    for rep in RECOVERY_REPS:
        seed = int(np.random.SeedSequence([lag, 0 if sign > 0 else 1, rep]).generate_state(1)[0])
        panel = _panel(seed, links=[("A", "B", lag, 0.5 * sign)])
        edges = _edges(panel, vol_window=15, vol_min_periods=8)
        assert _has(edges, "A", "B", lag, sign), (lag, sign, rep)


def test_default_applies_volatility_scaling() -> None:
    """`lead_lag_pvalues` escala por volatilidad por defecto: igual a `DEFAULT_VOL_WINDOW`."""
    panel = _panel(31, noise="common_vol")
    kw = {**KW, "n_shifts": 30}
    default = lead_lag_pvalues(panel, **kw)
    explicit = lead_lag_pvalues(panel, vol_window=DEFAULT_VOL_WINDOW, **kw)
    unscaled = lead_lag_pvalues(panel, vol_window=None, **kw)
    pd.testing.assert_frame_equal(default, explicit)
    assert not np.allclose(default["p_value"], unscaled["p_value"], equal_nan=True)


def test_common_volatility_without_scaling_breaks_the_bound() -> None:
    """Sin escalar (10 paneles, salen 10) se supera la cota de 4: el ruido puro no es vacuo."""
    assert _panels_with_edges("common_vol", 10, 4000, vol_window=None) > MAX_NULL_PANELS_20


def test_power_is_monotone_in_coefficient() -> None:
    """La tasa de acierto (A -> B a retardo 2, signo +) en 10 semillas crece con el coeficiente.

    Con coeficiente 0 no hay enlace, luego el acierto exige una arista falsa: se pide 0 exacto.
    """
    rates = []
    for coef in (0.0, 0.1, 0.3, 0.6):
        hits = sum(
            _has(_edges(_panel(5000 + s, links=[("A", "B", 2, coef)])), "A", "B", 2, 1)
            for s in range(10)
        )
        rates.append(hits / 10)
    assert rates == sorted(rates), rates
    assert rates[3] >= 0.9 and rates[0] == 0.0, rates


def test_scale_invariance_and_sign_flip() -> None:
    """Escalar A por c > 0 no cambia retardo ni p; por c < 0 invierte el signo de sus pares."""
    frame = _panel(7, links=[("A", "B", 3, 0.5)])
    kw = {**KW, "n_shifts": 30, "vol_window": None}
    base = lead_lag_pvalues(frame, **kw)
    touches_a = (base["leader"] == "A") | (base["follower"] == "A")
    for c in (3.7, -2.5):
        scaled = frame.copy()
        scaled["A"] = frame["A"] * c
        out = lead_lag_pvalues(scaled, **kw)
        flip = np.where(touches_a, np.sign(c), 1.0)
        np.testing.assert_array_equal(out["lag"].to_numpy(), base["lag"].to_numpy())
        np.testing.assert_allclose(out["p_value"], base["p_value"], rtol=1e-9)
        np.testing.assert_allclose(out["corr"], flip * base["corr"], rtol=1e-9, atol=1e-12)
        np.testing.assert_array_equal(
            out["sign"].to_numpy(), (flip * base["sign"].to_numpy()).astype(int)
        )


def test_swapping_columns_swaps_leader_and_follower() -> None:
    """Intercambiar los datos de A y B intercambia lider y seguidor con el mismo retardo."""
    frame = _panel(8, links=[("A", "B", 4, 0.5)])
    swapped = frame.copy()
    swapped["A"], swapped["B"] = frame["B"], frame["A"]
    t0 = select_peak_lags(lag_sweep(frame, 5, min_obs=500)).set_index(["leader", "follower"])
    t1 = select_peak_lags(lag_sweep(swapped, 5, min_obs=500)).set_index(["leader", "follower"])
    a, b = t0.loc[("A", "B")], t1.loc[("B", "A")]
    assert a["lag"] == b["lag"] == 4 and a["sign"] == b["sign"]
    assert a["corr"] == pytest.approx(b["corr"])


def test_time_reversal_transposes_the_sweep() -> None:
    """Invertir el tiempo traspone el barrido; ancla la direccion con un lider conocido.

    La transposicion solo caza inconsistencias asimetricas entre retardos (off-by-one); no fija
    por si sola la orientacion: eso lo hace la asercion anclada con A -> B inyectado.
    """
    frame = _panel(9, links=[("A", "B", 2, 0.5), ("C", "D", 4, -0.5)])
    reversed_frame = pd.DataFrame(frame.to_numpy()[::-1], index=frame.index, columns=frame.columns)
    fwd, rev = lag_sweep(frame, 5, min_obs=500), lag_sweep(reversed_frame, 5, min_obs=500)
    assert not np.isnan(fwd.corr).any()
    # Anclaje: A lidera a B con retardo 2 (indice 1): grande en [A, B], ruido en [B, A].
    assert fwd.lags[1] == 2 and fwd.corr[0, 1, 1] > 0.3 and abs(fwd.corr[1, 0, 1]) < 0.1
    assert fwd.corr[2, 3, 3] < -0.3 and abs(fwd.corr[3, 2, 3]) < 0.1  # C -> D, retardo 4
    np.testing.assert_allclose(rev.corr.transpose(1, 0, 2), fwd.corr, rtol=1e-9, atol=1e-12)


def test_missing_values_keep_recovery_and_null() -> None:
    """Con un 10 % de huecos el enlace se recupera y el ruido puro sigue sin aristas."""
    for seed in (201, 202, 203):
        edges = _edges(_panel(seed, links=[("A", "B", 3, 0.5)], missing=0.1))
        assert _has(edges, "A", "B", 3, 1), seed
    noisy = sum(len(_edges(_panel(300 + s, missing=0.1))) > 0 for s in range(20))
    assert noisy <= MAX_NULL_PANELS_20, noisy


def test_missing_values_use_complete_pairs_not_zero_fill() -> None:
    """D-02: con huecos, `lag_sweep` es la correlacion de pandas sobre filas completas del par."""
    frame = _panel(211, links=[("A", "B", 2, 0.5)], missing=0.2)
    sweep = lag_sweep(frame, 5, min_obs=500)
    for i, a in enumerate(frame.columns):
        for j, b in enumerate(frame.columns):
            for k, lag in enumerate(sweep.lags):
                expected = frame[a].shift(int(lag)).corr(frame[b])
                assert sweep.corr[i, j, k] == pytest.approx(expected, abs=1e-9), (a, b, lag)


def test_lag_range_is_limited_to_max_lag() -> None:
    """Un enlace en `max_lag` sale; uno en 6 con `max_lag=5` no da ninguna arista A -> B."""
    assert _has(_edges(_panel(401, links=[("A", "B", 5, 0.5)])), "A", "B", 5, 1)
    edges = _edges(_panel(402, links=[("A", "B", 6, 0.5)]))
    assert not _has(edges, "A", "B")
    assert edges["lag"].between(1, 5).all()


def test_bh_counts_only_finite_p_values() -> None:
    """Con una moneda casi vacia (p NaN), BH usa `m` = p finitos y los NaN siguen NaN."""
    panel = _panel(601, links=[("A", "B", 2, 0.6)])
    panel.loc[panel.index[100:], "E"] = np.nan  # 100 filas < min_obs: todos los pares con E son NaN
    table = fdr_table(lead_lag_pvalues(panel, **KW, max_lag=5), alpha=0.05)
    p = table["p_value"].to_numpy(dtype="float64")
    finite = np.isfinite(p)
    m = int(finite.sum())
    assert 0 < m < len(p) and m == 12  # 4 monedas validas: 12 pares ordenados de 20
    order = np.argsort(p[finite])
    ranked = p[finite][order] * m / np.arange(1, m + 1)
    expected = np.empty(m)
    expected[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    q = table["q_value"].to_numpy(dtype="float64")
    np.testing.assert_allclose(q[finite], expected, rtol=1e-12)
    assert np.isnan(q[~finite]).all() and table["significant"][~finite].isna().all()
    # Par de menor p: q = p_min * m_finitos (no * 20) mientras su p quede por debajo de la mitad.
    top = int(np.argmin(np.where(finite, p, np.inf)))
    assert q[top] == pytest.approx(p[top] * m)
    assert table.loc[top, "leader"] == "A" and table.loc[top, "follower"] == "B"


def test_indirect_link_is_also_an_edge_known_limitation() -> None:
    """Caracterizacion: A -> B (2) y B -> C (3) dan tambien A -> C a 5; lo resolvera PCMCI."""
    # Limitacion documentada (064 "Ojo (a)"): la correlacion con retardo no distingue lo
    # indirecto de lo directo. Si PCMCI o un control lo elimina, este test se cambia a proposito.
    edges = _edges(_panel(501, links=[("A", "B", 2, 0.5), ("B", "C", 3, 0.5)]))
    assert _has(edges, "A", "B", 2, 1) and _has(edges, "B", "C", 3, 1)
    assert _has(edges, "A", "C", 5, 1)
