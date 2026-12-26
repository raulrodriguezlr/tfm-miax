"""Recuperacion de estructuras causales conocidas con PCMCI (MIAX-088).

El camino bajo prueba es el real: `pcmci_edges(run_pcmci(panel, tau_max=...), alpha=0.05, "bh")`
con los valores por defecto del repo (escalado por volatilidad D-49 incluido).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from miax.graph import PcmciResult, benjamini_hochberg, pcmci_edges, pcmci_qvalues, run_pcmci
from miax.graph.significance import scale_residuals
from tests.unit.leakage import assert_no_lookahead

# Cotas fijadas ANTES de ejecutar nada (no se ajustan para que pasen; si fallan, es un hallazgo):
# - Nulo global: BH a 0,05 controla P(alguna arista) <= 0,05 por panel. Con 12 paneles el numero
#   de paneles con arista ~ Binomial(12; 0,05): P(X >= 5) ~ 0,0003, luego la cota es 4 por
#   variante de ruido (gauss, t3, ar1, common_vol).
# - A -> C en la cadena (20 semillas): bajo la hipotesis nula del contraste A -> C condicionado,
#   BH limita P(arista falsa) por panel a ~0,05. Se pide <= 1 de 20 (plan; con p = 0,05 seria
#   P(X >= 2) ~ 0,26, asi que si falla por un panel suelto es ruido de la cota, no del metodo, y
#   se informa tal cual).
# - Potencia de A -> B y B -> C (coef 0,5, n = 2000, ~ 36 contrastes): potencia ~ 1, se pide >= 19
#   de 20.
# - Aristas falsas totales (distintas de A -> B y B -> C a retardo 1) en las 20 cadenas: E[V]
#   <= 0,05 * R / (1 - 0,05) ~ 0,11 por panel, ~ 2 en total; cota Poisson ~ 99,5 % con lambda = 2:
#   P(X >= 7) ~ 0,0045, luego 6.
# - Dientes: la correlacion cruzada simple del indirecto/espurio debe ser > 0,15 en valor absoluto.
#   Con coef 0,5 la cadena da A(t-2)-C(t) ~ 0,25 / sqrt(1,31) ~ 0,22 y la horquilla
#   B(t-1)-C(t) ~ 0,25 / 1,25 = 0,20; el error tipico con n = 2000 es ~ 0,022, margen > 2 sd.
# - Regla general: DENTRO de la estructura inyectada se afirma el conjunto exacto de aristas;
#   FUERA de ella (aristas con monedas ajenas) solo hay una cota agregada, porque BH controla los
#   falsos en conjunto y no panel a panel. Los casos 1, 2, 6, 7 y 10 piden el conjunto exacto; los
#   casos 3, 4 y 5 lo piden solo entre las monedas de su estructura (`_within`) y las aristas con
#   monedas ajenas se acumulan en `test_out_of_structure_edges_are_bounded_in_aggregate`.
# - Cota agregada fuera de la estructura (casos 3, 4 y 5; 10 semillas por caso = 30 paneles): bajo
#   BH, E[V] <~ 0,05 * E[R] con R ~ 3 descubrimientos por panel, luego lambda ~ 0,15 falsos por
#   panel y lambda ~ 4,5 en 30 paneles. Corte Poisson al 99,5 %: 11 (P(X >= 12) ~ 0,002). Valor
#   fijado antes de ejecutar; no se retoca tras ver resultados, y si falla se informa tal cual.
#   Un q ~ 0,003 en una arista falsa es compatible con BH si hay verdaderas muy significativas.
# - CORRECCION del plan (decidida por el coordinador antes de que fallara): `MAX_INDIRECT_PANELS`
#   pasa de 1 a 3 sobre 20 paneles. Con p = 0,05, P(X >= 2) ~ 0,26 daba un fallo espurio del ~ 26 %;
#   con 3, P(X >= 4) ~ 0,016.
# - Dientes de la cadena (caso 2): se probo una variante con `run_pcmci(..., pc_alpha=0.999)` y NO
#   es concluyente (A -> C no sale ahi: MCI sigue condicionando sobre los padres), asi que se
#   descarta. La mutacion «no condicionar» la corre el tester.
MAX_NULL_PANELS = 4
MIN_HITS = 19
MAX_INDIRECT_PANELS = 3
MAX_FALSE_EDGES = 6
MAX_OUT_OF_STRUCTURE_EDGES = 11
MIN_TOOTH_CORR = 0.15

SYMBOLS = list("ABCDE")
TAU_MAX = 3
Link = tuple[str, str, int, float]  # (origen, destino, retardo, coeficiente)
CHAIN: tuple[Link, ...] = (("A", "B", 1, 0.5), ("B", "C", 1, 0.5))


def _panel(
    seed: int,
    n: int = 2000,
    k: int = 4,
    links: Sequence[Link] = (),
    noise: str = "gauss",
    missing: float = 0.0,
    vol_sigma: float = 0.08,
) -> pd.DataFrame:
    """Panel de `k` monedas con ruido `gauss`, `t3`, `ar1` o `common_vol` y enlaces inyectados.

    Los enlaces se aplican EN ORDEN sobre `x` ya modificado: en una cadena (A,B) debe ir antes que
    (B,C) para que exista el indirecto A -> C (B ya lleva la huella de A cuando se copia a C).
    """
    assert all(link[2] >= 1 for link in links), "retardo >= 1: x[:-0] seria vacio"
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
    frame = pd.DataFrame(
        x, index=pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC"), columns=cols
    )
    return frame.mask(rng.random(frame.shape) < missing) if missing else frame


def _edges(
    panel: pd.DataFrame, one_per_pair: bool = False, candidates: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Aristas del pipeline real: PCMCI, BH a 0,05 y `pcmci_edges`."""
    result = run_pcmci(panel, tau_max=TAU_MAX, candidates=candidates)
    return pcmci_edges(result, alpha=0.05, method="bh", one_per_pair=one_per_pair)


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


def _pairs(edges: pd.DataFrame) -> set[tuple[str, str, int]]:
    """Conjunto `(source, target, lag)` de una tabla de aristas."""
    return {(r.source, r.target, int(r.lag)) for r in edges.itertuples()}


def _within(edges: pd.DataFrame, coins: Sequence[str]) -> pd.DataFrame:
    """Aristas con origen y destino ambos en `coins` (la estructura, sin monedas ajenas)."""
    return edges[edges.source.isin(list(coins)) & edges.target.isin(list(coins))]


def _outside(edges: pd.DataFrame, coins: Sequence[str]) -> int:
    """Numero de aristas con alguna moneda fuera de `coins`."""
    return len(edges) - len(_within(edges, coins))


def _lagged_corr(panel: pd.DataFrame, src: str, dst: str, lag: int) -> float:
    """Correlacion simple de `src` en `t-lag` con `dst` en `t`."""
    return float(panel[src].shift(lag).corr(panel[dst]))


@cache
def _chain_edges(seed: int) -> pd.DataFrame:
    """Aristas (todos los retardos) de la cadena A -> B -> C con la semilla dada (en cache)."""
    return _edges(_panel(1000 + seed, links=CHAIN))


@cache
def _single_link(lag: int, sign: int) -> pd.DataFrame:
    """Aristas de un panel con solo A -> B a `lag`, coef `0,5 * sign` (en cache)."""
    return _edges(_panel(100 + 10 * lag + (sign > 0), links=[("A", "B", lag, 0.5 * sign)]))


# 1 y 13. Un enlace por retardo y signo; la direccion D-47 queda anclada.
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("lag", [1, 2, 3])
def test_single_link_recovered_exactly(lag: int, sign: int) -> None:
    """Sale A -> B con ese retardo y signo, y ninguna otra arista (ni la inversa B -> A)."""
    edges = _single_link(lag, sign)
    assert _pairs(edges) == {("A", "B", lag)}, edges
    assert _has(edges, "A", "B", lag, sign)


def test_source_is_the_leader_axis_convention() -> None:
    """D-47: `source` es quien adelanta; con A -> B inyectado no sale B -> A a ningun retardo."""
    edges = _single_link(2, 1)
    assert edges.loc[0, "source"] == "A" and edges.loc[0, "target"] == "B"
    assert not _has(edges, "B", "A")
    result = run_pcmci(_panel(7, links=[("A", "B", 2, 0.5)]), tau_max=TAU_MAX)
    a, b = result.symbols.index("A"), result.symbols.index("B")
    assert abs(result.val[a, b, 2]) > 0.3 and abs(result.val[b, a, 2]) < 0.1  # [i, j, lag]


# 2. Cadena A -> B -> C con dientes.
def test_chain_keeps_direct_and_drops_indirect() -> None:
    """Salen A -> B y B -> C a retardo 1 y ninguna A -> C a ningun retardo (ni nada mas)."""
    edges = _chain_edges(0)
    assert _pairs(edges) == {("A", "B", 1), ("B", "C", 1)}, edges
    assert _has(edges, "A", "B", 1, 1) and _has(edges, "B", "C", 1, 1)


def test_chain_indirect_exists_in_plain_correlation() -> None:
    """Dientes: la correlacion simple A(t-2)-C(t) es > 0,15, asi que PCMCI quita algo real."""
    panel = _panel(1000, links=CHAIN)
    assert _lagged_corr(panel, "A", "C", 2) > MIN_TOOTH_CORR


# 3, 4 y 5: conjunto exacto solo dentro de la estructura; lo de fuera, cota agregada (ver arriba).
LINKS_3 = [("A", "B", 2, 0.5), ("B", "C", 1, 0.5)]
LINKS_4 = [("A", "B", 1, 0.5), ("A", "C", 2, 0.5)]
LINKS_5 = [("A", "B", 1, 0.5), ("A", "B", 3, 0.3)]
CASES_345 = (  # (enlaces, monedas de la estructura, semilla del caso)
    (LINKS_3, "ABC", 21),
    (LINKS_4, "ABC", 31),
    (LINKS_5, "AB", 41),
)


# 3. Cadena con retardos distintos.
def test_chain_with_different_lags() -> None:
    """A -> B (retardo 2) y B -> C (retardo 1): lo directo, sin A -> C (retardo 3)."""
    panel = _panel(21, links=LINKS_3)
    edges = _within(_edges(panel), "ABC")
    assert _pairs(edges) == {("A", "B", 2), ("B", "C", 1)}, edges
    assert _lagged_corr(panel, "A", "C", 3) > MIN_TOOTH_CORR  # el indirecto existe en lo marginal


# 4. Horquilla con retardos distintos.
def test_fork_drops_spurious_edge_between_effects() -> None:
    """A -> B (retardo 1) y A -> C (retardo 2): sale lo directo y no B -> C."""
    panel = _panel(31, links=LINKS_4)
    edges = _within(_edges(panel), "ABC")
    assert _pairs(edges) == {("A", "B", 1), ("A", "C", 2)}, edges
    assert _lagged_corr(panel, "B", "C", 1) > MIN_TOOTH_CORR  # dientes: la correlacion si la ve


# 5. Dos retardos en el mismo par.
def test_two_lags_same_pair_and_one_per_pair() -> None:
    """Con dos retardos salen las dos filas; `one_per_pair` deja la de mayor |corr| (retardo 1)."""
    panel = _panel(41, links=LINKS_5)
    both = _within(_edges(panel), "AB")
    assert _pairs(both) == {("A", "B", 1), ("A", "B", 3)}, both
    one = _within(_edges(panel, one_per_pair=True), "AB")
    assert len(one) == 1 and int(one.iloc[0]["lag"]) == 1
    assert one.iloc[0]["weight"] == both["weight"].max()


@cache
def _case_edges(case: int, seed: int) -> pd.DataFrame:
    """Aristas de todos los retardos del caso 3, 4 o 5 (indice 0, 1, 2) con esa semilla."""
    return _edges(_panel(seed, links=CASES_345[case][0]))


def test_out_of_structure_edges_are_bounded_in_aggregate() -> None:
    """Casos 3, 4 y 5, 10 semillas cada uno: las aristas con monedas ajenas suman <= 11."""
    total = sum(
        _outside(_case_edges(case, seed0 + s), coins)
        for case, (_, coins, seed0) in enumerate(CASES_345)
        for s in range(10)
    )
    assert total <= MAX_OUT_OF_STRUCTURE_EDGES, total


def test_one_per_pair_tie_keeps_shortest_lag() -> None:
    """D-48: con empate de |val| entre los retardos 2 y 3 sale el 2, no el 1 (primero en indice)."""
    val = np.zeros((2, 2, 4))
    p_value = np.ones((2, 2, 4))
    for lag, v in ((1, 0.2), (2, -0.3), (3, 0.3)):  # el lag 1 tiene |val| menor
        val[0, 1, lag] = v
        p_value[0, 1, lag] = 1e-9
    result = PcmciResult(
        val=val,
        p_value=p_value,
        symbols=("A", "B"),
        tau_max=3,
        pc_alpha=0.05,
        vol_window=None,
        dropped=(),
    )
    assert len(pcmci_edges(result)) == 3
    one = pcmci_edges(result, one_per_pair=True)
    assert len(one) == 1 and int(one.loc[0, "lag"]) == 2 and one.loc[0, "sign"] == -1


# 6. Bucle de realimentacion.
def test_feedback_loop_both_directions() -> None:
    """A -> B (retardo 1, +) y B -> A (retardo 2, -): salen las dos con su retardo y signo."""
    panel = _panel(51, links=[("A", "B", 1, 0.5), ("B", "A", 2, -0.5)])
    edges = _edges(panel)
    assert _pairs(edges) == {("A", "B", 1), ("B", "A", 2)}, edges
    assert _has(edges, "A", "B", 1, 1) and _has(edges, "B", "A", 2, -1)


# 7. Colisionador.
def test_collider_has_no_edge_between_causes() -> None:
    """A -> C y B -> C con A y B independientes: salen las dos y no A -> B ni B -> A."""
    edges = _edges(_panel(61, links=[("A", "C", 1, 0.5), ("B", "C", 1, 0.5)]))
    assert _pairs(edges) == {("A", "C", 1), ("B", "C", 1)}, edges


# 8. Ruido sin estructura.
def _null_panels_with_edges(noise: str, seed0: int, vol_sigma: float = 0.08) -> int:
    """Numero de 12 paneles sin enlaces (semillas `seed0..`) con al menos una arista."""
    return sum(
        len(_edges(_panel(seed0 + s, noise=noise, vol_sigma=vol_sigma))) > 0 for s in range(12)
    )


@pytest.mark.parametrize(
    ("noise", "seed0"), [("gauss", 2000), ("t3", 3000), ("ar1", 4000), ("common_vol", 5000)]
)
def test_pure_noise_no_edges(noise: str, seed0: int) -> None:
    """Ruido blanco, colas pesadas, AR(1) o volatilidad comun: <= 4 de 12 paneles con arista."""
    assert _null_panels_with_edges(noise, seed0) <= MAX_NULL_PANELS


# 9. Potencia y falsos positivos por semillas.
def test_chain_power_and_false_positives_over_seeds() -> None:
    """20 cadenas: lo directo sale en >= 19, A -> C en <= 1 y las aristas falsas suman <= 6."""
    runs = [_chain_edges(s) for s in range(20)]
    ab = sum(_has(e, "A", "B", 1, 1) for e in runs)
    bc = sum(_has(e, "B", "C", 1, 1) for e in runs)
    indirect = sum(_has(e, "A", "C") for e in runs)
    false = sum(len(e) - _has(e, "A", "B", 1) - _has(e, "B", "C", 1) for e in runs)
    assert ab >= MIN_HITS and bc >= MIN_HITS, (ab, bc)
    assert indirect <= MAX_INDIRECT_PANELS, indirect
    assert false <= MAX_FALSE_EDGES, false


# 10. Huecos.
def test_missing_values_keep_structure_and_differ_from_zero_fill() -> None:
    """Con 10 % de NaN la cadena sale igual; rellenar con 0 (D-02) cambia los contrastes."""
    panel = _panel(1100, links=CHAIN, missing=0.1)
    edges = _edges(panel)
    assert _pairs(edges) == {("A", "B", 1), ("B", "C", 1)}, edges
    holes = run_pcmci(panel, tau_max=TAU_MAX)
    zeros = run_pcmci(panel.fillna(0.0), tau_max=TAU_MAX)
    assert not np.allclose(holes.val, zeros.val, equal_nan=True)


def test_missing_values_are_not_zero_filled_after_scaling() -> None:
    """Los huecos no se rellenan con 0 ni despues de escalar: la salida difiere (cota 0,005)."""
    panel = _panel(1100, links=CHAIN, missing=0.1)
    holes = run_pcmci(panel, tau_max=TAU_MAX)
    filled = scale_residuals(panel, 60).fillna(0.0)
    zeros = run_pcmci(filled, tau_max=TAU_MAX, vol_window=None)
    assert np.nanmax(np.abs(holes.val - zeros.val)) > 0.005


def test_qvalues_family_excludes_lag0_and_diagonal() -> None:
    """Retardo 0 y diagonal quedan NaN en q y la familia BH es n(n-1)*tau_max contrastes."""
    n, tau = 3, 2
    rng = np.random.default_rng(7)
    p = rng.uniform(0.0, 0.2, size=(n, n, tau + 1))
    result = PcmciResult(
        val=np.full((n, n, tau + 1), 0.1),
        p_value=p,
        symbols=("A", "B", "C"),
        tau_max=tau,
        pc_alpha=0.05,
        vol_window=None,
        dropped=(),
    )
    q = pcmci_qvalues(result)
    assert np.isnan(q[:, :, 0]).all()
    assert np.isnan(q[np.arange(n), np.arange(n), :]).all()
    family = p.copy()
    family[:, :, 0] = np.nan
    family[np.arange(n), np.arange(n), :] = np.nan
    assert np.count_nonzero(~np.isnan(q)) == n * (n - 1) * tau
    np.testing.assert_allclose(q, benjamini_hochberg(family), equal_nan=True)


# 11. Con la restriccion de candidatos de la 083.
def test_candidates_drop_false_positive_of_correlation() -> None:
    """Candidatos {A->B, B->C, A->C}: PCMCI descarta A -> C y da lo mismo que con los verdaderos."""
    panel = _panel(1000, links=CHAIN)
    wide = pd.DataFrame({"source": ["A", "B", "A"], "target": ["B", "C", "C"]})
    true = wide.iloc[:2]
    restricted = _edges(panel, candidates=wide)
    assert _pairs(restricted) == {("A", "B", 1), ("B", "C", 1)}, restricted
    assert _pairs(_edges(panel, candidates=true)) == _pairs(restricted)


# 12. Reproducible y sin fuga.
def test_same_input_same_edges() -> None:
    """Misma entrada, mismas aristas (determinista: sin azar dentro del camino)."""
    panel = _panel(1000, links=CHAIN)
    pd.testing.assert_frame_equal(_edges(panel), _edges(panel))


def test_edges_before_cut_do_not_depend_on_later_rows() -> None:
    """El pipeline sobre el pasado es determinista y no mira filas posteriores."""
    panel = _panel(1200, links=CHAIN)
    cut = panel.index[1500]

    def run(frame: pd.DataFrame) -> pd.DataFrame:
        # Sin fuga: solo entran filas anteriores al corte; lo posterior no se mira.
        return _edges(frame[frame.index < cut])

    assert_no_lookahead(run, panel, cut, what="pcmci_edges")


def test_volatility_scaling_is_causal() -> None:
    """El escalado por volatilidad (D-49) de las filas < corte no cambia al perturbar el futuro."""
    panel = _panel(1300, links=CHAIN, noise="common_vol")
    cut = panel.index[1500]
    assert_no_lookahead(lambda f: scale_residuals(f, 60), panel, cut, what="scale_residuals")
