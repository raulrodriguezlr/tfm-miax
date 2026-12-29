"""Rupturas en la secuencia de grafos (MIAX-094): funciones puras, valores a mano."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from miax.graph.regimes import (
    change_contrast,
    find_breaks,
    lift_matrix,
    plant_break,
    presence_tensors,
    tensor_lift,
)
from tests.unit.test_stability import _graph

SEED = 94


def _noise(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    values = rng.normal(0, scale, (n, n))
    return (values + values.T) / 2


def _block_lift(n: int, cuts: tuple[int, ...], *, seed: int = SEED) -> np.ndarray:
    """Coincidencias altas dentro de cada tramo y bajas entre tramos, con ruido."""
    regime = np.searchsorted(np.array(cuts), np.arange(n), side="right")
    lift = np.where(regime[:, None] == regime[None, :], 10.0, 2.0)
    return lift + _noise(np.random.default_rng(seed), n, 0.3)


def _loop_contrast(lift: np.ndarray, w: int) -> np.ndarray:
    """Referencia lenta, con la resta por separacion que se quito: la salida es la misma."""
    n = len(lift)
    medians = {g: np.median([-lift[i, i + g] for i in range(n - g)]) for g in range(1, 2 * w)}

    def dist(i: int, j: int) -> float:
        return -lift[i, j] - medians[j - i]

    scores = []
    for t in range(w, n - w + 1):
        left, right = range(t - w, t), range(t, t + w)
        cross = np.mean([dist(i, j) for i in left for j in right])
        inside = [np.mean([dist(i, j) for i in s for j in s if i < j]) for s in (left, right)]
        scores.append(cross - np.mean(inside))
    scores = np.array(scores) - np.median(scores)
    return scores / (1.4826 * np.median(np.abs(scores)))


# --- lift_matrix ---


def _three_graphs() -> list:
    a = _graph("ABCD", {"AB": (1, 0.3), "BC": (1, 0.3)}, end="2024-04-01")
    b = _graph("BCDE", {"BC": (1, 0.3), "DE": (1, 0.3)}, end="2024-07-01")
    c = _graph("ABCD", {"AB": (1, 0.3), "BC": (1, 0.3), "CD": (1, 0.3)}, end="2024-10-01")
    return [a, b, c]


def test_lift_by_hand_common_coins_and_order() -> None:
    """Entrada desordenada: orden temporal, indice por inicio y solo monedas comunes."""
    a, b, c = _three_graphs()
    frame = lift_matrix([c, a, b])
    assert list(frame.index) == [g.estimation_start for g in (a, b, c)]
    assert list(frame.columns) == list(frame.index)
    # a-b: comunes BCD; aristas BC y BC: 1 * 3*2 / (1*1) = 6.
    # a-c: ABCD; 2 y 3 aristas, 2 comunes: 2 * 12 / 6 = 4.
    # b-c: BCD; BC frente a BC y CD: 1 * 6 / (1*2) = 3.
    expected = np.array([[0, 6, 4], [6, 0, 3], [4, 3, 0]], dtype=float)
    np.testing.assert_allclose(frame.to_numpy(), expected)
    assert frame.attrs["min_common"] == 3


def test_lift_dropped_coins_are_not_common() -> None:
    """Una moneda en `dropped` no cuenta."""
    a = _graph("ABCD", {"AB": (1, 0.3), "BC": (1, 0.3)}, end="2024-04-01")
    b = _graph("ABCD", {"AB": (1, 0.3)}, end="2024-07-01", dropped=["D"])
    frame = lift_matrix([a, b])
    assert frame.iloc[0, 1] == pytest.approx(1 * 6 / (2 * 1))
    assert frame.attrs["min_common"] == 3


def test_lift_symbols_restricts_every_graph() -> None:
    """`symbols` recorta antes de contar; los nombres que no estan se ignoran."""
    frame = lift_matrix(_three_graphs(), symbols=["B", "C", "D", "Z"])
    # a queda con BC, b con BC, c con BC y CD.
    expected = np.array([[0, 6, 3], [6, 0, 3], [3, 3, 0]], dtype=float)
    np.testing.assert_allclose(frame.to_numpy(), expected)


def test_lift_pair_without_edges_names_the_dates() -> None:
    """Par sin aristas comunes: ValueError con las fechas de inicio."""
    a = _graph("ABCD", {"AB": (1, 0.3)}, end="2024-04-01")
    b = _graph("ABCD", {}, end="2024-07-01")
    with pytest.raises(ValueError, match="1 pares de ventanas sin aristas: 2024-01-01/2024-04-01"):
        lift_matrix([b, a])


def test_lift_empty_and_single_graph() -> None:
    """Sin pares no hay nada que comparar."""
    assert lift_matrix([]).empty
    one = lift_matrix([_three_graphs()[0]])
    assert one.shape == (1, 1)
    assert one.attrs["min_common"] == 0


# --- change_contrast ---


def test_contrast_by_hand() -> None:
    """Serie de 8 con w = 2 y medianas por separacion nulas."""
    lift = np.zeros((8, 8))
    lift[0, 1] = 1
    lift[3, 4] = -4
    # Puntuaciones de los cortes 2..6: 0.5, -2, 1, -2, 0; mediana 0 y MAD 1.4826.
    expected = np.array([0.5, -2, 1, -2, 0]) / 1.4826
    np.testing.assert_allclose(change_contrast(lift, 2), expected)


@pytest.mark.parametrize("w", [2, 3, 6])
def test_contrast_matches_loop_reference(w: int) -> None:
    """Igual que la version par a par."""
    lift = _noise(np.random.default_rng(w), 29, 1.0)
    np.testing.assert_allclose(change_contrast(lift, w), _loop_contrast(lift, w))


@pytest.mark.parametrize("cut", [8, 15, 23])
def test_contrast_planted_break_at_exact_index(cut: int) -> None:
    """El maximo cae en la primera ventana del tramo nuevo."""
    contrast = change_contrast(_block_lift(32, (cut,)), 6 if 6 <= cut <= 26 else 4)
    assert int(np.argmax(contrast)) + 6 == cut
    assert contrast.max() > 10


def test_contrast_ignores_any_function_of_the_gap() -> None:
    """Una deriva constante (solo depende de la separacion) no cambia el contraste."""
    lift = _block_lift(30, (17,))
    gap = np.abs(np.subtract.outer(np.arange(30), np.arange(30)))
    np.testing.assert_allclose(
        change_contrast(lift + 20 * np.exp(-gap / 3), 4), change_contrast(lift, 4)
    )


def test_contrast_constant_drift_has_no_peak() -> None:
    """Deriva suave mas ruido: sin pico, muy por debajo de una ruptura."""
    gap = np.abs(np.subtract.outer(np.arange(40), np.arange(40)))
    lift = 10 * np.exp(-gap / 5) + _noise(np.random.default_rng(SEED), 40, 0.3)
    assert change_contrast(lift, 6).max() < 5


def test_contrast_does_not_modify_input_and_ignores_diagonal_and_lower() -> None:
    """Solo usa el triangulo superior."""
    lift = _block_lift(16, (8,))
    original = lift.copy()
    base = change_contrast(lift, 3)
    np.testing.assert_array_equal(lift, original)
    other = lift.copy()
    other[np.tril_indices(16)] = 123.0
    np.testing.assert_allclose(change_contrast(other, 3), base)


@pytest.mark.parametrize(("n", "w"), [(15, 4), (7, 2), (0, 2), (20, 1), (20, 0)])
def test_contrast_rejects_short_series_and_narrow_width(n: int, w: int) -> None:
    """Serie corta o anchura menor que 2."""
    with pytest.raises(ValueError, match="half_width"):
        change_contrast(_noise(np.random.default_rng(SEED), n, 1.0), w)


def test_contrast_minimum_length_is_accepted() -> None:
    """Con n = 4*half_width vale."""
    assert len(change_contrast(_noise(np.random.default_rng(SEED), 16, 1.0), 4)) == 9


def test_contrast_without_variation_raises() -> None:
    """MAD 0."""
    with pytest.raises(ValueError, match="MAD 0"):
        change_contrast(np.ones((12, 12)), 3)


def test_contrast_far_data_only_enters_through_scale_and_centre() -> None:
    """Sin fuga: es descriptivo. Lo lejano solo entra por el centro y la escala de la serie.

    Se cambian todos los pares con una ventana a partir de la 20: los cortes cuyo bloque acaba
    antes solo se desplazan y reescalan, todos igual. Las medianas por separacion se cancelan.
    """
    n, w = 40, 3
    rng = np.random.default_rng(SEED)
    lift = _noise(rng, n, 1.0)
    other = lift.copy()
    other[:, 20:] += rng.normal(0, 8, (n, n - 20))
    before, after = change_contrast(lift, w), change_contrast(other, w)
    safe = slice(0, 20 - 2 * w + 1)  # cortes w..20 - w
    slope, shift = np.polyfit(before[safe], after[safe], 1)
    np.testing.assert_allclose(after[safe], slope * before[safe] + shift, atol=1e-9)
    # No es invariante: la escala es de la serie entera, por eso no vale para predecir.
    assert not np.allclose(before[safe], after[safe])


# --- find_breaks ---


def test_find_breaks_excludes_neighbours_by_width() -> None:
    """Los vecinos del maximo no cuentan."""
    contrast = np.array([0, 10, 9, 8, 0, 0, 7, 0], dtype=float)
    assert find_breaks(contrast, 3, 5) == [4, 9]


@pytest.mark.parametrize(
    ("contrast", "expected"),
    [([10, 0, 0, 9], [3, 6]), ([10, 0, 9, 0], [3]), ([9, 0, 0, 10], [6, 3])],
)
def test_find_breaks_width_boundary_and_order(contrast: list, expected: list) -> None:
    """A `half_width` exacto se conservan; a uno menos, no. Orden de mayor a menor."""
    assert find_breaks(np.array(contrast, dtype=float), 3, 5) == expected


def test_find_breaks_several_and_ties() -> None:
    """Varios cortes empatados, en orden de posicion."""
    contrast = np.zeros(20)
    contrast[[2, 9, 16]] = 6
    assert find_breaks(contrast, 4, 5) == [6, 13, 20]


@pytest.mark.parametrize("values", [[5.0, 5.0], [1.0, 4.9], [], [np.nan, np.nan]])
def test_find_breaks_nothing_above_threshold(values: list) -> None:
    """El umbral es estricto."""
    assert find_breaks(np.array(values), 2, 5) == []


@pytest.mark.parametrize("w", [0, -1])
def test_find_breaks_rejects_width(w: int) -> None:
    """Anchura menor que 1."""
    with pytest.raises(ValueError, match="half_width"):
        find_breaks(np.array([1.0]), w, 0)


def test_break_position_maps_to_first_new_window_date() -> None:
    """De punta a punta con grafos: la fecha es el inicio de la primera ventana nueva."""
    ends = pd.date_range("2022-02-01", periods=24, freq="MS")
    old = ["AB", "BC", "CD", "DE", "EF", "FA"]
    new = ["AC", "BD", "CE", "DF", "EA", "FB"]
    rng = np.random.default_rng(SEED)
    graphs = []
    for index, end in enumerate(ends):
        pool = old if index < 13 else new
        chosen = rng.choice(pool, 4, replace=False)
        edges = {str(pair): (1, 0.3) for pair in chosen}
        edges[["BA", "CB", "DC"][int(rng.integers(3))]] = (1, 0.3)
        graphs.append(_graph("ABCDEF", edges, end=f"{end:%Y-%m-%d}", window_months=1))
    frame = lift_matrix(graphs)
    contrast = change_contrast(frame.to_numpy(), 6)
    cut = find_breaks(contrast, 6, float(contrast.max()) - 1e-9)[0]
    assert cut == 13
    assert frame.index[cut] == graphs[13].estimation_start
    assert frame.index[cut] == ends[12].tz_localize("UTC")


# --- tensores y rupturas plantadas ---


def _changing_graphs(seed: int = SEED) -> list:
    """Ventanas con monedas que entran, salen o quedan en `dropped`, en orden barajado."""
    rng = np.random.default_rng(seed)
    graphs = []
    for index, end in enumerate(pd.date_range("2022-02-01", periods=9, freq="MS")):
        coins = "ABCDEFGH"[index // 3 : 6 + index // 3]
        dropped = [coins[index % 6]] if index % 2 else []
        usable = [c for c in coins if c not in dropped]
        pairs = [a + b for a in usable for b in usable if a != b]
        edges = {str(k): (1, 0.3) for k in rng.choice(pairs, 14, replace=False)}
        graphs.append(_graph(coins, edges, end=f"{end:%Y-%m-%d}", window_months=1, dropped=dropped))
    return [graphs[i] for i in rng.permutation(9)]


def test_tensor_lift_equals_lift_matrix() -> None:
    """Con `dropped` y monedas que entran y salen, y entrada desordenada."""
    for seed in range(5):
        graphs = _changing_graphs(seed)
        np.testing.assert_allclose(
            tensor_lift(*presence_tensors(graphs)), lift_matrix(graphs).to_numpy(), atol=1e-12
        )


def test_presence_tensors_by_hand() -> None:
    """Union de monedas por nombre; `dropped` no cuenta como presente; direccion fila a columna."""
    b = _graph("CA", {"CA": (2, -0.4)}, end="2024-07-01")
    a = _graph("ABC", {"AB": (1, 0.3)}, end="2024-04-01", dropped=["C"])
    seen, edge = presence_tensors([b, a])
    np.testing.assert_array_equal(seen, [[1, 1, 0], [1, 0, 1]])
    expected = np.zeros((2, 3, 3))
    expected[0, 0, 1] = expected[1, 2, 0] = 1
    np.testing.assert_array_equal(edge, expected)


def test_tensor_lift_empty_pair_is_nan() -> None:
    """Donde `lift_matrix` falla, el tensor deja NaN solo en ese par."""
    graphs = [
        _graph("ABCD", {"AB": (1, 0.3)}, end="2024-04-01"),
        _graph("ABCD", {}, end="2024-07-01"),
        _graph("ABCD", {"AB": (1, 0.3)}, end="2024-10-01"),
    ]
    lift = tensor_lift(*presence_tensors(graphs))
    assert np.isnan(lift[0, 1]) and np.isnan(lift[1, 2])
    assert lift[0, 2] == pytest.approx(12)
    np.testing.assert_array_equal(np.diag(lift), 0)


def test_contrast_only_fails_on_nan_it_uses() -> None:
    """Un NaN a separacion >= 2*w no se usa; uno cercano impide escalar."""
    lift = _block_lift(20, (10,))
    far = lift.copy()
    far[0, 19] = far[19, 0] = np.nan
    np.testing.assert_allclose(change_contrast(far, 3), change_contrast(lift, 3))
    lift[9, 10] = np.nan
    with pytest.raises(ValueError, match="pares sin aristas"):
        change_contrast(lift, 3)


@pytest.mark.parametrize("coins", [[1, 4], [0, 2, 3, 5, 6], list(range(8)), [2, 2, 7]])
def test_plant_break_rotates_only_the_requested_coins(coins: list) -> None:
    """Un ciclo sin puntos fijos, el mismo en todas las ventanas desde `cut`, sin mutar."""
    seen = np.tile(np.arange(1.0, 9), (7, 1))
    edge = np.random.default_rng(1).random((7, 8, 8))
    originals = seen.copy(), edge.copy()
    wanted = set(coins)
    for seed in range(20):
        new_seen, new_edge = plant_break(seen, edge, 4, coins, rng=np.random.default_rng(seed))
        swap = new_seen[4].astype(int) - 1
        assert sorted(swap) == list(range(8))
        assert {i for i in range(8) if swap[i] != i} == wanted
        orbit, coin = set(), coins[0]
        while coin not in orbit:
            orbit.add(coin)
            coin = int(swap[coin])
        assert orbit == wanted
        np.testing.assert_array_equal(new_seen[4:], seen[4:][:, swap])
        # Fila y columna a la vez: la arista conserva su direccion.
        np.testing.assert_array_equal(new_edge[4:], edge[4:][:, swap][:, :, swap])
        np.testing.assert_array_equal(new_seen[:4], seen[:4])
        np.testing.assert_array_equal(new_edge[:4], edge[:4])
    np.testing.assert_array_equal(seen, originals[0])
    np.testing.assert_array_equal(edge, originals[1])


def test_plant_break_keeps_edge_counts_and_presence() -> None:
    """Mismas aristas y monedas presentes por ventana; la semilla fija el resultado."""
    seen, edge = presence_tensors(_changing_graphs())
    first = plant_break(seen, edge, 5, range(8), rng=np.random.default_rng(3))
    again = plant_break(seen, edge, 5, range(8), rng=np.random.default_rng(3))
    np.testing.assert_array_equal(first[0].sum(axis=1), seen.sum(axis=1))
    np.testing.assert_array_equal(first[1].sum(axis=(1, 2)), edge.sum(axis=(1, 2)))
    assert not np.array_equal(first[1], edge)
    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])


@pytest.mark.parametrize(
    ("cut", "coins", "message"),
    [
        (3, [1], "2 monedas"),
        (3, [1, 1], "2 monedas"),
        (3, [], "2 monedas"),
        (0, [0, 1], "cut"),
        (6, [0, 1], "cut"),
        (-1, [0, 1], "cut"),
    ],
)
def test_plant_break_rejects(cut: int, coins: list, message: str) -> None:
    """Menos de dos monedas distintas o corte sin ventanas a un lado."""
    with pytest.raises(ValueError, match=message):
        plant_break(np.ones((6, 4)), np.zeros((6, 4, 4)), cut, coins, rng=np.random.default_rng(0))
