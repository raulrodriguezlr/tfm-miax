"""Casos sinteticos de grafo estable e inestable en las metricas de la Epica 6 (MIAX-098)."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from miax.graph.contract import FoldGraph, validate_fold_graph
from miax.graph.persistence import (
    disjoint_chains,
    edge_frequency,
    edge_retention,
    edge_spells,
    spell_survival,
)
from miax.graph.stability import similarity_decay, similarity_table

SEED = 98
SEEDS = range(5)
N_COINS, N_WINDOWS, N_EDGES = 24, 12, 60
NAMES = tuple(f"C{i:02d}" for i in range(N_COINS))
OFF_DIAGONAL = np.flatnonzero(~np.eye(N_COINS, dtype=bool).ravel())
DENSITY = N_EDGES / len(OFF_DIAGONAL)
STORIES = ("estable", "inestable", "nucleo", "deriva")


@dataclass
class Case:
    """Metricas de una historia con una semilla, y las parejas fijas que tiene de verdad."""

    truth: set[tuple[str, str]]
    decay: pd.DataFrame
    retention: pd.DataFrame
    spells: pd.DataFrame
    survival: pd.DataFrame
    frequency: pd.DataFrame

    @property
    def frequent(self) -> set[tuple[str, str]]:
        """Parejas presentes en al menos la mitad de las ventanas."""
        table = self.frequency[self.frequency["share"] >= 0.5]
        return set(zip(table["source"], table["target"], strict=True))


def _pick(rng: np.random.Generator, size: int, avoid: AbstractSet[int] = frozenset()) -> set[int]:
    """`size` aristas al azar fuera de la diagonal y de `avoid`."""
    free = np.setdiff1d(OFF_DIAGONAL, list(avoid))
    return set(rng.choice(free, size, replace=False).tolist())


def _keep(rng: np.random.Generator, edges: set[int], size: int) -> set[int]:
    """`size` aristas al azar de `edges`."""
    return set(rng.choice(sorted(edges), size, replace=False).tolist())


def _story(kind: str, rng: np.random.Generator) -> tuple[list[set[int]], set[int]]:
    """Aristas de cada ventana y las que son fijas por construccion."""
    if kind == "estable":
        # Verdad fija; cada ventana conserva 54 y pone 6 falsas.
        truth = _pick(rng, N_EDGES)
        windows = [_keep(rng, truth, 54) | _pick(rng, 6, truth) for _ in range(N_WINDOWS)]
        return windows, truth
    if kind == "inestable":
        return [_pick(rng, N_EDGES) for _ in range(N_WINDOWS)], set()
    if kind == "nucleo":
        core = _pick(rng, 12)
        return [core | _pick(rng, N_EDGES - 12, core) for _ in range(N_WINDOWS)], core
    # Deriva: en cada paso se renuevan 9 de las 60.
    windows = [_pick(rng, N_EDGES)]
    for _ in range(N_WINDOWS - 1):
        previous = windows[-1]
        windows.append(_keep(rng, previous, N_EDGES - 9) | _pick(rng, 9, previous))
    return windows, set()


def _graph(edges: set[int], window: int) -> FoldGraph:
    """Grafo valido de la ventana trimestral numero `window`."""
    lag = np.zeros(N_COINS**2, dtype=np.int64)
    lag[list(edges)] = 1
    lag = lag.reshape(N_COINS, N_COINS)
    corr = 0.05 * lag
    # Sin fuga: datos inventados; ventanas seguidas sin solape, la ultima acaba antes de 2026.
    end = pd.Timestamp("2022-01-01", tz="UTC") + pd.DateOffset(months=3 * window)
    start = end - pd.DateOffset(months=3)
    params = {"window_months": 3}
    graph = FoldGraph(NAMES, corr, corr.copy(), lag, end, start, end, "mean", "pcmci", "5m", params)
    validate_fold_graph(graph)
    return graph


def _case(kind: str, seed: int) -> Case:
    """Pasa una historia por las metricas reales."""
    windows, fixed = _story(kind, np.random.default_rng([SEED, seed]))
    graphs = [_graph(edges, k) for k, edges in enumerate(windows)]
    chains = disjoint_chains(graphs)
    spells = edge_spells(chains)
    return Case(
        truth={(NAMES[e // N_COINS], NAMES[e % N_COINS]) for e in fixed},
        decay=similarity_decay(similarity_table(graphs)).set_index("gap_months"),
        retention=edge_retention(chains).set_index("step"),
        spells=spells,
        survival=spell_survival(spells, {"pcmci": DENSITY}).set_index("length"),
        frequency=edge_frequency(chains),
    )


@pytest.fixture(scope="module")
def cases() -> dict[str, list[Case]]:
    """Las cuatro historias con cada semilla, calculadas una sola vez."""
    return {kind: [_case(kind, seed) for seed in SEEDS] for kind in STORIES}


def test_stable_graph(cases: dict[str, list[Case]]) -> None:
    """Verdad fija con ruido: exceso alto sin caida, retencion alta y la verdad recuperada."""
    for case in cases["estable"]:
        excess = case.decay["jaccard_excess"]
        # 0,5 y 0,1 son los limites de la regla de la 092 (estabilidad-grafo.md, §2.2).
        assert excess[3] > 0.5
        assert excess[3] - excess[12] < 0.1
        assert case.decay["jaccard_excess_degree"][3] > 0.5
        assert (case.retention["retention"] > case.retention["chance"] + 0.5).all()
        assert case.frequent == case.truth


def test_unstable_graph(cases: dict[str, list[Case]]) -> None:
    """Grafos independientes: exceso nulo, tambien con grados, y retencion igual al azar."""
    for case in cases["inestable"]:
        for column in ("jaccard_excess", "jaccard_excess_degree"):
            assert case.decay[column][3] == pytest.approx(0, abs=0.05)
            assert case.decay[column][12] == pytest.approx(0, abs=0.05)
        gap = case.retention["retention"] - case.retention["chance"]
        assert (gap.abs() < 0.08).all()
        # El azar con grados casi coincide con el uniforme: aqui no hay monedas dominantes.
        assert len(case.retention) == 8
        difference = case.retention["chance_degree"] - case.retention["chance"]
        assert (difference.abs() < 0.03).all()


def test_persistent_core(cases: dict[str, list[Case]]) -> None:
    """Un nucleo fijo entre aristas nuevas: poco exceso, constante, y el nucleo encontrado."""
    for case in cases["nucleo"]:
        for column in ("jaccard_excess", "jaccard_excess_degree"):
            excess = case.decay[column]
            assert 0.04 < excess[3] < 0.2
            assert 0.04 < excess[12] < 0.2
            assert abs(excess[3] - excess[12]) < 0.07
        retention = case.retention["retention"]
        assert (retention > case.retention["chance"] + 0.08).all()
        assert retention.max() - retention.min() < 0.12
        assert case.truth <= case.frequent
        assert len(case.frequent - case.truth) <= 3


def test_drifting_graph(cases: dict[str, list[Case]]) -> None:
    """Renovacion gradual: exceso y retencion caen con la distancia en el tiempo."""
    for case in cases["deriva"]:
        excess = case.decay["jaccard_excess"]
        assert excess[3] - excess[12] > 0.1
        retention = case.retention["retention"]
        assert retention[1] - retention[8] > 0.1


def test_stories_are_ordered(cases: dict[str, list[Case]]) -> None:
    """Con la misma semilla, inestable < nucleo < estable en exceso y en retencion."""
    for unstable, core, stable in zip(
        cases["inestable"], cases["nucleo"], cases["estable"], strict=True
    ):
        excess = [case.decay["jaccard_excess"][3] for case in (unstable, core, stable)]
        retention = [case.retention["retention"][1] for case in (unstable, core, stable)]
        assert excess[0] < excess[1] < excess[2]
        assert retention[0] < retention[1] < retention[2]


def test_survival_hides_stability(cases: dict[str, list[Case]]) -> None:
    """Documenta un limite de la curva de duracion, no un fallo: solo cuenta rachas vistas nacer."""
    for case in cases["estable"]:
        # Nacen ruido y verdaderas que faltan una ventana y vuelven: S(1) bajo pese a ser estable.
        assert case.decay["jaccard_excess"][3] > 0.5
        assert 0.35 < case.survival["survival"][1] < 0.5
    for core, unstable in zip(cases["nucleo"], cases["inestable"], strict=True):
        # Las parejas fijas estan truncadas por la izquierda: no entran en la curva.
        pairs = pd.MultiIndex.from_frame(core.spells[["source", "target"]])
        fixed = core.spells[pairs.isin(list(core.truth))]
        assert len(fixed) == len(core.truth)
        assert fixed["left_truncated"].all()
        born = core.survival["survival"][1]
        assert born == pytest.approx(unstable.survival["survival"][1], abs=0.08)
        assert born == pytest.approx(DENSITY, abs=0.07)
