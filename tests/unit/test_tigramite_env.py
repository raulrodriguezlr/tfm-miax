"""Comprueba que tigramite esta instalado con la version fijada y que PCMCI corre (MIAX-077)."""

from __future__ import annotations

from importlib.metadata import version
from typing import Any

import numpy as np
import pytest

from tests.unit.test_requirements import (
    EXACT_PIN,
    REQUIREMENTS_PATH,
    read_requirement_lines,
)

SEED = 77
N_OBS = 500
N_VARS = 4
TAU_MAX = 2
PC_ALPHA = 0.05
LINK_COEF = 0.6

# Cotas recalculadas una unica vez al pasar a N_VARS=4 (observado: p del enlace 4e-32, val 0,496;
# p del reverso 0,55 en retardo 1 y 0,0073 en retardo 2; minimo del ruido blanco 0,0054).
# El valor esperado del enlace es la correlacion parcial 0,6 / sqrt(1 + 0,6^2) = 0,514, no 0,6.
# Las cotas dejan margen amplio y no se ajustan mas.
LINK_P_MAX = 1e-10
LINK_VAL = LINK_COEF / (1 + LINK_COEF**2) ** 0.5
LINK_VAL_TOL = 0.1
NOISE_P_MIN = 1e-3


def pinned_version(dist: str) -> str:
    """Devuelve la version exacta que requirements.txt fija para una distribucion."""
    for line in read_requirement_lines(REQUIREMENTS_PATH):
        match = EXACT_PIN.fullmatch(line)
        if match and match.group("name").lower() == dist:
            return match.group("version")
    raise AssertionError(f"{dist} no esta fijado en requirements.txt")


def run_pcmci(data: np.ndarray) -> dict[str, Any]:
    """Corre PCMCI con ParCorr sobre una matriz (T, N) y devuelve sus resultados."""
    from tigramite.data_processing import DataFrame
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    frame = DataFrame(data, var_names=[f"x{i}" for i in range(data.shape[1])])
    pcmci = PCMCI(dataframe=frame, cond_ind_test=ParCorr(), verbosity=0)
    return pcmci.run_pcmci(tau_max=TAU_MAX, pc_alpha=PC_ALPHA)


def linked_data() -> np.ndarray:
    """Cuatro series (x3 independiente) con el enlace x0(t-1) -> x1(t) de coeficiente 0,6."""
    rng = np.random.default_rng(SEED)
    data = rng.standard_normal((N_OBS, N_VARS))
    # x1(t) usa x0(t-1): el enlace va hacia adelante en el tiempo.
    data[1:, 1] += LINK_COEF * data[:-1, 0]
    return data


@pytest.fixture(scope="module")
def linked_results() -> dict[str, Any]:
    """Resultados de PCMCI sobre la serie con enlace inyectado."""
    return run_pcmci(linked_data())


@pytest.fixture(scope="module")
def noise_results() -> dict[str, Any]:
    """Resultados de PCMCI sobre ruido blanco con semilla fija."""
    rng = np.random.default_rng(SEED)
    return run_pcmci(rng.standard_normal((N_OBS, N_VARS)))


@pytest.mark.parametrize("dist", ["tigramite", "joblib"])
def test_installed_version_matches_requirements(dist: str) -> None:
    """La version instalada coincide con la fijada en requirements.txt."""
    assert version(dist) == pinned_version(dist)


def test_pcmci_output_shapes(linked_results: dict[str, Any]) -> None:
    """val_matrix y p_matrix tienen forma (N, N, tau_max + 1), con N distinto de tau_max + 1."""
    assert N_VARS != TAU_MAX + 1  # si no, una permutacion de ejes no se detectaria
    expected = (4, 4, 3)

    assert linked_results["val_matrix"].shape == expected
    assert linked_results["p_matrix"].shape == expected


def test_pcmci_recovers_injected_link(linked_results: dict[str, Any]) -> None:
    """El enlace x0(t-1) -> x1 sale con p muy pequena y la correlacion parcial esperada."""
    assert linked_results["p_matrix"][0, 1, 1] < LINK_P_MAX
    assert linked_results["val_matrix"][0, 1, 1] == pytest.approx(LINK_VAL, abs=LINK_VAL_TOL)


def test_pcmci_does_not_report_reverse_link(linked_results: dict[str, Any]) -> None:
    """El enlace inverso x1 -> x0 no sale en los retardos 1 y 2."""
    assert linked_results["p_matrix"][1, 0, 1] > NOISE_P_MIN
    assert linked_results["p_matrix"][1, 0, 2] > NOISE_P_MIN


def test_pcmci_white_noise_has_no_lagged_links(noise_results: dict[str, Any]) -> None:
    """Con ruido blanco ningun p de retardo >= 1 baja de 0,001."""
    assert noise_results["p_matrix"][:, :, 1:].min() > NOISE_P_MIN
