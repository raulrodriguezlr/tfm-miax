"""Comprueba el entorno GNN (torch, PyG, PyG Temporal) con las versiones fijadas."""

from __future__ import annotations

import importlib
import re
from importlib.metadata import version
from pathlib import Path

import pytest
import torch

from miax.utils.seeds import set_global_seed

REQUIREMENTS_PATH = Path(__file__).resolve().parents[2] / "requirements.txt"

# Nombre de distribucion en requirements.txt y modulo que se importa.
GNN_PACKAGES: dict[str, str] = {
    "torch": "torch",
    "torch-geometric": "torch_geometric",
    "torch-scatter": "torch_scatter",
    "torch-sparse": "torch_sparse",
    "torch-geometric-temporal": "torch_geometric_temporal",
}

NUM_NODES = 24
IN_FEATURES = 4
OUT_FEATURES = 8
SEED = 42


def pinned_versions(path: Path = REQUIREMENTS_PATH) -> dict[str, set[str]]:
    """Lee las versiones fijadas por paquete, sin sufijo local ni marcadores."""
    pins: dict[str, set[str]] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split(" #", 1)[0].strip()
        match = re.fullmatch(
            r"([A-Za-z0-9._-]+)==([0-9][0-9A-Za-z.]*)(?:\+[^\s;]+)?\s*(?:;.*)?", line
        )
        if match:
            pins.setdefault(match.group(1).lower(), set()).add(match.group(2))
    return pins


def small_graph() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Grafo de 24 nodos en anillo con pesos, con semilla fija."""
    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(NUM_NODES, IN_FEATURES, generator=generator)
    src = torch.arange(NUM_NODES)
    dst = (src + 1) % NUM_NODES
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
    edge_weight = torch.rand(edge_index.shape[1], generator=generator) + 0.1
    return x, edge_index, edge_weight


def run_gconvgru() -> tuple[torch.Tensor, torch.Tensor]:
    """Forward y backward de GConvGRU con semilla fija. Devuelve salida y gradiente."""
    from torch_geometric_temporal.nn.recurrent import GConvGRU

    set_global_seed(SEED)
    x, edge_index, edge_weight = small_graph()
    model = GConvGRU(IN_FEATURES, OUT_FEATURES, 2)
    out = model(x, edge_index, edge_weight)
    out.sum().backward()
    grad = next(p.grad for p in model.parameters() if p.grad is not None)
    return out.detach(), grad.clone()


def run_a3tgcn() -> tuple[torch.Tensor, torch.Tensor]:
    """Forward y backward de A3TGCN con semilla fija. Devuelve salida y gradiente."""
    from torch_geometric_temporal.nn.recurrent import A3TGCN

    set_global_seed(SEED)
    periods = 3
    x, edge_index, edge_weight = small_graph()
    x_seq = x.unsqueeze(-1).repeat(1, 1, periods)  # (nodos, features, periodos)
    # A3TGCN crea la atencion en cuda si hay GPU: se fuerza cpu.
    model = A3TGCN(IN_FEATURES, OUT_FEATURES, periods).to("cpu")
    out = model(x_seq, edge_index, edge_weight)
    out.sum().backward()
    grad = next(p.grad for p in model.parameters() if p.grad is not None)
    return out.detach(), grad.clone()


def test_pinned_versions_parser_ignores_local_suffix(tmp_path: Path) -> None:
    """El lector de pines descarta el sufijo +cu126 y los marcadores de entorno."""
    req = tmp_path / "req.txt"
    req.write_text(
        '# comentario\ntorch==2.12.1+cu126; sys_platform == "win32"\n'
        'torch==2.12.1; sys_platform == "darwin"\n',
        encoding="utf-8",
    )

    assert pinned_versions(req) == {"torch": {"2.12.1"}}


@pytest.mark.parametrize("dist", list(GNN_PACKAGES))
def test_installed_version_matches_requirements(dist: str) -> None:
    """La version instalada coincide con la fijada en requirements.txt (sin sufijo local)."""
    pins = pinned_versions()
    assert dist in pins, f"{dist} no esta fijado en requirements.txt"
    assert len(pins[dist]) == 1, f"{dist} tiene versiones base distintas: {pins[dist]}"

    installed = version(dist).split("+", 1)[0]

    assert installed == next(iter(pins[dist]))


@pytest.mark.parametrize("module", list(GNN_PACKAGES.values()))
def test_gnn_modules_import(module: str) -> None:
    """Cada modulo del entorno GNN se puede importar."""
    importlib.import_module(module)


def test_gconvgru_forward_backward_cpu() -> None:
    """GConvGRU da salida con forma (24, 8), finita, y gradientes finitos."""
    out, grad = run_gconvgru()

    assert out.shape == (NUM_NODES, OUT_FEATURES)
    assert torch.isfinite(out).all()
    assert torch.isfinite(grad).all()


def test_a3tgcn_forward_backward_cpu() -> None:
    """A3TGCN da salida con forma (24, 8), finita, y gradientes finitos."""
    out, grad = run_a3tgcn()

    assert out.shape == (NUM_NODES, OUT_FEATURES)
    assert torch.isfinite(out).all()
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("runner", [run_gconvgru, run_a3tgcn])
def test_set_global_seed_makes_models_reproducible(runner) -> None:  # noqa: ANN001
    """Con set_global_seed igual, dos ejecuciones del modelo dan la misma salida y gradiente."""
    out_a, grad_a = runner()
    out_b, grad_b = runner()

    assert torch.equal(out_a, out_b)
    assert torch.equal(grad_a, grad_b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sin GPU CUDA")
def test_gconvgru_forward_backward_cuda() -> None:
    """GConvGRU hace forward y backward en GPU con salida finita."""
    from torch_geometric_temporal.nn.recurrent import GConvGRU

    set_global_seed(SEED)
    x, edge_index, edge_weight = (t.cuda() for t in small_graph())
    model = GConvGRU(IN_FEATURES, OUT_FEATURES, 2).cuda()
    out = model(x, edge_index, edge_weight)
    out.sum().backward()

    assert out.shape == (NUM_NODES, OUT_FEATURES)
    assert torch.isfinite(out).all()
