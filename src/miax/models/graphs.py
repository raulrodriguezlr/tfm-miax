"""El grafo que recibe el modelo de cada fold (MIAX-137), comprobado contra su dataset."""

from __future__ import annotations

from pathlib import Path

from miax.graph import (
    GRAPH_DIR,
    INTERVAL_BY_METHOD,
    FoldGraph,
    graph_path,
    load_fold_graph,
)
from miax.models.dataset import FoldDataset
from miax.models.task import GRAPH_FOR_HORIZON

# Subcomando de `python -m miax.graph` que genera los grafos de cada metodo, con este factor.
_COMMAND_BY_METHOD = {"lead_lag": "correlation-folds", "pcmci": "causal-folds"}
_COMMAND_FACTOR = "mean"


def check_graph_matches(
    graph: FoldGraph,
    dataset: FoldDataset,
    *,
    method: str | None = None,
    interval: str | None = None,
    factor: str | None = None,
) -> None:
    """`ValueError` con todo lo que no case entre el grafo y el dataset (y lo pedido, si se da)."""
    problems: list[str] = []
    # Sin fuga: un grafo de otro trimestre podria estar estimado con datos de este test.
    if graph.test_start != dataset.test_start:
        problems.append(f"test_start {graph.test_start}, el del dataset es {dataset.test_start}")
    # Sin fuga: exactamente el train del fold; una ventana mas larga miraria fuera de el.
    if graph.estimation_start != dataset.train_start:
        problems.append(
            f"estimation_start {graph.estimation_start}, debe ser train_start {dataset.train_start}"
        )
    # Sin fuga: la estimacion acaba en test_start (exclusivo), ni muestra completa ni una parte.
    if graph.estimation_end != dataset.test_start:
        problems.append(
            f"estimation_end {graph.estimation_end}, debe ser test_start {dataset.test_start}"
        )
    if graph.symbols != dataset.symbols:
        missing = [s for s in dataset.symbols if s not in graph.symbols]
        extra = [s for s in graph.symbols if s not in dataset.symbols]
        if missing or extra:
            problems.append(f"monedas distintas: faltan {missing}, sobran {extra}")
        else:
            problems.append("monedas iguales pero en otro orden")
    for name, wanted in (("method", method), ("interval", interval), ("factor", factor)):
        if wanted is not None and getattr(graph, name) != wanted:
            problems.append(f"{name} {getattr(graph, name)!r}, se pedia {wanted!r}")
    if problems:
        raise ValueError(f"el grafo no es el del fold {dataset.fold}:\n- " + "\n- ".join(problems))


def load_dataset_graph(
    dataset: FoldDataset,
    *,
    method: str | None = None,
    factor: str = "mean",
    cache_dir: str | Path = GRAPH_DIR,
) -> FoldGraph:
    """Carga el grafo del fold de `dataset`; sin `method`, el que toca a su horizonte (D-78)."""
    method = GRAPH_FOR_HORIZON[dataset.horizon][0] if method is None else method
    if method not in INTERVAL_BY_METHOD:
        raise ValueError(f"method debe ser uno de {tuple(INTERVAL_BY_METHOD)}: {method!r}")
    interval = INTERVAL_BY_METHOD[method]
    # Sin fuga: la ruta lleva el `test_start` del dataset y el contenido se comprueba despues.
    path = graph_path(
        dataset.test_start, method=method, interval=interval, factor=factor, cache_dir=cache_dir
    )
    if not path.is_file():
        command = (
            f"`python -m miax.graph {_COMMAND_BY_METHOD[method]} "
            f"--tests {dataset.test_start:%Y-%m-%d}`"
        )
        hint = (
            f"generalo con {command}"
            if factor == _COMMAND_FACTOR
            else f"ningun comando genera el factor {factor!r}; {command} usa {_COMMAND_FACTOR!r}"
        )
        raise FileNotFoundError(f"no existe el grafo {path}: {hint}")
    graph = load_fold_graph(path)
    check_graph_matches(graph, dataset, method=method, interval=interval, factor=factor)
    return graph
