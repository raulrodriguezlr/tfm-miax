"""Utilidades para repartir trabajo entre procesos."""

from __future__ import annotations

import os
from collections.abc import Callable, Hashable, Iterator
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from typing import Any

BLAS_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@contextmanager
def limited_blas_threads(threads: int) -> Iterator[None]:
    """Fija los hilos BLAS que heredan los procesos hijos y restaura el entorno al salir."""
    previous = {name: os.environ.get(name) for name in BLAS_VARIABLES}
    os.environ.update(dict.fromkeys(BLAS_VARIABLES, str(threads)))
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def run_bounded[K: Hashable, R](
    func: Callable[..., R],
    tasks: Iterator[tuple[K, tuple[Any, ...]]],
    jobs: int,
    *,
    executor: Callable[..., Executor] = ProcessPoolExecutor,
) -> dict[K, R]:
    """`func(*args)` de cada tarea `(clave, args)`, con no mas de `jobs` en vuelo.

    Con `jobs == 1` corre en el propio proceso; el resultado conserva el orden de las tareas.
    """
    if jobs < 1:
        raise ValueError(f"jobs debe ser >= 1: {jobs}")
    if jobs == 1:
        return {key: func(*args) for key, args in tasks}
    futures: dict[K, Future] = {}
    running: set[Future] = set()
    with limited_blas_threads(max(1, (os.cpu_count() or 1) // jobs)):
        pool = executor(max_workers=jobs)
        try:
            while True:
                # Se espera antes de pedir la tarea: prepararla ya ocupa memoria.
                if len(running) >= jobs:
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    for finished in done:
                        finished.result()  # un fallo inesperado para aqui, sin preparar mas
                task = next(tasks, None)
                if task is None:
                    break
                key, args = task
                futures[key] = pool.submit(func, *args)
                running.add(futures[key])
            return {key: future.result() for key, future in futures.items()}
        finally:
            # Ante un fallo no esperado no se empiezan las tareas en cola.
            pool.shutdown(cancel_futures=True)
