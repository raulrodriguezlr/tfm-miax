"""CLI del grafo: un subcomando por operacion.

Subcomandos: `causal-folds` y `correlation-folds`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

import pandas as pd

from miax.graph.fold_graph import build_causal_graphs, build_correlation_graphs, fold_starts
from miax.utils.config import ConfigError
from miax.utils.folds import WALK_FORWARD_TESTS
from miax.utils.logging import get_logger

logger = get_logger(__name__)


def _add_folds_parser(
    subparsers: argparse._SubParsersAction, name: str, description: str, jobs_help: str
) -> None:
    """Anade un subcomando que estima grafos por fold, con sus argumentos comunes."""
    parser = subparsers.add_parser(name, description=description)
    parser.add_argument(
        "--tests",
        nargs="+",
        default=list(WALK_FORWARD_TESTS),
        help=(
            "Inicios de trimestre de prueba, YYYY-MM-DD en UTC, separados por espacios o comas "
            "(por defecto 2023T1 a 2025T4)."
        ),
    )
    parser.add_argument("--jobs", type=int, default=1, help=jobs_help)
    parser.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )


def _build_parser() -> argparse.ArgumentParser:
    """Construye el parser de la CLI, con un subcomando por operacion."""
    parser = argparse.ArgumentParser(prog="python -m miax.graph")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_folds_parser(
        subparsers,
        "causal-folds",
        "Estima y guarda el grafo causal (PCMCI) de cada fold con su train.",
        "Folds en paralelo (por defecto 1).",
    )
    _add_folds_parser(
        subparsers,
        "correlation-folds",
        "Estima y guarda el grafo de correlacion a 1 min de cada fold con su train.",
        "Folds en paralelo (por defecto 1); cada proceso ocupa varios GB.",
    )
    return parser


def _log_causal_row(row: tuple) -> None:
    """Resumen en el log del grafo causal de un fold."""
    logger.info(
        "Fold %s: %d nodos, %d aristas, %d aislados, %s",
        row.fold,
        row.n_nodes,
        row.n_edges,
        row.n_isolated,
        row.path,
    )


def _log_correlation_row(row: tuple) -> None:
    """Resumen en el log del grafo de correlacion de un fold, con su placebo."""
    logger.info(
        "Fold %s: %d nodos, %d aristas (%d antes de podar), %d aislados, %s",
        row.fold,
        row.n_nodes,
        row.n_edges,
        row.n_edges_raw,
        row.n_isolated,
        row.path,
    )
    # Un placebo que no pasa es un aviso, no un fallo del fold.
    (logger.info if row.placebo_passed else logger.warning)(
        "Fold %s: placebo %.1f %% de pares significativos, %s",
        row.fold,
        100 * row.placebo_fraction,
        "pasa" if row.placebo_passed else "NO pasa",
    )


def _run_folds(
    args: argparse.Namespace,
    build: Callable[..., pd.DataFrame],
    log_row: Callable[[tuple], None],
    kind: str,
) -> int:
    """Estima los grafos con `build`: 2 si los argumentos no valen, 1 si falla algun fold."""
    tests = [part.strip() for text in args.tests for part in text.split(",") if part.strip()]
    try:
        fold_starts(tests, args.jobs)
    except (ValueError, OverflowError) as exc:
        logger.error("Argumentos no validos: %s", exc)
        return 2
    try:
        table = build(tests, jobs=args.jobs, rebuild=args.rebuild)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo la estimacion de los grafos %s: %s", kind, exc)
        return 1
    for row in table.itertuples(index=False):
        if row.error:
            logger.error("Fold %s: %s", row.fold, row.error)
        else:
            log_row(row)
    n_failed = int((table["error"] != "").sum())
    logger.info("Grafos %s: %d de %d folds bien", kind, len(table) - n_failed, len(table))
    return 1 if n_failed else 0


def _run_causal_folds(args: argparse.Namespace) -> int:
    """Subcomando `causal-folds`."""
    return _run_folds(args, build_causal_graphs, _log_causal_row, "causales")


def _run_correlation_folds(args: argparse.Namespace) -> int:
    """Subcomando `correlation-folds`."""
    return _run_folds(args, build_correlation_graphs, _log_correlation_row, "de correlacion")


# Registro de subcomandos: uno nuevo es una entrada mas (y su parser en `_build_parser`).
_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "causal-folds": _run_causal_folds,
    "correlation-folds": _run_correlation_folds,
}


def main(argv: list[str] | None = None) -> int:
    """Ejecuta la CLI y devuelve el codigo de salida: 0 bien, 1 fallo del trabajo, 2 argumentos."""
    try:
        args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as exc:  # argparse sale con 2 ante argumentos invalidos
        return int(exc.code) if isinstance(exc.code, int) else 2
    return _COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
