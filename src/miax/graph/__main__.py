"""CLI del grafo: un subcomando por operacion.

Subcomandos: `causal-folds`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from miax.graph.fold_graph import build_causal_graphs, fold_starts
from miax.utils.config import ConfigError
from miax.utils.folds import WALK_FORWARD_TESTS
from miax.utils.logging import get_logger

logger = get_logger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    """Construye el parser de la CLI, con un subcomando por operacion."""
    parser = argparse.ArgumentParser(prog="python -m miax.graph")
    subparsers = parser.add_subparsers(dest="command", required=True)
    causal = subparsers.add_parser(
        "causal-folds",
        description="Estima y guarda el grafo causal (PCMCI) de cada fold con su train.",
    )
    causal.add_argument(
        "--tests",
        nargs="+",
        default=list(WALK_FORWARD_TESTS),
        help=(
            "Inicios de trimestre de prueba, YYYY-MM-DD en UTC, separados por espacios o comas "
            "(por defecto 2023T1 a 2025T4)."
        ),
    )
    causal.add_argument("--jobs", type=int, default=1, help="Folds en paralelo (por defecto 1).")
    causal.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )
    return parser


def _run_causal_folds(args: argparse.Namespace) -> int:
    """Subcomando `causal-folds`: 2 si los argumentos no valen, 1 si falla algun fold."""
    tests = [part.strip() for text in args.tests for part in text.split(",") if part.strip()]
    try:
        fold_starts(tests, args.jobs)
    except (ValueError, OverflowError) as exc:
        logger.error("Argumentos no validos: %s", exc)
        return 2
    try:
        table = build_causal_graphs(tests, jobs=args.jobs, rebuild=args.rebuild)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo la estimacion de los grafos causales: %s", exc)
        return 1
    for row in table.itertuples(index=False):
        if row.error:
            logger.error("Fold %s: %s", row.fold, row.error)
        else:
            logger.info(
                "Fold %s: %d nodos, %d aristas, %d aislados, %s",
                row.fold,
                row.n_nodes,
                row.n_edges,
                row.n_isolated,
                row.path,
            )
    n_failed = int((table["error"] != "").sum())
    logger.info("Grafos causales: %d de %d folds bien", len(table) - n_failed, len(table))
    return 1 if n_failed else 0


# Registro de subcomandos: uno nuevo es una entrada mas (y su parser en `_build_parser`).
_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "causal-folds": _run_causal_folds,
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
