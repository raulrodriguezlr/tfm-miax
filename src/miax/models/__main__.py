"""CLI de los modelos: un subcomando por modelo.

Subcomandos: `martingale` y `ar`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from functools import partial

from miax.models.ar import AR, predict_ar
from miax.models.martingale import MARTINGALE, predict_martingale
from miax.models.runner import Predictor, check_run, run_walk_forward
from miax.models.task import HORIZONS
from miax.utils.config import ConfigError
from miax.utils.folds import WALK_FORWARD_TESTS
from miax.utils.logging import get_logger

logger = get_logger(__name__)


def _positive_int(text: str) -> int:
    """Entero >= 1 para argparse."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"debe ser un entero >= 1: {value}")
    return value


def _add_model_parser(
    subparsers: argparse._SubParsersAction, name: str, description: str
) -> argparse.ArgumentParser:
    """Anade el subcomando de un modelo, con los argumentos comunes, y lo devuelve."""
    parser = subparsers.add_parser(name, description=description)
    parser.add_argument(
        "--horizons",
        nargs="+",
        choices=HORIZONS,
        default=list(HORIZONS),
        help="Horizontes a predecir (por defecto los cuatro).",
    )
    parser.add_argument(
        "--tests",
        nargs="+",
        default=list(WALK_FORWARD_TESTS),
        help=(
            "Inicios de trimestre de prueba, YYYY-MM-DD en UTC, separados por espacios o comas "
            "(por defecto 2023T1 a 2025T4)."
        ),
    )
    return parser


def _build_parser() -> argparse.ArgumentParser:
    """Construye el parser de la CLI, con un subcomando por modelo."""
    parser = argparse.ArgumentParser(prog="python -m miax.models")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_model_parser(subparsers, MARTINGALE, "Predice siempre 0 y guarda las predicciones.")
    ar = _add_model_parser(subparsers, AR, "Ajusta un AR(p) por moneda y guarda las predicciones.")
    ar.add_argument(
        "--order",
        type=_positive_int,
        default=5,
        help="Retardos p del modelo (por defecto 5).",
    )
    return parser


def _run_model(
    args: argparse.Namespace, predict: Predictor, model: str, **load_kwargs: object
) -> int:
    """Corre los horizontes pedidos: 2 si los argumentos no valen, 1 si falla el trabajo."""
    horizons = list(dict.fromkeys(args.horizons))
    tests = [part.strip() for text in args.tests for part in text.split(",") if part.strip()]
    try:
        # Todo se valida antes de cargar el primer fold.
        for horizon in horizons:
            check_run(model, horizon, tests=tests)
    except (ValueError, OverflowError) as exc:
        logger.error("Argumentos no validos: %s", exc)
        return 2
    for horizon in horizons:
        try:
            run_walk_forward(predict, model=model, horizon=horizon, tests=tests, **load_kwargs)
        except (ValueError, RuntimeError, OSError, MemoryError, ConfigError) as exc:
            error = str(exc) or type(exc).__name__  # MemoryError suele venir sin texto
            logger.error("Fallo el modelo %s a %s: %s", model, horizon, error)
            return 1
    logger.info("Modelo %s: horizontes %s bien", model, ", ".join(horizons))
    return 0


def _run_martingale(args: argparse.Namespace) -> int:
    """Subcomando `martingale`."""
    # No usa las entradas: se carga una sola feature para gastar menos memoria.
    return _run_model(args, predict_martingale, MARTINGALE, features=("residual",))


def _run_ar(args: argparse.Namespace) -> int:
    """Subcomando `ar`."""
    # Solo usa el residuo: las demas features no se cargan.
    predict = partial(predict_ar, order=args.order)
    return _run_model(args, predict, AR, features=("residual",))


# Registro de subcomandos: uno nuevo es una entrada mas (y su parser en `_build_parser`).
_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    MARTINGALE: _run_martingale,
    AR: _run_ar,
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
