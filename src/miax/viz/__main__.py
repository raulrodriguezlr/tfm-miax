"""CLI de las figuras y tablas: `raw-correlation`, `graph-3d`, `causal-graph` y otras."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from miax.eval.beta_study import fold_windows
from miax.ingest.klines import interval_ms
from miax.utils import get_logger
from miax.utils.config import ConfigError
from miax.viz.causal_graph import REQUIRED_COLUMNS, build_causal_graph_report
from miax.viz.correlation_before_after import build_correlation_before_after_report
from miax.viz.factor_comparison import build_factor_comparison_report
from miax.viz.graph3d import VISOR_OUT_DIR, build_graph3d
from miax.viz.graph_evolution import build_graph_evolution_report
from miax.viz.lead_lag_graph import DEFAULT_TOP_K, build_lead_lag_graph_report
from miax.viz.raw_correlation import FIGURES_DIR, build_raw_correlation_report

logger = get_logger(__name__)

DEFAULT_INTERVAL = "1m"
DEFAULT_PERIOD = "2025-01-01"


def _build_parser() -> argparse.ArgumentParser:
    """Construye el parser de la CLI, con un subcomando por figura."""
    parser = argparse.ArgumentParser(prog="python -m miax.viz")
    subparsers = parser.add_subparsers(dest="command", required=True)
    raw = subparsers.add_parser(
        "raw-correlation",
        description="Figura y tablas de la correlacion cruda de un periodo del universo.",
    )
    raw.add_argument(
        "--period",
        default=DEFAULT_PERIOD,
        help="Inicio del periodo, YYYY-MM-DD en UTC (por defecto 2025-01-01).",
    )
    raw.add_argument(
        "--interval", default=DEFAULT_INTERVAL, help="Intervalo de las velas (por defecto 1m)."
    )
    raw.add_argument("--rebuild", action="store_true", help="Reconstruye el panel de la cache.")
    comparison = subparsers.add_parser(
        "factor-comparison",
        description="Tabla comparativa de los factores BTC, media y PCA antes de 2026.",
    )
    comparison.add_argument(
        "--train-months",
        type=int,
        default=2,
        help="Meses de cada periodo para ajustar el factor (por defecto 2).",
    )
    comparison.add_argument(
        "--min-symbols",
        type=int,
        default=30,
        help="Monedas minimas con datos para que un periodo entre en la tabla (por defecto 30).",
    )
    comparison.add_argument(
        "--interval", default=DEFAULT_INTERVAL, help="Intervalo de las velas (por defecto 1m)."
    )
    before_after = subparsers.add_parser(
        "correlation-before-after",
        description="Figura de la correlacion antes y despues de residualizar en un trimestre.",
    )
    before_after.add_argument(
        "--period",
        default=DEFAULT_PERIOD,
        help="Inicio del periodo, YYYY-MM-DD en UTC (por defecto 2025-01-01).",
    )
    before_after.add_argument(
        "--interval", default=DEFAULT_INTERVAL, help="Intervalo de las velas (por defecto 1m)."
    )
    before_after.add_argument(
        "--train-months",
        type=int,
        default=2,
        help="Meses de cada periodo para ajustar el factor (por defecto 2).",
    )
    before_after.add_argument(
        "--min-symbols",
        type=int,
        default=30,
        help="Monedas minimas con datos para pintar un trimestre en (f) (por defecto 30).",
    )
    before_after.add_argument(
        "--rebuild", action="store_true", help="Reconstruye el panel de la cache."
    )
    graph = subparsers.add_parser(
        "graph-3d",
        description="HTML interactivo con el grafo de lead-lag 3D de un trimestre de test.",
    )
    graph.add_argument(
        "--test",
        default=DEFAULT_PERIOD,
        help="Inicio del trimestre de test, YYYY-MM-DD en UTC (por defecto 2025-01-01).",
    )
    graph.add_argument(
        "--out-dir",
        default=VISOR_OUT_DIR,
        help=f"Carpeta de salida (por defecto {VISOR_OUT_DIR}).",
    )
    graph.add_argument("--rebuild", action="store_true", help="Reconstruye el panel de la cache.")
    lead_lag = subparsers.add_parser(
        "lead-lag-graph",
        description="Figura de memoria del grafo de lead-lag de un trimestre de test.",
    )
    lead_lag.add_argument(
        "--test",
        default=DEFAULT_PERIOD,
        help="Inicio del trimestre de test, YYYY-MM-DD en UTC (por defecto 2025-01-01).",
    )
    lead_lag.add_argument(
        "--nodes-table",
        default=None,
        help="network_nodes.csv de `python -m miax.eval network-metrics`; sin el, se calcula.",
    )
    lead_lag.add_argument(
        "--rebuild", action="store_true", help="Reconstruye el panel de la cache."
    )
    causal = subparsers.add_parser(
        "causal-graph",
        description="Figura de memoria del grafo de correlacion cruzada frente al de PCMCI.",
    )
    causal.add_argument(
        "--test",
        default=DEFAULT_PERIOD,
        help="Inicio del trimestre de test, YYYY-MM-DD en UTC (por defecto 2025-01-01).",
    )
    causal.add_argument(
        "--pairs-table",
        default=None,
        help="pcmci_vs_corr_pairs.csv de `python -m miax.eval pcmci-vs-corr`; sin el, se calcula.",
    )
    causal.add_argument("--rebuild", action="store_true", help="Reconstruye el panel de la cache.")
    causal.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Folds en paralelo, un proceso por fold (por defecto 1).",
    )
    evolution = subparsers.add_parser(
        "graph-evolution",
        description="Figura de memoria de la evolucion temporal del grafo (grafos por ventana).",
    )
    evolution.add_argument(
        "--out-dir",
        default=FIGURES_DIR,
        help=f"Carpeta de salida (por defecto {FIGURES_DIR}).",
    )
    return parser


def _run_raw_correlation(args: argparse.Namespace) -> int:
    """Subcomando `raw-correlation`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        period = pd.Timestamp(args.period, tz="UTC")
    except ValueError:
        logger.error("Periodo no valido: %r; se espera YYYY-MM-DD", args.period)
        return 2
    if interval_ms(args.interval) is None or args.interval != DEFAULT_INTERVAL:
        logger.error(
            "Intervalo no valido: %r; el panel solo admite %s", args.interval, DEFAULT_INTERVAL
        )
        return 2
    try:
        paths = build_raw_correlation_report(period, interval=args.interval, rebuild=args.rebuild)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el informe de correlacion cruda: %s", exc)
        return 1
    logger.info("Figura: %s", paths.png)
    return 0


def _run_factor_comparison(args: argparse.Namespace) -> int:
    """Subcomando `factor-comparison`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    if args.train_months < 1 or args.min_symbols < 2:
        logger.error("--train-months debe ser >= 1 y --min-symbols >= 2")
        return 2
    if interval_ms(args.interval) is None or args.interval != DEFAULT_INTERVAL:
        logger.error(
            "Intervalo no valido: %r; el panel solo admite %s", args.interval, DEFAULT_INTERVAL
        )
        return 2
    try:
        paths = build_factor_comparison_report(
            interval=args.interval, train_months=args.train_months, min_symbols=args.min_symbols
        )
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo la comparativa de factores: %s", exc)
        return 1
    logger.info("Tablas: %s y %s", paths.by_period_csv, paths.summary_csv)
    return 0


def _run_correlation_before_after(args: argparse.Namespace) -> int:
    """Subcomando `correlation-before-after`: 2 si los argumentos no valen, 1 si falla."""
    try:
        period = pd.Timestamp(args.period, tz="UTC")
    except ValueError:
        logger.error("Periodo no valido: %r; se espera YYYY-MM-DD", args.period)
        return 2
    if args.train_months < 1 or args.min_symbols < 2:
        logger.error("--train-months debe ser >= 1 y --min-symbols >= 2")
        return 2
    if args.interval != DEFAULT_INTERVAL:
        logger.error(
            "Intervalo no valido: %r; el panel solo admite %s", args.interval, DEFAULT_INTERVAL
        )
        return 2
    try:
        paths = build_correlation_before_after_report(
            period,
            interval=args.interval,
            train_months=args.train_months,
            min_symbols=args.min_symbols,
            rebuild=args.rebuild,
        )
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo la figura de correlacion antes y despues: %s", exc)
        return 1
    logger.info("Figura: %s", paths.png)
    return 0


def _run_graph_3d(args: argparse.Namespace) -> int:
    """Subcomando `graph-3d`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        test_start = pd.Timestamp(args.test, tz="UTC")
        fold_windows(test_start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    try:
        path = build_graph3d(test_start, out_dir=args.out_dir, rebuild=args.rebuild)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el visor 3D del grafo: %s", exc)
        return 1
    logger.info("Visor: %s", path)
    return 0


def _run_lead_lag_graph(args: argparse.Namespace) -> int:
    """Subcomando `lead-lag-graph`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        test_start = pd.Timestamp(args.test, tz="UTC")
        fold_windows(test_start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    nodes = None
    if args.nodes_table is not None:
        path = Path(args.nodes_table)
        if not path.is_file():
            logger.error("No existe la tabla de nodos: %s", path)
            return 2
        try:
            nodes = pd.read_csv(path)
        except (ValueError, OSError) as exc:
            logger.error("No se puede leer la tabla de nodos %s: %s", path, exc)
            return 2
        missing = [c for c in ("fold", "symbol", "rank_out") if c not in nodes.columns]
        if missing:
            logger.error("Faltan columnas %s en la tabla de nodos %s", missing, path)
            return 2
    try:
        paths = build_lead_lag_graph_report(
            test_start, nodes=nodes, top_k=DEFAULT_TOP_K, rebuild=args.rebuild
        )
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo la figura del grafo de lead-lag: %s", exc)
        return 1
    logger.info("Figura: %s; tabla: %s", paths.png, paths.csv)
    return 0


def _run_causal_graph(args: argparse.Namespace) -> int:
    """Subcomando `causal-graph`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        test_start = pd.Timestamp(args.test, tz="UTC")
        fold_windows(test_start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if args.jobs < 1:
        logger.error("Hace falta --jobs >= 1")
        return 2
    pairs = None
    if args.pairs_table is not None:
        path = Path(args.pairs_table)
        if not path.is_file():
            logger.error("No existe la tabla de pares: %s", path)
            return 2
        try:
            pairs = pd.read_csv(path)
        except (ValueError, OSError) as exc:
            logger.error("No se puede leer la tabla de pares %s: %s", path, exc)
            return 2
        missing = [c for c in REQUIRED_COLUMNS if c not in pairs.columns]
        if missing:
            logger.error("Faltan columnas %s en la tabla de pares %s", missing, path)
            return 2
    try:
        paths = build_causal_graph_report(
            test_start, pairs=pairs, rebuild=args.rebuild, jobs=args.jobs
        )
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo la figura del grafo causal: %s", exc)
        return 1
    logger.info("Figura: %s", paths.png)
    return 0


def _run_graph_evolution(args: argparse.Namespace) -> int:
    """Subcomando `graph-evolution`: 1 si falla el trabajo (por ejemplo, faltan grafos)."""
    try:
        paths = build_graph_evolution_report(out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo la figura de la evolucion del grafo: %s", exc)
        return 1
    logger.info("Figura: %s", paths.png)
    return 0


# Registro de subcomandos: uno nuevo es una entrada mas (y su parser en `_build_parser`).
_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "raw-correlation": _run_raw_correlation,
    "factor-comparison": _run_factor_comparison,
    "correlation-before-after": _run_correlation_before_after,
    "graph-3d": _run_graph_3d,
    "lead-lag-graph": _run_lead_lag_graph,
    "causal-graph": _run_causal_graph,
    "graph-evolution": _run_graph_evolution,
}


def main(argv: list[str] | None = None) -> int:
    """Ejecuta la CLI y devuelve el codigo de salida: 0 bien, 1 fallo del trabajo, 2 argumentos."""
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    return _COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
