"""CLI de la evaluacion: un subcomando por estudio.

Subcomandos: `beta-study`, `idio-signal`, `loo-factor`, `market-lag`, `factor-sensitivity`,
`prune-study`, `epps-control`, `raw-graph`, `raw-vs-residual`, `network-metrics`,
`pcmci-vs-corr`, `indirect-edges`, `pcmci-timing`, `liquidity-control`, `coin-influence`,
`embargo-study`, `scaling-study`, `graph-windows`, `stability-similarity`,
`stability-persistence`, `stability-regimes`, `stability-categories`, `stress-graphs`,
`stress-contrast`, `quarter-graphs` y `stability-metric`.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable

import pandas as pd

from miax.eval.beta_study import (
    FACTOR_MAKERS,
    TABLES_DIR,
    compare_schemes,
    fold_windows,
    write_tables,
)
from miax.eval.category_study import (
    DEFAULT_FIRST_START,
    DEFAULT_N_SERIES,
    MAX_FALSE_PCT,
    study_categories,
    study_coverage,
    write_category_tables,
    write_coverage_table,
)
from miax.eval.coin_influence import (
    study_coin_influence,
    study_monthly_influence,
    write_coin_influence_tables,
    write_monthly_influence_table,
)
from miax.eval.embargo_study import (
    DEFAULT_HORIZONS as EMBARGO_HORIZONS,
)
from miax.eval.embargo_study import (
    embargo_verdict,
    study_embargo,
    write_embargo_tables,
)
from miax.eval.epps_control import study_epps, write_epps_tables
from miax.eval.factor_sensitivity import (
    SENSITIVITY_MAKERS,
    study_factor_sensitivity,
    write_factor_sensitivity_tables,
)
from miax.eval.graph_windows import (
    DEFAULT_STEP_MONTHS,
    DEFAULT_WINDOW_MONTHS,
    FIRST_END,
    LAST_END,
    WINDOW_METHODS,
    build_window_graphs,
    window_ends,
    write_window_table,
)
from miax.eval.idiosyncratic_signal import study_signal, write_signal_tables
from miax.eval.indirect_edges import study_indirect_edges, write_indirect_edges_tables
from miax.eval.liquidity_control import study_liquidity, write_liquidity_tables
from miax.eval.loo_factor import DEFAULT_TESTS, compare_loo, write_loo_tables
from miax.eval.market_lag import compare_market_lag, write_market_lag_tables
from miax.eval.network_study import study_network, write_network_tables
from miax.eval.pcmci_timing import (
    HORIZON_CONFIGS,
    study_pcmci_timing,
    write_pcmci_timing_tables,
)
from miax.eval.pcmci_vs_corr import study_pcmci_vs_corr, write_pcmci_vs_corr_tables
from miax.eval.prune_study import (
    CALIBRATION_TESTS,
    DEFAULT_MAX_DENSITY,
    DEFAULT_MAX_IN_DEGREES,
    DEFAULT_MIN_IN_COVERAGE,
    METHODS,
    WINDOWS,
    choose_pruning,
    study_pruning,
    summarize_pruning,
    write_pruning_tables,
)
from miax.eval.raw_graph import study_raw_graph, write_raw_graph_tables
from miax.eval.raw_vs_residual import study_raw_vs_residual, write_raw_vs_residual_tables
from miax.eval.scaling_study import (
    REFERENCE_WINDOW,
    SELECTION_LIMIT,
    min_periods_for,
    scaling_verdict,
    study_scaling,
    write_scaling_tables,
)
from miax.eval.scaling_study import (
    WINDOWS as SCALING_WINDOWS,
)
from miax.eval.split_graphs import DEFAULT_JOBS
from miax.eval.stability_metric import (
    DEFAULT_N_REPS as METRIC_N_REPS,
)
from miax.eval.stability_metric import (
    DEFAULT_N_SPLITS as METRIC_N_SPLITS,
)
from miax.eval.stability_metric import (
    MIN_COVERAGE as METRIC_MIN_COVERAGE,
)
from miax.eval.stability_metric import (
    build_quarter_graphs,
    study_metric,
    write_metric_tables,
)
from miax.eval.stability_study import (
    calibrate_breaks,
    calibration_passes,
    planted_power,
    regime_edge_counts,
    study_persistence,
    study_regimes,
    study_similarity,
    write_calibration_table,
    write_persistence_tables,
    write_power_table,
    write_regime_tables,
    write_similarity_tables,
)
from miax.eval.stress_study import (
    DEFAULT_N_SPLITS,
    build_stress_graphs,
    study_stress,
    write_stress_tables,
)
from miax.features.resample import bar_factor
from miax.graph.stability import SIDES
from miax.utils import get_logger
from miax.utils.config import ConfigError

logger = get_logger(__name__)

DEFAULT_WINDOWS = (30, 90)
DEFAULT_HORIZONS = ("1m", "5m", "15m")
# Separaciones en meses que se enseñan en el log de `stability-similarity`.
STABILITY_LOG_GAPS = (1, 3, 6, 12, 24)


def _max_in_degree(text: str) -> int | None:
    """Entero de `--max-in-degrees`, o `None` si es la palabra `none`."""
    return None if text == "none" else int(text)


def _build_parser() -> argparse.ArgumentParser:
    """Construye el parser de la CLI, con un subcomando por estudio."""
    parser = argparse.ArgumentParser(prog="python -m miax.eval")
    subparsers = parser.add_subparsers(dest="command", required=True)
    study = subparsers.add_parser(
        "beta-study",
        description="Betas moviles frente a betas por fold, y betas a 1 min frente a 5 y 15 min.",
    )
    study.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help=(
            "Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4). "
            "La regla de decision exige min_wins=9 folds ganados, valor absoluto que no se "
            "reescala: con menos de 12 folds (con 4 nunca pasa) es mas conservadora."
        ),
    )
    study.add_argument(
        "--windows",
        nargs="+",
        type=int,
        default=list(DEFAULT_WINDOWS),
        help="Ventanas de la beta movil, en dias (por defecto 30 90).",
    )
    study.add_argument(
        "--horizons",
        nargs="+",
        default=list(DEFAULT_HORIZONS),
        help=(
            "Horizontes de ajuste de la beta (por defecto 1m 5m 15m); 1m equivale al esquema "
            "fold, que ya es la referencia."
        ),
    )
    study.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )
    signal = subparsers.add_parser(
        "idio-signal",
        description="Contraste de senal idiosincratica: queda algo que modelar tras el factor.",
    )
    signal.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    signal.add_argument(
        "--horizons",
        nargs="+",
        default=list(DEFAULT_HORIZONS),
        help="Horizontes de los retornos (por defecto 1m 5m 15m); solo 1m decide.",
    )
    signal.add_argument("--max-lag", type=int, default=5, help="Retardos 1..L en barras.")
    signal.add_argument("--n-shifts", type=int, default=99, help="Desplazamientos del nulo.")
    signal.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )
    loo = subparsers.add_parser(
        "loo-factor",
        description="Factor media y PCA sin la propia moneda (leave-one-out) frente a D-35 y D-36.",
    )
    loo.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    loo.add_argument("--rebuild", action="store_true", help="Reconstruye los paneles de la cache.")
    sens = subparsers.add_parser(
        "factor-sensitivity",
        description="Sensibilidad del grafo de lead-lag al factor con el que se residualiza.",
    )
    sens.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    sens.add_argument(
        "--reference", default="mean", help="Factor de referencia (por defecto mean)."
    )
    sens.add_argument("--rebuild", action="store_true", help="Reconstruye los paneles de la cache.")
    prune = subparsers.add_parser(
        "prune-study",
        description="Calibra la poda del grafo (suelo de peso y maximo de entrantes) sin D-37.",
    )
    prune.add_argument(
        "--tests",
        nargs="+",
        default=list(CALIBRATION_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2022T1 a 2022T4).",
    )
    prune.add_argument(
        "--prefix",
        default="calibration",
        help=(
            "Prefijo de las tablas de salida; fuera de lead_lag sobre test se le anade "
            "_<window>_<method>."
        ),
    )
    prune.add_argument(
        "--method",
        default="lead_lag",
        choices=list(METHODS),
        help="Metodo del grafo (por defecto lead_lag); pcmci exige --window train.",
    )
    prune.add_argument(
        "--window",
        default="test",
        choices=list(WINDOWS),
        help="Periodo con el que se estima el grafo (por defecto test).",
    )
    prune.add_argument(
        "--n-shifts",
        type=int,
        default=199,
        help="Desplazamientos circulares del p-valor de lead_lag (por defecto 199).",
    )
    prune.add_argument(
        "--floors",
        nargs="+",
        type=float,
        help="Suelos de peso >= 0 (por defecto, la rejilla de la ventana).",
    )
    prune.add_argument(
        "--max-in-degrees",
        nargs="+",
        type=_max_in_degree,
        help="Maximos de entrantes >= 1, o none para sin maximo (por defecto 3 5 8 none).",
    )
    prune.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Folds en paralelo, un proceso por fold (por defecto 1).",
    )
    prune.add_argument(
        "--max-density",
        type=float,
        default=DEFAULT_MAX_DENSITY,
        help="Densidad maxima de la regla de eleccion.",
    )
    prune.add_argument(
        "--min-in-coverage",
        type=float,
        default=DEFAULT_MIN_IN_COVERAGE,
        help="Cobertura minima de nodos con algun entrante en la regla de eleccion.",
    )
    prune.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )
    lag = subparsers.add_parser(
        "market-lag",
        description="Residuo con y sin el retraso respecto al mercado, y si sigue la senal.",
    )
    lag.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    lag.add_argument("--lags", type=int, default=5, help="Retardos 1..L en minutos.")
    lag.add_argument(
        "--skip-signal", action="store_true", help="Solo el diagnostico, sin el contraste de senal."
    )
    lag.add_argument("--rebuild", action="store_true", help="Reconstruye los paneles de la cache.")
    epps = subparsers.add_parser(
        "epps-control",
        description="Aristas de 1 min compatibles con efecto Epps (precio rancio del seguidor).",
    )
    epps.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    epps.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    epps.add_argument("--rebuild", action="store_true", help="Reconstruye los paneles de la cache.")
    raw = subparsers.add_parser(
        "raw-graph",
        description="Grafo de lead-lag con retornos crudos (sin residualizar) y cuanto lidera BTC.",
    )
    raw.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    raw.add_argument("--anchor", default="BTCUSDT", help="Moneda ancla (por defecto BTCUSDT).")
    raw.add_argument(
        "--engine",
        default="fft",
        choices=["direct", "fft"],
        help="Motor del nulo (por defecto fft; da el mismo nulo que direct).",
    )
    raw.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    raw.add_argument("--rebuild", action="store_true", help="Reconstruye los paneles de la cache.")
    rvr = subparsers.add_parser(
        "raw-vs-residual",
        description="Grafo de lead-lag crudo frente al residualizado: que elimina el factor.",
    )
    rvr.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    rvr.add_argument(
        "--factor", default="mean", help="Factor que residualiza (por defecto mean, D-54)."
    )
    rvr.add_argument("--anchor", default="BTCUSDT", help="Moneda ancla (por defecto BTCUSDT).")
    rvr.add_argument(
        "--engine",
        default="direct",
        choices=["direct", "fft"],
        help="Motor del nulo (por defecto direct, el mas rapido medido con 39 monedas).",
    )
    rvr.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    rvr.add_argument("--rebuild", action="store_true", help="Reconstruye los paneles de la cache.")
    net = subparsers.add_parser(
        "network-metrics",
        description="Grado, fuerza, influencia y reciprocidad del grafo de lead-lag por fold.",
    )
    net.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    net.add_argument(
        "--top-k", type=int, default=5, help="Tamano del top de lideres por fold (por defecto 5)."
    )
    net.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    net.add_argument("--rebuild", action="store_true", help="Reconstruye los paneles de la cache.")
    causal = subparsers.add_parser(
        "pcmci-vs-corr",
        description="PCMCI frente a correlacion cruzada a 5 min: que quita el filtro causal.",
    )
    causal.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    causal.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Folds en paralelo, un proceso por fold (por defecto 1).",
    )
    causal.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    causal.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )
    indirect = subparsers.add_parser(
        "indirect-edges",
        description="Cuantas aristas quita PCMCI por ser indirectas, por otras monedas (MIAX-086).",
    )
    indirect.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    indirect.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Folds en paralelo, un proceso por fold (por defecto 1).",
    )
    indirect.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    indirect.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )
    timing = subparsers.add_parser(
        "pcmci-timing",
        description="Tiempos de PCMCI por tamano de universo y que configuracion cabe (MIAX-084).",
    )
    timing.add_argument(
        "--test",
        default="2025-01-01",
        help="Inicio del trimestre de prueba del fold, YYYY-MM-DD en UTC (por defecto 2025-01-01).",
    )
    timing.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[10, 20, 30, 0],
        help="Numero de monedas; 0 es todas (por defecto 10 20 30 0).",
    )
    timing.add_argument(
        "--horizons",
        nargs="+",
        default=list(HORIZON_CONFIGS),
        help="Horizontes, 5m o 1m (por defecto los dos).",
    )
    timing.add_argument(
        "--tau-maxs", nargs="+", type=int, default=[1, 5], help="Valores de tau_max (1 5)."
    )
    timing.add_argument(
        "--row-shares",
        nargs="+",
        type=float,
        default=[0.25, 1.0],
        help="Partes finales del train que se miden, en (0, 1] (por defecto 0.25 1.0).",
    )
    timing.add_argument(
        "--max-seconds",
        type=float,
        default=900.0,
        help="Tiempo previsto a partir del cual un caso se estima (por defecto 900).",
    )
    timing.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Grupos en paralelo, un proceso por grupo (por defecto 1).",
    )
    timing.add_argument(
        "--budget-hours",
        type=float,
        default=8.0,
        help="Horas disponibles para todos los folds (por defecto 8).",
    )
    timing.add_argument(
        "--folds-in-parallel",
        type=int,
        default=6,
        help="Folds que se ejecutan a la vez (por defecto 6).",
    )
    timing.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    timing.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )
    liquid = subparsers.add_parser(
        "liquidity-control",
        description="Cuanto del lead-lag es solo el liquido adelantando al iliquido (MIAX-217).",
    )
    liquid.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    liquid.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        help=(
            "Monedas fuera del factor y del grafo, p. ej. PEPEUSDT. Usar otra --out-dir para no "
            "pisar las tablas con todas las monedas."
        ),
    )
    liquid.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Folds en paralelo, un proceso por fold (por defecto 1).",
    )
    liquid.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    liquid.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )
    influence = subparsers.add_parser(
        "coin-influence",
        description="Cuantas aristas entre las demas monedas caen al quitar cada una (MIAX-237).",
    )
    influence.add_argument(
        "--tests",
        nargs="+",
        default=list(DEFAULT_TESTS),
        help="Inicios de trimestre de prueba, YYYY-MM-DD en UTC (por defecto 2023T1 a 2025T4).",
    )
    influence.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Monedas a quitar una a una (por defecto, todas las de cada fold).",
    )
    influence.add_argument(
        "--by-month",
        action="store_true",
        help="Un grafo por mes del test; exige un solo --tests y --symbols.",
    )
    influence.add_argument(
        "--n-shifts",
        type=int,
        default=199,
        help="Desplazamientos circulares del p-valor (por defecto 199).",
    )
    influence.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Grafos en paralelo, un proceso por grafo (por defecto 1).",
    )
    influence.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    influence.add_argument(
        "--rebuild", action="store_true", help="Reconstruye los paneles de la cache."
    )
    embargo = subparsers.add_parser(
        "embargo-study",
        description=(
            "Hace falta embargo ademas de la purga: autocorrelacion de la respuesta y huecos "
            "antes del test, decididos solo con 2022 (MIAX-133)."
        ),
    )
    embargo.add_argument(
        "--horizons",
        nargs="+",
        default=list(EMBARGO_HORIZONS),
        help="Horizontes (por defecto 5m 15m 1h); con menos, la regla puede quedar sin decidir.",
    )
    embargo.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Folds a la vez, uno por proceso; cada uno ocupa 2-4 GB (por defecto 1).",
    )
    embargo.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    scaling = subparsers.add_parser(
        "scaling-study",
        description=(
            "Aguante del escalado por volatilidad pasada (D-49) ante saltos bruscos: placebo "
            "y grafo con varias ventanas en 2022 (MIAX-236)."
        ),
    )
    scaling.add_argument(
        "--tests",
        nargs="+",
        default=list(CALIBRATION_TESTS),
        help="Inicios de trimestre anteriores a 2023, YYYY-MM-DD (por defecto 2022T1 a 2022T4).",
    )
    scaling.add_argument(
        "--windows",
        nargs="+",
        type=int,
        default=list(SCALING_WINDOWS),
        help="Ventanas de escalado en minutos, con la referencia 60 (por defecto 60 30 15).",
    )
    scaling.add_argument(
        "--n-shifts", type=int, default=199, help="Desplazamientos del nulo (por defecto 199)."
    )
    scaling.add_argument(
        "--jobs", type=int, default=1, help="Folds a la vez, uno por proceso (por defecto 1)."
    )
    scaling.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    scaling.add_argument("--rebuild", action="store_true", help="Reconstruye los paneles.")
    windows = subparsers.add_parser(
        "graph-windows",
        description="Un grafo de lead-lag por ventana deslizante de meses naturales (MIAX-091).",
    )
    windows.add_argument(
        "--methods",
        nargs="+",
        default=list(WINDOW_METHODS),
        choices=list(WINDOW_METHODS),
        help="Metodos del grafo (por defecto pcmci y lead_lag).",
    )
    windows.add_argument(
        "--first-end",
        default=FIRST_END,
        help=f"Primer fin de ventana, primer dia de mes YYYY-MM-DD (por defecto {FIRST_END}).",
    )
    windows.add_argument(
        "--last-end", default=LAST_END, help=f"Ultimo fin de ventana (por defecto {LAST_END})."
    )
    windows.add_argument(
        "--window-months",
        type=int,
        default=DEFAULT_WINDOW_MONTHS,
        help=f"Largo de la ventana en meses (por defecto {DEFAULT_WINDOW_MONTHS}).",
    )
    windows.add_argument(
        "--step-months",
        type=int,
        default=DEFAULT_STEP_MONTHS,
        help=f"Paso entre ventanas en meses (por defecto {DEFAULT_STEP_MONTHS}).",
    )
    windows.add_argument(
        "--jobs", type=int, default=1, help="Ventanas a la vez, una por proceso (por defecto 1)."
    )
    windows.add_argument(
        "--rebuild",
        action="store_true",
        help="Recalcula los grafos ya guardados; usarlo tras resincronizar la cache.",
    )
    windows.add_argument(
        "--out-dir",
        default=TABLES_DIR,
        help="Carpeta de las tablas (por defecto reports/tables); la tabla se sobrescribe entera.",
    )
    stability = subparsers.add_parser(
        "stability-similarity",
        description="Parecido entre los grafos por ventana ya guardados (MIAX-092).",
    )
    stability.add_argument(
        "--methods",
        nargs="+",
        default=list(WINDOW_METHODS),
        choices=list(WINDOW_METHODS),
        help="Metodos del grafo (por defecto pcmci y lead_lag).",
    )
    stability.add_argument(
        "--window-months",
        type=int,
        default=DEFAULT_WINDOW_MONTHS,
        help=f"Largo de la ventana en meses (por defecto {DEFAULT_WINDOW_MONTHS}).",
    )
    stability.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    persistence = subparsers.add_parser(
        "stability-persistence",
        description="Cuanto duran las aristas de los grafos por ventana ya guardados (MIAX-093).",
    )
    persistence.add_argument(
        "--methods",
        nargs="+",
        default=list(WINDOW_METHODS),
        choices=list(WINDOW_METHODS),
        help="Metodos del grafo (por defecto pcmci y lead_lag).",
    )
    persistence.add_argument(
        "--window-months",
        type=int,
        default=DEFAULT_WINDOW_MONTHS,
        help=f"Largo de la ventana en meses (por defecto {DEFAULT_WINDOW_MONTHS}).",
    )
    persistence.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    regimes = subparsers.add_parser(
        "stability-regimes",
        description="Fechas de ruptura en la secuencia de grafos por ventana (MIAX-094).",
    )
    regimes.add_argument(
        "--methods",
        nargs="+",
        default=list(WINDOW_METHODS),
        choices=list(WINDOW_METHODS),
        help="Metodos del grafo (por defecto pcmci y lead_lag).",
    )
    regimes.add_argument(
        "--series",
        type=int,
        default=1000,
        help="Series inventadas por escenario (por defecto 1000).",
    )
    mode = regimes.add_mutually_exclusive_group()
    mode.add_argument(
        "--calibrate",
        action="store_true",
        help="Solo mide falsas rupturas y aciertos; sale con 1 si las falsas pasan del limite.",
    )
    mode.add_argument(
        "--power",
        action="store_true",
        help="Solo mide cuantas rupturas plantadas en los grafos guardados se detectan.",
    )
    regimes.add_argument(
        "--plants",
        type=int,
        default=200,
        help="Rupturas plantadas por tamano con --power (por defecto 200).",
    )
    regimes.add_argument("--jobs", type=int, default=1, help="Escenarios a la vez (por defecto 1).")
    regimes.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    categories = subparsers.add_parser(
        "stability-categories",
        description="Estabilidad de los grafos por ventana segun la categoria (MIAX-095).",
    )
    categories.add_argument(
        "--methods",
        nargs="+",
        default=list(WINDOW_METHODS),
        choices=list(WINDOW_METHODS),
        help="Metodos del grafo (por defecto pcmci y lead_lag).",
    )
    categories.add_argument(
        "--window-months",
        type=int,
        default=DEFAULT_WINDOW_MONTHS,
        help=f"Largo de la ventana en meses (por defecto {DEFAULT_WINDOW_MONTHS}).",
    )
    categories.add_argument(
        "--first-start",
        default=DEFAULT_FIRST_START,
        help=f"Inicio del tramo que decide, YYYY-MM-DD (por defecto {DEFAULT_FIRST_START}).",
    )
    categories.add_argument(
        "--side",
        default="in",
        choices=list(SIDES),
        help="Aristas de cada moneda: in las que recibe (por defecto), out o within.",
    )
    categories.add_argument(
        "--check",
        action="store_true",
        help="Solo la cobertura del intervalo con datos inventados; sale con 1 si no la cumple.",
    )
    categories.add_argument(
        "--series",
        type=int,
        default=DEFAULT_N_SERIES,
        help=f"Series inventadas con --check (por defecto {DEFAULT_N_SERIES}).",
    )
    categories.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    graphs = subparsers.add_parser(
        "stress-graphs",
        description="Estima los grafos de estres, calma y repartos al azar (MIAX-096).",
    )
    contrast = subparsers.add_parser(
        "stress-contrast",
        description="Contrasta el grafo en estres y en calma con los grafos guardados (MIAX-096).",
    )
    for stress in (graphs, contrast):
        stress.add_argument(
            "--methods",
            nargs="+",
            default=list(WINDOW_METHODS),
            choices=list(WINDOW_METHODS),
            help="Metodos del grafo (por defecto pcmci y lead_lag).",
        )
        stress.add_argument(
            "--splits",
            type=int,
            default=DEFAULT_N_SPLITS,
            help=f"Repartos al azar por anno (por defecto {DEFAULT_N_SPLITS}).",
        )
    graphs.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=f"Procesos a la vez (por defecto {DEFAULT_JOBS}).",
    )
    graphs.add_argument("--rebuild", action="store_true", help="Reestima los ya guardados.")
    graphs.add_argument(
        "--only", choices=["random", "real"], help="Solo los repartos al azar o solo los reales."
    )
    contrast.add_argument(
        "--power", action="store_true", help="Solo la potencia; lee solo los repartos al azar."
    )
    contrast.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    quarters = subparsers.add_parser(
        "quarter-graphs",
        description="Estima los grafos de mitades seguidas e intercaladas (MIAX-097).",
    )
    metric = subparsers.add_parser(
        "stability-metric",
        description="Calcula la metrica de estabilidad con los grafos guardados (MIAX-097).",
    )
    for halves in (quarters, metric):
        halves.add_argument(
            "--methods",
            nargs="+",
            default=list(WINDOW_METHODS),
            choices=list(WINDOW_METHODS),
            help="Metodos del grafo (por defecto pcmci y lead_lag).",
        )
        halves.add_argument(
            "--splits",
            type=int,
            default=METRIC_N_SPLITS,
            help=f"Repartos intercalados por tramo (por defecto {METRIC_N_SPLITS}).",
        )
    quarters.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=f"Procesos a la vez (por defecto {DEFAULT_JOBS}).",
    )
    quarters.add_argument("--rebuild", action="store_true", help="Reestima los ya guardados.")
    quarters.add_argument(
        "--only",
        choices=["interleaved", "consecutive"],
        help="Solo los repartos intercalados o solo las mitades seguidas.",
    )
    metric.add_argument(
        "--check",
        action="store_true",
        help="Solo comprueba la metrica con los intercalados; sale con 1 si no cumple.",
    )
    metric.add_argument(
        "--reps",
        type=int,
        default=METRIC_N_REPS,
        help=f"Repeticiones con --check (por defecto {METRIC_N_REPS}).",
    )
    metric.add_argument(
        "--out-dir", default=TABLES_DIR, help="Carpeta de las tablas (por defecto reports/tables)."
    )
    return parser


def _run_beta_study(args: argparse.Namespace) -> int:
    """Subcomando `beta-study`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests or any(w < 1 for w in args.windows):
        logger.error("Las ventanas deben ser enteros >= 1 dia")
        return 2
    try:
        for horizon in args.horizons:
            bar_factor("1m", horizon)
    except ValueError as exc:
        logger.error("Horizonte no valido: %s", exc)
        return 2
    try:
        result = compare_schemes(
            starts,
            factors=FACTOR_MAKERS,
            windows=args.windows,
            horizons=args.horizons,
            rebuild=args.rebuild,
        )
        write_tables(result)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio de betas: %s", exc)
        return 1
    return 0


def _run_idio_signal(args: argparse.Namespace) -> int:
    """Subcomando `idio-signal`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests or args.max_lag < 1 or args.n_shifts < 1:
        logger.error("Hacen falta trimestres, --max-lag >= 1 y --n-shifts >= 1")
        return 2
    try:
        for horizon in args.horizons:
            bar_factor("1m", horizon)
    except ValueError as exc:
        logger.error("Horizonte no valido: %s", exc)
        return 2
    try:
        result = study_signal(
            starts,
            factors=FACTOR_MAKERS,
            horizons=args.horizons,
            max_lag=args.max_lag,
            n_shifts=args.n_shifts,
            rebuild=args.rebuild,
        )
        write_signal_tables(result)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio de senal idiosincratica: %s", exc)
        return 1
    verdict = result.decision.iloc[-1]["verdict"]
    logger.info("Veredicto de senal idiosincratica: %s", verdict)
    return 0


def _run_loo_factor(args: argparse.Namespace) -> int:
    """Subcomando `loo-factor`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    try:
        result = compare_loo(args.tests, rebuild=args.rebuild)
        write_loo_tables(result)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio del factor leave-one-out: %s", exc)
        return 1
    logger.info("Resumen leave-one-out (mediana entre folds):\n%s", result.summary.to_string())
    return 0


def _run_factor_sensitivity(args: argparse.Namespace) -> int:
    """Subcomando `factor-sensitivity`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if args.reference not in SENSITIVITY_MAKERS:
        logger.error(
            "Referencia no valida %r; opciones: %s", args.reference, ", ".join(SENSITIVITY_MAKERS)
        )
        return 2
    try:
        result = study_factor_sensitivity(
            args.tests, reference=args.reference, rebuild=args.rebuild
        )
        write_factor_sensitivity_tables(result)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio de sensibilidad al factor: %s", exc)
        return 1
    logger.info("Resumen de sensibilidad (mediana entre folds):\n%s", result.summary.to_string())
    return 0


def _run_prune_study(args: argparse.Namespace) -> int:
    """Subcomando `prune-study`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests or not 0 < args.max_density <= 1 or not 0 <= args.min_in_coverage <= 1:
        logger.error("Hacen falta trimestres, --max-density en (0, 1], --min-in-coverage en [0, 1]")
        return 2
    if not args.prefix or any(c in args.prefix for c in "/\\"):
        logger.error("--prefix debe ser un nombre sin separadores de ruta")
        return 2
    if args.jobs < 1 or args.n_shifts < 1:
        logger.error("Hacen falta --jobs >= 1 y --n-shifts >= 1")
        return 2
    if args.method == "pcmci" and args.window != "train":
        logger.error("--method pcmci exige --window train")
        return 2
    if any(not (math.isfinite(f) and f >= 0) for f in args.floors or []) or any(
        k is not None and k < 1 for k in args.max_in_degrees or []
    ):
        logger.error("--floors debe ser >= 0 y --max-in-degrees enteros >= 1 o none")
        return 2
    prefix = args.prefix
    if (args.method, args.window) != ("lead_lag", "test"):
        prefix = f"{prefix}_{args.window}_{args.method}"  # no pisa las tablas de 068
    try:
        folds = study_pruning(
            args.tests,
            method=args.method,
            window=args.window,
            jobs=args.jobs,
            n_shifts=args.n_shifts,
            floors=args.floors,
            max_in_degrees=args.max_in_degrees or DEFAULT_MAX_IN_DEGREES,
            rebuild=args.rebuild,
        )
        summary = summarize_pruning(folds)
        write_pruning_tables(folds, summary, prefix=prefix)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio de poda: %s", exc)
        return 1
    logger.info("Resumen de poda (mediana entre folds):\n%s", summary.to_string())
    chosen = choose_pruning(
        folds, max_density=args.max_density, min_in_coverage=args.min_in_coverage
    )
    if chosen is None:
        logger.info("Ninguna combinacion de poda cumple la regla de eleccion")
    else:
        logger.info("Poda elegida:\n%s", chosen.to_string())
    return 0


def _run_epps_control(args: argparse.Namespace) -> int:
    """Subcomando `epps-control`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests:
        logger.error("Hace falta al menos un trimestre en --tests")
        return 2
    try:
        result = study_epps(args.tests, rebuild=args.rebuild)
        write_epps_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el control del efecto Epps: %s", exc)
        return 1
    logger.info("Resumen por fold del control de Epps:\n%s", result.folds.to_string(index=False))
    return 0


def _run_raw_graph(args: argparse.Namespace) -> int:
    """Subcomando `raw-graph`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.anchor:
        logger.error("Hace falta una moneda en --anchor")
        return 2
    try:
        result = study_raw_graph(
            args.tests, anchor=args.anchor, engine=args.engine, rebuild=args.rebuild
        )
        write_raw_graph_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio del grafo crudo: %s", exc)
        return 1
    logger.info("Resumen por fold del grafo crudo:\n%s", result.folds.to_string(index=False))
    return 0


def _run_raw_vs_residual(args: argparse.Namespace) -> int:
    """Subcomando `raw-vs-residual`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests:
        logger.error("Hace falta al menos un trimestre en --tests")
        return 2
    if args.factor not in SENSITIVITY_MAKERS:
        logger.error(
            "Factor no valido %r; opciones: %s", args.factor, ", ".join(SENSITIVITY_MAKERS)
        )
        return 2
    if not args.anchor:
        logger.error("Hace falta una moneda en --anchor")
        return 2
    try:
        result = study_raw_vs_residual(
            args.tests,
            factor=args.factor,
            anchor=args.anchor,
            engine=args.engine,
            rebuild=args.rebuild,
        )
        write_raw_vs_residual_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo la comparacion de grafo crudo y residualizado: %s", exc)
        return 1
    logger.info("Resumen crudo frente a residualizado:\n%s", result.summary.to_string(index=False))
    return 0


def _run_network_metrics(args: argparse.Namespace) -> int:
    """Subcomando `network-metrics`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests or args.top_k < 1:
        logger.error("Hacen falta trimestres y --top-k >= 1")
        return 2
    try:
        result = study_network(args.tests, top_k=args.top_k, rebuild=args.rebuild)
        write_network_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio de metricas de red: %s", exc)
        return 1
    logger.info("Resumen por fold de la red:\n%s", result.folds.to_string(index=False))
    logger.info("Monedas que mas adelantan:\n%s", result.leaders.head(10).to_string(index=False))
    return 0


def _run_pcmci_vs_corr(args: argparse.Namespace) -> int:
    """Subcomando `pcmci-vs-corr`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests or args.jobs < 1:
        logger.error("Hacen falta trimestres y --jobs >= 1")
        return 2
    try:
        result = study_pcmci_vs_corr(args.tests, jobs=args.jobs, rebuild=args.rebuild)
        write_pcmci_vs_corr_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo la comparacion de PCMCI y correlacion: %s", exc)
        return 1
    logger.info("Resumen PCMCI frente a correlacion:\n%s", result.summary.to_string(index=False))
    return 0


def _run_indirect_edges(args: argparse.Namespace) -> int:
    """Subcomando `indirect-edges`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests or args.jobs < 1:
        logger.error("Hacen falta trimestres y --jobs >= 1")
        return 2
    try:
        result = study_indirect_edges(args.tests, jobs=args.jobs, rebuild=args.rebuild)
        write_indirect_edges_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio de aristas indirectas: %s", exc)
        return 1
    logger.info("Resumen de aristas indirectas:\n%s", result.summary.to_string(index=False))
    failed = result.folds.loc[result.folds["error"] != "", "fold"].tolist()
    if failed:
        logger.error("Folds sin reparto: %s", ", ".join(failed))
        return 1
    return 0


def _run_pcmci_timing(args: argparse.Namespace) -> int:
    """Subcomando `pcmci-timing`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        fold_windows(pd.Timestamp(args.test, tz="UTC"))
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if any(h not in HORIZON_CONFIGS for h in args.horizons):
        logger.error("--horizons admite %s", ", ".join(HORIZON_CONFIGS))
        return 2
    if any(n != 0 and n < 2 for n in args.sizes) or any(t < 1 for t in args.tau_maxs):
        logger.error("--sizes admite 0 o enteros >= 2 y --tau-maxs enteros >= 1")
        return 2
    if any(not 0 < share <= 1 for share in args.row_shares):
        logger.error("--row-shares debe estar en (0, 1]")
        return 2
    if not args.max_seconds > 0 or not args.budget_hours > 0:
        logger.error("--max-seconds y --budget-hours deben ser > 0")
        return 2
    if args.jobs < 1 or args.folds_in_parallel < 1:
        logger.error("--jobs y --folds-in-parallel deben ser >= 1")
        return 2
    try:
        result = study_pcmci_timing(
            args.test,
            horizons=args.horizons,
            tau_maxs=args.tau_maxs,
            sizes=args.sizes,
            row_shares=args.row_shares,
            max_seconds=args.max_seconds,
            jobs=args.jobs,
            budget_hours=args.budget_hours,
            folds_in_parallel=args.folds_in_parallel,
            rebuild=args.rebuild,
        )
        write_pcmci_timing_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el banco de tiempos de PCMCI: %s", exc)
        return 1
    full = result.cases[result.cases["row_share"] == 1.0]
    logger.info("Casos con el train entero:\n%s", full.to_string(index=False))
    return 0


def _run_liquidity_control(args: argparse.Namespace) -> int:
    """Subcomando `liquidity-control`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests or args.jobs < 1:
        logger.error("Hacen falta trimestres y --jobs >= 1")
        return 2
    try:
        result = study_liquidity(
            args.tests, exclude=args.exclude, jobs=args.jobs, rebuild=args.rebuild
        )
        write_liquidity_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el control de liquidez: %s", exc)
        return 1
    logger.info("Decision del control de liquidez:\n%s", result.decision.to_string(index=False))
    return 0


def _run_coin_influence(args: argparse.Namespace) -> int:
    """Subcomando `coin-influence`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests or args.jobs < 1 or args.n_shifts < 1:
        logger.error("Hacen falta trimestres, --jobs >= 1 y --n-shifts >= 1")
        return 2
    if args.by_month and (len(args.tests) != 1 or not args.symbols):
        logger.error("--by-month exige un solo trimestre en --tests y --symbols")
        return 2
    options = {"jobs": args.jobs, "n_shifts": args.n_shifts, "rebuild": args.rebuild}
    try:
        if args.by_month:
            months = study_monthly_influence(args.tests[0], args.symbols, **options)
            write_monthly_influence_table(months, out_dir=args.out_dir)
            logger.info("Influencia por mes:\n%s", months.to_string(index=False))
            return 0
        result = study_coin_influence(args.tests, symbols=args.symbols, **options)
        write_coin_influence_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio de influencia por moneda: %s", exc)
        return 1
    logger.info("Influencia por fold:\n%s", result.folds.to_string(index=False))
    return 0


def _run_market_lag(args: argparse.Namespace) -> int:
    """Subcomando `market-lag`: 2 si los argumentos no valen, 1 si falla el trabajo."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if not args.tests or args.lags < 1:
        logger.error("Hacen falta trimestres y --lags >= 1")
        return 2
    try:
        result = compare_market_lag(
            args.tests,
            lags=args.lags,
            run_signal=not args.skip_signal,
            rebuild=args.rebuild,
        )
        write_market_lag_tables(result)
    except (ValueError, RuntimeError, OSError, ConfigError) as exc:
        logger.error("Fallo el estudio del retraso respecto al mercado: %s", exc)
        return 1
    summary = result.diagnostics.groupby("model", sort=False)["abs_corr_lag1"].median()
    logger.info("Mediana entre folds de abs_corr_lag1 por modelo:\n%s", summary.to_string())
    if result.signal_decision is not None:
        verdicts = result.signal_decision[
            result.signal_decision["factor"].str.startswith("verdict")
        ]
        logger.info("Decision de senal:\n%s", verdicts.to_string(index=False))
    return 0


def _run_embargo_study(args: argparse.Namespace) -> int:
    """Subcomando `embargo-study`: 2 si los argumentos no valen, 1 si falla algun fold."""
    if any(h not in EMBARGO_HORIZONS for h in args.horizons) or args.jobs < 1:
        logger.error("--horizons admite %s y --jobs debe ser >= 1", ", ".join(EMBARGO_HORIZONS))
        return 2
    try:
        result = study_embargo(args.horizons, jobs=args.jobs)
        write_embargo_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, MemoryError, ConfigError) as exc:
        logger.error("Fallo el estudio del embargo: %s", exc)
        return 1
    verdicts = {True: "hace falta embargo", False: "basta la purga", None: "sin decidir"}
    logger.info(
        "Decision del embargo:\n%s",
        result.decision.drop(columns="fold_values").to_string(index=False),
    )
    logger.info("Veredicto: %s", verdicts[embargo_verdict(result.decision)])
    failed = result.acf.loc[result.acf["error"] != "", ["fold", "horizon"]].drop_duplicates()
    if len(failed):
        logger.error(
            "Folds sin medir: %s", ", ".join(f"{f} {h}" for f, h in failed.itertuples(index=False))
        )
        return 1
    return 0


def _run_scaling_study(args: argparse.Namespace) -> int:
    """Subcomando `scaling-study`: 2 si los argumentos no valen, 1 si falla un fold o un evento."""
    try:
        starts = [pd.Timestamp(text, tz="UTC") for text in args.tests]
        for start in starts:
            fold_windows(start)
    except ValueError as exc:
        logger.error(
            "Trimestre no valido (%s); se espera el inicio de un trimestre YYYY-MM-DD", exc
        )
        return 2
    if any(start >= SELECTION_LIMIT for start in starts):
        logger.error("--tests solo admite trimestres anteriores a 2023")
        return 2
    windows = set(args.windows)
    if (
        len(windows) < 2
        or REFERENCE_WINDOW not in windows
        or any(min_periods_for(w) < 2 for w in windows)
    ):
        logger.error(
            "--windows necesita >= 2 ventanas de al menos 3 minutos, con la %d", REFERENCE_WINDOW
        )
        return 2
    if args.jobs < 1 or args.n_shifts < 1:
        logger.error("Hacen falta --jobs >= 1 y --n-shifts >= 1")
        return 2
    try:
        result = study_scaling(
            args.tests,
            windows=args.windows,
            n_shifts=args.n_shifts,
            jobs=args.jobs,
            rebuild=args.rebuild,
        )
        write_scaling_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, MemoryError, ConfigError) as exc:
        logger.error("Fallo el estudio del escalado: %s", exc)
        return 1
    logger.info(
        "Decision del escalado:\n%s",
        result.decision.drop(columns="detail").to_string(index=False),
    )
    unmet = result.decision[~result.decision["passed"].astype(bool)]
    for criterion, detail in zip(unmet["criterion"], unmet["detail"], strict=True):
        logger.info("Criterio no cumplido %s: %s", criterion, detail)
    logger.info(
        "Veredicto: %s",
        "la regla se cumple" if scaling_verdict(result.decision) else "la regla no se cumple",
    )
    failed = result.folds.loc[result.folds["error"] != "", "fold"].unique()
    if len(failed):
        logger.error("Folds con error: %s", ", ".join(failed))
    broken = result.events.loc[result.events["error"] != "", ["event", "vol_window"]]
    if len(broken):
        logger.error(
            "Eventos con error: %s",
            ", ".join(f"{e} ventana {w}" for e, w in broken.itertuples(index=False)),
        )
    return 1 if len(failed) or len(broken) else 0


def _run_graph_windows(args: argparse.Namespace) -> int:
    """Subcomando `graph-windows`: 2 si los argumentos no valen, 1 si falla alguna ventana."""
    if args.jobs < 1 or args.window_months < 1:
        logger.error("Hacen falta --jobs >= 1 y --window-months >= 1")
        return 2
    try:
        ends = window_ends(args.first_end, args.last_end, step_months=args.step_months)
    except ValueError as exc:
        logger.error("Argumentos no validos: %s", exc)
        return 2
    try:
        table = build_window_graphs(
            ends,
            methods=args.methods,
            window_months=args.window_months,
            jobs=args.jobs,
            rebuild=args.rebuild,
        )
        write_window_table(table, window_months=args.window_months, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, MemoryError, ConfigError) as exc:
        logger.error("Fallo la secuencia de grafos por ventana: %s", exc)
        return 1
    failed = table.loc[table["error"] != "", ["method", "end"]]
    logger.info("Grafos por ventana: %d de %d", len(table) - len(failed), len(table))
    if len(failed):
        logger.error(
            "Ventanas sin grafo: %s",
            ", ".join(f"{m} {e}" for m, e in failed.itertuples(index=False)),
        )
        return 1
    return 0


def _run_stability_similarity(args: argparse.Namespace) -> int:
    """Subcomando `stability-similarity`: 2 argumentos, 1 si faltan grafos o falla algo."""
    if args.window_months < 1:
        logger.error("Hace falta --window-months >= 1")
        return 2
    try:
        result = study_similarity(args.methods, window_months=args.window_months)
        write_similarity_tables(result, window_months=args.window_months, out_dir=args.out_dir)
    except (ValueError, OSError, MemoryError) as exc:
        logger.error(
            "Fallo el parecido entre grafos: %s. Los grafos se generan con "
            "`python -m miax.eval graph-windows --window-months %d`",
            exc,
            args.window_months,
        )
        return 1
    shown = result.decay[result.decay["gap_months"].isin(STABILITY_LOG_GAPS)]
    logger.info("Parecido por separacion en meses:\n%s", shown.to_string(index=False))
    return 0


def _run_stability_persistence(args: argparse.Namespace) -> int:
    """Subcomando `stability-persistence`: 2 argumentos, 1 si faltan grafos o falla algo."""
    if args.window_months < 1:
        logger.error("Hace falta --window-months >= 1")
        return 2
    try:
        result = study_persistence(args.methods, window_months=args.window_months)
        write_persistence_tables(result, window_months=args.window_months, out_dir=args.out_dir)
    except (ValueError, OSError, MemoryError) as exc:
        logger.error(
            "Fallo la persistencia de aristas: %s. Los grafos se generan con "
            "`python -m miax.eval graph-windows --window-months %d`",
            exc,
            args.window_months,
        )
        return 1
    logger.info(
        "Retencion a un paso (las cadenas no son independientes):\n%s",
        result.retention[result.retention["step"] == 1].to_string(index=False),
    )
    logger.info(
        "Supervivencia a una ventana:\n%s",
        result.survival[result.survival["length"] == 1].to_string(index=False),
    )
    return 0


def _run_stability_regimes(args: argparse.Namespace) -> int:
    """Subcomando `stability-regimes`: 2 argumentos, 1 si falla algo o la calibracion no pasa."""
    # Con menos de 19 series ningun p-valor baja de 0,05 y la calibracion pasaria en vacio.
    if args.series < 19 or args.jobs < 1 or args.plants < 1:
        logger.error("--series debe ser >= 19, y --jobs y --plants >= 1")
        return 2
    try:
        if args.calibrate:
            table = calibrate_breaks(
                regime_edge_counts(args.methods), n_series=args.series, jobs=args.jobs
            )
            write_calibration_table(table, out_dir=args.out_dir)
            logger.info("Calibracion de rupturas:\n%s", table.to_string(index=False))
            if not calibration_passes(table):
                logger.error("Las falsas rupturas pasan del 10 %%: el metodo no vale")
                return 1
            return 0
        if args.power:
            table = planted_power(
                args.methods, n_plants=args.plants, n_series=args.series, jobs=args.jobs
            )
            write_power_table(table, out_dir=args.out_dir)
            logger.info("Rupturas plantadas:\n%s", table.to_string(index=False))
            return 0
        for result in study_regimes(args.methods, n_series=args.series, jobs=args.jobs):
            write_regime_tables(result, out_dir=args.out_dir)
            logger.info("Rupturas de %s:\n%s", result.method, result.breaks.to_string(index=False))
    except (ValueError, OSError, MemoryError) as exc:
        logger.error(
            "Fallo el estudio de rupturas: %s. Los grafos se generan con "
            "`python -m miax.eval graph-windows --window-months 1` (lead_lag) o 3 (pcmci)",
            exc,
        )
        return 1
    return 0


def _run_stability_categories(args: argparse.Namespace) -> int:
    """Subcomando `stability-categories`: 2 argumentos, 1 si falla algo o la cobertura no pasa."""
    if args.window_months < 1 or args.series < 1:
        logger.error("Hacen falta --window-months >= 1 y --series >= 1")
        return 2
    try:
        first_start = pd.Timestamp(args.first_start, tz="UTC")
    except ValueError as exc:
        logger.error("--first-start no valido: %s", exc)
        return 2
    if pd.isna(first_start):
        logger.error("--first-start no valido: %r", args.first_start)
        return 2
    options = {
        "window_months": args.window_months,
        "first_start": first_start,
        "side": args.side,
    }
    try:
        if args.check:
            table = study_coverage(args.methods, n_series=args.series, **options)
            write_coverage_table(table, window_months=args.window_months, out_dir=args.out_dir)
            logger.info("Cobertura del intervalo:\n%s", table.to_string(index=False))
            few = table[table["few"]]
            for method in dict.fromkeys(few["method"]):
                logger.error("%s: categoria con muy pocos datos, cobertura sin comprobar", method)
            failed = table[table["passed"].map(lambda value: value is False)]
            for row in failed.itertuples():
                logger.error(
                    "Los falsos de %s (%s, choque %.1f) pasan del %.0f %%: no se usa",
                    row.measure,
                    row.method,
                    row.shock,
                    MAX_FALSE_PCT,
                )
            return 1 if len(failed) or len(few) else 0
        result = study_categories(args.methods, **options)
        write_category_tables(result, window_months=args.window_months, out_dir=args.out_dir)
    except (ValueError, OSError, MemoryError, ConfigError) as exc:
        logger.error(
            "Fallo la estabilidad por categoria: %s. Los grafos se generan con "
            "`python -m miax.eval graph-windows --window-months %d`",
            exc,
            args.window_months,
        )
        return 1
    logger.info("Contraste entre categorias:\n%s", result.contrast.to_string(index=False))
    return 0


def _run_stress_graphs(args: argparse.Namespace) -> int:
    """Subcomando `stress-graphs`: 2 si los argumentos no valen, 1 si falla algun grafo."""
    if args.jobs < 1 or args.splits < 1:
        logger.error("Hacen falta --jobs >= 1 y --splits >= 1")
        return 2
    try:
        table = build_stress_graphs(
            args.methods,
            n_splits=args.splits,
            jobs=args.jobs,
            rebuild=args.rebuild,
            only=args.only,
        )
    except (ValueError, RuntimeError, OSError, MemoryError, ConfigError) as exc:
        logger.error("Fallo la estimacion de los grafos de estres: %s", exc)
        return 1
    failed = int((table["error"] != "").sum())
    logger.info(
        "Grafos: %d de %d, %d reutilizados",
        len(table) - failed,
        len(table),
        int(table["reused"].sum()),
    )
    return 1 if failed else 0


def _run_stress_contrast(args: argparse.Namespace) -> int:
    """Subcomando `stress-contrast`: 2 si los argumentos no valen, 1 si faltan grafos o falla."""
    if args.splits < 2:
        logger.error("Hace falta --splits >= 2")
        return 2
    try:
        result = study_stress(args.methods, n_splits=args.splits, power_only=args.power)
        write_stress_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, MemoryError, ConfigError) as exc:
        logger.error(
            "Fallo el contraste de estres: %s. Los grafos se generan con "
            "`python -m miax.eval stress-graphs`",
            exc,
        )
        return 1
    if args.power:
        logger.info("Potencia:\n%s", result.power.to_string(index=False))
        return 0
    logger.info("Contraste:\n%s", result.contrast.to_string(index=False))
    verdicts = result.contrast.loc[result.contrast["kind"] == "principal", "verdict"]
    if verdicts.nunique() > 1:
        logger.info("Los metodos discrepan en el veredicto")
    return 0


def _run_quarter_graphs(args: argparse.Namespace) -> int:
    """Subcomando `quarter-graphs`: 2 si los argumentos no valen, 1 si falla algun grafo."""
    if args.jobs < 1 or args.splits < 1:
        logger.error("Hacen falta --jobs >= 1 y --splits >= 1")
        return 2
    try:
        table = build_quarter_graphs(
            args.methods,
            n_splits=args.splits,
            jobs=args.jobs,
            rebuild=args.rebuild,
            only=args.only,
        )
    except (ValueError, RuntimeError, OSError, MemoryError, ConfigError) as exc:
        logger.error("Fallo la estimacion de los grafos por mitades: %s", exc)
        return 1
    failed = int((table["error"] != "").sum())
    logger.info(
        "Grafos: %d de %d, %d reutilizados",
        len(table) - failed,
        len(table),
        int(table["reused"].sum()),
    )
    return 1 if failed else 0


def _run_stability_metric(args: argparse.Namespace) -> int:
    """Subcomando `stability-metric`: 2 argumentos, 1 si falta algo o la cobertura no pasa."""
    if args.splits < 2 or args.reps < 1:
        logger.error("Hacen falta --splits >= 2 y --reps >= 1")
        return 2
    try:
        result = study_metric(
            args.methods, n_splits=args.splits, check=args.check, n_reps=args.reps
        )
        write_metric_tables(result, out_dir=args.out_dir)
    except (ValueError, RuntimeError, OSError, MemoryError, ConfigError) as exc:
        logger.error(
            "Fallo la metrica de estabilidad: %s. Los grafos se generan con "
            "`python -m miax.eval quarter-graphs`",
            exc,
        )
        return 1
    if args.check:
        logger.info("Comprobacion:\n%s", result.check.to_string(index=False))
        coverage = result.check.loc[result.check["share"] == 0, "coverage"]
        if not (coverage >= METRIC_MIN_COVERAGE).all():
            logger.error("La cobertura del intervalo no llega al %.0f %%", METRIC_MIN_COVERAGE)
            return 1
        return 0
    logger.info("Metrica:\n%s", result.metric.to_string(index=False))
    verdicts = result.metric.loc[result.metric["kind"] == "principal", "verdict"]
    if verdicts.nunique() > 1:
        logger.info("Los metodos discrepan en el veredicto")
    return 0


# Registro de subcomandos: uno nuevo es una entrada mas (y su parser en `_build_parser`).
_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "beta-study": _run_beta_study,
    "idio-signal": _run_idio_signal,
    "loo-factor": _run_loo_factor,
    "factor-sensitivity": _run_factor_sensitivity,
    "market-lag": _run_market_lag,
    "prune-study": _run_prune_study,
    "epps-control": _run_epps_control,
    "raw-graph": _run_raw_graph,
    "raw-vs-residual": _run_raw_vs_residual,
    "network-metrics": _run_network_metrics,
    "pcmci-vs-corr": _run_pcmci_vs_corr,
    "indirect-edges": _run_indirect_edges,
    "pcmci-timing": _run_pcmci_timing,
    "liquidity-control": _run_liquidity_control,
    "coin-influence": _run_coin_influence,
    "embargo-study": _run_embargo_study,
    "scaling-study": _run_scaling_study,
    "graph-windows": _run_graph_windows,
    "stability-similarity": _run_stability_similarity,
    "stability-persistence": _run_stability_persistence,
    "stability-regimes": _run_stability_regimes,
    "stability-categories": _run_stability_categories,
    "stress-graphs": _run_stress_graphs,
    "stress-contrast": _run_stress_contrast,
    "quarter-graphs": _run_quarter_graphs,
    "stability-metric": _run_stability_metric,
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
