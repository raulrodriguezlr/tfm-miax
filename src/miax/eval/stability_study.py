"""Estabilidad de los grafos por ventana: parecido (092), duracion (093) y rupturas (094)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR
from miax.eval.graph_windows import DEFAULT_WINDOW_MONTHS, WINDOW_METHODS, load_window_graphs
from miax.graph.persistence import (
    disjoint_chains,
    edge_frequency,
    edge_retention,
    edge_spells,
    spell_survival,
)
from miax.graph.regimes import (
    change_contrast,
    find_breaks,
    lift_matrix,
    plant_break,
    presence_tensors,
    tensor_lift,
)
from miax.graph.stability import observable_symbols, similarity_decay, similarity_table
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.utils.parallel import run_bounded

logger = get_logger(__name__)

# Ventana del estudio principal de rupturas: con 1 mes PCMCI casi no encuentra aristas.
REGIME_WINDOWS = {"lead_lag": 1, "pcmci": 3}
# Semianchura del contraste en ventanas: la principal y la que la confirma.
REGIME_HALF_WIDTHS = {"lead_lag": (6, 4), "pcmci": (4, 3)}
# Distancia maxima en ventanas para dar dos cortes por el mismo.
BREAK_TOLERANCE = 2
REGIME_COLUMNS = [
    "method",
    "window_months",
    "half_width",
    "break",
    "contrast",
    "p_value",
    "order",
    "main",
    "firm",
]
CONTRAST_COLUMNS = [
    "method",
    "window_months",
    "half_width",
    "main",
    "break",
    "contrast",
    "p_value",
]
# Series inventadas sin ruptura: el umbral es el del escenario mas exigente.
NULL_SCENARIOS = {
    "fixed": {"drift": 0.0},
    "drift_5": {"drift": 0.05},
    "drift_15": {"drift": 0.15},
    "core_fast": {"drift": 0.4, "core": 0.4},
    "bursty_drift": {"drift": 0.08, "burst": True},
}
BREAK_SCENARIOS = {
    f"break_{share}": {"drift": 0.05, "break_share": share / 100} for share in (30, 45, 60, 80)
}
CALIBRATION_MAX_FALSE_PCT = 10.0
# Parte de las monedas que se intercambian en las rupturas plantadas.
POWER_SHARES = (0.25, 0.5, 0.75, 1.0)
POWER_COLUMNS = [
    "method",
    "window_months",
    "half_width",
    "share_symbols",
    "share_edges",
    "n_plants",
    "threshold",
    "pct_detected",
    "median_contrast",
    "n_failed",
]


@dataclass(frozen=True)
class SimilarityResult:
    """Todos los pares, la serie temporal y el resumen por separacion."""

    pairs: pd.DataFrame
    series: pd.DataFrame
    decay: pd.DataFrame


def study_similarity(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    cache_dir: str | Path | None = None,
) -> SimilarityResult:
    """Compara los grafos guardados de cada metodo; la serie usa el paso minimo y la ventana."""
    if isinstance(methods, str) or not methods:
        raise ValueError(f"methods debe ser una lista no vacia: {methods!r}")
    tables, series = [], []
    for method in dict.fromkeys(methods):
        graphs = load_window_graphs(method, window_months=window_months, cache_dir=cache_dir)
        table = similarity_table(graphs)
        tables.append(table)
        # Sin fuga: descriptivo; solo el gap = ventana compara ventanas sin datos compartidos.
        series.append(table[table["gap_months"].isin([table["gap_months"].min(), window_months])])
    pairs = pd.concat(tables, ignore_index=True)
    return SimilarityResult(pairs, pd.concat(series, ignore_index=True), similarity_decay(pairs))


def _write_tables(
    tables: dict[str, pd.DataFrame], window_months: int, out_dir: str | Path, label: str
) -> list[Path]:
    """Escribe cada tabla en `stability_{nombre}_{ventana}m.csv` y devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = directory / f"stability_{name}_{window_months}m.csv"
        table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
        logger.info("%s: %s", label, path)
        paths.append(path)
    return paths


def write_similarity_tables(
    result: SimilarityResult,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    out_dir: str | Path = TABLES_DIR,
) -> list[Path]:
    """Escribe pares, serie y resumen en CSV y devuelve sus rutas."""
    tables = {"pairs": result.pairs, "series": result.series, "decay": result.decay}
    return _write_tables(tables, window_months, out_dir, "Tabla de parecido entre grafos")


@dataclass(frozen=True)
class PersistenceResult:
    """Retencion por paso, rachas, supervivencia y frecuencia de cada arista."""

    retention: pd.DataFrame
    spells: pd.DataFrame
    survival: pd.DataFrame
    edges: pd.DataFrame


def study_persistence(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    cache_dir: str | Path | None = None,
) -> PersistenceResult:
    """Mide cuanto duran las aristas de los grafos guardados, en cadenas sin solape."""
    if isinstance(methods, str) or not methods:
        raise ValueError(f"methods debe ser una lista no vacia: {methods!r}")
    chains = []
    for method in dict.fromkeys(methods):
        graphs = load_window_graphs(method, window_months=window_months, cache_dir=cache_dir)
        chains.extend(disjoint_chains(graphs))
    retention = edge_retention(chains)
    spells = edge_spells(chains)
    # El azar de la supervivencia es la densidad a un paso, elevada a la duracion.
    one_step = retention[retention["step"] == 1].set_index("method")["chance"]
    survival = spell_survival(spells, one_step.to_dict())
    return PersistenceResult(retention, spells, survival, edge_frequency(chains))


def write_persistence_tables(
    result: PersistenceResult,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    out_dir: str | Path = TABLES_DIR,
) -> list[Path]:
    """Escribe retencion, rachas, supervivencia y aristas en CSV y devuelve sus rutas."""
    tables = {
        "retention": result.retention,
        "spells": result.spells,
        "survival": result.survival,
        "edges": result.edges,
    }
    return _write_tables(tables, window_months, out_dir, "Tabla de persistencia de aristas")


def _synthetic_series(
    rng: np.random.Generator,
    edge_counts: np.ndarray,
    *,
    n_pairs: int,
    drift: float,
    core: float = 0.0,
    break_share: float = 0.0,
    burst: bool = False,
    observe: float = 0.6,
) -> np.ndarray:
    """Matriz ventanas x pares (0/1) observada de un grafo verdadero inventado.

    `core` es la parte que nunca cambia y `break_share` la que cambia de golpe en la mitad.
    """
    size = int(np.median(edge_counts) * 1.2)
    truth = rng.choice(n_pairs, size, replace=False)
    n_core = int(core * size)
    observed = np.zeros((len(edge_counts), n_pairs), dtype=np.float32)
    for window, n_edges in enumerate(edge_counts):
        if window:
            share = drift * (rng.exponential() if burst else 1.0)
            count = min(size - n_core, rng.binomial(size - n_core, min(1, share)))
            if break_share and window == len(edge_counts) // 2:
                count = int(break_share * size)
                slots = rng.choice(size, count, replace=False)
            else:
                slots = n_core + rng.choice(size - n_core, count, replace=False)
            pool = np.setdiff1d(np.arange(n_pairs), truth)
            truth = truth.copy()
            truth[slots] = rng.choice(pool, count, replace=False)
        real = min(rng.binomial(n_edges, observe), size)
        seen = rng.choice(truth, real, replace=False)
        rest = np.setdiff1d(np.arange(n_pairs), seen)
        observed[window, seen] = 1
        observed[window, rng.choice(rest, n_edges - real, replace=False)] = 1
    return observed


def _scenario_contrasts(
    edge_counts: np.ndarray,
    half_width: int,
    number: int,
    n_series: int,
    seed: int,
    n_symbols: int,
) -> np.ndarray:
    """Contraste (series x cortes) de un escenario; de modulo para poder ir a otro proceso."""
    options = [*NULL_SCENARIOS.values(), *BREAK_SCENARIOS.values()][number]
    n_pairs = n_symbols * (n_symbols - 1)
    curves = []
    for series in range(n_series):
        # Semilla propia de cada serie: el resultado no depende del numero de procesos.
        rng = np.random.default_rng([seed, number, series])
        observed = _synthetic_series(rng, edge_counts, n_pairs=n_pairs, **options)
        edges = observed.sum(axis=1)
        lift = (observed @ observed.T) * n_pairs / np.outer(edges, edges)
        curves.append(change_contrast(lift, half_width))
    return np.array(curves)


def _contrasts(
    edge_counts: Sequence[int],
    half_width: int,
    scenarios: Sequence[str],
    *,
    n_series: int,
    seed: int,
    n_symbols: int,
    jobs: int,
) -> dict[str, np.ndarray]:
    """Contrastes de cada escenario pedido, uno por tarea."""
    names = [*NULL_SCENARIOS, *BREAK_SCENARIOS]
    counts = np.asarray(edge_counts, dtype=int)
    tasks = (
        (name, (counts, half_width, names.index(name), n_series, seed, n_symbols))
        for name in scenarios
    )
    return run_bounded(_scenario_contrasts, tasks, jobs)


def null_maxima(
    edge_counts: Sequence[int],
    half_width: int,
    *,
    n_series: int = 1000,
    seed: int = 94,
    n_symbols: int = 40,
    jobs: int = 1,
) -> dict[str, np.ndarray]:
    """Maximo del contraste en series sin ruptura con los recuentos de aristas de la real."""
    contrasts = _contrasts(
        edge_counts,
        half_width,
        list(NULL_SCENARIOS),
        n_series=n_series,
        seed=seed,
        n_symbols=n_symbols,
        jobs=jobs,
    )
    return {name: curves.max(axis=1) for name, curves in contrasts.items()}


def _p_values(contrast: np.ndarray, maxima: dict[str, np.ndarray]) -> np.ndarray:
    """p-valor de cada corte: el mayor entre escenarios, contra el maximo de la serie entera."""
    return np.max(
        [
            (1 + (values[None, :] >= contrast[:, None]).sum(axis=1)) / (1 + len(values))
            for values in maxima.values()
        ],
        axis=0,
    )


def _threshold(maxima: dict[str, np.ndarray], alpha: float) -> float:
    """Valor que un contraste debe superar para que su p-valor no pase de `alpha`."""
    limits = []
    for values in maxima.values():
        # Numero de maximos nulos que pueden igualar o superar al observado.
        allowed = int(np.floor(alpha * (1 + len(values)) + 1e-9)) - 1
        limits.append(np.inf if allowed < 0 else np.sort(values)[::-1][allowed])
    threshold = float(max(limits))
    if np.isinf(threshold):
        n_series = min(len(values) for values in maxima.values())
        raise ValueError(f"umbral infinito: {n_series} series son pocas para alpha {alpha}")
    return threshold


@dataclass(frozen=True)
class RegimeResult:
    """Rupturas y curva de contraste de un metodo, y repeticion con las monedas fijas."""

    method: str
    window_months: int
    breaks: pd.DataFrame
    common: pd.DataFrame
    contrast: pd.DataFrame


def _regime_chain(method: str, cache_dir: str | Path | None) -> list:
    """La cadena sin solape del estudio: la de fines en enero (abril, julio, octubre si es 3m)."""
    window_months = REGIME_WINDOWS[method]
    graphs = load_window_graphs(method, window_months=window_months, cache_dir=cache_dir)
    # Sin fuga: descriptivo; ventanas sin datos compartidos.
    for chain in disjoint_chains(graphs):
        if chain[0].estimation_end.month % window_months == 1 % window_months:
            return chain
    raise ValueError(f"{method}: no hay cadena de ventanas con fin en enero")


def _method_breaks(
    method: str,
    lift: pd.DataFrame,
    edge_counts: Sequence[int],
    *,
    alpha: float,
    **kwargs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rupturas con las dos anchuras (`firm` en la principal) y sus curvas de contraste."""
    main_width, other_width = REGIME_HALF_WIDTHS[method]
    dates = [f"{label:%Y-%m-%d}" for label in lift.index]
    keys = {"method": method, "window_months": REGIME_WINDOWS[method]}
    found: dict[int, list[int]] = {}
    rows, curves = [], []
    for half_width in (main_width, other_width):
        contrast = change_contrast(lift.to_numpy(), half_width)
        maxima = null_maxima(edge_counts, half_width, **kwargs)
        p_values = _p_values(contrast, maxima)
        found[half_width] = find_breaks(contrast, half_width, _threshold(maxima, alpha))
        is_main = half_width == main_width
        curves.append(
            pd.DataFrame(
                {
                    **keys,
                    "half_width": half_width,
                    "main": is_main,
                    "break": dates[half_width : len(dates) - half_width + 1],
                    "contrast": contrast,
                    "p_value": p_values,
                },
                columns=CONTRAST_COLUMNS,
            )
        )
        for order, cut in enumerate(found[half_width], start=1):
            rows.append(
                {
                    **keys,
                    "half_width": half_width,
                    "break": dates[cut],
                    "contrast": contrast[cut - half_width],
                    "p_value": p_values[cut - half_width],
                    "order": order,
                    "main": is_main,
                    "cut": cut,
                }
            )
    for row in rows:
        cut = row.pop("cut")
        # Firme: la otra anchura marca un corte a `BREAK_TOLERANCE` ventanas o menos.
        near = any(abs(cut - x) <= BREAK_TOLERANCE for x in found[other_width])
        row["firm"] = near if row["main"] else pd.NA
    table = pd.DataFrame(rows, columns=REGIME_COLUMNS).astype({"firm": "boolean"})
    return table, pd.concat(curves, ignore_index=True)


def study_regimes(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    n_series: int = 1000,
    alpha: float = 0.05,
    min_fixed_symbols: int = 8,
    seed: int = 94,
    jobs: int = 1,
    cache_dir: str | Path | None = None,
) -> list[RegimeResult]:
    """Busca rupturas en los grafos guardados de cada metodo, con su ventana principal."""
    if isinstance(methods, str) or not methods:
        raise ValueError(f"methods debe ser una lista no vacia: {methods!r}")
    results = []
    for method in dict.fromkeys(methods):
        chain = _regime_chain(method, cache_dir)
        lift = lift_matrix(chain)
        logger.info(
            "%s: %d ventanas, minimo de monedas comunes %d",
            method,
            len(chain),
            lift.attrs["min_common"],
        )
        kwargs = {"alpha": alpha, "n_series": n_series, "seed": seed, "jobs": jobs}
        breaks, contrast = _method_breaks(method, lift, [g.n_edges for g in chain], **kwargs)
        common = pd.DataFrame(columns=REGIME_COLUMNS)
        fixed = set(observable_symbols(chain[0])).intersection(
            *(observable_symbols(graph) for graph in chain[1:])
        )
        if len(fixed) < min_fixed_symbols:
            logger.warning("%s: sin repeticion, solo %d monedas fijas", method, len(fixed))
        else:
            try:
                names = sorted(fixed)
                # Aristas de cada ventana entre las monedas fijas, para el umbral.
                counts = [
                    int(np.sum(g.lag[np.ix_(*[[g.symbols.index(s) for s in names]] * 2)] > 0))
                    for g in chain
                ]
                common, _ = _method_breaks(
                    method,
                    lift_matrix(chain, symbols=names),
                    counts,
                    n_symbols=len(names),
                    **kwargs,
                )
            except ValueError as exc:
                logger.warning("%s: sin repeticion con monedas fijas: %s", method, exc)
        results.append(RegimeResult(method, REGIME_WINDOWS[method], breaks, common, contrast))
    return results


def write_regime_tables(result: RegimeResult, *, out_dir: str | Path = TABLES_DIR) -> list[Path]:
    """Escribe rupturas, repeticion con monedas fijas y curva de contraste en CSV."""
    tables = {
        "breaks": result.breaks,
        "breaks_common": result.common,
        "contrast": result.contrast,
    }
    return _write_tables(tables, result.window_months, out_dir, "Tabla de rupturas del grafo")


def regime_edge_counts(
    methods: Sequence[str] = WINDOW_METHODS, *, cache_dir: str | Path | None = None
) -> dict[str, list[int]]:
    """Numero de aristas de cada ventana de la cadena del estudio, por metodo."""
    return {m: [g.n_edges for g in _regime_chain(m, cache_dir)] for m in dict.fromkeys(methods)}


def calibrate_breaks(
    edge_counts: Mapping[str, Sequence[int]],
    *,
    n_series: int = 1000,
    alpha: float = 0.05,
    seed: int = 94,
    n_symbols: int = 40,
    jobs: int = 1,
) -> pd.DataFrame:
    """Falsas rupturas y aciertos por escenario, con series distintas de las del umbral."""
    rows = []
    for method, counts in edge_counts.items():
        for half_width in REGIME_HALF_WIDTHS[method]:
            kwargs = {"n_series": n_series, "n_symbols": n_symbols, "jobs": jobs}
            maxima = null_maxima(counts, half_width, seed=seed, **kwargs)
            threshold = _threshold(maxima, alpha)
            contrasts = _contrasts(
                counts,
                half_width,
                [*NULL_SCENARIOS, *BREAK_SCENARIOS],
                seed=seed + 1,
                **kwargs,
            )
            for scenario, curves in contrasts.items():
                found = [find_breaks(curve, half_width, threshold) for curve in curves]
                has_break = scenario in BREAK_SCENARIOS
                middle = len(counts) // 2
                near = [any(abs(c - middle) <= BREAK_TOLERANCE for c in cuts) for cuts in found]
                rows.append(
                    {
                        "method": method,
                        "window_months": REGIME_WINDOWS[method],
                        "half_width": half_width,
                        "main": half_width == REGIME_HALF_WIDTHS[method][0],
                        "scenario": scenario,
                        "has_break": has_break,
                        "n_windows": len(counts),
                        "n_series": n_series,
                        "threshold": threshold,
                        "pct_any_break": 100 * float(np.mean([bool(c) for c in found])),
                        "pct_near_break": 100 * float(np.mean(near)) if has_break else np.nan,
                        "mean_breaks": float(np.mean([len(c) for c in found])),
                    }
                )
            logger.info("Calibracion %s con semianchura %d hecha", method, half_width)
    return pd.DataFrame(rows)


def calibration_passes(
    table: pd.DataFrame, *, max_false_pct: float = CALIBRATION_MAX_FALSE_PCT
) -> bool:
    """Las falsas de la anchura principal no pasan de `max_false_pct` en ningun escenario."""
    false = table[table["main"] & ~table["has_break"]]
    return bool((false["pct_any_break"] <= max_false_pct).all())


def _write_breaks_table(table: pd.DataFrame, name: str, out_dir: str | Path, label: str) -> Path:
    """Escribe `stability_breaks_{name}.csv` y devuelve su ruta."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"stability_breaks_{name}.csv"
    table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    logger.info("%s: %s", label, path)
    return path


def write_calibration_table(table: pd.DataFrame, *, out_dir: str | Path = TABLES_DIR) -> Path:
    """Escribe `stability_breaks_calibration.csv` y devuelve su ruta."""
    return _write_breaks_table(table, "calibration", out_dir, "Tabla de calibracion de rupturas")


def planted_power(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    shares: Sequence[float] = POWER_SHARES,
    n_plants: int = 200,
    n_series: int = 1000,
    alpha: float = 0.05,
    seed: int = 94,
    jobs: int = 1,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Parte de las rupturas plantadas en los grafos reales que detecta la anchura principal."""
    if isinstance(methods, str) or not methods:
        raise ValueError(f"methods debe ser una lista no vacia: {methods!r}")
    if n_plants < 1 or not shares or not all(0 < share <= 1 for share in shares):
        raise ValueError(f"n_plants >= 1 y shares en (0, 1]: {n_plants}, {shares}")
    rows = []
    for method in dict.fromkeys(methods):
        chain = _regime_chain(method, cache_dir)
        half_width = REGIME_HALF_WIDTHS[method][0]
        # El mismo umbral que `study_regimes`.
        maxima = null_maxima(
            [g.n_edges for g in chain], half_width, n_series=n_series, seed=seed, jobs=jobs
        )
        threshold = _threshold(maxima, alpha)
        seen, edge = presence_tensors(chain)
        for number, share in enumerate(shares):
            detected, failed = 0, 0
            peaks, touched = [], []
            for plant in range(n_plants):
                rng = np.random.default_rng(
                    [seed, list(REGIME_WINDOWS).index(method), number, plant]
                )
                cut = int(rng.integers(half_width, len(chain) - half_width + 1))
                # Sin fuga: descriptivo; los dos lados solo eligen que monedas intercambiar.
                both = np.flatnonzero(
                    seen[cut - half_width : cut].any(axis=0)
                    & seen[cut : cut + half_width].any(axis=0)
                )
                coins = rng.choice(both, max(2, round(share * len(both))), replace=False)
                # Solo el tramo que mira el detector en el corte.
                after = edge[cut : cut + half_width].sum(axis=0)
                inside = np.isin(np.arange(len(after)), coins)
                touched.append(after[inside[:, None] | inside[None, :]].sum() / after.sum())
                planted = plant_break(seen, edge, cut, coins, rng=rng)
                try:
                    contrast = change_contrast(tensor_lift(*planted), half_width)
                except ValueError:
                    failed += 1
                    continue
                found = find_breaks(contrast, half_width, threshold)
                detected += any(abs(c - cut) <= BREAK_TOLERANCE for c in found)
                peaks.append(contrast[cut - half_width])
            rows.append(
                {
                    "method": method,
                    "window_months": REGIME_WINDOWS[method],
                    "half_width": half_width,
                    "share_symbols": share,
                    "share_edges": float(np.mean(touched)),
                    "n_plants": n_plants,
                    "threshold": threshold,
                    "pct_detected": 100 * detected / n_plants,
                    "median_contrast": float(np.median(peaks)) if peaks else np.nan,
                    "n_failed": failed,
                }
            )
        logger.info("Rupturas plantadas en %s hechas", method)
    return pd.DataFrame(rows, columns=POWER_COLUMNS)


def write_power_table(table: pd.DataFrame, *, out_dir: str | Path = TABLES_DIR) -> Path:
    """Escribe `stability_breaks_power.csv` y devuelve su ruta."""
    return _write_breaks_table(table, "power", out_dir, "Tabla de rupturas plantadas")
