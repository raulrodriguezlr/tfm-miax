"""Estabilidad de los grafos por ventana segun la categoria de la moneda (MIAX-095).

Compara ventanas separadas justo su largo (sin datos compartidos) sobre los grafos ya guardados.
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR
from miax.eval.graph_windows import DEFAULT_WINDOW_MONTHS, WINDOW_METHODS, load_window_graphs
from miax.graph.contract import FoldGraph
from miax.graph.stability import coin_overlap
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

# Desde aqui hay entre 5 y 10 memecoins por trimestre.
DEFAULT_FIRST_START = "2024-04-01"
DEFAULT_PAIR = ("l1", "meme")
DEFAULT_N_BOOT = 2000
DEFAULT_SEED = 95
# Por debajo de esto una categoria se muestra sin intervalo.
MIN_SYMBOLS = 4
MIN_EDGES = 20
# Cobertura: series inventadas, exceso comun, efecto propio de cada moneda y limite de falsos.
DEFAULT_DELTAS = (0.0, 0.05, 0.10, 0.20)
DEFAULT_N_SERIES = 500
DEFAULT_BASE_EXCESS = 0.15
DEFAULT_COIN_SD = 0.75
MAX_FALSE_PCT = 10.0
# Desviacion (en logit) del choque comun a un grupo; el limite de falsos se exige hasta la segunda.
DEFAULT_SHOCKS = (0.0, 0.5, 1.0)
MAX_CHECKED_SHOCK = 0.5
# Series y pasos de biseccion con los que se ajusta la persistencia de los datos inventados.
_CALIBRATION_SERIES = 200
_CALIBRATION_STEPS = 20

# `jaccard_excess` decide; `overlap_kappa` es el contraste que no depende de si `n_a != n_b`.
MEASURES = ("jaccard_excess", "overlap_kappa")
# Columnas del contraste de `overlap_kappa`: las de `jaccard_excess` van sin prefijo.
_PREFIX = {"jaccard_excess": "", "overlap_kappa": "kappa_"}
_TOTALS = ["n_a", "n_b", "n_shared", "expected_shared", "max_shared"]
ROW_COLUMNS = [
    "method",
    "end_a",
    "end_b",
    "symbol",
    "category",
    *_TOTALS,
    "cells",
]
CATEGORY_COLUMNS = [
    "method",
    "category",
    "n_symbols",
    "n_coin_dates",
    "n_edges_a",
    "n_edges_b",
    "n_shared",
    "retention",
    "jaccard",
    "jaccard_chance",
    "jaccard_excess",
    "ci_low",
    "ci_high",
    "wide_ci_low",
    "wide_ci_high",
    "overlap_kappa",
    "kappa_ci_low",
    "kappa_ci_high",
    "kappa_wide_ci_low",
    "kappa_wide_ci_high",
    "few",
]
CONTRAST_COLUMNS = [
    "method",
    "category_a",
    "category_b",
    "excess_a",
    "excess_b",
    "difference",
    "ci_low",
    "ci_high",
    "ci_width",
    "wide_ci_low",
    "wide_ci_high",
    "wide_ci_width",
    "wide_verdict",
    "few",
    "firm",
    "verdict",
    "kappa_a",
    "kappa_b",
    "kappa_difference",
    "kappa_ci_low",
    "kappa_ci_high",
    "kappa_ci_width",
    "kappa_wide_ci_low",
    "kappa_wide_ci_high",
    "kappa_wide_ci_width",
    "kappa_wide_verdict",
    "kappa_verdict",
]
COVERAGE_COLUMNS = [
    "method",
    "measure",
    "shock",
    "delta",
    "n_series",
    "n_symbols_a",
    "n_symbols_b",
    "n_dates",
    "n_edges_group_a",
    "n_edges_group_b",
    "true_a",
    "true_b",
    "true_difference",
    "coin_sd",
    "coin_measure_sd",
    "pct_excludes_zero",
    "pct_detected",
    "median_ci_width",
    "pct_excludes_zero_both",
    "pct_detected_both",
    "median_wide_ci_width",
    "few",
    "passed",
]


@dataclass(frozen=True)
class CategoryResult:
    """Tabla por categoria y contraste entre dos, del tramo principal y del periodo entero."""

    table: pd.DataFrame
    contrast: pd.DataFrame


def _key(text: str) -> int:
    """Entero estable de un texto, para derivar semillas."""
    return zlib.crc32(text.encode())


def universe_categories(
    universe: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, str]:
    """Categoria de cada moneda en los periodos que tocan `[start, end)`; `ValueError` si cambia."""
    # Sin fuga: la categoria es una etiqueta estatica por activo, no usa precios.
    inside = universe[(universe["period_end"] > start) & (universe["period_start"] < end)]
    pairs = inside[["symbol", "category"]].drop_duplicates()
    changed = sorted(pairs.loc[pairs["symbol"].duplicated(), "symbol"].unique())
    if changed:
        raise ValueError(f"monedas con mas de una categoria en el periodo: {', '.join(changed)}")
    return dict(zip(pairs["symbol"], pairs["category"], strict=True))


def coin_date_overlaps(
    graphs: Sequence[FoldGraph],
    categories: Mapping[str, str],
    *,
    side: str = "in",
    first_start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Una fila por moneda y pareja de ventanas separadas su largo, desde `first_start`."""
    first = None
    if first_start is not None:
        first = pd.Timestamp(first_start)
        first = first.tz_localize("UTC") if first.tzinfo is None else first
    frames = []
    for method in dict.fromkeys(g.method for g in graphs):
        chain = sorted((g for g in graphs if g.method == method), key=lambda g: g.estimation_end)
        months = {g.params.get("window_months") for g in chain}
        if len(months) != 1 or None in months:
            raise ValueError(f"los grafos deben tener el mismo params['window_months']: {months}")
        gap = pd.DateOffset(months=months.pop())
        by_end = {g.estimation_end: g for g in chain}
        for a in chain:
            # Sin fuga: `b` empieza donde acaba `a`; es descriptivo y no comparten datos.
            b = by_end.get(a.estimation_end + gap)
            if b is None or (first is not None and a.estimation_start < first):
                continue
            rows = coin_overlap(a, b, side=side, categories=categories)
            unknown = sorted(set(rows["symbol"]) - set(categories))
            if unknown:
                raise ValueError(f"monedas sin categoria: {', '.join(unknown)}")
            rows = rows[rows["cells"] > 0].assign(
                method=method,
                end_a=a.estimation_end,
                end_b=b.estimation_end,
                category=lambda f: f["symbol"].map(categories),
                max_shared=lambda f: f[["n_a", "n_b"]].min(axis=1),
            )
            frames.append(rows[ROW_COLUMNS])
    if not frames:
        raise ValueError("no hay parejas de ventanas en el periodo pedido")
    return pd.concat(frames, ignore_index=True)


def _measures(totals: np.ndarray) -> dict[str, np.ndarray]:
    """Retencion, Jaccard, azar, exceso y kappa de sumas `(..., 5)` en el orden de `_TOTALS`."""
    n_a, n_b, shared, expected, most = np.moveaxis(np.asarray(totals, dtype=float), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard = shared / (n_a + n_b - shared)
        chance = expected / (n_a + n_b - expected)
        # Sin margen sobre el azar (o redondeo) no hay kappa.
        room = np.where(most - expected > 1e-9, most - expected, np.nan)
        return {
            "retention": shared / n_a,
            "jaccard": jaccard,
            "jaccard_chance": chance,
            "jaccard_excess": (jaccard - chance) / (1 - chance),
            "overlap_kappa": (shared - expected) / room,
        }


def _bootstrap(totals: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Medidas de `n_boot` remuestreos de monedas enteras; `totals` es `(monedas, 5)`."""
    picked = rng.integers(len(totals), size=(n_boot, len(totals)))
    return _measures(totals[picked].sum(axis=1))


def _date_weights(n_dates: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Veces que sale cada fecha en `n_boot` remuestreos de bloques circulares de `block`."""
    starts = rng.integers(n_dates, size=(n_boot, -(-n_dates // block)))
    picked = ((starts[:, :, None] + np.arange(block)) % n_dates).reshape(n_boot, -1)[:, :n_dates]
    return (picked[:, :, None] == np.arange(n_dates)).sum(axis=1)


def _wide_bootstrap(
    cube: np.ndarray, weights: np.ndarray, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Medidas remuestreando monedas y fechas; `cube` es `(monedas, fechas, 5)`."""
    picked = rng.integers(len(cube), size=(len(weights), len(cube)))
    coins = (picked[:, :, None] == np.arange(len(cube))).sum(axis=1)
    return _measures(np.einsum("bc,bd,cdk->bk", coins, weights, cube, optimize=True))


def _date_cube(group: pd.DataFrame, dates: pd.Index) -> np.ndarray:
    """Sumas `(monedas, fechas, 5)`; una moneda sin datos en una fecha aporta 0."""
    symbols, coin = np.unique(group["symbol"].to_numpy(dtype=str), return_inverse=True)
    cube = np.zeros((len(symbols), len(dates), len(_TOTALS)))
    np.add.at(cube, (coin, dates.get_indexer(group["end_a"])), group[_TOTALS].to_numpy(float))
    return cube


def _interval(samples: np.ndarray) -> tuple[float, float]:
    """Intervalo al 95 % por percentiles; NaN si ninguna muestra es valida."""
    valid = samples[np.isfinite(samples)]
    if not len(valid):
        return np.nan, np.nan
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(low), float(high)


def _is_few(n_symbols: int, n_edges: int) -> bool:
    """Categoria con demasiado poco para dar un intervalo."""
    return n_symbols < MIN_SYMBOLS or n_edges < MIN_EDGES


def _summaries(
    rows: pd.DataFrame, n_boot: int, seed: int
) -> dict[tuple[str, str], tuple[dict[str, object], dict[str, np.ndarray], dict[str, np.ndarray]]]:
    """Fila y remuestreos (monedas; monedas y fechas) de cada `(metodo, categoria)`."""
    if n_boot < 1:
        raise ValueError(f"n_boot debe ser >= 1: {n_boot}")
    out = {}
    for method, of_method in rows.groupby("method", sort=True):
        dates = pd.Index(of_method["end_a"].unique()).sort_values()
        first = of_method.iloc[0]
        # El bloque mide lo que la ventana: la separacion entre las dos de cada pareja.
        block = 12 * (first["end_b"].year - first["end_a"].year)
        block += first["end_b"].month - first["end_a"].month
        # Mismos bloques de fechas para todas las categorias del metodo.
        weights = _date_weights(
            len(dates), block, n_boot, np.random.default_rng([seed, _key(method), _key("dates")])
        )
        for category, group in of_method.groupby("category", sort=True):
            # Todas las fechas de una moneda van juntas: no son independientes.
            totals = group.groupby("symbol")[_TOTALS].sum().to_numpy(dtype=float)
            sums = totals.sum(axis=0)
            few = _is_few(len(totals), int(sums[0]))
            key = [seed, _key(method), _key(category)]
            empty = dict.fromkeys(MEASURES, np.full(n_boot, np.nan))
            samples, wide = empty, empty
            if not few:
                samples = _bootstrap(totals, n_boot, np.random.default_rng(key))
                wide = _wide_bootstrap(
                    _date_cube(group, dates), weights, np.random.default_rng([*key, 1])
                )
            intervals = {
                f"{_PREFIX[name]}{kind}ci_{side}": value
                for kind, drawn in (("", samples), ("wide_", wide))
                for name in MEASURES
                for side, value in zip(("low", "high"), _interval(drawn[name]), strict=True)
            }
            row = {
                "method": method,
                "category": category,
                "n_symbols": len(totals),
                "n_coin_dates": len(group),
                "n_edges_a": int(sums[0]),
                "n_edges_b": int(sums[1]),
                "n_shared": int(sums[2]),
                **{name: float(value) for name, value in _measures(sums).items()},
                **intervals,
                "few": few,
            }
            out[method, category] = row, samples, wide
    return out


def category_stability(
    graphs: Sequence[FoldGraph],
    categories: Mapping[str, str],
    *,
    side: str = "in",
    first_start: str | pd.Timestamp | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Estabilidad por metodo y categoria, con sumas, e intervalo remuestreando monedas."""
    rows = coin_date_overlaps(graphs, categories, side=side, first_start=first_start)
    table = [row for row, *_ in _summaries(rows, n_boot, seed).values()]
    return pd.DataFrame(table, columns=CATEGORY_COLUMNS)


def _verdict(low: float, high: float) -> str:
    """Lectura fijada antes de mirar: el intervalo entero a un lado del 0, o nada."""
    if not np.isfinite(low):
        return "sin intervalo"
    if low > 0:
        return "mas estables"
    if high < 0:
        return "menos estables"
    return "no se ve diferencia"


def _is_firm(low: float, high: float, wide_low: float, wide_high: float) -> bool:
    """Los dos intervalos excluyen el 0 por el mismo lado."""
    return bool((low > 0 and wide_low > 0) or (high < 0 and wide_high < 0))


def _decide(low: float, high: float, wide_low: float, wide_high: float) -> str:
    """Regla de los dos intervalos; si solo el de monedas excluye el 0 es un indicio."""
    coins = _verdict(low, high)
    if low > 0 or high < 0:
        return coins if _is_firm(low, high, wide_low, wide_high) else "indicio, no concluyente"
    return coins


def category_contrast(
    graphs: Sequence[FoldGraph],
    categories: Mapping[str, str],
    *,
    side: str = "in",
    first_start: str | pd.Timestamp | None = None,
    pair: tuple[str, str] = DEFAULT_PAIR,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Exceso de la primera categoria de `pair` menos el de la segunda, con sus dos intervalos."""
    rows = coin_date_overlaps(graphs, categories, side=side, first_start=first_start)
    summaries = _summaries(rows, n_boot, seed)
    table = []
    for method in dict.fromkeys(rows["method"]):
        if (method, pair[0]) not in summaries or (method, pair[1]) not in summaries:
            logger.warning("%s: falta alguna categoria de %s, sin contraste", method, pair)
            continue
        (row_a, boot_a, wide_a), (row_b, boot_b, wide_b) = (
            summaries[method, category] for category in pair
        )
        row = {
            "method": method,
            "category_a": pair[0],
            "category_b": pair[1],
            "few": row_a["few"] or row_b["few"],
        }
        for name, label in zip(MEASURES, ("excess", "kappa"), strict=True):
            prefix = _PREFIX[name]
            low, high = _interval(boot_a[name] - boot_b[name])
            wide_low, wide_high = _interval(wide_a[name] - wide_b[name])
            if name == "jaccard_excess":
                row["firm"] = _is_firm(low, high, wide_low, wide_high)
            row |= {
                f"{label}_a": row_a[name],
                f"{label}_b": row_b[name],
                f"{prefix}difference": row_a[name] - row_b[name],
                f"{prefix}ci_low": low,
                f"{prefix}ci_high": high,
                f"{prefix}ci_width": high - low,
                f"{prefix}wide_ci_low": wide_low,
                f"{prefix}wide_ci_high": wide_high,
                f"{prefix}wide_ci_width": wide_high - wide_low,
                f"{prefix}wide_verdict": _verdict(wide_low, wide_high),
                f"{prefix}verdict": _decide(low, high, wide_low, wide_high),
            }
        table.append(row)
    return pd.DataFrame(table, columns=CONTRAST_COLUMNS)


def _load(
    methods: Sequence[str],
    window_months: int,
    cache_dir: str | Path | None,
    universe: pd.DataFrame | None,
) -> tuple[list[FoldGraph], dict[str, str]]:
    """Grafos guardados de los metodos pedidos y la categoria de sus monedas."""
    if isinstance(methods, str) or not methods:
        raise ValueError(f"methods debe ser una lista no vacia: {methods!r}")
    graphs = [
        graph
        for method in dict.fromkeys(methods)
        for graph in load_window_graphs(method, window_months=window_months, cache_dir=cache_dir)
    ]
    frame = load_universe() if universe is None else universe
    start = min(g.estimation_start for g in graphs)
    end = max(g.estimation_end for g in graphs)
    return graphs, universe_categories(frame, start, end)


def _day(start: str | pd.Timestamp | None) -> str | None:
    """Fecha `YYYY-MM-DD` del inicio del tramo; `None` en el periodo entero."""
    return None if start is None else f"{pd.Timestamp(start):%Y-%m-%d}"


def study_categories(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    first_start: str | pd.Timestamp = DEFAULT_FIRST_START,
    side: str = "in",
    cache_dir: str | Path | None = None,
    universe: pd.DataFrame | None = None,
) -> CategoryResult:
    """Tabla y contraste desde `first_start` (`main`, decide) y del periodo entero (`all`)."""
    graphs, categories = _load(methods, window_months, cache_dir, universe)
    tables, contrasts = [], []
    for period, start in (("main", first_start), ("all", None)):
        options = {"side": side, "first_start": start}
        for frames, function in ((tables, category_stability), (contrasts, category_contrast)):
            frame = function(graphs, categories, **options)
            frame.insert(0, "period", period)
            frame.insert(1, "side", side)
            frame.insert(2, "first_start", _day(start))
            frames.append(frame)
    return CategoryResult(
        pd.concat(tables, ignore_index=True), pd.concat(contrasts, ignore_index=True)
    )


def _shared_counts(
    coin: pd.DataFrame, noise: np.ndarray, shared: np.ndarray, rho: np.ndarray, window: int
) -> np.ndarray:
    """Aristas compartidas inventadas de una moneda, `(series, parejas)`.

    Cada candidata tiene una puntuacion fija y otra por mes; en la ventana salen las `n` mejores.
    """
    counts = np.zeros(rho.shape)
    pairs = coin[["month", "n_a", "n_b", "cells"]].to_numpy()
    for i, (start_a, n_a, n_b, cells) in enumerate(pairs):
        chosen = []
        # Dos ventanas sin meses comunes: solo las une la parte fija, con correlacion `rho`.
        for start, n_edges in ((start_a, n_a), (start_a + window, n_b)):
            own = noise[:, start : start + window, :cells].sum(axis=1) / np.sqrt(window)
            weight = rho[:, i, None]
            score = np.sqrt(weight) * shared[:, :cells] + np.sqrt(1 - weight) * own
            rank = score.argsort(axis=1).argsort(axis=1)
            chosen.append(rank >= cells - n_edges)
        counts[:, i] = (chosen[0] & chosen[1]).sum(axis=1)
    return counts


class _Invented:
    """Monedas inventadas de una categoria, con los recuentos reales de cada pareja."""

    def __init__(self, rows: pd.DataFrame, n_series: int, window: int, seed: Sequence[int]) -> None:
        self.window = window
        self.dates = pd.Index(rows["month"].unique()).sort_values()
        self.coins = [coin for _, coin in rows.groupby("symbol", sort=True)]
        self.draws = []
        for number, coin in enumerate(self.coins):
            rng = np.random.default_rng([*seed, number])
            pool = int(coin["cells"].max())
            months = int(coin["month"].max()) + 2 * window
            self.draws.append(
                (
                    rng.standard_normal((n_series, months, pool), dtype=np.float32),
                    rng.standard_normal((n_series, pool), dtype=np.float32),
                    rng.standard_normal(n_series),
                )
            )
        # Choque del grupo: media movil de `window` meses, comun a las fechas solapadas.
        rng = np.random.default_rng([*seed, 999983])
        draws = rng.standard_normal((n_series, int(rows["month"].max()) + window))
        moving = np.lib.stride_tricks.sliding_window_view(draws, window, axis=1)
        self.common = moving.sum(axis=2) / np.sqrt(window)

    def totals(
        self, mu: float, coin_sd: float, shock: float, dates: pd.Index | None = None
    ) -> np.ndarray:
        """Sumas `(series, monedas, fechas, 5)`.

        La persistencia es `logit(rho) = mu + coin_sd * moneda + shock * choque`.
        """
        dates = self.dates if dates is None else dates
        out = []
        for coin, (noise, shared, effect) in zip(self.coins, self.draws, strict=True):
            month = coin["month"].to_numpy()
            logit = mu + coin_sd * effect[:, None] + shock * self.common[:, month]
            rho = (1 / (1 + np.exp(-logit))).astype(np.float32)
            at = dates.get_indexer(month)
            fixed = coin[["n_a", "n_b", "expected_shared", "max_shared"]].to_numpy(float)
            totals = np.zeros((len(effect), len(dates), len(_TOTALS)))
            totals[:, at] = np.insert(fixed, 2, 0.0, axis=1)
            totals[:, at, 2] = _shared_counts(coin, noise, shared, rho, self.window)
            out.append(totals)
        return np.stack(out, axis=1)

    def pooled(self, mu: float, coin_sd: float, shock: float, measure: str) -> float:
        """Valor de `measure` con las monedas, las fechas y las series sumadas."""
        return float(_measures(self.totals(mu, coin_sd, shock).sum(axis=(0, 1, 2)))[measure])

    def calibrate(
        self, target: float, coin_sd: float, shock: float, measure: str = "jaccard_excess"
    ) -> float:
        """`mu` con el que `measure`, sumada en todas las series, es `target`."""
        low, high = -8.0, 8.0
        for _ in range(_CALIBRATION_STEPS):
            middle = (low + high) / 2
            value = self.pooled(middle, coin_sd, shock, measure)
            low, high = (middle, high) if value < target else (low, middle)
        return (low + high) / 2


def coverage_check(
    rows: pd.DataFrame,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    deltas: Sequence[float] = DEFAULT_DELTAS,
    shocks: Sequence[float] = DEFAULT_SHOCKS,
    n_series: int = DEFAULT_N_SERIES,
    base_excess: float = DEFAULT_BASE_EXCESS,
    coin_sd: float = DEFAULT_COIN_SD,
    pair: tuple[str, str] = DEFAULT_PAIR,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Falsos y detecciones del intervalo de monedas y de la regla de los dos, con datos inventados.

    De `rows` (de `coin_date_overlaps`) solo se usan recuentos; con choque comun o en
    `overlap_kappa` solo se mide el caso de igualdad.
    """
    if n_series < 1 or n_boot < 1 or coin_sd < 0 or any(s < 0 for s in shocks):
        raise ValueError(
            f"n_series y n_boot >= 1, coin_sd y shocks >= 0: {n_series}, {n_boot}, {coin_sd}"
        )
    if not all(0 < base_excess + d < 1 for d in (0.0, *deltas)):
        raise ValueError(f"base_excess + delta debe estar en (0, 1): {base_excess}, {deltas}")
    counts = rows[["method", "end_a", "symbol", "category", "n_a", "n_b", "cells"]]
    counts = counts.assign(
        expected_shared=counts["n_a"] * counts["n_b"] / counts["cells"],
        max_shared=counts[["n_a", "n_b"]].min(axis=1),
        month=12 * counts["end_a"].dt.year + counts["end_a"].dt.month,
    )
    table = []
    for method, of_method in counts.groupby("method", sort=False):
        of_method = of_method.assign(month=of_method["month"] - of_method["month"].min())
        groups = [of_method[of_method["category"] == category] for category in pair]
        if any(group.empty for group in groups):
            raise ValueError(f"{method}: falta alguna categoria de {pair}")
        fit, run = [], []
        for side, group in enumerate(groups):
            key = [seed, _key(method), side]
            fit.append(_Invented(group, _CALIBRATION_SERIES, window_months, [*key, 0]))
            run.append(_Invented(group, n_series, window_months, [*key, 1]))
        dates = pd.Index(of_method["month"].unique()).sort_values()
        for shock in shocks:
            mu_b = fit[1].calibrate(base_excess, coin_sd, shock)
            cube_b = run[1].totals(mu_b, coin_sd, shock, dates)
            kappa_b = fit[1].pooled(mu_b, coin_sd, shock, "overlap_kappa")
            cases = [
                ("jaccard_excess", delta, base_excess + delta)
                for delta in deltas
                if shock == 0 or delta == 0
            ]
            cases.append(("overlap_kappa", 0.0, kappa_b))
            for measure, delta, target in cases:
                mu_a = fit[0].calibrate(target, coin_sd, shock, measure)
                cube_a = run[0].totals(mu_a, coin_sd, shock, dates)
                cubes = (cube_a, cube_b)
                totals_a, totals_b = (cube.sum(axis=2) for cube in cubes)
                few = any(
                    _is_few(totals.shape[1], int(totals[0, :, 0].sum()))
                    for totals in (totals_a, totals_b)
                )
                excludes, detected, widths = 0, 0, []
                excludes_both, detected_both, wide_widths = 0, 0, []
                for series in range(n_series):
                    if few:
                        break
                    key = [seed, _key(method), series]
                    weights = _date_weights(
                        len(dates), window_months, n_boot, np.random.default_rng([*key, 2])
                    )
                    samples, wide = [], []
                    for side, (totals, cube) in enumerate(zip((totals_a, totals_b), cubes)):
                        rng = np.random.default_rng([*key, side])
                        samples.append(_bootstrap(totals[series], n_boot, rng)[measure])
                        rng = np.random.default_rng([*key, side, 1])
                        wide.append(_wide_bootstrap(cube[series], weights, rng)[measure])
                    low, high = _interval(samples[0] - samples[1])
                    wide_low, wide_high = _interval(wide[0] - wide[1])
                    firm = _is_firm(low, high, wide_low, wide_high)
                    excludes += low > 0 or high < 0
                    detected += low > 0
                    excludes_both += firm
                    detected_both += firm and low > 0
                    widths.append(high - low)
                    wide_widths.append(wide_high - wide_low)
                pct, pct_detected, pct_both, pct_detected_both = (
                    np.nan if few else 100 * count / n_series
                    for count in (excludes, detected, excludes_both, detected_both)
                )
                true_a, true_b = (
                    float(_measures(totals.sum(axis=(0, 1)))[measure])
                    for totals in (totals_a, totals_b)
                )
                # Con `n_a != n_b` no se comparte mas que el menor: hay un exceso maximo.
                if delta > 0 and true_a - true_b < delta - 0.01:
                    logger.warning(
                        "%s: los recuentos no dejan una diferencia de %.2f; se queda en %.3f",
                        method,
                        delta,
                        true_a - true_b,
                    )
                required = delta == 0 and shock <= MAX_CHECKED_SHOCK and not few
                table.append(
                    {
                        "method": method,
                        "measure": measure,
                        "shock": shock,
                        "delta": delta,
                        "n_series": n_series,
                        "n_symbols_a": totals_a.shape[1],
                        "n_symbols_b": totals_b.shape[1],
                        "n_dates": len(dates),
                        "n_edges_group_a": int(groups[0]["n_a"].sum()),
                        "n_edges_group_b": int(groups[1]["n_a"].sum()),
                        "true_a": true_a,
                        "true_b": true_b,
                        "true_difference": true_a - true_b,
                        "coin_sd": coin_sd,
                        # Dispersion entre monedas de la primera categoria, ruido incluido.
                        "coin_measure_sd": float(
                            np.nanstd(_measures(totals_a)[measure], axis=1).mean()
                        ),
                        "pct_excludes_zero": pct,
                        "pct_detected": pct_detected,
                        "median_ci_width": float(np.median(widths)) if widths else np.nan,
                        "pct_excludes_zero_both": pct_both,
                        "pct_detected_both": pct_detected_both,
                        "median_wide_ci_width": float(np.median(wide_widths))
                        if wide_widths
                        else np.nan,
                        "few": few,
                        "passed": bool(pct_both <= MAX_FALSE_PCT) if required else pd.NA,
                    }
                )
                logger.info(
                    "Cobertura de %s, %s, choque %.1f, diferencia %.2f hecha",
                    method,
                    measure,
                    shock,
                    delta,
                )
    return pd.DataFrame(table, columns=COVERAGE_COLUMNS)


def study_coverage(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    first_start: str | pd.Timestamp = DEFAULT_FIRST_START,
    side: str = "in",
    n_series: int = DEFAULT_N_SERIES,
    cache_dir: str | Path | None = None,
    universe: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """`coverage_check` con los recuentos de los grafos guardados del tramo principal."""
    graphs, categories = _load(methods, window_months, cache_dir, universe)
    rows = coin_date_overlaps(graphs, categories, side=side, first_start=first_start)
    table = coverage_check(rows, window_months=window_months, n_series=n_series)
    table.insert(0, "side", side)
    table.insert(1, "first_start", _day(first_start))
    return table


def _write(
    table: pd.DataFrame, name: str, window_months: int, side: str, out_dir: str | Path
) -> Path:
    """Escribe `stability_{name}_{ventana}m[_{side}].csv` (sin sufijo con `in`) y da su ruta."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    suffix = "" if side == "in" else f"_{side}"
    path = directory / f"stability_{name}_{window_months}m{suffix}.csv"
    table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    logger.info("Tabla de estabilidad por categoria: %s", path)
    return path


def write_category_tables(
    result: CategoryResult,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    out_dir: str | Path = TABLES_DIR,
) -> list[Path]:
    """Escribe la tabla por categoria y el contraste en CSV y devuelve sus rutas."""
    # El contraste puede quedar vacio: el lado se lee de la tabla por categoria.
    side = result.table["side"].iloc[0]
    return [
        _write(result.table, "categories", window_months, side, out_dir),
        _write(result.contrast, "category_contrast", window_months, side, out_dir),
    ]


def write_coverage_table(
    table: pd.DataFrame,
    *,
    window_months: int = DEFAULT_WINDOW_MONTHS,
    out_dir: str | Path = TABLES_DIR,
) -> Path:
    """Escribe `stability_categories_check_{ventana}m[_{side}].csv` y devuelve su ruta."""
    return _write(table, "categories_check", window_months, table["side"].iloc[0], out_dir)
