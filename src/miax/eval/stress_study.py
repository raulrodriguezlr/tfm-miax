"""Grafo en semanas de estres frente a semanas de calma cercanas en el tiempo (MIAX-096).

De cada trio de semanas seguidas salen una de estres y una de calma. El azar intercambia esas dos,
asi la deriva no se confunde con el estres.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR
from miax.eval.graph_windows import WINDOW_METHODS, window_fold
from miax.eval.split_graphs import (
    DEFAULT_JOBS,
    SPLITS_DIR,
    Block,
    block_rows,
    build_split_graphs,
    load_split_graph,
    week_blocks,
)
from miax.features.resample import horizon_returns_from_cache
from miax.graph.contract import FoldGraph
from miax.graph.network import graph_metrics
from miax.graph.regimes import plant_break
from miax.graph.stability import align_common, graph_similarity, observable_symbols
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe, to_ms
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

GROUP = "stress"
# Anno: (fin exclusivo de la ventana, meses). Sin fuga: ninguna toca 2026 (reserva, D-37).
YEAR_WINDOWS = {
    2021: ("2022-01-01", 9),
    2022: ("2023-01-01", 12),
    2023: ("2024-01-01", 12),
    2024: ("2025-01-01", 12),
    2025: ("2026-01-01", 12),
}
# Solo para comprobar la clasificacion de las semanas; no entran en ningun calculo.
KNOWN_CRISES = {
    "2021-05-19": "caida de mayo",
    "2022-05-09": "LUNA",
    "2022-06-13": "Celsius",
    "2022-11-08": "FTX",
    "2023-03-10": "USDC/SVB",
    "2024-08-05": "yen",
    "2025-10-10": "liquidaciones",
}
DEFAULT_GROUP_SIZE = 3
DEFAULT_N_SPLITS = 20
DEFAULT_SEED = 96
DEFAULT_MIN_COINS = 5
DEFAULT_N_COMBOS = 10_000
DEFAULT_POWER_COMBOS = 2_000
DEFAULT_ALPHA = 0.05
DEFAULT_SHARES = (0.0, 0.10, 0.25, 0.50, 1.0)
DEFAULT_N_REPS = 500
# Regla fijada antes de mirar: con `p > alpha`, deteccion minima con esa parte de monedas cambiadas.
RULE_SHARE = 0.25
RULE_MIN_DETECTION = 80.0
# Limite de falsas de la potencia, en %.
MAX_FALSE_DETECTION = 10.0
PRIMARY = "jaccard_excess"
SENSITIVITY = "jaccard_excess_degree"
SECONDARY = ("n_relations", "mean_abs_corr", "gini_out")
_REAL = ("stress", "calm")

WEEK_COLUMNS = ["year", "block_start", "volatility", "state", "crisis"]
CONTRAST_COLUMNS = [
    "method",
    "measure",
    "kind",
    "n_years",
    "observed",
    "null_mean",
    "ratio",
    "p_value",
    "limit",
    "detected_25",
    "n_splits",
    "n_combos",
    "verdict",
]
EDGE_COLUMNS = ["method", "only_in", "source", "target", "n_years", "n_years_both_coins"]
POWER_COLUMNS = ["method", "share", "n_reps", "n_plant_splits", "n_null_splits", "pct_detected"]

Pairs = Mapping[int, Sequence[tuple[FoldGraph, FoldGraph]]]


@dataclass(frozen=True)
class YearWeeks:
    """Semanas de un anno: volatilidad de mercado, clasificacion y retornos de 5 min."""

    end: pd.Timestamp
    months: int
    returns_5m: pd.DataFrame
    volatility: pd.Series
    stress: list[Block]
    calm: list[Block]


@dataclass(frozen=True)
class StressResult:
    """Las cinco tablas del contraste; con `--power` las cuatro primeras quedan vacias."""

    weeks: pd.DataFrame
    contrast: pd.DataFrame
    years: pd.DataFrame
    edges: pd.DataFrame
    power: pd.DataFrame


def weekly_market_volatility(
    returns_5m: pd.DataFrame, blocks: Sequence[Block], *, min_coins: int = DEFAULT_MIN_COINS
) -> pd.Series:
    """Raiz de la media de cuadrados del retorno de mercado a 5 min de cada bloque.

    El mercado es la media de las monedas validas (minimo `min_coins`). Indice: inicio del bloque.
    """
    values = returns_5m.to_numpy(dtype="float64")
    valid = np.isfinite(values)
    count = valid.sum(axis=1)
    market = np.full(len(values), np.nan)
    enough = count >= min_coins
    market[enough] = np.where(valid, values, 0.0).sum(axis=1)[enough] / count[enough]
    result = {}
    for start, end in blocks:
        # Sin fuga: descriptivo; clasifica semanas ya pasadas con sus propias filas.
        rows = market[block_rows(returns_5m.index, start, end)]
        rows = rows[np.isfinite(rows)]
        result[start] = float(np.sqrt(np.mean(rows**2))) if rows.size else np.nan
    return pd.Series(result, dtype="float64")


def stress_calm_blocks(
    volatility: pd.Series, *, group_size: int = DEFAULT_GROUP_SIZE
) -> tuple[list[Block], list[Block]]:
    """De cada grupo de semanas seguidas, la de mas volatilidad y la de menos; empates por fecha."""
    # Lo que no llena un grupo no entra. El par `i` de las dos listas sale del mismo grupo.
    if group_size < 2:
        raise ValueError(f"group_size debe ser >= 2: {group_size}")
    ordered = volatility.sort_index()
    stress: list[pd.Timestamp] = []
    calm: list[pd.Timestamp] = []
    for first in range(0, len(ordered) - group_size + 1, group_size):
        part = ordered.iloc[first : first + group_size].dropna()
        if len(part) < 2:
            raise ValueError(f"grupo de {ordered.index[first]:%Y-%m-%d}: menos de 2 semanas")
        ranked = part.sort_values(kind="stable").index
        stress.append(ranked[-1])
        calm.append(ranked[0])
    if not stress:
        raise ValueError(f"{len(ordered)} semanas no llenan un grupo de {group_size}")
    week = pd.Timedelta(days=7)
    return [(s, s + week) for s in stress], [(s, s + week) for s in calm]


def random_splits(
    stress: Sequence[Block],
    calm: Sequence[Block],
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    seed: int = DEFAULT_SEED,
) -> list[tuple[list[Block], list[Block]]]:
    """Repartos distintos del real que intercambian al azar las semanas de cada grupo."""
    # Un reparto y su complementario cuentan como uno. Los primeros no cambian al pedir mas.
    if n_splits < 1:
        raise ValueError(f"n_splits debe ser >= 1: {n_splits}")
    if not stress or len(stress) != len(calm):
        raise ValueError("stress y calm deben tener las mismas semanas, al menos una")
    pairs = list(zip(sorted(stress), sorted(calm), strict=True))

    def key(a: Sequence[Block], b: Sequence[Block]) -> frozenset:
        return frozenset({frozenset(a), frozenset(b)})

    seen = {key(stress, calm)}
    rng = np.random.default_rng([seed, pairs[0][0][0].year])
    found: list[tuple[list[Block], list[Block]]] = []
    for _ in range(1000 * n_splits):
        flips = rng.integers(2, size=len(pairs))
        first = [pair[flip] for pair, flip in zip(pairs, flips, strict=True)]
        second = [pair[1 - flip] for pair, flip in zip(pairs, flips, strict=True)]
        if key(first, second) in seen:
            continue
        seen.add(key(first, second))
        found.append((sorted(first), sorted(second)))
        if len(found) == n_splits:
            return found
    raise ValueError(f"no salen {n_splits} repartos distintos con {len(pairs)} grupos")


def year_weeks(
    year: int,
    *,
    universe: pd.DataFrame,
    group_size: int = DEFAULT_GROUP_SIZE,
    base_dir: str | Path = DEFAULT_BASE_DIR,
) -> YearWeeks:
    """Monta la ventana del anno y clasifica sus semanas sin mirar ningun grafo."""
    text, months = YEAR_WINDOWS[year]
    end = pd.Timestamp(text, tz="UTC")
    fold = window_fold(end, window_months=months, universe=universe, base_dir=base_dir)
    # Sin fuga: solo filas de la ventana [train_start, test_start).
    returns_5m = horizon_returns_from_cache(
        fold.kept, "5m", to_ms(fold.train_start), to_ms(fold.test_start), base_dir=base_dir
    )
    volatility = weekly_market_volatility(returns_5m, week_blocks(fold.train_start, end))
    stress, calm = stress_calm_blocks(volatility, group_size=group_size)
    return YearWeeks(end, months, returns_5m, volatility, stress, calm)


def _split_names(index: int) -> tuple[str, str]:
    """Nombres de las dos mitades del reparto al azar `index`."""
    return f"r{index:02d}a", f"r{index:02d}b"


def build_stress_graphs(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    jobs: int = DEFAULT_JOBS,
    rebuild: bool = False,
    only: str | None = None,
    universe: pd.DataFrame | None = None,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    root: str | Path = SPLITS_DIR,
) -> pd.DataFrame:
    """Estima y guarda estres, calma y los repartos al azar de cada anno; da su estado."""
    if only not in (None, "random", "real"):
        raise ValueError(f"only debe ser 'random' o 'real': {only!r}")
    frame = load_universe() if universe is None else universe
    windows: dict[pd.Timestamp, int] = {}
    splits: dict[pd.Timestamp, dict[str, list[Block]]] = {}
    for year in YEAR_WINDOWS:
        weeks = year_weeks(year, universe=frame, base_dir=base_dir)
        named: dict[str, list[Block]] = {}
        if only != "random":
            named.update(stress=weeks.stress, calm=weeks.calm)
        if only != "real":
            for i, halves in enumerate(random_splits(weeks.stress, weeks.calm, n_splits=n_splits)):
                named.update(zip(_split_names(i), halves, strict=True))
        windows[weeks.end], splits[weeks.end] = weeks.months, named
        del weeks  # no retener los retornos de un anno mientras se estima
    return build_split_graphs(
        GROUP,
        windows,
        splits,
        methods=methods,
        universe=frame,
        jobs=jobs,
        rebuild=rebuild,
        base_dir=base_dir,
        root=root,
    )


def graph_measures(graph: FoldGraph) -> dict[str, float]:
    """Relaciones antes de podar, fuerza media `|corr|` y gini de la fuerza de salida."""
    linked = graph.lag > 0
    metrics = graph_metrics(graph.to_edges(), observable_symbols(graph))
    return {
        # PCMCI no poda (D-77): sus aristas guardadas son las de antes de podar.
        "n_relations": float(graph.params.get("n_edges_raw", graph.n_edges)),
        "mean_abs_corr": float(np.abs(graph.corr[linked]).mean()) if linked.any() else np.nan,
        "gini_out": float(metrics["gini_out_strength"]),
    }


def _warn_non_finite(values: np.ndarray, label: str) -> None:
    """Avisa de los repartos al azar sin medida y da los finitos de cada anno."""
    finite = np.isfinite(values).sum(axis=1)
    if (finite < values.shape[1]).any():
        logger.warning(
            "Azar de %s con NaN: repartos finitos por anno %s de %d",
            label,
            finite.tolist(),
            values.shape[1],
        )


def _null_means(
    values: np.ndarray,
    *,
    n_combos: int,
    rng: np.random.Generator,
    flip: bool = False,
    label: str | None = None,
) -> np.ndarray:
    """Medias entre annos tomando un reparto al azar por anno de `values` (annos x repartos).

    Con `flip` cambia ademas el signo al azar: el orden de las dos mitades es arbitrario. Con
    `label` avisa de los `NaN`.
    """
    if label is not None:
        _warn_non_finite(values, label)
    total = np.zeros((n_combos, len(values)))
    for k, row in enumerate(values):
        finite = row[np.isfinite(row)]
        if not finite.size:
            return np.full(n_combos, np.nan)
        total[:, k] = finite[rng.integers(finite.size, size=n_combos)]
    if flip:
        total *= rng.choice((-1.0, 1.0), size=total.shape)
    return total.mean(axis=1)


def _low_p(observed: float, null: np.ndarray) -> float:
    """P a una cola: `(1 + #{T0 <= T}) / (N + 1)`."""
    if not np.isfinite(observed) or not np.isfinite(null).all():
        return float("nan")
    return float((1 + np.count_nonzero(null <= observed + 1e-12)) / (len(null) + 1))


def _swap_coins(a: FoldGraph, b: FoldGraph, share: float, rng: np.random.Generator) -> FoldGraph:
    """`b` con una parte `share` de las monedas comunes con `a` intercambiadas en un ciclo."""
    common = align_common(a, b)[0]
    n_coins = max(2, round(share * len(common)))
    position = {s: i for i, s in enumerate(b.symbols)}
    coins = [position[s] for s in rng.choice(common, size=n_coins, replace=False)]
    _, edge = plant_break(np.ones((2, b.n_nodes)), np.stack([b.lag, b.lag]), 1, coins, rng=rng)
    return replace(b, lag=edge[1])


def planted_power(
    pairs: Pairs,
    *,
    shares: Sequence[float] = DEFAULT_SHARES,
    n_reps: int = DEFAULT_N_REPS,
    n_combos: int = DEFAULT_POWER_COMBOS,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Parte de las repeticiones con `p <= alpha` al plantar un cambio en repartos al azar.

    Cada repeticion planta en un reparto por anno y usa los demas como azar; con 0 salen las falsas.
    """
    if not pairs or any(len(p) < 2 for p in pairs.values()):
        raise ValueError("hacen falta al menos 2 repartos al azar por anno")
    rng = np.random.default_rng(seed)
    years = sorted(pairs)
    n_splits = min(len(pairs[y]) for y in years)
    plain = np.array(
        [[graph_similarity(a, b)[PRIMARY] for a, b in pairs[y][:n_splits]] for y in years]
    )
    _warn_non_finite(plain, "la potencia")
    rows = []
    for share in shares:
        detected = 0
        for _ in range(n_reps):
            chosen = rng.integers(n_splits, size=len(years))
            others = np.array([np.delete(row, i) for row, i in zip(plain, chosen, strict=True)])
            null = _null_means(others, n_combos=n_combos, rng=rng)
            values = []
            for k, (year, i) in enumerate(zip(years, chosen, strict=True)):
                if share == 0:
                    values.append(plain[k, i])
                    continue
                first, second = pairs[year][i]
                if rng.integers(2):
                    first, second = second, first
                swapped = _swap_coins(first, second, share, rng)
                values.append(graph_similarity(first, swapped)[PRIMARY])
            p = _low_p(float(np.mean(values)), null)
            detected += bool(p <= alpha)
        pct = 100 * detected / n_reps
        if share == 0 and pct > MAX_FALSE_DETECTION:
            logger.warning("Falsas %.1f %%, por encima del %.0f %%", pct, MAX_FALSE_DETECTION)
        rows.append(
            {
                "share": share,
                "n_reps": n_reps,
                "n_plant_splits": n_splits,
                "n_null_splits": n_splits - 1,
                "pct_detected": pct,
            }
        )
    return pd.DataFrame(rows)


def verdict(p_value: float, detected_25: float, *, alpha: float = DEFAULT_ALPHA) -> str:
    """La regla fijada antes de mirar."""
    if not np.isfinite(p_value):
        return "sin medida"
    if p_value <= alpha:
        return "el mapa cambia entre estres y calma"
    if detected_25 >= RULE_MIN_DETECTION:
        return "no se ve diferencia; un cambio del 25 % se habria visto"
    return "no concluyente"


def _contrast_rows(
    method: str,
    real: Mapping[int, tuple[FoldGraph, FoldGraph]],
    null: Pairs,
    detected_25: float,
    *,
    n_combos: int,
    alpha: float,
    seed: int,
) -> list[dict[str, object]]:
    """Filas del contraste de un metodo: principal, sensibilidad y secundarias."""
    years = sorted(real)
    rng = np.random.default_rng(seed)
    similar = {y: graph_similarity(*real[y]) for y in years}
    random = {y: [graph_similarity(a, b) for a, b in null[y]] for y in years}
    measured = {y: [graph_measures(g) for g in real[y]] for y in years}
    halves = {y: [(graph_measures(a), graph_measures(b)) for a, b in null[y]] for y in years}
    base = {
        "method": method,
        "n_years": len(years),
        "n_splits": min(len(null[y]) for y in years),
        "n_combos": n_combos,
    }
    rows = []
    for measure, kind in ((PRIMARY, "principal"), (SENSITIVITY, "sensibilidad")):
        observed = float(np.mean([similar[y][measure] for y in years]))
        values = np.array([[r[measure] for r in random[y]] for y in years])
        draws = _null_means(values, n_combos=n_combos, rng=rng, label=f"{method} {measure}")
        p = _low_p(observed, draws)
        mean = float(draws.mean())
        row = {
            **base,
            "measure": measure,
            "kind": kind,
            "observed": observed,
            "null_mean": mean,
            "ratio": observed / mean if mean > 0 else np.nan,
            "p_value": p,
            "limit": alpha,
        }
        if kind == "principal":
            row.update(detected_25=detected_25, verdict=verdict(p, detected_25, alpha=alpha))
        rows.append(row)
    for measure in SECONDARY:
        stress = np.array([measured[y][0][measure] for y in years])
        calm = np.array([measured[y][1][measure] for y in years])
        observed = float(np.mean(stress - calm))
        values = np.array([[a[measure] - b[measure] for a, b in halves[y]] for y in years])
        draws = _null_means(
            values, n_combos=n_combos, rng=rng, flip=True, label=f"{method} {measure}"
        )
        p = np.nan
        if np.isfinite(observed) and np.isfinite(draws).all():
            extreme = np.count_nonzero(np.abs(draws) >= abs(observed) - 1e-12)
            p = (1 + extreme) / (n_combos + 1)
        rows.append(
            {
                **base,
                "measure": measure,
                "kind": "secundaria",
                "observed": observed,
                "null_mean": float(draws.mean()),
                "ratio": float(stress.mean() / calm.mean()) if calm.mean() else np.nan,
                "p_value": p,
                "limit": alpha / len(SECONDARY),
            }
        )
    return rows


def _mean_correlation(returns: pd.DataFrame, blocks: Sequence[Block]) -> float:
    """Correlacion simultanea media entre monedas en las filas de `blocks`."""
    inside = np.zeros(len(returns), dtype=bool)
    for start, end in blocks:
        inside |= block_rows(returns.index, start, end)
    # Sin fuga: descriptivo, no alimenta ningun modelo.
    corr = returns.loc[inside].corr().to_numpy()
    return float(np.nanmean(corr[~np.eye(len(corr), dtype=bool)]))


def _year_row(
    method: str,
    year: int,
    real: tuple[FoldGraph, FoldGraph],
    null: Sequence[tuple[FoldGraph, FoldGraph]],
    weeks: YearWeeks,
) -> dict[str, object]:
    """Fila de un anno: parecido, medidas de cada estado y contexto."""
    similar = graph_similarity(*real)
    row: dict[str, object] = {
        "method": method,
        "year": year,
        "n_common": similar["n_common"],
        PRIMARY: similar[PRIMARY],
        SENSITIVITY: similar[SENSITIVITY],
        f"null_{PRIMARY}": float(np.nanmean([graph_similarity(a, b)[PRIMARY] for a, b in null])),
    }
    for state, graph, blocks in zip(_REAL, real, (weeks.stress, weeks.calm), strict=True):
        row.update({f"{k}_{state}": v for k, v in graph_measures(graph).items()})
        row[f"raw_corr_{state}"] = _mean_correlation(weeks.returns_5m, blocks)
        row[f"volatility_{state}"] = float(weeks.volatility[[s for s, _ in blocks]].mean())
    row["volatility_ratio"] = row["volatility_stress"] / row["volatility_calm"]
    return row


def _edge_rows(
    method: str, real: Mapping[int, tuple[FoldGraph, FoldGraph]]
) -> list[dict[str, object]]:
    """Parejas presentes en un estado y no en el otro, con en cuantos annos pasa."""
    counts: dict[tuple[str, str, str], int] = {}
    coins: list[set[str]] = []
    for stress, calm in real.values():
        common, ix_stress, ix_calm = align_common(stress, calm)
        coins.append(set(common))
        linked = (stress.lag[ix_stress] > 0, calm.lag[ix_calm] > 0)
        for state, only in zip(_REAL, (linked[0] & ~linked[1], linked[1] & ~linked[0])):
            for i, j in np.argwhere(only):
                key = (state, common[i], common[j])
                counts[key] = counts.get(key, 0) + 1
    rows = [
        {
            "method": method,
            "only_in": state,
            "source": source,
            "target": target,
            "n_years": n,
            "n_years_both_coins": sum(source in c and target in c for c in coins),
        }
        for (state, source, target), n in counts.items()
    ]
    return sorted(rows, key=lambda r: (r["only_in"], -r["n_years"], r["source"], r["target"]))


def week_table(weeks: Mapping[int, YearWeeks]) -> pd.DataFrame:
    """Todas las semanas con su volatilidad, su estado y la crisis conocida que caiga en ellas."""
    rows = []
    for year, data in weeks.items():
        stress = {s for s, _ in data.stress}
        calm = {s for s, _ in data.calm}
        for start, value in data.volatility.items():
            crises = [
                name
                for day, name in KNOWN_CRISES.items()
                if start <= pd.Timestamp(day, tz="UTC") < start + pd.Timedelta(days=7)
            ]
            rows.append(
                {
                    "year": year,
                    "block_start": f"{start:%Y-%m-%d}",
                    "volatility": value,
                    "state": "stress" if start in stress else "calm" if start in calm else "",
                    "crisis": ";".join(crises),
                }
            )
    return pd.DataFrame(rows, columns=WEEK_COLUMNS)


def _load_pair(
    method: str,
    end: pd.Timestamp,
    months: int,
    names: tuple[str, str],
    blocks: tuple[Sequence[Block], Sequence[Block]],
    universe: pd.DataFrame,
    root: str | Path,
) -> tuple[FoldGraph, FoldGraph]:
    """Los dos grafos guardados de un reparto."""
    a, b = (
        load_split_graph(
            GROUP,
            name,
            end,
            method,
            blocks=part,
            window_months=months,
            universe=universe,
            root=root,
        )
        for name, part in zip(names, blocks, strict=True)
    )
    return a, b


def study_stress(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    power_only: bool = False,
    n_reps: int = DEFAULT_N_REPS,
    n_combos: int = DEFAULT_N_COMBOS,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
    universe: pd.DataFrame | None = None,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    root: str | Path = SPLITS_DIR,
) -> StressResult:
    """Potencia y contraste con los grafos guardados; `power_only` solo lee repartos al azar."""
    frame = load_universe() if universe is None else universe
    weeks: dict[int, YearWeeks] = {}
    halves: dict[int, list] = {}
    # Las semanas salen de la volatilidad: hacen falta tambien para comprobar lo guardado.
    for year in YEAR_WINDOWS:
        weeks[year] = year_weeks(year, universe=frame, base_dir=base_dir)
        halves[year] = random_splits(weeks[year].stress, weeks[year].calm, n_splits=n_splits)
    contrast, years, edges, power = [], [], [], []
    for method in dict.fromkeys(methods):
        null = {
            year: [
                _load_pair(
                    method,
                    data.end,
                    data.months,
                    _split_names(i),
                    halves[year][i],
                    frame,
                    root,
                )
                for i in range(n_splits)
            ]
            for year, data in weeks.items()
        }
        # La potencia se calcula antes de leer los grafos reales y solo con los del azar.
        table = planted_power(null, n_reps=n_reps, alpha=alpha, seed=seed)
        power.append(table.assign(method=method))
        if power_only:
            continue
        real = {
            year: _load_pair(
                method, data.end, data.months, _REAL, (data.stress, data.calm), frame, root
            )
            for year, data in weeks.items()
        }
        detected = float(table.loc[table["share"] == RULE_SHARE, "pct_detected"].iloc[0])
        contrast.extend(
            _contrast_rows(method, real, null, detected, n_combos=n_combos, alpha=alpha, seed=seed)
        )
        years.extend(_year_row(method, y, real[y], null[y], weeks[y]) for y in weeks)
        edges.extend(_edge_rows(method, real))
    return StressResult(
        week_table({} if power_only else weeks),
        pd.DataFrame(contrast, columns=CONTRAST_COLUMNS),
        pd.DataFrame(years),
        pd.DataFrame(edges, columns=EDGE_COLUMNS),
        pd.concat(power, ignore_index=True)[POWER_COLUMNS],
    )


def write_stress_tables(result: StressResult, *, out_dir: str | Path = TABLES_DIR) -> list[Path]:
    """Escribe en `stress_{nombre}.csv` las tablas con filas y devuelve sus rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "weeks": result.weeks,
        "contrast": result.contrast,
        "years": result.years,
        "edges": result.edges,
        "power": result.power,
    }
    paths = []
    for name, table in tables.items():
        if table.empty:
            continue
        path = directory / f"stress_{name}.csv"
        table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
        logger.info("Tabla de estres: %s", path)
        paths.append(path)
    return paths
