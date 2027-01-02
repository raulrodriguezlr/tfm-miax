"""Metrica agregada de estabilidad del grafo (MIAX-097).

Las mismas 24 semanas se parten en mitades seguidas (ruido mas cambio) e intercaladas (solo ruido).
El numero es `S = A / R`: parecido de las seguidas entre parecido de las intercaladas.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from miax.eval.beta_study import TABLES_DIR
from miax.eval.graph_windows import WINDOW_METHODS, estimation_params, load_window_graphs
from miax.eval.split_graphs import (
    DEFAULT_JOBS,
    SPLITS_DIR,
    Block,
    build_split_graphs,
    load_split_graph,
    week_blocks,
)
from miax.eval.stress_study import (
    DEFAULT_N_SPLITS as STRESS_N_SPLITS,
)
from miax.eval.stress_study import (
    GROUP as STRESS_GROUP,
)
from miax.eval.stress_study import (
    YEAR_WINDOWS,
    graph_measures,
    low_p,
    null_means,
    random_splits,
    split_names,
    swap_coins,
    year_weeks,
)
from miax.graph.contract import GRAPH_DIR, FoldGraph, graph_path, load_fold_graph
from miax.graph.fold_graph import CAUSAL_FACTOR, CAUSAL_INTERVAL, CAUSAL_METHOD
from miax.graph.stability import graph_similarity
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.folds import WALK_FORWARD_TESTS
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

GROUP = "quarters"
# Fines exclusivos de tramos sin solape.
# Sin fuga: ninguno pasa de 2026-01-01, asi que 2026 no se lee (D-37).
SPAN_ENDS = tuple(
    f"{end:%Y-%m-%d}"
    for end in pd.date_range("2022-01-01", "2026-01-01", freq=pd.DateOffset(months=6))
)
SPAN_MONTHS = 6
N_WEEKS = 24
DEFAULT_N_SPLITS = 6
DEFAULT_SEED = 97
DEFAULT_N_COMBOS = 10_000
DEFAULT_N_REPS = 1_000
DEFAULT_CHECK_COMBOS = 2_000
DEFAULT_SHARES = (0.0, 0.25, 0.50, 1.0)
# Regla fijada antes de mirar.
DEFAULT_ALPHA = 0.05
MIN_REPEATABLE = 0.02
HALF = 0.5
CONFIDENCE = 0.95
MIN_SPANS = 5
FOLD_MONTHS = 12
WINDOW_MONTHS = 3
MIN_COVERAGE = 90.0
PRIMARY = "jaccard_excess"
SENSITIVITY = "jaccard_excess_degree"
MEASURES = ((PRIMARY, "principal"), (SENSITIVITY, "sensibilidad"))
NO_MEASURE = "sin medida"
KEEPS = "se mantiene mas de la mitad de lo repetible"
LOSES = "se pierde mas de la mitad"
INCONCLUSIVE = "no concluyente"
_CONSECUTIVE = ("first", "second")

RATIO_FIELDS = [
    "a",
    "a_low",
    "a_high",
    "r",
    "r_low",
    "r_high",
    "s",
    "s_low",
    "s_high",
    "n_spans",
    "n_splits",
]
METRIC_COLUMNS = [
    "method",
    "measure",
    "kind",
    *RATIO_FIELDS,
    "p_value",
    "n_relations_first",
    "n_relations_second",
    "n_relations_interleaved",
    "verdict",
]
SPAN_COLUMNS = [
    "method",
    "end",
    "n_common",
    "a",
    "r_mean",
    "r_min",
    "r_max",
    "n_relations_first",
    "n_relations_second",
    "n_relations_interleaved",
]
# `repeat`: parecido dentro del mismo anno (solo `stress_year`); `across`: a un anno de distancia.
YEAR_COLUMNS = [
    "method",
    "source",
    "measure",
    "from",
    "to",
    "n_pairs",
    "repeat",
    "across",
    "ratio",
    "months",
    "n_common",
    "n_relations_from",
    "n_relations_to",
]
CHECK_COLUMNS = [
    "method",
    "share",
    "n_reps",
    "n_spans",
    "n_reference",
    "coverage",
    "mean_s",
    "mean_width",
    "pct_no_measure",
    "pct_keeps",
    "pct_loses",
    "pct_inconclusive",
    "pct_p_low",
]

GraphPair = tuple[FoldGraph, FoldGraph]
Split = tuple[list[Block], list[Block]]


@dataclass(frozen=True)
class MetricResult:
    """Las tres tablas del estudio y, con `check`, solo la de la comprobacion."""

    metric: pd.DataFrame
    spans: pd.DataFrame
    years: pd.DataFrame
    check: pd.DataFrame


def span_blocks(end: pd.Timestamp) -> list[Block]:
    """Las primeras `N_WEEKS` semanas enteras del tramo que acaba en `end`."""
    # Sin fuga: semanas de [end - 6 meses, end); salen solo de las fechas, no de los datos.
    return week_blocks(end - pd.DateOffset(months=SPAN_MONTHS), end)[:N_WEEKS]


def quarter_splits(
    blocks: Sequence[Block], *, n_splits: int = DEFAULT_N_SPLITS, seed: int = DEFAULT_SEED
) -> tuple[Split, list[Split]]:
    """El reparto en mitades seguidas y `n_splits` intercalados, a cara o cruz cada dos semanas."""
    if len(blocks) < 4 or len(blocks) % 2:
        raise ValueError(f"hace falta un numero par de semanas, al menos 4: {len(blocks)}")
    ordered = sorted(blocks)
    half = len(ordered) // 2
    # Sin fuga: descriptivo; las dos mitades son semanas pasadas y no alimentan ningun modelo.
    consecutive = (ordered[:half], ordered[half:])
    # La semilla de `random_splits` lleva el anno del primer bloque: los dos tramos que empiezan
    # el mismo anno repiten el patron de cara o cruz. No importa, son semanas distintas.
    # `random_splits` excluye el reparto que se le pasa como real (pares frente a impares) y su
    # complementario: se pierde 1 de los repartos posibles, sin efecto.
    interleaved = random_splits(ordered[::2], ordered[1::2], n_splits=n_splits, seed=seed)
    return consecutive, interleaved


def build_quarter_graphs(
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
    """Estima y guarda las mitades seguidas e intercaladas de cada tramo; da su estado."""
    if only not in (None, "interleaved", "consecutive"):
        raise ValueError(f"only debe ser 'interleaved' o 'consecutive': {only!r}")
    windows: dict[pd.Timestamp, int] = {}
    splits: dict[pd.Timestamp, dict[str, list[Block]]] = {}
    for text in SPAN_ENDS:
        end = pd.Timestamp(text, tz="UTC")
        consecutive, interleaved = quarter_splits(span_blocks(end), n_splits=n_splits)
        named: dict[str, list[Block]] = {}
        if only != "interleaved":
            named.update(zip(_CONSECUTIVE, consecutive, strict=True))
        if only != "consecutive":
            for i, halves in enumerate(interleaved):
                named.update(zip(_interleaved_names(i), halves, strict=True))
        windows[end], splits[end] = SPAN_MONTHS, named
    return build_split_graphs(
        GROUP,
        windows,
        splits,
        methods=methods,
        universe=universe,
        jobs=jobs,
        rebuild=rebuild,
        base_dir=base_dir,
        root=root,
    )


def _interleaved_names(index: int) -> tuple[str, str]:
    """Nombres de las dos mitades del reparto intercalado `index`."""
    return f"i{index:02d}a", f"i{index:02d}b"


def _t_quantile(n: int, confidence: float) -> float:
    """Cuantil bilateral de la t de Student con `n - 1` grados."""
    return float(stats.t.ppf(0.5 + confidence / 2, n - 1))


def _t_interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    """Intervalo t de Student de la media; `NaN` con menos de 2 valores."""
    n = len(values)
    if n < 2:
        return np.nan, np.nan
    half = _t_quantile(n, confidence) * float(values.std(ddof=1)) / np.sqrt(n)
    mean = float(values.mean())
    return mean - half, mean + half


def _fieller_interval(a: np.ndarray, r: np.ndarray, confidence: float) -> tuple[float, float]:
    """Intervalo de Fieller de `media(a) / media(r)`, emparejado; `NaN` si no esta acotado."""
    n = len(a)
    if n < 2 or not r.mean() > 0:
        return np.nan, np.nan
    mean_a, mean_r = float(a.mean()), float(r.mean())
    (var_a, cov), (_, var_r) = np.cov(a, r, ddof=1)
    g = _t_quantile(n, confidence) ** 2 / n
    # s con (mean_a - s*mean_r)^2 <= g*var(a - s*r): qa*s^2 - 2*qb*s + qc <= 0.
    qa = mean_r**2 - g * var_r
    qb = mean_a * mean_r - g * cov
    qc = mean_a**2 - g * var_a
    # Con qa <= 0, R no se distingue de 0 y el conjunto de s no esta acotado.
    if not qa > 0:
        return np.nan, np.nan
    root = np.sqrt(max(qb**2 - qa * qc, 0.0))
    return float((qb - root) / qa), float((qb + root) / qa)


def stability_ratio(
    consecutive: np.ndarray, interleaved: np.ndarray, *, confidence: float = CONFIDENCE
) -> dict[str, float]:
    """Calcula A, R y `S = A/R` con intervalos t (A, R) y de Fieller (S) entre tramos.

    `consecutive` es (tramos,) e `interleaved` (tramos, k); un tramo sin A o sin repartos no entra.
    """
    a_all = np.asarray(consecutive, dtype="float64")
    r_all = np.asarray(interleaved, dtype="float64")
    if a_all.ndim != 1 or r_all.ndim != 2 or len(a_all) != len(r_all) or not 0 < confidence < 1:
        raise ValueError(f"formas no validas: {a_all.shape}, {r_all.shape}, {confidence}")
    use = np.isfinite(a_all) & np.isfinite(r_all).any(axis=1)
    a, values = a_all[use], r_all[use]
    result = dict.fromkeys(RATIO_FIELDS, np.nan)
    result.update(n_spans=int(use.sum()), n_splits=0)
    if not use.any():
        return result
    finite = np.isfinite(values)
    r = np.array([row[ok].mean() for row, ok in zip(values, finite, strict=True)])
    point_a, point_r = float(a.mean()), float(r.mean())
    result.update(
        a=point_a,
        r=point_r,
        s=point_a / point_r if point_r > 0 else np.nan,
        n_splits=int(finite.sum(axis=1).min()),
    )
    result["a_low"], result["a_high"] = _t_interval(a, confidence)
    result["r_low"], result["r_high"] = _t_interval(r, confidence)
    result["s_low"], result["s_high"] = _fieller_interval(a, r, confidence)
    return result


def _permutation_p(
    a: np.ndarray, r: np.ndarray, *, n_combos: int, rng: np.random.Generator
) -> float:
    """P a una cola de A: en cada tramo se sortea entre sus intercalados y el valor observado."""
    use = np.isfinite(a) & np.isfinite(r).any(axis=1)
    if not use.any():
        return float("nan")
    pool = np.column_stack([r, a])[use]
    return low_p(float(a[use].mean()), null_means(pool, n_combos=n_combos, rng=rng))


def metric_verdict(
    ratio: dict[str, float],
    p_value: float,
    *,
    alpha: float = DEFAULT_ALPHA,
    min_repeatable: float = MIN_REPEATABLE,
    threshold: float = HALF,
    min_spans: int = MIN_SPANS,
) -> str:
    """La regla fijada antes de mirar, a partir de la salida de `stability_ratio` y del p."""
    measured = (
        np.isfinite([ratio["r_low"], ratio["s_low"], ratio["s_high"]]).all()
        and ratio["r_low"] > min_repeatable
        and ratio["n_spans"] >= min_spans
    )
    if not measured:
        return NO_MEASURE
    if ratio["s_low"] > threshold:
        text = KEEPS
    elif ratio["s_high"] < threshold:
        text = LOSES
    else:
        text = INCONCLUSIVE
    if not np.isfinite(p_value):
        return text
    if p_value <= alpha:
        return f"{text}, y el cambio en el tiempo se distingue del ruido"
    return f"{text}, y no se distingue del ruido"


def check_metric(
    pairs: Sequence[Sequence[GraphPair]],
    *,
    shares: Sequence[float] = DEFAULT_SHARES,
    n_reps: int = DEFAULT_N_REPS,
    n_combos: int = DEFAULT_CHECK_COMBOS,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Comprueba la metrica solo con intercalados (por tramo): uno hace de seguidas y S vale 1.

    Con `share > 0` se planta un cambio en esa parte de las monedas y la cobertura queda `NaN`.
    """
    if not pairs or any(len(p) < 2 for p in pairs):
        raise ValueError("hacen falta al menos 2 repartos intercalados por tramo")
    if n_reps < 1:
        raise ValueError(f"n_reps debe ser >= 1: {n_reps}")
    n_splits = min(len(p) for p in pairs)
    plain = np.array([[graph_similarity(a, b)[PRIMARY] for a, b in p[:n_splits]] for p in pairs])
    rng = np.random.default_rng(seed)
    rows = []
    for share in shares:
        ratios, verdicts, low = [], [], 0
        for _ in range(n_reps):
            chosen = rng.integers(n_splits, size=len(pairs))
            others = np.array([np.delete(row, i) for row, i in zip(plain, chosen, strict=True)])
            values = plain[np.arange(len(pairs)), chosen]
            if share > 0:
                planted = []
                for span, i in zip(pairs, chosen, strict=True):
                    first, second = span[i]
                    if rng.integers(2):
                        first, second = second, first
                    swapped = swap_coins(first, second, share, rng)
                    planted.append(graph_similarity(first, swapped)[PRIMARY])
                values = np.array(planted)
            ratio = stability_ratio(values, others)
            p = _permutation_p(values, others, n_combos=n_combos, rng=rng)
            ratios.append(ratio)
            # Sin el `p`: solo el veredicto de S.
            verdicts.append(metric_verdict(ratio, np.nan, alpha=alpha))
            low += bool(p <= alpha)
        s = np.array([r["s"] for r in ratios])
        covered = [r["s_low"] <= 1 + 1e-12 and r["s_high"] >= 1 - 1e-12 for r in ratios]
        widths = np.array([r["s_high"] - r["s_low"] for r in ratios])
        rows.append(
            {
                "share": share,
                "n_reps": n_reps,
                "n_spans": len(pairs),
                "n_reference": n_splits - 1,
                "coverage": 100 * float(np.mean(covered)) if share == 0 else np.nan,
                "mean_s": float(s[np.isfinite(s)].mean()) if np.isfinite(s).any() else np.nan,
                "mean_width": float(widths[np.isfinite(widths)].mean())
                if np.isfinite(widths).any()
                else np.nan,
                "pct_no_measure": 100 * verdicts.count(NO_MEASURE) / n_reps,
                "pct_keeps": 100 * verdicts.count(KEEPS) / n_reps,
                "pct_loses": 100 * verdicts.count(LOSES) / n_reps,
                "pct_inconclusive": 100 * verdicts.count(INCONCLUSIVE) / n_reps,
                "pct_p_low": 100 * low / n_reps,
            }
        )
    return pd.DataFrame(rows, columns=[c for c in CHECK_COLUMNS if c != "method"])


def _load_quarter_pair(
    method: str,
    end: pd.Timestamp,
    names: tuple[str, str],
    blocks: Split,
    universe: pd.DataFrame,
    root: str | Path,
) -> GraphPair:
    """Los dos grafos guardados de un reparto de un tramo."""
    a, b = (
        load_split_graph(
            GROUP,
            name,
            end,
            method,
            blocks=part,
            window_months=SPAN_MONTHS,
            universe=universe,
            root=root,
        )
        for name, part in zip(names, blocks, strict=True)
    )
    return a, b


def _load_interleaved(
    method: str, n_splits: int, universe: pd.DataFrame, root: str | Path
) -> dict[pd.Timestamp, list[GraphPair]]:
    """Los repartos intercalados guardados de cada tramo; no lee las mitades seguidas."""
    result = {}
    for text in SPAN_ENDS:
        end = pd.Timestamp(text, tz="UTC")
        _, splits = quarter_splits(span_blocks(end), n_splits=n_splits)
        result[end] = [
            _load_quarter_pair(method, end, _interleaved_names(i), halves, universe, root)
            for i, halves in enumerate(splits)
        ]
    return result


def _load_consecutive(
    method: str, universe: pd.DataFrame, root: str | Path
) -> dict[pd.Timestamp, GraphPair]:
    """Las dos mitades seguidas guardadas de cada tramo."""
    result = {}
    for text in SPAN_ENDS:
        end = pd.Timestamp(text, tz="UTC")
        halves, _ = quarter_splits(span_blocks(end), n_splits=1)
        result[end] = _load_quarter_pair(method, end, _CONSECUTIVE, halves, universe, root)
    return result


def _mean_relations(graphs: Sequence[FoldGraph]) -> float:
    """Media de relaciones antes de podar."""
    return float(np.mean([graph_measures(g)["n_relations"] for g in graphs]))


def _finite_stats(values: np.ndarray) -> tuple[float, float, float]:
    """Media, minimo y maximo de los finitos, o `NaN`."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return np.nan, np.nan, np.nan
    return float(finite.mean()), float(finite.min()), float(finite.max())


def _method_tables(
    method: str,
    consecutive: dict[pd.Timestamp, GraphPair],
    interleaved: dict[pd.Timestamp, list[GraphPair]],
    *,
    n_combos: int,
    alpha: float,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Filas de la tabla principal y de la de tramos de un metodo."""
    ends = list(consecutive)
    similar = {e: graph_similarity(*consecutive[e]) for e in ends}
    random = {e: [graph_similarity(a, b) for a, b in interleaved[e]] for e in ends}
    halves = [g for e in ends for pair in interleaved[e] for g in pair]
    relations = {
        "n_relations_first": _mean_relations([consecutive[e][0] for e in ends]),
        "n_relations_second": _mean_relations([consecutive[e][1] for e in ends]),
        "n_relations_interleaved": _mean_relations(halves),
    }
    rng = np.random.default_rng(seed)
    rows = []
    for measure, kind in MEASURES:
        a = np.array([similar[e][measure] for e in ends], dtype="float64")
        r = np.array([[x[measure] for x in random[e]] for e in ends], dtype="float64")
        if not (np.isfinite(a).all() and np.isfinite(r).all()):
            logger.warning(
                "%s %s: parecidos sin medida (NaN): %d tramos seguidos y %d repartos",
                method,
                measure,
                int((~np.isfinite(a)).sum()),
                int((~np.isfinite(r)).sum()),
            )
        ratio = stability_ratio(a, r)
        if ratio["n_spans"] < len(SPAN_ENDS):
            logger.warning(
                "%s %s: solo %d de %d tramos con medida",
                method,
                measure,
                ratio["n_spans"],
                len(SPAN_ENDS),
            )
        p = _permutation_p(a, r, n_combos=n_combos, rng=rng)
        row = {"method": method, "measure": measure, "kind": kind, **ratio, "p_value": p}
        row.update(relations)
        if kind == "principal":
            row["verdict"] = metric_verdict(ratio, p, alpha=alpha)
        rows.append(row)
    spans = []
    for end in ends:
        values = np.array([x[PRIMARY] for x in random[end]], dtype="float64")
        mean, low, high = _finite_stats(values)
        spans.append(
            {
                "method": method,
                "end": f"{end:%Y-%m-%d}",
                "n_common": similar[end]["n_common"],
                "a": similar[end][PRIMARY],
                "r_mean": mean,
                "r_min": low,
                "r_max": high,
                "n_relations_first": graph_measures(consecutive[end][0])["n_relations"],
                "n_relations_second": graph_measures(consecutive[end][1])["n_relations"],
                "n_relations_interleaved": _mean_relations(
                    [g for pair in interleaved[end] for g in pair]
                ),
            }
        )
    return rows, spans


def _relations(graph: FoldGraph) -> float:
    """Relaciones de un grafo antes de podar."""
    return graph_measures(graph)["n_relations"]


def _year_rows(method: str, source: str, entries: pd.DataFrame) -> list[dict[str, object]]:
    """Las filas de `entries` por medida, mas el total (y sin 2021-2022 en `stress_year`)."""
    rows = []
    for measure, _ in MEASURES:
        part = entries[entries["measure"] == measure] if len(entries) else entries
        rows += part.to_dict("records")
        totals = [("total", part)]
        if source == "stress_year" and len(part):
            # 2021 solo tiene 9 meses: se da tambien el total sin ese salto.
            totals.append(("total sin 2021-2022", part[part["from"] != "2021"]))
        for label, chosen in totals:
            if chosen.empty:
                continue
            total = {
                c: float(chosen[c].mean())
                for c in ("repeat", "across", "n_common", "n_relations_from", "n_relations_to")
            }
            total.update(
                {
                    "measure": measure,
                    "from": label,
                    "to": label,
                    "n_pairs": int(chosen["n_pairs"].sum()),
                    "months": ";".join(dict.fromkeys(chosen["months"])),
                }
            )
            rows.append(total)
    return [
        {
            **row,
            "method": method,
            "source": source,
            "ratio": row["across"] / row["repeat"] if row["repeat"] > 0 else np.nan,
        }
        for row in rows
    ]


def stress_year_splits(
    *,
    universe: pd.DataFrame,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    n_splits: int = STRESS_N_SPLITS,
) -> dict[int, tuple[pd.Timestamp, int, list[Split]]]:
    """Fin, meses y repartos al azar de la 096 de cada anno; vacio con aviso si no se montan."""
    result = {}
    try:
        for year in YEAR_WINDOWS:
            weeks = year_weeks(year, universe=universe, base_dir=base_dir)
            splits = random_splits(weeks.stress, weeks.calm, n_splits=n_splits)
            result[year] = (weeks.end, weeks.months, splits)
    except (ValueError, OSError) as exc:
        logger.warning("Sin la comparacion de un anno al siguiente: %s", exc)
        return {}
    return result


def stress_year_rows(
    method: str,
    years_splits: dict[int, tuple[pd.Timestamp, int, list[Split]]],
    *,
    universe: pd.DataFrame,
    root: str | Path = SPLITS_DIR,
) -> list[dict[str, object]]:
    """De un anno al siguiente con los grafos al azar de la 096 ya guardados; no reestima.

    Si falta alguno avisa y no da filas.
    """
    if not years_splits:
        return []
    try:
        halves: dict[int, list[GraphPair]] = {}
        for year, (end, months, splits) in years_splits.items():
            pairs = []
            for i, blocks in enumerate(splits):
                a, b = (
                    load_split_graph(
                        STRESS_GROUP,
                        name,
                        end,
                        method,
                        blocks=part,
                        window_months=months,
                        universe=universe,
                        root=root,
                    )
                    for name, part in zip(split_names(i), blocks, strict=True)
                )
                pairs.append((a, b))
            halves[year] = pairs
    except (ValueError, OSError) as exc:
        logger.warning("Sin la comparacion de un anno al siguiente (%s): %s", method, exc)
        return []
    entries = []
    years = sorted(halves)
    for measure, _ in MEASURES:
        # Sin fuga: descriptivo; compara grafos ya estimados, sin ajustar nada.
        same = {
            y: np.nanmean([graph_similarity(a, b)[measure] for a, b in halves[y]]) for y in years
        }
        for year, after in pairwise(years):
            found = [
                graph_similarity(a, b)
                for before, later in zip(halves[year], halves[after], strict=True)
                for a in before
                for b in later
            ]
            entries.append(
                {
                    "measure": measure,
                    "from": str(year),
                    "to": str(after),
                    "n_pairs": len(found),
                    "repeat": float(np.mean([same[year], same[after]])),
                    "across": float(np.nanmean([x[measure] for x in found])),
                    "months": f"{years_splits[year][1]}/{years_splits[after][1]}",
                    "n_common": float(np.mean([x["n_common"] for x in found])),
                    "n_relations_from": float(
                        np.mean([_relations(g) for pair in halves[year] for g in pair])
                    ),
                    "n_relations_to": float(
                        np.mean([_relations(g) for pair in halves[after] for g in pair])
                    ),
                }
            )
    return _year_rows(method, "stress_year", pd.DataFrame(entries))


def _year_apart(graphs: dict[pd.Timestamp, FoldGraph], months: int) -> pd.DataFrame:
    """Parecido de cada par de grafos separados 12 meses (4 trimestres)."""
    entries = []
    for measure, _ in MEASURES:
        for end, graph in graphs.items():
            later = end + pd.DateOffset(months=12)
            if later not in graphs:
                continue
            found = graph_similarity(graph, graphs[later])
            entries.append(
                {
                    "measure": measure,
                    "from": f"{end:%Y-%m-%d}",
                    "to": f"{later:%Y-%m-%d}",
                    "n_pairs": 1,
                    "repeat": np.nan,
                    "across": float(found[measure]),
                    "months": f"{months}/{months}",
                    "n_common": float(found["n_common"]),
                    "n_relations_from": _relations(graph),
                    "n_relations_to": _relations(graphs[later]),
                }
            )
    return pd.DataFrame(entries)


def _check_current(graph: FoldGraph, end: pd.Timestamp, months: int) -> None:
    """`ValueError` si el grafo no cubre `months` meses hasta `end` o no es vigente."""
    changed = [
        key
        for key, value in estimation_params(CAUSAL_METHOD).items()
        if key not in graph.params or graph.params[key] != value
    ]
    if graph.estimation_start != end - pd.DateOffset(months=months):
        changed.append("estimation_start")
    if graph.estimation_end != end:
        changed.append("estimation_end")
    if changed:
        raise ValueError(
            f"grafo que acaba en {end:%Y-%m-%d}: no es de {months} meses "
            f"o de la configuracion vigente: {changed}"
        )


def _load_fold_12m(end: pd.Timestamp, fold_dir: str | Path) -> FoldGraph:
    """Grafo del fold probado en `end`; `ValueError` si no es de 12 meses o no es vigente."""
    path = graph_path(
        end,
        method=CAUSAL_METHOD,
        interval=CAUSAL_INTERVAL,
        factor=CAUSAL_FACTOR,
        cache_dir=fold_dir,
    )
    graph = load_fold_graph(path)
    _check_current(graph, end, FOLD_MONTHS)
    return graph


def fold_year_rows(
    *, fold_dir: str | Path = GRAPH_DIR, window_dir: str | Path | None = None
) -> list[dict[str, object]]:
    """Grafos PCMCI de 12 meses (folds D-37) y de 3 meses, separados un anno; no reestima.

    Los de 3 meses acaban en las mismas fechas; lo que falte o no sea vigente se avisa y se omite.
    """
    # Sin fuga: cada grafo usa datos anteriores a su fecha; a 12 meses no comparten ninguno.
    ends = [pd.Timestamp(text, tz="UTC") for text in WALK_FORWARD_TESTS]
    rows: list[dict[str, object]] = []
    try:
        folds = {end: _load_fold_12m(end, fold_dir) for end in ends}
        rows += _year_rows(CAUSAL_METHOD, "fold_12m", _year_apart(folds, FOLD_MONTHS))
    except (ValueError, OSError) as exc:
        logger.warning("Sin la comparacion de los grafos de folds: %s", exc)
    try:
        saved = load_window_graphs(CAUSAL_METHOD, cache_dir=window_dir)
        windows = {g.estimation_end: g for g in saved if g.estimation_end in ends}
        missing = [f"{end:%Y-%m-%d}" for end in ends if end not in windows]
        if missing:
            raise ValueError(f"faltan ventanas: {', '.join(missing)}")
        for end, graph in windows.items():
            _check_current(graph, end, WINDOW_MONTHS)
        rows += _year_rows(CAUSAL_METHOD, "window_3m", _year_apart(windows, WINDOW_MONTHS))
    except (ValueError, OSError) as exc:
        logger.warning("Sin la comparacion de los grafos de 3 meses: %s", exc)
    return rows


def study_metric(
    methods: Sequence[str] = WINDOW_METHODS,
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    check: bool = False,
    n_reps: int = DEFAULT_N_REPS,
    n_combos: int = DEFAULT_N_COMBOS,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
    universe: pd.DataFrame | None = None,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    root: str | Path = SPLITS_DIR,
    fold_dir: str | Path = GRAPH_DIR,
    window_dir: str | Path | None = None,
) -> MetricResult:
    """La metrica con los grafos guardados; con `check` solo lee los intercalados."""
    frame = load_universe() if universe is None else universe
    metric, spans, years, checks = [], [], [], []
    # Las semanas de la 096 salen de la volatilidad: se montan una vez para los dos metodos.
    stress = {} if check else stress_year_splits(universe=frame, base_dir=base_dir)
    for method in dict.fromkeys(methods):
        interleaved = _load_interleaved(method, n_splits, frame, root)
        if check:
            table = check_metric(list(interleaved.values()), n_reps=n_reps, alpha=alpha, seed=seed)
            checks.append(table.assign(method=method))
            continue
        consecutive = _load_consecutive(method, frame, root)
        rows, span_rows = _method_tables(
            method,
            consecutive,
            interleaved,
            n_combos=n_combos,
            alpha=alpha,
            seed=seed,
        )
        metric += rows
        spans += span_rows
        years += stress_year_rows(method, stress, universe=frame, root=root)
    if not check:
        years += fold_year_rows(fold_dir=fold_dir, window_dir=window_dir)
    return MetricResult(
        pd.DataFrame(metric, columns=METRIC_COLUMNS),
        pd.DataFrame(spans, columns=SPAN_COLUMNS),
        pd.DataFrame(years, columns=YEAR_COLUMNS),
        pd.concat(checks, ignore_index=True)[CHECK_COLUMNS]
        if checks
        else pd.DataFrame(columns=CHECK_COLUMNS),
    )


def write_metric_tables(result: MetricResult, *, out_dir: str | Path = TABLES_DIR) -> list[Path]:
    """Escribe en `stability_metric*.csv` las tablas con filas y devuelve sus rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "stability_metric": result.metric,
        "stability_metric_spans": result.spans,
        "stability_metric_years": result.years,
        "stability_metric_check": result.check,
    }
    paths = []
    for name, table in tables.items():
        if table.empty:
            continue
        path = directory / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
        logger.info("Tabla de la metrica de estabilidad: %s", path)
        paths.append(path)
    return paths
