"""Lógica del cuaderno de descubrimiento causal de la Épica 5 (MIAX-090).

Juguetes con la verdad conocida, lectura de los grafos causales guardados y su resumen. No cambia
ningún cálculo: reutiliza `run_pcmci`, `benjamini_hochberg`, `node_metrics` y el contrato B -> C.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from miax.graph.contract import GRAPH_DIR, FoldGraph, graph_path, load_fold_graph
from miax.graph.fdr import benjamini_hochberg
from miax.graph.fold_graph import (
    CAUSAL_FACTOR,
    CAUSAL_INTERVAL,
    CAUSAL_METHOD,
    build_causal_graphs,
)
from miax.graph.network import graph_metrics, node_metrics
from miax.graph.pcmci import pcmci_qvalues, run_pcmci
from miax.utils.folds import WALK_FORWARD_TESTS
from miax.utils.logging import get_logger

logger = get_logger(__name__)

_TOY_START = "2025-01-01"
_TOY_SYMBOLS = ["A", "B", "C"]
TOY_COLUMNS = [
    "source",
    "target",
    "lag",
    "corr",
    "q_corr",
    "edge_corr",
    "val_pcmci",
    "q_pcmci",
    "edge_pcmci",
]
SUMMARY_COLUMNS = [
    "fold",
    "n_nodes",
    "n_dropped",
    "n_edges",
    "density",
    "n_isolated",
    "n_without_in",
    "median_weight",
    "positive_share",
    "factor_excluded",
]
LEADER_COLUMNS = ["fold", "rank", "symbol", "out_strength", "out_degree", "in_degree"]
CHECK_COLUMNS = [
    "fold",
    "n_simple_pairs",
    "n_simple_indirect",
    "n_drop_pairs",
    "n_drop_indirect",
    "n_pcmci_pairs",
    "n_pcmci_indirect",
    "n_edges_graph",
    "n_edges_differ",
    "n_simple_q",
    "n_drop_status",
    "max_corr_gap",
]


def _toy_frame(values: np.ndarray) -> pd.DataFrame:
    """Panel de juguete con índice UTC de 5 minutos."""
    index = pd.date_range(_TOY_START, periods=len(values), freq="5min", tz="UTC")
    return pd.DataFrame(values, index=index, columns=_TOY_SYMBOLS)


def chain_panel(n_rows: int = 20_000, *, strength: float = 0.4, seed: int = 90) -> pd.DataFrame:
    """Cadena conocida: A adelanta a B y B adelanta a C, ambas en 1 barra."""
    noise = np.random.default_rng(seed).standard_normal((n_rows, 3))
    values = noise.copy()
    # Sin fuga: cada efecto usa solo la causa de la barra anterior (t-1).
    values[1:, 1] += strength * values[:-1, 0]
    values[1:, 2] += strength * values[:-1, 1]
    return _toy_frame(values)


def echo_panel(
    n_rows: int = 20_000, *, strength: float = 0.3, common: float = 0.8, seed: int = 90
) -> pd.DataFrame:
    """Eco conocido: A adelanta a C en 1 barra y B se mueve a la vez que A sin adelantar a nadie."""
    noise = np.random.default_rng(seed).standard_normal((n_rows, 3))
    values = noise.copy()
    values[:, 1] = common * noise[:, 0] + np.sqrt(1.0 - common**2) * noise[:, 1]
    # Sin fuga: C en t usa solo A en t-1.
    values[1:, 2] += strength * values[:-1, 0]
    return _toy_frame(values)


def toy_comparison(panel: pd.DataFrame, *, tau_max: int, alpha: float = 0.05) -> pd.DataFrame:
    """Correlación retardada y PCMCI, con BH, de cada par ordenado y retardo de un panel sin huecos.

    No escala por volatilidad: los juguetes tienen varianza constante.
    """
    if not np.isfinite(panel.to_numpy(dtype="float64")).all():
        raise ValueError("el panel de juguete no puede tener huecos ni infinitos")
    result = run_pcmci(panel, tau_max=tau_max, vol_window=None)
    symbols = list(result.symbols)
    values = panel[symbols].to_numpy(dtype="float64")
    n = len(symbols)
    corr = np.full((n, n, tau_max + 1), np.nan)
    p_value = np.full((n, n, tau_max + 1), np.nan)
    for i, j in np.argwhere(~np.eye(n, dtype=bool)):
        for lag in range(1, tau_max + 1):
            # Sin fuga: la causa en t-lag es anterior al efecto en t.
            test = stats.pearsonr(values[:-lag, i], values[lag:, j])
            corr[i, j, lag], p_value[i, j, lag] = test.statistic, test.pvalue
    q_corr = benjamini_hochberg(p_value)
    q_pcmci = pcmci_qvalues(result)
    rows = [
        {
            "source": symbols[i],
            "target": symbols[j],
            "lag": lag,
            "corr": corr[i, j, lag],
            "q_corr": q_corr[i, j, lag],
            "edge_corr": bool(q_corr[i, j, lag] <= alpha),
            "val_pcmci": result.val[i, j, lag],
            "q_pcmci": q_pcmci[i, j, lag],
            "edge_pcmci": bool(q_pcmci[i, j, lag] <= alpha),
        }
        for i in range(n)
        for j in range(n)
        if i != j
        for lag in range(1, tau_max + 1)
    ]
    return pd.DataFrame(rows, columns=TOY_COLUMNS)


def _fold_label(graph: FoldGraph) -> str:
    """Inicio de test del grafo, como `YYYY-MM-DD`."""
    return f"{graph.test_start:%Y-%m-%d}"


def load_causal_graphs(
    tests: Sequence[str] = WALK_FORWARD_TESTS,
    *,
    recompute: bool = False,
    jobs: int = 1,
    cache_dir: str | Path = GRAPH_DIR,
) -> list[FoldGraph]:
    """Lee los grafos causales guardados y calcula antes los que falten (todos con `recompute`)."""
    paths = {
        text: graph_path(
            pd.Timestamp(text, tz="UTC"),
            method=CAUSAL_METHOD,
            interval=CAUSAL_INTERVAL,
            factor=CAUSAL_FACTOR,
            cache_dir=cache_dir,
        )
        for text in tests
    }
    missing = [text for text, path in paths.items() if recompute or not path.is_file()]
    if missing:
        logger.info("Se calculan %d grafos causales", len(missing))
        # Sin fuga: cada grafo se estima solo con el train de su fold (D-05).
        built = build_causal_graphs(missing, jobs=jobs, cache_dir=cache_dir)
        failed = built[built["error"] != ""]
        if not failed.empty:
            detail = "; ".join(f"{row.fold}: {row.error}" for row in failed.itertuples())
            raise ValueError(
                f"folds sin grafo causal: {detail}. Puede quedar en disco un grafo antiguo de "
                "esos folds; repetir con RECOMPUTE=True."
            )
    return [load_fold_graph(path) for path in paths.values()]


def causal_graph_summary(graphs: Sequence[FoldGraph]) -> pd.DataFrame:
    """Una fila por fold: tamaño, densidad, monedas aisladas y sin entrantes, peso y signo."""
    rows = []
    for graph in graphs:
        linked = graph.lag > 0
        base = graph_metrics(graph.to_edges(), graph.symbols)
        has_in = linked.any(axis=0)
        rows.append(
            {
                "fold": _fold_label(graph),
                "n_nodes": base["n_nodes"],
                "n_dropped": len(graph.params.get("dropped", [])),
                "n_edges": base["n_edges"],
                # Con menos de 2 nodos, `graph_metrics` da NaN y aquí 0.
                "density": base["density"] if base["n_nodes"] >= 2 else 0.0,
                "n_isolated": base["n_isolated"],
                "n_without_in": int((~has_in).sum()),
                "median_weight": float(np.median(graph.weight[linked])) if linked.any() else np.nan,
                "positive_share": float((graph.corr[linked] > 0).mean())
                if linked.any()
                else np.nan,
                "factor_excluded": ", ".join(graph.params.get("factor_excluded", [])),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def causal_leaders(graphs: Sequence[FoldGraph], *, top: int = 3) -> pd.DataFrame:
    """Las `top` monedas con más fuerza de salida (suma de |peso|) de cada fold."""
    rows = []
    for graph in graphs:
        metrics = node_metrics(graph.to_edges(), graph.symbols)
        # Sin aristas salientes no hay liderazgo (mismo criterio que MIAX-073).
        metrics = metrics[metrics["out_strength"] > 0]
        # Ya viene ordenado por símbolo: el orden estable desempata por nombre.
        best = metrics.sort_values("out_strength", ascending=False, kind="stable").head(top)
        rows += [
            {
                "fold": _fold_label(graph),
                "rank": rank,
                "symbol": symbol,
                "out_strength": row.out_strength,
                "out_degree": int(row.out_degree),
                "in_degree": int(row.in_degree),
            }
            for rank, (symbol, row) in enumerate(best.iterrows(), start=1)
        ]
    return pd.DataFrame(rows, columns=LEADER_COLUMNS)


def check_causal_sources(
    pairs: pd.DataFrame,
    indirect_folds: pd.DataFrame,
    indirect_pairs: pd.DataFrame,
    graphs: Sequence[FoldGraph],
    *,
    alpha: float = 0.05,
    corr_tol: float = 1e-6,
) -> pd.DataFrame:
    """Comprueba que la tabla de pares, las dos de indirectas y los grafos dicen lo mismo.

    Da los recuentos por fold; `ValueError` si falta un fold, hay duplicados o algo no cuadra.
    """
    labels = [_fold_label(graph) for graph in graphs]
    if len(set(labels)) != len(labels):
        raise ValueError("hay folds repetidos en los grafos guardados")
    if indirect_folds["fold"].astype(str).duplicated().any():
        raise ValueError("hay folds repetidos en la tabla de indirectas")
    if pairs.duplicated(["fold", "source", "target"]).any():
        raise ValueError("hay filas repetidas (fold, source, target) en la tabla de pares")
    by_label = dict(zip(labels, graphs, strict=True))
    indirect = indirect_folds.set_index(indirect_folds["fold"].astype(str))
    pair_folds = pairs["fold"].astype(str)
    indirect_pair_folds = indirect_pairs["fold"].astype(str)
    sources = {
        "tabla de pares": set(pair_folds),
        "tabla de indirectas": set(indirect.index),
        "pares de indirectas": set(indirect_pair_folds),
        "grafos guardados": set(by_label),
    }
    folds = sorted(set().union(*sources.values()))
    if not folds:
        raise ValueError("las fuentes no tienen ningún fold")
    problems = [
        f"{fold}: falta en {name}"
        for fold in folds
        for name, present in sources.items()
        if fold not in present
    ]
    rows = []
    for fold in folds:
        if any(fold not in present for present in sources.values()):
            continue
        chosen = pairs[pair_folds == fold]
        status = chosen["status"]
        graph = by_label[fold]
        edges = graph.to_edges()
        in_graph = set(zip(edges["source"], edges["target"], strict=True))
        causal = chosen[status.isin(["survives", "new"])]
        in_table = set(zip(causal["source"], causal["target"], strict=True))
        # Un par sin alguno de los tres contrastes no entra en la tabla aunque PCMCI lo mida.
        skipped = chosen[status == "untested"]
        in_graph -= set(zip(skipped["source"], skipped["target"], strict=True))
        other = indirect.loc[fold]
        steps = indirect_pairs[indirect_pair_folds == fold]
        common = edges[["source", "target", "corr"]].merge(
            causal[["source", "target", "val_pcmci"]], on=["source", "target"]
        )
        gaps = (common["val_pcmci"] - common["corr"]).abs()
        row = {
            "fold": fold,
            "n_simple_pairs": int(status.isin(["survives", "dropped"]).sum()),
            "n_simple_indirect": other["n_simple"],
            "n_drop_pairs": int((status == "dropped").sum()),
            "n_drop_indirect": other["n_drop"],
            "n_pcmci_pairs": len(causal),
            "n_pcmci_indirect": other["n_pcmci"],
            "n_edges_graph": graph.n_edges,
            "n_edges_differ": len(in_graph ^ in_table),
            "n_simple_q": int((steps["q_simple"] <= alpha).sum()),
            "n_drop_status": int((steps["status"] == "dropped").sum()),
            # NaN se propaga; sin aristas comunes, 0.
            "max_corr_gap": float(gaps.max(skipna=False)) if len(gaps) else 0.0,
        }
        rows.append(row)
        # NaN (fold con error) nunca es igual: cuenta como descuadre.
        bad = [
            name
            for name in ("n_simple", "n_drop", "n_pcmci")
            if row[f"{name}_pairs"] != row[f"{name}_indirect"]
        ]
        for name, counted in (("n_simple", "n_simple_q"), ("n_drop", "n_drop_status")):
            if row[counted] != row[f"{name}_indirect"]:
                bad.append(f"{name} entre las dos tablas de indirectas")
        if not row["max_corr_gap"] <= corr_tol:
            bad.append(f"pesos distintos entre tabla y grafo (máximo {row['max_corr_gap']:g})")
        if row["n_edges_differ"]:
            bad.append(f"{row['n_edges_differ']} aristas distintas entre tabla y grafo")
        if bad:
            problems.append(f"{fold}: no cuadra ({', '.join(bad)})")
    if problems:
        raise ValueError(
            "las fuentes son de versiones distintas; recalcular con RECOMPUTE=True. "
            + "; ".join(problems)
        )
    counts = [c for c in CHECK_COLUMNS if c not in ("fold", "max_corr_gap")]
    return pd.DataFrame(rows, columns=CHECK_COLUMNS).astype(dict.fromkeys(counts, "int64"))
