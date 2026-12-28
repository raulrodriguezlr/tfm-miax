"""Figura de memoria del grafo de lead-lag: grafo circular, adyacencia y liderazgo (MIAX-076).

Dibuja el grafo de D-54 con la poda de D-58 (convencion D-47: `source -> target` = `source` adelanta
a `target`). Solo pinta aristas ya calculadas dentro del fold: no mira datos nuevos ni hay fuga.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

from miax.eval.beta_study import fold_windows, load_fold
from miax.eval.factor_sensitivity import fold_edges
from miax.eval.network_study import study_network
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph.adjacency import build_adjacency
from miax.graph.prune import DEFAULT_MAX_IN_DEGREE, DEFAULT_MIN_ABS_CORR, prune_edges
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.viz.graph3d import KNOWN_CATEGORIES, OTHER_CATEGORY, fold_categories
from miax.viz.raw_correlation import (
    FIGURES_DIR,
    MISSING_COLOR,
    TABLES_DIR,
    category_groups,
    order_by_category,
    save_figure,
)

logger = get_logger(__name__)

DEFAULT_TOP_K = 5
_INTERVAL = "1m"
_EDGE_COLUMNS = ["source", "target", "lag", "corr", "weight"]
_NODE_COLUMNS = ["fold", "symbol", "rank_out"]
_CATEGORY_COLORS = {
    "l1": "#4c78a8",
    "l2": "#72b7b2",
    "defi": "#54a24b",
    "meme": "#f58518",
    "ai": "#b279a2",
    "infra": "#9d755d",
    "gaming": "#e45756",
    "exchange": "#eeca3b",
    OTHER_CATEGORY: "#bab0ac",
}
# Mismos tonos que el panel (b): extremos de RdBu_r (positivo = rojo, negativo = azul).
_POSITIVE_COLOR = to_hex(colormaps["RdBu_r"](0.85))
_NEGATIVE_COLOR = to_hex(colormaps["RdBu_r"](0.15))
_FIRST = "BTCUSDT"


class LeadLagGraphPaths(NamedTuple):
    """Ficheros que escribe `build_lead_lag_graph_report`."""

    png: Path
    pdf: Path
    csv: Path


def circular_layout(order: Sequence[str]) -> dict[str, tuple[float, float]]:
    """Puntos en la circunferencia de radio 1: el primero arriba y el resto en sentido horario."""
    n = len(order)
    return {
        symbol: (
            math.cos(math.pi / 2 - 2 * math.pi * k / n),
            math.sin(math.pi / 2 - 2 * math.pi * k / n),
        )
        for k, symbol in enumerate(order)
    }


def _check_nodes(nodes: pd.DataFrame) -> None:
    """Comprueba que la tabla de metricas tiene las columnas y una fila por (fold, moneda)."""
    missing = [c for c in _NODE_COLUMNS if c not in nodes.columns]
    if missing:
        raise ValueError(f"faltan columnas {missing} en la tabla de nodos (network_nodes.csv)")
    if nodes.duplicated(["fold", "symbol"]).any():
        raise ValueError("la tabla de nodos tiene filas repetidas por (fold, symbol)")


def _top_flags(nodes: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Matriz moneda x fold, True si es top: `rank_out <= top_k` y, si hay, `out_strength > 0`."""
    top = nodes["rank_out"] <= top_k
    if "out_strength" in nodes.columns:
        # Como `summarize_leaders` (073): sin fuerza de salida no se lidera, sea cual sea el puesto.
        top &= nodes["out_strength"] > 0
    flags = nodes.assign(_top=top).pivot(index="symbol", columns="fold", values="_top")
    return flags.fillna(False).astype(bool)


def leadership_table(nodes: pd.DataFrame, *, top_k: int = DEFAULT_TOP_K) -> pd.DataFrame:
    """Puesto de `rank_out` por moneda y fold, solo de las que entran en el top `top_k` alguna vez.

    Las filas van por veces en el top, mediana del puesto y simbolo; `NaN` si la moneda no esta.
    Con `out_strength` en la tabla, una moneda con `out_strength <= 0` no cuenta como top.
    """
    if top_k < 1:
        raise ValueError(f"top_k debe ser >= 1: {top_k}")
    _check_nodes(nodes)
    if nodes["rank_out"].isna().any():
        raise ValueError("la tabla de nodos tiene `rank_out` con NaN")
    table = nodes.pivot(index="symbol", columns="fold", values="rank_out").astype("float64")
    table = table[sorted(table.columns)]
    table.columns.name = "fold"
    flags = _top_flags(nodes, top_k).reindex(index=table.index, columns=table.columns)
    n_top = flags.sum(axis=1)
    keep = n_top > 0
    table, n_top = table[keep], n_top[keep]
    if table.empty:
        raise ValueError(f"ninguna moneda entra en el top {top_k} de ningun fold")
    order = (
        pd.DataFrame(
            {"n_top": -n_top, "median": table.median(axis=1), "name": table.index},
            index=table.index,
        )
        .sort_values(["n_top", "median", "name"], kind="stable")
        .index
    )
    return table.loc[order]


def _category(symbol: str, categories: Mapping[str, str]) -> str:
    """Categoria de la moneda para el color; las que no conoce la paleta van como `otra`."""
    category = categories.get(symbol, OTHER_CATEGORY)
    return category if category in KNOWN_CATEGORIES else OTHER_CATEGORY


def quarter_label(fold_label: str) -> str:
    """Etiqueta `AAAATq` del fold cuyo test empieza en `fold_label` (YYYY-MM-DD)."""
    start = pd.Timestamp(fold_label)
    return f"{start.year}T{(start.month - 1) // 3 + 1}"


def draw_circle_label(
    ax: Axes, symbol: str, x: float, y: float, *, fontsize: float, **text_kwargs: object
) -> None:
    """Nombre de la moneda fuera del circulo, alineado hacia el lado en el que cae el nodo."""
    ax.text(
        1.1 * x,
        1.1 * y,
        symbol.removesuffix("USDT"),
        fontsize=fontsize,
        ha="left" if x > 0.05 else "right" if x < -0.05 else "center",
        va="bottom" if y > 0.05 else "top" if y < -0.05 else "center",
        zorder=4,
        **text_kwargs,
    )


def _draw_graph(
    ax: Axes,
    edges: pd.DataFrame,
    order: list[str],
    categories: Mapping[str, str],
    top: set[str],
) -> None:
    """Panel (a): nodos en circulo (area = fuerza de salida) y una flecha por arista."""
    pos = circular_layout(order)
    out_w = edges.groupby("source")["weight"].sum()
    connected = set(edges["source"]) | set(edges["target"])
    top_out = float(out_w.max()) if len(out_w) else 0.0
    max_w = float(edges["weight"].max()) if len(edges) else 0.0
    # Arista a arista, de la mas debil a la mas fuerte para que las fuertes queden encima.
    for row in edges.sort_values("weight", kind="stable").itertuples(index=False):
        share = float(row.weight) / max_w if max_w > 0 else 0.0
        ax.add_patch(
            FancyArrowPatch(
                pos[str(row.source)],
                pos[str(row.target)],
                connectionstyle="arc3,rad=0.15",
                arrowstyle="-|>",
                mutation_scale=7,
                shrinkA=5,
                shrinkB=7,
                linewidth=0.3 + 2.2 * share,
                alpha=0.2 + 0.6 * share,
                color=_POSITIVE_COLOR if float(row.corr) >= 0 else _NEGATIVE_COLOR,
                zorder=1,
            )
        )
    for symbol in order:
        x, y = pos[symbol]
        strength = float(out_w.get(symbol, 0.0))
        area = 25.0 + (700.0 * strength / top_out if top_out > 0 else 0.0)
        color = _CATEGORY_COLORS[_category(symbol, categories)]
        isolated = symbol not in connected
        ax.scatter(
            [x],
            [y],
            s=area,
            facecolors="none" if isolated else color,
            edgecolors=color if isolated else "black",
            linewidths=1.2 if isolated else 0.5,
            zorder=3,
        )
        weight = "bold" if symbol in top else "normal"
        draw_circle_label(ax, symbol, x, y, fontsize=7, fontweight=weight)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    present = sorted({_category(s, categories) for s in order})
    handles = [Patch(color=_CATEGORY_COLORS[c], label=c) for c in present]
    handles += [
        Line2D([], [], color=_POSITIVE_COLOR, label="corr > 0"),
        Line2D([], [], color=_NEGATIVE_COLOR, label="corr < 0"),
        Line2D(
            [], [], marker="o", linestyle="", markerfacecolor="none", color="gray", label="aislada"
        ),
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=6, fontsize=7,
        frameon=False,
    )  # fmt: skip


def _draw_adjacency(
    fig: Figure,
    ax: Axes,
    edges: pd.DataFrame,
    order: list[str],
    categories: Mapping[str, str],
) -> None:
    """Panel (b): matriz de adyacencia con signo, fila = quien adelanta, columna = quien sigue."""
    matrix = build_adjacency(edges, order, signed=True).to_numpy(dtype="float64")
    limit = float(np.abs(matrix).max()) if len(edges) else 0.0
    limit = limit if limit > 0 else 1.0
    # Blanco = 0 = sin arista: aqui es un dato (no hay arista), no un dato que falta.
    image = ax.imshow(
        matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest"
    )  # fmt: skip
    short = [s.removesuffix("USDT") for s in order]
    ax.set_xticks(range(len(order)), short, rotation=90, fontsize=6)
    ax.set_yticks(range(len(order)), short, fontsize=6)
    for _, _, end in category_groups(order, categories, _FIRST)[:-1]:
        ax.axhline(end - 0.5, color="black", linewidth=0.5)
        ax.axvline(end - 0.5, color="black", linewidth=0.5)
    ax.set_xlabel("sigue (target)", fontsize=8)
    ax.set_ylabel("adelanta (source)", fontsize=8)
    ax.set_title("(b) Adyacencia con signo (correlacion)", fontsize=11)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="correlacion")


def _draw_leadership(
    fig: Figure,
    ax: Axes,
    table: pd.DataFrame,
    fold_label: str,
    top_k: int,
    flags: pd.DataFrame,
) -> None:
    """Panel (c): puesto por `rank_out` de las lideres de algun fold, en todos los folds."""
    values = table.to_numpy(dtype="float64")
    cmap = colormaps["YlOrRd_r"].with_extremes(bad=MISSING_COLOR)
    top = float(np.nanmax(values)) if np.isfinite(values).any() else float(top_k)
    vmax = max(top, 2.0)
    image = ax.imshow(
        values, cmap=cmap, vmin=1.0, vmax=vmax, aspect="auto", interpolation="nearest"
    )  # fmt: skip
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            rank = values[i, j]
            if np.isnan(rank):
                continue
            in_top = bool(flags.iloc[i, j])
            ax.text(
                j, i, f"{int(rank)}", ha="center", va="center", fontsize=7,
                color="white" if (rank - 1.0) < 0.5 * (vmax - 1.0) else "black",
                fontweight="bold" if in_top else "normal",
            )  # fmt: skip
            if in_top:
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.5
                    )
                )
    folds = [str(c) for c in table.columns]
    ax.set_xticks(range(len(folds)), [quarter_label(f) for f in folds], rotation=90, fontsize=7)
    ax.set_yticks(range(len(table)), [s.removesuffix("USDT") for s in table.index], fontsize=7)
    if fold_label in folds:
        ax.get_xticklabels()[folds.index(fold_label)].set_fontweight("bold")
    ax.set_title(
        f"(c) Puesto por fuerza de salida en los {len(folds)} folds "
        f"(recuadro = top {top_k}, gris = no esta en el universo)",
        fontsize=11,
    )
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01, label="puesto (1 = lidera)")


def plot_lead_lag_graph(
    edges: pd.DataFrame,
    symbols: Sequence[str],
    categories: Mapping[str, str],
    nodes: pd.DataFrame,
    *,
    fold_label: str,
    top_k: int = DEFAULT_TOP_K,
) -> Figure:
    """Figura de tres paneles: grafo del fold, su adyacencia y el liderazgo en todos los folds.

    `fold_label` es el inicio de test del fold pintado (`YYYY-MM-DD`) y debe estar en `nodes`.
    """
    missing = [c for c in _EDGE_COLUMNS if c not in edges.columns]
    if missing:
        raise ValueError(f"faltan columnas {missing} en las aristas: pasar antes por build_edges")
    for column in ("corr", "weight"):
        if not np.isfinite(edges[column].to_numpy(dtype="float64")).all():
            raise ValueError(f"la columna `{column}` de las aristas tiene valores no finitos")
    if (edges["weight"] < 0).any():
        raise ValueError("hay aristas con `weight` negativo")
    names = list(symbols)
    if not names:
        raise ValueError("no hay monedas que pintar")
    if len(set(names)) != len(names):
        raise ValueError("hay simbolos repetidos")
    unknown = sorted((set(edges["source"]) | set(edges["target"])) - set(names))
    if unknown:
        raise ValueError(f"aristas con simbolos que no estan en la lista: {unknown}")
    _check_nodes(nodes)
    fold_nodes = nodes[nodes["fold"] == fold_label]
    if fold_nodes.empty:
        raise ValueError(f"el fold {fold_label} no esta en la tabla de nodos")
    if set(fold_nodes["symbol"]) != set(names):
        raise ValueError("la tabla de nodos no corresponde a las monedas del fold")
    table = leadership_table(nodes, top_k=top_k)
    top_all = _top_flags(nodes, top_k)
    flags = top_all.reindex(index=table.index, columns=table.columns)
    # Las monedas en negrita son las del top del propio fold (mismo criterio que el panel c).
    top = set(top_all.index[top_all[fold_label]])

    full = {s: categories.get(s, OTHER_CATEGORY) for s in names}
    order = order_by_category(names, full, first=_FIRST)

    fig = Figure(figsize=(17, 16))
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(
        2, 2, width_ratios=[1.2, 1], height_ratios=[1.25, 1],
        left=0.05, right=0.97, top=0.92, bottom=0.05, hspace=0.18, wspace=0.12,
    )  # fmt: skip
    n_edges = len(edges)
    fig.suptitle(
        f"Grafo de lead-lag {quarter_label(fold_label)}: {len(names)} monedas, {n_edges} aristas",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    _draw_graph(ax_a, edges, order, full, top)
    ax_a.set_title(
        "(a) Grafo (flecha: quien adelanta a quien; area = fuerza de salida)", fontsize=11
    )
    _draw_adjacency(fig, fig.add_subplot(grid[0, 1]), edges, order, full)
    _draw_leadership(fig, fig.add_subplot(grid[1, :]), table, fold_label, top_k, flags)
    fig.text(
        0.05,
        0.012,
        "Factor media ajustado en train y proyectado en test; BH y poda de D-58. "
        "Orden: BTC y luego categoria. Descriptivo del fold: no es una feature.",
        fontsize=8,
    )
    return fig


def build_lead_lag_graph_report(
    test_start: pd.Timestamp,
    *,
    nodes: pd.DataFrame | None = None,
    universe: pd.DataFrame | None = None,
    top_k: int = DEFAULT_TOP_K,
    out_dir: str | Path = FIGURES_DIR,
    tables_dir: str | Path = TABLES_DIR,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> LeadLagGraphPaths:
    """Genera la figura y la tabla por moneda del fold que empieza en `test_start`.

    Sin `nodes` calcula las metricas de los 12 folds de D-37 con `study_network` (unos 10 minutos).
    """
    # Valida el inicio de trimestre antes de tocar la cache.
    fold_windows(test_start)
    if top_k < 1:
        raise ValueError(f"top_k debe ser >= 1: {top_k}")
    label = f"{test_start:%Y-%m-%d}"
    frame = load_universe() if universe is None else universe
    if nodes is None:
        logger.info("Sin tabla de nodos: se calculan las metricas de red de los 12 folds")
        nodes = study_network(
            universe=frame, rebuild=rebuild, base_dir=base_dir, cache_dir=cache_dir
        ).nodes
    _check_nodes(nodes)
    if label not in set(nodes["fold"]):
        raise ValueError(f"el fold {label} no esta en la tabla de nodos")

    fold = load_fold(
        test_start, universe=frame, rebuild=rebuild, base_dir=base_dir, cache_dir=cache_dir
    )
    # Factor ajustado solo con train y proyectado en test (D-03); poda de D-58.
    edges = prune_edges(
        fold_edges(fold, MeanFactor),
        min_abs_corr=DEFAULT_MIN_ABS_CORR,
        max_in_degree=DEFAULT_MAX_IN_DEGREE,
    )
    categories = fold_categories(frame, fold)
    figure = plot_lead_lag_graph(edges, fold.kept, categories, nodes, fold_label=label, top_k=top_k)
    png, pdf = save_figure(figure, f"lead_lag_graph_{label}_{_INTERVAL}", out_dir=out_dir)

    tables = resolve_repo_path(tables_dir)
    tables.mkdir(parents=True, exist_ok=True)
    csv = tables / f"lead_lag_graph_{label}_{_INTERVAL}.csv"
    fold_nodes = nodes[nodes["fold"] == label].sort_values("rank_out", kind="stable")
    fold_nodes.to_csv(csv, index=False, float_format="%.10g", lineterminator="\n")
    logger.info(
        "Grafo de lead-lag %s: %d monedas, %d aristas, %s", label, len(fold.kept), len(edges), png
    )
    return LeadLagGraphPaths(png=png, pdf=pdf, csv=csv)
