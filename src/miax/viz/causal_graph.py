"""Figura de memoria: grafo de correlacion cruzada frente al de PCMCI (MIAX-089).

Solo pinta la tabla de pares de MIAX-085 (train de cada fold): no calcula nada ni mira el test.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Patch

from miax.eval.beta_study import fold_windows
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.eval.pcmci_vs_corr import share, study_pcmci_vs_corr
from miax.features.panel_store import PANEL_DIR
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.logging import get_logger
from miax.viz.graph3d import OTHER_CATEGORY
from miax.viz.lead_lag_graph import circular_layout, draw_circle_label, quarter_label
from miax.viz.raw_correlation import FIGURES_DIR, order_by_category, save_figure

logger = get_logger(__name__)

REQUIRED_COLUMNS = ["fold", "source", "target", "corr", "val_pcmci", "status"]
STATUSES = ("survives", "dropped", "new", "none", "untested")
STATUS_COLORS = {"survives": "#257de0", "dropped": "#f47230", "new": "#00b894"}
STATUS_LABELS = {
    "survives": "sobrevive (en los dos)",
    "dropped": "cae (solo correlación)",
    "new": "nueva (solo PCMCI)",
}
# Estados que forman cada grafo.
_CORR_STATUSES = ("survives", "dropped")
_PCMCI_STATUSES = ("survives", "new")

_NODE_COLOR = "#4d4d4d"
_TEXT_COLOR = "#191919"
_NODE_MIN_AREA = 25.0
_NODE_EXTRA_AREA = 420.0
_FIRST = "BTCUSDT"
_NOTE = (
    "La flecha va de la moneda que adelanta a la que sigue. "
    "El grosor es |correlación| en (a) y |correlación parcial| en (b).\n"
    "El círculo crece con la suma de los pesos de las flechas que salen. "
    "Las escalas son las mismas en (a) y (b).\n"
    "La correlación de (a) lleva p-valor analítico (t de Student), no el de permutación.\n"
    "Residuos a 5 min del train de cada fold, Benjamini-Hochberg al 5 % y sin podar. "
    "Figura descriptiva: no es una feature.\n"
    "Que una relación caiga no demuestra que fuera falsa ni indirecta: la mayoría cae porque "
    "PCMCI trabaja con menos filas (MIAX-086, docs/datos/aristas-indirectas.md)."
)


class CausalGraphPaths(NamedTuple):
    """Ficheros que escribe `build_causal_graph_report`."""

    png: Path
    pdf: Path


def _check_pairs(pairs: pd.DataFrame) -> None:
    """Comprueba columnas, una fila por (fold, source, target) y estados conocidos."""
    missing = [c for c in REQUIRED_COLUMNS if c not in pairs.columns]
    if missing:
        raise ValueError(f"faltan columnas {missing} en la tabla de pares (pcmci_vs_corr_pairs)")
    keys = pairs[["fold", "source", "target"]]
    if (keys.isna() | keys.eq("")).any(axis=None):
        raise ValueError("la tabla de pares tiene `fold`, `source` o `target` vacíos")
    if pairs.duplicated(["fold", "source", "target"]).any():
        raise ValueError("la tabla de pares tiene filas repetidas por (fold, source, target)")
    unknown = sorted({str(s) for s in pairs["status"] if s not in STATUSES})
    if unknown:
        raise ValueError(f"estados desconocidos en la tabla de pares: {unknown}")


def status_counts(pairs: pd.DataFrame) -> pd.DataFrame:
    """Aristas por fold que sobreviven, caen y son nuevas, y que parte de la correlacion sobrevive.

    `survive_share` es `NaN` en un fold sin aristas de correlacion.
    """
    kinds = list(STATUS_COLORS)
    folds = pd.Index(sorted(pairs["fold"].unique()), name="fold")
    counts = pd.crosstab(pairs["fold"], pairs["status"])
    counts = counts.reindex(index=folds, columns=kinds, fill_value=0).astype("int64")
    counts.columns.name = None
    counts["survive_share"] = [
        share(row.survives, row.survives + row.dropped) for row in counts.itertuples()
    ]
    return counts


def _fold_edges(fold_pairs: pd.DataFrame, statuses: tuple[str, ...], column: str) -> pd.DataFrame:
    """Aristas de un grafo con su peso `|column|`, de la mas debil a la mas fuerte."""
    edges = fold_pairs[fold_pairs["status"].isin(statuses)]
    weight = np.abs(edges[column].to_numpy(dtype="float64"))
    if not np.isfinite(weight).all():
        raise ValueError(f"la columna `{column}` tiene valores no finitos en aristas que se pintan")
    return edges.assign(weight=weight).sort_values("weight", kind="stable")


def _draw_panel(
    ax: Axes,
    edges: pd.DataFrame,
    order: list[str],
    *,
    max_weight: float,
    max_strength: float,
    title: str,
) -> None:
    """Un grafo circular; las dos escalas son comunes a los dos paneles para poder compararlos."""
    pos = circular_layout(order)
    strength = edges.groupby("source")["weight"].sum()
    for row in edges.itertuples(index=False):
        relative = float(row.weight) / max_weight if max_weight > 0 else 0.0
        ax.add_patch(
            FancyArrowPatch(
                pos[str(row.source)],
                pos[str(row.target)],
                connectionstyle="arc3,rad=0.15",
                arrowstyle="-|>",
                mutation_scale=8,
                shrinkA=6,
                shrinkB=8,
                linewidth=0.5 + 3.0 * relative,
                alpha=0.35 + 0.5 * relative,
                color=STATUS_COLORS[row.status],
                # Las que caen, debajo para no tapar las que sobreviven.
                zorder=1 if row.status == "dropped" else 2,
            )
        )
    for symbol in order:
        x, y = pos[symbol]
        relative = float(strength.get(symbol, 0.0)) / max_strength if max_strength > 0 else 0.0
        ax.scatter(
            [x],
            [y],
            s=_NODE_MIN_AREA + _NODE_EXTRA_AREA * relative,
            color=_NODE_COLOR,
            edgecolors="white",
            linewidths=1.0,
            zorder=3,
        )
        draw_circle_label(ax, symbol, x, y, fontsize=8, color=_TEXT_COLOR)
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.22, 1.22)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=13)


def _draw_folds(ax: Axes, counts: pd.DataFrame, fold_label: str) -> None:
    """Dos barras apiladas por fold (correlacion y PCMCI) y el % de la correlacion que sobrevive."""
    x = np.arange(len(counts))
    for offset, statuses in ((-0.2, _CORR_STATUSES), (0.2, _PCMCI_STATUSES)):
        bottom = np.zeros(len(counts))
        for status in statuses:
            height = counts[status].to_numpy()
            ax.bar(
                x + offset,
                height,
                0.36,
                bottom=bottom,
                color=STATUS_COLORS[status],
                edgecolor="white",
                linewidth=1.5,
            )
            bottom += height
    for i, row in enumerate(counts.itertuples()):
        text = "–" if np.isnan(row.survive_share) else f"{100 * row.survive_share:.0f} %"
        ax.annotate(
            text,
            (i - 0.2, row.survives + row.dropped),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=_TEXT_COLOR,
        )
    folds = [str(f) for f in counts.index]
    ax.set_xticks(x, [quarter_label(f) for f in folds])
    ax.get_xticklabels()[folds.index(fold_label)].set_fontweight("bold")
    tallest = max(
        (counts["survives"] + counts["dropped"]).max(),
        (counts["survives"] + counts["new"]).max(),
    )
    # Margen arriba para que la etiqueta de la barra mas alta no roce el borde.
    ax.set_ylim(0, max(float(tallest), 1.0) * 1.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.set_ylabel("aristas")
    ax.set_title(
        f"(c) Los {len(folds)} folds: barra izquierda, correlación; barra derecha, PCMCI. "
        "Encima, % de la correlación que sobrevive",
        fontsize=12,
    )


def plot_causal_graph(
    pairs: pd.DataFrame, categories: Mapping[str, str], *, fold_label: str
) -> Figure:
    """Figura de tres paneles: grafo de correlacion y de PCMCI de un fold, y recuento por fold.

    `fold_label` es el inicio de test del fold pintado (`YYYY-MM-DD`) y debe estar en `pairs`.
    """
    _check_pairs(pairs)
    fold_pairs = pairs[pairs["fold"] == fold_label]
    if fold_pairs.empty:
        raise ValueError(f"el fold {fold_label} no esta en la tabla de pares")
    corr_edges = _fold_edges(fold_pairs, _CORR_STATUSES, "corr")
    pcmci_edges = _fold_edges(fold_pairs, _PCMCI_STATUSES, "val_pcmci")

    names = sorted(set(fold_pairs["source"]) | set(fold_pairs["target"]))
    full = {s: categories.get(s, OTHER_CATEGORY) for s in names}
    order = order_by_category(names, full, first=_FIRST)

    both = (corr_edges, pcmci_edges)
    max_weight = max((float(e["weight"].max()) for e in both if len(e)), default=0.0)
    max_strength = max(
        (float(e.groupby("source")["weight"].sum().max()) for e in both if len(e)), default=0.0
    )

    fig = Figure(figsize=(15, 13))
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(
        2, 2, height_ratios=[1.55, 1],
        left=0.05, right=0.97, top=0.9, bottom=0.14, hspace=0.16, wspace=0.04,
    )  # fmt: skip
    panels = (
        (corr_edges, "(a) Correlación cruzada"),
        (pcmci_edges, "(b) PCMCI"),
    )
    for column, (edges, name) in enumerate(panels):
        _draw_panel(
            fig.add_subplot(grid[0, column]),
            edges,
            order,
            max_weight=max_weight,
            max_strength=max_strength,
            title=f"{name}: {len(edges)} aristas",
        )
    _draw_folds(fig.add_subplot(grid[1, :]), status_counts(pairs), fold_label)
    fig.legend(
        handles=[Patch(color=STATUS_COLORS[k], label=STATUS_LABELS[k]) for k in STATUS_COLORS],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=len(STATUS_COLORS),
        frameon=False,
        fontsize=11,
    )
    fig.suptitle(
        f"De la correlación al grafo causal, {quarter_label(fold_label)}: {len(order)} monedas",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )
    fig.text(0.05, 0.015, _NOTE, fontsize=9, color=_TEXT_COLOR, linespacing=1.5)
    return fig


def build_causal_graph_report(
    test_start: pd.Timestamp,
    *,
    pairs: pd.DataFrame | None = None,
    universe: pd.DataFrame | None = None,
    out_dir: str | Path = FIGURES_DIR,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
    jobs: int = 1,
) -> CausalGraphPaths:
    """Genera la figura del fold que empieza en `test_start`.

    Sin `pairs` calcula los folds de D-37: unos 14 minutos con 6 procesos; en serie, bastante más.
    """
    # Valida el inicio de trimestre antes de tocar datos.
    fold_windows(test_start)
    label = f"{test_start:%Y-%m-%d}"
    # Sin tabla solo se calculan los folds de D-37: se comprueba antes de lanzar el estudio.
    if pairs is None and label not in DEFAULT_TESTS:
        raise ValueError(f"el fold {label} no es uno de los folds de D-37 ({DEFAULT_TESTS})")
    frame = load_universe() if universe is None else universe
    if pairs is None:
        logger.info(
            "Sin tabla de pares: se calculan los 12 folds (unos 14 minutos con 6 procesos; "
            "en serie, bastante más); se puede pasar pcmci_vs_corr_pairs.csv"
        )
        pairs = study_pcmci_vs_corr(
            universe=frame,
            jobs=jobs,
            rebuild=rebuild,
            base_dir=base_dir,
            cache_dir=cache_dir,
        ).pairs
    _check_pairs(pairs)
    if label not in set(pairs["fold"]):
        raise ValueError(f"el fold {label} no esta en la tabla de pares")
    # Categorias del universo del trimestre, sin cargar el fold: no hace falta la cache.
    rows = frame[frame["period_start"].map(lambda m: pd.Timestamp(m) == test_start)]
    categories = dict(zip(rows["symbol"], rows["category"], strict=True))
    figure = plot_causal_graph(pairs, categories, fold_label=label)
    png, pdf = save_figure(figure, f"causal_graph_{label}_5m", out_dir=out_dir)
    logger.info("Grafo causal %s: %s", label, png)
    return CausalGraphPaths(png=png, pdf=pdf)
