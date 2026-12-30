"""Figura de memoria: cómo cambia el grafo de lead-lag con el tiempo (MIAX-099).

Solo pinta y combina medidas de grafos por ventana ya guardados (MIAX-091): no estima nada. Es
descriptiva, mira hacia atrás y no alimenta ningún modelo, así que no hay fuga.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from matplotlib import dates as mdates
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

from miax.eval.graph_windows import FIRST_END, LAST_END, load_window_graphs, window_ends
from miax.graph.contract import FoldGraph
from miax.graph.persistence import disjoint_chains, edge_frequency
from miax.graph.stability import observable_symbols, similarity_table
from miax.ingest.universe import load_universe
from miax.utils.logging import get_logger
from miax.viz.graph3d import OTHER_CATEGORY
from miax.viz.lead_lag_graph import circular_layout, quarter_label
from miax.viz.raw_correlation import FIGURES_DIR, MISSING_COLOR, order_by_category, save_figure

logger = get_logger(__name__)

WINDOW_MONTHS = 3
DEFAULT_MIN_OBSERVABLE = 12
DEFAULT_MIN_SHARE = 0.5
STATUS_COLUMNS = ["source", "target", "weight", "status"]
# Límite de D-93 para la mediana del exceso de Jaccard: por debajo, casi como el azar.
_MEDIAN_LIMIT = 0.2
# Ancho en pulgadas: al reducirlo a 16 cm, el texto de 7,7 pt o más queda en 6 pt o más.
_WIDTH = 8.0
_STEM = "graph_evolution_3m"
_FIRST = "BTCUSDT"
_BUILD_HINT = "ejecute `python -m miax.eval graph-windows --jobs 6`"

# Azul y naranja (Okabe-Ito): se distinguen con daltonismo; el gris va además discontinuo.
_STATUS_COLORS = {"kept": "#0072b2", "new": "#e69f00", "unknown": "#8c8c8c"}
_STATUS_LABELS = {
    "kept": "ya estaba 3 meses antes",
    "new": "no estaba",
    "unknown": "no comparable (moneda fuera de la ventana anterior)",
}
_METHOD_STYLES = {
    "lead_lag": ("Correlación adelantada", "#009e73", "--", "s"),
    "pcmci": ("PCMCI", "#332288", "-", "o"),
}
_PRESENT_COLOR = "#332288"
_TEXT_COLOR = "#191919"
_LEFT, _RIGHT = 0.135, 0.875
_TITLE = "La mayoría de las relaciones estimadas con 3 meses\nno se repite al trimestre siguiente"
_TITLE_CORE = "; un núcleo pequeño se mantiene"
_NOTE = (
    "A → B: A adelanta a B. En (a), punto gris claro: moneda que no se podía observar en esa "
    "ventana.\n"
    "Cada ventana son 3 meses de datos. PCMCI trabaja a 5 minutos; la correlación adelantada, "
    "a 1 minuto y con poda.\n"
    "En (b) y (c) las ventanas avanzan mes a mes y se solapan: las columnas no son pruebas "
    "independientes.\n"
    "No se marcan crisis porque con estos grafos no se pueden fechar cambios. Figura descriptiva."
)


class GraphEvolutionPaths(NamedTuple):
    """Ficheros que escribe `build_graph_evolution_report`."""

    png: Path
    pdf: Path


def edge_status(current: FoldGraph, previous: FoldGraph) -> pd.DataFrame:
    """Relaciones de `current` marcadas como `kept`, `new` o `unknown` respecto a `previous`.

    `unknown` es la que tiene alguna de las dos monedas sin observar en `previous`.
    """
    if current.method != previous.method:
        raise ValueError(f"grafos de métodos distintos: {current.method} y {previous.method}")
    # Sin fuga: descriptivo; `previous` es una ventana anterior, solo se mira hacia atrás.
    before = set(zip(*(previous.to_edges()[c] for c in ("source", "target")), strict=True))
    observable = set(observable_symbols(previous))
    edges = current.to_edges()
    status = [
        "kept"
        if (source, target) in before
        else "new"
        if source in observable and target in observable
        else "unknown"
        for source, target in zip(edges["source"], edges["target"], strict=True)
    ]
    return edges.assign(status=status)[STATUS_COLUMNS]


def core_presence(
    graphs: Sequence[FoldGraph],
    *,
    min_observable: int = DEFAULT_MIN_OBSERVABLE,
    min_share: float = DEFAULT_MIN_SHARE,
) -> pd.DataFrame:
    """Presencia por ventana de las parejas que persisten: 1 está, 0 no está, `NaN` sin observar.

    Filas `"BNB → CAKE"` de mayor a menor `share`; columnas, el fin de cada ventana de un método.
    """
    # Sin fuga: resumen descriptivo de toda la historia; no alimenta ningún modelo.
    if len({g.method for g in graphs}) > 1:
        raise ValueError("core_presence exige grafos de un solo método")
    ordered = sorted(graphs, key=lambda g: g.estimation_end)
    table = edge_frequency(disjoint_chains(ordered), min_observable=min_observable)
    core = table[table["share"] >= min_share]
    pairs = list(zip(core["source"], core["target"], strict=True))
    columns = []
    for graph in ordered:
        observable = set(observable_symbols(graph))
        edges = graph.to_edges()
        present = set(zip(edges["source"], edges["target"], strict=True))
        columns.append(
            [
                float((s, t) in present) if s in observable and t in observable else np.nan
                for s, t in pairs
            ]
        )
    return pd.DataFrame(
        np.array(columns, dtype="float64").reshape(len(ordered), len(pairs)).T,
        index=[f"{s.removesuffix('USDT')} → {t.removesuffix('USDT')}" for s, t in pairs],
        columns=pd.DatetimeIndex([g.estimation_end for g in ordered]),
    )


def _check_graphs(graphs: Sequence[FoldGraph], method: str) -> dict[pd.Timestamp, FoldGraph]:
    """Comprueba método, ventana y fines sin repetir; devuelve los grafos por fin de ventana."""
    if not graphs:
        raise ValueError(f"no hay grafos de {method}")
    if any(g.method != method for g in graphs):
        raise ValueError(f"se esperaban solo grafos de {method}")
    if any(g.params.get("window_months") != WINDOW_MONTHS for g in graphs):
        raise ValueError(f"los grafos deben ser de ventanas de {WINDOW_MONTHS} meses")
    by_end = {g.estimation_end: g for g in graphs}
    if len(by_end) != len(graphs):
        raise ValueError(f"hay ventanas de {method} repetidas")
    return by_end


def _year_end_pairs(
    by_end: Mapping[pd.Timestamp, FoldGraph],
) -> list[tuple[FoldGraph, FoldGraph]]:
    """`(ventana, la anterior)` de cada ventana que acaba en enero y tiene la de 3 meses antes."""
    pairs = []
    for end in sorted(by_end):
        # Sin fuga: descriptivo; se resta, así que se compara con una ventana anterior.
        previous = end - pd.DateOffset(months=WINDOW_MONTHS)
        if end.month == 1 and previous in by_end:
            pairs.append((by_end[end], by_end[previous]))
    return pairs


def _excess_series(by_end: Mapping[pd.Timestamp, FoldGraph]) -> pd.Series:
    """Exceso de Jaccard de cada ventana con la de 3 meses antes, en una rejilla mensual."""
    values = {}
    for end, graph in by_end.items():
        # Sin fuga: descriptivo; la otra ventana acaba donde empieza esta y no comparten datos.
        previous = by_end.get(end - pd.DateOffset(months=WINDOW_MONTHS))
        if previous is not None:
            values[end] = similarity_table([previous, graph])["jaccard_excess"].iloc[0]
    months = pd.date_range(min(by_end), max(by_end), freq="MS")
    # Un mes sin ventana 3 meses antes, como los tres primeros, queda en NaN y no se rellena.
    return pd.Series(values, dtype="float64").reindex(months)


def _spread_angles(angles: Sequence[float], min_gap: float) -> list[float]:
    """Separa ángulos ordenados de forma creciente hasta que disten al menos `min_gap`."""
    spread = list(angles)
    n = len(spread)
    if n < 2:
        return spread
    gap = min(min_gap, 2 * math.pi / n)
    for _ in range(200):
        moved = False
        for i in range(n):
            j = (i + 1) % n
            turn = 2 * math.pi if j == 0 else 0.0
            short = gap - (spread[j] + turn - spread[i])
            if short > 1e-6:
                spread[i] -= short / 2
                spread[j] += short / 2
                moved = True
        if not moved:
            break
    return spread


def _draw_labels(ax: Axes, symbols: Sequence[str], pos: Mapping[str, tuple[float, float]]) -> None:
    """Nombres en dirección radial, separados para que no se pisen y unidos a su nodo."""
    angle = {s: math.atan2(pos[s][1], pos[s][0]) % (2 * math.pi) for s in symbols}
    ordered = sorted(symbols, key=angle.__getitem__)
    placed = _spread_angles([angle[s] for s in ordered], math.radians(15))
    for symbol, theta in zip(ordered, placed, strict=True):
        x, y = pos[symbol]
        cos, sin = math.cos(theta), math.sin(theta)
        ax.plot([1.03 * x, 1.14 * cos], [1.03 * y, 1.14 * sin], color="#b0b0b0", lw=0.5, zorder=2)
        flip = cos < 0
        ax.text(
            1.16 * cos,
            1.16 * sin,
            symbol.removesuffix("USDT"),
            fontsize=7.7,
            rotation=math.degrees(theta) + (180 if flip else 0),
            rotation_mode="anchor",
            ha="right" if flip else "left",
            va="center",
            color=_TEXT_COLOR,
            zorder=4,
        )


def _draw_ring(
    ax: Axes,
    graph: FoldGraph,
    previous: FoldGraph,
    order: Sequence[str],
    core: set[str],
    max_weight: float,
) -> None:
    """Grafo circular de una ventana, con las posiciones y la escala comunes a todas."""
    pos = circular_layout(order)
    edges = edge_status(graph, previous)
    layer = {"unknown": 1, "new": 2, "kept": 3}
    for row in edges.sort_values("weight", kind="stable").itertuples(index=False):
        share = float(row.weight) / max_weight if max_weight > 0 else 0.0
        kept = row.status == "kept"
        ax.add_patch(
            FancyArrowPatch(
                pos[str(row.source)],
                pos[str(row.target)],
                connectionstyle="arc3,rad=0.15",
                arrowstyle="-|>",
                mutation_scale=7,
                shrinkA=1,
                shrinkB=2,
                linewidth=(0.6 if kept else 0.3) + 1.8 * share,
                linestyle="--" if row.status == "unknown" else "-",
                color=_STATUS_COLORS[row.status],
                alpha=0.95 if kept else 0.6,
                zorder=layer[row.status],
            )
        )
    observable = set(observable_symbols(graph))
    for symbol in order:
        x, y = pos[symbol]
        seen = symbol in observable
        ax.scatter(
            [x],
            [y],
            s=9 if seen else 4,
            color="#333333" if seen else MISSING_COLOR,
            linewidths=0,
            zorder=4,
        )
    _draw_labels(ax, [s for s in order if s in core and s in observable], pos)
    # Margen amplio: deja sitio a los nombres sin invadir el grafo de al lado.
    ax.set_xlim(-1.85, 1.85)
    ax.set_ylim(-1.85, 1.85)
    ax.set_aspect("equal")
    ax.axis("off")
    kept = int((edges["status"] == "kept").sum())
    comparable = kept + int((edges["status"] == "new").sum())
    ax.set_title(
        f"{_window_quarter(graph)}\n{len(edges)} relaciones,\n"
        f"{kept} de {comparable} comparables\nya estaban",
        fontsize=8.5,
        pad=2,
    )


def _window_quarter(graph: FoldGraph) -> str:
    """Trimestre `AAAATq` que cubre la ventana del grafo."""
    return quarter_label(f"{graph.estimation_start:%Y-%m-%d}")


def _decimal(value: float, _position: int | None = None) -> str:
    """Número con coma decimal, como se escribe en la memoria."""
    return f"{value:.2f}".replace(".", ",")


def _draw_series(ax: Axes, series: Mapping[str, pd.Series]) -> None:
    """Panel (b): exceso de Jaccard a 3 meses de cada método, con sus dos referencias."""
    for method, values in series.items():
        label, color, style, marker = _METHOD_STYLES[method]
        ax.plot(
            mdates.date2num(values.index),
            values.to_numpy(),
            color=color,
            linestyle=style,
            marker=marker,
            markersize=3,
            linewidth=1.3,
            label=label,
        )
    finite = np.concatenate([v.dropna().to_numpy() for v in series.values()])
    low = min(float(finite.min()) if finite.size else 0.0, 0.0)
    high = max(float(finite.max()) if finite.size else 0.0, _MEDIAN_LIMIT)
    pad = 0.08 * (high - low)
    ax.set_ylim(low - pad, high + 3 * pad)
    references = (
        (0.0, "azar", "-"),
        (_MEDIAN_LIMIT, "límite\nfijado para\nla mediana", ":"),
    )
    for level, text, style in references:
        ax.axhline(level, color="#555555", linestyle=style, linewidth=1.0, zorder=1)
        # Rótulo en el margen derecho, fuera del eje: no tapa datos.
        ax.annotate(
            f"{_decimal(level)}: {text}" if level else text,
            (1.0, level),
            xycoords=ax.get_yaxis_transform(),
            xytext=(3, 0),
            textcoords="offset points",
            fontsize=8,
            color=_TEXT_COLOR,
            va="center",
            annotation_clip=False,
        )
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(FuncFormatter(_decimal))
    ax.set_ylabel("exceso de Jaccard", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8)
    ax.set_title(
        "(b) Parecido con la ventana de 3 meses antes, sin datos en común (0 = azar, 1 = iguales)",
        fontsize=9.5,
        loc="left",
    )


def _draw_core(ax: Axes, presence: pd.DataFrame) -> None:
    """Panel (c): una fila por pareja persistente y una columna por ventana mensual."""
    share = "la mitad" if DEFAULT_MIN_SHARE == 0.5 else f"el {DEFAULT_MIN_SHARE:.0%}"
    ax.set_title(
        f"(c) Núcleo de PCMCI: parejas observables en {DEFAULT_MIN_OBSERVABLE} ventanas o más\n"
        f"y presentes en al menos {share}",
        fontsize=9.5,
        loc="left",
        pad=16,
    )
    if presence.empty:
        ax.text(
            0.5,
            0.5,
            "Ninguna pareja cumple el criterio",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
        )
        ax.set_yticks([])
        return
    months = pd.date_range(presence.columns.min(), presence.columns.max(), freq="MS")
    matrix = presence.reindex(columns=months).to_numpy(dtype="float64")
    # Cada celda va centrada en el fin de su ventana, en el mismo eje de fechas que (b).
    centers = mdates.date2num(months)
    edges = np.concatenate(
        [[centers[0] - 15], (centers[:-1] + centers[1:]) / 2, [centers[-1] + 15]]
    )
    colors = ListedColormap(["#ffffff", _PRESENT_COLOR]).with_extremes(bad=MISSING_COLOR)
    ax.pcolormesh(
        edges,
        np.arange(len(presence) + 1) - 0.5,
        np.ma.masked_invalid(matrix),
        cmap=colors,
        vmin=0,
        vmax=1,
        edgecolors="#c4c4c4",
        linewidth=0.4,
    )
    ax.set_ylim(len(presence) - 0.5, -0.5)
    ax.set_yticks(range(len(presence)), presence.index, fontsize=8)
    ax.tick_params(axis="y", length=0)
    for row, (_, values) in enumerate(presence.iterrows()):
        ax.annotate(
            f"{int(values.sum())}/{int(values.count())}",
            (1.008, row),
            xycoords=ax.get_yaxis_transform(),
            va="center",
            fontsize=8,
            color=_TEXT_COLOR,
            annotation_clip=False,
        )
    ax.annotate(
        "está/observable",
        (1.0, 1.0),
        xycoords="axes fraction",
        xytext=(34, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8,
    )
    ax.legend(
        handles=[
            Patch(facecolor=_PRESENT_COLOR, label="está"),
            Patch(facecolor="white", edgecolor="#9a9a9a", label="no está"),
            Patch(facecolor=MISSING_COLOR, label="no se podía observar"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        bbox_transform=ax.transAxes,
        borderaxespad=3.6,
        ncol=3,
        frameon=False,
        fontsize=8,
    )


def plot_graph_evolution(
    pcmci: Sequence[FoldGraph],
    lead_lag: Sequence[FoldGraph],
    categories: Mapping[str, str],
) -> Figure:
    """Figura de tres paneles: grafos de fin de año, parecido a 3 meses y núcleo que persiste.

    Recibe los grafos por ventana de 3 meses de cada método, sin meses en medio que falten, y la
    categoría de cada moneda.
    """
    by_end = {
        "lead_lag": _check_graphs(lead_lag, "lead_lag"),
        "pcmci": _check_graphs(pcmci, "pcmci"),
    }
    years = _year_end_pairs(by_end["pcmci"])
    if not years:
        raise ValueError(
            "no hay ninguna ventana de PCMCI que acabe en enero con la de 3 meses antes"
        )
    presence = core_presence(pcmci)
    core = {f"{name}USDT" for pair in presence.index for name in pair.split(" → ")}
    names = sorted(set().union(*(graph.symbols for graph, _ in years)))
    order = order_by_category(
        names, {s: categories.get(s, OTHER_CATEGORY) for s in names}, first=_FIRST
    )
    max_weight = max((float(graph.weight.max()) for graph, _ in years), default=0.0)

    # Alturas en pulgadas: la de (c) crece con las parejas, con tope para que quepa en un A4.
    core_height = min(max(len(presence), 4) * 0.145, 3.4)
    height = 7.5 + core_height
    fig = Figure(figsize=(_WIDTH, height))
    FigureCanvasAgg(fig)

    def axes_at(left: float, top: float, width: float, tall: float) -> Axes:
        """Ejes con `top` y `tall` en pulgadas desde el borde superior."""
        return fig.add_axes((left, 1 - (top + tall) / height, width, tall / height))

    def y_at(top: float) -> float:
        """Altura relativa de un punto a `top` pulgadas del borde superior."""
        return 1 - top / height

    fig.suptitle(
        _TITLE + ("" if presence.empty else _TITLE_CORE),
        fontsize=12,
        fontweight="bold",
        y=y_at(0.08),
    )
    fig.text(
        0.015,
        y_at(0.73),
        "(a) PCMCI en el cuarto trimestre de cada año (nombres: monedas del núcleo de (c))",
        fontsize=9.5,
    )
    # Hueco para cinco años: con menos, los círculos no crecen y se centran.
    width = 0.99 / max(len(years), 5)
    for column, (graph, previous) in enumerate(years):
        left = 0.5 + (column - len(years) / 2) * width
        ax = axes_at(left, 1.4, width, _WIDTH * width)
        _draw_ring(ax, graph, previous, order, core, max_weight)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=_STATUS_COLORS[k],
                linewidth=2,
                linestyle="--" if k == "unknown" else "-",
                label=_STATUS_LABELS[k],
            )
            for k in _STATUS_COLORS
        ],
        loc="center",
        bbox_to_anchor=(0.5, y_at(3.12)),
        ncol=len(_STATUS_COLORS),
        frameon=False,
        fontsize=8,
    )

    series_ax = axes_at(_LEFT, 3.55, _RIGHT - _LEFT, 1.6)
    core_ax = axes_at(_LEFT, 5.95, _RIGHT - _LEFT, core_height)
    _draw_series(series_ax, {m: _excess_series(g) for m, g in by_end.items()})
    _draw_core(core_ax, presence)
    ends = [end for graphs in by_end.values() for end in graphs]
    limits = mdates.date2num(min(ends)) - 15, mdates.date2num(max(ends)) + 15
    for ax in (series_ax, core_ax):
        ax.set_xlim(*limits)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", labelsize=8)
    core_ax.set_xlabel("fin de la ventana", fontsize=8, labelpad=1)
    fig.text(0.015, 0.08 / height, _NOTE, fontsize=8, color=_TEXT_COLOR, linespacing=1.4)
    return fig


def _load_complete(method: str, cache_dir: str | Path | None) -> list[FoldGraph]:
    """Grafos de todas las ventanas de `FIRST_END` a `LAST_END`; `ValueError` si falta alguna."""
    try:
        graphs = load_window_graphs(
            method,
            window_months=WINDOW_MONTHS,
            cache_dir=cache_dir,
            first_end=FIRST_END,
            last_end=LAST_END,
        )
    except ValueError as exc:
        raise ValueError(f"{exc}; {_BUILD_HINT}") from exc
    have = {g.estimation_end for g in graphs}
    missing = [f"{end:%Y-%m}" for end in window_ends(FIRST_END, LAST_END) if end not in have]
    if missing:
        raise ValueError(
            f"faltan {len(missing)} grafos de {method} (ventanas que acaban en "
            f"{', '.join(missing)}); {_BUILD_HINT}"
        )
    return graphs


def build_graph_evolution_report(
    *,
    universe: pd.DataFrame | None = None,
    out_dir: str | Path = FIGURES_DIR,
    cache_dir: str | Path | None = None,
) -> GraphEvolutionPaths:
    """Genera la figura con los grafos por ventana de 3 meses ya guardados."""
    pcmci = _load_complete("pcmci", cache_dir)
    lead_lag = _load_complete("lead_lag", cache_dir)
    frame = load_universe() if universe is None else universe
    categories = dict(zip(frame["symbol"], frame["category"], strict=True))
    figure = plot_graph_evolution(pcmci, lead_lag, categories)
    png, pdf = save_figure(figure, _STEM, out_dir=out_dir)
    logger.info("Evolución del grafo: %s", png)
    return GraphEvolutionPaths(png=png, pdf=pdf)
