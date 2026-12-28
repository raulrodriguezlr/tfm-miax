"""Visor 3D interactivo del grafo de lead-lag de un fold: datos a JSON y HTML autocontenido."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from miax.eval.beta_study import FoldData, fold_windows, load_fold
from miax.eval.factor_sensitivity import fold_edges
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph.prune import DEFAULT_MAX_IN_DEGREE, DEFAULT_MIN_ABS_CORR, prune_edges
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

VISOR_DIR = "visualizacion"
VISOR_TEMPLATE = f"{VISOR_DIR}/grafo-3d/plantilla.html"
VISOR_OUT_DIR = f"{VISOR_DIR}/salida"
DATA_MARKER = "/*DATA*/null"
# Categorias que conoce la leyenda de la plantilla; cualquier otra se pinta como "otra".
KNOWN_CATEGORIES = ("l1", "l2", "defi", "meme", "ai", "infra", "gaming", "exchange")
OTHER_CATEGORY = "otra"

_EDGE_COLUMNS = ["source", "target", "lag", "corr", "weight"]
_QUOTE = "USDT"


def _short_id(symbol: str) -> str:
    """Quita el sufijo de la divisa de cotizacion (`BTCUSDT` pasa a `BTC`)."""
    return symbol[: -len(_QUOTE)] if symbol.endswith(_QUOTE) and symbol != _QUOTE else symbol


def graph3d_data(
    edges: pd.DataFrame,
    symbols: Sequence[str],
    categories: Mapping[str, str],
    *,
    label: str,
) -> dict[str, object]:
    """Convierte aristas podadas y monedas en el JSON del visor: nodos (todos), aristas y fold."""
    missing = [c for c in _EDGE_COLUMNS if c not in edges.columns]
    if missing:
        raise ValueError(f"faltan columnas {missing} en las aristas: pasar antes por build_edges")
    known = set(symbols)
    if len(known) != len(symbols):
        raise ValueError("hay simbolos repetidos")
    unknown = sorted((set(edges["source"]) | set(edges["target"])) - known)
    if unknown:
        raise ValueError(f"aristas con simbolos que no estan en la lista: {unknown}")

    out_w = edges.groupby("source")["weight"].sum()
    in_w = edges.groupby("target")["weight"].sum()
    nodes = []
    for symbol in symbols:
        category = categories.get(symbol, OTHER_CATEGORY)
        nodes.append(
            {
                "id": _short_id(symbol),
                "cat": category if category in KNOWN_CATEGORIES else OTHER_CATEGORY,
                "out": round(float(out_w.get(symbol, 0.0)), 6),
                "inn": round(float(in_w.get(symbol, 0.0)), 6),
            }
        )
    links = [
        {
            "source": _short_id(str(row.source)),
            "target": _short_id(str(row.target)),
            "w": round(float(row.weight), 6),
            "lag": int(row.lag),
            "sign": 1 if float(row.corr) >= 0 else -1,
        }
        for row in edges.itertuples(index=False)
    ]
    return {"fold": label, "nodes": nodes, "links": links}


def render_graph3d(data: dict[str, object], template: str, out: str | Path) -> Path:
    """Inserta el JSON en la plantilla y escribe el HTML; ValueError si falta el marcador."""
    if template.count(DATA_MARKER) != 1:
        raise ValueError(f"la plantilla debe contener {DATA_MARKER!r} exactamente una vez")
    # Se escapa "</" para que un texto del JSON no pueda cerrar la etiqueta <script>.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    target = resolve_repo_path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template.replace(DATA_MARKER, payload), encoding="utf-8")
    return target


def _quarter_label(test_start: pd.Timestamp) -> str:
    """Etiqueta `AAAATq` del trimestre que empieza en `test_start`."""
    return f"{test_start.year}T{(test_start.month - 1) // 3 + 1}"


def fold_categories(universe: pd.DataFrame, fold: FoldData) -> dict[str, str]:
    """Categoria de cada moneda conservada del fold, segun el universo de su trimestre de test."""
    rows = universe[
        universe["period_start"].map(lambda m: pd.Timestamp(m) == fold.test_start)
        & universe["symbol"].isin(fold.kept)
    ]
    return dict(zip(rows["symbol"], rows["category"], strict=False))


def build_graph3d(
    test_start: pd.Timestamp,
    *,
    universe: pd.DataFrame | None = None,
    out_dir: str | Path = VISOR_OUT_DIR,
    template: str | Path = VISOR_TEMPLATE,
    min_abs_corr: float = DEFAULT_MIN_ABS_CORR,
    max_in_degree: int | None = DEFAULT_MAX_IN_DEGREE,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> Path:
    """Genera el HTML del grafo de un fold (factor media y poda de D-58) y devuelve su ruta."""
    # Valida el inicio de trimestre antes de tocar la cache.
    fold_windows(test_start)
    frame = load_universe() if universe is None else universe
    fold = load_fold(
        test_start, universe=frame, rebuild=rebuild, base_dir=base_dir, cache_dir=cache_dir
    )
    # Factor ajustado solo con train y proyectado en test; defectos de 056 (D-54).
    edges = prune_edges(
        fold_edges(fold, MeanFactor),
        min_abs_corr=min_abs_corr,
        max_in_degree=max_in_degree,
    )
    categories = fold_categories(frame, fold)
    data = graph3d_data(edges, fold.kept, categories, label=_quarter_label(fold.test_start))
    text = resolve_repo_path(template).read_text(encoding="utf-8")
    out = resolve_repo_path(out_dir) / f"grafo-3d-{data['fold']}.html"
    path = render_graph3d(data, text, out)
    logger.info("Visor 3D %s: %d monedas, %d aristas", data["fold"], len(fold.kept), len(edges))
    return path
