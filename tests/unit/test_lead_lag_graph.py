"""Tests de la figura del grafo de lead-lag (MIAX-076): layout, liderazgo, figura, informe y CLI."""

from __future__ import annotations

import math
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib import colormaps
from matplotlib.colors import to_hex
from matplotlib.patches import FancyArrowPatch

import miax.viz.__main__ as cli
import miax.viz.lead_lag_graph as llg
from miax.viz.graph3d import OTHER_CATEGORY, fold_categories
from miax.viz.lead_lag_graph import (
    _category,
    circular_layout,
    leadership_table,
    plot_lead_lag_graph,
)
from miax.viz.raw_correlation import order_by_category

SYMBOLS = ["BTCUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]
CATEGORIES = {
    "BTCUSDT": "l1",
    "AAAUSDT": "defi",
    "BBBUSDT": "meme",
    "CCCUSDT": "defi",
    "DDDUSDT": "zzz",
}
FOLD = "2025-01-01"


def _edges() -> pd.DataFrame:
    """Tres aristas; DDDUSDT queda aislada."""
    return pd.DataFrame(
        {
            "source": ["AAAUSDT", "AAAUSDT", "BBBUSDT"],
            "target": ["BBBUSDT", "CCCUSDT", "AAAUSDT"],
            "lag": [1, 3, 2],
            "corr": [0.05, -0.02, 0.03],
            "weight": [0.05, 0.02, 0.03],
        }
    )


def _nodes() -> pd.DataFrame:
    """Tabla de 073 con dos folds; DDDUSDT solo esta en el de 2025-01-01."""
    rows = []
    for fold, ranks in (
        ("2025-04-01", {"AAAUSDT": 1, "BBBUSDT": 2, "CCCUSDT": 3, "BTCUSDT": 5}),
        (FOLD, {"AAAUSDT": 1, "BBBUSDT": 2, "CCCUSDT": 7, "DDDUSDT": 4, "BTCUSDT": 9}),
    ):
        rows += [{"fold": fold, "symbol": s, "rank_out": r} for s, r in ranks.items()]
    return pd.DataFrame(rows)


def test_circular_layout_unit_radius_first_on_top_clockwise() -> None:
    """Radio 1, el primero arriba y el segundo a su derecha (sentido horario)."""
    pos = circular_layout(["a", "b", "c", "d"])
    assert list(pos) == ["a", "b", "c", "d"]
    assert all(math.hypot(x, y) == pytest.approx(1.0) for x, y in pos.values())
    assert pos["a"] == pytest.approx((0.0, 1.0))
    assert pos["b"] == pytest.approx((1.0, 0.0))


def test_leadership_table_filters_sorts_and_keeps_nan() -> None:
    """Solo las del top k, por veces en el top y mediana; NaN donde no estan."""
    table = leadership_table(_nodes(), top_k=3)
    assert list(table.index) == ["AAAUSDT", "BBBUSDT", "CCCUSDT"]
    assert list(table.columns) == ["2025-01-01", "2025-04-01"]
    assert table.loc["AAAUSDT"].tolist() == [1.0, 1.0]
    wide = leadership_table(_nodes(), top_k=4)
    assert math.isnan(wide.loc["DDDUSDT", "2025-04-01"])
    assert wide.loc["DDDUSDT", FOLD] == 4.0


def test_leadership_table_errors() -> None:
    """Faltan columnas, top_k invalido y filas repetidas lanzan ValueError."""
    with pytest.raises(ValueError, match="faltan columnas"):
        leadership_table(_nodes().drop(columns="rank_out"))
    with pytest.raises(ValueError, match="top_k"):
        leadership_table(_nodes(), top_k=0)
    with pytest.raises(ValueError, match="repetidas"):
        leadership_table(pd.concat([_nodes(), _nodes()]))


def test_leadership_table_out_strength_zero_is_not_top() -> None:
    """Con `out_strength` en la tabla, una moneda con fuerza 0 no cuenta como top."""
    nodes = _nodes().assign(out_strength=1.0)
    nodes.loc[nodes["symbol"] == "BBBUSDT", "out_strength"] = 0.0
    assert "BBBUSDT" not in leadership_table(nodes, top_k=2).index
    assert "BBBUSDT" in leadership_table(nodes.drop(columns="out_strength"), top_k=2).index
    fig = plot_lead_lag_graph(_edges(), SYMBOLS, CATEGORIES, nodes, fold_label=FOLD, top_k=2)
    labels = {t.get_text(): t.get_fontweight() for t in fig.axes[0].texts}
    assert {k for k, w in labels.items() if w == "bold"} == {"AAA"}


def test_leadership_table_rejects_nan_and_empty() -> None:
    """`rank_out` con NaN y una tabla de liderazgo vacia lanzan ValueError."""
    with pytest.raises(ValueError, match="NaN"):
        leadership_table(_nodes().assign(rank_out=[float("nan")] + [1.0] * 8))
    with pytest.raises(ValueError, match="ninguna moneda"):
        leadership_table(_nodes().assign(out_strength=0.0), top_k=2)


def test_plot_draws_one_arrow_per_edge_and_all_nodes() -> None:
    """Una flecha por arista, todas las monedas etiquetadas y las del top en negrita."""
    fig = plot_lead_lag_graph(_edges(), SYMBOLS, CATEGORIES, _nodes(), fold_label=FOLD, top_k=2)
    ax = fig.axes[0]
    assert sum(isinstance(p, FancyArrowPatch) for p in ax.patches) == 3
    labels = {t.get_text(): t.get_fontweight() for t in ax.texts}
    assert set(labels) == {"BTC", "AAA", "BBB", "CCC", "DDD"}
    assert {k for k, w in labels.items() if w == "bold"} == {"AAA", "BBB"}
    assert len(ax.collections) == len(SYMBOLS)


def test_plot_input_errors() -> None:
    """Columnas, simbolos repetidos, aristas ajenas y fold ausente lanzan ValueError."""
    kw = {"fold_label": FOLD}
    with pytest.raises(ValueError, match="faltan columnas"):
        plot_lead_lag_graph(_edges().drop(columns="lag"), SYMBOLS, CATEGORIES, _nodes(), **kw)
    with pytest.raises(ValueError, match="repetidos"):
        plot_lead_lag_graph(_edges(), [*SYMBOLS, "AAAUSDT"], CATEGORIES, _nodes(), **kw)
    with pytest.raises(ValueError, match="no estan"):
        plot_lead_lag_graph(_edges(), SYMBOLS[:3], CATEGORIES, _nodes(), **kw)
    with pytest.raises(ValueError, match="no esta en la tabla"):
        plot_lead_lag_graph(_edges(), SYMBOLS, CATEGORIES, _nodes(), fold_label="2030-01-01")


def test_plot_rejects_nodes_of_other_coins_and_bad_edges() -> None:
    """Nodos que no son las monedas del fold y aristas con corr/weight invalidos dan ValueError."""
    kw = {"fold_label": FOLD}
    with pytest.raises(ValueError, match="no corresponde"):
        plot_lead_lag_graph(
            _edges(), SYMBOLS, CATEGORIES, _nodes().query("symbol != 'DDDUSDT'"), **kw
        )
    with pytest.raises(ValueError, match="no finitos"):
        plot_lead_lag_graph(_edges().assign(corr=float("nan")), SYMBOLS, CATEGORIES, _nodes(), **kw)
    with pytest.raises(ValueError, match="no finitos"):
        plot_lead_lag_graph(
            _edges().assign(weight=float("inf")), SYMBOLS, CATEGORIES, _nodes(), **kw
        )
    with pytest.raises(ValueError, match="negativo"):
        plot_lead_lag_graph(_edges().assign(weight=-0.1), SYMBOLS, CATEGORIES, _nodes(), **kw)


def test_module_does_not_import_pyplot() -> None:
    """El modulo usa matplotlib orientado a objetos, sin pyplot."""
    source = Path(llg.__file__).read_text(encoding="utf-8")
    assert "pyplot" not in source


def _patch_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye la carga del fold y las aristas por dobles."""
    fold = SimpleNamespace(kept=SYMBOLS, test_start=pd.Timestamp(FOLD, tz="UTC"))
    monkeypatch.setattr(llg, "load_fold", lambda *a, **k: fold)
    monkeypatch.setattr(llg, "fold_edges", lambda *a, **k: _edges())
    monkeypatch.setattr(llg, "prune_edges", lambda edges, **k: edges)
    monkeypatch.setattr(llg, "fold_categories", lambda *a, **k: CATEGORIES)
    monkeypatch.setattr(llg, "load_universe", lambda: pd.DataFrame())


def test_report_writes_png_pdf_and_csv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Con dobles, el informe escribe los tres ficheros con el nombre del fold."""
    _patch_data(monkeypatch)
    paths = llg.build_lead_lag_graph_report(
        pd.Timestamp(FOLD, tz="UTC"), nodes=_nodes(), out_dir=tmp_path, tables_dir=tmp_path
    )
    assert paths.png.name == "lead_lag_graph_2025-01-01_1m.png"
    assert paths.png.stat().st_size > 0 and paths.pdf.stat().st_size > 0
    assert len(pd.read_csv(paths.csv)) == 5


def test_report_computes_nodes_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sin tabla de nodos llama a `study_network`."""
    _patch_data(monkeypatch)
    calls = []

    def fake(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(nodes=_nodes())

    monkeypatch.setattr(llg, "study_network", fake)
    llg.build_lead_lag_graph_report(
        pd.Timestamp(FOLD, tz="UTC"), out_dir=tmp_path, tables_dir=tmp_path
    )
    assert len(calls) == 1


def test_report_rejects_fold_not_in_nodes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Un fold que no esta en la tabla de nodos lanza ValueError."""
    _patch_data(monkeypatch)
    with pytest.raises(ValueError, match="no esta en la tabla"):
        llg.build_lead_lag_graph_report(
            pd.Timestamp("2025-04-01", tz="UTC"),
            nodes=_nodes().query("fold != '2025-04-01'"),
            out_dir=tmp_path,
            tables_dir=tmp_path,
        )


def test_report_rejects_bad_top_k_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """`top_k < 1` falla antes de cargar datos o llamar a `study_network`."""

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("no debe cargar datos")

    monkeypatch.setattr(llg, "load_universe", boom)
    monkeypatch.setattr(llg, "study_network", boom)
    with pytest.raises(ValueError, match="top_k"):
        llg.build_lead_lag_graph_report(pd.Timestamp(FOLD, tz="UTC"), top_k=0)


def test_cli_bad_arguments_exit_2(tmp_path: Path) -> None:
    """Fecha mala, tabla inexistente y tabla sin columnas dan 2."""
    assert cli.main(["lead-lag-graph", "--test", "2025-02-01"]) == 2
    assert cli.main(["lead-lag-graph", "--test", "2025-01-01", "--nodes-table", "no.csv"]) == 2
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    assert cli.main(["lead-lag-graph", "--test", "2025-01-01", "--nodes-table", str(bad)]) == 2


def test_cli_ok_and_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Con el informe sustituido: 0 si va bien y 1 si el trabajo falla."""
    table = tmp_path / "nodes.csv"
    _nodes().to_csv(table, index=False)
    paths = SimpleNamespace(png="a.png", csv="a.csv")
    monkeypatch.setattr(cli, "build_lead_lag_graph_report", lambda *a, **k: paths)
    assert cli.main(["lead-lag-graph", "--test", FOLD, "--nodes-table", str(table)]) == 0

    def boom(*a: object, **k: object) -> None:
        raise ValueError("x")

    monkeypatch.setattr(cli, "build_lead_lag_graph_report", boom)
    assert cli.main(["lead-lag-graph", "--test", FOLD]) == 1


def _order() -> list[str]:
    """Orden de los nodos que usa la figura (BTC primero, luego categoria)."""
    return order_by_category(
        SYMBOLS, {s: CATEGORIES.get(s, "otra") for s in SYMBOLS}, first="BTCUSDT"
    )


def _empty_edges() -> pd.DataFrame:
    """Aristas sin ninguna fila pero con las columnas correctas."""
    return _edges().iloc[0:0]


def test_plot_empty_edges_all_isolated_no_arrows_no_warnings() -> None:
    """Sin aristas: nodos huecos, cero flechas, limite de color de (b) = 1 y ningun warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = plot_lead_lag_graph(_empty_edges(), SYMBOLS, CATEGORIES, _nodes(), fold_label=FOLD)
    ax_graph = fig.axes[0]
    assert sum(isinstance(p, FancyArrowPatch) for p in ax_graph.patches) == 0
    assert len(ax_graph.collections) == len(SYMBOLS)
    assert all(len(c.get_facecolor()) == 0 for c in ax_graph.collections)
    assert fig.axes[1].images[0].get_clim() == (-1.0, 1.0)
    assert "0 aristas" in fig._suptitle.get_text()


def test_plot_unknown_or_missing_category_is_painted_as_other() -> None:
    """Una categoria desconocida o ausente se pinta como `otra` y no rompe el orden."""
    other = llg._CATEGORY_COLORS[OTHER_CATEGORY]
    partial = {"BTCUSDT": "l1", "AAAUSDT": "defi", "DDDUSDT": "zzz"}
    fig = plot_lead_lag_graph(_edges(), SYMBOLS, partial, _nodes(), fold_label=FOLD)
    ax = fig.axes[0]
    by_label = dict(zip((t.get_text() for t in ax.texts), ax.collections, strict=True))
    for short in ("BBB", "CCC"):  # ausentes del mapa
        assert to_hex(by_label[short].get_facecolor()[0]) == other
    # DDD (categoria desconocida) esta aislada: hueca, con el borde de `otra`.
    assert to_hex(by_label["DDD"].get_edgecolor()[0]) == other
    assert to_hex(by_label["AAA"].get_facecolor()[0]) == llg._CATEGORY_COLORS["defi"]
    assert _category("QQQUSDT", {}) == OTHER_CATEGORY
    assert _category("QQQUSDT", {"QQQUSDT": "zzz"}) == OTHER_CATEGORY


def test_leadership_table_columns_chronological_for_shuffled_input() -> None:
    """Las columnas salen en orden cronologico aunque `nodes` llegue desordenado."""
    nodes = _nodes()
    shuffled = pd.concat([nodes[nodes["fold"] == FOLD], nodes[nodes["fold"] == "2025-04-01"]])
    shuffled = shuffled.iloc[::-1].reset_index(drop=True)
    table = leadership_table(shuffled, top_k=3)
    assert list(table.columns) == ["2025-01-01", "2025-04-01"]
    pd.testing.assert_frame_equal(table, leadership_table(nodes, top_k=3))


def test_plot_arrows_go_from_source_to_target() -> None:
    """Cada flecha empieza en la posicion de `source` y acaba en la de `target`."""
    pos = circular_layout(_order())
    fig = plot_lead_lag_graph(_edges(), SYMBOLS, CATEGORIES, _nodes(), fold_label=FOLD)
    arrows = [p for p in fig.axes[0].patches if isinstance(p, FancyArrowPatch)]
    drawn = sorted((tuple(a._posA_posB[0]), tuple(a._posA_posB[1])) for a in arrows)
    expected = sorted(
        (pos[s], pos[t]) for s, t in zip(_edges()["source"], _edges()["target"], strict=True)
    )
    assert len(arrows) == len(_edges())
    for (a0, a1), (e0, e1) in zip(drawn, expected, strict=True):
        assert a0 == pytest.approx(e0) and a1 == pytest.approx(e1)
    # El sentido importa: AAA->BBB y BBB->AAA son flechas distintas.
    assert (pos["AAAUSDT"], pos["BBBUSDT"]) != (pos["BBBUSDT"], pos["AAAUSDT"])
    assert any(
        a._posA_posB[0] == pytest.approx(pos["BBBUSDT"])
        and a._posA_posB[1] == pytest.approx(pos["AAAUSDT"])
        for a in arrows
    )


def test_plot_bold_labels_follow_painted_fold_not_other_folds() -> None:
    """Negrita = rank_out <= top_k del fold pintado; BTC es top en otro fold pero no en este."""
    fig = plot_lead_lag_graph(_edges(), SYMBOLS, CATEGORIES, _nodes(), fold_label=FOLD, top_k=5)
    bold = {t.get_text() for t in fig.axes[0].texts if t.get_fontweight() == "bold"}
    assert bold == {"AAA", "BBB", "DDD"}  # BTC (9) y CCC (7) no; en 2025-04-01 BTC era 5


def test_plot_adjacency_matrix_same_order_and_signed() -> None:
    """(b) usa el orden de (a) y deja el signo: fila = quien adelanta."""
    order = _order()
    fig = plot_lead_lag_graph(_edges(), SYMBOLS, CATEGORIES, _nodes(), fold_label=FOLD)
    matrix = np.asarray(fig.axes[1].images[0].get_array(), dtype=float)
    ticks = [t.get_text() for t in fig.axes[1].get_yticklabels()]
    assert ticks == [s.removesuffix("USDT") for s in order]
    assert [t.get_text() for t in fig.axes[1].get_xticklabels()] == ticks
    i = {s: k for k, s in enumerate(order)}
    assert matrix[i["AAAUSDT"], i["BBBUSDT"]] == pytest.approx(0.05)
    assert matrix[i["AAAUSDT"], i["CCCUSDT"]] == pytest.approx(-0.02)
    assert matrix[i["BBBUSDT"], i["AAAUSDT"]] == pytest.approx(0.03)
    assert matrix[i["BBBUSDT"], i["AAAUSDT"]] != matrix[i["AAAUSDT"], i["BBBUSDT"]]
    assert np.count_nonzero(matrix) == 3
    assert fig.axes[1].images[0].get_clim() == pytest.approx((-0.05, 0.05))


def test_module_does_not_import_pyplot_in_clean_process() -> None:
    """En un interprete limpio, importar el modulo y dibujar no carga `matplotlib.pyplot`."""
    code = (
        "import sys, pandas as pd\n"
        "import miax.viz.lead_lag_graph as m\n"
        "assert 'matplotlib.pyplot' not in sys.modules, 'import'\n"
        "e = pd.DataFrame({'source':['A'],'target':['B'],'lag':[1],'corr':[.1],'weight':[.1]})\n"
        "n = pd.DataFrame({'fold':['2025-01-01']*2,'symbol':['A','B'],'rank_out':[1,2]})\n"
        "m.plot_lead_lag_graph(e, ['A','B'], {}, n, fold_label='2025-01-01')\n"
        "assert 'matplotlib.pyplot' not in sys.modules, 'plot'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr


def test_fold_categories_filters_by_test_start_and_kept() -> None:
    """Solo el trimestre del fold y solo las monedas conservadas."""
    start = pd.Timestamp("2025-01-01", tz="UTC")
    universe = pd.DataFrame(
        {
            "period_start": [start, start, start, pd.Timestamp("2025-04-01", tz="UTC")],
            "symbol": ["AAAUSDT", "BBBUSDT", "ZZZUSDT", "AAAUSDT"],
            "category": ["defi", "meme", "l1", "ai"],
        }
    )
    fold = SimpleNamespace(test_start=start, kept=["AAAUSDT", "BBBUSDT"])
    assert fold_categories(universe, fold) == {"AAAUSDT": "defi", "BBBUSDT": "meme"}
    assert fold_categories(universe, SimpleNamespace(test_start=start, kept=[])) == {}


def test_cli_passes_read_nodes_table_as_nodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`--nodes-table` se lee y llega como `nodes`; sin el, `nodes` es None."""
    table = tmp_path / "nodes.csv"
    _nodes().to_csv(table, index=False)
    calls: list[tuple[tuple, dict]] = []

    def fake(*a: object, **k: object) -> SimpleNamespace:
        calls.append((a, k))
        return SimpleNamespace(png="a.png", csv="a.csv")

    monkeypatch.setattr(cli, "build_lead_lag_graph_report", fake)
    assert cli.main(["lead-lag-graph", "--test", FOLD, "--nodes-table", str(table)]) == 0
    pd.testing.assert_frame_equal(calls[0][1]["nodes"], pd.read_csv(table))
    assert calls[0][0][0] == pd.Timestamp(FOLD, tz="UTC")
    assert cli.main(["lead-lag-graph", "--test", FOLD]) == 0
    assert calls[1][1]["nodes"] is None


def test_cli_registers_command_and_bad_date_does_not_run_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """El subcomando esta registrado y una fecha mala da 2 sin llamar al trabajo."""
    assert "lead-lag-graph" in cli._COMMANDS

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("no debe ejecutarse")

    monkeypatch.setattr(cli, "build_lead_lag_graph_report", boom)
    assert cli.main(["lead-lag-graph", "--test", "no-es-fecha"]) == 2


def test_edge_colors_match_adjacency_colormap() -> None:
    """Positivo = rojo y negativo = azul de RdBu_r, igual que el panel (b)."""
    fig = plot_lead_lag_graph(_edges(), SYMBOLS, CATEGORIES, _nodes(), fold_label=FOLD, top_k=2)
    arrows = [p for p in fig.axes[0].patches if isinstance(p, FancyArrowPatch)]
    colors = {to_hex(p.get_edgecolor()) for p in arrows}
    assert colors == {to_hex(colormaps["RdBu_r"](0.85)), to_hex(colormaps["RdBu_r"](0.15))}
    red = colormaps["RdBu_r"](0.85)
    assert red[0] > red[2]
