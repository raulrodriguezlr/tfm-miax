"""Tests de la figura de correlacion frente a PCMCI (MIAX-089): recuento, figura, informe y CLI."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

import miax.viz.__main__ as cli
import miax.viz.causal_graph as cg
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.utils.config import ConfigError
from miax.viz.lead_lag_graph import circular_layout, quarter_label
from miax.viz.raw_correlation import order_by_category

FOLD = "2025-01-01"
NO_CORR = "2025-04-01"  # fold sin aristas de correlacion
THIRD = "2025-07-01"
NAN = float("nan")
SURVIVES = cg.STATUS_COLORS["survives"]
DROPPED = cg.STATUS_COLORS["dropped"]
NEW = cg.STATUS_COLORS["new"]
CATEGORIES = {
    "BTCUSDT": "l1",
    "AAAUSDT": "defi",
    "BBBUSDT": "meme",
    "CCCUSDT": "defi",
    "DDDUSDT": "ai",
}


def _pairs() -> pd.DataFrame:
    """Tres folds; en FOLD estan los cinco estados y DDD no tiene ninguna arista."""
    rows = [
        # fold, source, target, corr, val_pcmci, status
        (THIRD, "AAA", "BBB", 0.03, 0.01, "survives"),
        (THIRD, "BBB", "AAA", 0.03, 0.01, "survives"),
        (THIRD, "AAA", "CCC", 0.02, NAN, "dropped"),
        # |corr| de `dropped`/`new` que no se pinta no debe mover la escala.
        (FOLD, "AAA", "BBB", -0.08, 0.02, "survives"),
        (FOLD, "BBB", "CCC", 0.04, 0.5, "dropped"),
        (FOLD, "CCC", "AAA", 0.7, -0.05, "new"),
        (FOLD, "BTC", "AAA", NAN, NAN, "none"),
        (FOLD, "DDD", "AAA", NAN, NAN, "untested"),
        (NO_CORR, "AAA", "BTC", 0.01, 0.03, "new"),
        (NO_CORR, "BTC", "AAA", 0.01, 0.01, "none"),
    ]
    frame = pd.DataFrame(rows, columns=["fold", "source", "target", "corr", "val_pcmci", "status"])
    frame["source"] += "USDT"
    frame["target"] += "USDT"
    return frame


def _universe(period: str = FOLD) -> pd.DataFrame:
    """Universo sintetico: el trimestre `period` y otro anterior con categorias distintas."""
    rows = [
        {"period_start": pd.Timestamp(period, tz="UTC"), "symbol": s, "category": c}
        for s, c in CATEGORIES.items()
    ]
    rows += [
        {"period_start": pd.Timestamp("2024-10-01", tz="UTC"), "symbol": s, "category": "exchange"}
        for s in CATEGORIES
    ]
    return pd.DataFrame(rows)


def _plot(pairs: pd.DataFrame | None = None, fold: str = FOLD) -> Figure:
    return cg.plot_causal_graph(_pairs() if pairs is None else pairs, CATEGORIES, fold_label=fold)


def _order() -> list[str]:
    return order_by_category(list(CATEGORIES), CATEGORIES, first="BTCUSDT")


def _arrows(ax: object) -> list[FancyArrowPatch]:
    return [p for p in ax.patches if isinstance(p, FancyArrowPatch)]


def _edges_drawn(ax: object) -> dict[tuple[str, str], FancyArrowPatch]:
    """Flechas indexadas por (source, target), leidas de sus extremos."""
    pos = circular_layout(_order())

    def name(point: tuple[float, float]) -> str:
        hits = [s for s, p in pos.items() if math.dist(p, point) < 1e-9]
        assert len(hits) == 1, point
        return hits[0].removesuffix("USDT")

    drawn = {(name(a._posA_posB[0]), name(a._posA_posB[1])): a for a in _arrows(ax)}
    assert len(drawn) == len(_arrows(ax))
    return drawn


@pytest.fixture(scope="module")
def figure() -> Figure:
    """Figura del fold pintado, compartida por los tests que solo la leen."""
    return _plot()


# --- status_counts ---------------------------------------------------------------------------


def test_status_counts_by_hand_and_fold_order() -> None:
    """Recuentos a mano; `none`/`untested` no cuentan y los folds salen ordenados."""
    counts = cg.status_counts(_pairs())
    assert list(counts.index) == [FOLD, NO_CORR, THIRD]
    assert list(counts.columns) == ["survives", "dropped", "new", "survive_share"]
    assert counts[["survives", "dropped", "new"]].to_numpy().tolist() == [
        [1, 1, 1],
        [0, 0, 1],
        [2, 1, 0],
    ]
    assert counts.loc[FOLD, "survive_share"] == pytest.approx(0.5)
    assert math.isnan(counts.loc[NO_CORR, "survive_share"])
    assert counts.loc[THIRD, "survive_share"] == pytest.approx(2 / 3)


def test_status_counts_missing_states_are_zero_columns() -> None:
    """Si ningun fold tiene un estado, su columna esta y vale 0; fold solo `none` tambien sale."""
    pairs = _pairs()
    only_none = pairs[pairs["status"] == "none"]
    counts = cg.status_counts(only_none)
    assert list(counts.index) == [FOLD, NO_CORR]
    assert (counts[["survives", "dropped", "new"]] == 0).all(axis=None)
    assert counts["survive_share"].isna().all()


def test_status_counts_is_independent_of_row_order_and_keeps_input() -> None:
    """Mismo resultado con las filas barajadas (semilla fija) y la entrada no se toca."""
    pairs = _pairs()
    before = pairs.copy()
    shuffled = pairs.sample(frac=1.0, random_state=7)
    pd.testing.assert_frame_equal(cg.status_counts(shuffled), cg.status_counts(pairs))
    pd.testing.assert_frame_equal(pairs, before)


# --- plot_causal_graph -----------------------------------------------------------------------


def test_panels_paint_their_statuses_with_their_colors(figure: Figure) -> None:
    """(a) = survives + dropped y (b) = survives + new, cada estado con su color."""
    ax_a, ax_b = figure.axes[0], figure.axes[1]
    assert Counter(to_hex(p.get_edgecolor()) for p in _arrows(ax_a)) == {SURVIVES: 1, DROPPED: 1}
    assert Counter(to_hex(p.get_edgecolor()) for p in _arrows(ax_b)) == {SURVIVES: 1, NEW: 1}
    assert len({SURVIVES, DROPPED, NEW}) == 3


def test_arrows_go_from_source_to_target(figure: Figure) -> None:
    """Cada flecha sale de `source` y llega a `target`."""
    a, b = _edges_drawn(figure.axes[0]), _edges_drawn(figure.axes[1])
    assert set(a) == {("AAA", "BBB"), ("BBB", "CCC")}
    assert set(b) == {("AAA", "BBB"), ("CCC", "AAA")}
    assert to_hex(a["BBB", "CCC"].get_edgecolor()) == DROPPED
    assert to_hex(b["CCC", "AAA"].get_edgecolor()) == NEW


def test_common_width_scale_abs_corr_in_a_and_abs_val_in_b(figure: Figure) -> None:
    """Grosor 0,5 + 3 * peso / 0,08 (maximo de los dos paneles): |corr| en (a), |val| en (b)."""
    a, b = _edges_drawn(figure.axes[0]), _edges_drawn(figure.axes[1])
    assert a["AAA", "BBB"].get_linewidth() == pytest.approx(0.5 + 3.0 * 0.08 / 0.08)
    assert a["BBB", "CCC"].get_linewidth() == pytest.approx(0.5 + 3.0 * 0.04 / 0.08)
    assert b["AAA", "BBB"].get_linewidth() == pytest.approx(0.5 + 3.0 * 0.02 / 0.08)
    assert b["CCC", "AAA"].get_linewidth() == pytest.approx(0.5 + 3.0 * 0.05 / 0.08)


def test_same_positions_all_coins_and_common_node_scale(figure: Figure) -> None:
    """Mismas posiciones en (a) y (b), DDD (sin aristas) aparece y el area usa una sola escala."""
    order = _order()
    pos = circular_layout(order)
    sizes = []
    for ax in figure.axes[:2]:
        assert [t.get_text() for t in ax.texts] == [s.removesuffix("USDT") for s in order]
        points = [tuple(c.get_offsets()[0]) for c in ax.collections]
        assert len(points) == len(order)
        for point, symbol in zip(points, order, strict=True):
            assert point == pytest.approx(pos[symbol])
        sizes.append(
            {s[:3]: float(c.get_sizes()[0]) for s, c in zip(order, ax.collections, strict=True)}
        )
    # Fuerza de salida: (a) AAA .08, BBB .04; (b) AAA .02, CCC .05; maximo comun .08.
    assert sizes[0] == pytest.approx(
        {"BTC": 25, "AAA": 445, "BBB": 235, "CCC": 25, "DDD": 25},
    )
    assert sizes[1] == pytest.approx(
        {"BTC": 25, "AAA": 130, "BBB": 25, "CCC": 287.5, "DDD": 25},
    )


def test_titles_carry_the_counts(figure: Figure) -> None:
    """Titulos de (a) y (b) con su numero de aristas y titulo general con las monedas."""
    assert figure.axes[0].get_title() == "(a) Correlación cruzada: 2 aristas"
    assert figure.axes[1].get_title() == "(b) PCMCI: 2 aristas"
    assert figure._suptitle.get_text().endswith("2025T1: 5 monedas")
    assert "Los 3 folds" in figure.axes[2].get_title()


def test_bars_heights_labels_and_bold_fold(figure: Figure) -> None:
    """(c): barras apiladas, % encima (guion sin correlacion) y solo el fold pintado en negrita."""
    ax = figure.axes[2]
    bars = [
        (round(p.get_x() + p.get_width() / 2, 6), p.get_y(), p.get_height(), to_hex(p.get_fc()))
        for p in ax.patches
    ]
    expected = []
    for offset, low, high, color in ((-0.2, "s", "d", DROPPED), (0.2, "s", "n", NEW)):
        values = {"s": [1, 0, 2], "d": [1, 0, 1], "n": [1, 1, 0]}
        expected += [(i + offset, 0, values[low][i], SURVIVES) for i in range(3)]
        expected += [(i + offset, values[low][i], values[high][i], color) for i in range(3)]
    assert len(bars) == 12
    for got, want in zip(bars, expected, strict=True):
        assert got[:3] == pytest.approx(want[:3])
        assert got[3] == want[3]
    assert [t.get_text() for t in ax.texts] == ["50 %", "–", "67 %"]
    assert [t.xy[0] for t in ax.texts] == pytest.approx([-0.2, 0.8, 1.8])
    assert [t.xy[1] for t in ax.texts] == [2, 0, 3]
    ticks = ax.get_xticklabels()
    assert [t.get_text() for t in ticks] == ["2025T1", "2025T2", "2025T3"]
    assert [t.get_fontweight() for t in ticks] == ["bold", "normal", "normal"]
    assert ax.get_ylim() == pytest.approx((0.0, 3 * 1.12))


def test_bold_follows_the_painted_fold() -> None:
    """Pintando otro fold, la negrita se mueve; (a) queda vacia sin fallar."""
    fig = _plot(fold=NO_CORR)
    assert [t.get_fontweight() for t in fig.axes[2].get_xticklabels()] == [
        "normal",
        "bold",
        "normal",
    ]
    assert fig.axes[0].get_title().endswith(": 0 aristas")
    assert not _arrows(fig.axes[0])
    assert len(_arrows(fig.axes[1])) == 1


def test_plot_does_not_modify_the_input() -> None:
    """La tabla y las categorias salen como entraron."""
    pairs, categories = _pairs(), dict(CATEGORIES)
    before = pairs.copy()
    cg.plot_causal_graph(pairs, categories, fold_label=FOLD)
    pd.testing.assert_frame_equal(pairs, before)
    assert categories == CATEGORIES


def test_single_coin_and_zero_weights() -> None:
    """Un solo activo sin aristas y pesos todos a 0 no dividen por cero."""
    single = _pairs().iloc[[0]].assign(fold=FOLD, target="AAAUSDT", status="none")
    fig = _plot(single)
    assert figure_counts(fig) == (0, 0, 1)
    zeros = _pairs().assign(corr=0.0, val_pcmci=0.0)
    fig = _plot(zeros)
    assert [a.get_linewidth() for a in _arrows(fig.axes[0])] == [0.5, 0.5]


def figure_counts(fig: Figure) -> tuple[int, int, int]:
    """Flechas de (a), flechas de (b) y nodos."""
    return len(_arrows(fig.axes[0])), len(_arrows(fig.axes[1])), len(fig.axes[0].collections)


# --- errores ---------------------------------------------------------------------------------


@pytest.mark.parametrize("column", cg.REQUIRED_COLUMNS)
def test_missing_column(column: str) -> None:
    """Sin una columna requerida se rechaza la tabla."""
    with pytest.raises(ValueError, match="faltan columnas"):
        _plot(_pairs().drop(columns=column))


def test_duplicated_rows_and_unknown_or_nan_status() -> None:
    """Pares repetidos o estados desconocidos fallan."""
    with pytest.raises(ValueError, match="repetidas"):
        _plot(pd.concat([_pairs(), _pairs().iloc[[0]]]))
    with pytest.raises(ValueError, match="estados desconocidos"):
        _plot(_pairs().assign(status="otra"))
    with pytest.raises(ValueError, match="estados desconocidos"):
        _plot(_pairs().assign(status=NAN))


@pytest.mark.parametrize("column", ["fold", "source", "target"])
@pytest.mark.parametrize("empty", ["", None, NAN])
def test_empty_keys(column: str, empty: object) -> None:
    """`fold`, `source` y `target` no pueden ir vacios."""
    pairs = _pairs()
    pairs.loc[0, column] = empty
    with pytest.raises(ValueError, match="vacíos"):
        _plot(pairs)


def test_absent_fold_and_empty_table() -> None:
    """Un fold ausente o una tabla sin filas fallan."""
    with pytest.raises(ValueError, match="no esta en la tabla"):
        _plot(fold="2030-01-01")
    with pytest.raises(ValueError, match="no esta en la tabla"):
        _plot(_pairs().iloc[0:0])


@pytest.mark.parametrize(
    ("status", "column"),
    [
        ("survives", "corr"),
        ("survives", "val_pcmci"),
        ("dropped", "corr"),
        ("new", "val_pcmci"),
    ],
)
@pytest.mark.parametrize("value", [NAN, np.inf])
def test_non_finite_in_painted_edge(status: str, column: str, value: float) -> None:
    """Un peso no finito en una arista pintada falla."""
    pairs = _pairs()
    pairs.loc[(pairs["fold"] == FOLD) & (pairs["status"] == status), column] = value
    with pytest.raises(ValueError, match="no finitos"):
        _plot(pairs)


def test_non_finite_outside_painted_edges_is_accepted() -> None:
    """NaN en `none`/`untested`, en la columna que no pinta un estado y en otros folds no falla."""
    pairs = _pairs()
    pairs.loc[pairs["status"].isin(["none", "untested"]), ["corr", "val_pcmci"]] = NAN
    pairs.loc[pairs["status"] == "dropped", "val_pcmci"] = NAN
    pairs.loc[pairs["status"] == "new", "corr"] = NAN
    pairs.loc[pairs["fold"] != FOLD, ["corr", "val_pcmci"]] = NAN
    assert figure_counts(_plot(pairs))[:2] == (2, 2)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("2025-01-01", "2025T1"),
        ("2025-04-01", "2025T2"),
        ("2025-07-01", "2025T3"),
        ("2025-10-01", "2025T4"),
    ],
)
def test_quarter_label(label: str, expected: str) -> None:
    """Etiqueta de cada trimestre."""
    assert quarter_label(label) == expected


# --- informe ---------------------------------------------------------------------------------


def _boom(*args: object, **kwargs: object) -> None:
    raise AssertionError("no debe llamarse")


def _ts(label: str) -> pd.Timestamp:
    return pd.Timestamp(label, tz="UTC")


def _fake_save(monkeypatch: pytest.MonkeyPatch) -> None:
    """Evita renderizar en los tests que no miran los ficheros."""
    monkeypatch.setattr(
        cg, "save_figure", lambda fig, stem, out_dir: (Path(f"{stem}.png"), Path(f"{stem}.pdf"))
    )


def test_report_writes_png_and_pdf_without_study_or_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Con tabla escribe los dos ficheros sin calcular el estudio ni crear carpetas de datos."""
    monkeypatch.setattr(cg, "study_pcmci_vs_corr", _boom)
    out, base, cache = tmp_path / "out", tmp_path / "no_base", tmp_path / "no_cache"
    paths = cg.build_causal_graph_report(
        _ts(FOLD),
        pairs=_pairs(),
        universe=_universe(),
        out_dir=out,
        base_dir=base,
        cache_dir=cache,
    )
    assert paths.png == out / f"causal_graph_{FOLD}_5m.png"
    assert paths.pdf == out / f"causal_graph_{FOLD}_5m.pdf"
    assert paths.png.read_bytes().startswith(b"\x89PNG")
    assert paths.pdf.read_bytes().startswith(b"%PDF")
    assert not base.exists() and not cache.exists()


def test_report_without_table_runs_study_once_with_jobs_and_rebuild(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sin tabla: una sola llamada al estudio."""
    _fake_save(monkeypatch)
    calls: list[dict[str, object]] = []

    def fake(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(pairs=_pairs())

    monkeypatch.setattr(cg, "study_pcmci_vs_corr", fake)
    universe = _universe()
    cg.build_causal_graph_report(
        _ts(FOLD), universe=universe, jobs=6, rebuild=True, base_dir="b", cache_dir="c"
    )
    assert len(calls) == 1
    assert calls[0]["universe"] is universe
    assert (calls[0]["jobs"], calls[0]["rebuild"]) == (6, True)
    assert (calls[0]["base_dir"], calls[0]["cache_dir"]) == ("b", "c")


@pytest.mark.parametrize("label", ["2015-01-01", "2030-01-01"])
def test_report_quarter_outside_default_tests_without_table(
    monkeypatch: pytest.MonkeyPatch, label: str
) -> None:
    """Un trimestre que no es fold de D-37 falla sin lanzar el estudio."""
    assert label not in DEFAULT_TESTS
    monkeypatch.setattr(cg, "study_pcmci_vs_corr", _boom)
    monkeypatch.setattr(cg, "load_universe", _boom)
    with pytest.raises(ValueError, match="D-37"):
        cg.build_causal_graph_report(_ts(label))


def test_report_with_table_accepts_quarter_outside_default_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """La restriccion a los folds de D-37 es solo para calcular: una tabla dada se pinta."""
    _fake_save(monkeypatch)
    pairs = _pairs().assign(fold=lambda t: t["fold"].str.replace("2025", "2030"))
    paths = cg.build_causal_graph_report(
        _ts("2030-01-01"), pairs=pairs, universe=_universe("2030-01-01")
    )
    assert paths.png.name == "causal_graph_2030-01-01_5m.png"


@pytest.mark.parametrize(
    "start",
    [
        pd.Timestamp("2025-02-01", tz="UTC"),
        pd.Timestamp("2025-01-02", tz="UTC"),
        pd.Timestamp("2025-01-01 00:05", tz="UTC"),
        pd.Timestamp("2025-01-01"),
    ],
)
def test_report_invalid_quarter_start(monkeypatch: pytest.MonkeyPatch, start: pd.Timestamp) -> None:
    """Un inicio de trimestre invalido falla antes de tocar datos."""
    monkeypatch.setattr(cg, "study_pcmci_vs_corr", _boom)
    monkeypatch.setattr(cg, "load_universe", _boom)
    with pytest.raises(ValueError, match="test_start"):
        cg.build_causal_graph_report(start)


def test_report_fold_absent_from_table_writes_nothing(tmp_path: Path) -> None:
    """Fold ausente de la tabla: error y ningun fichero."""
    with pytest.raises(ValueError, match="no esta en la tabla"):
        cg.build_causal_graph_report(
            _ts("2025-10-01"), pairs=_pairs(), universe=_universe(), out_dir=tmp_path
        )
    assert not list(tmp_path.iterdir())


def test_report_takes_categories_from_the_quarter_universe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Las categorias son las del trimestre pintado, no las de otro periodo."""
    _fake_save(monkeypatch)
    seen: list[dict[str, str]] = []

    def fake_plot(pairs: pd.DataFrame, categories: dict[str, str], *, fold_label: str) -> Figure:
        seen.append(dict(categories))
        return Figure()

    monkeypatch.setattr(cg, "plot_causal_graph", fake_plot)
    other = _universe().query("category == 'exchange'")
    own = _universe().query("category != 'exchange'")
    # El otro periodo va detras: si no se filtra, sus categorias pisan las buenas.
    cg.build_causal_graph_report(_ts(FOLD), pairs=_pairs(), universe=pd.concat([own, other]))
    assert seen == [CATEGORIES]


def test_report_png_is_deterministic(tmp_path: Path) -> None:
    """La misma tabla da los mismos bytes de PNG (el PDF lleva fecha y no se compara)."""
    pngs = [
        cg.build_causal_graph_report(
            _ts(FOLD), pairs=_pairs(), universe=_universe(), out_dir=tmp_path / name
        ).png.read_bytes()
        for name in ("a", "b")
    ]
    assert pngs[0] == pngs[1]


# --- CLI -------------------------------------------------------------------------------------


def _table(tmp_path: Path, pairs: pd.DataFrame | None = None) -> str:
    path = tmp_path / "pairs.csv"
    (_pairs() if pairs is None else pairs).to_csv(path, index=False)
    return str(path)


def test_cli_ok_with_valid_table(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """De CSV a ficheros, con el informe real redirigido a tmp."""
    real = cg.build_causal_graph_report

    def redirected(start: pd.Timestamp, **kwargs: object) -> cg.CausalGraphPaths:
        return real(start, universe=_universe(), out_dir=tmp_path / "out", **kwargs)

    monkeypatch.setattr(cli, "build_causal_graph_report", redirected)
    monkeypatch.setattr(cg, "study_pcmci_vs_corr", _boom)
    assert cli.main(["causal-graph", "--test", FOLD, "--pairs-table", _table(tmp_path)]) == 0
    assert (tmp_path / "out" / f"causal_graph_{FOLD}_5m.png").stat().st_size > 0
    assert (tmp_path / "out" / f"causal_graph_{FOLD}_5m.pdf").stat().st_size > 0


@pytest.mark.parametrize(
    "args",
    [
        ["--test", "no-es-fecha"],
        ["--test", "2025-02-01"],
        ["--jobs", "0"],
        ["--jobs", "-1"],
        ["--pairs-table", "no-existe.csv"],
    ],
)
def test_cli_bad_arguments_exit_2(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    """Argumentos invalidos dan 2 sin ejecutar el trabajo."""
    monkeypatch.setattr(cli, "build_causal_graph_report", _boom)
    assert cli.main(["causal-graph", *args]) == 2


@pytest.mark.parametrize(
    "content",
    [b"", b"\xff\xfe\x00\x81\x82", b'a,b\n"1,2\n', b"a,b\n1,2\n", b"fold,source,target\n"],
    ids=["vacia", "binaria", "comillas", "sin-columnas", "cabecera-incompleta"],
)
def test_cli_bad_table_exit_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes
) -> None:
    """Tabla vacia, ilegible o sin columnas da 2."""
    monkeypatch.setattr(cli, "build_causal_graph_report", _boom)
    path = tmp_path / "bad.csv"
    path.write_bytes(content)
    assert cli.main(["causal-graph", "--pairs-table", str(path)]) == 2


def test_cli_header_only_table_is_a_job_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cabecera correcta y cero filas: hoy sale 1 (el fold no esta), sin traceback ni ficheros."""
    monkeypatch.setattr(cg, "load_universe", _universe)
    monkeypatch.setattr(cg, "save_figure", _boom)
    table = _table(tmp_path, _pairs().iloc[0:0])
    assert cli.main(["causal-graph", "--test", FOLD, "--pairs-table", table]) == 1


@pytest.mark.parametrize("error", [ValueError, RuntimeError, OSError, ConfigError])
def test_cli_job_failure_exit_1(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    """Un fallo del trabajo da 1."""

    def fail(*args: object, **kwargs: object) -> None:
        raise error("x")

    monkeypatch.setattr(cli, "build_causal_graph_report", fail)
    assert cli.main(["causal-graph"]) == 1


def test_cli_passes_jobs_rebuild_and_table(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`--jobs`, `--rebuild` y la tabla llegan al informe."""
    calls: list[tuple[tuple, dict]] = []

    def fake(*args: object, **kwargs: object) -> SimpleNamespace:
        calls.append((args, kwargs))
        return SimpleNamespace(png="a.png")

    monkeypatch.setattr(cli, "build_causal_graph_report", fake)
    assert cli.main(["causal-graph", "--jobs", "4", "--rebuild"]) == 0
    assert cli.main(["causal-graph", "--pairs-table", _table(tmp_path)]) == 0
    assert calls[0] == ((_ts(FOLD),), {"pairs": None, "rebuild": True, "jobs": 4})
    assert calls[1][1]["jobs"] == 1 and calls[1][1]["rebuild"] is False
    pd.testing.assert_frame_equal(calls[1][1]["pairs"], pd.read_csv(tmp_path / "pairs.csv"))
