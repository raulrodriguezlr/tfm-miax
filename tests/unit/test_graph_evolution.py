"""Tests de la figura de evolucion del grafo (MIAX-099): estados, nucleo, figura, informe y CLI."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import dates as mdates
from matplotlib.axes import Axes
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

import miax.viz.__main__ as cli
import miax.viz.graph_evolution as ge
from miax.graph.contract import FoldGraph, save_fold_graph, validate_fold_graph
from miax.graph.persistence import disjoint_chains, edge_frequency
from miax.utils.config import ConfigError

COINS = ("BTC", "AAA", "BBB", "CCC")
CATEGORIES = {"BTCUSDT": "l1", "AAAUSDT": "defi", "BBBUSDT": "meme", "CCCUSDT": "ai"}
KEPT, NEW, UNKNOWN = "#0072b2", "#e69f00", "#8c8c8c"


def _graph(
    edges: str = "",
    *,
    end: str = "2023-01-01",
    method: str = "pcmci",
    coins: tuple[str, ...] = COINS,
    dropped: tuple[str, ...] = (),
    window: int | None = 3,
) -> FoldGraph:
    """Grafo sintetico; `edges` es "AAA>BBB ..." (lider y seguidora) y todas pesan 0,05."""
    names = tuple(f"{c}USDT" for c in coins)
    lag = np.zeros((len(names), len(names)), dtype=np.int64)
    for token in edges.split():
        source, target = token.split(">")
        lag[coins.index(source), coins.index(target)] = 1
    corr = 0.05 * lag
    # Sin fuga: datos inventados; la ventana es [end - window, end) y el grafo se usa desde end.
    stop = pd.Timestamp(end, tz="UTC")
    start = stop - pd.DateOffset(months=window or 3)
    params: dict[str, object] = {} if window is None else {"window_months": window}
    if dropped:
        params["dropped"] = [f"{c}USDT" for c in dropped]
    interval = "5m" if method == "pcmci" else "1m"
    graph = FoldGraph(
        names, np.abs(corr), corr, lag, stop, start, stop, "mean", method, interval, params
    )
    validate_fold_graph(graph)
    return graph


def _months(first: str, periods: int) -> list[str]:
    """`periods` fines de ventana mensuales desde `first`."""
    return [f"{d:%Y-%m-%d}" for d in pd.date_range(first, periods=periods, freq="MS")]


def _random_graphs(
    ends: list[str], seed: int, *, method: str = "pcmci", dropped_share: float = 0.0
) -> list[FoldGraph]:
    """Un grafo aleatorio por fin de ventana, con semilla."""
    rng = np.random.default_rng(seed)
    pairs = [f"{a}>{b}" for a in COINS for b in COINS if a != b]
    graphs = []
    for end in ends:
        dropped = tuple(c for c in COINS[1:] if rng.random() < dropped_share)
        edges = [p for p in pairs if rng.random() < 0.4 and not set(p.split(">")) & set(dropped)]
        graphs.append(_graph(" ".join(edges), end=end, method=method, dropped=dropped))
    return graphs


def _status(current: FoldGraph, previous: FoldGraph) -> dict[str, str]:
    """`{"AAA>BBB": estado}` de `edge_status`."""
    table = ge.edge_status(current, previous)
    return {
        f"{r.source.removesuffix('USDT')}>{r.target.removesuffix('USDT')}": r.status
        for r in table.itertuples()
    }


# --- edge_status ---


def test_edge_status_hand_values() -> None:
    """La que estaba es kept; la que no, new; la invertida es new y no kept."""
    previous = _graph("AAA>BBB CCC>BBB", end="2022-10-01")
    current = _graph("AAA>BBB BBB>CCC BTC>AAA")
    assert _status(current, previous) == {"AAA>BBB": "kept", "BBB>CCC": "new", "BTC>AAA": "new"}


def test_edge_status_matches_by_name_not_position() -> None:
    """Las monedas en otro orden en la ventana anterior no cambian el resultado."""
    previous = _graph("AAA>BBB BTC>CCC", end="2022-10-01", coins=("CCC", "BBB", "BTC", "AAA"))
    current = _graph("AAA>BBB BTC>CCC CCC>BTC")
    assert _status(current, previous) == {"AAA>BBB": "kept", "BTC>CCC": "kept", "CCC>BTC": "new"}


@pytest.mark.parametrize(
    "previous",
    [
        _graph("AAA>BBB", end="2022-10-01", coins=("BTC", "AAA", "BBB")),
        _graph("AAA>BBB", end="2022-10-01", dropped=("CCC",)),
    ],
    ids=["ausente", "dropped"],
)
def test_edge_status_unobserved_coin_is_unknown(previous: FoldGraph) -> None:
    """Con un extremo sin observar antes, como lider o como seguidora, no es comparable."""
    current = _graph("AAA>BBB CCC>AAA BBB>CCC")
    assert _status(current, previous) == {
        "AAA>BBB": "kept",
        "CCC>AAA": "unknown",
        "BBB>CCC": "unknown",
    }


def test_edge_status_rejects_mixed_methods() -> None:
    """Comparar PCMCI con correlacion adelantada es un error."""
    with pytest.raises(ValueError, match="métodos distintos"):
        ge.edge_status(_graph("AAA>BBB"), _graph("AAA>BBB", method="lead_lag"))


def test_edge_status_empty_graph() -> None:
    """Sin relaciones sale una tabla vacia con las columnas."""
    table = ge.edge_status(_graph(), _graph("AAA>BBB", end="2022-10-01"))
    assert table.empty
    assert list(table.columns) == ["source", "target", "weight", "status"]


# --- core_presence ---


def _history(present: dict[str, int], dropped: dict[str, int], n: int) -> list[FoldGraph]:
    """`n` ventanas: cada par esta en las primeras `present` y cada moneda cae en las ultimas."""
    graphs = []
    for k, end in enumerate(_months("2022-01-01", n)):
        out = tuple(c for c, times in dropped.items() if k >= n - times)
        edges = " ".join(
            pair
            for pair, times in present.items()
            if k < times and not set(pair.split(">")) & set(out)
        )
        graphs.append(_graph(edges, end=end, dropped=out))
    return graphs


def test_core_presence_values() -> None:
    """1 esta, 0 no esta y NaN sin observar, con filas y columnas como se documentan."""
    graphs = _history({"AAA>BBB": 12, "BTC>CCC": 7}, {"CCC": 2}, 14)
    table = ge.core_presence(graphs)
    assert list(table.index) == ["AAA → BBB", "BTC → CCC"]
    assert list(table.columns) == [pd.Timestamp(e, tz="UTC") for e in _months("2022-01-01", 14)]
    nan = np.nan
    np.testing.assert_array_equal(table.loc["AAA → BBB"].to_numpy(), [1] * 12 + [0, 0])
    np.testing.assert_array_equal(table.loc["BTC → CCC"].to_numpy(), [1] * 7 + [0] * 5 + [nan, nan])


def test_core_presence_observable_threshold() -> None:
    """Con 12 ventanas observables entra y con 11 no, aunque este siempre."""
    graphs = _history({"BTC>AAA": 14, "BTC>BBB": 14}, {"AAA": 2, "BBB": 3}, 14)
    assert list(ge.core_presence(graphs).index) == ["BTC → AAA"]
    assert list(ge.core_presence(graphs, min_observable=11).index) == ["BTC → AAA", "BTC → BBB"]


def test_core_presence_share_threshold_and_order() -> None:
    """La mitad justa entra, por debajo no, y las filas van de mayor a menor presencia."""
    graphs = _history({"AAA>BBB": 6, "BBB>AAA": 5, "CCC>BTC": 12, "BTC>CCC": 9}, {}, 12)
    assert list(ge.core_presence(graphs).index) == ["CCC → BTC", "BTC → CCC", "AAA → BBB"]
    # 6 de 13 queda justo debajo de 0,5.
    assert ge.core_presence(_history({"AAA>BBB": 6}, {}, 13)).empty


def test_core_presence_does_not_depend_on_input_order() -> None:
    """Desordenar los grafos no cambia la tabla."""
    graphs = _random_graphs(_months("2022-01-01", 18), seed=99, dropped_share=0.15)
    shuffled = [graphs[i] for i in np.random.default_rng(1).permutation(len(graphs))]
    pd.testing.assert_frame_equal(ge.core_presence(shuffled), ge.core_presence(graphs))


def test_core_presence_agrees_with_edge_frequency() -> None:
    """La suma y el recuento de cada fila son n_present y n_observable de la tabla de 093."""
    graphs = _random_graphs(_months("2022-01-01", 24), seed=99, dropped_share=0.15)
    table = ge.core_presence(graphs)
    frequency = edge_frequency(disjoint_chains(graphs), min_observable=12)
    core = frequency[frequency["share"] >= 0.5]
    assert len(table) == len(core) > 0
    for row in core.itertuples():
        name = f"{row.source.removesuffix('USDT')} → {row.target.removesuffix('USDT')}"
        assert table.loc[name].sum() == row.n_present
        assert table.loc[name].count() == row.n_observable


def test_core_presence_rejects_mixed_methods() -> None:
    """Mezclar metodos es un error."""
    with pytest.raises(ValueError, match="un solo método"):
        ge.core_presence([_graph(), _graph(end="2023-02-01", method="lead_lag")])


def test_core_presence_without_core_is_empty() -> None:
    """Sin ninguna pareja persistente la tabla queda sin filas y con una columna por ventana."""
    table = ge.core_presence(_history({}, {}, 12))
    assert table.shape == (0, 12)


# --- figura: fin de año y serie de exceso ---


def _plot(pcmci: list[FoldGraph], lead_lag: list[FoldGraph] | None = None) -> Figure:
    """Figura con la misma historia en los dos metodos si no se da la de lead-lag."""
    if lead_lag is None:
        lead_lag = [_graph(end=f"{g.estimation_end:%Y-%m-%d}", method="lead_lag") for g in pcmci]
    return ge.plot_graph_evolution(pcmci, lead_lag, CATEGORIES)


def _rings(figure: Figure) -> list[Axes]:
    """Ejes de los grafos circulares: todos menos los dos ultimos, (b) y (c)."""
    return figure.axes[:-2]


def _series(figure: Figure, label: str = "PCMCI") -> pd.Series:
    """Serie de exceso dibujada en (b), por fecha."""
    (line,) = [x for x in figure.axes[-2].lines if x.get_label() == label]
    index = [pd.Timestamp(mdates.num2date(x)) for x in line.get_xdata(orig=False)]
    return pd.Series(line.get_ydata(), index=pd.DatetimeIndex(index), dtype="float64")


def _arrow_colors(ax: Axes) -> Counter:
    """Numero de flechas de cada color en un grafo circular."""
    return Counter(to_hex(p.get_edgecolor()) for p in ax.patches if isinstance(p, FancyArrowPatch))


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _year_history() -> list[FoldGraph]:
    """De oct-2022 a abr-2024; lo anterior y lo posterior a cada enero difieren a proposito."""
    edges = {end: "BBB>AAA" for end in _months("2022-10-01", 19)}
    edges["2022-10-01"] = "AAA>BBB BBB>CCC"
    edges["2023-01-01"] = "AAA>BBB CCC>BBB BTC>AAA"
    edges["2023-04-01"] = "BTC>AAA CCC>BBB"
    edges["2023-10-01"] = "BTC>CCC"
    edges["2024-01-01"] = "BTC>CCC AAA>BBB"
    edges["2024-04-01"] = "AAA>BBB"
    return [_graph(e, end=end) for end, e in edges.items()]


def test_year_end_rings_compare_with_three_months_before() -> None:
    """Un grafo por ventana que acaba en enero, comparado con la de octubre anterior."""
    rings = _rings(_plot(_year_history()))
    assert [ax.get_title() for ax in rings] == [
        "2022T4\n3 relaciones,\n1 de 3 comparables\nya estaban",
        "2023T4\n2 relaciones,\n1 de 2 comparables\nya estaban",
    ]
    assert _arrow_colors(rings[0]) == {KEPT: 1, NEW: 2}
    assert _arrow_colors(rings[1]) == {KEPT: 1, NEW: 1}


def test_unknown_edges_are_not_counted_as_comparable() -> None:
    """Lo no comparable se pinta en gris y no entra ni en K ni en M."""
    graphs = [
        _graph("AAA>BBB", end="2022-10-01", dropped=("CCC",)),
        _graph("AAA>BBB CCC>AAA BBB>CCC BBB>AAA"),
    ]
    (ring,) = _rings(_plot(graphs))
    assert ring.get_title() == "2022T4\n4 relaciones,\n1 de 2 comparables\nya estaban"
    assert _arrow_colors(ring) == {KEPT: 1, NEW: 1, UNKNOWN: 2}


def test_january_without_previous_window_is_not_drawn() -> None:
    """Un enero sin la ventana de 3 meses antes se salta."""
    # La historia empieza en noviembre: enero de 2023 no tiene la ventana de octubre.
    graphs = [_graph("AAA>BBB", end=e) for e in _months("2022-11-01", 15)]
    assert [ax.get_title()[:6] for ax in _rings(_plot(graphs))] == ["2023T4"]


def _gap_history() -> list[FoldGraph]:
    """De jul-2022 a abr-2023 sin diciembre, con valores de exceso calculables a mano."""
    edges = {end: "" for end in _months("2022-07-01", 10)}
    edges["2022-07-01"] = "AAA>BBB CCC>BTC"
    edges["2022-10-01"] = "AAA>BBB BTC>CCC"
    edges["2023-01-01"] = "AAA>BBB BTC>CCC"
    del edges["2022-12-01"]
    return [_graph(e, end=end) for end, e in edges.items()]


def test_excess_series_hand_values_and_gaps() -> None:
    """Identicos valen 1; un solape de 1 de 3 vale 4/15; sin pareja queda NaN."""
    series = ge._excess_series({g.estimation_end: g for g in _gap_history()})
    # La rejilla es mensual y completa aunque falte diciembre.
    assert list(series.index) == [_ts(e) for e in _months("2022-07-01", 10)]
    assert series[_ts("2022-10-01")] == pytest.approx(4 / 15)
    assert series[_ts("2023-01-01")] == pytest.approx(1.0)
    for end in ("2022-07-01", "2022-08-01", "2022-09-01", "2022-12-01", "2023-03-01"):
        assert np.isnan(series[_ts(end)]), end


def test_plot_rejects_a_missing_intermediate_month() -> None:
    """Sin un mes intermedio la figura no sale: las rachas del nucleo exigen la serie entera."""
    with pytest.raises(ValueError, match="falta un eslabon"):
        _plot(_gap_history())


def test_series_of_each_method_uses_its_own_graphs() -> None:
    """La linea de cada metodo sale de sus grafos."""
    ends = ["2022-10-01", "2022-11-01", "2022-12-01", "2023-01-01"]
    pcmci = [_graph("AAA>BBB", end=e) for e in ends]
    lead_lag = [_graph("AAA>BBB", end=e, method="lead_lag") for e in ends[:-1]]
    lead_lag.append(_graph("BBB>AAA", end=ends[-1], method="lead_lag"))
    figure = _plot(pcmci, lead_lag)
    assert _series(figure).iloc[-1] == pytest.approx(1.0)
    assert _series(figure, "Correlación adelantada").iloc[-1] < 0


@pytest.mark.parametrize("cut", ["2023-01-01", "2023-07-01", "2024-01-01"])
def test_later_windows_do_not_change_past_values(cut: str) -> None:
    """Antifuga: cambiar las ventanas posteriores no toca el exceso ni los estados hasta `cut`."""
    ends = _months("2022-10-01", 19)
    base = _random_graphs(ends, seed=1)
    other = _random_graphs(ends, seed=2)
    changed = [a if a.estimation_end <= _ts(cut) else b for a, b in zip(base, other, strict=True)]
    before, after = _plot(base), _plot(changed)
    pd.testing.assert_series_equal(_series(before)[: _ts(cut)], _series(after)[: _ts(cut)])
    assert not _series(before).equals(_series(after))
    past = [i for i, year in enumerate((2023, 2024)) if _ts(f"{year}-01-01") <= _ts(cut)]
    for i in past:
        a, b = _rings(before)[i], _rings(after)[i]
        assert a.get_title() == b.get_title()
        assert _arrow_colors(a) == _arrow_colors(b)


def test_plot_titles_with_and_without_core() -> None:
    """El titulo menciona el nucleo solo si existe; sin el, (c) lo dice."""
    with_core = _plot(_history({"AAA>BBB": 14}, {}, 14))
    assert "núcleo" in with_core.get_suptitle()
    assert [t.get_text() for t in with_core.axes[-1].get_yticklabels()] == ["AAA → BBB"]
    assert "14/14" in [t.get_text() for t in with_core.axes[-1].texts]
    without = _plot(_history({}, {}, 14))
    assert "núcleo" not in without.get_suptitle()
    assert "Ninguna pareja cumple el criterio" in [t.get_text() for t in without.axes[-1].texts]
    assert _rings(without)[0].get_title() == "2022T4\n0 relaciones,\n0 de 0 comparables\nya estaban"


def _valid(method: str) -> list[FoldGraph]:
    return [_graph(end=e, method=method) for e in _months("2022-10-01", 4)]


@pytest.mark.parametrize("which", ["pcmci", "lead_lag"])
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("vacio", "no hay grafos"),
        ("metodo", "solo grafos de"),
        ("ventana", "3 meses"),
        ("sin_ventana", "3 meses"),
        ("repetida", "repetidas"),
    ],
)
def test_plot_rejects_bad_graphs(which: str, case: str, message: str) -> None:
    """Metodo cambiado, ventana que no es de 3 meses, ventanas repetidas o ningun grafo."""
    graphs = {"pcmci": _valid("pcmci"), "lead_lag": _valid("lead_lag")}
    other = "lead_lag" if which == "pcmci" else "pcmci"
    bad = {
        "vacio": [],
        "metodo": [*graphs[which], _graph(end="2023-02-01", method=other)],
        "ventana": [*graphs[which], _graph(end="2023-02-01", method=which, window=6)],
        "sin_ventana": [*graphs[which], _graph(end="2023-02-01", method=which, window=None)],
        "repetida": [*graphs[which], graphs[which][-1]],
    }
    graphs[which] = bad[case]
    with pytest.raises(ValueError, match=message):
        ge.plot_graph_evolution(graphs["pcmci"], graphs["lead_lag"], CATEGORIES)


@pytest.mark.parametrize(
    "ends",
    [_months("2022-02-01", 11), ["2022-11-01", "2022-12-01", "2023-01-01"]],
    ids=["sin-enero", "enero-sin-anterior"],
)
def test_plot_needs_a_january_window(ends: list[str]) -> None:
    """Sin ninguna ventana de enero comparable no hay panel (a)."""
    with pytest.raises(ValueError, match="enero"):
        _plot([_graph(end=e) for e in ends])


# --- informe sobre una cache temporal ---


def _universe() -> pd.DataFrame:
    return pd.DataFrame({"symbol": list(CATEGORIES), "category": list(CATEGORIES.values())})


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Todas las ventanas de FIRST_END a LAST_END de los dos metodos, guardadas en disco."""
    directory = tmp_path_factory.mktemp("windows")
    ends = [f"{d:%Y-%m-%d}" for d in ge.window_ends(ge.FIRST_END, ge.LAST_END)]
    for method, seed in (("pcmci", 1), ("lead_lag", 2)):
        for graph in _random_graphs(ends, seed=seed, method=method):
            save_fold_graph(graph, cache_dir=directory)
    return directory


def test_report_writes_png_and_pdf(cache: Path, tmp_path: Path) -> None:
    """Con la cache completa escribe los dos ficheros en la carpeta pedida."""
    paths = ge.build_graph_evolution_report(universe=_universe(), out_dir=tmp_path, cache_dir=cache)
    assert paths.png == tmp_path / "graph_evolution_3m.png"
    assert paths.pdf == tmp_path / "graph_evolution_3m.pdf"
    assert paths.png.stat().st_size > 0
    assert paths.pdf.read_bytes().startswith(b"%PDF")


def test_plot_is_deterministic() -> None:
    """Los mismos grafos dan la misma serie, los mismos titulos y las mismas flechas."""
    graphs = _random_graphs(_months("2022-10-01", 16), seed=5)
    first, second = _plot(graphs), _plot(graphs)
    pd.testing.assert_series_equal(_series(first), _series(second))
    for a, b in zip(_rings(first), _rings(second), strict=True):
        assert a.get_title() == b.get_title()
        assert [p.get_path().vertices.tolist() for p in a.patches] == [
            p.get_path().vertices.tolist() for p in b.patches
        ]


@pytest.mark.parametrize("method", ["pcmci", "lead_lag"])
@pytest.mark.parametrize("month", ["2021-07", "2023-05", "2026-01"])
def test_report_missing_window_names_month_and_command(
    monkeypatch: pytest.MonkeyPatch, cache: Path, tmp_path: Path, method: str, month: str
) -> None:
    """Falte la primera, una intermedia o la ultima, el error dice el mes y como generarlo."""
    real = ge.load_window_graphs

    def without(name: str, **kwargs: object) -> list[FoldGraph]:
        graphs = real(name, **kwargs)
        if name != method:
            return graphs
        return [g for g in graphs if f"{g.estimation_end:%Y-%m}" != month]

    monkeypatch.setattr(ge, "load_window_graphs", without)
    with pytest.raises(ValueError, match=month) as error:
        ge.build_graph_evolution_report(universe=_universe(), out_dir=tmp_path, cache_dir=cache)
    assert "graph-windows" in str(error.value)
    assert method in str(error.value)
    assert not list(tmp_path.iterdir())


def test_report_without_any_graph_names_the_command(tmp_path: Path) -> None:
    """Sin ningun grafo guardado el error tambien dice como generarlos."""
    with pytest.raises(ValueError, match="graph-windows"):
        ge.build_graph_evolution_report(
            universe=_universe(), out_dir=tmp_path / "out", cache_dir=tmp_path / "vacia"
        )
    assert not (tmp_path / "out").exists()


# --- CLI ---


def test_cli_ok_exit_0(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Si el informe va bien sale 0 y se le pasa la carpeta pedida."""
    calls = []

    def fake(**kwargs: object) -> ge.GraphEvolutionPaths:
        calls.append(kwargs)
        return ge.GraphEvolutionPaths(tmp_path / "x.png", tmp_path / "x.pdf")

    monkeypatch.setattr(cli, "build_graph_evolution_report", fake)
    assert cli.main(["graph-evolution", "--out-dir", str(tmp_path)]) == 0
    assert calls == [{"out_dir": str(tmp_path)}]


def test_cli_missing_graphs_exit_1_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Sin grafos sale 1 y se registra una linea con el comando, sin excepcion."""
    real = ge.build_graph_evolution_report

    def redirected(**kwargs: object) -> ge.GraphEvolutionPaths:
        return real(universe=_universe(), cache_dir=tmp_path / "vacia", **kwargs)

    errors = []
    monkeypatch.setattr(cli, "build_graph_evolution_report", redirected)
    monkeypatch.setattr(cli.logger, "error", lambda msg, *args: errors.append(msg % args))
    assert cli.main(["graph-evolution", "--out-dir", str(tmp_path / "out")]) == 1
    assert len(errors) == 1
    assert "graph-windows" in errors[0]
    captured = capsys.readouterr()
    assert "Traceback" not in captured.out + captured.err


@pytest.mark.parametrize("error", [ValueError, RuntimeError, OSError, ConfigError])
def test_cli_job_failure_exit_1(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    """Un fallo esperado del trabajo da 1."""

    def fail(**kwargs: object) -> None:
        raise error("x")

    monkeypatch.setattr(cli, "build_graph_evolution_report", fail)
    assert cli.main(["graph-evolution"]) == 1
