"""Estudio y CLI de `stability-similarity` (MIAX-092): grafos sinteticos en `tmp_path`."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as eval_cli
import miax.eval.graph_windows as gw
import miax.eval.stability_study as study
from miax.graph.contract import FoldGraph, save_fold_graph
from miax.graph.stability import DECAY_COLUMNS, PAIR_COLUMNS

INTERVALS = {"pcmci": "5m", "lead_lag": "1m"}
ENDS = ["2024-10-01", "2024-11-01", "2024-12-01", "2025-01-01", "2025-02-01"]
TABLES = ("pairs", "series", "decay")


@pytest.fixture(autouse=True)
def _never_read_the_real_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """La carpeta por defecto de los grafos apunta a `tmp_path`."""
    monkeypatch.setattr(gw, "GRAPH_DIR", str(tmp_path / "graphs"))


def _save(method: str, end: str, cache: str, *, window: int = 3, shift: int = 0) -> None:
    """Grafo de 4 monedas: un ciclo de 3 aristas que rota con `shift`."""
    corr = np.zeros((4, 4))
    lag = np.zeros((4, 4), dtype=np.int64)
    for i in range(3):
        row, col = (i + shift) % 4, (i + shift + 1) % 4
        corr[row, col], lag[row, col] = 0.3, 1
    stop = pd.Timestamp(end, tz="UTC")
    graph = FoldGraph(
        ("A", "B", "C", "D"),
        np.abs(corr),
        corr,
        lag,
        stop,
        stop - pd.DateOffset(months=window),
        stop,
        gw.CAUSAL_FACTOR,
        method,
        INTERVALS[method],
        {"window_months": window},
    )
    save_fold_graph(graph, cache_dir=cache)


def _fill(
    methods: tuple[str, ...] = ("pcmci", "lead_lag"), *, window: int = 3, ends: list[str] = ENDS
) -> str:
    cache = gw.windows_dir(window)
    for method in methods:
        for index, end in enumerate(ends):
            _save(method, end, cache, window=window, shift=index % 2)
    return cache


def test_study_pairs_series_and_decay() -> None:
    """Todos los pares por metodo; la serie es el paso minimo y la ventana."""
    cache = _fill()
    result = study.study_similarity(cache_dir=cache)
    assert list(result.pairs.columns) == PAIR_COLUMNS
    assert list(result.decay.columns) == DECAY_COLUMNS
    assert result.pairs["method"].value_counts().to_dict() == {"pcmci": 10, "lead_lag": 10}
    assert sorted(result.series["gap_months"].unique()) == [1, 3]
    # Por metodo: 4 pares a gap 1 y 2 a gap 3.
    assert len(result.series) == 12
    assert (result.series.loc[result.series["gap_months"] == 3, "shared_data"] == 0).all()
    assert len(result.decay) == 8
    one = result.decay.set_index(["method", "gap_months"])
    assert one.loc[("pcmci", 1), "n_pairs"] == 4
    # Grafos alternos: a gap 2 son identicos; a gap 1 comparten 2 de 4.
    assert one.loc[("pcmci", 2), "jaccard"] == 1
    assert one.loc[("pcmci", 1), "jaccard"] == pytest.approx(0.5)


def test_study_minimum_step_is_not_assumed() -> None:
    """Con grafos cada 2 meses la serie usa gap 2, mas el gap de la ventana."""
    ends = ["2024-01-01", "2024-03-01", "2024-05-01", "2024-07-01"]
    cache = _fill(("pcmci",), window=6, ends=ends)
    result = study.study_similarity(["pcmci"], window_months=6, cache_dir=cache)
    assert sorted(result.series["gap_months"].unique()) == [2, 6]


def test_study_default_folder_follows_window() -> None:
    """Sin `cache_dir` se lee la carpeta de esa ventana."""
    _fill(("pcmci",), window=6)
    assert len(study.study_similarity(["pcmci"], window_months=6).pairs) == 10
    with pytest.raises(ValueError):
        study.study_similarity(["pcmci"], window_months=3)


def test_study_reads_the_given_folder(tmp_path: Path) -> None:
    """`cache_dir` distinto de la carpeta por defecto."""
    cache = str(tmp_path / "other")
    for end in ENDS[:2]:
        _save("pcmci", end, cache)
    assert len(study.study_similarity(["pcmci"], cache_dir=cache).pairs) == 1


def test_study_repeated_method_counts_once() -> None:
    """Un metodo repetido no duplica pares."""
    cache = _fill(("pcmci",))
    assert len(study.study_similarity(["pcmci", "pcmci"], cache_dir=cache).pairs) == 10


@pytest.mark.parametrize(
    ("methods", "message"),
    [("pcmci", "lista no vacia"), ([], "lista no vacia"), (["otro"], "method debe")],
)
def test_study_rejects_methods(methods: object, message: str) -> None:
    """Texto suelto, lista vacia o metodo desconocido."""
    with pytest.raises(ValueError, match=message):
        study.study_similarity(methods, cache_dir=_fill())


def test_study_rejects_missing_and_mixed_window() -> None:
    """Sin grafos o con ventanas mezcladas."""
    cache = gw.windows_dir(3)
    with pytest.raises(ValueError, match="no hay grafos"):
        study.study_similarity(["pcmci"], cache_dir=cache)
    _save("pcmci", "2025-01-01", cache)
    _save("pcmci", "2025-02-01", cache, window=6)
    with pytest.raises(ValueError):
        study.study_similarity(["pcmci"], cache_dir=cache)


def test_write_tables(tmp_path: Path) -> None:
    """Tres CSV con el nombre de la ventana, releibles e identicos entre ejecuciones."""
    result = study.study_similarity(cache_dir=_fill())
    paths = study.write_similarity_tables(result, window_months=3, out_dir=tmp_path / "a" / "b")
    assert [p.name for p in paths] == [f"stability_{n}_3m.csv" for n in TABLES]
    for path, table in zip(paths, (result.pairs, result.series, result.decay), strict=True):
        pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)
    again = study.write_similarity_tables(
        study.study_similarity(cache_dir=gw.windows_dir(3)), out_dir=tmp_path / "c"
    )
    for first, second in zip(paths, again, strict=True):
        assert first.read_bytes() == second.read_bytes()
        assert b"\r" not in first.read_bytes()


def test_cli_ok(tmp_path: Path) -> None:
    """Codigo 0 y las tres tablas."""
    _fill()
    out = tmp_path / "out"
    assert eval_cli.main(["stability-similarity", "--out-dir", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(f"stability_{n}_3m.csv" for n in TABLES)
    assert set(pd.read_csv(out / "stability_pairs_3m.csv")["method"]) == {"pcmci", "lead_lag"}


def test_cli_passes_methods_and_window(tmp_path: Path) -> None:
    """Metodo y ventana llegan al estudio y al nombre."""
    _fill(("lead_lag",), window=6)
    argv = ["stability-similarity", "--methods", "lead_lag", "--window-months", "6"]
    assert eval_cli.main([*argv, "--out-dir", str(tmp_path)]) == 0
    pairs = pd.read_csv(tmp_path / "stability_pairs_6m.csv")
    assert set(pairs["method"]) == {"lead_lag"}
    assert pairs["shared_data"].iloc[0] == pytest.approx(5 / 6)


def test_cli_returns_1_without_graphs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Sin grafos: 1, el comando que los genera y ninguna tabla."""
    out = tmp_path / "out"
    eval_cli.logger.addHandler(caplog.handler)
    try:
        code = eval_cli.main(["stability-similarity", "--out-dir", str(out)])
    finally:
        eval_cli.logger.removeHandler(caplog.handler)
    assert code == 1
    assert "python -m miax.eval graph-windows --window-months 3" in caplog.text
    assert not out.exists()


def test_cli_returns_1_when_one_method_is_missing(tmp_path: Path) -> None:
    """Falta un metodo: 1."""
    _fill(("pcmci",))
    assert eval_cli.main(["stability-similarity", "--out-dir", str(tmp_path / "out")]) == 1


def test_cli_returns_1_with_corrupt_graph(tmp_path: Path) -> None:
    """Grafo ilegible: 1."""
    cache = _fill()
    next(Path(cache).rglob("fold-*.npz")).write_bytes(b"roto")
    assert eval_cli.main(["stability-similarity", "--out-dir", str(tmp_path / "out")]) == 1


def test_cli_returns_1_when_output_is_a_file(tmp_path: Path) -> None:
    """Carpeta de salida imposible: 1."""
    _fill()
    (tmp_path / "file").write_text("x")
    assert eval_cli.main(["stability-similarity", "--out-dir", str(tmp_path / "file")]) == 1


def test_cli_single_graph_has_no_traceback(tmp_path: Path) -> None:
    """Con un solo grafo no hay pares: sale con codigo 0 o 1, sin excepcion."""
    _fill(("pcmci",), ends=["2025-01-01"])
    argv = ["stability-similarity", "--methods", "pcmci", "--out-dir", str(tmp_path / "out")]
    assert eval_cli.main(argv) in (0, 1)


@pytest.mark.parametrize(
    "extra",
    [
        ["--window-months", "0"],
        ["--window-months", "-1"],
        ["--window-months", "x"],
        ["--methods", "otro"],
        ["--methods"],
        ["--nada"],
    ],
)
def test_cli_returns_2(tmp_path: Path, extra: list[str]) -> None:
    """Argumentos invalidos: 2 y sin tablas."""
    out = tmp_path / "out"
    assert eval_cli.main(["stability-similarity", "--out-dir", str(out), *extra]) == 2
    assert not out.exists()


# --- persistencia (MIAX-093) ---

PERSISTENCE_TABLES = ("retention", "spells", "survival", "edges")
QUARTER_ENDS = ["2024-07-01", "2024-10-01", "2025-01-01"]


def test_persistence_one_chain_by_hand() -> None:
    """Ciclos 0, 1, 0: 2 de 3 a un paso, 2 de 3 a dos y S(1) = 0."""
    cache = _fill(("pcmci",), ends=QUARTER_ENDS)
    result = study.study_persistence(["pcmci"], cache_dir=cache)
    retention = result.retention.set_index("step")
    assert retention.loc[1, "retention"] == pytest.approx(2 / 3)
    assert retention.loc[2, "retention"] == pytest.approx(1)
    assert retention.loc[1, "chance"] == pytest.approx(0.25)
    assert len(result.spells) == 5
    one = result.survival.iloc[0]
    assert (one["n_at_risk"], one["n_ended"], one["survival"]) == (1, 1, 0)
    assert one["chance_survival"] == pytest.approx(0.25)
    assert result.edges.empty


def test_persistence_monthly_graphs_form_disjoint_chains() -> None:
    """5 meses: cadenas [oct, ene], [nov, feb] y [dic]; las nacidas no informan de S(1)."""
    cache = _fill()
    result = study.study_persistence(cache_dir=cache)
    one = result.retention[result.retention["step"] == 1].set_index("method")
    assert one["n_at_risk"].tolist() == [6, 6]
    assert one["retention"].tolist() == pytest.approx([2 / 3, 2 / 3])
    assert result.retention["step"].max() == 1
    assert result.spells.groupby("method")["chain"].nunique().tolist() == [3, 3]
    assert result.survival.empty
    edges = result.edges.set_index(["method", "source", "target"])
    assert len(edges) == 24
    assert edges.loc[("pcmci", "A", "B"), "share"] == pytest.approx(0.6)
    assert edges.loc[("pcmci", "B", "C"), "share"] == 1


def test_persistence_chance_survival_uses_each_method_density() -> None:
    """Azar propio de cada metodo."""
    cache = _fill(("pcmci",), ends=QUARTER_ENDS)
    for index, end in enumerate(QUARTER_ENDS):
        _save("lead_lag", end, cache, shift=index % 2)
    result = study.study_persistence(cache_dir=cache)
    assert sorted(result.survival["method"]) == ["lead_lag", "pcmci"]
    assert result.survival["chance_survival"].tolist() == pytest.approx([0.25, 0.25])


def test_persistence_repeated_method_counts_once() -> None:
    """Un metodo repetido no duplica."""
    cache = _fill(("pcmci",))
    once = study.study_persistence(["pcmci"], cache_dir=cache)
    twice = study.study_persistence(["pcmci", "pcmci"], cache_dir=cache)
    pd.testing.assert_frame_equal(once.retention, twice.retention)
    pd.testing.assert_frame_equal(once.spells, twice.spells)


@pytest.mark.parametrize(
    ("methods", "message"),
    [("pcmci", "lista no vacia"), ([], "lista no vacia"), (["otro"], "method debe")],
)
def test_persistence_rejects_methods(methods: object, message: str) -> None:
    """Texto suelto, vacio o desconocido."""
    with pytest.raises(ValueError, match=message):
        study.study_persistence(methods, cache_dir=_fill())


def test_persistence_rejects_broken_chain_and_missing_graphs() -> None:
    """Sin grafos o con huecos."""
    with pytest.raises(ValueError, match="no hay grafos"):
        study.study_persistence(["pcmci"])
    cache = _fill(("pcmci",), ends=["2024-01-01", "2024-07-01"])
    with pytest.raises(ValueError, match="falta un eslabon"):
        study.study_persistence(["pcmci"], cache_dir=cache)


def test_persistence_write_tables(tmp_path: Path) -> None:
    """Cuatro CSV releibles e identicos entre ejecuciones."""
    cache = _fill(ends=QUARTER_ENDS + ["2025-04-01"])
    result = study.study_persistence(cache_dir=cache)
    paths = study.write_persistence_tables(result, out_dir=tmp_path / "a" / "b")
    assert [p.name for p in paths] == [f"stability_{n}_3m.csv" for n in PERSISTENCE_TABLES]
    for path, name in zip(paths, PERSISTENCE_TABLES, strict=True):
        table = getattr(result, name)
        assert not table.empty
        pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)
    again = study.write_persistence_tables(
        study.study_persistence(cache_dir=cache), out_dir=tmp_path / "c"
    )
    for first, second in zip(paths, again, strict=True):
        assert first.read_bytes() == second.read_bytes()
        assert b"\r" not in first.read_bytes()


def test_persistence_cli_ok(tmp_path: Path) -> None:
    """Codigo 0 y cuatro tablas."""
    _fill()
    out = tmp_path / "out"
    assert eval_cli.main(["stability-persistence", "--out-dir", str(out)]) == 0
    expected = sorted(f"stability_{n}_3m.csv" for n in PERSISTENCE_TABLES)
    assert sorted(p.name for p in out.iterdir()) == expected


def test_persistence_cli_passes_methods_and_window(tmp_path: Path) -> None:
    """Metodo y ventana llegan al estudio."""
    _fill(("lead_lag",), window=6)
    argv = ["stability-persistence", "--methods", "lead_lag", "--window-months", "6"]
    assert eval_cli.main([*argv, "--out-dir", str(tmp_path)]) == 0
    spells = pd.read_csv(tmp_path / "stability_spells_6m.csv")
    assert set(spells["method"]) == {"lead_lag"}


@pytest.mark.parametrize("ends", [["2025-01-01"], QUARTER_ENDS])
def test_persistence_cli_without_edges_or_pairs(tmp_path: Path, ends: list[str]) -> None:
    """Un solo grafo, o grafos sin aristas: codigo 0 sin excepcion."""
    cache = gw.windows_dir(3)
    for end in ends:
        _save("pcmci", end, cache)
    if len(ends) > 1:
        stop = pd.Timestamp(ends[0], tz="UTC")
        zeros = np.zeros((2, 2))
        for end in ends:
            stop = pd.Timestamp(end, tz="UTC")
            graph = FoldGraph(
                ("A", "B"),
                zeros,
                zeros,
                zeros.astype(np.int64),
                stop,
                stop - pd.DateOffset(months=3),
                stop,
                gw.CAUSAL_FACTOR,
                "pcmci",
                "5m",
                {"window_months": 3},
            )
            save_fold_graph(graph, cache_dir=cache)
    argv = ["stability-persistence", "--methods", "pcmci", "--out-dir", str(tmp_path / "out")]
    assert eval_cli.main(argv) == 0


def test_persistence_cli_returns_1_without_graphs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Sin grafos: 1 y comando que los genera."""
    out = tmp_path / "out"
    eval_cli.logger.addHandler(caplog.handler)
    try:
        code = eval_cli.main(["stability-persistence", "--out-dir", str(out)])
    finally:
        eval_cli.logger.removeHandler(caplog.handler)
    assert code == 1
    assert "python -m miax.eval graph-windows --window-months 3" in caplog.text
    assert not out.exists()


@pytest.mark.parametrize("problem", ["corrupt", "broken_chain", "output"])
def test_persistence_cli_returns_1(tmp_path: Path, problem: str) -> None:
    """Grafo roto, cadena rota o salida imposible."""
    ends = ["2024-01-01", "2024-07-01"] if problem == "broken_chain" else ENDS
    cache = _fill(ends=ends)
    out = tmp_path / "out"
    if problem == "corrupt":
        next(Path(cache).rglob("fold-*.npz")).write_bytes(b"roto")
    if problem == "output":
        out.write_text("x")
    assert eval_cli.main(["stability-persistence", "--out-dir", str(out)]) == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["--window-months", "0"],
        ["--window-months", "-1"],
        ["--window-months", "x"],
        ["--methods", "otro"],
        ["--methods"],
        ["--nada"],
    ],
)
def test_persistence_cli_returns_2(tmp_path: Path, extra: list[str]) -> None:
    """Argumentos invalidos: 2 y sin tablas."""
    out = tmp_path / "out"
    assert eval_cli.main(["stability-persistence", "--out-dir", str(out), *extra]) == 2
    assert not out.exists()


def test_persistence_chance_survival_uses_one_step_density() -> None:
    """Densidades distintas: la curva usa la de un paso (2/9), no la de dos (1/4)."""
    cache = gw.windows_dir(3)
    for end, edges in zip(QUARTER_ENDS, (["AB"], ["AB", "BC"], ["AB", "CD", "DA"]), strict=True):
        lag = np.zeros((4, 4), dtype=np.int64)
        for source, target in edges:
            lag["ABCD".index(source), "ABCD".index(target)] = 1
        corr = 0.3 * lag
        stop = pd.Timestamp(end, tz="UTC")
        graph = FoldGraph(
            ("A", "B", "C", "D"),
            corr.copy(),
            corr,
            lag,
            stop,
            stop - pd.DateOffset(months=3),
            stop,
            gw.CAUSAL_FACTOR,
            "pcmci",
            "5m",
            {"window_months": 3},
        )
        save_fold_graph(graph, cache_dir=cache)
    result = study.study_persistence(["pcmci"], cache_dir=cache)
    assert result.retention["chance"].tolist() == pytest.approx([2 / 9, 1 / 4])
    assert result.survival["chance_survival"].iloc[0] == pytest.approx(2 / 9)


# --- rupturas (MIAX-094) ---

COINS = tuple(f"C{i:02d}" for i in range(12))
MONTHLY = [f"{d:%Y-%m-%d}" for d in pd.date_range("2022-02-01", periods=30, freq="MS")]
QUARTERLY = [f"{d:%Y-%m-%d}" for d in pd.date_range("2020-01-01", periods=20, freq="QS")]
SERIES = 19
REGIME_FILES = ("breaks", "breaks_common", "contrast")


def _save_regimes(
    method: str, ends: list[str], *, cut: int, drop: int = 0, seed: int = 94
) -> list[str]:
    """Grafos de 12 monedas; desde la ventana `cut` se usa otro juego de aristas.

    Todas las ventanas excluyen (`dropped`) las `drop` primeras: quedan `12 - drop` fijas.
    """
    window = study.REGIME_WINDOWS[method]
    rng = np.random.default_rng(seed)
    pairs = [(i, j) for i in range(12) for j in range(12) if i != j]
    order = rng.permutation(len(pairs))
    regimes = [[pairs[k] for k in order[:30]], [pairs[k] for k in order[30:60]]]
    starts = []
    for index, end in enumerate(ends):
        pool = regimes[int(index >= cut)]
        lag = np.zeros((12, 12), dtype=np.int64)
        for k in rng.choice(30, 22, replace=False):
            lag[pool[k]] = 1
        for k in rng.choice(len(pairs), 5, replace=False):
            lag[pairs[k]] = 1
        dropped = list(COINS[:drop])
        corr = 0.3 * lag
        stop = pd.Timestamp(end, tz="UTC")
        start = stop - pd.DateOffset(months=window)
        starts.append(f"{start:%Y-%m-%d}")
        graph = FoldGraph(
            COINS,
            corr.copy(),
            corr,
            lag,
            stop,
            start,
            stop,
            gw.CAUSAL_FACTOR,
            method,
            INTERVALS[method],
            {"window_months": window, "dropped": dropped},
        )
        save_fold_graph(graph, cache_dir=gw.windows_dir(window))
    return starts


@pytest.fixture
def study_logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Los loggers de miax no propagan: se les cuelga el handler de caplog."""
    study.logger.addHandler(caplog.handler)
    eval_cli.logger.addHandler(caplog.handler)
    yield caplog
    study.logger.removeHandler(caplog.handler)
    eval_cli.logger.removeHandler(caplog.handler)


@pytest.fixture
def fast_null(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nulo fijo (umbral 3) para las pruebas que no miran el umbral."""
    monkeypatch.setattr(study, "null_maxima", lambda *a, **k: {"x": np.full(19, 3.0)})


def test_regimes_end_to_end_date_is_first_new_window(tmp_path: Path) -> None:
    """Ruptura plantada en la ventana 17: fecha = su `estimation_start`, sin desfase."""
    starts = _save_regimes("lead_lag", MONTHLY, cut=17)
    [result] = study.study_regimes(["lead_lag"], n_series=SERIES)
    main = result.breaks[result.breaks["main"]]
    assert main["break"].iloc[0] == starts[17]
    assert main["order"].iloc[0] == 1
    assert main["p_value"].iloc[0] == pytest.approx(1 / (1 + SERIES))
    assert bool(main["firm"].iloc[0])
    assert result.breaks.loc[~result.breaks["main"], "firm"].isna().all()
    assert list(result.breaks.columns) == study.REGIME_COLUMNS
    assert result.window_months == 1
    curve = result.contrast
    assert list(curve.columns) == study.CONTRAST_COLUMNS
    assert curve.groupby("half_width").size().to_dict() == {6: 30 - 11, 4: 30 - 7}
    six = curve[curve["half_width"] == 6]
    assert (six["break"].iloc[0], six["break"].iloc[-1]) == (starts[6], starts[24])
    assert six["main"].all() and not curve[curve["half_width"] == 4]["main"].any()
    assert curve["p_value"].between(1 / (1 + SERIES), 1).all()
    # 12 monedas fijas: hay repeticion y marca la misma fecha.
    assert result.common.loc[result.common["main"], "break"].iloc[0] == starts[17]


@pytest.mark.usefixtures("fast_null")
def test_regimes_pcmci_uses_the_calendar_quarter_chain() -> None:
    """Ventanas de 3 meses cada mes: solo la cadena que acaba en enero, abril, julio, octubre."""
    ends = [f"{d:%Y-%m-%d}" for d in pd.date_range("2020-02-01", periods=60, freq="MS")]
    _save_regimes("pcmci", ends, cut=33)
    [result] = study.study_regimes(["pcmci"], n_series=19)
    dates = pd.to_datetime(result.contrast["break"])
    assert set(dates.dt.month) == {1, 4, 7, 10}
    assert result.window_months == 3
    # 20 ventanas en la cadena: 20 - 2*w + 1 cortes.
    assert result.contrast.groupby("half_width").size().to_dict() == {4: 13, 3: 15}


def test_regimes_without_january_chain_raises() -> None:
    """Cadena que no acaba en enero."""
    _save_regimes(
        "pcmci",
        [f"{d:%Y-%m-%d}" for d in pd.date_range("2020-02-01", periods=16, freq="QS-FEB")],
        cut=8,
    )
    with pytest.raises(ValueError, match="fin en enero"):
        study.study_regimes(["pcmci"], n_series=19)


@pytest.mark.parametrize(("drop", "repeated"), [(4, True), (5, False)])
def test_regimes_common_repetition_needs_eight_fixed_coins(
    monkeypatch: pytest.MonkeyPatch, study_logs: pytest.LogCaptureFixture, drop: int, repeated: bool
) -> None:
    """Con 8 fijas se repite, con 7 solo se avisa; el umbral usa las aristas y monedas fijas."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13, drop=drop)
    calls = []

    def spy(counts: list, half_width: int, **kwargs: int) -> dict:
        calls.append((list(counts), kwargs.get("n_symbols", 40)))
        return {"x": np.full(19, 3.0)}

    monkeypatch.setattr(study, "null_maxima", spy)
    [result] = study.study_regimes(["lead_lag"], n_series=19)
    assert ("sin repeticion, solo 7 monedas fijas" in study_logs.text) is (not repeated)
    assert result.common.empty is (not repeated)
    assert list(result.common.columns) == study.REGIME_COLUMNS
    assert [n for _, n in calls] == ([40, 40, 8, 8] if repeated else [40, 40])
    graphs = gw.load_window_graphs("lead_lag", window_months=1)
    assert calls[0][0] == [g.n_edges for g in graphs]
    if repeated:
        assert calls[2][0] == [int((g.lag[drop:, drop:] > 0).sum()) for g in graphs]


@pytest.mark.usefixtures("fast_null")
def test_regimes_common_failure_only_warns(
    monkeypatch: pytest.MonkeyPatch, study_logs: pytest.LogCaptureFixture
) -> None:
    """Si la repeticion falla, el estudio principal se conserva."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    real = study.lift_matrix

    def fail(graphs: list, *, symbols: list | None = None) -> pd.DataFrame:
        if symbols is not None:
            raise ValueError("boom")
        return real(graphs)

    monkeypatch.setattr(study, "lift_matrix", fail)
    [result] = study.study_regimes(["lead_lag"], n_series=19)
    assert result.common.empty and not result.contrast.empty
    assert "sin repeticion con monedas fijas: boom" in study_logs.text


@pytest.mark.usefixtures("fast_null")
def test_regimes_deterministic_and_repeated_method() -> None:
    """Misma semilla, mismas tablas."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    first = study.study_regimes(["lead_lag", "lead_lag"], n_series=19)
    second = study.study_regimes(["lead_lag"], n_series=19)
    assert len(first) == 1
    for name in ("breaks", "common", "contrast"):
        pd.testing.assert_frame_equal(getattr(first[0], name), getattr(second[0], name))


@pytest.mark.parametrize("methods", ["lead_lag", []])
def test_regimes_rejects_methods(methods: object) -> None:
    """Texto suelto o lista vacia."""
    with pytest.raises(ValueError, match="lista no vacia"):
        study.study_regimes(methods)


def test_regimes_too_few_series_is_infinite_threshold() -> None:
    """Con 18 series ningun p baja de 0,05."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    with pytest.raises(ValueError, match="umbral infinito"):
        study.study_regimes(["lead_lag"], n_series=18)


@pytest.mark.usefixtures("fast_null")
def test_write_regime_tables(tmp_path: Path) -> None:
    """Tres CSV; la repeticion imposible queda solo con cabecera."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13, drop=5)
    [result] = study.study_regimes(["lead_lag"], n_series=19)
    paths = study.write_regime_tables(result, out_dir=tmp_path / "a")
    assert [p.name for p in paths] == [f"stability_{n}_1m.csv" for n in REGIME_FILES]
    assert pd.read_csv(paths[0])["break"].tolist() == result.breaks["break"].tolist()
    assert list(pd.read_csv(paths[1]).columns) == study.REGIME_COLUMNS
    assert len(pd.read_csv(paths[2])) == len(result.contrast)


@pytest.mark.parametrize(
    ("offset", "firm"), [(0, True), (2, True), (-2, True), (3, False), (-3, False)]
)
def test_regimes_firm_needs_the_other_width_within_two_windows(
    monkeypatch: pytest.MonkeyPatch, offset: int, firm: bool
) -> None:
    """`firm` solo en la anchura principal; la fecha y el contraste son los del corte."""
    cuts = {6: [12], 4: [12 + offset]}
    monkeypatch.setattr(study, "find_breaks", lambda c, w, t: cuts[w])
    monkeypatch.setattr(study, "null_maxima", lambda *a, **k: {"x": np.zeros(19)})
    values = np.random.default_rng(94).normal(size=(30, 30))
    index = pd.date_range("2022-01-01", periods=30, freq="MS")
    lift = pd.DataFrame(values, index=index, columns=index)
    table, curves = study._method_breaks("lead_lag", lift, [10] * 30, alpha=0.05)
    main, other = table.iloc[0], table.iloc[1]
    assert (main["half_width"], bool(main["main"]), bool(main["firm"])) == (6, True, firm)
    assert (other["half_width"], bool(other["main"])) == (4, False)
    assert pd.isna(other["firm"])
    assert main["break"] == "2023-01-01"
    expected = study.change_contrast(values, 6)[12 - 6]
    assert main["contrast"] == pytest.approx(expected)
    row = curves[(curves["half_width"] == 6) & (curves["break"] == "2023-01-01")].iloc[0]
    assert (row["contrast"], row["p_value"]) == (main["contrast"], main["p_value"])


def test_p_values_take_the_worst_scenario() -> None:
    """(1 + #max >= observado) / (1 + n), el mayor entre escenarios; los empates cuentan."""
    maxima = {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([5.0, 6.0, 7.0])}
    observed = np.array([2.5, 6.0, 7.0, 8.0, 0.0])
    assert study._p_values(observed, maxima).tolist() == [1.0, 0.75, 0.5, 0.25, 1.0]


@pytest.mark.parametrize(("n", "alpha"), [(19, 0.05), (39, 0.05), (99, 0.05), (50, 0.2)])
def test_threshold_agrees_with_p_value(n: int, alpha: float) -> None:
    """Superar el umbral equivale a p <= alpha, tambien con empates."""
    rng = np.random.default_rng(n)
    maxima = {k: rng.integers(0, 30, n).astype(float) for k in "ab"}
    grid = np.arange(-1, 32, 0.5)
    threshold = study._threshold(maxima, alpha)
    np.testing.assert_array_equal(grid > threshold, study._p_values(grid, maxima) <= alpha + 1e-12)


def test_threshold_infinite_raises() -> None:
    """Umbral infinito."""
    with pytest.raises(ValueError, match="umbral infinito: 18 series"):
        study._threshold({"a": np.arange(18.0)}, 0.05)


COUNTS = [20, 24, 18, 22] * 4


def test_null_maxima_is_the_maximum_of_each_whole_series() -> None:
    """Un valor por serie y escenario sin ruptura, con la semilla [seed, escenario, serie]."""
    maxima = study.null_maxima(COUNTS, 3, n_series=4, n_symbols=10)
    assert list(maxima) == list(study.NULL_SCENARIOS)
    for number, (name, options) in enumerate(study.NULL_SCENARIOS.items()):
        expected = []
        for series in range(4):
            rng = np.random.default_rng([94, number, series])
            seen = study._synthetic_series(rng, np.array(COUNTS), n_pairs=90, **options)
            edges = seen.sum(axis=1)
            lift = seen @ seen.T * 90 / np.outer(edges, edges)
            expected.append(study.change_contrast(lift, 3).max())
        np.testing.assert_allclose(maxima[name], expected)


def test_null_maxima_seed_and_jobs() -> None:
    """Determinista, igual con 1 y 2 procesos, distinto con otra semilla y entre series."""
    kwargs = {"n_series": 3, "n_symbols": 10}
    one = study.null_maxima(COUNTS, 3, **kwargs)
    again = study.null_maxima(COUNTS, 3, **kwargs)
    two = study.null_maxima(COUNTS, 3, jobs=2, **kwargs)
    other = study.null_maxima(COUNTS, 3, seed=95, **kwargs)
    assert list(one) == list(two)
    for name in one:
        np.testing.assert_array_equal(one[name], again[name])
        np.testing.assert_array_equal(one[name], two[name])
        assert not np.array_equal(one[name], other[name])
        assert len(set(one[name])) == 3


def test_synthetic_lift_matches_lift_matrix() -> None:
    """El nulo y los datos reales miden lo mismo."""
    seen = study._synthetic_series(
        np.random.default_rng(1), np.array(COUNTS[:8]), n_pairs=90, drift=0.1
    )
    pairs = [(i, j) for i in range(10) for j in range(10) if i != j]
    graphs = []
    for row, end in zip(seen, MONTHLY, strict=False):
        lag = np.zeros((10, 10), dtype=np.int64)
        for k in np.flatnonzero(row):
            lag[pairs[k]] = 1
        stop = pd.Timestamp(end, tz="UTC")
        graphs.append(
            FoldGraph(
                COINS[:10],
                0.3 * lag,
                0.3 * lag,
                lag,
                stop,
                stop - pd.DateOffset(months=1),
                stop,
                gw.CAUSAL_FACTOR,
                "lead_lag",
                "1m",
                {"window_months": 1},
            )
        )
    edges = seen.sum(axis=1)
    assert edges.tolist() == COUNTS[:8]
    lift = seen @ seen.T * 90 / np.outer(edges, edges)
    np.fill_diagonal(lift, 0)
    np.testing.assert_allclose(study.lift_matrix(graphs).to_numpy(), lift, rtol=1e-6)


@pytest.mark.parametrize(
    ("options", "low", "high"),
    [
        ({"drift": 0.0}, 120, 120),
        ({"drift": 0.0, "break_share": 0.5}, 60, 60),
        ({"drift": 1.0, "core": 0.4}, 48, 48),
    ],
)
def test_synthetic_series_generator(options: dict, low: int, high: int) -> None:
    """Con `observe` 1 se ve la verdad entera (120) en las tres ventanas centrales."""
    counts = np.array([100] * 4 + [120] * 3 + [100] * 4)
    seen = study._synthetic_series(
        np.random.default_rng(2), counts, n_pairs=1560, observe=1.0, **options
    )
    assert seen.sum(axis=1).tolist() == counts.tolist()
    # Ventana 5 = len // 2: ahi cambia de golpe.
    assert low <= int((seen[4] * seen[5]).sum()) <= high
    if "break_share" in options:
        assert int((seen[5] * seen[6]).sum()) == 120


def test_synthetic_series_observes_only_part_of_the_truth() -> None:
    """Con verdad fija, dos ventanas comparten en torno a 0.6 * 0.6 de la verdad, no todo."""
    seen = study._synthetic_series(
        np.random.default_rng(3), np.full(6, 100), n_pairs=1560, drift=0.0
    )
    assert 25 < int((seen[0] * seen[1]).sum()) < 70


def test_calibration_uses_other_seeds_than_the_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Umbral con 94, evaluacion con 95."""
    calls = []
    real = study._scenario_contrasts

    def spy(
        counts: np.ndarray, half_width: int, number: int, n_series: int, seed: int, n_symbols: int
    ) -> np.ndarray:
        calls.append((half_width, number, seed))
        return real(counts, half_width, number, n_series, seed, n_symbols)

    monkeypatch.setattr(study, "_scenario_contrasts", spy)
    table = study.calibrate_breaks({"lead_lag": COUNTS[:16] * 2}, n_series=19, n_symbols=10)
    for width in (6, 4):
        assert [n for w, n, s in calls if w == width and s == 94] == list(range(5))
        assert [n for w, n, s in calls if w == width and s == 95] == list(range(9))
    assert len(calls) == 28
    assert len(table) == 18
    assert table["half_width"].unique().tolist() == [6, 4]
    assert table.loc[table["main"], "half_width"].unique().tolist() == [6]
    assert table.loc[~table["has_break"], "pct_near_break"].isna().all()
    assert table.loc[table["has_break"], "pct_near_break"].notna().all()


def test_calibration_percentages_by_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    """16 ventanas: ruptura en la 8; cuentan los cortes a 2 ventanas o menos, no a 3."""

    def curves(counts: list, half_width: int, scenarios: list, **kwargs: int) -> dict:
        rows = np.zeros((4, len(counts) - 2 * half_width + 1))
        rows[0, 8 - half_width] = 9
        rows[1, 10 - half_width] = 9
        rows[2, 11 - half_width] = 9
        return {name: rows for name in scenarios}

    monkeypatch.setattr(study, "null_maxima", lambda *a, **k: {"x": np.arange(19.0) / 100})
    monkeypatch.setattr(study, "_contrasts", curves)
    table = study.calibrate_breaks({"pcmci": [10] * 16}, n_series=19)
    assert table["pct_any_break"].tolist() == [75.0] * 18
    assert table.loc[table["has_break"], "pct_near_break"].tolist() == [50.0] * 8
    assert table["mean_breaks"].tolist() == [0.75] * 18
    assert table["threshold"].tolist() == pytest.approx([0.18] * 18)
    assert table["scenario"].tolist()[:9] == [*study.NULL_SCENARIOS, *study.BREAK_SCENARIOS]


def test_calibration_strong_break_is_found_in_the_middle() -> None:
    """Ruptura del 80 % localizada."""
    table = study.calibrate_breaks({"lead_lag": [150] * 30}, n_series=19)
    strong = table[(table["scenario"] == "break_80") & table["main"]]
    assert strong["pct_near_break"].iloc[0] >= 80


def test_calibration_infinite_threshold() -> None:
    """Pocas series."""
    with pytest.raises(ValueError, match="umbral infinito"):
        study.calibrate_breaks({"lead_lag": [20] * 24}, n_series=10, n_symbols=10)


def _calibration(main: bool, has_break: bool, pct: float) -> pd.DataFrame:
    return pd.DataFrame([{"main": main, "has_break": has_break, "pct_any_break": pct}])


@pytest.mark.parametrize(
    ("row", "passes"),
    [
        ((True, False, 10.0), True),
        ((True, False, 10.1), False),
        ((False, False, 90.0), True),
        ((True, True, 90.0), True),
    ],
)
def test_calibration_passes(row: tuple, passes: bool) -> None:
    """Limite del 10 % solo en la anchura principal sin ruptura."""
    assert study.calibration_passes(_calibration(*row)) is passes


@pytest.mark.parametrize(("pct", "code"), [(10.0, 0), (21.5, 1)])
def test_regimes_cli_calibrate_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pct: float, code: int
) -> None:
    """Sale con 1 si las falsas pasan del 10 %, con la tabla escrita."""
    seen = {}

    def fake(counts: dict, **kwargs: int) -> pd.DataFrame:
        seen.update(kwargs, counts=counts)
        return _calibration(True, False, pct)

    monkeypatch.setattr(eval_cli, "calibrate_breaks", fake)
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    argv = ["stability-regimes", "--calibrate", "--methods", "lead_lag", "--series", "19"]
    assert eval_cli.main([*argv, "--jobs", "2", "--out-dir", str(tmp_path / "o")]) == code
    assert [p.name for p in (tmp_path / "o").iterdir()] == ["stability_breaks_calibration.csv"]
    assert (seen["n_series"], seen["jobs"]) == (19, 2)
    assert list(seen["counts"]) == ["lead_lag"] and len(seen["counts"]["lead_lag"]) == 26


@pytest.mark.usefixtures("fast_null")
def test_regimes_cli_ok(tmp_path: Path) -> None:
    """Codigo 0 y tres tablas."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    argv = ["stability-regimes", "--methods", "lead_lag", "--series", "19"]
    assert eval_cli.main([*argv, "--out-dir", str(tmp_path / "o")]) == 0
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == sorted(
        f"stability_{n}_1m.csv" for n in REGIME_FILES
    )


@pytest.mark.parametrize("extra", [[], ["--calibrate"]])
def test_regimes_cli_returns_1_without_graphs(
    tmp_path: Path, study_logs: pytest.LogCaptureFixture, extra: list[str]
) -> None:
    """Sin grafos."""
    out = tmp_path / "o"
    assert eval_cli.main(["stability-regimes", "--out-dir", str(out), *extra]) == 1
    assert "graph-windows --window-months 1" in study_logs.text
    assert not out.exists()


@pytest.mark.usefixtures("fast_null")
@pytest.mark.parametrize("problem", ["short", "output"])
def test_regimes_cli_returns_1(tmp_path: Path, problem: str) -> None:
    """Serie mas corta que 4 semianchuras, o salida imposible."""
    _save_regimes("lead_lag", MONTHLY[: 20 if problem == "short" else 26], cut=10)
    out = tmp_path / "o"
    if problem == "output":
        out.write_text("x")
    argv = ["stability-regimes", "--methods", "lead_lag", "--series", "19"]
    assert eval_cli.main([*argv, "--out-dir", str(out)]) == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["--series", "18"],
        ["--series", "0"],
        ["--series", "x"],
        ["--jobs", "0"],
        ["--methods", "otro"],
        ["--methods"],
        ["--metric", "cosine"],
        ["--permutations", "10"],
    ],
)
def test_regimes_cli_returns_2(tmp_path: Path, extra: list[str]) -> None:
    """Argumentos invalidos."""
    out = tmp_path / "o"
    assert eval_cli.main(["stability-regimes", "--out-dir", str(out), *extra]) == 2
    assert not out.exists()


# --- rupturas plantadas (--power) ---


def _save_windows(edge_sets: list[np.ndarray]) -> None:
    """Grafos mensuales de `lead_lag` con las aristas dadas (indices sobre los 132 pares)."""
    pairs = [(i, j) for i in range(12) for j in range(12) if i != j]
    for chosen, end in zip(edge_sets, MONTHLY, strict=False):
        lag = np.zeros((12, 12), dtype=np.int64)
        for k in chosen:
            lag[pairs[k]] = 1
        stop = pd.Timestamp(end, tz="UTC")
        graph = FoldGraph(
            COINS,
            0.3 * lag,
            0.3 * lag,
            lag,
            stop,
            stop - pd.DateOffset(months=1),
            stop,
            gw.CAUSAL_FACTOR,
            "lead_lag",
            "1m",
            {"window_months": 1},
        )
        save_fold_graph(graph, cache_dir=gw.windows_dir(1))


@pytest.mark.parametrize(("noisy", "low", "high"), [(False, 90, 100), (True, 0, 15)])
def test_power_positive_and_negative_control(noisy: bool, low: int, high: int) -> None:
    """Serie limpia con todas las monedas rotadas: se ve. Aristas al azar: apenas."""
    rng = np.random.default_rng(94)
    truth = rng.choice(132, 40, replace=False)
    _save_windows(
        [
            rng.choice(132, 36, replace=False)
            if noisy
            else np.union1d(rng.choice(truth, 32, replace=False), rng.choice(132, 4))
            for _ in range(28)
        ]
    )
    table = study.planted_power(["lead_lag"], shares=(1.0,), n_plants=40, n_series=19)
    row = table.iloc[0]
    assert low <= row["pct_detected"] <= high
    assert row["n_failed"] == 0
    assert row["share_edges"] == 1
    assert list(table.columns) == study.POWER_COLUMNS
    assert (row["method"], row["window_months"], row["half_width"]) == ("lead_lag", 1, 6)
    assert (row["share_symbols"], row["n_plants"]) == (1.0, 40)


def test_power_threshold_is_the_one_of_the_study(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mismo umbral que `study_regimes`, solo en la anchura principal."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    used = {}
    real = study.find_breaks

    def spy(contrast: np.ndarray, half_width: int, threshold: float) -> list[int]:
        # El primero es el estudio principal; el segundo, la repeticion.
        used.setdefault(half_width, threshold)
        return real(contrast, half_width, threshold)

    monkeypatch.setattr(study, "find_breaks", spy)
    study.study_regimes(["lead_lag"], n_series=19)
    studied = used[6]
    used.clear()
    table = study.planted_power(["lead_lag"], shares=(0.5,), n_plants=2, n_series=19)
    assert table["threshold"].iloc[0] == studied == used[6]
    assert list(used) == [6]


def _spy_plants(monkeypatch: pytest.MonkeyPatch) -> list:
    """Apunta tensores, corte y monedas de cada ruptura plantada."""
    calls = []
    real = study.plant_break

    def spy(
        seen: np.ndarray, edge: np.ndarray, cut: int, coins: np.ndarray, *, rng: object
    ) -> tuple:
        calls.append((seen, edge, cut, coins))
        return real(seen, edge, cut, coins, rng=rng)

    monkeypatch.setattr(study, "plant_break", spy)
    return calls


@pytest.mark.usefixtures("fast_null")
def test_power_cuts_coins_and_share_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    """Corte posible, monedas observables a los dos lados y aristas tocadas en el tramo mirado."""
    pairs = [(i, j) for i in range(12) for j in range(12) if i != j]
    rng = np.random.default_rng(5)
    # La moneda 0 desaparece en la ventana 13 y la 11 aparece en ella.
    _save_windows(
        [
            rng.choice(
                [k for k, p in enumerate(pairs) if (11 if w < 13 else 0) not in p],
                30,
                replace=False,
            )
            for w in range(26)
        ]
    )
    for window, path in enumerate(sorted(Path(gw.windows_dir(1)).rglob("fold-*.npz"))):
        graph = gw.load_fold_graph(path)
        graph.params["dropped"] = [COINS[11 if window < 13 else 0]]
        save_fold_graph(graph, cache_dir=gw.windows_dir(1))
    calls = _spy_plants(monkeypatch)
    table = study.planted_power(["lead_lag"], shares=(0.25, 0.01), n_plants=60, n_series=19)
    assert len(calls) == 120
    cuts = [cut for _, _, cut, _ in calls]
    # 26 ventanas y semianchura 6: salen todos los cortes de 6 a 20.
    assert set(cuts) == set(range(6, 21))
    expected = []
    for number, (seen, edge, cut, coins) in enumerate(calls):
        both = np.flatnonzero(seen[cut - 6 : cut].any(axis=0) & seen[cut : cut + 6].any(axis=0))
        assert set(coins) <= set(both)
        size = max(2, round((0.25 if number < 60 else 0.01) * len(both)))
        assert len(set(coins)) == len(coins) == size
        touched = [(i, j) for _, i, j in zip(*np.nonzero(edge[cut : cut + 6]), strict=True)]
        expected.append(np.mean([i in coins or j in coins for i, j in touched]))
    assert table["share_edges"].tolist() == pytest.approx(
        [np.mean(expected[:60]), np.mean(expected[60:])]
    )


@pytest.mark.usefixtures("fast_null")
@pytest.mark.parametrize(("offset", "pct"), [(0, 100), (2, 100), (-2, 100), (3, 0), (-3, 0)])
def test_power_detects_within_two_windows(
    monkeypatch: pytest.MonkeyPatch, offset: int, pct: int
) -> None:
    """El contraste mediano es el del corte plantado, no el del maximo."""
    _save_regimes("lead_lag", MONTHLY[:30], cut=15)
    calls = _spy_plants(monkeypatch)

    def fake(lift: np.ndarray, half_width: int) -> np.ndarray:
        values = np.zeros(len(lift) - 2 * half_width + 1)
        cut = calls[-1][2]
        values[cut - half_width] = 1
        values[min(max(cut - half_width + offset, 0), len(values) - 1)] = 9
        return values

    monkeypatch.setattr(study, "change_contrast", fake)
    # Cortes lejos de los extremos: el pico desplazado cabe siempre.
    table = study.planted_power(["lead_lag"], shares=(0.5,), n_plants=30, n_series=19)
    inside = [abs(min(max(c + offset, 6), 24) - c) <= 2 for _, _, c, _ in calls]
    assert table["pct_detected"].iloc[0] == pytest.approx(100 * np.mean(inside))
    if abs(offset) <= 2:
        assert table["pct_detected"].iloc[0] == pct
    else:
        assert table["pct_detected"].iloc[0] < 40
    assert table["median_contrast"].iloc[0] == (9 if offset == 0 else 1)


@pytest.mark.usefixtures("fast_null")
@pytest.mark.parametrize("problem", ["identical", "empty"])
def test_power_failed_plants(problem: str) -> None:
    """MAD 0 o par sin aristas: no detectada y contada en `n_failed`."""
    rng = np.random.default_rng(1)
    if problem == "identical":
        # Grafo completo siempre: todas las coincidencias valen 1.
        sets = [np.arange(132)] * 26
    else:
        sets = [rng.choice(132, 30, replace=False)] * 26
        sets[12] = np.array([], dtype=int)
    _save_windows(sets)
    row = study.planted_power(["lead_lag"], shares=(1.0,), n_plants=7, n_series=19).iloc[0]
    assert (row["n_failed"], row["pct_detected"]) == (7, 0)
    assert np.isnan(row["median_contrast"])


@pytest.mark.usefixtures("fast_null")
def test_power_failed_plants_stay_in_the_denominator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Las fallidas cuentan como no detectadas."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    calls = _spy_plants(monkeypatch)

    def fake(lift: np.ndarray, half_width: int) -> np.ndarray:
        if len(calls) % 4 == 0:
            raise ValueError("MAD 0")
        values = np.zeros(len(lift) - 2 * half_width + 1)
        values[calls[-1][2] - half_width] = 9
        return values

    monkeypatch.setattr(study, "change_contrast", fake)
    row = study.planted_power(["lead_lag"], shares=(0.5,), n_plants=8, n_series=19).iloc[0]
    assert (row["n_failed"], row["pct_detected"], row["median_contrast"]) == (2, 75, 9)


@pytest.mark.usefixtures("fast_null")
def test_power_deterministic_and_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Misma semilla, mismas rupturas; otra, distintas."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    _save_regimes("pcmci", QUARTERLY, cut=10)
    calls = _spy_plants(monkeypatch)

    def run(**kwargs: int) -> tuple[pd.DataFrame, list]:
        calls.clear()
        table = study.planted_power(shares=(0.5, 1.0), n_plants=8, n_series=19, **kwargs)
        return table, [(cut, coins.tolist()) for _, _, cut, coins in calls]

    first, plants = run()
    again, same = run()
    _, other = run(seed=95)
    pd.testing.assert_frame_equal(first, again)
    assert plants == same != other
    assert first["method"].tolist() == ["pcmci", "pcmci", "lead_lag", "lead_lag"]
    assert first["half_width"].tolist() == [4, 4, 6, 6]
    # Cada tamano sortea sus propios cortes.
    assert [c for c, _ in plants[:8]] != [c for c, _ in plants[8:16]]


def test_power_passes_jobs_and_seed_to_the_null(monkeypatch: pytest.MonkeyPatch) -> None:
    """El umbral recibe series, semilla y procesos."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    seen = {}

    def fake(counts: list, half_width: int, **kwargs: int) -> dict:
        seen.update(kwargs, half_width=half_width, windows=len(counts))
        return {"x": np.full(19, 3.0)}

    monkeypatch.setattr(study, "null_maxima", fake)
    study.planted_power(["lead_lag"], shares=(0.5,), n_plants=1, n_series=23, seed=7, jobs=2)
    assert seen == {"n_series": 23, "seed": 7, "jobs": 2, "half_width": 6, "windows": 26}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"methods": "lead_lag"}, "lista no vacia"),
        ({"methods": []}, "lista no vacia"),
        ({"n_plants": 0}, "n_plants"),
        ({"shares": ()}, "shares"),
        ({"shares": (0.0,)}, "shares"),
        ({"shares": (0.5, 1.5)}, "shares"),
    ],
)
def test_power_rejects(kwargs: dict, message: str) -> None:
    """Argumentos fuera de rango."""
    with pytest.raises(ValueError, match=message):
        study.planted_power(**kwargs)


@pytest.mark.usefixtures("fast_null")
def test_power_cli_ok(tmp_path: Path) -> None:
    """Codigo 0 y solo la tabla de rupturas plantadas."""
    _save_regimes("lead_lag", MONTHLY[:26], cut=13)
    argv = ["stability-regimes", "--power", "--plants", "3", "--methods", "lead_lag"]
    assert eval_cli.main([*argv, "--series", "19", "--out-dir", str(tmp_path / "o")]) == 0
    assert [p.name for p in (tmp_path / "o").iterdir()] == ["stability_breaks_power.csv"]
    table = pd.read_csv(tmp_path / "o" / "stability_breaks_power.csv")
    assert list(table.columns) == study.POWER_COLUMNS
    assert table["share_symbols"].tolist() == list(study.POWER_SHARES)
    assert set(table["n_plants"]) == {3}


@pytest.mark.parametrize(("extra", "plants"), [([], 200), (["--plants", "7"], 7)])
def test_power_cli_passes_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra: list[str], plants: int
) -> None:
    """Metodos, rupturas, series y procesos llegan al estudio."""
    seen = {}

    def fake(methods: list, **kwargs: int) -> pd.DataFrame:
        seen.update(kwargs, methods=methods)
        return pd.DataFrame(columns=study.POWER_COLUMNS)

    monkeypatch.setattr(eval_cli, "planted_power", fake)
    argv = ["stability-regimes", "--power", "--series", "23", "--jobs", "2", *extra]
    assert eval_cli.main([*argv, "--out-dir", str(tmp_path)]) == 0
    assert seen == {"methods": ["pcmci", "lead_lag"], "n_plants": plants, "n_series": 23, "jobs": 2}


def test_power_cli_returns_1_without_graphs(tmp_path: Path) -> None:
    """Sin grafos no hay tabla."""
    out = tmp_path / "o"
    assert eval_cli.main(["stability-regimes", "--power", "--out-dir", str(out)]) == 1
    assert not out.exists()


@pytest.mark.parametrize(
    "extra",
    [["--calibrate"], ["--plants", "0"], ["--plants", "x"], ["--plants"], ["--series", "18"]],
)
def test_power_cli_returns_2(tmp_path: Path, extra: list[str]) -> None:
    """Incluye el choque entre `--power` y `--calibrate`."""
    out = tmp_path / "o"
    assert eval_cli.main(["stability-regimes", "--power", "--out-dir", str(out), *extra]) == 2
    assert not out.exists()
