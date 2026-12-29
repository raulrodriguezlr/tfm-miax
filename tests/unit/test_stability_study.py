"""Estudio y CLI de `stability-similarity` (MIAX-092): grafos sinteticos en `tmp_path`."""

from __future__ import annotations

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
