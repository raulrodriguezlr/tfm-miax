"""Tests del visor 3D del grafo (MIAX-232): datos, render de la plantilla y CLI."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import miax.viz.__main__ as cli
import miax.viz.graph3d as g3d
from miax.utils.config import REPO_ROOT
from miax.viz.graph3d import DATA_MARKER, VISOR_TEMPLATE, graph3d_data, render_graph3d


def _edges() -> pd.DataFrame:
    """Dos aristas: AAAUSDT -> BBBUSDT (+, lag 1) y AAAUSDT -> CCCUSDT (-, lag 3)."""
    return pd.DataFrame(
        {
            "source": ["AAAUSDT", "AAAUSDT"],
            "target": ["BBBUSDT", "CCCUSDT"],
            "lag": [1, 3],
            "corr": [0.05, -0.02],
            "weight": [0.05, 0.02],
        }
    )


SYMBOLS = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]


def test_nodes_include_isolated_and_strip_suffix() -> None:
    """Todas las monedas son nodos, tambien la aislada, y el id no lleva USDT."""
    data = graph3d_data(_edges(), SYMBOLS, {"AAAUSDT": "l1"}, label="2025T1")
    nodes = {n["id"]: n for n in data["nodes"]}  # type: ignore[attr-defined]
    assert set(nodes) == {"AAA", "BBB", "CCC", "DDD"}
    assert nodes["DDD"]["out"] == 0 and nodes["DDD"]["inn"] == 0
    assert nodes["AAA"]["cat"] == "l1"
    assert nodes["BBB"]["cat"] == "otra"
    assert data["fold"] == "2025T1"


def test_out_in_sums_sign_and_lag() -> None:
    """out/inn suman el peso, y sign y lag salen de la arista."""
    data = graph3d_data(_edges(), SYMBOLS, {}, label="x")
    nodes = {n["id"]: n for n in data["nodes"]}  # type: ignore[attr-defined]
    assert nodes["AAA"]["out"] == pytest.approx(0.07)
    assert nodes["BBB"]["inn"] == pytest.approx(0.05)
    links = {(k["source"], k["target"]): k for k in data["links"]}  # type: ignore[attr-defined]
    assert links[("AAA", "BBB")]["sign"] == 1 and links[("AAA", "BBB")]["lag"] == 1
    assert links[("AAA", "CCC")]["sign"] == -1 and links[("AAA", "CCC")]["lag"] == 3
    assert links[("AAA", "CCC")]["w"] == pytest.approx(0.02)


def test_empty_edges_give_nodes_without_links() -> None:
    """Sin aristas hay nodos con out/inn 0 y ningun enlace."""
    data = graph3d_data(_edges().iloc[0:0], SYMBOLS, {}, label="x")
    assert data["links"] == [] and len(data["nodes"]) == 4  # type: ignore[arg-type]


def test_unknown_category_falls_back_to_otra() -> None:
    """Una categoria que la leyenda no conoce se pinta como `otra`."""
    data = graph3d_data(_edges(), SYMBOLS, {"AAAUSDT": "rara"}, label="x")
    assert data["nodes"][0]["cat"] == "otra"  # type: ignore[index]


def test_input_errors() -> None:
    """Faltan columnas, simbolo desconocido o simbolos repetidos: ValueError."""
    with pytest.raises(ValueError, match="faltan columnas"):
        graph3d_data(_edges().drop(columns=["lag"]), SYMBOLS, {}, label="x")
    with pytest.raises(ValueError, match="no estan"):
        graph3d_data(_edges(), ["AAAUSDT", "BBBUSDT"], {}, label="x")
    with pytest.raises(ValueError, match="repetidos"):
        graph3d_data(_edges(), SYMBOLS + ["AAAUSDT"], {}, label="x")


def test_render_replaces_marker_and_escapes_script_close(tmp_path: Path) -> None:
    """El JSON sustituye el marcador y un `</script>` en un texto no cierra la etiqueta."""
    template = f"<script>const DATA = {DATA_MARKER};</script>"
    data = {"fold": "</script><b>", "nodes": [], "links": []}
    path = render_graph3d(data, template, tmp_path / "sub" / "out.html")
    html = path.read_text(encoding="utf-8")
    assert DATA_MARKER not in html
    assert html.count("</script>") == 1
    payload = html.removeprefix("<script>const DATA = ").removesuffix(";</script>")
    assert json.loads(payload)["fold"] == "</script><b>"


def test_render_fails_without_or_with_repeated_marker(tmp_path: Path) -> None:
    """La plantilla sin marcador, o con el marcador repetido, da ValueError."""
    with pytest.raises(ValueError, match="exactamente una vez"):
        render_graph3d({}, "<html></html>", tmp_path / "a.html")
    with pytest.raises(ValueError, match="exactamente una vez"):
        render_graph3d({}, DATA_MARKER + DATA_MARKER, tmp_path / "b.html")


def test_repo_template_has_marker_once() -> None:
    """La plantilla versionada tiene el marcador una sola vez."""
    text = (REPO_ROOT / VISOR_TEMPLATE).read_text(encoding="utf-8")
    assert text.count(DATA_MARKER) == 1


@pytest.mark.parametrize("test", ["2025-02-01", "no-es-fecha", "2025-01-02"])
def test_cli_invalid_test_exits_2(test: str) -> None:
    """Un `--test` que no es inicio de trimestre da 2 sin tocar la cache."""
    assert cli.main(["graph-3d", "--test", test]) == 2


def test_known_category_kept_and_missing_is_otra() -> None:
    """Categoria conocida se conserva y la ausente da `otra`."""
    data = graph3d_data(_edges(), SYMBOLS, {"BBBUSDT": "defi"}, label="x")
    nodes = {n["id"]: n for n in data["nodes"]}  # type: ignore[attr-defined]
    assert nodes["BBB"]["cat"] == "defi" and nodes["CCC"]["cat"] == "otra"


def test_render_writes_utf8_and_creates_folder(tmp_path: Path) -> None:
    """Los acentos se escriben tal cual en UTF-8 y se crea la carpeta de salida."""
    out = tmp_path / "a" / "b" / "x.html"
    render_graph3d({"fold": "trímestre ñ"}, f"<p>{DATA_MARKER}</p>", out)
    assert "trímestre ñ" in out.read_bytes().decode("utf-8")


def test_repo_template_pins_versions_and_logo() -> None:
    """La plantilla fija versiones, apunta el logo y no tiene trimestres fijos."""
    text = (REPO_ROOT / VISOR_TEMPLATE).read_text(encoding="utf-8")
    assert "../img/bme.png" in text
    assert "three@0.187.0" in text and "3d-force-graph@1.80.3" in text
    assert "2025T1" not in text
    assert not re.search(r"\b20\d\dT[1-4]\b", text)


def _fake_build(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Parchea load_fold, fold_edges y prune_edges; devuelve lo que recibe la poda."""
    seen: dict[str, object] = {}
    fold = SimpleNamespace(
        kept=["AAAUSDT", "BBBUSDT", "ZZZUSDT"],
        test_start=pd.Timestamp("2025-04-01", tz="UTC"),
    )
    monkeypatch.setattr(g3d, "load_fold", lambda *a, **k: fold)
    monkeypatch.setattr(g3d, "fold_edges", lambda f, m: _edges().iloc[:1].assign(target="BBBUSDT"))

    def spy_prune(edges: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
        seen["prune"] = kwargs
        return edges

    monkeypatch.setattr(g3d, "prune_edges", spy_prune)
    return seen


def _universe() -> pd.DataFrame:
    """Universo de dos trimestres con fechas UTC, como `load_universe`."""
    starts = pd.to_datetime(["2025-01-01"] * 2 + ["2025-04-01"] * 2, utc=True)
    return pd.DataFrame(
        {
            "period_start": starts,
            "symbol": ["AAAUSDT", "BBBUSDT", "AAAUSDT", "BBBUSDT"],
            "category": ["meme", "meme", "l1", "defi"],
        }
    )


def _extract_nodes(html: str) -> dict[str, dict[str, object]]:
    match = re.search(r"const DATA = (\{.*?\});\n", html, re.DOTALL)
    assert match
    return {n["id"]: n for n in json.loads(match.group(1))["nodes"]}


def test_build_nodes_categories_prune_defaults_and_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nodos = kept (con aislada), categorias del trimestre de test, poda D-58, nombre."""
    seen = _fake_build(monkeypatch)
    path = g3d.build_graph3d(
        pd.Timestamp("2025-04-01", tz="UTC"), universe=_universe(), out_dir=tmp_path / "o"
    )
    assert path == tmp_path / "o" / "grafo-3d-2025T2.html"
    assert seen["prune"] == {
        "min_abs_corr": g3d.DEFAULT_MIN_ABS_CORR,
        "max_in_degree": g3d.DEFAULT_MAX_IN_DEGREE,
    }
    html = path.read_text(encoding="utf-8")
    assert DATA_MARKER not in html
    nodes = _extract_nodes(html)
    assert set(nodes) == {"AAA", "BBB", "ZZZ"}
    assert nodes["AAA"]["cat"] == "l1" and nodes["BBB"]["cat"] == "defi"
    assert nodes["ZZZ"]["cat"] == "otra" and nodes["ZZZ"]["out"] == 0


def test_build_passes_custom_prune_params(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Los parametros de poda pasados llegan a prune_edges."""
    seen = _fake_build(monkeypatch)
    g3d.build_graph3d(
        pd.Timestamp("2025-04-01", tz="UTC"),
        universe=_universe(),
        out_dir=tmp_path,
        min_abs_corr=0.2,
        max_in_degree=None,
    )
    assert seen["prune"] == {"min_abs_corr": 0.2, "max_in_degree": None}


def test_build_loads_universe_when_not_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sin universo explicito se llama a load_universe."""
    _fake_build(monkeypatch)
    called: list[int] = []
    monkeypatch.setattr(g3d, "load_universe", lambda: called.append(1) or _universe())
    g3d.build_graph3d(pd.Timestamp("2025-04-01", tz="UTC"), out_dir=tmp_path)
    assert called == [1]


def test_build_invalid_quarter_raises_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un inicio no valido falla antes de tocar la cache."""
    monkeypatch.setattr(g3d, "load_fold", lambda *a, **k: pytest.fail("no debe cargar"))
    with pytest.raises(ValueError):
        g3d.build_graph3d(pd.Timestamp("2025-02-01", tz="UTC"), universe=_universe())


def test_cli_job_failure_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un ValueError del trabajo da 1."""

    def boom(*a: object, **k: object) -> Path:
        raise ValueError("fallo")

    monkeypatch.setattr(cli, "build_graph3d", boom)
    assert cli.main(["graph-3d", "--test", "2025-04-01"]) == 1


def test_cli_success_exits_0(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Con el trabajo mockeado da 0 y pasa los argumentos."""
    calls: dict[str, object] = {}

    def ok(start: pd.Timestamp, **k: object) -> Path:
        calls.update(start=start, **k)
        return tmp_path / "x.html"

    monkeypatch.setattr(cli, "build_graph3d", ok)
    assert cli.main(["graph-3d", "--test", "2025-04-01", "--out-dir", "zz", "--rebuild"]) == 0
    assert calls["start"] == pd.Timestamp("2025-04-01", tz="UTC")
    assert calls["out_dir"] == "zz" and calls["rebuild"] is True


def test_gitignore_output_ignored_template_not() -> None:
    """`visualizacion/salida` esta ignorado y la plantilla no."""
    if shutil.which("git") is None:
        pytest.skip("git no disponible")

    def ignored(path: str) -> int:
        return subprocess.run(
            ["git", "check-ignore", "-q", path], cwd=REPO_ROOT, capture_output=True, check=False
        ).returncode

    assert ignored("visualizacion/salida/x.html") == 0
    assert ignored("visualizacion/grafo-3d/plantilla.html") == 1
