"""Metrica agregada de estabilidad (MIAX-097): datos sinteticos, sin red ni cache real."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as eval_cli
import miax.eval.graph_windows as gw
import miax.eval.stability_metric as sm
import miax.graph.fold_graph as fg
from miax.eval.beta_study import FoldData
from miax.graph.contract import FoldGraph, build_fold_graph, save_fold_graph
from miax.utils.config import ConfigError
from miax.utils.folds import WALK_FORWARD_TESTS

SEED = 97
N_COINS = 20
COINS = [f"C{i:02d}" for i in range(N_COINS)]
METHODS = ["pcmci", "lead_lag"]
INTERVALS = {"pcmci": "5m", "lead_lag": "1m"}
WEEK = pd.Timedelta(days=7)
N_SPLITS = 3
# Cuantiles 0,975 de la t de Student, de tabla.
T_2 = 4.302652729911275
T_8 = 2.306004135204166


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


ENDS = [_ts(text) for text in sm.SPAN_ENDS]

UNIVERSE = pd.DataFrame(
    [
        {
            "period_start": quarter,
            "period_end": quarter + pd.DateOffset(months=3),
            "symbol": symbol,
            "first_candle": "2020-01-01",
        }
        for quarter in pd.date_range("2021-01-01", "2025-10-01", freq="QS", tz="UTC")
        for symbol in COINS
    ]
)


@pytest.fixture
def logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Los loggers de miax no propagan: se les cuelga el handler de caplog."""
    names = ("miax.eval.stability_metric", "miax.eval.__main__")
    for name in names:
        logging.getLogger(name).addHandler(caplog.handler)
    caplog.set_level(logging.INFO)
    yield caplog
    for name in names:
        logging.getLogger(name).removeHandler(caplog.handler)


def _graph(
    linked: np.ndarray,
    *,
    method: str = "lead_lag",
    end: pd.Timestamp = ENDS[0],
    months: int = 6,
    coins: list[str] | None = None,
    **params: object,
) -> FoldGraph:
    """Grafo con las aristas de la matriz booleana `linked`."""
    names = COINS[: len(linked)] if coins is None else coins
    rows, cols = np.nonzero(linked)
    corr = np.full(len(rows), 0.3)
    edges = pd.DataFrame(
        {
            "source": [names[i] for i in rows],
            "target": [names[j] for j in cols],
            "lag": pd.array([1] * len(rows), dtype="Int64"),
            "weight": corr,
            "corr": corr,
            "sign": pd.array([1] * len(rows), dtype="Int64"),
        }
    )
    return build_fold_graph(
        edges,
        names,
        test_start=end,
        estimation_start=end - pd.DateOffset(months=months),
        estimation_end=end,
        factor="mean",
        method=method,
        interval=INTERVALS[method],
        params=dict(params),
    )


def _map(rng: np.random.Generator, density: float = 0.2) -> np.ndarray:
    return (rng.random((N_COINS, N_COINS)) < density) & ~np.eye(N_COINS, dtype=bool)


def _noisy(base: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Copia de `base` que pierde un 30 % de aristas y gana unas pocas al azar."""
    return (base & (rng.random(base.shape) < 0.7)) | _map(rng, 0.03)


def _interleaved_pairs(n_splits: int = 6, seed: int = SEED) -> list:
    """Por tramo, repartos ruidosos de un mismo mapa."""
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(9):
        base = _map(rng)
        result.append(
            [(_graph(_noisy(base, rng)), _graph(_noisy(base, rng))) for _ in range(n_splits)]
        )
    return result


def _ratio(**changes: float) -> dict[str, float]:
    return {"r_low": 0.1, "s_low": 0.6, "s_high": 0.9, "n_spans": 9, **changes}


# --- repartos de semanas y antifuga ---


def _assert_separated(blocks: list, consecutive: tuple, interleaved: list) -> None:
    """Mitades sin solape, con las mismas semanas y con el orden temporal pedido."""
    ordered = sorted(blocks)
    half = len(ordered) // 2
    first, second = consecutive
    assert not set(first) & set(second)
    assert first == ordered[:half] and second == ordered[half:]
    assert max(end for _, end in first) <= min(start for start, _ in second)
    seen = set()
    for a, b in interleaved:
        assert len(a) == len(b) == half
        assert not set(a) & set(b)
        assert sorted(a + b) == ordered
        assert all((ordered[k] in a) != (ordered[k + 1] in a) for k in range(0, 2 * half, 2))
        seen.add(frozenset({frozenset(a), frozenset(b)}))
    assert len(seen) == len(interleaved)


@pytest.mark.parametrize("end", ENDS)
def test_quarter_splits_separated(end: pd.Timestamp) -> None:
    """En cada tramo, 24 semanas en mitades de 12 sin solape, seguidas e intercaladas."""
    blocks = sm.span_blocks(end)
    consecutive, interleaved = sm.quarter_splits(blocks)
    assert len(blocks) == 24 and len(interleaved) == 6
    assert len(consecutive[0]) == len(consecutive[1]) == 12
    _assert_separated(blocks, consecutive, interleaved)


@pytest.mark.parametrize("where", ["consecutive", "interleaved"])
def test_separation_check_detects_overlap(where: str) -> None:
    """El comprobador de separacion falla si una semana esta en las dos mitades."""
    blocks = sm.span_blocks(ENDS[0])
    consecutive, interleaved = sm.quarter_splits(blocks)
    if where == "consecutive":
        consecutive = (consecutive[0], [consecutive[0][-1], *consecutive[1][1:]])
    else:
        a, b = interleaved[0]
        interleaved = [(a, [a[0], *b[1:]]), *interleaved[1:]]
    with pytest.raises(AssertionError):
        _assert_separated(blocks, consecutive, interleaved)


def test_spans_without_overlap_nor_2026() -> None:
    """9 tramos de 6 meses seguidos; ninguna semana pasa de 2026 ni sale de su tramo."""
    assert len(ENDS) == 9 and ENDS[0] == _ts("2022-01-01") and ENDS[-1] == _ts("2026-01-01")
    previous = None
    for end in ENDS:
        start = end - pd.DateOffset(months=6)
        assert previous is None or start == previous
        previous = end
        blocks = sm.span_blocks(end)
        assert blocks[0][0] == start and blocks[-1][1] <= end <= _ts("2026-01-01")
        assert all(b - a == WEEK for a, b in blocks)
        assert all(left[1] == right[0] for left, right in pairwise(blocks))


def test_quarter_splits_deterministic_and_order_free() -> None:
    """Misma semilla, mismo resultado, aunque las semanas lleguen desordenadas."""
    blocks = sm.span_blocks(ENDS[0])
    assert sm.quarter_splits(blocks) == sm.quarter_splits(blocks[::-1])
    assert sm.quarter_splits(blocks, seed=1)[1] != sm.quarter_splits(blocks)[1]
    assert sm.quarter_splits(blocks, n_splits=2)[1] == sm.quarter_splits(blocks)[1][:2]


@pytest.mark.parametrize("n", [0, 2, 3, 23])
def test_quarter_splits_rejects(n: int) -> None:
    """Sin semanas, con un numero impar o con menos de 4 da `ValueError`."""
    with pytest.raises(ValueError, match="semanas"):
        sm.quarter_splits(sm.span_blocks(ENDS[0])[:n])


@pytest.mark.parametrize(
    ("only", "names"),
    [
        (None, ["first", "second", "i00a", "i00b", "i01a", "i01b"]),
        ("consecutive", ["first", "second"]),
        ("interleaved", ["i00a", "i00b", "i01a", "i01b"]),
    ],
)
def test_build_quarter_graphs_wiring(
    monkeypatch: pytest.MonkeyPatch, only: str | None, names: list[str]
) -> None:
    """Se piden los repartos de cada tramo con 6 meses y solo semanas anteriores a su fin."""
    seen: dict = {}

    def build(group, windows, splits, **kwargs):  # noqa: ANN001, ANN003, ANN202
        seen.update(group=group, windows=windows, splits=splits)
        return pd.DataFrame()

    monkeypatch.setattr(sm, "build_split_graphs", build)
    sm.build_quarter_graphs(n_splits=2, only=only, universe=UNIVERSE)
    assert seen["group"] == "quarters" and seen["windows"] == dict.fromkeys(ENDS, 6)
    for end, named in seen["splits"].items():
        assert list(named) == names
        assert all(
            end - pd.DateOffset(months=6) <= a and b <= end for v in named.values() for a, b in v
        )


def test_build_quarter_graphs_rejects_only() -> None:
    """`only` desconocido falla antes de leer."""
    with pytest.raises(ValueError, match="only"):
        sm.build_quarter_graphs(only="otro", universe=UNIVERSE)


# --- A, R, S y sus intervalos ---


def test_t_intervals_by_hand() -> None:
    """A y R con t de Student entre tramos; R es la media de cada tramo."""
    a = np.array([0.1, 0.2, 0.3])
    r = np.array([[0.3, 0.5], [0.4, 0.6], [0.5, 0.7]])
    result = sm.stability_ratio(a, r)
    half = T_2 * 0.1 / np.sqrt(3)
    assert result["a"] == pytest.approx(0.2) and result["r"] == pytest.approx(0.5)
    assert result["s"] == pytest.approx(0.4)
    assert (result["a_low"], result["a_high"]) == pytest.approx((0.2 - half, 0.2 + half))
    assert (result["r_low"], result["r_high"]) == pytest.approx((0.5 - half, 0.5 + half))
    assert (result["n_spans"], result["n_splits"]) == (3, 2)


def test_fieller_endpoints_match_definition() -> None:
    """En los extremos, `|media(a - s*r)|` vale `t*sd/sqrt(n)`."""
    rng = np.random.default_rng(SEED)
    r = rng.normal(0.3, 0.05, size=(9, 6))
    a = 0.6 * r.mean(axis=1) + rng.normal(0, 0.04, size=9)
    result = sm.stability_ratio(a, r)
    assert result["s_low"] < result["s"] < result["s_high"]
    for s in (result["s_low"], result["s_high"]):
        d = a - s * r.mean(axis=1)
        assert abs(d.mean()) == pytest.approx(T_8 * d.std(ddof=1) / 3, rel=1e-9)


def test_fieller_with_constant_r_is_t_interval_over_r() -> None:
    """Con R sin varianza el intervalo de S es el de A entre R."""
    a = np.array([0.1, 0.2, 0.3])
    result = sm.stability_ratio(a, np.full((3, 2), 0.5))
    assert result["s_low"] == pytest.approx(result["a_low"] / 0.5)
    assert result["s_high"] == pytest.approx(result["a_high"] / 0.5)


@pytest.mark.parametrize(
    "r",
    [
        [0.9, -0.8, 0.7, -0.6, 0.5, -0.4, 0.3, -0.2, 0.1],
        [-0.1] * 9,
        [0.0] * 9,
    ],
)
def test_fieller_unbounded_is_nan(r: list[float]) -> None:
    """Si R no se distingue de 0 (o no es positivo) no hay intervalo y es `sin medida`."""
    result = sm.stability_ratio(np.full(9, 0.1), np.array(r)[:, None])
    assert np.isnan(result["s_low"]) and np.isnan(result["s_high"])
    assert sm.metric_verdict(result, 0.01) == sm.NO_MEASURE


def test_fieller_coverage_synthetic() -> None:
    """Con datos normales y 9 tramos la cobertura ronda el 95 %."""
    rng = np.random.default_rng(SEED)
    covered = 0
    for _ in range(600):
        r = rng.normal(0.3, 0.06, size=9)
        a = 0.6 * r + rng.normal(0, 0.05, size=9)
        result = sm.stability_ratio(a, r[:, None])
        covered += bool(result["s_low"] <= 0.6 <= result["s_high"])
    assert 0.92 <= covered / 600 <= 0.98


def test_ratio_drops_span_paired() -> None:
    """Un tramo sin A o sin repartos sale de A y de R a la vez."""
    a = np.array([np.nan, 0.2, 0.3, 0.4])
    r = np.array([[9.0, 9.0], [np.nan, np.nan], [0.5, np.nan], [0.7, 0.9]])
    result = sm.stability_ratio(a, r)
    clean = sm.stability_ratio(a[2:], np.array([[0.5, np.nan], [0.7, 0.9]]))
    assert result["n_spans"] == 2 and result["n_splits"] == 1
    assert result["a"] == pytest.approx(0.35) and result["r"] == pytest.approx(0.65)
    assert result == clean


@pytest.mark.parametrize(
    ("a", "r"),
    [(np.zeros(0), np.zeros((0, 6))), (np.full(9, np.nan), np.full((9, 6), np.nan))],
)
def test_ratio_empty_or_all_nan(a: np.ndarray, r: np.ndarray) -> None:
    """Serie vacia o todo `NaN` da `NaN`, 0 tramos y `sin medida`."""
    result = sm.stability_ratio(a, r)
    assert result["n_spans"] == 0 and np.isnan(result["s"]) and np.isnan(result["r"])
    assert sm.metric_verdict(result, np.nan) == sm.NO_MEASURE


def test_ratio_single_span() -> None:
    """Con un solo tramo hay valor puntual pero no intervalos."""
    result = sm.stability_ratio(np.array([0.2]), np.array([[0.4]]))
    assert result["s"] == pytest.approx(0.5)
    assert np.isnan(result["s_low"]) and np.isnan(result["r_low"])


@pytest.mark.parametrize(
    ("a", "r", "confidence"),
    [
        (np.zeros(3), np.zeros(3), 0.95),
        (np.zeros(3), np.zeros((2, 2)), 0.95),
        (np.zeros((3, 1)), np.zeros((3, 2)), 0.95),
        (np.zeros(3), np.zeros((3, 2)), 1.0),
    ],
)
def test_ratio_rejects_shapes(a: np.ndarray, r: np.ndarray, confidence: float) -> None:
    """Formas o confianza no validas dan `ValueError`."""
    with pytest.raises(ValueError):
        sm.stability_ratio(a, r, confidence=confidence)


# --- p y veredicto ---


def _p(a: list, r: list, n_combos: int = 20_000) -> float:
    return sm._permutation_p(
        np.array(a), np.array(r), n_combos=n_combos, rng=np.random.default_rng(SEED)
    )


def test_p_by_hand() -> None:
    """El observado entra en el sorteo: con 2 tramos y 2 repartos la probabilidad es 1/9."""
    assert _p([0.1, 0.1], [[0.5, 0.5], [0.5, 0.5]]) == pytest.approx(1 / 9, abs=0.01)
    assert _p([0.1], [[0.5, 0.5]]) == pytest.approx(1 / 3, abs=0.015)
    assert _p([0.9, 0.9], [[0.5, 0.5], [0.5, 0.5]]) == 1.0


def test_p_never_zero() -> None:
    """Con A muy por debajo en 9 tramos el minimo es `1/(N+1)`."""
    assert _p([-1.0] * 9, [[0.5] * 6] * 9, n_combos=500) == pytest.approx(1 / 501)


def test_p_nan_spans() -> None:
    """Los tramos sin medida no entran; sin ninguno el p es `NaN`."""
    assert _p([0.1, np.nan], [[0.5, 0.5], [0.0, 0.0]]) == _p([0.1], [[0.5, 0.5]])
    assert np.isnan(_p([np.nan], [[0.5]]))


@pytest.mark.parametrize(
    ("changes", "p", "expected"),
    [
        ({}, 0.05, f"{sm.KEEPS}, y el cambio en el tiempo se distingue del ruido"),
        ({}, 0.0501, f"{sm.KEEPS}, y no se distingue del ruido"),
        ({}, np.nan, sm.KEEPS),
        ({"s_low": 0.2, "s_high": 0.4}, np.nan, sm.LOSES),
        ({"s_low": 0.5}, np.nan, sm.INCONCLUSIVE),
        ({"s_low": 0.2, "s_high": 0.5}, np.nan, sm.INCONCLUSIVE),
        ({"r_low": 0.02}, 0.01, sm.NO_MEASURE),
        ({"r_low": 0.0201}, np.nan, sm.KEEPS),
        ({"r_low": np.nan}, 0.01, sm.NO_MEASURE),
        ({"s_high": np.nan}, 0.01, sm.NO_MEASURE),
        ({"n_spans": 4}, 0.01, sm.NO_MEASURE),
        ({"n_spans": 5}, np.nan, sm.KEEPS),
    ],
)
def test_verdict_branches_and_limits(changes: dict, p: float, expected: str) -> None:
    """Cada rama de la regla y sus limites."""
    assert sm.metric_verdict(_ratio(**changes), p) == expected


# --- tablas por metodo con grafos inventados ---


def _tables(
    consecutive: dict, interleaved: dict
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    rows, spans = sm._method_tables(
        "lead_lag", consecutive, interleaved, n_combos=1000, alpha=0.05, seed=SEED
    )
    metric = pd.DataFrame(rows).set_index("measure")
    return metric, pd.DataFrame(spans), rows


def _study_inputs(share: float) -> tuple[dict, dict]:
    """Seguidas del mismo mapa que las intercaladas; con `share` se planta un cambio."""
    rng = np.random.default_rng(SEED)
    consecutive, interleaved = {}, {}
    for end in ENDS:
        base = _map(rng)
        interleaved[end] = [
            (_graph(_noisy(base, rng)), _graph(_noisy(base, rng))) for _ in range(6)
        ]
        first, second = _graph(_noisy(base, rng)), _graph(_noisy(base, rng))
        if share:
            second = sm.swap_coins(first, second, share, rng)
        consecutive[end] = (first, second)
    return consecutive, interleaved


def test_same_map_gives_s_near_one_and_change_lowers_it() -> None:
    """Con el mismo mapa y ruido S ronda 1; al plantar cambio baja y el p lo ve."""
    same, _, _ = _tables(*_study_inputs(0.0))
    half, _, _ = _tables(*_study_inputs(0.5))
    full, _, _ = _tables(*_study_inputs(1.0))
    main = sm.PRIMARY
    assert same.loc[main, "s"] == pytest.approx(1.0, abs=0.1)
    assert same.loc[main, "p_value"] > 0.05
    assert full.loc[main, "s"] < half.loc[main, "s"] < same.loc[main, "s"] - 0.2
    assert full.loc[main, "s"] < 0.3 and full.loc[main, "p_value"] <= 0.05
    assert full.loc[main, "verdict"].startswith(sm.LOSES)
    assert same.loc[main, "verdict"].startswith(sm.KEEPS)
    assert pd.isna(same.loc[sm.SENSITIVITY, "verdict"])
    assert list(same["kind"]) == ["principal", "sensibilidad"]


def test_method_tables_deterministic() -> None:
    """Misma semilla, mismas tablas."""
    inputs = _study_inputs(0.25)
    first, spans, _ = _tables(*inputs)
    again, spans_again, _ = _tables(*inputs)
    pd.testing.assert_frame_equal(first, again)
    pd.testing.assert_frame_equal(spans, spans_again)
    assert spans["end"].tolist() == list(sm.SPAN_ENDS)
    assert (spans["n_common"] == N_COINS).all()
    assert (spans["r_min"] <= spans["r_mean"]).all() and (spans["r_mean"] <= spans["r_max"]).all()


@pytest.mark.parametrize(("lost", "measured"), [(1, True), (5, False)])
def test_spans_without_measure_warn(
    lost: int, measured: bool, logs: pytest.LogCaptureFixture
) -> None:
    """Grafos sin aristas o sin monedas comunes quitan el tramo; con menos de 5, `sin medida`."""
    consecutive, interleaved = _study_inputs(0.0)
    empty = _graph(np.zeros((N_COINS, N_COINS), dtype=bool))
    other = _graph(_map(np.random.default_rng(1)), coins=[f"X{i:02d}" for i in range(N_COINS)])
    for i, end in enumerate(ENDS[:lost]):
        first = consecutive[end][0]
        consecutive[end] = (empty, empty) if i % 2 else (first, other)
    metric, spans, _ = _tables(consecutive, interleaved)
    row = metric.loc[sm.PRIMARY]
    assert row["n_spans"] == 9 - lost
    assert f"solo {9 - lost} de 9 tramos" in logs.text
    assert (row["verdict"] != sm.NO_MEASURE) == measured
    assert spans["a"].isna().sum() == lost


# --- comprobacion de la metrica ---


def test_check_metric_coverage_change_and_determinism() -> None:
    """Sin cambio S ronda 1 y cubre; con cambio baja; misma semilla, misma tabla."""
    pairs = _interleaved_pairs()
    kwargs: dict = {"shares": (0.0, 0.5, 1.0), "n_reps": 100, "n_combos": 500}
    table = sm.check_metric(pairs, **kwargs)
    pd.testing.assert_frame_equal(table, sm.check_metric(pairs, **kwargs))
    by_share = table.set_index("share")
    assert by_share.loc[0.0, "coverage"] >= 88
    assert by_share.loc[0.0, "mean_s"] == pytest.approx(1.0, abs=0.05)
    assert by_share.loc[0.0, "pct_p_low"] <= 12
    assert by_share.loc[1.0, "mean_s"] < by_share.loc[0.5, "mean_s"] < 0.8
    assert by_share.loc[1.0, "pct_p_low"] == 100 and by_share.loc[1.0, "pct_loses"] == 100
    assert np.isnan(by_share.loc[1.0, "coverage"])
    assert (table["n_reference"] == 5).all() and (table["n_spans"] == 9).all()


@pytest.mark.parametrize("pairs", [[], [[]], [_interleaved_pairs(1)[0]]])
def test_check_metric_needs_two_splits(pairs: list) -> None:
    """Sin al menos 2 repartos por tramo da `ValueError`."""
    with pytest.raises(ValueError, match="al menos 2"):
        sm.check_metric(pairs)


def test_check_metric_needs_reps() -> None:
    """`n_reps` menor que 1 da `ValueError`."""
    with pytest.raises(ValueError, match="n_reps"):
        sm.check_metric(_interleaved_pairs(2), n_reps=0)


# --- estudio con grafos guardados ---


def _save_quarter(
    root: Path, method: str, name: str, end: pd.Timestamp, blocks: list, linked: np.ndarray
) -> None:
    params = {
        **gw._config_params(method),
        "window_months": 6,
        "blocks": [f"{s:%Y-%m-%d}" for s, _ in sorted(blocks)],
        "gap_rows": {"pcmci": 12, "lead_lag": 60}[method],
        "discarded": [],
        "n_rows": 10,
    }
    graph = _graph(linked, method=method, end=end, **params)
    save_fold_graph(graph, cache_dir=f"{root}/{sm.GROUP}/{name}")


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Grafos guardados de los dos metodos y los 9 tramos."""
    root = tmp_path_factory.mktemp("quarters")
    rng = np.random.default_rng(SEED)
    for end in ENDS:
        consecutive, interleaved = sm.quarter_splits(sm.span_blocks(end), n_splits=N_SPLITS)
        base = _map(rng)
        named = dict(zip(("first", "second"), consecutive, strict=True))
        for i, halves in enumerate(interleaved):
            named.update(zip((f"i{i:02d}a", f"i{i:02d}b"), halves, strict=True))
        for name, blocks in named.items():
            linked = _noisy(base, rng)
            for method in METHODS:
                _save_quarter(root, method, name, end, blocks, linked)
    return root


def _study(root: Path, empty: Path, **kwargs: object) -> sm.MetricResult:
    return sm.study_metric(
        n_splits=N_SPLITS,
        universe=UNIVERSE,
        root=root,
        fold_dir=empty,
        window_dir=empty,
        n_combos=500,
        **kwargs,  # type: ignore[arg-type]
    )


def test_study_tables_and_csv(
    stored: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Camino completo: tablas, secundarios ausentes sin fallo, determinismo y CSV."""
    monkeypatch.setattr(sm, "stress_year_splits", lambda **kwargs: {})
    result = _study(stored, tmp_path / "vacio")
    assert list(result.metric.columns) == sm.METRIC_COLUMNS and len(result.metric) == 4
    assert list(result.spans.columns) == sm.SPAN_COLUMNS and len(result.spans) == 18
    assert result.years.empty and result.check.empty
    assert (result.metric["n_spans"] == 9).all() and (result.metric["n_splits"] == 3).all()
    again = _study(stored, tmp_path / "vacio")
    pd.testing.assert_frame_equal(result.metric, again.metric)
    paths = sm.write_metric_tables(result, out_dir=tmp_path)
    assert sorted(p.name for p in paths) == ["stability_metric.csv", "stability_metric_spans.csv"]
    assert all(b"\r\n" not in p.read_bytes() for p in paths)


def test_check_does_not_read_consecutive(
    stored: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Antifuga: con `check` no se lee `first` ni `second` ni se calculan secundarios."""
    real_load = sm.load_split_graph
    names: list[str] = []

    def load(group, name, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        if name in ("first", "second"):
            raise AssertionError(f"--check ha leido {name}")
        names.append(name)
        return real_load(group, name, *args, **kwargs)

    def forbidden(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("--check ha calculado un secundario")

    monkeypatch.setattr(sm, "load_split_graph", load)
    monkeypatch.setattr(sm, "stress_year_splits", forbidden)
    monkeypatch.setattr(sm, "fold_year_rows", forbidden)
    result = _study(stored, tmp_path, check=True, n_reps=20)
    assert names and all(n.startswith("i") for n in names)
    assert result.metric.empty and result.spans.empty and result.years.empty
    assert list(result.check.columns) == sm.CHECK_COLUMNS and len(result.check) == 8
    paths = sm.write_metric_tables(result, out_dir=tmp_path)
    assert [p.name for p in paths] == ["stability_metric_check.csv"]


def test_study_missing_graphs(tmp_path: Path) -> None:
    """Sin grafos guardados da `ValueError`."""
    with pytest.raises(ValueError, match="falta el grafo"):
        _study(tmp_path, tmp_path, check=True)


def test_stored_graph_with_other_weeks_is_rejected(stored: Path) -> None:
    """Antifuga: un grafo guardado con otras semanas no se carga."""
    _, interleaved = sm.quarter_splits(sm.span_blocks(ENDS[0]), n_splits=1)
    swapped = (interleaved[0][1], interleaved[0][0])
    with pytest.raises(ValueError, match="semanas pedidas"):
        sm._load_quarter_pair("lead_lag", ENDS[0], ("i00a", "i00b"), swapped, UNIVERSE, stored)


# --- secundario: de un anno al siguiente ---


def _year_inputs(root: Path, method: str = "lead_lag") -> dict:
    """Grafos del grupo `stress` de 3 annos, con el mapa distinto cada anno."""
    rng = np.random.default_rng(SEED)
    result = {}
    for year in (2021, 2022, 2023):
        end, months = _ts(f"{year + 1}-01-01"), 9 if year == 2021 else 12
        start = end - pd.DateOffset(months=months)
        weeks = [(start + WEEK * k, start + WEEK * (k + 1)) for k in range(4)]
        splits = [(weeks[::2], weeks[1::2]), (weeks[:2], weeks[2:])]
        base = _map(rng)
        for i, halves in enumerate(splits):
            for name, blocks in zip((f"r{i:02d}a", f"r{i:02d}b"), halves, strict=True):
                params = {
                    **gw._config_params(method),
                    "window_months": months,
                    "blocks": [f"{s:%Y-%m-%d}" for s, _ in sorted(blocks)],
                    "gap_rows": 60,
                    "discarded": [],
                    "n_rows": 10,
                }
                graph = _graph(_noisy(base, rng), end=end, months=months, **params)
                save_fold_graph(graph, cache_dir=f"{root}/stress/{name}")
        result[year] = (end, months, splits)
    return result


def test_year_rows_totals(tmp_path: Path) -> None:
    """Un salto por par de annos, total y total sin 2021-2022; los annos no comparten datos."""
    years = _year_inputs(tmp_path)
    spans = [(end - pd.DateOffset(months=months), end) for end, months, _ in years.values()]
    assert all(a[1] <= b[0] for a, b in pairwise(spans))
    rows = sm.stress_year_rows("lead_lag", years, universe=UNIVERSE, root=tmp_path)
    table = pd.DataFrame(rows)
    main = table[table["measure"] == sm.PRIMARY].set_index("from")
    assert main.index.tolist() == ["2021", "2022", "total", "total sin 2021-2022"]
    assert main["n_pairs"].tolist() == [8, 8, 16, 8]
    assert main.loc["total", "across"] == pytest.approx(main["across"].iloc[:2].mean())
    assert main.loc["total sin 2021-2022", "across"] == pytest.approx(main.loc["2022", "across"])
    assert main.loc["2021", "months"] == "9/12" and main.loc["total", "months"] == "9/12;12/12"
    np.testing.assert_allclose(main["ratio"], main["across"] / main["repeat"])
    assert (main["across"] < 0.2).all() and (main["repeat"] > 0.3).all()
    assert (table["source"] == "stress_year").all() and len(table) == 8


def test_year_rows_missing_graphs_warn(tmp_path: Path, logs: pytest.LogCaptureFixture) -> None:
    """Sin grafos guardados avisa y no da filas."""
    years = _year_inputs(tmp_path / "con")
    assert sm.stress_year_rows("lead_lag", years, universe=UNIVERSE, root=tmp_path / "sin") == []
    assert "Sin la comparacion de un anno al siguiente" in logs.text
    assert sm.stress_year_rows("lead_lag", {}, universe=UNIVERSE, root=tmp_path) == []


def test_year_splits_failure_warns(
    monkeypatch: pytest.MonkeyPatch, logs: pytest.LogCaptureFixture
) -> None:
    """Si no se montan las semanas de la 096 avisa y queda vacio."""

    def fail(year, **kwargs):  # noqa: ANN001, ANN003, ANN202
        raise ValueError("sin cache")

    monkeypatch.setattr(sm, "year_weeks", fail)
    assert sm.stress_year_splits(universe=UNIVERSE) == {}
    assert "sin cache" in logs.text


# --- secundario: grafos de folds y de 3 meses ---


FOLD_ENDS = [_ts(text) for text in WALK_FORWARD_TESTS]


def _save_folds(cache: Path, months: int, *, ends: list | None = None, **changes: object) -> None:
    """Grafos PCMCI por fecha con la configuracion vigente, salvo `changes`."""
    rng = np.random.default_rng(months)
    base = _map(rng)
    for end in FOLD_ENDS if ends is None else ends:
        params = {**gw._config_params("pcmci"), "window_months": months, **changes}
        graph = _graph(_noisy(base, rng), method="pcmci", end=end, months=months, **params)
        save_fold_graph(graph, cache_dir=cache)


def _fold_sources(tmp_path: Path) -> set[str]:
    rows = sm.fold_year_rows(fold_dir=tmp_path / "folds", window_dir=tmp_path / "windows")
    return {row["source"] for row in rows}


def test_fold_rows(tmp_path: Path) -> None:
    """Pares separados 4 trimestres, sin datos comunes, de 12 y de 3 meses."""
    _save_folds(tmp_path / "folds", 12)
    _save_folds(tmp_path / "windows", 3)
    rows = sm.fold_year_rows(fold_dir=tmp_path / "folds", window_dir=tmp_path / "windows")
    table = pd.DataFrame(rows)
    main = table[(table["measure"] == sm.PRIMARY) & (table["from"] != "total")]
    for source, group in main.groupby("source"):
        assert len(group) == 8, source
        for row in group.to_dict("records"):
            start = _ts(row["from"])
            later = _ts(row["to"])
            assert later == start + pd.DateOffset(months=12)
            assert later - pd.DateOffset(months=12) >= start
    assert set(main["source"]) == {"fold_12m", "window_3m"}
    total = table[table["from"] == "total"]
    assert (total["n_pairs"] == 8).all() and total["ratio"].isna().all()


@pytest.mark.parametrize(
    ("months", "changes"),
    [(6, {}), (3, {}), (12, {"pc_alpha": 0.01}), (12, {"alpha": 0.1}), (12, {"vol_window": 24})],
)
def test_fold_rows_reject_wrong_folds(
    tmp_path: Path, logs: pytest.LogCaptureFixture, months: int, changes: dict
) -> None:
    """Folds que no cubren 12 meses o de otra configuracion se omiten con aviso."""
    _save_folds(tmp_path / "folds", months, **changes)
    _save_folds(tmp_path / "windows", 3)
    assert _fold_sources(tmp_path) == {"window_3m"}
    assert "Sin la comparacion de los grafos de folds" in logs.text


def test_fold_rows_missing_warn(tmp_path: Path, logs: pytest.LogCaptureFixture) -> None:
    """Sin ningun grafo, o con uno menos, avisa sin fallar."""
    assert _fold_sources(tmp_path) == set()
    _save_folds(tmp_path / "folds", 12, ends=FOLD_ENDS[:-1])
    _save_folds(tmp_path / "windows", 3, ends=FOLD_ENDS[:-1])
    assert _fold_sources(tmp_path) == set()
    assert "Sin la comparacion de los grafos de folds" in logs.text
    assert "faltan ventanas" in logs.text


def test_window_rows_reject_stale_config(tmp_path: Path, logs: pytest.LogCaptureFixture) -> None:
    """Grafos de 3 meses de una configuracion no vigente se avisan y se omiten."""
    _save_folds(tmp_path / "folds", 12)
    _save_folds(tmp_path / "windows", 3, pc_alpha=0.01)
    assert _fold_sources(tmp_path) == {"fold_12m"}
    assert "Sin la comparacion de los grafos de 3 meses" in logs.text


# --- estimation_params ---


def test_estimation_params_match_causal_fold_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Los escalares vigentes de PCMCI son los que escribe `causal_fold_graph`."""
    index = pd.date_range(ENDS[0], periods=10, freq="5min")
    residuals = pd.DataFrame(0.0, index=index, columns=COINS[:3])
    monkeypatch.setattr("miax.eval.beta_study.horizon_residuals", lambda *a, **k: residuals)

    def run(frame, **kwargs):  # noqa: ANN001, ANN003, ANN202
        return type("R", (), {"dropped": ()})()

    edges = pd.DataFrame(columns=["source", "target", "lag", "weight", "corr", "sign"])
    monkeypatch.setattr(fg, "run_pcmci", run)
    monkeypatch.setattr(fg, "pcmci_edges", lambda *a, **k: edges)
    monkeypatch.setattr(fg, "prune_edges", lambda frame, **k: frame)
    fold = FoldData(
        **{
            **dict.fromkeys(FoldData._fields),
            "label": "x",
            "kept": COINS[:3],
            "symbols": COINS[:3],
            "train_start": _ts("2022-01-01"),
            "test_start": _ts("2023-01-01"),
            "factor_excluded": (),
        }
    )
    written = fg.causal_fold_graph(fold).params
    expected = gw.estimation_params("pcmci")
    assert set(expected) == set(written) - {"n_rows", "dropped", "factor_excluded"}
    assert all(written[k] == v for k, v in expected.items())


@pytest.mark.parametrize("method", METHODS)
def test_estimation_params_excludes_window(method: str) -> None:
    """Es la configuracion vigente menos los escalares del montaje de la ventana."""
    full = gw._config_params(method)
    found = gw.estimation_params(method)
    assert set(full) - set(found) == {"max_tick_bps", "window_min_valid_share"}
    assert all(full[k] == v for k, v in found.items())


# --- CLI ---


def _fake_build(monkeypatch: pytest.MonkeyPatch, errors: list[str] | Exception) -> dict:
    seen: dict = {}

    def build(methods, **kwargs):  # noqa: ANN001, ANN003, ANN202
        seen.update(kwargs, methods=methods)
        if isinstance(errors, Exception):
            raise errors
        return pd.DataFrame({"error": errors, "reused": [False] * len(errors)})

    monkeypatch.setattr(eval_cli, "build_quarter_graphs", build)
    return seen


def _fake_study(
    monkeypatch: pytest.MonkeyPatch,
    *,
    verdicts: tuple[str, ...] = ("a",),
    coverage: float = 95.0,
    error: Exception | None = None,
) -> dict:
    seen: dict = {}

    def study(methods, **kwargs):  # noqa: ANN001, ANN003, ANN202
        seen.update(kwargs, methods=methods)
        if error is not None:
            raise error
        empty = pd.DataFrame()
        if kwargs["check"]:
            check = pd.DataFrame({"share": [0.0, 0.5], "coverage": [coverage, np.nan]})
            return sm.MetricResult(empty, empty, empty, check)
        metric = pd.DataFrame({"kind": ["principal"] * len(verdicts), "verdict": verdicts})
        return sm.MetricResult(metric, empty, empty, empty)

    monkeypatch.setattr(eval_cli, "study_metric", study)
    return seen


def test_cli_graphs_defaults_and_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valores por defecto y argumentos de `quarter-graphs`."""
    seen = _fake_build(monkeypatch, [""])
    assert eval_cli.main(["quarter-graphs"]) == 0
    assert seen == {"methods": METHODS, "n_splits": 6, "jobs": 6, "rebuild": False, "only": None}
    argv = ["quarter-graphs", "--methods", "lead_lag", "--splits", "3", "--jobs", "2"]
    assert eval_cli.main([*argv, "--rebuild", "--only", "interleaved"]) == 0
    assert seen == {
        "methods": ["lead_lag"],
        "n_splits": 3,
        "jobs": 2,
        "rebuild": True,
        "only": "interleaved",
    }


@pytest.mark.parametrize(
    "outcome",
    [["", "fallo"], *[e("x") for e in (ValueError, RuntimeError, OSError, MemoryError)]]
    + [ConfigError("x")],
)
def test_cli_graphs_returns_1(monkeypatch: pytest.MonkeyPatch, outcome: object) -> None:
    """Un grafo fallido o un error esperado dan 1 sin traceback."""
    _fake_build(monkeypatch, outcome)  # type: ignore[arg-type]
    assert eval_cli.main(["quarter-graphs"]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["quarter-graphs", "--jobs", "0"],
        ["quarter-graphs", "--splits", "0"],
        ["quarter-graphs", "--methods", "otro"],
        ["quarter-graphs", "--only", "otro"],
        ["stability-metric", "--splits", "1"],
        ["stability-metric", "--reps", "0"],
        ["stability-metric", "--splits", "x"],
        ["stability-metric", "--methods"],
    ],
)
def test_cli_returns_2(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    """Argumentos invalidos dan 2 sin calcular."""
    built = _fake_build(monkeypatch, [""])
    studied = _fake_study(monkeypatch)
    assert eval_cli.main(argv) == 2
    assert built == {} and studied == {}


def test_cli_metric_ok_and_disagreement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, logs: pytest.LogCaptureFixture
) -> None:
    """Metrica con 0, tabla escrita y aviso si los metodos discrepan."""
    seen = _fake_study(monkeypatch, verdicts=("a", "b"))
    assert eval_cli.main(["stability-metric", "--out-dir", str(tmp_path)]) == 0
    assert seen == {"methods": METHODS, "n_splits": 6, "check": False, "n_reps": 1000}
    assert (tmp_path / "stability_metric.csv").is_file()
    assert "discrepan" in logs.text


@pytest.mark.parametrize(("coverage", "code"), [(90.0, 0), (89.9, 1), (np.nan, 1)])
def test_cli_check_coverage_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, coverage: float, code: int
) -> None:
    """`--check` sale con 1 si la cobertura no llega al 90 %."""
    seen = _fake_study(monkeypatch, coverage=coverage)
    argv = ["stability-metric", "--check", "--reps", "7", "--out-dir", str(tmp_path)]
    assert eval_cli.main(argv) == code
    assert seen["check"] is True and seen["n_reps"] == 7


@pytest.mark.parametrize("error", [ValueError, RuntimeError, OSError, MemoryError, ConfigError])
def test_cli_metric_returns_1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    logs: pytest.LogCaptureFixture,
    error: type,
) -> None:
    """Un error esperado da 1 y dice como generar los grafos."""
    _fake_study(monkeypatch, error=error("x"))
    assert eval_cli.main(["stability-metric", "--out-dir", str(tmp_path)]) == 1
    assert "quarter-graphs" in logs.text
