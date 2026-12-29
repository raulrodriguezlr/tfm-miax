"""Grafo en estres frente a calma (MIAX-096): datos sinteticos, sin red ni cache real."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.eval.__main__ as eval_cli
import miax.eval.graph_windows as gw
import miax.eval.stress_study as ss
from miax.graph.contract import FoldGraph, build_fold_graph, save_fold_graph
from miax.utils.config import ConfigError

SEED = 96
N_COINS = 20
COINS = [f"C{i:02d}" for i in range(N_COINS)]
METHODS = ["pcmci", "lead_lag"]
WEEK = pd.Timedelta(days=7)


def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


START = _ts("2022-01-01")


@pytest.fixture
def logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Los loggers de miax no propagan: se les cuelga el handler de caplog."""
    names = ("miax.eval.stress_study", "miax.eval.__main__", "miax.eval.split_graphs")
    for name in names:
        logging.getLogger(name).addHandler(caplog.handler)
    yield caplog
    for name in names:
        logging.getLogger(name).removeHandler(caplog.handler)


def _blocks(*weeks: int) -> list:
    return [(START + WEEK * k, START + WEEK * (k + 1)) for k in weeks]


def _graph(
    linked: np.ndarray,
    *,
    method: str = "lead_lag",
    end: str = "2023-01-01",
    months: int = 12,
    **params: object,
) -> FoldGraph:
    """Grafo con las aristas de la matriz booleana `linked`."""
    rows, cols = np.nonzero(linked)
    corr = np.full(len(rows), 0.3)
    edges = pd.DataFrame(
        {
            "source": [COINS[i] for i in rows],
            "target": [COINS[j] for j in cols],
            "lag": pd.array([1] * len(rows), dtype="Int64"),
            "weight": corr,
            "corr": corr,
            "sign": pd.array([1] * len(rows), dtype="Int64"),
        }
    )
    stop = _ts(end)
    return build_fold_graph(
        edges,
        COINS[: len(linked)],
        test_start=stop,
        estimation_start=stop - pd.DateOffset(months=months),
        estimation_end=stop,
        factor="mean",
        method=method,
        interval={"pcmci": "5m", "lead_lag": "1m"}[method],
        params=dict(params),
    )


def _map(rng: np.random.Generator, density: float = 0.2) -> np.ndarray:
    return (rng.random((N_COINS, N_COINS)) < density) & ~np.eye(N_COINS, dtype=bool)


def _noisy(base: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Copia de `base` que pierde un 30 % de aristas y gana unas pocas al azar."""
    return (base & (rng.random(base.shape) < 0.7)) | _map(rng, 0.03)


def _pairs(n_splits: int = 20, years: int = 5, seed: int = SEED) -> dict:
    """Repartos al azar de un mismo mapa por anno: el nulo se cumple por construccion."""
    rng = np.random.default_rng(seed)
    out = {}
    for year in range(2021, 2021 + years):
        base = _map(rng)
        out[year] = [
            (_graph(_noisy(base, rng)), _graph(_noisy(base, rng))) for _ in range(n_splits)
        ]
    return out


@pytest.fixture(scope="module")
def pairs() -> dict:
    """Repartos al azar compartidos."""
    return _pairs()


# --- volatilidad semanal ---


def _returns(columns: int = 6, weeks: int = 3) -> pd.DataFrame:
    index = pd.date_range(START, periods=weeks * 2016, freq="5min")
    values = np.random.default_rng(SEED).standard_normal((len(index), columns)) * 1e-3
    return pd.DataFrame(values, index=index, columns=COINS[:columns])


def test_weekly_volatility_by_hand() -> None:
    """Raiz de la media de cuadrados del retorno medio; sin las filas con pocas monedas."""
    index = pd.date_range(START + pd.Timedelta(minutes=5), periods=3, freq="5min")
    frame = pd.DataFrame(
        [[1.0, 3.0, np.nan], [4.0, 4.0, 4.0], [100.0, np.nan, np.nan]], index=index
    )
    vol = ss.weekly_market_volatility(frame, _blocks(0), min_coins=2)
    assert vol.index.tolist() == [START]
    assert vol.iloc[0] == pytest.approx(np.sqrt((2.0**2 + 4.0**2) / 2))


def test_weekly_volatility_without_data_is_nan() -> None:
    """Serie vacia, todo `NaN`, un solo activo, sin solape o semanas sin datos dan `NaN`."""
    frame = _returns()
    assert ss.weekly_market_volatility(frame * np.nan, _blocks(0, 1)).isna().all()
    assert ss.weekly_market_volatility(frame.iloc[:, :1], _blocks(0)).isna().all()
    assert ss.weekly_market_volatility(frame.iloc[:0], _blocks(0)).isna().all()
    assert ss.weekly_market_volatility(frame, _blocks(10)).isna().all()
    assert ss.weekly_market_volatility(frame, []).empty
    disjoint = frame.copy()
    for i in range(6):
        disjoint.iloc[np.arange(len(frame)) % 6 != i, i] = np.nan
    assert ss.weekly_market_volatility(disjoint, _blocks(0)).isna().all()


def test_weekly_volatility_uses_only_its_week() -> None:
    """Antifuga: alterar las demas semanas no cambia la de una."""
    frame = _returns()
    changed = frame.copy()
    inside = (frame.index > START + WEEK) & (frame.index <= START + 2 * WEEK)
    changed.loc[~inside] *= 50
    before = ss.weekly_market_volatility(frame, _blocks(1))
    pd.testing.assert_series_equal(ss.weekly_market_volatility(changed, _blocks(1)), before)


# --- clasificacion de semanas ---


def _vol(values: list[float]) -> pd.Series:
    return pd.Series(values, index=[START + WEEK * k for k in range(len(values))])


def test_stress_calm_by_trios() -> None:
    """Maxima es estres, minima es calma, la mediana y el resto quedan fuera."""
    vol = _vol([2.0, 3.0, 1.0, 5.0, 4.0, 6.0, 9.0, 0.0])
    stress, calm = ss.stress_calm_blocks(vol)
    assert stress == _blocks(1, 5) and calm == _blocks(2, 4)
    shuffled = ss.stress_calm_blocks(vol.iloc[::-1])
    assert shuffled == (stress, calm)


@pytest.mark.parametrize(("weeks", "per_side"), [(39, 13), (52, 17)])
def test_stress_calm_same_count_per_side(weeks: int, per_side: int) -> None:
    """Semanas corridas: 13 por lado en 9 meses y 17 en un anno."""
    vol = _vol(list(np.random.default_rng(SEED).random(weeks)))
    stress, calm = ss.stress_calm_blocks(vol)
    assert len(stress) == len(calm) == per_side
    assert not set(stress) & set(calm)


def test_stress_calm_ties_and_nan() -> None:
    """Empates por fecha y semana `NaN` ignorada."""
    stress, calm = ss.stress_calm_blocks(_vol([1.0, 1.0, 1.0, np.nan, 2.0, 1.0]))
    assert calm == _blocks(0, 5) and stress == _blocks(2, 4)


@pytest.mark.parametrize(
    ("values", "size"),
    [([], 3), ([1.0, 2.0], 3), ([1.0, np.nan, np.nan], 3), ([1.0, 2.0, 3.0], 1)],
)
def test_stress_calm_rejects(values: list[float], size: int) -> None:
    """Sin semanas suficientes, todo `NaN` o grupo de 1 dan `ValueError`."""
    with pytest.raises(ValueError):
        ss.stress_calm_blocks(_vol(values).astype("float64"), group_size=size)


# --- repartos al azar ---


def _real_split(groups: int = 13) -> tuple[list, list]:
    return ss.stress_calm_blocks(_vol(list(np.random.default_rng(SEED).random(3 * groups))))


def test_random_splits_distinct_and_one_week_of_each_pair() -> None:
    """20 repartos distintos, sin el real ni complementarios, una semana de cada par por lado."""
    stress, calm = _real_split()
    splits = ss.random_splits(stress, calm)
    keys = [frozenset({frozenset(a), frozenset(b)}) for a, b in splits]
    assert len(splits) == 20 and len(set(keys)) == 20
    assert frozenset({frozenset(stress), frozenset(calm)}) not in keys
    for first, second in splits:
        assert len(first) == len(second) == len(stress)
        for s, c in zip(stress, calm, strict=True):
            assert (s in first and c in second) or (c in first and s in second)


def test_random_splits_deterministic_with_seed() -> None:
    """Misma semilla, mismo resultado; pedir mas no cambia los primeros."""
    stress, calm = _real_split()
    assert ss.random_splits(stress, calm) == ss.random_splits(stress, calm)
    assert ss.random_splits(stress, calm, n_splits=5) == ss.random_splits(stress, calm)[:5]
    assert ss.random_splits(stress, calm, seed=1) != ss.random_splits(stress, calm)


def test_random_splits_rejects() -> None:
    """Listas desiguales, vacias o mas repartos de los posibles dan `ValueError`."""
    stress, calm = _real_split(3)
    assert len(ss.random_splits(stress, calm, n_splits=3)) == 3
    with pytest.raises(ValueError, match="no salen"):
        ss.random_splits(stress, calm, n_splits=4)
    for bad in ((stress, calm[:-1]), ([], [])):
        with pytest.raises(ValueError):
            ss.random_splits(*bad)
    with pytest.raises(ValueError):
        ss.random_splits(stress, calm, n_splits=0)


# --- semanas de un anno ---


def test_year_weeks_uses_window_rows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """La ventana de 2021 son 9 meses y no se lee nada de fuera."""
    seen: dict = {}

    class Fold:
        kept = COINS[:6]
        train_start = _ts("2021-04-01")
        test_start = _ts("2022-01-01")

    def fold(end, *, window_months, universe, base_dir):  # noqa: ANN001, ANN202
        seen["fold"] = (end, window_months)
        return Fold()

    def returns(symbols, interval, start_ms, end_ms, *, base_dir):  # noqa: ANN001, ANN202
        seen["read"] = (interval, start_ms, end_ms)
        index = pd.date_range(Fold.train_start, Fold.test_start, freq="1h", inclusive="left")
        values = np.random.default_rng(SEED).standard_normal((len(index), 6))
        return pd.DataFrame(values, index=index, columns=symbols)

    monkeypatch.setattr(ss, "window_fold", fold)
    monkeypatch.setattr(ss, "horizon_returns_from_cache", returns)
    weeks = ss.year_weeks(2021, universe=pd.DataFrame())
    assert seen["fold"] == (_ts("2022-01-01"), 9)
    assert seen["read"] == ("5m", Fold.train_start.value // 10**6, Fold.test_start.value // 10**6)
    assert len(weeks.volatility) == 39 and len(weeks.stress) == len(weeks.calm) == 13


def test_no_window_touches_holdout() -> None:
    """Antifuga: ninguna ventana acaba despues del 1 de enero de 2026 (D-37)."""
    assert all(_ts(end) <= _ts("2026-01-01") for end, _ in ss.YEAR_WINDOWS.values())


# --- medidas, p-valor y veredicto ---


def test_graph_measures() -> None:
    """Relaciones antes de podar, fuerza media y gini; sin aristas la fuerza es `NaN`."""
    linked = np.zeros((4, 4), dtype=bool)
    linked[0, 1] = linked[0, 2] = True
    measures = ss.graph_measures(_graph(linked))
    assert measures["n_relations"] == 2 and measures["mean_abs_corr"] == pytest.approx(0.3)
    assert measures["gini_out"] == pytest.approx(0.75)
    assert ss.graph_measures(_graph(linked, n_edges_raw=9))["n_relations"] == 9
    empty = ss.graph_measures(_graph(np.zeros((4, 4), dtype=bool)))
    assert empty["n_relations"] == 0 and np.isnan(empty["mean_abs_corr"])


def test_low_p_by_hand() -> None:
    """`(1 + #{T0 <= T}) / (N + 1)` a una cola, empates incluidos."""
    null = np.array([0.1, 0.2, 0.3, 0.4])
    assert ss._low_p(0.0, null) == pytest.approx(1 / 5)
    assert ss._low_p(0.2, null) == pytest.approx(3 / 5)
    assert ss._low_p(0.9, null) == pytest.approx(1.0)
    assert np.isnan(ss._low_p(np.nan, null))
    assert np.isnan(ss._low_p(0.1, np.array([0.1, np.nan])))


def test_null_means() -> None:
    """Media entre annos de un reparto al azar por anno; determinista y sin `NaN`."""
    values = np.array([[1.0, 1.0], [3.0, np.nan]])
    draws = ss._null_means(values, n_combos=50, rng=np.random.default_rng(SEED))
    np.testing.assert_array_equal(draws, np.full(50, 2.0))
    flipped = ss._null_means(values, n_combos=500, rng=np.random.default_rng(SEED), flip=True)
    assert set(flipped.tolist()) == {-2.0, -1.0, 1.0, 2.0}
    empty = np.array([[1.0, 1.0], [np.nan, np.nan]])
    assert np.isnan(ss._null_means(empty, n_combos=5, rng=np.random.default_rng(SEED))).all()


def test_null_means_warns_non_finite(logs: pytest.LogCaptureFixture) -> None:
    """Los repartos sin medida se avisan con los finitos de cada anno."""
    values = np.array([[1.0, 1.0], [3.0, np.nan]])
    ss._null_means(values, n_combos=5, rng=np.random.default_rng(SEED), label="x")
    assert "Azar de x con NaN" in logs.text and "[2, 1] de 2" in logs.text


@pytest.mark.parametrize(
    ("p", "detected", "expected"),
    [
        (0.05, 0.0, "el mapa cambia entre estres y calma"),
        (0.001, np.nan, "el mapa cambia entre estres y calma"),
        (0.0501, 80.0, "no se ve diferencia; un cambio del 25 % se habria visto"),
        (0.0501, 79.9, "no concluyente"),
        (0.9, np.nan, "no concluyente"),
        (np.nan, 100.0, "sin medida"),
    ],
)
def test_verdict_limits(p: float, detected: float, expected: str) -> None:
    """Las tres lecturas de la regla y sus limites."""
    assert ss.verdict(p, detected) == expected


# --- potencia ---


def test_swap_coins_permutes_edges_only_among_coins(pairs: dict) -> None:
    """El cambio plantado conserva el numero de aristas y es determinista."""
    a, b = pairs[2021][0]
    swapped = ss._swap_coins(a, b, 0.5, np.random.default_rng(SEED))
    again = ss._swap_coins(a, b, 0.5, np.random.default_rng(SEED))
    assert (swapped.lag > 0).sum() == (b.lag > 0).sum()
    assert not np.array_equal(swapped.lag, b.lag)
    np.testing.assert_array_equal(swapped.lag, again.lag)


def test_planted_power_detects_large_change_and_keeps_false_rate(pairs: dict) -> None:
    """Con cambio grande detecta; sin cambio las falsas quedan cerca del nivel."""
    table = ss.planted_power(pairs, shares=(0.0, 1.0), n_reps=300, n_combos=500)
    assert list(table.columns) == ["share", "n_reps", "n_plant_splits", "n_null_splits"] + [
        "pct_detected"
    ]
    found = dict(zip(table["share"], table["pct_detected"], strict=True))
    assert found[1.0] >= 95
    assert found[0.0] <= ss.MAX_FALSE_DETECTION
    assert table["n_plant_splits"].tolist() == [20, 20]
    assert table["n_null_splits"].tolist() == [19, 19]


def test_planted_power_deterministic(pairs: dict) -> None:
    """Misma semilla, misma tabla."""
    kwargs: dict = {"shares": (0.0, 0.25), "n_reps": 40, "n_combos": 200}
    pd.testing.assert_frame_equal(
        ss.planted_power(pairs, **kwargs), ss.planted_power(pairs, **kwargs)
    )


@pytest.mark.parametrize("bad", [{}, {2021: []}])
def test_planted_power_needs_two_splits(bad: dict) -> None:
    """Sin al menos 2 repartos por anno da `ValueError`."""
    with pytest.raises(ValueError, match="al menos 2"):
        ss.planted_power(bad)


def test_planted_power_warns_high_false_rate(pairs: dict, logs: pytest.LogCaptureFixture) -> None:
    """Por encima del limite de falsas se avisa."""
    ss.planted_power(pairs, shares=(0.0,), n_reps=40, n_combos=200, alpha=1.0)
    assert "Falsas 100.0 %" in logs.text


# --- contraste ---


def _contrast(real: dict, null: dict) -> pd.DataFrame:
    rows = ss._contrast_rows("lead_lag", real, null, 90.0, n_combos=2000, alpha=0.05, seed=SEED)
    return pd.DataFrame(rows, columns=ss.CONTRAST_COLUMNS).set_index("measure")


def test_contrast_change_and_no_change(pairs: dict) -> None:
    """Mapas distintos dan cambio; un reparto del mismo mapa, no."""
    rng = np.random.default_rng(1)
    null = {y: p[1:] for y, p in pairs.items()}
    different = _contrast({y: (_graph(_map(rng)), _graph(_map(rng))) for y in pairs}, null)
    main = different.loc[ss.PRIMARY]
    assert main["p_value"] == pytest.approx(1 / 2001)
    assert main["verdict"] == "el mapa cambia entre estres y calma"
    assert main["ratio"] == pytest.approx(main["observed"] / main["null_mean"])
    assert (main["n_years"], main["n_splits"], main["n_combos"]) == (5, 19, 2000)
    assert different["kind"].tolist() == ["principal", "sensibilidad"] + ["secundaria"] * 3
    assert different.loc["n_relations", "limit"] == pytest.approx(0.05 / 3)
    same = _contrast({y: p[0] for y, p in pairs.items()}, null).loc[ss.PRIMARY]
    assert same["p_value"] > 0.05 and same["verdict"].startswith("no se ve diferencia")


def test_contrast_secondary_detects_more_relations(pairs: dict) -> None:
    """Estres con muchas mas relaciones sale en `n_relations` a dos colas."""
    rng = np.random.default_rng(2)
    real = {y: (_graph(_map(rng, 0.7)), _graph(_map(rng, 0.05))) for y in pairs}
    row = _contrast(real, pairs).loc["n_relations"]
    assert row["observed"] > 0 and row["ratio"] > 5 and row["p_value"] < 0.05 / 3
    reverse = _contrast({y: (b, a) for y, (a, b) in real.items()}, pairs).loc["n_relations"]
    assert reverse["observed"] == pytest.approx(-row["observed"])
    assert reverse["p_value"] < 0.05 / 3


def test_contrast_ratio_nan_when_null_mean_not_positive() -> None:
    """Con la media del azar <= 0 no hay cociente."""
    base = _map(np.random.default_rng(SEED))
    other = ~base & ~np.eye(N_COINS, dtype=bool)
    null = {2021: [(_graph(base), _graph(other))] * 3}
    row = _contrast({2021: (_graph(base), _graph(base))}, null).loc[ss.PRIMARY]
    assert row["null_mean"] <= 0 and np.isnan(row["ratio"])


def test_contrast_warns_non_finite(logs: pytest.LogCaptureFixture) -> None:
    """Grafos sin aristas en el azar avisan y dejan la medida sin p."""
    base = _map(np.random.default_rng(SEED))
    empty = _graph(np.zeros_like(base))
    table = _contrast({2021: (_graph(base), _graph(base))}, {2021: [(empty, empty)] * 3})
    assert np.isnan(table.loc[ss.PRIMARY, "p_value"])
    assert table.loc[ss.PRIMARY, "verdict"] == "sin medida"
    assert f"lead_lag {ss.PRIMARY} con NaN" in logs.text
    assert "lead_lag mean_abs_corr con NaN" in logs.text


def test_edge_rows_counts_years() -> None:
    """Cuenta en cuantos annos una pareja esta solo en un estado."""
    only, none = np.zeros((3, 3), dtype=bool), np.zeros((3, 3), dtype=bool)
    only[0, 1] = True
    real = {
        2021: (_graph(only), _graph(none)),
        2022: (_graph(only), _graph(none)),
        2023: (_graph(none), _graph(only)),
    }
    rows = ss._edge_rows("lead_lag", real)
    table = {(r["only_in"], r["source"], r["target"]): r for r in rows}
    assert table["stress", "C00", "C01"]["n_years"] == 2
    assert table["calm", "C00", "C01"]["n_years"] == 1
    assert table["stress", "C00", "C01"]["n_years_both_coins"] == 3


def test_mean_correlation_uses_only_blocks() -> None:
    """Correlacion media de las filas de los bloques."""
    frame = _returns()
    changed = frame.copy()
    inside = frame.index <= START + WEEK
    changed.loc[~inside] = 7.0
    changed.iloc[-1] = -7.0
    assert ss._mean_correlation(changed, _blocks(0)) == ss._mean_correlation(frame, _blocks(0))


def test_week_table_marks_state_and_crisis() -> None:
    """Estado y crisis conocida de cada semana."""
    index = [_ts("2022-05-07") + WEEK * k for k in range(3)]
    data = ss.YearWeeks(
        _ts("2023-01-01"),
        12,
        pd.DataFrame(),
        pd.Series([3.0, 1.0, 2.0], index=index),
        [(index[0], index[0] + WEEK)],
        [(index[1], index[1] + WEEK)],
    )
    table = ss.week_table({2022: data})
    assert table["state"].tolist() == ["stress", "calm", ""]
    assert table["crisis"].tolist() == ["LUNA", "", ""]
    assert ss.week_table({}).columns.tolist() == ss.WEEK_COLUMNS


# --- build_stress_graphs y study_stress ---


def _year_weeks(year: int, *, universe, group_size=3, base_dir=None):  # noqa: ANN001, ANN202
    """Doce semanas sinteticas dentro de la ventana del anno."""
    text, months = ss.YEAR_WINDOWS[year]
    end = _ts(text)
    start = end - pd.DateOffset(months=months)
    index = pd.date_range(start, periods=12 * 168, freq="1h")
    rng = np.random.default_rng(year)
    returns = pd.DataFrame(rng.standard_normal((len(index), 6)), index=index, columns=COINS[:6])
    volatility = pd.Series(rng.random(12), index=[start + WEEK * k for k in range(12)])
    stress, calm = ss.stress_calm_blocks(volatility)
    return ss.YearWeeks(end, months, returns, volatility, stress, calm)


@pytest.mark.parametrize(
    ("only", "names"),
    [
        (None, ["stress", "calm", "r00a", "r00b", "r01a", "r01b"]),
        ("real", ["stress", "calm"]),
        ("random", ["r00a", "r00b", "r01a", "r01b"]),
    ],
)
def test_build_stress_graphs_names(
    monkeypatch: pytest.MonkeyPatch, only: str | None, names: list[str]
) -> None:
    """Grafos pedidos por anno segun `only`."""
    seen: dict = {}

    def build(group, windows, splits, **kwargs):  # noqa: ANN001, ANN003, ANN202
        seen.update(group=group, windows=windows, splits=splits)
        return pd.DataFrame()

    monkeypatch.setattr(ss, "year_weeks", _year_weeks)
    monkeypatch.setattr(ss, "build_split_graphs", build)
    ss.build_stress_graphs(n_splits=2, only=only, universe=pd.DataFrame())
    assert seen["group"] == "stress"
    assert list(seen["windows"].values()) == [9, 12, 12, 12, 12]
    assert all(list(named) == names for named in seen["splits"].values())


def test_build_stress_graphs_rejects_only() -> None:
    """`only` desconocido falla antes de leer."""
    with pytest.raises(ValueError, match="only"):
        ss.build_stress_graphs(only="otro", universe=pd.DataFrame())


UNIVERSE = pd.DataFrame(
    [
        {
            "period_start": _ts(f"{year}-10-01"),
            "period_end": _ts(f"{year + 1}-01-01"),
            "symbol": symbol,
            "first_candle": "2020-01-01",
        }
        for year in range(2021, 2026)
        for symbol in COINS
    ]
)
N_SPLITS = 4


def _save(
    root: Path, method: str, name: str, weeks: ss.YearWeeks, blocks: list, linked: np.ndarray
) -> None:
    params = {
        **gw._config_params(method),
        "window_months": weeks.months,
        "blocks": [f"{s:%Y-%m-%d}" for s, _ in sorted(blocks)],
        "gap_rows": {"pcmci": 12, "lead_lag": 60}[method],
        "discarded": [],
        "n_rows": 10,
    }
    graph = _graph(
        linked, method=method, end=f"{weeks.end:%Y-%m-%d}", months=weeks.months, **params
    )
    save_fold_graph(graph, cache_dir=f"{root}/{ss.GROUP}/{name}")


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Grafos guardados de los dos metodos: el azar comparte mapa y estres y calma no."""
    root = tmp_path_factory.mktemp("splits")
    rng = np.random.default_rng(SEED)
    for year in ss.YEAR_WINDOWS:
        weeks = _year_weeks(year, universe=None)
        base = _map(rng)
        splits = ss.random_splits(weeks.stress, weeks.calm, n_splits=N_SPLITS)
        for method in METHODS:
            for i, halves in enumerate(splits):
                for name, blocks in zip(ss._split_names(i), halves, strict=True):
                    _save(root, method, name, weeks, blocks, _noisy(base, rng))
            _save(root, method, "stress", weeks, weeks.stress, _map(rng))
            _save(root, method, "calm", weeks, weeks.calm, _map(rng))
    return root


def _study(root: Path, **kwargs: object) -> ss.StressResult:
    return ss.study_stress(
        n_splits=N_SPLITS,
        n_reps=30,
        n_combos=500,
        universe=UNIVERSE,
        root=root,
        **kwargs,  # type: ignore[arg-type]
    )


def test_study_stress_tables(stored: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Camino completo con grafos guardados: cinco tablas, deterministas, y sus CSV."""
    monkeypatch.setattr(ss, "year_weeks", _year_weeks)
    result = _study(stored)
    assert len(result.weeks) == 60
    assert result.weeks["state"].value_counts().to_dict() == {"stress": 20, "calm": 20, "": 20}
    assert len(result.contrast) == 10 and list(result.contrast.columns) == ss.CONTRAST_COLUMNS
    main = result.contrast[result.contrast["kind"] == "principal"]
    assert (main["verdict"] == "el mapa cambia entre estres y calma").all()
    assert main["detected_25"].notna().all()
    assert len(result.years) == 10
    assert (result.years["volatility_ratio"] > 1).all()
    assert set(result.edges["only_in"]) == {"stress", "calm"}
    assert list(result.power.columns) == ss.POWER_COLUMNS and len(result.power) == 10
    pd.testing.assert_frame_equal(_study(stored).contrast, result.contrast)
    paths = ss.write_stress_tables(result, out_dir=tmp_path)
    assert sorted(p.name for p in paths) == [
        f"stress_{n}.csv" for n in ("contrast", "edges", "power", "weeks", "years")
    ]
    assert all(b"\r\n" not in p.read_bytes() for p in paths)


def test_power_only_reads_only_random_graphs(
    stored: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Con `power_only` no se toca ningun grafo de estres ni de calma."""
    monkeypatch.setattr(ss, "year_weeks", _year_weeks)
    names: list[str] = []
    real_load = ss.load_split_graph

    def load(group, name, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        names.append(name)
        return real_load(group, name, *args, **kwargs)

    monkeypatch.setattr(ss, "load_split_graph", load)
    result = _study(stored, power_only=True, methods=["lead_lag"])
    assert names and not {"stress", "calm"} & set(names)
    assert result.contrast.empty and result.weeks.empty
    assert result.years.empty and result.edges.empty
    paths = ss.write_stress_tables(result, out_dir=tmp_path)
    assert [p.name for p in paths] == ["stress_power.csv"]


def test_study_stress_missing_graphs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Sin grafos guardados da `ValueError`."""
    monkeypatch.setattr(ss, "year_weeks", _year_weeks)
    with pytest.raises(ValueError, match="falta el grafo"):
        _study(tmp_path)


# --- CLI ---


def _fake_build(monkeypatch: pytest.MonkeyPatch, errors: list[str] | Exception) -> dict:
    seen: dict = {}

    def build(methods, **kwargs):  # noqa: ANN001, ANN003, ANN202
        seen.update(kwargs, methods=methods)
        if isinstance(errors, Exception):
            raise errors
        return pd.DataFrame({"error": errors, "reused": [False] * len(errors)})

    monkeypatch.setattr(eval_cli, "build_stress_graphs", build)
    return seen


def _fake_study(monkeypatch: pytest.MonkeyPatch, outcome: list[str] | Exception) -> dict:
    seen: dict = {}

    def study(methods, **kwargs):  # noqa: ANN001, ANN003, ANN202
        seen.update(kwargs, methods=methods)
        if isinstance(outcome, Exception):
            raise outcome
        contrast = pd.DataFrame({"kind": ["principal"] * len(outcome), "verdict": outcome})
        power = pd.DataFrame({"share": [0.25], "pct_detected": [50.0]})
        empty = pd.DataFrame()
        return ss.StressResult(empty, contrast, empty, empty, power)

    monkeypatch.setattr(eval_cli, "study_stress", study)
    return seen


def test_cli_graphs_defaults_and_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valores por defecto y argumentos de `stress-graphs`."""
    seen = _fake_build(monkeypatch, [""])
    assert eval_cli.main(["stress-graphs"]) == 0
    assert seen == {
        "methods": METHODS,
        "n_splits": 20,
        "jobs": 6,
        "rebuild": False,
        "only": None,
    }
    argv = ["stress-graphs", "--methods", "lead_lag", "--splits", "3", "--jobs", "2"]
    assert eval_cli.main([*argv, "--rebuild", "--only", "random"]) == 0
    assert seen == {
        "methods": ["lead_lag"],
        "n_splits": 3,
        "jobs": 2,
        "rebuild": True,
        "only": "random",
    }


@pytest.mark.parametrize(
    "outcome",
    [["", "fallo"], *[e("x") for e in (ValueError, RuntimeError, OSError, MemoryError)]]
    + [ConfigError("x")],
)
def test_cli_graphs_returns_1(monkeypatch: pytest.MonkeyPatch, outcome: object) -> None:
    """Un grafo fallido o un error esperado dan 1 sin traceback."""
    _fake_build(monkeypatch, outcome)  # type: ignore[arg-type]
    assert eval_cli.main(["stress-graphs"]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["stress-graphs", "--jobs", "0"],
        ["stress-graphs", "--splits", "0"],
        ["stress-graphs", "--methods", "otro"],
        ["stress-graphs", "--only", "otro"],
        ["stress-contrast", "--splits", "1"],
        ["stress-contrast", "--splits", "x"],
        ["stress-contrast", "--methods"],
    ],
)
def test_cli_returns_2(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    """Argumentos invalidos dan 2 sin calcular."""
    built = _fake_build(monkeypatch, [""])
    studied = _fake_study(monkeypatch, ["a"])
    assert eval_cli.main(argv) == 2
    assert built == {} and studied == {}


def test_cli_contrast_ok_and_disagreement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, logs: pytest.LogCaptureFixture
) -> None:
    """Contraste con 0, tabla escrita y aviso si los metodos discrepan."""
    seen = _fake_study(monkeypatch, ["a", "b"])
    assert eval_cli.main(["stress-contrast", "--out-dir", str(tmp_path)]) == 0
    assert seen == {"methods": METHODS, "n_splits": 20, "power_only": False}
    assert (tmp_path / "stress_contrast.csv").is_file()
    assert "discrepan" in logs.text


def test_cli_contrast_power(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, logs: pytest.LogCaptureFixture
) -> None:
    """`--power` registra solo la potencia."""
    seen = _fake_study(monkeypatch, ["a"])
    assert eval_cli.main(["stress-contrast", "--power", "--out-dir", str(tmp_path)]) == 0
    assert seen["power_only"] is True
    assert "Potencia" in logs.text and "Contraste:" not in logs.text


@pytest.mark.parametrize("error", [ValueError, RuntimeError, OSError, MemoryError, ConfigError])
def test_cli_contrast_returns_1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    logs: pytest.LogCaptureFixture,
    error: type,
) -> None:
    """Un error esperado da 1 y dice como generar los grafos."""
    _fake_study(monkeypatch, error("x"))
    assert eval_cli.main(["stress-contrast", "--out-dir", str(tmp_path)]) == 1
    assert "stress-graphs" in logs.text
