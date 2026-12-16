"""Secuencia de grafos por ventana deslizante (MIAX-091), sin red y con datos sinteticos."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.eval import __main__ as eval_cli
from miax.eval import graph_windows
from miax.eval.graph_windows import (
    WindowSequence,
    WindowSkipped,
    _quarter_bounds,
    estimate_window_graph,
    graph_sequence,
    load_graph_sequence,
    load_window_returns,
    window_ends,
    windows_dir,
)
from miax.features.factor_mean import MeanFactor
from miax.features.panel import Panel
from miax.graph import GRAPH_DIR, save_fold_graph, validate_fold_graph
from tests.unit.leakage import perturb_after

# Diseno de los datos y de la cota (ajustado tras observar resultados, no fijado de antemano):
# - La primera version usaba 6 monedas y coef 0,6 y salieron 11 aristas: con la media como factor,
#   B(t) arrastra coef * A(t-2) a la media y los residuos de las demas heredan -coef/N de A(t-2).
#   Con N=20 y coef 0,3 ese arrastre es ~0,015 (~1,2 errores tipicos, no significativo).
# - Enlace A -> B con coef 0,3 a retardo 2 y ruido N(0,1): corr ~0,29 con ~5.800 filas por ventana
#   (error tipico ~0,013), muy por encima del nulo: sale en las 3 ventanas.
# - Resto de pares: ruido blanco independiente. El nulo es agrupado (`pooled`) con n_shifts=99 y BH
#   a 0,05 acota P(alguna arista falsa por ventana) por ~0,05.
# - MAX_FALSE_EDGES = 3 es una cota de REGRESION (aristas falsas en las 3 ventanas juntas), no una
#   cota teorica: no se aprieta a <= 1 por ventana porque eso exigiria iterar sobre resultados.
MAX_FALSE_EDGES = 3
WINDOW_DAYS = 4
STEP_DAYS = 2
LAG = 2
COEF = 0.3
N_COINS = 20
START = pd.Timestamp("2025-01-01", tz="UTC")
END = pd.Timestamp("2025-01-09", tz="UTC")
KW = {"n_shifts": 99, "min_shift_rows": 1440, "min_obs": 1000}


def _returns(seed: int = 3, days: int = 14, link: bool = True) -> pd.DataFrame:
    """N_COINS monedas de ruido N(0,1) por minuto con A -> B a retardo 2 si `link`."""
    rng = np.random.default_rng(seed)
    n = days * 1440
    x = rng.standard_normal((n, N_COINS))
    if link:
        x[LAG:, 1] += COEF * x[:-LAG, 0]
    index = pd.date_range(START, periods=n, freq="min")
    return pd.DataFrame(x, index=index, columns=[chr(ord("A") + i) for i in range(N_COINS)])


def _sequence(data: pd.DataFrame, **kwargs: object) -> WindowSequence:
    """Secuencia de prueba con un cargador que devuelve siempre `data` entero (con futuro)."""
    return graph_sequence(
        START,
        END,
        window_days=WINDOW_DAYS,
        step_days=STEP_DAYS,
        loader=lambda fin: data,
        **KW,
        **kwargs,
    )


def test_window_ends_grid() -> None:
    """Primer fin = start + ventana, paso fijo, y el ultimo fin no pasa de `end` (inclusive)."""
    ends = window_ends(START, END, window_days=WINDOW_DAYS, step_days=STEP_DAYS)
    expected = ["2025-01-05", "2025-01-07", "2025-01-09"]
    assert [f"{e:%Y-%m-%d}" for e in ends] == expected
    # Paso distinto: el paso se respeta (y no se ignora).
    assert len(window_ends(START, END, window_days=WINDOW_DAYS, step_days=4)) == 2
    # Rango demasiado corto para una ventana: lista vacia, no error.
    assert window_ends(START, START + pd.Timedelta(days=3), window_days=WINDOW_DAYS) == []
    default = window_ends(START, pd.Timestamp("2025-07-01", tz="UTC"))
    assert default[0] == START + pd.Timedelta(days=90)
    assert default[1] - default[0] == pd.Timedelta(days=30)


def test_window_ends_errors() -> None:
    """Entradas sin zona, no UTC, no medianoche o con dias < 1 dan ValueError."""
    naive = pd.Timestamp("2025-01-01")
    with pytest.raises(ValueError, match="UTC"):
        window_ends(naive, END)
    with pytest.raises(ValueError, match="UTC"):
        window_ends(START, pd.Timestamp("2025-02-01", tz="Europe/Madrid"))
    with pytest.raises(ValueError, match="medianoche"):
        window_ends(START + pd.Timedelta(hours=3), END)
    for bad in ({"window_days": 0}, {"step_days": 0}):
        with pytest.raises(ValueError, match=">= 1"):
            window_ends(START, END, **bad)


def test_every_window_recovers_injected_link() -> None:
    """Cada ventana tiene la arista A -> B con retardo 2 y signo +, y casi nada mas."""
    result = _sequence(_returns())
    assert len(result.graphs) == 3 and result.skipped == []
    false_edges = 0
    for graph in result.graphs:
        edges = graph.to_edges()
        link = edges[(edges["source"] == "A") & (edges["target"] == "B")]
        assert len(link) == 1
        assert int(link["lag"].iloc[0]) == LAG and int(link["sign"].iloc[0]) == 1
        false_edges += len(edges) - 1
    assert false_edges <= MAX_FALSE_EDGES


def test_noise_has_no_edges_beyond_bound() -> None:
    """Con ruido puro, las aristas de las 3 ventanas juntas no pasan de la cota."""
    result = _sequence(_returns(seed=5, link=False))
    assert len(result.graphs) == 3
    assert sum(g.n_edges for g in result.graphs) <= MAX_FALSE_EDGES


def test_contract_and_window_bounds() -> None:
    """Cada grafo pasa el validador y usa test_start == estimation_end == fin."""
    ends = window_ends(START, END, window_days=WINDOW_DAYS, step_days=STEP_DAYS)
    result = _sequence(_returns())
    assert [g.test_start for g in result.graphs] == ends
    for graph, fin in zip(result.graphs, ends, strict=True):
        validate_fold_graph(graph)
        assert graph.test_start == graph.estimation_end == fin
        assert graph.estimation_start == fin - pd.Timedelta(days=WINDOW_DAYS)
        assert graph.factor == "mean"
        assert graph.params["engine"] == "fft"
        assert graph.params["window_days"] == WINDOW_DAYS
        assert graph.params["step_days"] == STEP_DAYS
        assert graph.params["max_in_degree"] == 8 and graph.params["min_abs_corr"] == 0.010


def _same_graph(a, b) -> bool:  # noqa: ANN001
    """Igualdad exacta de matrices, simbolos y fechas de dos grafos."""
    return (
        a.symbols == b.symbols
        and np.array_equal(a.weight, b.weight)
        and np.array_equal(a.corr, b.corr)
        and np.array_equal(a.lag, b.lag)
        and (a.test_start, a.estimation_start, a.estimation_end)
        == (b.test_start, b.estimation_start, b.estimation_end)
    )


def test_no_lookahead_from_fin() -> None:
    """Perturbar los retornos desde `fin` no cambia el grafo de esa ventana ni los anteriores."""
    data = _returns()
    base = _sequence(data)
    for k in (0, 1):
        cut = base.graphs[k].test_start
        # perturb_after cambia todas las filas >= cut, incluida la fila `fin` exacta.
        changed = _sequence(perturb_after(data, cut))
        assert len(changed.graphs) == len(base.graphs)
        for j in range(k + 1):
            assert _same_graph(base.graphs[j], changed.graphs[j]), (k, j)


def test_window_alone_equals_window_in_sequence() -> None:
    """La ventana k calculada sola es identica a la de la secuencia (no depende de las demas)."""
    data = _returns()
    base = _sequence(data)
    k = 1
    fin = base.graphs[k].test_start
    alone = graph_sequence(
        fin - pd.Timedelta(days=WINDOW_DAYS),
        fin,
        window_days=WINDOW_DAYS,
        step_days=STEP_DAYS,
        loader=lambda f: data,
        **KW,
    )
    assert len(alone.graphs) == 1
    assert _same_graph(base.graphs[k], alone.graphs[0])


def test_estimate_ignores_rows_from_fin() -> None:
    """`estimate_window_graph` corta en `fin` aunque el cargador entregue filas posteriores."""
    data = _returns()
    fin = pd.Timestamp("2025-01-09", tz="UTC")
    kw = {**KW, "window_days": WINDOW_DAYS}
    whole = estimate_window_graph(data, fin, **kw)
    cut = estimate_window_graph(data[data.index < fin], fin, **kw)
    assert _same_graph(whole, cut)


def test_impossible_windows_are_skipped() -> None:
    """Ventanas sin monedas suficientes, con ajuste fallido o con error de carga van a `skipped`."""
    data = _returns()
    last = pd.Timestamp("2025-01-13", tz="UTC")
    ends = window_ends(START, last, window_days=WINDOW_DAYS, step_days=STEP_DAYS)
    assert len(ends) == 5

    def loader(fin: pd.Timestamp) -> pd.DataFrame:
        if fin == ends[1]:
            return data[["A"]]  # una sola moneda
        if fin == ends[2]:
            return pd.DataFrame(np.nan, index=data.index, columns=data.columns)  # todo NaN
        if fin == ends[3]:
            raise WindowSkipped("sin datos en la cache")
        return data

    result = graph_sequence(
        START, last, window_days=WINDOW_DAYS, step_days=STEP_DAYS, loader=loader, **KW
    )
    assert [g.test_start for g in result.graphs] == [ends[0], ends[4]]
    assert [fin for fin, _ in result.skipped] == [ends[1], ends[2], ends[3]]
    assert all(reason for _, reason in result.skipped)
    # Nada de grafos vacios fingidos ni NaN convertido en 0: los que quedan tienen su arista.
    assert all(g.n_edges >= 1 and np.isfinite(g.weight).all() for g in result.graphs)


def test_too_few_minutes_is_skipped() -> None:
    """Una ventana con menos de `min_obs` minutos utiles se salta, no da un grafo vacio."""
    data = _returns().iloc[:700]
    result = graph_sequence(
        START,
        START + pd.Timedelta(days=WINDOW_DAYS),
        window_days=WINDOW_DAYS,
        step_days=STEP_DAYS,
        loader=lambda fin: data,
        **KW,
    )
    assert result.graphs == [] and len(result.skipped) == 1


def test_save_and_reload_sequence_exact_and_sorted(tmp_path) -> None:  # noqa: ANN001
    """Guardar y recargar da los mismos grafos, exactos y ordenados por fin."""
    result = _sequence(_returns(), save_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == [
        f"fold-2025-01-{day:02d}.npz" for day in (5, 7, 9)
    ]
    back = load_graph_sequence(tmp_path)
    assert len(back) == len(result.graphs)
    for saved, loaded in zip(result.graphs, back, strict=True):
        assert _same_graph(saved, loaded)
    assert [g.test_start for g in back] == sorted(g.test_start for g in back)
    with pytest.raises(ValueError, match="no existe"):
        load_graph_sequence(tmp_path / "otra")


def test_windows_dir_differs_from_folds_dir() -> None:
    """La carpeta por defecto de la secuencia no es la de los folds y lleva ventana y paso."""
    assert windows_dir() != GRAPH_DIR
    assert windows_dir() == f"{GRAPH_DIR}/windows-w90-s30"
    assert windows_dir(60, 15).endswith("windows-w60-s15")


def _patch_pipeline(monkeypatch: pytest.MonkeyPatch, data: pd.DataFrame) -> None:
    """Sustituye universo y cargador reales por datos sinteticos (sin cache ni red)."""
    monkeypatch.setattr(graph_windows, "load_universe", lambda: pd.DataFrame())
    monkeypatch.setattr(graph_windows, "load_window_returns", lambda fin, **kw: data)


def test_cli_exit_codes(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # noqa: ANN001
    """0 si hay grafos, 2 con argumentos invalidos o sin ventanas, 1 si falla o no sale ninguno."""
    _patch_pipeline(monkeypatch, _returns())
    base = ["graph-windows", "--start", "2025-01-01", "--end", "2025-01-15"]
    small = ["--window-days", str(WINDOW_DAYS), "--step-days", "4", "--out", str(tmp_path)]
    assert eval_cli.main([*base, *small]) == 0
    assert len(list(tmp_path.glob("fold-*.npz"))) == 3
    # Argumentos invalidos: fecha mal escrita, ventana 0, sin zona/medianoche, rango sin ventana.
    assert eval_cli.main(["graph-windows", "--start", "2025-01-01"]) == 2
    assert eval_cli.main(["graph-windows", "--start", "hoy", "--end", "2025-01-15"]) == 2
    assert eval_cli.main([*base, "--window-days", "0"]) == 2
    assert eval_cli.main([*base, "--window-days", "40"]) == 2
    # Fallo del trabajo: el cargador falla en todas las ventanas.
    monkeypatch.setattr(
        graph_windows,
        "load_window_returns",
        lambda fin, **kw: (_ for _ in ()).throw(WindowSkipped("sin cache")),
    )
    assert eval_cli.main([*base, *small]) == 1


# --- Errores: solo la falta de datos se salta; lo demas se propaga ---


@pytest.mark.parametrize(
    "bad",
    [
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"fdr_method": "xx"},
        {"engine": "gpu"},
        {"max_lag": 0},
        {"n_shifts": 0},
        {"min_shift_rows": 3},
        {"min_abs_corr": -1.0},
        {"max_in_degree": 0},
    ],
)
def test_invalid_parameters_propagate_not_skipped(bad: dict[str, object]) -> None:
    """Un parametro invalido lanza ValueError antes del bucle y no acaba en `skipped`."""
    calls: list[pd.Timestamp] = []

    def loader(fin: pd.Timestamp) -> pd.DataFrame:
        calls.append(fin)
        return _returns()

    kwargs = {**KW, **bad}
    with pytest.raises(ValueError) as info:
        graph_sequence(
            START, END, window_days=WINDOW_DAYS, step_days=STEP_DAYS, loader=loader, **kwargs
        )
    assert not isinstance(info.value, WindowSkipped)
    assert calls == []  # se valida una vez antes de cargar nada


def test_loader_value_error_propagates() -> None:
    """Un ValueError del cargador que no es `WindowSkipped` no se traga."""

    def loader(fin: pd.Timestamp) -> pd.DataFrame:
        raise ValueError("fallo inesperado")

    with pytest.raises(ValueError, match="inesperado"):
        graph_sequence(
            START, END, window_days=WINDOW_DAYS, step_days=STEP_DAYS, loader=loader, **KW
        )


def test_validator_errors_are_not_swallowed(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # noqa: ANN001
    """Un fallo de `build_fold_graph` o del validador al guardar se propaga, no se salta."""
    data = _returns()
    real_build = graph_windows.build_fold_graph

    def broken_build(*args: object, **kwargs: object) -> object:
        raise ValueError("contrato roto")

    monkeypatch.setattr(graph_windows, "build_fold_graph", broken_build)
    with pytest.raises(ValueError, match="contrato roto"):
        _sequence(data)
    monkeypatch.setattr(graph_windows, "build_fold_graph", real_build)

    def broken_save(*args: object, **kwargs: object) -> object:
        raise ValueError("validador")

    monkeypatch.setattr(graph_windows, "save_fold_graph", broken_save)
    with pytest.raises(ValueError, match="validador"):
        _sequence(data, save_dir=tmp_path)


class _FailingFactor(MeanFactor):
    """Factor cuyo ajuste falla de verdad (ValueError en `fit`), no un `NaN` en los datos."""

    def fit(self, returns: pd.DataFrame) -> _FailingFactor:
        raise ValueError("sin ajuste posible")


def test_real_factor_fit_failure_is_skipped_with_reason() -> None:
    """Un ajuste del factor que falla (`n_failed`) salta la ventana y dice el motivo."""
    result = _sequence(_returns(), make_model=_FailingFactor)
    assert result.graphs == []
    assert [fin for fin, _ in result.skipped] == window_ends(
        START, END, window_days=WINDOW_DAYS, step_days=STEP_DAYS
    )
    assert all("ajuste del factor" in reason for _, reason in result.skipped)


def test_too_few_rows_for_null_shifts_is_skipped() -> None:
    """Pocas filas para los desfases del nulo es falta de datos: ventana saltada, no error."""
    result = graph_sequence(
        START,
        END,
        window_days=WINDOW_DAYS,
        step_days=STEP_DAYS,
        loader=lambda fin: _returns(),
        **{**KW, "min_shift_rows": 2850},
    )
    assert result.graphs == [] and len(result.skipped) == 3
    assert all("desfases" in reason for _, reason in result.skipped)


# --- Trimestres y carga de una ventana ---


@pytest.mark.parametrize(
    ("moment", "start", "end"),
    [
        ("2024-12-31", "2024-10-01", "2025-01-01"),  # cambio de ano
        ("2025-01-01", "2025-01-01", "2025-04-01"),  # 1 de enero
        ("2025-04-01", "2025-04-01", "2025-07-01"),  # 1 de abril: empieza T2, no acaba T1
        ("2025-05-17", "2025-04-01", "2025-07-01"),  # mitad de trimestre
        ("2025-12-31", "2025-10-01", "2026-01-01"),  # ultimo dia del ano
        ("2024-02-29", "2024-01-01", "2024-04-01"),  # bisiesto
    ],
)
def test_quarter_bounds(moment: str, start: str, end: str) -> None:
    """El trimestre natural que contiene la fecha, con su inicio y el del siguiente (UTC)."""
    got = _quarter_bounds(pd.Timestamp(moment, tz="UTC"))
    assert got == (pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"))


def _universe() -> pd.DataFrame:
    """Universo sintetico: T1 con A, B, C y T2 con X, Y, Z."""
    rows = []
    for symbols, begin, finish in (
        ("ABC", "2025-01-01", "2025-04-01"),
        ("XYZ", "2025-04-01", "2025-07-01"),
    ):
        for symbol in symbols:
            rows.append(
                {
                    "symbol": symbol,
                    "period_start": pd.Timestamp(begin, tz="UTC"),
                    "period_end": pd.Timestamp(finish, tz="UTC"),
                }
            )
    return pd.DataFrame(rows)


FUTURE_MARK = 999.0


def _fake_cached_panel(calls: list[dict[str, object]], poor: str | None = None):  # noqa: ANN202
    """`cached_panel` falso: devuelve filas tambien posteriores a `end_ms` (marcadas con 999)."""

    def fake(symbols, interval, start_ms, end_ms, **kwargs):  # noqa: ANN001, ANN003, ANN202
        calls.append({"symbols": list(symbols), "start_ms": start_ms, "end_ms": end_ms, **kwargs})
        begin = pd.Timestamp(start_ms, unit="ms", tz="UTC") - pd.Timedelta(days=1)
        finish = pd.Timestamp(end_ms, unit="ms", tz="UTC") + pd.Timedelta(days=1)
        index = pd.date_range(begin, finish, freq="min", inclusive="left")
        values = np.where(index >= pd.Timestamp(end_ms, unit="ms", tz="UTC"), FUTURE_MARK, 0.01)
        returns = pd.DataFrame(
            np.repeat(values[:, None], len(symbols), axis=1), index=index, columns=list(symbols)
        )
        valid = pd.DataFrame(True, index=index, columns=list(symbols))
        if poor is not None and poor in symbols:
            # Solo valida la fila del futuro y un 30 % de la ventana: debe quedar fuera (< 50 %).
            window = (index >= pd.Timestamp(start_ms, unit="ms", tz="UTC")) & (
                index < pd.Timestamp(end_ms, unit="ms", tz="UTC")
            )
            positions = np.flatnonzero(window)
            valid.loc[:, poor] = False
            valid.iloc[positions[: int(len(positions) * 0.3)], valid.columns.get_loc(poor)] = True
            valid.loc[index >= pd.Timestamp(end_ms, unit="ms", tz="UTC"), poor] = True
        return Panel(features={"return": returns}, valid=valid, interval="1m", symbols=symbols)

    return fake


def test_load_window_returns_uses_quarter_of_fin_and_cuts_at_fin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`fin` = 1 abril usa el trimestre T2, pide [fin - w, fin) y no devuelve filas >= fin."""
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(graph_windows, "cached_panel", _fake_cached_panel(calls, poor="Z"))
    fin = pd.Timestamp("2025-04-01", tz="UTC")
    out = load_window_returns(fin, universe=_universe(), window_days=2)
    assert calls[0]["symbols"] == ["X", "Y", "Z"]  # T2, no T1 aunque la ventana este en marzo
    assert calls[0]["start_ms"] == int((fin - pd.Timedelta(days=2)).timestamp() * 1000)
    assert calls[0]["end_ms"] == int(fin.timestamp() * 1000)
    assert list(out.columns) == ["X", "Y"]  # Z (30 % valido) fuera por el filtro del 50 %
    assert out.index.min() == fin - pd.Timedelta(days=2)
    assert out.index.max() == fin - pd.Timedelta(minutes=1)
    assert (out != FUTURE_MARK).all().all()


def test_load_window_returns_previous_day_uses_previous_quarter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Un `fin` un dia antes (31 marzo) usa el trimestre T1."""
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(graph_windows, "cached_panel", _fake_cached_panel(calls))
    out = load_window_returns(
        pd.Timestamp("2025-03-31", tz="UTC"), universe=_universe(), window_days=1
    )
    assert calls[0]["symbols"] == ["A", "B", "C"] and list(out.columns) == ["A", "B", "C"]


def test_load_window_returns_quarter_without_universe_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Un `fin` en un trimestre fuera del universo da `WindowSkipped`, sin tocar la cache."""
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(graph_windows, "cached_panel", _fake_cached_panel(calls))
    with pytest.raises(WindowSkipped, match="universo"):
        load_window_returns(pd.Timestamp("2025-08-01", tz="UTC"), universe=_universe())
    assert calls == []
    with pytest.raises(ValueError, match="window_days"):
        load_window_returns(
            pd.Timestamp("2025-04-01", tz="UTC"), universe=_universe(), window_days=0
        )


# --- Guardado: colisiones, orden y delegacion ---


def test_save_dir_with_other_window_params_is_refused(tmp_path) -> None:  # noqa: ANN001
    """Una carpeta con grafos de otra ventana, de otro paso o sin ventana no se mezcla."""
    first = _sequence(_returns(), save_dir=tmp_path)
    assert len(first.graphs) == 3
    _sequence(_returns(), save_dir=tmp_path)  # repetir con los mismos parametros: vale
    with pytest.raises(ValueError, match="no es de una secuencia"):
        graph_sequence(
            START,
            END,
            window_days=WINDOW_DAYS - 1,
            step_days=STEP_DAYS,
            loader=lambda fin: _returns(),
            save_dir=tmp_path,
            **KW,
        )
    with pytest.raises(ValueError, match="no es de una secuencia"):
        graph_sequence(
            START,
            END,
            window_days=WINDOW_DAYS,
            step_days=1,
            loader=lambda fin: _returns(),
            save_dir=tmp_path,
            **KW,
        )
    # Un fichero que no es de ventana (sin window_days en sus params) tambien se rechaza.
    other = tmp_path / "otra"
    save_fold_graph(dataclasses.replace(first.graphs[0], params={"alpha": 0.05}), cache_dir=other)
    with pytest.raises(ValueError, match="no es de una secuencia"):
        _sequence(_returns(), save_dir=other)


def test_load_sequence_requires_homogeneous_window_days(tmp_path) -> None:  # noqa: ANN001
    """`load_graph_sequence` falla si falta `window_days` o hay ventanas distintas mezcladas."""
    graphs = _sequence(_returns()).graphs
    mixed = tmp_path / "mixed"
    save_fold_graph(graphs[0], cache_dir=mixed)
    save_fold_graph(
        dataclasses.replace(graphs[1], params={**graphs[1].params, "window_days": 9}),
        cache_dir=mixed,
    )
    with pytest.raises(ValueError, match="window_days"):
        load_graph_sequence(mixed)
    missing = tmp_path / "missing"
    save_fold_graph(dataclasses.replace(graphs[0], params={"alpha": 0.05}), cache_dir=missing)
    with pytest.raises(ValueError, match="window_days"):
        load_graph_sequence(missing)


def test_load_sequence_sorts_by_test_start_not_by_file_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,  # noqa: ANN001
) -> None:
    """El orden sale de `test_start` aunque el listado de ficheros venga al reves."""
    _sequence(_returns(), save_dir=tmp_path)
    real_glob = Path.glob
    monkeypatch.setattr(
        Path, "glob", lambda self, pattern: iter(sorted(real_glob(self, pattern), reverse=True))
    )
    assert next(p.name for p in tmp_path.glob("fold-*.npz")) == "fold-2025-01-09.npz"
    back = load_graph_sequence(tmp_path)
    assert [g.test_start for g in back] == sorted(g.test_start for g in back)
    assert back[0].test_start == pd.Timestamp("2025-01-05", tz="UTC")


@pytest.mark.parametrize("engine", ["fft", "direct"])
def test_engine_is_passed_to_returns_edges(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    """`engine` llega de verdad a `returns_edges` (fft y direct dan los mismos p)."""
    seen: list[dict[str, object]] = []
    real = graph_windows.returns_edges

    def spy(residuals: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
        seen.append(kwargs)
        return real(residuals, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(graph_windows, "returns_edges", spy)
    fin = pd.Timestamp("2025-01-05", tz="UTC")
    estimate_window_graph(_returns(), fin, window_days=WINDOW_DAYS, engine=engine, **KW)
    assert [call["engine"] for call in seen] == [engine]


def test_cli_without_out_uses_windows_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin `--out`, el CLI guarda en `windows_dir(window, step)`, distinta de la de los folds."""
    seen: dict[str, object] = {}

    def fake_sequence(*args: object, **kwargs: object) -> WindowSequence:
        seen.update(kwargs)
        return WindowSequence([object()], [])  # type: ignore[list-item]

    monkeypatch.setattr(eval_cli, "graph_sequence", fake_sequence)
    base = ["graph-windows", "--start", "2025-01-01", "--end", "2025-01-15"]
    assert eval_cli.main([*base, "--window-days", "4", "--step-days", "3"]) == 0
    assert seen["save_dir"] == windows_dir(4, 3) != GRAPH_DIR
    assert eval_cli.main([*base, "--window-days", "4", "--out", "x/y"]) == 0
    assert seen["save_dir"] == "x/y"


# Cotas de los tests de NaN (D-02: NaN nunca 0), razonadas antes de ver resultados:
# - Con NaN en A y B al 30 % independientes, el par (A(t-2), B(t)) completo conserva ~49 % de las
#   ~5.700 filas (~2.800 pares): error tipico de corr ~0,019 alrededor de ~0,29.
# - Si los NaN se rellenaran con 0, cov se multiplica por ~0,7^2 y las desviaciones por ~0,7 cada
#   una: corr ~0,29 * 0,7 ~ 0,20. Con tolerancia 0,05 (~2,6 errores tipicos) el grafo correcto
#   pasa y el rellenado queda a ~0,09 de distancia, fuera de la cota.
NAN_SHARE = 0.3
CORR_TOL = 0.05


def test_nan_gaps_are_not_filled_with_zero_in_estimate() -> None:
    """Con huecos NaN en A y B la correlacion de A -> B sigue siendo la de los pares completos."""
    data = _returns()
    rng = np.random.default_rng(11)
    for col in ("A", "B"):
        data.loc[rng.random(len(data)) < NAN_SHARE, col] = np.nan
    fin = START + pd.Timedelta(days=WINDOW_DAYS)
    graph = estimate_window_graph(data, fin, window_days=WINDOW_DAYS, **KW)
    edges = graph.to_edges()
    link = edges[(edges["source"] == "A") & (edges["target"] == "B")]
    assert len(link) == 1 and int(link["lag"].iloc[0]) == LAG
    i, j = graph.symbols.index("A"), graph.symbols.index("B")
    assert abs(abs(graph.corr[i, j]) - COEF / np.sqrt(1 + COEF**2)) < CORR_TOL
    assert abs(graph.corr[i, j]) > 0.29 - CORR_TOL  # con ceros bajaria a ~0,20


def test_minutes_with_nan_do_not_count_for_min_obs() -> None:
    """Una moneda con menos de `min_obs` minutos validos deja la ventana en skipped (no en 0)."""
    data = _returns()[["A", "B", "C"]].copy()
    data.loc[data.index[700:], "B"] = np.nan  # B solo tiene 700 minutos < min_obs = 1000
    data["C"] = np.nan  # C sin datos: el conteo de minutos con >= 2 monedas es el de A y B
    fin = START + pd.Timedelta(days=WINDOW_DAYS)
    with pytest.raises(WindowSkipped):
        estimate_window_graph(data, fin, window_days=WINDOW_DAYS, **KW)


def test_load_window_returns_keeps_nan_as_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Los NaN de `return` del panel salen como NaN, no como 0."""
    base = _fake_cached_panel([])

    def fake(symbols, interval, start_ms, end_ms, **kwargs):  # noqa: ANN001, ANN003, ANN202
        panel = base(symbols, interval, start_ms, end_ms, **kwargs)
        returns = panel.features["return"].copy()
        returns.iloc[::10, 0] = np.nan  # 10 % de huecos: la moneda sigue pasando el filtro del 50 %
        return Panel(
            features={"return": returns}, valid=panel.valid, interval="1m", symbols=symbols
        )

    monkeypatch.setattr(graph_windows, "cached_panel", fake)
    out = load_window_returns(
        pd.Timestamp("2025-03-31", tz="UTC"), universe=_universe(), window_days=1
    )
    assert out.iloc[:, 0].isna().sum() > 0
    assert not out.iloc[:, 1:].isna().any().any()
