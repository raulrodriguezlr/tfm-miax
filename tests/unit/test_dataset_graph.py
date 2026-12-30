"""Tests de la union entre el grafo guardado y el dataset de su fold (MIAX-137)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import miax.graph.__main__ as cli
from miax.eval.beta_study import fold_windows
from miax.graph import FoldGraph, build_fold_graph, graph_path, save_fold_graph
from miax.models import FoldDataset, check_graph_matches, load_dataset_graph, splits, walk_forward
from tests.unit.synthetic_fold import step_of

START = pd.Timestamp("2024-04-01", tz="UTC")
TRAIN = pd.Timestamp("2024-03-01", tz="UTC")
DAY = pd.Timedelta(days=1)
SYMBOLS = ("BTCUSDT", "CCCUSDT", "AAAUSDT")


def _dataset(
    horizon: str = "1m",
    symbols: tuple[str, ...] = SYMBOLS,
    train_start: pd.Timestamp = TRAIN,
    test_start: pd.Timestamp = START,
    test_end: pd.Timestamp | None = None,
) -> FoldDataset:
    """Dataset de ceros con las ventanas y monedas pedidas."""
    test_end = test_start + 2 * DAY if test_end is None else test_end
    times = pd.date_range(train_start, test_end, freq=step_of(horizon), inclusive="left")
    return FoldDataset(
        fold=f"{test_start:%Y-%m-%d}",
        horizon=horizon,
        symbols=symbols,
        features=("residual",),
        times=times.as_unit("ms"),
        x=np.zeros((len(times), len(symbols), 1), dtype="float32"),
        y=np.zeros((len(times), len(symbols))),
        train_start=train_start,
        test_start=test_start,
        test_end=test_end,
    )


def _graph(
    method: str = "lead_lag",
    *,
    interval: str | None = None,
    factor: str = "mean",
    symbols: tuple[str, ...] = SYMBOLS,
    test_start: pd.Timestamp = START,
    estimation_start: pd.Timestamp = TRAIN,
    estimation_end: pd.Timestamp = START,
    weight: float = 0.5,
) -> FoldGraph:
    """Grafo de una arista con los campos pedidos."""
    edges = pd.DataFrame(
        {
            "source": [symbols[0]],
            "target": [symbols[1]],
            "lag": [1],
            "weight": [weight],
            "corr": [weight],
            "sign": [1],
        }
    )
    return build_fold_graph(
        edges,
        symbols,
        test_start=test_start,
        estimation_start=estimation_start,
        estimation_end=estimation_end,
        factor=factor,
        method=method,
        interval=interval or {"lead_lag": "1m", "pcmci": "5m"}[method],
    )


def _expected_path(cache: Path, method: str = "lead_lag", factor: str = "mean") -> Path:
    """La ruta donde `load_dataset_graph` busca el grafo del primer trimestre."""
    interval = {"lead_lag": "1m", "pcmci": "5m"}[method]
    return graph_path(START, method=method, interval=interval, factor=factor, cache_dir=cache)


def _plant(graph: FoldGraph, cache: Path, method: str = "lead_lag") -> None:
    """Guarda `graph` y lo mueve a la ruta que corresponde al dataset."""
    saved = save_fold_graph(graph, cache_dir=cache / "origin")
    target = _expected_path(cache, method)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(saved, target)


@pytest.mark.parametrize(
    ("horizon", "method"), [("1m", "lead_lag"), ("5m", "pcmci"), ("15m", "pcmci"), ("1h", "pcmci")]
)
def test_loads_the_graph_of_the_horizon_and_the_other_on_request(
    tmp_path: Path, horizon: str, method: str
) -> None:
    """Sin `method` sale el del horizonte; pidiendolo, el otro."""
    save_fold_graph(_graph("lead_lag"), cache_dir=tmp_path)
    save_fold_graph(_graph("pcmci"), cache_dir=tmp_path)
    dataset = _dataset(horizon)
    assert load_dataset_graph(dataset, cache_dir=tmp_path).method == method
    other = "pcmci" if method == "lead_lag" else "lead_lag"
    assert load_dataset_graph(dataset, method=other, cache_dir=tmp_path).method == other


@pytest.mark.parametrize(
    ("horizon", "command"), [("1m", "correlation-folds"), ("5m", "causal-folds")]
)
def test_missing_file_says_the_exact_command(tmp_path: Path, horizon: str, command: str) -> None:
    """Sin fichero, `FileNotFoundError` con el comando y la fecha."""
    with pytest.raises(FileNotFoundError) as error:
        load_dataset_graph(_dataset(horizon), cache_dir=tmp_path)
    assert f"generalo con `python -m miax.graph {command} --tests 2024-04-01`" in str(error.value)
    assert cli._build_parser().parse_args([command, "--tests", "2024-04-01"]).command == command


def test_missing_file_with_other_factor_promises_nothing(tmp_path: Path) -> None:
    """Con otro factor el mensaje no promete un comando que lo genere."""
    with pytest.raises(FileNotFoundError) as error:
        load_dataset_graph(_dataset(), factor="pca", cache_dir=tmp_path)
    message = str(error.value)
    assert "ningun comando genera el factor 'pca'" in message
    assert "generalo con" not in message


def test_unknown_method_raises(tmp_path: Path) -> None:
    """Un metodo desconocido es un `ValueError`."""
    with pytest.raises(ValueError, match="method"):
        load_dataset_graph(_dataset(), method="granger", cache_dir=tmp_path)


def _problems(error: pytest.ExceptionInfo[ValueError]) -> list[str]:
    """Las discrepancias listadas en el mensaje."""
    return str(error.value).split("\n- ")[1:]


@pytest.mark.parametrize(
    ("changes", "needle"),
    [
        # Solo cambia el trimestre declarado; la ventana es la del dataset.
        ({"test_start": START + 91 * DAY}, "test_start"),
        ({"estimation_start": TRAIN - 30 * DAY}, "estimation_start"),
        ({"estimation_start": TRAIN + 10 * DAY}, "estimation_start"),
        ({"estimation_end": START - DAY}, "estimation_end"),
        ({"symbols": SYMBOLS[:2]}, "faltan ['AAAUSDT'], sobran []"),
        ({"symbols": (*SYMBOLS, "XXXUSDT")}, "faltan [], sobran ['XXXUSDT']"),
        ({"symbols": SYMBOLS[::-1]}, "otro orden"),
        ({"method": "pcmci", "interval": "1m"}, "method 'pcmci'"),
        ({"interval": "5m"}, "interval '5m'"),
        ({"factor": "pca"}, "factor 'pca'"),
    ],
)
def test_each_mismatch_is_rejected_alone(tmp_path: Path, changes: dict, needle: str) -> None:
    """Un fichero en la ruta correcta con una sola discrepancia se rechaza por ella."""
    _plant(_graph(**changes), tmp_path)
    with pytest.raises(ValueError, match="no es el del fold 2024-04-01") as error:
        load_dataset_graph(_dataset(), cache_dir=tmp_path)
    assert len(_problems(error)) == 1
    assert needle in _problems(error)[0]


def test_several_mismatches_come_in_one_error(tmp_path: Path) -> None:
    """Varias discrepancias salen juntas en un solo error."""
    graph = _graph(
        "pcmci",
        factor="pca",
        symbols=SYMBOLS[::-1],
        test_start=START + 91 * DAY,
        estimation_start=TRAIN - DAY,
        estimation_end=START - DAY,
    )
    _plant(graph, tmp_path)
    with pytest.raises(ValueError) as error:
        load_dataset_graph(_dataset(), cache_dir=tmp_path)
    found = [problem.split()[0] for problem in _problems(error)]
    assert found == [
        "test_start",
        "estimation_start",
        "estimation_end",
        "monedas",
        "method",
        "interval",
        "factor",
    ]


def test_check_without_requests_only_looks_at_the_dataset() -> None:
    """Sin `method`, `interval` ni `factor` cualquier grafo del fold vale."""
    check_graph_matches(_graph("pcmci", factor="pca"), _dataset())


def test_walk_forward_gives_each_split_its_own_quarter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """En el bucle cada split recibe el grafo de su trimestre y nunca el de otro."""
    tests = ["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"]

    def fake(start: pd.Timestamp, horizon: str, **kwargs: object) -> FoldDataset:
        train_start, test_start, test_end = fold_windows(start)
        return _dataset(horizon, train_start=train_start, test_start=test_start, test_end=test_end)

    monkeypatch.setattr(splits, "load_fold_dataset", fake)
    marks = {}
    for k, text in enumerate(tests):
        train_start, test_start, _ = fold_windows(pd.Timestamp(text, tz="UTC"))
        marks[test_start] = 0.1 * (k + 1)
        graph = _graph(
            "pcmci",
            test_start=test_start,
            estimation_start=train_start,
            estimation_end=test_start,
            weight=marks[test_start],
        )
        save_fold_graph(graph, cache_dir=tmp_path)
    seen = []
    for split in walk_forward("1h", tests=tests):
        graph = load_dataset_graph(split.dataset, cache_dir=tmp_path)
        assert graph.test_start == split.dataset.test_start
        assert graph.estimation_start == split.dataset.train_start
        assert graph.estimation_end <= split.test_times.min()
        assert graph.weight[0, 1] == pytest.approx(marks[split.dataset.test_start])
        seen.append(split.dataset.fold)
        del split
    assert seen == tests
    # El fichero de un trimestre copiado sobre el de otro se rechaza.
    paths = [
        graph_path(
            pd.Timestamp(t, tz="UTC"),
            method="pcmci",
            interval="5m",
            factor="mean",
            cache_dir=tmp_path,
        )
        for t in tests
    ]
    shutil.copy(paths[1], paths[0])
    split = next(walk_forward("1h", tests=tests))
    with pytest.raises(ValueError, match="test_start"):
        load_dataset_graph(split.dataset, cache_dir=tmp_path)
