"""Tests de la CLI de los modelos (MIAX-103): sin cache real ni escrituras en `data/`."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from miax.models import HORIZONS, FoldDataset, load_predictions, predict_martingale
from miax.models import __main__ as cli
from miax.models import splits as splits_module
from miax.utils import io as io_module
from miax.utils.config import ConfigError
from miax.utils.folds import WALK_FORWARD_TESTS
from tests.unit.synthetic_fold import zero_fold


class _ListHandler(logging.Handler):
    """Guarda los registros del logger de la CLI."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Guarda el registro."""
        self.records.append(record)

    @property
    def errors(self) -> list[str]:
        """Mensajes de nivel ERROR o superior."""
        return [r.getMessage() for r in self.records if r.levelno >= logging.ERROR]


@pytest.fixture
def logs() -> Iterator[_ListHandler]:
    """Engancha un handler al logger de la CLI mientras dura el test."""
    handler = _ListHandler()
    cli.logger.addHandler(handler)
    yield handler
    cli.logger.removeHandler(handler)


@pytest.fixture(autouse=True)
def root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Lleva la raiz del repo a una carpeta temporal: ningun test escribe en `data/`."""
    monkeypatch.setattr(io_module, "REPO_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, dict]]:
    """Sustituye `run_walk_forward` y apunta cada llamada."""
    calls: list[tuple[object, dict]] = []

    def fake(predict: object, **kwargs: object) -> pd.DataFrame:
        calls.append((predict, kwargs))
        return pd.DataFrame()

    monkeypatch.setattr(cli, "run_walk_forward", fake)
    return calls


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--horizons", "1h"], ["1h"]),
        (["--horizons", "15m", "5m"], ["15m", "5m"]),
        (["--horizons", "1h", "5m", "1h", "5m"], ["1h", "5m"]),
        ([], list(HORIZONS)),
    ],
)
def test_runs_each_requested_horizon_once(runs: list, argv: list, expected: list) -> None:
    """Codigo 0 y un recorrido por horizonte pedido, en orden y sin repetir."""
    assert cli.main(["martingale", *argv]) == 0
    assert [kwargs["horizon"] for _, kwargs in runs] == expected
    for predict, kwargs in runs:
        assert predict is predict_martingale
        assert kwargs["model"] == "martingale"
        assert kwargs["features"] == ("residual",)
        assert kwargs["tests"] == list(WALK_FORWARD_TESTS)


def test_default_tests_are_twelve(runs: list) -> None:
    """Sin `--tests` van los doce trimestres."""
    assert cli.main(["martingale", "--horizons", "1h"]) == 0
    assert len(runs[0][1]["tests"]) == 12


@pytest.mark.parametrize(
    "values",
    [
        ["2024-01-01,2024-04-01"],
        ["2024-01-01", "2024-04-01"],
        ["2024-01-01, ", "2024-04-01,"],
    ],
)
def test_tests_by_spaces_or_commas(runs: list, values: list) -> None:
    """Los trimestres se separan por espacios o comas."""
    assert cli.main(["martingale", "--horizons", "1h", "--tests", *values]) == 0
    assert runs[0][1]["tests"] == ["2024-01-01", "2024-04-01"]


@pytest.mark.parametrize(
    "argv",
    [
        ["martingale", "--tests", "2026-01-01"],
        ["martingale", "--tests", "2025-10-01,2026-01-01"],
        ["martingale", "--tests", "2024-02-01"],
        ["martingale", "--tests", "no-es-fecha"],
        ["martingale", "--tests", "99999-01-01"],
        ["martingale", "--tests", ","],
        ["martingale", "--tests", "2024-04-01", "2024-01-01"],
        ["martingale", "--horizons", "2h"],
        ["martingale", "--horizons"],
        ["otro"],
        [],
    ],
)
def test_bad_arguments_return_two(runs: list, root: Path, argv: list) -> None:
    """Argumentos no validos dan 2 sin recorrer nada."""
    assert cli.main(argv) == 2
    assert runs == [] and not list(root.rglob("*.parquet"))


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (ValueError("dato malo"), "dato malo"),
        (OSError("disco lleno"), "disco lleno"),
        (RuntimeError("fallo interno"), "fallo interno"),
        (ConfigError("config rota"), "config rota"),
        (MemoryError(), "MemoryError"),
    ],
)
def test_work_errors_return_one_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    logs: _ListHandler,
    capsys: pytest.CaptureFixture[str],
    error: BaseException,
    text: str,
) -> None:
    """Un error esperado del trabajo da 1, se cuenta en el log y no deja traceback."""
    calls: list[str] = []

    def boom(_: object, *, horizon: str, **__: object) -> None:
        calls.append(horizon)
        raise error

    monkeypatch.setattr(cli, "run_walk_forward", boom)
    assert cli.main(["martingale", "--horizons", "1h", "5m"]) == 1
    assert calls == ["1h"]
    assert len(logs.errors) == 1 and text in logs.errors[0]
    assert all(record.exc_info is None for record in logs.records)
    assert "Traceback" not in capsys.readouterr().err


def test_commands_match_subparsers() -> None:
    """Cada subcomando del parser tiene su funcion en el registro, y al reves."""
    actions = cli._build_parser()._actions
    (subparsers,) = [a for a in actions if isinstance(a, argparse._SubParsersAction)]
    assert set(subparsers.choices) == set(cli._COMMANDS)


def test_end_to_end_loads_only_the_residual(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """La CLI carga solo `residual` y deja el fichero en la carpeta de predicciones."""
    calls: list[dict] = []

    def fake(test_start: pd.Timestamp, horizon: str, **kwargs: object) -> FoldDataset:
        calls.append(kwargs)
        return zero_fold(test_start, horizon)

    monkeypatch.setattr(splits_module, "load_fold_dataset", fake)
    assert cli.main(["martingale", "--horizons", "1h", "--tests", "2024-04-01"]) == 0
    assert calls == [{"allow_holdout": False, "features": ("residual",)}]
    path = root / "data/processed/predictions/martingale/1h/2024-04-01-s0.parquet"
    assert (load_predictions(path)["y_pred"] == 0.0).all()
