"""Recorrido walk-forward comun a todos los modelos: predecir, montar la tabla y guardarla."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import pandas as pd

from miax.models.dataset import target_frame
from miax.models.splits import FoldSplit, walk_forward
from miax.models.task import PREDICTIONS_DIR, build_predictions, prediction_path, save_predictions
from miax.utils.folds import WALK_FORWARD_TESTS
from miax.utils.io import repo_relative
from miax.utils.logging import get_logger

logger = get_logger(__name__)

# Devuelve la tabla ancha (horas de test x monedas del dataset) en retorno log. Ojo:
# `split.dataset` trae tambien el test, asi que se ajusta solo con `fit_times`/`validation_times`.
# `seed` solo etiqueta la tabla y el fichero: con azar, `predict` debe fijar esa misma semilla.
Predictor = Callable[[FoldSplit], pd.DataFrame]


def check_run(
    model: str,
    horizon: str,
    *,
    seed: int = 0,
    tests: Sequence[str] = WALK_FORWARD_TESTS,
    predictions_dir: str | Path = PREDICTIONS_DIR,
    **walk_kwargs: object,
) -> Iterator[FoldSplit]:
    """Valida los argumentos sin cargar datos y devuelve los folds, aun por cargar."""
    if not isinstance(tests, str):
        tests = list(tests)  # se recorre dos veces; la cadena suelta la rechaza `walk_forward`
    splits = walk_forward(horizon, tests=tests, **walk_kwargs)
    for test in tests:
        prediction_path(test, model, horizon, seed, cache_dir=predictions_dir)
    return splits


def run_walk_forward(
    predict: Predictor,
    *,
    model: str,
    horizon: str,
    seed: int = 0,
    tests: Sequence[str] = WALK_FORWARD_TESTS,
    predictions_dir: str | Path = PREDICTIONS_DIR,
    **walk_kwargs: object,
) -> pd.DataFrame:
    """Predice y guarda cada fold con `predict` y devuelve una fila de resumen por fold.

    Los `walk_kwargs` van a `walk_forward` (y de ahi a la carga del dataset).
    """
    splits = check_run(
        model,
        horizon,
        seed=seed,
        tests=tests,
        predictions_dir=predictions_dir,
        **walk_kwargs,
    )
    rows = []
    for split in splits:
        dataset = split.dataset
        # Sin fuga: la respuesta es solo la de las horas de test y no se le pasa a `predict`.
        target = target_frame(dataset, "test")
        pred = predict(split)
        if not isinstance(pred, pd.DataFrame):
            raise ValueError(f"predict debe devolver un DataFrame, no {type(pred).__name__}")  # noqa: TRY004
        table = build_predictions(
            pred, target, fold=dataset.fold, model=model, horizon=horizon, seed=seed
        )
        path = save_predictions(table, cache_dir=predictions_dir)
        n_times, n_symbols = target.shape
        row = {
            "fold": dataset.fold,
            "horizon": horizon,
            "n_symbols": n_symbols,
            "n_times": n_times,
            "n_rows": len(table),
            "missing_true_share": float(table["y_true"].isna().mean()),
            "missing_pred_share": float(table["y_pred"].isna().mean()),
            "path": repo_relative(path),
        }
        rows.append(row)
        logger.info(
            "Fold %s %s %s: %d monedas x %d horas, %.1f %% sin respuesta, %.1f %% sin prediccion",
            row["fold"],
            model,
            horizon,
            n_symbols,
            n_times,
            100 * row["missing_true_share"],
            100 * row["missing_pred_share"],
        )
        # Se libera el fold antes de que el generador cargue el siguiente.
        del split, dataset, target, pred, table
    return pd.DataFrame(rows)
