"""Pesos de cartera a partir de predicciones sinteticas (MIAX-143)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from miax.eval import SCHEMES, signal_to_weights
from miax.models import build_predictions, decision_grid, to_wide

COINS = ["A", "B", "C", "D", "E"]


def wide(rows: list[list[float]], columns: list[str] | None = None) -> pd.DataFrame:
    """Tabla ancha horaria en UTC con las filas dadas."""
    index = pd.date_range("2025-01-01", periods=len(rows), freq="1h", tz="UTC")
    return pd.DataFrame(rows, index=index, columns=columns or COINS[: len(rows[0])])


def random_predictions(seed: int = 0, rows: int = 200, coins: int = 12) -> pd.DataFrame:
    """Predicciones sinteticas con empates y huecos."""
    rng = np.random.default_rng(seed)
    values = rng.integers(-5, 6, size=(rows, coins)) * 1e-4
    values[rng.random((rows, coins)) < 0.15] = np.nan
    return wide(values.tolist(), [f"C{i}" for i in range(coins)])


def assert_neutral(weights: pd.DataFrame) -> None:
    """Sin vacios, suma 0 por fila y suma de `|peso|` 1 o 0."""
    values = weights.to_numpy()
    assert not np.isnan(values).any()
    np.testing.assert_allclose(values.sum(axis=1), 0, atol=1e-12)
    gross = np.abs(values).sum(axis=1)
    assert np.all((np.abs(gross - 1) <= 1e-12) | (gross == 0))


@pytest.mark.parametrize(
    ("scheme", "expected"),
    [
        ("rank", [1 / 6, -1 / 6, 0, 1 / 3, -1 / 3]),
        ("quantile", [0, 0, 0, 0.5, -0.5]),
        ("value", [1 / 6, -1 / 6, -1 / 12, 1 / 3, -1 / 4]),
    ],
)
def test_hand_computed(scheme: str, expected: list[float]) -> None:
    """Cinco monedas calculadas a mano en los tres esquemas."""
    predictions = wide([[0.03, -0.01, 0.0, 0.05, -0.02]])
    weights = signal_to_weights(predictions, scheme=scheme)
    np.testing.assert_allclose(weights.to_numpy()[0], expected, atol=1e-12)
    assert weights.index.equals(predictions.index)
    assert weights.columns.equals(predictions.columns)
    assert (weights.dtypes == "float64").all()


def test_rank_is_the_default() -> None:
    """Sin indicar esquema se usa `rank`."""
    predictions = random_predictions()
    pd.testing.assert_frame_equal(
        signal_to_weights(predictions), signal_to_weights(predictions, scheme="rank")
    )


def test_rank_ties_get_the_average_position() -> None:
    """Las empatadas reciben el puesto medio."""
    weights = signal_to_weights(wide([[1.0, 1.0, 0.0, 2.0, 2.0]]))
    np.testing.assert_allclose(
        weights.to_numpy()[0], [-1 / 12, -1 / 12, -1 / 3, 1 / 4, 1 / 4], atol=1e-12
    )


def test_quantile_splits_the_weight_among_tied_coins_at_the_edge() -> None:
    """El empate en el borde reparte el peso."""
    weights = signal_to_weights(wide([[3.0, 3.0, 2.0, 1.0, 0.0]]), scheme="quantile", quantile=0.2)
    np.testing.assert_allclose(weights.to_numpy()[0], [0.25, 0.25, 0, 0, -0.5], atol=1e-12)


def test_quantile_tie_group_reaching_both_edges_stays_neutral() -> None:
    """Un empate que toca ambos bordes se compensa."""
    predictions = wide([[0.0, 1.0, 1.0, 1.0, 2.0]])
    weights = signal_to_weights(predictions, scheme="quantile", quantile=0.4)
    np.testing.assert_allclose(weights.to_numpy()[0], [-0.5, 0, 0, 0, 0.5], atol=1e-12)


@pytest.mark.parametrize(
    ("quantile", "per_side"), [(0.01, 1), (0.29, 29), (np.float32(0.29), 29), (0.5, 50)]
)
def test_quantile_number_of_coins_per_side(quantile: float, per_side: int) -> None:
    """Monedas por lado: `floor(quantile * n)`, minimo 1."""
    predictions = wide([list(range(100))], [f"C{i}" for i in range(100)])
    weights = signal_to_weights(predictions, scheme="quantile", quantile=quantile)
    assert int((weights.to_numpy() > 0).sum()) == per_side
    assert int((weights.to_numpy() < 0).sum()) == per_side


def test_quantile_counts_only_present_coins_and_rounds_down() -> None:
    """Ocho presentes de diez: `floor(0.2 * 8)` = 1 moneda por lado."""
    predictions = wide([[*range(8), np.nan, np.nan]], [f"C{i}" for i in range(10)])
    weights = signal_to_weights(predictions, scheme="quantile")
    np.testing.assert_allclose(weights.to_numpy()[0], [-0.5, 0, 0, 0, 0, 0, 0, 0.5, 0, 0])


def test_default_quantile_is_one_fifth() -> None:
    """Sin indicar `quantile` son 20 monedas por lado de 100."""
    predictions = wide([list(range(100))], [f"C{i}" for i in range(100)])
    weights = signal_to_weights(predictions, scheme="quantile").to_numpy()
    assert int((weights > 0).sum()) == 20
    assert int((weights < 0).sum()) == 20


@pytest.mark.parametrize("min_coins", [2, np.int64(2)])
def test_two_coins_is_the_smallest_minimum(min_coins: int) -> None:
    """`min_coins=2` vale, tambien como entero de numpy."""
    weights = signal_to_weights(wide([[1.0, 2.0]]), min_coins=min_coins)
    np.testing.assert_allclose(weights.to_numpy()[0], [-0.5, 0.5])


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("constant", [0.0, 0.1, -0.3])
def test_constant_signal_does_not_trade(scheme: str, constant: float) -> None:
    """Senal constante: pesos exactamente 0."""
    predictions = wide([[constant] * 7], [f"C{i}" for i in range(7)])
    predictions.iloc[0, 6] = np.nan
    assert (signal_to_weights(predictions, scheme=scheme).to_numpy() == 0).all()


@pytest.mark.parametrize("scheme", SCHEMES)
def test_almost_constant_row_stays_neutral(scheme: str) -> None:
    """Una diferencia de un solo bit no descompensa la fila."""
    predictions = wide([[0.1, 0.1, 0.1, 0.1, np.nextafter(0.1, 1)]])
    weights = signal_to_weights(predictions, scheme=scheme)
    assert np.abs(weights.to_numpy()).sum() == pytest.approx(1)
    assert_neutral(weights)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_missing_predictions_get_zero_weight(scheme: str) -> None:
    """Un vacio pesa 0 y no altera al resto."""
    predictions = wide([[0.03, np.nan, 0.0, 0.05, -0.02, -0.01]], [*COINS, "F"])
    weights = signal_to_weights(predictions, scheme=scheme)
    assert weights.iloc[0, 1] == 0
    pd.testing.assert_frame_equal(
        weights.drop(columns="B"),
        signal_to_weights(predictions.drop(columns="B"), scheme=scheme),
    )


@pytest.mark.parametrize("scheme", SCHEMES)
def test_too_few_coins_leave_the_hour_empty(scheme: str) -> None:
    """Con menos de `min_coins` la hora queda a 0."""
    predictions = wide([[1.0, 2.0, 3.0, 4.0, np.nan], [np.nan] * 5, [1.0, 2.0, 3.0, 4.0, 5.0]])
    weights = signal_to_weights(predictions, scheme=scheme)
    assert (weights.iloc[:2].to_numpy() == 0).all()
    assert np.abs(weights.iloc[2]).sum() == pytest.approx(1)
    relaxed = signal_to_weights(predictions, scheme=scheme, min_coins=4)
    assert np.abs(relaxed.iloc[0]).sum() == pytest.approx(1)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_rows_are_neutral_and_scaled(scheme: str) -> None:
    """Cada fila suma 0 y su exposicion bruta es 1 o 0."""
    assert_neutral(signal_to_weights(random_predictions(), scheme=scheme))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_permuting_columns_only_permutes_weights(scheme: str) -> None:
    """El orden de las columnas no cambia los pesos."""
    predictions = random_predictions(1)
    order = np.random.default_rng(2).permutation(predictions.columns)
    pd.testing.assert_frame_equal(
        signal_to_weights(predictions[order], scheme=scheme),
        signal_to_weights(predictions, scheme=scheme)[order],
        rtol=0,
        atol=1e-12,
    )


def test_rank_ignores_monotonic_transforms_and_value_does_not() -> None:
    """Solo `value` depende de la escala."""
    predictions = random_predictions(3)
    transformed = np.exp(1000 * predictions)
    for scheme in ("rank", "quantile"):
        pd.testing.assert_frame_equal(
            signal_to_weights(predictions, scheme=scheme),
            signal_to_weights(transformed, scheme=scheme),
        )
    before = signal_to_weights(predictions, scheme="value")
    after = signal_to_weights(transformed, scheme="value")
    assert not np.allclose(before, after)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_row_t_only_depends_on_row_t(scheme: str) -> None:
    """Antifuga: cambiar valores y huecos de otras filas no cambia la fila `t`."""
    predictions = random_predictions(4, rows=50)
    rng = np.random.default_rng(6)
    # Cada moneda con una proporcion de huecos distinta, de 0 a 0.9.
    rates = rng.permutation(np.linspace(0, 0.9, predictions.shape[1]))
    changed = (predictions.fillna(0.0) * -7 + 0.5).mask(rng.random(predictions.shape) < rates)
    changed.iloc[20] = predictions.iloc[20]
    expected = signal_to_weights(predictions.iloc[[20]], scheme=scheme).iloc[0]
    for table in (predictions, changed):
        pd.testing.assert_series_equal(signal_to_weights(table, scheme=scheme).iloc[20], expected)


def test_round_trip_from_the_prediction_table() -> None:
    """Desde la tabla larga de la MIAX-101 hasta los pesos."""
    hours = decision_grid("2025-01-01", "1h")
    values = np.random.default_rng(5).normal(scale=1e-3, size=(len(hours), len(COINS)))
    pred = pd.DataFrame(values, index=hours, columns=COINS)
    table = build_predictions(pred, pred, fold="2025-01-01", model="toy", horizon="1h")
    y_pred = to_wide(table, "y_pred")
    weights = signal_to_weights(y_pred)
    assert weights.index.equals(y_pred.index)
    assert weights.columns.equals(y_pred.columns)
    assert_neutral(weights)


def _bad_tables() -> dict[str, pd.DataFrame]:
    """Tablas que deben rechazarse."""
    good = wide([[1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 4.0, 3.0, 2.0, 1.0]])
    infinite = good.copy()
    infinite.iloc[0, 0] = np.inf
    return {
        "infinite": infinite,
        "text": good.astype(str),
        "boolean": good.astype(bool),
        "dates": good.assign(A=good.index.tz_localize(None)),
        "object": good.assign(A=pd.Series(["x", "y"], index=good.index, dtype=object)),
        "no_rows": good.iloc[:0],
        "no_columns": good[[]],
        "not_dates": good.reset_index(drop=True),
        "naive": good.tz_localize(None),
        "not_utc": good.tz_convert("Europe/Madrid"),
        "decreasing": good.iloc[::-1],
        "repeated_hour": good.iloc[[0, 0]],
        "missing_hour": good.set_axis(pd.DatetimeIndex([None, good.index[1]], tz="UTC")),
        "repeated_coin": good.set_axis(["A", "A", "C", "D", "E"], axis=1),
    }


@pytest.mark.parametrize("name", list(_bad_tables()))
def test_invalid_table(name: str) -> None:
    """Tabla no valida: `ValueError`."""
    with pytest.raises(ValueError):
        signal_to_weights(_bad_tables()[name])


@pytest.mark.parametrize("dtype", ["Float64", "float32", "int64", "Int64"])
def test_numeric_dtypes_are_accepted(dtype: str) -> None:
    """Cualquier tipo numerico real vale."""
    predictions = wide([[1.0, 2.0, 3.0, 4.0, 5.0]])
    pd.testing.assert_frame_equal(
        signal_to_weights(predictions.astype(dtype)), signal_to_weights(predictions)
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"scheme": "otro"},
        {"quantile": 0.0},
        {"quantile": 0.51},
        {"quantile": float("nan")},
        {"quantile": "0.2"},
        {"min_coins": 1},
        {"min_coins": 2.0},
        {"min_coins": True},
    ],
)
def test_invalid_arguments(arguments: dict[str, object]) -> None:
    """Parametro no valido: `ValueError`."""
    with pytest.raises(ValueError):
        signal_to_weights(wide([[1.0, 2.0, 3.0, 4.0, 5.0]]), **arguments)
