"""Fechas de los folds de D-37, compartidas por estudios, visores y modelos (MIAX-131)."""

from __future__ import annotations

import pandas as pd

# Los 12 trimestres de prueba de D-37 (2023T1 a 2025T4).
WALK_FORWARD_TESTS: tuple[str, ...] = tuple(
    f"{year}-{month:02d}-01" for year in (2023, 2024, 2025) for month in (1, 4, 7, 10)
)

# 2026 se reserva entero para la evaluacion final (D-37): ninguna eleccion puede verlo.
RESERVED_FROM = pd.Timestamp("2026-01-01", tz="UTC")

# Franja que se quita antes de cada corte: el horizonte mas largo de D-04.
DEFAULT_PURGE = pd.Timedelta(hours=1)


def check_holdout(test_start: pd.Timestamp, test_end: pd.Timestamp, allow_holdout: bool) -> None:
    """`ValueError` si el test entra en la reserva y no se ha permitido."""
    # Sin fuga: se mira el fin del test, asi ningun fold toca la reserva sin pedirlo.
    if test_end > RESERVED_FROM and not allow_holdout:
        raise ValueError(
            f"el test de {test_start:%Y-%m-%d} entra en la reserva desde "
            f"{RESERVED_FROM:%Y-%m-%d} (D-37): solo con allow_holdout=True"
        )
