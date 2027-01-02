"""Baseline martingala (MIAX-103): el residuo previsto es siempre 0."""

from __future__ import annotations

import pandas as pd

from miax.models.splits import FoldSplit

MARTINGALE = "martingale"


def predict_martingale(split: FoldSplit) -> pd.DataFrame:
    """Predice 0 en todas las horas de test y monedas, tambien donde no hay respuesta."""
    return pd.DataFrame(
        0.0,
        index=split.test_times,
        columns=pd.Index(split.dataset.symbols, name="symbol"),
        dtype="float64",
    )
