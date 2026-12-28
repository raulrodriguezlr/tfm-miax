"""Ayudantes del notebook de la residualizacion (MIAX-227): estilos, tablas caras y ejemplos.

Todo es descriptivo y didactico: nada de lo que se mide aqui alimenta un modelo ni un filtro.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import FoldData, fold_model, residual_diagnostics
from miax.features.correlation import off_diagonal, raw_correlation
from miax.features.factor import FactorModel
from miax.features.factor_mean import MeanFactor
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class FactorStyle:
    """Aspecto fijo de un factor en las figuras: color, trazo, marcador y nombre en castellano."""

    color: str
    linestyle: str
    marker: str
    label: str


# Una sola fuente de estilo: cada factor siempre con su color y marcador; las variantes (sin la
# propia moneda, sin retraso) repiten el color y el marcador de su base con trazo discontinuo.
FACTOR_STYLE: dict[str, FactorStyle] = {
    "raw": FactorStyle("#4a4a4a", "-", "s", "Crudo (sin quitar factor)"),
    "btc": FactorStyle("#eb6834", "-", "o", "Factor BTC"),
    "mean": FactorStyle("#2a78d6", "-", "^", "Factor media"),
    "pca": FactorStyle("#1baf7a", "-", "D", "Factor PCA"),
    "loo_mean": FactorStyle("#2a78d6", "--", "^", "Media sin la propia moneda"),
    "loo_pca": FactorStyle("#1baf7a", "--", "D", "PCA sin la propia moneda"),
    "btc_lag": FactorStyle("#eb6834", "--", "o", "BTC sin retraso"),
    "mean_lag": FactorStyle("#2a78d6", "--", "^", "Media sin retraso"),
    "pca_lag": FactorStyle("#1baf7a", "--", "D", "PCA sin retraso"),
}


def load_or_compute[R](
    paths: Sequence[Path],
    compute: Callable[[], R],
    write: Callable[[R], object],
    *,
    recompute: bool = False,
    required_columns: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Lee las tablas de `paths` si estan todas; si no (o con `recompute`), las calcula y escribe.

    `write` debe escribir exactamente en `paths` (si no, `ValueError`). El resultado va por nombre
    de fichero sin extension; `required_columns` usa esas claves y da `ValueError` si falta alguna.
    """
    if not paths:
        raise ValueError("hace falta al menos una ruta")
    stems = [Path(p).stem for p in paths]
    if len(set(stems)) != len(stems):
        raise ValueError(f"nombres de tabla repetidos: {stems}")
    files = [Path(p) for p in paths]
    if recompute or not all(f.exists() for f in files):
        why = "recompute=True" if recompute else "falta alguna tabla"
        logger.info("Se calculan las tablas (%s) y se guardan", why)
        # El estudio recibe `compute` ya cerrado con sus parametros y su semilla: aqui no se
        # decide nada, solo se guarda lo que devuelva, asi que no hay fuga posible.
        write(compute())
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise ValueError(f"el estudio no ha escrito las tablas esperadas: {missing}")
    else:
        logger.info("Se leen las tablas ya guardadas: %s", ", ".join(f.name for f in files))
    tables = {stem: pd.read_csv(f) for stem, f in zip(stems, files, strict=True)}
    for stem, columns in (required_columns or {}).items():
        if stem not in tables:
            raise ValueError(f"required_columns pide la tabla {stem!r}, que no esta en paths")
        absent = [c for c in columns if c not in tables[stem].columns]
        if absent:
            raise ValueError(f"a la tabla {stem!r} le faltan columnas: {absent}")
    return tables


def relative_to_repo(path: str | Path) -> str:
    """Ruta relativa a la raiz del repo, con barras normales, para mostrarla sin rutas absolutas."""
    root = resolve_repo_path(".").resolve()
    return Path(path).resolve().relative_to(root).as_posix()


class FoldExample(NamedTuple):
    """Un modelo ajustado en train y proyectado en test: betas, factor, residuos y varianza."""

    betas: pd.Series
    factor: pd.Series
    residuals: pd.DataFrame
    var_removed: pd.Series
    explained_share: float


def fold_example(
    fold: FoldData, makers: Mapping[str, Callable[[], FactorModel]]
) -> dict[str, FoldExample]:
    """Ajusta cada modelo en el train del fold y devuelve lo que da en su test.

    `var_removed` es la fraccion de varianza de cada moneda que quita el factor (solo en test);
    `explained_share` es la del primer componente en train (NaN si el modelo no es PCA).
    """
    result: dict[str, FoldExample] = {}
    for name, make_model in makers.items():
        # Se ajusta solo con returns_train, que acaba justo antes de test; el test solo se proyecta.
        model = fold_model(fold, make_model)().fit(fold.returns_train)
        residuals = model.transform(fold.returns_test)
        factor = model.factors(fold.returns_test).iloc[:, 0].rename("factor")
        betas: pd.Series = getattr(model, "betas")  # noqa: B009 - no todos los modelos la tienen
        symbol = getattr(model, "symbol", None)
        if symbol is not None:
            betas = betas.drop(index=symbol, errors="ignore")
        table = residual_diagnostics(fold.returns_test, residuals, factor)
        share = getattr(model, "explained_share", np.nan)
        result[name] = FoldExample(
            betas=betas,
            factor=factor,
            residuals=residuals,
            var_removed=table["var_removed"],
            explained_share=float(share),
        )
    return result


class FloorSimulation(NamedTuple):
    """Mercado sintetico de betas iguales: correlacion media antes y despues de quitar la media."""

    returns: pd.DataFrame
    residuals: pd.DataFrame
    raw_pair_mean: float
    residual_pair_mean: float
    floor: float


def floor_simulation(
    n_coins: int,
    n_rows: int,
    *,
    seed: int = 227,
    market_scale: float = 1.0,
    idio_scale: float = 1.0,
    min_periods: int = 1000,
) -> FloorSimulation:
    """Simula `n_coins` monedas con la misma beta al mercado y quita su media (MeanFactor).

    La correlacion media entre residuos debe acercarse a `-1/(n_coins - 1)` aunque no haya
    ninguna relacion real entre los ruidos propios.
    """
    if n_coins < 3 or n_rows < min_periods:
        raise ValueError(f"hacen falta n_coins >= 3 y n_rows >= {min_periods}")
    rng = np.random.default_rng(seed)  # semilla fija: la simulacion sale igual cada vez
    market = rng.standard_normal(n_rows)
    idio = rng.standard_normal((n_rows, n_coins))
    values = market_scale * market[:, None] + idio_scale * idio
    index = pd.date_range("2025-01-01", periods=n_rows, freq="min", tz="UTC")
    returns = pd.DataFrame(values, index=index, columns=[f"S{i:02d}" for i in range(n_coins)])
    # Es un mundo inventado sin tiempo real: se ajusta y se mide en la misma muestra a proposito,
    # solo para ver el efecto aritmetico del factor, no para predecir nada.
    residuals = MeanFactor(min_periods=min_periods).fit_transform(returns)
    raw_mean = float(np.nanmean(off_diagonal(raw_correlation(returns, min_periods=min_periods))))
    res_mean = float(np.nanmean(off_diagonal(raw_correlation(residuals, min_periods=min_periods))))
    return FloorSimulation(returns, residuals, raw_mean, res_mean, -1.0 / (n_coins - 1))
