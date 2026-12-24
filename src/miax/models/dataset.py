"""Dataset y cargador temporal comunes a todos los modelos (MIAX-109): el unico split."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

from miax.features.factor import FactorModel
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.ingest.klines import interval_ms
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.models.task import HORIZONS, forward_target
from miax.utils.folds import DEFAULT_PURGE, check_holdout
from miax.utils.logging import get_logger

logger = get_logger(__name__)

FEATURES: tuple[str, ...] = ("residual", "realized_vol", "rel_volume", "rel_trades")
_PARTS = ("train", "test")
# Features del panel de 1 min que se promedian dentro de la barra.
_BAR_MEANS = ("rel_volume", "rel_trades")
_MINUTE_MS = 60_000


def _step(horizon: str) -> pd.Timedelta:
    """Duracion del horizonte; `ValueError` si no es uno de `HORIZONS`."""
    if horizon not in HORIZONS:
        raise ValueError(f"horizon debe ser uno de {HORIZONS}, es {horizon!r}")
    return pd.Timedelta(milliseconds=interval_ms(horizon))


def _check_features(features: Sequence[str]) -> tuple[str, ...]:
    """Las features pedidas como tupla; `ValueError` si estan vacias, repetidas o no existen."""
    names = tuple(features)
    unknown = [name for name in names if name not in FEATURES]
    if not names or unknown or len(set(names)) != len(names):
        raise ValueError(f"features debe ser un subconjunto sin repetir de {FEATURES}: {names}")
    return names


def _check_purge(purge: pd.Timedelta) -> None:
    """`ValueError` si la purga no es un `Timedelta` no negativo (`NaT` tampoco vale)."""
    if not isinstance(purge, pd.Timedelta) or purge < pd.Timedelta(0):
        raise ValueError(f"purge debe ser un pd.Timedelta >= 0: {purge!r}")


def _read_only(array: np.ndarray) -> np.ndarray:
    """Vista de solo lectura, sin copiar los datos."""
    view = array.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True, eq=False)
class FoldDataset:
    """Entradas `x (T, N, F)` y respuesta `y (T, N)` de un fold a un horizonte.

    La fila `t` de `x` es lo conocido en `t` y la de `y` es el residuo en `t + H`.
    """

    fold: str
    horizon: str
    symbols: tuple[str, ...]
    features: tuple[str, ...]
    times: pd.DatetimeIndex
    x: np.ndarray
    y: np.ndarray
    train_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    purge: pd.Timedelta = DEFAULT_PURGE

    def __post_init__(self) -> None:
        """Valida formas, rejilla, monedas y valores, y deja los arrays de solo lectura."""
        step = _step(self.horizon)
        _check_purge(self.purge)
        symbols = tuple(self.symbols)
        if not symbols or len(set(symbols)) != len(symbols):
            raise ValueError(f"symbols vacio o con nombres repetidos: {list(symbols)}")
        features = _check_features(self.features)
        times = self.times
        if not isinstance(times, pd.DatetimeIndex) or str(times.tz) != "UTC" or not len(times):
            raise ValueError("times debe ser un DatetimeIndex en UTC y no vacio")
        if not self.train_start < self.test_start < self.test_end:
            raise ValueError("debe cumplirse train_start < test_start < test_end")
        if (
            times[0] != self.train_start
            or times[-1] != self.test_end - step
            or not (times[1:] - times[:-1] == step).all()
            or times[0].floor(step) != times[0]
        ):
            raise ValueError(
                f"times debe ser la rejilla contigua de paso {self.horizon} "
                "en [train_start, test_end)"
            )
        shape = (len(times), len(symbols))
        if self.x.dtype != np.float32 or self.x.shape != (*shape, len(features)):
            raise ValueError(f"x debe ser float32 {(*shape, len(features))}: {self.x.shape}")
        if self.y.dtype != np.float64 or self.y.shape != shape:
            raise ValueError(f"y debe ser float64 {shape}: {self.y.shape}")
        # Columna a columna de features: el temporal booleano es F veces menor.
        if any(np.isinf(self.x[..., k]).any() for k in range(len(features))):
            raise ValueError("x tiene valores infinitos")
        if np.isinf(self.y).any():
            raise ValueError("y tiene valores infinitos")
        # `frozen` impide asignar: se usa `object.__setattr__` solo para congelar la entrada.
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "x", _read_only(self.x))
        object.__setattr__(self, "y", _read_only(self.y))

    def ends_before(self, cut: pd.Timestamp) -> np.ndarray:
        """Horas con `t + max(H, purge)` anterior a `cut`: la unica regla de purga."""
        # Sin fuga: la respuesta (t, t + H] acaba antes de `cut`; purge < H no acorta la franja.
        return np.asarray(self.times + max(_step(self.horizon), self.purge) < cut)

    def decision_mask(self, part: Literal["train", "test"]) -> np.ndarray:
        """Horas de decision del train o del test. Es la unica definicion de split del proyecto."""
        if part not in _PARTS:
            raise ValueError(f"part debe ser 'train' o 'test': {part!r}")
        if part == "train":
            # Sin fuga: la franja purgada acaba antes de test_start, cuya fila ya es test.
            return self.ends_before(self.test_start)
        answer = self.times + _step(self.horizon)
        # Sin fuga: se decide en test y la respuesta acaba antes de test_end (igual que 101).
        return np.asarray((self.times >= self.test_start) & (answer < self.test_end))


class Batch(NamedTuple):
    """Lote: ventanas `x (B, L, N, F)` sin `NaN`, `mask` de dato presente, `y (B, N)` y horas."""

    x: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    times: pd.DatetimeIndex


def iter_batches(
    dataset: FoldDataset,
    part: Literal["train", "test"],
    *,
    lookback: int,
    batch_size: int,
    shuffle: bool = False,
    seed: int | None = None,
    times: pd.DatetimeIndex | None = None,
) -> Iterator[Batch]:
    """Sirve lotes de `part`, o solo de sus horas `times`, con las `lookback` barras hasta `t`.

    En train se saltan las muestras sin ninguna `y`; en test salen todas, en orden.
    """
    mask = dataset.decision_mask(part)
    if lookback < 1 or batch_size < 1:
        raise ValueError(f"lookback y batch_size deben ser >= 1: {lookback}, {batch_size}")
    if shuffle:
        if part != "train":
            raise ValueError("shuffle solo se admite en train: el test se sirve en orden")
        if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
            raise ValueError(f"shuffle exige una seed entera >= 0: {seed!r}")

    if times is None:
        positions = np.flatnonzero(mask)
    else:
        wanted = pd.DatetimeIndex(times)
        if str(wanted.tz) != "UTC":
            raise ValueError("times debe ser un DatetimeIndex en UTC")
        found = dataset.times.get_indexer(wanted)
        if (found < 0).any() or not mask[found].all():
            raise ValueError(f"times tiene horas que no son de {part}")
        positions = np.unique(found)
        if len(positions) != len(found):
            raise ValueError("times tiene horas repetidas")

    first = lookback - 1
    if part == "test":
        if len(positions) and positions[0] < first:
            raise ValueError(f"lookback={lookback} no cabe antes de la primera decision de test")
    else:
        positions = positions[positions >= first]
        # Mascara sobre toda la rejilla: indexar `y` antes copiaria casi todo el train.
        empty = np.isnan(dataset.y).all(axis=1)[positions]
        if empty.any():
            logger.info("Train: %d muestras descartadas por no tener ninguna y", int(empty.sum()))
        positions = positions[~empty]
    if shuffle:
        positions = np.random.default_rng(seed).permutation(positions)
    return _batches(dataset, positions, lookback, batch_size)


def _batches(
    dataset: FoldDataset, positions: np.ndarray, lookback: int, batch_size: int
) -> Iterator[Batch]:
    """Materializa las ventanas lote a lote, por indices."""
    # Sin fuga: la ventana son las filas t-lookback+1..t, ninguna posterior a t. En test las
    # primeras usan filas de train como entrada, que son pasado.
    offsets = np.arange(1 - lookback, 1)
    for start in range(0, len(positions), batch_size):
        chosen = positions[start : start + batch_size]
        # La indexacion por arrays devuelve copias: tocar un lote no toca el dataset.
        x = dataset.x[chosen[:, None] + offsets]
        missing = np.isnan(x)
        x[missing] = 0.0
        yield Batch(x, ~missing, dataset.y[chosen], dataset.times[chosen])


def _bar_mean(values: np.ndarray, factor: int, min_valid_share: float) -> np.ndarray:
    """Media por barra de un array `(minutos, monedas)` cuya fila 0 es la de la primera barra.

    La barra `k` son las filas `(k - 1) * factor + 1 .. k * factor`; `NaN` con pocos minutos.
    """
    # Sin fuga: cada barra usa solo filas con hora en (t - H, t]. A la primera le faltan los
    # minutos anteriores a la primera fila, que cuentan como huecos.
    n_bars = len(values) // factor
    padded = np.full((n_bars * factor, values.shape[1]), np.nan)
    padded[factor - 1 :] = values[: (n_bars - 1) * factor + 1]
    groups = padded.reshape(n_bars, factor, values.shape[1])
    present = ~np.isnan(groups)
    count = present.sum(axis=1)
    np.copyto(groups, 0.0, where=~present)
    total = groups.sum(axis=1)
    enough = (count > 0) & (count / factor >= min_valid_share)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=enough)


def load_fold_dataset(
    test_start: pd.Timestamp,
    horizon: str,
    *,
    universe: pd.DataFrame | None = None,
    make_model: Callable[[], FactorModel] = MeanFactor,
    features: Sequence[str] = FEATURES,
    min_bar_valid_share: float = 0.5,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
    allow_holdout: bool = False,
    purge: pd.Timedelta = DEFAULT_PURGE,
) -> FoldDataset:
    """Dataset de un fold a `horizon`, con el factor ajustado solo en train y sin escalar nada."""
    # Import diferido: `miax.eval` importara `miax.models` al evaluar (MIAX-139).
    from miax.eval.beta_study import fold_windows, horizon_residuals, load_fold_with_panel

    step = _step(horizon)
    names = _check_features(features)
    _check_purge(purge)
    if not 0 < min_bar_valid_share <= 1:
        raise ValueError(f"min_bar_valid_share debe estar en (0, 1]: {min_bar_valid_share}")
    # La reserva se comprueba antes de leer universo, velas o panel.
    check_holdout(test_start, fold_windows(test_start)[2], allow_holdout)
    fold, panel = load_fold_with_panel(
        test_start,
        universe=load_universe() if universe is None else universe,
        base_dir=base_dir,
        cache_dir=cache_dir,
    )
    # Sin fuga: el factor se ajusta solo con [train_start, test_start) y se proyecta al resto.
    residual = horizon_residuals(fold, make_model, horizon, part="all", base_dir=base_dir)
    times = pd.DatetimeIndex(residual.index).as_unit("ms")
    factor = int(step / pd.Timedelta(milliseconds=_MINUTE_MS))
    minutes = panel.index
    if len(minutes) != len(times) * factor or minutes[0] != times[0]:
        raise RuntimeError("el panel de 1 min y la rejilla de residuos no casan")

    label, symbols = fold.label, list(fold.kept)
    train_start, start, test_end = fold.train_start, fold.test_start, fold.test_end
    # Los retornos de 1 min del fold ya no hacen falta: se sueltan antes de montar `x`.
    del fold
    x = np.empty((len(times), len(symbols), len(names)), dtype=np.float32)
    for k, name in enumerate(names):
        if name == "residual":
            x[..., k] = residual.to_numpy()
            continue
        values = panel.features[name][symbols].to_numpy(dtype="float64")
        if name in _BAR_MEANS:
            x[..., k] = _bar_mean(values, factor, min_bar_valid_share)
        else:
            # Fila t del panel: ventana que acaba en t (el minuto de cada `factor` filas).
            x[..., k] = values[::factor]
    # La ultima fila no tiene respuesta: forward_target la quita y aqui vuelve como NaN.
    y = forward_target(residual, horizon).reindex(residual.index).to_numpy(dtype="float64")
    return FoldDataset(
        fold=label,
        horizon=horizon,
        symbols=tuple(symbols),
        features=names,
        times=times,
        x=x,
        y=np.ascontiguousarray(y),
        train_start=train_start,
        test_start=start,
        test_end=test_end,
        purge=purge,
    )


def target_frame(dataset: FoldDataset, part: Literal["train", "test"]) -> pd.DataFrame:
    """`y` ancha (hora x moneda) del split, lista para `build_predictions`."""
    mask = dataset.decision_mask(part)
    return pd.DataFrame(
        dataset.y[mask],
        index=dataset.times[mask].rename("decision_time"),
        columns=pd.Index(dataset.symbols, name="symbol"),
    )
