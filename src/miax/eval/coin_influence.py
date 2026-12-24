"""Influencia de cada moneda en el grafo de lead-lag a traves del factor (MIAX-237).

En cada fold de D-37 se construye el grafo de D-54 con todas las monedas y, quitando cada una del
factor y de los pares, se cuenta cuantas aristas entre las demas desaparecen. Es descriptivo: no
cambia ni el factor ni el universo. La misma medida se puede repetir por mes natural del test.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR, FoldData, drop_symbols, load_fold
from miax.eval.factor_sensitivity import fold_residuals, returns_edges
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph.significance import DEFAULT_VOL_WINDOW, scale_residuals
from miax.ingest.store import DEFAULT_BASE_DIR, load_klines
from miax.ingest.universe import load_universe, to_ms
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.utils.parallel import limited_blas_threads

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"

COIN_COLUMNS = [
    "fold",
    "symbol",
    "n_edges",
    "n_others_with",
    "n_others_without",
    "drop_share",
    "tick_bps",
    "autocorr_1",
    "residual_vol",
    "error",
]
MONTH_COLUMNS = ["month", *COIN_COLUMNS[1:]]
FOLD_COLUMNS = [
    "fold",
    "n_symbols",
    "n_tested",
    "n_edges",
    "top_symbol",
    "top_drop_share",
    "second_symbol",
    "second_drop_share",
    "spearman_tick",
    "spearman_autocorr",
    "error",
]

# (etiqueta del fold, moneda quitada); `None` es el grafo con todas.
_Key = tuple[str, str | None]
# Extremos de las aristas (o `None` si fallo) y mensaje de error.
_Graph = tuple[pd.DataFrame | None, str]


class CoinInfluenceResult(NamedTuple):
    """Influencia de cada moneda quitada en cada fold y resumen por fold."""

    coins: pd.DataFrame
    folds: pd.DataFrame


def price_tick_share(
    symbols: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    rel_tolerance: float = 1e-9,
) -> pd.Series:
    """Mediana por meses UTC de `[start, end)` del salto minimo no nulo entre el cierre mediano, pb.

    Un salto menor que `rel_tolerance` veces la mediana es redondeo; `NaN` sin ningun salto.
    """
    out = pd.Series(np.nan, index=pd.Index(list(symbols), name="symbol"), name="tick_bps")
    for symbol in symbols:
        # Sin fuga: descriptivo del mismo periodo que las aristas, no entra en ningun ajuste;
        # `end - 1` deja fuera la vela que abre en `end`.
        candles = load_klines(
            symbol,
            "1m",
            base_dir=base_dir,
            start_ms=to_ms(start),
            end_ms=to_ms(end) - 1,
            columns=["close"],
        )
        candles = candles[np.isfinite(candles["close"]) & (candles["close"] > 0)]
        # Por mes: Binance cambia el salto a mitad de trimestre y el fino taparia al resto.
        month = pd.to_datetime(candles["open_time"], unit="ms").dt.to_period("M")
        shares: list[float] = []
        for _, values in candles["close"].groupby(month):
            close = values.to_numpy(dtype="float64")
            median = float(np.median(close))
            steps = np.abs(np.diff(close))
            steps = steps[steps > rel_tolerance * median]
            if steps.size:
                shares.append(float(steps.min()) / median * 1e4)
        if shares:
            out[symbol] = float(np.median(shares))
    return out


def _graph_task(residuals: pd.DataFrame, params: dict[str, object]) -> _Graph:
    """Aristas de unos residuos de test; es funcion de modulo para ejecutarse en otro proceso."""
    try:
        edges = returns_edges(residuals, **params)  # type: ignore[arg-type]
    except ValueError as exc:  # datos insuficientes
        return None, str(exc)
    return edges[["source", "target"]], ""


def _run_graphs(
    tasks: Iterator[tuple[_Key, pd.DataFrame]], params: dict[str, object], jobs: int
) -> dict[_Key, _Graph]:
    """Un grafo por tarea; con `jobs > 1` nunca hay mas de `jobs` residuos en vuelo."""
    if jobs == 1:
        return {key: _graph_task(residuals, params) for key, residuals in tasks}
    futures: dict[_Key, Future] = {}
    running: set[Future] = set()
    with limited_blas_threads(max(1, (os.cpu_count() or 1) // jobs)):
        pool = ProcessPoolExecutor(max_workers=jobs)
        try:
            while True:
                # Se espera antes de pedir la tarea: pedirla ya ajusta el factor y ocupa memoria.
                if len(running) >= jobs:
                    done, running = wait(running, return_when=FIRST_COMPLETED)
                    for finished in done:
                        finished.result()  # un fallo inesperado para aqui, sin preparar mas
                task = next(tasks, None)
                if task is None:
                    break
                key, residuals = task
                futures[key] = pool.submit(_graph_task, residuals, params)
                running.add(futures[key])
            return {key: future.result() for key, future in futures.items()}
        finally:
            # Ante un fallo no esperado no se empiezan las tareas en cola.
            pool.shutdown(cancel_futures=True)


def _coin_stats(residuals: pd.DataFrame, symbols: Sequence[str]) -> pd.DataFrame:
    """Autocorrelacion a 1 min del residuo escalado (el del grafo) y volatilidad sin escalar."""
    columns = residuals[list(symbols)]
    scaled = scale_residuals(columns, DEFAULT_VOL_WINDOW)
    # Sin fuga: descriptivo del test; shift(1) empareja cada minuto con el anterior.
    autocorr = scaled.corrwith(scaled.shift(1))
    return pd.DataFrame({"autocorr_1": autocorr, "residual_vol": columns.std()})


def _count_others(edges: pd.DataFrame, symbol: str) -> int:
    """Aristas en las que no participa `symbol`."""
    return int(((edges["source"] != symbol) & (edges["target"] != symbol)).sum())


def _coin_row(
    label: str, symbol: str, with_all: _Graph, without: _Graph | None
) -> dict[str, object]:
    """Fila de una moneda: aristas entre las demas con y sin ella, o el error que lo impide."""
    row: dict[str, object] = dict.fromkeys(COIN_COLUMNS, np.nan)
    edges, error = with_all
    row.update(fold=label, symbol=symbol, error=error)
    if edges is None:
        return row
    row.update(n_edges=len(edges), n_others_with=_count_others(edges, symbol))
    assert without is not None  # hay tarea sin la moneda siempre que hay residuos con todas
    reduced, row["error"] = without
    if reduced is not None:
        row["n_others_without"] = _count_others(reduced, symbol)
        if row["n_others_with"]:
            row["drop_share"] = 1.0 - row["n_others_without"] / row["n_others_with"]  # type: ignore[operator]
    return row


def _spearman(x: pd.Series, y: pd.Series, min_coins: int) -> float:
    """Spearman de las monedas con los dos datos; `NaN` con menos de `min_coins` o constantes."""
    frame = pd.DataFrame({"x": x, "y": y}, dtype="float64").dropna()
    if len(frame) < min_coins or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return float("nan")
    return float(frame["x"].rank().corr(frame["y"].rank()))


def _fold_row(
    label: str, n_symbols: int, with_all: _Graph, coins: pd.DataFrame, min_coins: int
) -> dict[str, object]:
    """Resumen de un fold: las dos monedas de mayor `drop_share` y los dos Spearman."""
    row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
    edges, error = with_all
    row.update(fold=label, n_symbols=n_symbols, n_tested=len(coins), error=error)
    if edges is None:
        return row
    row["n_edges"] = len(edges)
    ranked = coins.dropna(subset=["drop_share"]).sort_values(
        ["drop_share", "symbol"], ascending=[False, True]
    )
    for place, (_, coin) in zip(("top", "second"), ranked.head(2).iterrows(), strict=False):
        row[f"{place}_symbol"] = coin["symbol"]
        row[f"{place}_drop_share"] = coin["drop_share"]
    drop = coins["drop_share"]
    row["spearman_tick"] = _spearman(drop, coins["tick_bps"], min_coins)
    row["spearman_autocorr"] = _spearman(drop, -coins["autocorr_1"].astype("float64"), min_coins)
    return row


def _graph_params(
    symbols: Sequence[str] | None,
    jobs: int,
    alpha: float,
    fdr_method: str,
    max_lag: int,
    n_shifts: int,
    min_obs: int,
    min_shift_rows: int,
) -> dict[str, object]:
    """Valida los parametros de la API, antes de cargar datos, y devuelve los del grafo."""
    if jobs < 1:
        raise ValueError(f"jobs debe ser >= 1: {jobs}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if fdr_method not in ("bh", "by"):
        raise ValueError(f"fdr_method debe ser 'bh' o 'by': {fdr_method!r}")
    if max_lag < 1 or n_shifts < 1 or min_obs < 2 or min_shift_rows <= max_lag:
        raise ValueError("se requiere max_lag y n_shifts >= 1, min_obs >= 2 y min_shift_rows mayor")
    if isinstance(symbols, str):
        raise TypeError(f"symbols debe ser una lista de simbolos, no un texto: {symbols!r}")
    return {
        "alpha": alpha,
        "fdr_method": fdr_method,
        "max_lag": max_lag,
        "n_shifts": n_shifts,
        "min_obs": min_obs,
        "min_shift_rows": min_shift_rows,
    }


def _fold_variants(
    fold: FoldData, tested: Sequence[str]
) -> Iterator[tuple[str | None, pd.DataFrame | None, str]]:
    """Residuos de test con todas y sin cada moneda, o su error; sin el de todas no sigue."""
    for removed in (None, *tested):
        try:
            reduced = fold if removed is None else drop_symbols(fold, [removed])
            # Sin fuga: el factor se ajusta en train, ya sin la moneda quitada, y el test solo
            # se proyecta (D-03).
            residuals = fold_residuals(reduced, MeanFactor)
        except ValueError as exc:  # incluye FactorFitError
            if removed is None:
                logger.warning("Fold %s sin grafo: %s", fold.label, exc)
                yield None, None, str(exc)
                return
            logger.warning("Fold %s sin %s: %s", fold.label, removed, exc)
            yield removed, None, str(exc)
            continue
        yield removed, residuals, ""


def _coin_rows(
    label: str, tested: Sequence[str], graphs: dict[_Key, _Graph], stats: pd.DataFrame
) -> list[dict[str, object]]:
    """Filas de las monedas probadas en un fold o mes, con sus medidas."""
    with_all = graphs[label, None]
    rows = [_coin_row(label, s, with_all, graphs.get((label, s))) for s in tested]
    for row in rows:
        for column in ("tick_bps", "autocorr_1", "residual_vol"):
            if column in stats:
                row[column] = stats.at[row["symbol"], column]
        logger.info(
            "%s sin %s: aristas entre las demas %s -> %s",
            label,
            row["symbol"],
            row["n_others_with"],
            row["n_others_without"],
        )
    return rows


def study_coin_influence(
    tests: Sequence[str] = DEFAULT_TESTS,
    *,
    symbols: Sequence[str] | None = None,
    jobs: int = 1,
    universe: pd.DataFrame | None = None,
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    min_coins_spearman: int = 5,
    rel_tolerance: float = 1e-9,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> CoinInfluenceResult:
    """Grafo de cada fold con todas las monedas y sin cada una, contando aristas entre las demas.

    `symbols` limita las monedas que se quitan y `jobs > 1` reparte los grafos en procesos.
    """
    params = _graph_params(
        symbols, jobs, alpha, fdr_method, max_lag, n_shifts, min_obs, min_shift_rows
    )
    wanted = None if symbols is None else set(symbols)
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
    found: set[str] = set()
    # Lo que se calcula en el padre: (etiqueta, monedas del fold, probadas, sus medidas).
    folds_info: list[tuple[str, int, list[str], pd.DataFrame]] = []
    failed: dict[_Key, _Graph] = {}

    def tasks() -> Iterator[tuple[_Key, pd.DataFrame]]:
        for test_start in starts:
            fold: FoldData = load_fold(
                test_start,
                universe=frame,
                train_months=train_months,
                test_months=test_months,
                min_train_valid_share=min_train_valid_share,
                rebuild=rebuild,
                base_dir=base_dir,
                cache_dir=cache_dir,
            )
            tested = [s for s in fold.kept if wanted is None or s in wanted]
            found.update(tested)
            stats = price_tick_share(
                tested,
                fold.test_start,
                fold.test_end,
                base_dir=base_dir,
                rel_tolerance=rel_tolerance,
            ).to_frame()
            for removed, residuals, error in _fold_variants(fold, tested):
                if removed is None:
                    if residuals is not None:
                        stats = stats.join(_coin_stats(residuals, tested))
                    folds_info.append((fold.label, len(fold.kept), tested, stats))
                if residuals is None:
                    failed[fold.label, removed] = (None, error)
                else:
                    yield (fold.label, removed), residuals

    graphs = _run_graphs(tasks(), params, jobs)
    graphs.update(failed)
    if wanted is not None and wanted - found:
        logger.warning("Sin probar en ningun fold: %s", ", ".join(sorted(wanted - found)))

    coin_tables: list[pd.DataFrame] = []
    fold_rows: list[dict[str, object]] = []
    for label, n_symbols, tested, stats in folds_info:
        with_all = graphs[label, None]
        rows = _coin_rows(label, tested, graphs, stats)
        table = pd.DataFrame(rows, columns=COIN_COLUMNS)
        coin_tables.append(table)
        fold_rows.append(_fold_row(label, n_symbols, with_all, table, min_coins_spearman))
    coins = (
        pd.concat(coin_tables, ignore_index=True)
        if coin_tables
        else pd.DataFrame(columns=COIN_COLUMNS)
    )
    return CoinInfluenceResult(coins, pd.DataFrame(fold_rows, columns=FOLD_COLUMNS))


def study_monthly_influence(
    test: str,
    symbols: Sequence[str],
    *,
    jobs: int = 1,
    universe: pd.DataFrame | None = None,
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    rel_tolerance: float = 1e-9,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> pd.DataFrame:
    """La medida de `study_coin_influence` por mes natural UTC del test de un fold.

    El factor se ajusta una vez en train (con todas y sin cada moneda) y hay un grafo por mes.
    """
    params = _graph_params(
        symbols, jobs, alpha, fdr_method, max_lag, n_shifts, min_obs, min_shift_rows
    )
    fold: FoldData = load_fold(
        pd.Timestamp(test, tz="UTC"),
        universe=load_universe() if universe is None else universe,
        train_months=train_months,
        test_months=test_months,
        min_train_valid_share=min_train_valid_share,
        rebuild=rebuild,
        base_dir=base_dir,
        cache_dir=cache_dir,
    )
    wanted = set(symbols)
    tested = [s for s in fold.kept if s in wanted]
    absent = wanted - set(tested)
    if absent:
        logger.warning("Fuera del fold %s: %s", fold.label, ", ".join(sorted(absent)))
    if not tested:
        raise ValueError(f"ningun simbolo pedido esta en el fold {fold.label}")

    starts = pd.date_range(fold.test_start, fold.test_end, freq="MS", inclusive="left")
    months = {
        f"{start:%Y-%m}": (start, min(start + pd.offsets.MonthBegin(), fold.test_end))
        for start in starts
    }
    stats = {
        month: price_tick_share(
            tested, start, end, base_dir=base_dir, rel_tolerance=rel_tolerance
        ).to_frame()
        for month, (start, end) in months.items()
    }
    failed: dict[_Key, _Graph] = {}

    def tasks() -> Iterator[tuple[_Key, pd.DataFrame]]:
        for removed, residuals, error in _fold_variants(fold, tested):
            for month, (start, end) in months.items():
                if residuals is None:
                    failed[month, removed] = (None, error)
                    continue
                # Sin fuga: corte `[start, end)` de residuos de test ya proyectados con el
                # factor de train; no se reajusta nada y los meses no comparten filas.
                part = residuals[(residuals.index >= start) & (residuals.index < end)]
                if removed is None:
                    stats[month] = stats[month].join(_coin_stats(part, tested))
                yield (month, removed), part

    graphs = _run_graphs(tasks(), params, jobs)
    graphs.update(failed)
    rows: list[dict[str, object]] = []
    for month in months:
        for row in _coin_rows(month, tested, graphs, stats[month]):
            row["month"] = row.pop("fold")
            rows.append(row)
    return pd.DataFrame(rows, columns=MONTH_COLUMNS)


def _write_table(table: pd.DataFrame, name: str, out_dir: str | Path) -> Path:
    """Escribe `coin_influence_<name>.csv` y devuelve la ruta."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"coin_influence_{name}.csv"
    table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
    return path


def write_coin_influence_tables(
    result: CoinInfluenceResult, *, out_dir: str | Path = TABLES_DIR
) -> list[Path]:
    """Escribe `coin_influence_{coins,folds}.csv` y devuelve las rutas."""
    paths = [_write_table(table, name, out_dir) for name, table in result._asdict().items()]
    logger.info("Tablas de influencia por moneda: %s", ", ".join(map(str, paths)))
    return paths


def write_monthly_influence_table(frame: pd.DataFrame, *, out_dir: str | Path = TABLES_DIR) -> Path:
    """Escribe `coin_influence_months.csv` y devuelve la ruta."""
    path = _write_table(frame, "months", out_dir)
    logger.info("Tabla de influencia por mes: %s", path)
    return path
