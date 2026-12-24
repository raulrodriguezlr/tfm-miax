"""Control de liquidez (MIAX-217): cuanto del lead-lag es solo el liquido adelantando al iliquido.

En cada fold de D-37 se construye el grafo de D-54 sobre los residuos de test (con la poda de D-58)
y se cruza la direccion de las aristas con la liquidez de cada moneda en ese mismo test. Es
descriptivo: la liquidez no entra en ningun ajuste ni cambia el grafo.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from miax.eval.beta_study import TABLES_DIR, FoldData, load_fold
from miax.eval.factor_sensitivity import fold_residuals
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph import (
    DEFAULT_MAX_IN_DEGREE,
    DEFAULT_MIN_ABS_CORR,
    build_edges,
    fdr_table,
    lead_lag_pvalues,
    prune_edges,
)
from miax.graph.network import node_metrics
from miax.ingest.store import DEFAULT_BASE_DIR, load_klines
from miax.ingest.universe import load_universe, to_ms
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.utils.parallel import limited_blas_threads

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"
# Holgura al comparar un estadistico permutado con el observado (sumas en otro orden).
_TIE_TOLERANCE = 1e-12
# Medida de liquidez -> columna de las klines.
LIQUIDITY_MEASURES: dict[str, str] = {"quote_volume": "quote_asset_volume", "trades": "num_trades"}

DIRECTION_COLUMNS = ["n_used", "n_ties", "share_count", "share_weight", "excess"]
MEASURE_COLUMNS = [
    "n_missing",
    *DIRECTION_COLUMNS,
    "p_excess",
    "n_pairs",
    "asym_spearman",
    "p_asym",
    "net_spearman",
    "p_net",
]
FOLD_COLUMNS = [
    "fold",
    "measure",
    "n_symbols",
    "excluded",
    "n_edges_significant",
    "n_edges",
    *MEASURE_COLUMNS,
    "error",
]
COIN_COLUMNS = [
    "fold",
    "symbol",
    *LIQUIDITY_MEASURES,
    "out_strength",
    "in_strength",
    "net_strength",
]
DECISION_COLUMNS = [
    "measure",
    "n_folds",
    "n_sig_positive",
    "n_sig",
    "median_excess",
    "median_abs_excess",
    "median_share_count",
    "median_share_weight",
    "median_asym_spearman",
    "median_net_spearman",
    "verdict",
    "note",
    "excluded",
]


class LiquidityResult(NamedTuple):
    """Tabla por fold y medida, decision por medida y liquidez y fuerza de cada moneda."""

    folds: pd.DataFrame
    decision: pd.DataFrame
    coins: pd.DataFrame


def coin_liquidity(
    symbols: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    base_dir: str | Path = DEFAULT_BASE_DIR,
) -> pd.DataFrame:
    """Mediana por minuto con operaciones de cada medida en `[start, end)`; `NaN` sin dato."""
    out = pd.DataFrame(
        np.nan,
        index=pd.Index(list(symbols), name="symbol"),
        columns=list(LIQUIDITY_MEASURES),
        dtype="float64",
    )
    for symbol in symbols:
        # Sin fuga: descriptivo del mismo periodo que las aristas, no entra en ningun ajuste;
        # `end - 1` deja fuera la vela que abre en `end`.
        candles = load_klines(
            symbol,
            "1m",
            base_dir=base_dir,
            start_ms=to_ms(start),
            end_ms=to_ms(end) - 1,
            columns=list(LIQUIDITY_MEASURES.values()),
        )
        # Vela valida de D-18: con operaciones.
        traded = candles[candles["num_trades"] > 0]
        if len(traded):
            for measure, column in LIQUIDITY_MEASURES.items():
                out.loc[symbol, measure] = float(traded[column].median())
    return out


def _usable(liquidity: pd.Series) -> pd.Series:
    """Monedas con liquidez finita y positiva, ordenadas por simbolo."""
    values = liquidity.astype("float64")
    return values[np.isfinite(values) & (values > 0)].sort_index()


def _edge_arrays(edges: pd.DataFrame, names: pd.Index) -> tuple[np.ndarray, ...]:
    """Posiciones de `source` y `target` y peso de las aristas con las dos monedas en `names`."""
    source = names.get_indexer(edges["source"])
    target = names.get_indexer(edges["target"])
    known = (source >= 0) & (target >= 0)
    weight = edges["weight"].to_numpy(dtype="float64")
    return source[known], target[known], weight[known]


def _excess(
    values: np.ndarray, source: np.ndarray, target: np.ndarray, weight: np.ndarray
) -> np.ndarray:
    """`2 * share - 1` en peso de cada fila de `values` (liquidez por moneda); empates fuera."""
    side = np.sign(values[:, source] - values[:, target])
    total = np.abs(side) @ weight
    return np.divide(side @ weight, total, out=np.full(len(values), np.nan), where=total > 0)


def liquidity_direction(edges: pd.DataFrame, liquidity: pd.Series) -> dict[str, float]:
    """Fraccion de aristas cuya `source` es mas liquida que `target`, en numero y en peso.

    Los empates y las aristas con una moneda sin dato no cuentan; `NaN` si no queda ninguna.
    """
    coins = _usable(liquidity)
    values = coins.to_numpy()
    source, target, weight = _edge_arrays(edges, coins.index)
    side = np.sign(values[source] - values[target])
    used = side != 0
    out = dict.fromkeys(DIRECTION_COLUMNS, float("nan"))
    out.update(n_used=int(used.sum()), n_ties=int((~used).sum()))
    if used.any():
        excess = float(_excess(values[None, :], source, target, weight)[0])
        out["share_count"] = float((side[used] > 0).mean())
        out["excess"] = excess
        out["share_weight"] = (excess + 1.0) / 2.0
    return out


def _spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman de cada fila de `x` con el vector `y`; `NaN` si alguno es constante."""
    if y.size < 3:
        return np.full(len(x), np.nan)
    ry = stats.rankdata(y)
    rx = stats.rankdata(x, axis=1)
    ry = ry - ry.mean()
    rx = rx - rx.mean(axis=1, keepdims=True)
    norm = np.sqrt((rx**2).sum(axis=1) * (ry**2).sum())
    return np.divide(rx @ ry, norm, out=np.full(len(x), np.nan), where=norm > 0)


def _pair_arrays(pairs: pd.DataFrame, names: pd.Index) -> tuple[np.ndarray, ...]:
    """Por par sin orden, sus dos posiciones y `|corr(i->j)| - |corr(j->i)|`; sin `NaN`."""
    n = len(names)
    source = names.get_indexer(pairs["source"])
    target = names.get_indexer(pairs["target"])
    known = (source >= 0) & (target >= 0)
    corr = np.full((n, n), np.nan)
    corr[source[known], target[known]] = np.abs(pairs["corr"].to_numpy(dtype="float64")[known])
    i, j = np.triu_indices(n, k=1)
    diff = corr[i, j] - corr[j, i]
    valid = np.isfinite(diff)
    return i[valid], j[valid], diff[valid]


def _asymmetry(values: np.ndarray, i: np.ndarray, j: np.ndarray, diff: np.ndarray) -> np.ndarray:
    """Spearman de cada fila de `values` contando cada par en sus dos sentidos."""
    # El sentido de un par sin orden es arbitrario: con los dos, el resultado no depende de el.
    ratio = np.log(values[:, i]) - np.log(values[:, j])
    return _spearman_rows(np.hstack([ratio, -ratio]), np.concatenate([diff, -diff]))


def pair_asymmetry(pairs: pd.DataFrame, liquidity: pd.Series) -> dict[str, float]:
    """Spearman entre `|corr(i->j)| - |corr(j->i)|` y `log(liq_i / liq_j)`, y numero de pares."""
    coins = _usable(liquidity)
    i, j, diff = _pair_arrays(pairs, coins.index)
    rho = float(_asymmetry(coins.to_numpy()[None, :], i, j, diff)[0])
    return {"n_pairs": int(diff.size), "asym_spearman": rho}


def permutation_pvalue(observed: float, null: np.ndarray) -> float:
    """`(1 + #{|nulo| >= |observado|}) / (1 + n)` a dos colas, sin contar los nulos `NaN`."""
    finite = null[np.isfinite(null)]
    if not np.isfinite(observed) or not finite.size:
        return float("nan")
    extreme = int((np.abs(finite) >= abs(observed) - _TIE_TOLERANCE).sum())
    return (1.0 + extreme) / (1.0 + finite.size)


def liquidity_measures(
    edges: pd.DataFrame,
    pairs: pd.DataFrame,
    net_strength: pd.Series,
    liquidity: pd.Series,
    *,
    n_perm: int = 999,
    seed: int = 64,
) -> dict[str, float]:
    """Las medidas de un fold para una liquidez, con p al permutar la liquidez entre monedas.

    `net_strength` lleva todas las monedas del fold: las que no tienen liquidez se cuentan aparte.
    """
    if n_perm < 1:
        raise ValueError(f"n_perm debe ser >= 1: {n_perm}")
    coins = _usable(liquidity.reindex(net_strength.index))
    values = coins.to_numpy()
    order = np.tile(np.arange(len(coins)), (n_perm, 1))
    shuffled = values[np.random.default_rng(seed).permuted(order, axis=1)]

    out: dict[str, float] = {"n_missing": len(net_strength) - len(coins)}
    out.update(liquidity_direction(edges, coins))
    source, target, weight = _edge_arrays(edges, coins.index)
    out["p_excess"] = permutation_pvalue(out["excess"], _excess(shuffled, source, target, weight))

    out.update(pair_asymmetry(pairs, coins))
    i, j, diff = _pair_arrays(pairs, coins.index)
    out["p_asym"] = permutation_pvalue(out["asym_spearman"], _asymmetry(shuffled, i, j, diff))

    net = net_strength.loc[coins.index].to_numpy(dtype="float64")
    out["net_spearman"] = float(_spearman_rows(values[None, :], net)[0])
    out["p_net"] = permutation_pvalue(out["net_spearman"], _spearman_rows(shuffled, net))
    return out


def fold_graph(
    fold: FoldData,
    *,
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aristas significativas (las de `fold_edges`) y correlacion de todos los pares del test."""
    # Sin fuga: factor ajustado en train y nulo circular dentro del propio test (D-05).
    table = lead_lag_pvalues(
        fold_residuals(fold, MeanFactor),
        max_lag=max_lag,
        n_shifts=n_shifts,
        min_obs=min_obs,
        min_shift_rows=min_shift_rows,
    )
    edges = build_edges(fdr_table(table, alpha, method=fdr_method))  # type: ignore[arg-type]
    pairs = table[["leader", "follower", "corr"]].rename(
        columns={"leader": "source", "follower": "target"}
    )
    return edges, pairs


def _failed_rows(label: str, n_symbols: int, excluded: str, error: str) -> list[dict[str, object]]:
    """Filas de un fold que fallo, una por medida: todo NaN salvo identificadores y mensaje."""
    rows: list[dict[str, object]] = []
    for measure in LIQUIDITY_MEASURES:
        row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
        row.update(fold=label, measure=measure, n_symbols=n_symbols, excluded=excluded, error=error)
        rows.append(row)
    return rows


def _fold_task(
    fold: FoldData,
    liquidity: pd.DataFrame,
    excluded: str,
    params: dict[str, object],
) -> tuple[list[dict[str, object]], pd.DataFrame | None]:
    """Filas y monedas de un fold; es funcion de modulo para poder ejecutarse en otro proceso."""
    try:
        significant, pairs = fold_graph(fold, **params["graph"])  # type: ignore[arg-type]
        edges = prune_edges(significant, **params["prune"])  # type: ignore[arg-type]
        nodes = node_metrics(edges, fold.kept)
        measures = {
            measure: liquidity_measures(
                edges,
                pairs,
                nodes["net_strength"],
                liquidity[measure],
                **params["perm"],  # type: ignore[arg-type]
            )
            for measure in LIQUIDITY_MEASURES
        }
    except ValueError as exc:  # FactorFitError, datos insuficientes y PageRank sin converger
        logger.warning("Fold %s sin control de liquidez: %s", fold.label, exc)
        return _failed_rows(fold.label, len(fold.kept), excluded, str(exc)), None
    rows = [
        {
            "fold": fold.label,
            "measure": measure,
            "n_symbols": len(fold.kept),
            "excluded": excluded,
            "n_edges_significant": len(significant),
            "n_edges": len(edges),
            **values,
            "error": "",
        }
        for measure, values in measures.items()
    ]
    coins = liquidity.join(nodes[["out_strength", "in_strength", "net_strength"]], how="right")
    coins = coins.rename_axis("symbol").reset_index()
    coins.insert(0, "fold", fold.label)
    return rows, coins[COIN_COLUMNS]


def decide_liquidity(
    folds: pd.DataFrame,
    *,
    min_folds_explains: int = 9,
    max_folds_not: int = 3,
    min_median_excess: float = 0.5,
    max_median_abs_excess: float = 0.1,
    perm_alpha: float = 0.05,
    expected_folds: int = 12,
    excluded: str = "",
) -> pd.DataFrame:
    """Regla fijada antes de ver los datos sobre `excess` y su p, por medida de liquidez.

    Con folds de menos, "no la explica" solo se da si los que faltan no la pueden cambiar.
    """
    rows: list[dict[str, object]] = []
    for measure in LIQUIDITY_MEASURES:
        valid = folds[
            (folds["measure"] == measure)
            & (folds["error"] == "")
            & folds["excess"].notna()
            & folds["p_excess"].notna()
        ]
        excess = valid["excess"].astype("float64")
        significant = valid["p_excess"].astype("float64") < perm_alpha
        row: dict[str, object] = dict.fromkeys(DECISION_COLUMNS, np.nan)
        row.update(
            measure=measure,
            n_folds=len(valid),
            n_sig_positive=int((significant & (excess > 0)).sum()),
            n_sig=int(significant.sum()),
            median_excess=float(excess.median()),
            median_abs_excess=float(excess.abs().median()),
            excluded=excluded,
        )
        for column in ("share_count", "share_weight", "asym_spearman", "net_spearman"):
            row[f"median_{column}"] = float(valid[column].astype("float64").median())
        missing = max(expected_folds - len(valid), 0)
        if not len(valid):
            row["verdict"] = "sin datos"
        elif (
            row["n_sig_positive"] >= min_folds_explains
            and row["median_excess"] >= min_median_excess
        ):
            row["verdict"] = "la liquidez explica la direccion"
        elif row["n_sig"] + missing <= max_folds_not or (
            not missing and row["median_abs_excess"] < max_median_abs_excess
        ):
            # Por conteo, aunque todos los que faltan salieran significativos.
            row["verdict"] = "no la explica"
        elif missing:
            row["verdict"] = "sin datos suficientes"
        else:
            row["verdict"] = "en parte"
        row["note"] = (
            f"solo {len(valid)} de {expected_folds} folds validos"
            if len(valid) < expected_folds
            else ""
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=DECISION_COLUMNS)


def study_liquidity(
    tests: Sequence[str] = DEFAULT_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    exclude: Sequence[str] = (),
    jobs: int = 1,
    n_perm: int = 999,
    seed: int = 64,
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    min_abs_corr: float = DEFAULT_MIN_ABS_CORR,
    max_in_degree: int | None = DEFAULT_MAX_IN_DEGREE,
    min_folds_explains: int = 9,
    max_folds_not: int = 3,
    min_median_excess: float = 0.5,
    max_median_abs_excess: float = 0.1,
    perm_alpha: float = 0.05,
    expected_folds: int = 12,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> LiquidityResult:
    """Cruza en cada fold la direccion del grafo de D-54 con la liquidez y decide por medida.

    `exclude` quita monedas antes de ajustar el factor y `jobs > 1` reparte los folds en procesos.
    """
    # Parametros de la API: se validan antes de cargar datos para no esconderlos como error de fold.
    if jobs < 1:
        raise ValueError(f"jobs debe ser >= 1: {jobs}")
    if n_perm < 1:
        raise ValueError(f"n_perm debe ser >= 1: {n_perm}")
    if not 0 < alpha < 1 or not 0 < perm_alpha < 1:
        raise ValueError(f"alpha y perm_alpha deben estar en (0, 1): {alpha}, {perm_alpha}")
    if fdr_method not in ("bh", "by"):
        raise ValueError(f"fdr_method debe ser 'bh' o 'by': {fdr_method!r}")
    if max_lag < 1 or n_shifts < 1 or min_obs < 2 or min_shift_rows <= max_lag:
        raise ValueError("se requiere max_lag y n_shifts >= 1, min_obs >= 2 y min_shift_rows mayor")
    if isinstance(exclude, str):
        raise TypeError(f"exclude debe ser una lista de simbolos, no un texto: {exclude!r}")
    removed = set(exclude)
    found: set[str] = set()
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
    params: dict[str, object] = {
        "graph": {
            "alpha": alpha,
            "fdr_method": fdr_method,
            "max_lag": max_lag,
            "n_shifts": n_shifts,
            "min_obs": min_obs,
            "min_shift_rows": min_shift_rows,
        },
        "prune": {"min_abs_corr": min_abs_corr, "max_in_degree": max_in_degree},
        "perm": {"n_perm": n_perm, "seed": seed},
    }

    def load(test_start: pd.Timestamp) -> tuple[FoldData, pd.DataFrame, str]:
        fold = load_fold(
            test_start,
            universe=frame,
            train_months=train_months,
            test_months=test_months,
            min_train_valid_share=min_train_valid_share,
            rebuild=rebuild,
            base_dir=base_dir,
            cache_dir=cache_dir,
        )
        out = [s for s in fold.kept if s in removed]
        found.update(out)
        if out:
            # Se quitan antes del ajuste: no entran en el factor ni en el grafo.
            kept = [s for s in fold.kept if s not in removed]
            fold = fold._replace(
                kept=kept,
                returns_train=fold.returns_train[kept],
                returns_test=fold.returns_test[kept],
            )
        liquidity = coin_liquidity(fold.kept, fold.test_start, fold.test_end, base_dir=base_dir)
        return fold, liquidity, ";".join(out)

    outputs: list[tuple[list[dict[str, object]], pd.DataFrame | None]] = []
    if jobs == 1:
        outputs = [_fold_task(*load(test_start), params) for test_start in starts]
    else:
        threads = max(1, (os.cpu_count() or 1) // jobs)
        futures: list[Future] = []
        running: set[Future] = set()
        with limited_blas_threads(threads):
            pool = ProcessPoolExecutor(max_workers=jobs)
            try:
                for test_start in starts:
                    # Los retornos de 1 min pesan: no se carga otro fold hasta que haya hueco.
                    if len(running) >= jobs:
                        done, running = wait(running, return_when=FIRST_COMPLETED)
                        for finished in done:
                            finished.result()  # un fallo inesperado para aqui, sin cargar mas
                    future = pool.submit(_fold_task, *load(test_start), params)
                    futures.append(future)
                    running.add(future)
                # En el orden de envio, que es el de los folds.
                outputs = [future.result() for future in futures]
            finally:
                # Ante un fallo no esperado no se empiezan los folds en cola.
                pool.shutdown(cancel_futures=True)

    if removed - found:
        logger.warning("Sin quitar en ningun fold: %s", ", ".join(sorted(removed - found)))
    rows = [row for fold_rows, _ in outputs for row in fold_rows]
    for row in rows:
        logger.info(
            "Fold %s %s: excess=%s p=%s asym=%s net=%s",
            row["fold"],
            row["measure"],
            row["excess"],
            row["p_excess"],
            row["asym_spearman"],
            row["net_spearman"],
        )
    folds = pd.DataFrame(rows, columns=FOLD_COLUMNS)
    tables = [coins for _, coins in outputs if coins is not None]
    coins = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=COIN_COLUMNS)
    decision = decide_liquidity(
        folds,
        min_folds_explains=min_folds_explains,
        max_folds_not=max_folds_not,
        min_median_excess=min_median_excess,
        max_median_abs_excess=max_median_abs_excess,
        perm_alpha=perm_alpha,
        expected_folds=expected_folds,
        excluded=";".join(sorted(removed)),
    )
    return LiquidityResult(folds, decision, coins)


def write_liquidity_tables(
    result: LiquidityResult, *, out_dir: str | Path = TABLES_DIR
) -> list[Path]:
    """Escribe `liquidity_{folds,decision,coins}.csv` y devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in result._asdict().items():
        path = directory / f"liquidity_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas del control de liquidez: %s", ", ".join(map(str, paths)))
    return paths
