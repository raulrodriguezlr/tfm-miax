"""PCMCI frente a correlacion cruzada: que aristas quita el filtro causal (MIAX-085).

En cada fold se contrastan los mismos pares sobre los residuos de 5 min del train con tres metodos:
permutacion (Epica 4), correlacion con p analitico y PCMCI. De la primera a la segunda solo cambia
el p-valor. PCMCI ademas condiciona a los padres que elige para source y target (otras monedas y
su propio pasado) y, con huecos, pierde las filas donde falte un condicionante: una arista que cae
mezcla autocorrelacion propia, otras monedas y cambio de muestra, sin separar los tres efectos.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from miax.eval.beta_study import TABLES_DIR, FoldData, horizon_residuals, load_fold
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph.fdr import benjamini_hochberg
from miax.graph.lead_lag import lag_sweep
from miax.graph.pcmci import run_pcmci
from miax.graph.significance import lead_lag_pvalues, scale_residuals
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger

logger = get_logger(__name__)

HORIZON = "5m"
_NUMBER_FORMAT = "%.10g"
_BLAS_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
SIMPLE_COLUMNS = ["source", "target", "corr", "n_obs", "p_value"]
PAIR_TABLE_COLUMNS = [
    "source",
    "target",
    "corr",
    "n_obs",
    "p_perm",
    "q_perm",
    "p_simple",
    "q_simple",
    "val_pcmci",
    "p_pcmci",
    "q_pcmci",
    "edge_perm",
    "edge_simple",
    "edge_pcmci",
    "status",
]
PAIR_COLUMNS = ["fold", *PAIR_TABLE_COLUMNS]
METRIC_COLUMNS = [
    "n_pairs",
    "n_untested",
    "n_perm",
    "n_simple",
    "n_pcmci",
    "n_survive",
    "n_drop",
    "n_new",
    "survive_share",
    "drop_share",
    "new_share",
    "weight_removed_share",
    "sign_agreement",
    "median_val_ratio",
    "jaccard_perm_simple",
    "jaccard_simple_pcmci",
    "median_abs_corr_drop",
    "median_abs_corr_survive",
]
FOLD_COLUMNS = ["fold", "n_symbols", "n_dropped", "dropped", "n_rows", *METRIC_COLUMNS, "error"]
SUMMARY_COLUMNS = ["metric", "n_folds", "median", "min", "max"]
SUMMARY_METRICS = ["n_symbols", "n_dropped", "n_rows", *METRIC_COLUMNS]


class PcmciVsCorrResult(NamedTuple):
    """Tabla por fold, todos los pares de todos los folds y resumen entre folds validos."""

    folds: pd.DataFrame
    pairs: pd.DataFrame
    summary: pd.DataFrame


def simple_corr_pvalues(
    residuals: pd.DataFrame,
    *,
    vol_window: int | None,
    vol_min_periods: int | None,
    min_obs: int = 1000,
) -> pd.DataFrame:
    """Correlacion a 1 barra de cada par ordenado con p analitico bilateral (t de Student, n-2).

    `n_obs` son las filas completas del par; sin correlacion o con menos de 3 filas, p es `NaN`.
    """
    # Sin fuga: la volatilidad de t usa solo barras anteriores.
    scaled = scale_residuals(residuals, vol_window, vol_min_periods)
    # Sin fuga: retardo 1, la causa en t-1 es anterior al efecto en t; se llama con el train.
    sweep = lag_sweep(scaled, lags=[1], min_obs=min_obs)
    off = ~np.eye(len(sweep.symbols), dtype=bool)
    corr = sweep.corr[:, :, 0][off]
    n_obs = sweep.n_obs[:, :, 0][off]
    dof = n_obs - 2
    valid = np.isfinite(corr) & (dof > 0)
    # Con |r| = 1 el denominador es 0: t infinito y p = 0, sin dividir.
    rest = 1.0 - np.where(valid, corr, 0.0) ** 2
    t_value = np.full(corr.shape, np.inf)
    np.divide(
        np.abs(corr) * np.sqrt(np.where(valid, dof, 1)),
        np.sqrt(np.clip(rest, 0.0, None)),
        out=t_value,
        where=valid & (rest > 0),
    )
    p_value = np.where(valid, 2.0 * stats.t.sf(t_value, np.where(valid, dof, 1)), np.nan)
    symbols = np.array(sweep.symbols, dtype=object)
    source, target = np.nonzero(off)
    return pd.DataFrame(
        {
            "source": symbols[source],
            "target": symbols[target],
            "corr": corr,
            "n_obs": n_obs.astype("int64"),
            "p_value": p_value,
        },
        columns=SIMPLE_COLUMNS,
    )


def pair_table(
    residuals: pd.DataFrame,
    *,
    alpha: float = 0.05,
    pc_alpha: float = 0.05,
    vol_window: int | None = 12,
    vol_min_periods: int | None = 6,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 288,
    min_valid_share: float = 0.5,
    seed: int = 64,
) -> pd.DataFrame:
    """Los tres contrastes de cada par ordenado a 1 barra, con su q de BH y su arista.

    Las monedas que PCMCI descarta salen de los tres metodos; `min_shift_rows` cuenta filas.
    """
    residuals = residuals.rename(columns=str)
    # Sin fuga: tau_max=1 con tau_min=1, cada causa es anterior a su efecto dentro del train.
    result = run_pcmci(
        residuals,
        tau_max=1,
        pc_alpha=pc_alpha,
        vol_window=vol_window,
        vol_min_periods=vol_min_periods,
        min_valid_share=min_valid_share,
        drop_unusable=True,
    )
    symbols = list(result.symbols)
    # Misma familia de contrastes en los tres metodos.
    kept = residuals[symbols]
    simple = simple_corr_pvalues(
        kept, vol_window=vol_window, vol_min_periods=vol_min_periods, min_obs=min_obs
    )
    # Sin fuga: retardo 1 y nulo circular sobre el mismo train, sin ver el test.
    perm = lead_lag_pvalues(
        kept,
        lags=[1],
        n_shifts=n_shifts,
        min_shift_rows=min_shift_rows,
        seed=seed,
        min_obs=min_obs,
        vol_window=vol_window,
        vol_min_periods=vol_min_periods,
    )
    # Las tres salidas van en orden C de la matriz N x N sin diagonal.
    off = ~np.eye(len(symbols), dtype=bool)
    table = simple.rename(columns={"p_value": "p_simple"})
    table["p_perm"] = perm["p_value"].to_numpy(dtype="float64")
    table["val_pcmci"] = result.val[:, :, 1][off]
    table["p_pcmci"] = result.p_value[:, :, 1][off]
    # Misma familia de BH: un par sin alguno de los tres contrastes sale de los tres.
    p_columns = ["p_perm", "p_simple", "p_pcmci"]
    untested = table[p_columns].isna().any(axis=1)
    table.loc[untested, p_columns] = np.nan
    for method in ("perm", "simple", "pcmci"):
        table[f"q_{method}"] = benjamini_hochberg(table[f"p_{method}"].to_numpy())
        # NaN <= alpha es False: un contraste sin hacer nunca es arista.
        table[f"edge_{method}"] = table[f"q_{method}"] <= alpha
    table["status"] = np.select(
        [
            untested,
            table["edge_simple"] & table["edge_pcmci"],
            table["edge_simple"],
            table["edge_pcmci"],
        ],
        ["untested", "survives", "dropped", "new"],
        default="none",
    )
    return table[PAIR_TABLE_COLUMNS]


def _share(part: float, total: float) -> float:
    """Cociente; `NaN` si no hay base."""
    return float(part / total) if total > 0 else float("nan")


def compare_pairs(table: pd.DataFrame) -> dict[str, float]:
    """Cuenta que aristas sobreviven, caen y aparecen al condicionar. `NaN` donde no hay base."""
    perm = table["edge_perm"].to_numpy(dtype=bool)
    simple = table["edge_simple"].to_numpy(dtype=bool)
    pcmci = table["edge_pcmci"].to_numpy(dtype=bool)
    survive, drop, new = simple & pcmci, simple & ~pcmci, ~simple & pcmci
    corr = table["corr"].to_numpy(dtype="float64")
    val = table["val_pcmci"].to_numpy(dtype="float64")
    weight = np.abs(corr)
    out: dict[str, float] = dict.fromkeys(METRIC_COLUMNS, float("nan"))
    untested = int((table["status"] == "untested").sum())
    out.update(
        n_pairs=len(table) - untested,
        n_untested=untested,
        n_perm=int(perm.sum()),
        n_simple=int(simple.sum()),
        n_pcmci=int(pcmci.sum()),
        n_survive=int(survive.sum()),
        n_drop=int(drop.sum()),
        n_new=int(new.sum()),
    )
    out["survive_share"] = _share(survive.sum(), simple.sum())
    out["drop_share"] = _share(drop.sum(), simple.sum())
    out["new_share"] = _share(new.sum(), pcmci.sum())
    out["weight_removed_share"] = _share(weight[drop].sum(), weight[simple].sum())
    out["jaccard_perm_simple"] = _share((perm & simple).sum(), (perm | simple).sum())
    out["jaccard_simple_pcmci"] = _share(survive.sum(), (simple | pcmci).sum())
    if survive.any():
        out["sign_agreement"] = float((np.sign(val[survive]) == np.sign(corr[survive])).mean())
        nonzero = survive & (weight > 0)
        if nonzero.any():
            out["median_val_ratio"] = float(np.median(np.abs(val[nonzero]) / weight[nonzero]))
        out["median_abs_corr_survive"] = float(np.median(weight[survive]))
    if drop.any():
        out["median_abs_corr_drop"] = float(np.median(weight[drop]))
    return out


def _failed_row(label: str, n_symbols: int, error: str) -> dict[str, object]:
    """Fila de un fold que fallo: todo NaN salvo identificadores y mensaje."""
    row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
    row.update(fold=label, n_symbols=n_symbols, dropped="", error=error)
    return row


def _compare_fold(
    label: str, residuals: pd.DataFrame, params: dict[str, object]
) -> tuple[dict[str, object], pd.DataFrame | None]:
    """Fila y pares de un fold; es funcion de modulo para poder ejecutarse en otro proceso."""
    try:
        table = pair_table(residuals, **params)  # type: ignore[arg-type]
    except ValueError as exc:
        logger.warning("Fold %s sin comparacion: %s", label, exc)
        return _failed_row(label, residuals.shape[1], str(exc)), None
    present = set(table["source"])
    dropped = [str(c) for c in residuals.columns if str(c) not in present]
    row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
    row.update(
        fold=label,
        n_symbols=len(present),
        n_dropped=len(dropped),
        dropped=";".join(dropped),
        n_rows=len(residuals),
        error="",
    )
    row.update(compare_pairs(table))
    table.insert(0, "fold", label)
    return row, table


@contextmanager
def _limited_blas_threads(threads: int) -> Iterator[None]:
    """Fija los hilos BLAS que heredan los procesos hijos y restaura el entorno al salir."""
    previous = {name: os.environ.get(name) for name in _BLAS_VARIABLES}
    os.environ.update(dict.fromkeys(_BLAS_VARIABLES, str(threads)))
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Mediana, minimo y maximo de cada metrica entre los folds sin error."""
    valid = folds[folds["error"] == ""]
    rows: list[dict[str, object]] = []
    for metric in SUMMARY_METRICS:
        column = valid[metric].astype("float64").dropna()
        rows.append(
            {
                "metric": metric,
                "n_folds": len(column),
                "median": float(column.median()),
                "min": float(column.min()),
                "max": float(column.max()),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def study_pcmci_vs_corr(
    tests: Sequence[str] = DEFAULT_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    jobs: int = 1,
    alpha: float = 0.05,
    pc_alpha: float = 0.05,
    vol_window: int | None = 12,
    vol_min_periods: int | None = 6,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 288,
    min_valid_share: float = 0.5,
    seed: int = 64,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> PcmciVsCorrResult:
    """Compara en cada fold los tres metodos sobre los residuos de 5 min del train.

    Con `jobs > 1` cada fold se contrasta en un proceso; los datos se cargan en el proceso padre.
    """
    # Parametros de la API: se validan antes de cargar datos para no esconderlos como error de fold.
    if jobs < 1:
        raise ValueError(f"jobs debe ser >= 1: {jobs}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if not 0 < pc_alpha < 1:
        raise ValueError(f"pc_alpha debe estar en (0, 1): {pc_alpha}")
    if vol_window is not None:
        low = 2 if vol_min_periods is None else vol_min_periods
        if not 2 <= low <= vol_window:
            raise ValueError(
                f"se requiere 2 <= vol_min_periods <= vol_window: {vol_min_periods}, {vol_window}"
            )
    if n_shifts < 1:
        raise ValueError(f"n_shifts debe ser >= 1: {n_shifts}")
    if min_obs < 3:
        raise ValueError(f"min_obs debe ser >= 3: {min_obs}")
    if min_shift_rows <= 1:
        raise ValueError(f"min_shift_rows debe ser > 1: {min_shift_rows}")
    if not 0 < min_valid_share <= 1:
        raise ValueError(f"min_valid_share debe estar en (0, 1]: {min_valid_share}")
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
    params: dict[str, object] = {
        "alpha": alpha,
        "pc_alpha": pc_alpha,
        "vol_window": vol_window,
        "vol_min_periods": vol_min_periods,
        "n_shifts": n_shifts,
        "min_obs": min_obs,
        "min_shift_rows": min_shift_rows,
        "min_valid_share": min_valid_share,
        "seed": seed,
    }

    def residuals_of(test_start: pd.Timestamp) -> tuple[FoldData, pd.DataFrame | None, str]:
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
        try:
            # Sin fuga: solo el train del fold, con el factor ajustado en el (D-05).
            return fold, horizon_residuals(fold, MeanFactor, HORIZON, base_dir=base_dir), ""
        except ValueError as exc:
            logger.warning("Fold %s sin residuos: %s", fold.label, exc)
            return fold, None, str(exc)

    outputs: list[tuple[dict[str, object], pd.DataFrame | None]] = []
    if jobs == 1:
        for test_start in starts:
            fold, residuals, error = residuals_of(test_start)
            if residuals is None:
                outputs.append((_failed_row(fold.label, len(fold.kept), error), None))
            else:
                outputs.append(_compare_fold(fold.label, residuals, params))
    else:
        threads = max(1, (os.cpu_count() or 1) // jobs)
        pending: list[Future | tuple[dict[str, object], None]] = []
        with _limited_blas_threads(threads):
            pool = ProcessPoolExecutor(max_workers=jobs)
            try:
                for test_start in starts:
                    fold, residuals, error = residuals_of(test_start)
                    if residuals is None:
                        pending.append((_failed_row(fold.label, len(fold.kept), error), None))
                    else:
                        pending.append(pool.submit(_compare_fold, fold.label, residuals, params))
                # En el orden de envio, que es el de los folds.
                outputs = [p.result() if isinstance(p, Future) else p for p in pending]
            finally:
                # Ante un fallo no esperado no se empiezan los folds en cola.
                pool.shutdown(cancel_futures=True)

    for row, _ in outputs:
        logger.info(
            "Fold %s: n_perm=%s n_simple=%s n_pcmci=%s n_survive=%s n_drop=%s n_new=%s",
            row["fold"],
            row["n_perm"],
            row["n_simple"],
            row["n_pcmci"],
            row["n_survive"],
            row["n_drop"],
            row["n_new"],
        )
    folds = pd.DataFrame([row for row, _ in outputs], columns=FOLD_COLUMNS)
    tables = [table for _, table in outputs if table is not None]
    pairs = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=PAIR_COLUMNS)
    return PcmciVsCorrResult(folds, pairs, _summarize(folds))


def write_pcmci_vs_corr_tables(
    result: PcmciVsCorrResult, *, out_dir: str | Path = TABLES_DIR
) -> list[Path]:
    """Escribe `pcmci_vs_corr_{folds,pairs,summary}.csv` y devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in result._asdict().items():
        path = directory / f"pcmci_vs_corr_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas de PCMCI frente a correlacion: %s", ", ".join(map(str, paths)))
    return paths
