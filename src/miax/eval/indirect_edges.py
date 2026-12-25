"""Aristas indirectas: por que caen las aristas de correlacion al pasar a PCMCI (MIAX-086).

El reparto se fijo antes de mirar los resultados. A 5 min y 1 barra, cada arista de correlacion
simple que PCMCI quita se asigna al primer paso en que deja de serlo, con estas filas: las de
PCMCI ("rows"), mas el pasado propio de source y target ("own_past") y mas las otras monedas
("others"). El orden alternativo mete las otras monedas antes que el pasado propio. "others" son las
indirectas: a 1 barra, X en t-1 deja de aportar cuando se sabe que hacian las otras monedas en t-1 y
t-2; no es una cadena X -> Z -> Y. El placebo, con las otras monedas desplazadas en el tiempo, solo
comprueba que anadir condicionantes sin relacion no quita aristas.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from miax.eval.beta_study import TABLES_DIR, horizon_residuals, load_fold
from miax.eval.loo_factor import DEFAULT_TESTS
from miax.eval.pcmci_vs_corr import share, simple_corr_pvalues
from miax.features.factor_mean import MeanFactor
from miax.features.panel_store import PANEL_DIR
from miax.graph.fdr import benjamini_hochberg
from miax.graph.pcmci import run_pcmci
from miax.graph.significance import scale_residuals
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.utils.parallel import run_bounded

logger = get_logger(__name__)

HORIZON = "5m"
# Folds que PEPE infla, fuera del resumen "without_pepe" (D-76); otros trains tambien la tienen.
PEPE_TESTS = ("2024-01-01", "2024-04-01", "2024-07-01")
_TAU_MAX = 1
_NUMBER_FORMAT = "%.10g"
# Por debajo de esta varianza residual (de una variable estandarizada) no hay parcial.
_MIN_VARIANCE = 1e-12

_STEPS = ("rows", "own", "others", "full", "placebo")
PAIR_TABLE_COLUMNS = [
    "source",
    "target",
    "n_obs",
    "n_rows",
    "n_own",
    "n_others",
    "val_simple",
    "q_simple",
    *[f"{kind}_{step}" for step in _STEPS for kind in ("val", "q")],
    "val_pcmci",
    "q_pcmci",
    "status",
    "reason",
    "reason_alt",
]
PAIR_COLUMNS = ["fold", *PAIR_TABLE_COLUMNS]
_PROPORTIONS = [
    "others_share_of_drop",
    "others_share_of_simple",
    "others_share_of_drop_alt",
    "others_share_of_simple_alt",
    "others_share_of_judged",
    "others_share_of_judged_alt",
    "lost_real",
    "lost_placebo",
]
METRIC_COLUMNS = [
    "n_simple",
    "n_pcmci",
    "n_drop",
    "drop_rows",
    "drop_own_past",
    "drop_others",
    "drop_rows_alt",
    "drop_own_past_alt",
    "drop_others_alt",
    *_PROPORTIONS,
    "median_shrink",
    "median_row_share",
]
FOLD_COLUMNS = [
    "fold",
    "n_symbols",
    "n_dropped",
    "dropped",
    *METRIC_COLUMNS,
    "max_val_gap",
    "error",
]
SUMMARY_COLUMNS = ["scope", "metric", "n_folds", "median", "min", "max", "pooled"]
SUMMARY_METRICS = ["n_symbols", "n_dropped", *METRIC_COLUMNS, "max_val_gap"]


class IndirectEdgesResult(NamedTuple):
    """Tabla por fold, todos los pares de todos los folds y resumen por ambito."""

    folds: pd.DataFrame
    pairs: pd.DataFrame
    summary: pd.DataFrame


def _correlation(block: np.ndarray) -> np.ndarray:
    """Matriz de correlaciones de las columnas de `block`; una columna constante queda a 0."""
    centered = block - block.mean(axis=0)
    std = centered.std(axis=0)
    centered /= np.where(std > 0, std, 1.0)
    return centered.T @ centered / len(block)


def _partial(corr: np.ndarray, given: Sequence[int]) -> float:
    """Correlacion de las variables 0 y 1 de `corr` dadas las de `given`; `NaN` sin varianza."""
    cov = corr[:2, :2]
    if len(given):
        cross = corr[np.ix_(given, [0, 1])]
        coef = np.linalg.lstsq(corr[np.ix_(given, given)], cross, rcond=None)[0]
        cov = cov - cross.T @ coef
    if not (cov[0, 0] > _MIN_VARIANCE and cov[1, 1] > _MIN_VARIANCE):
        return float("nan")
    return float(np.clip(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]), -1.0, 1.0))


def _student_pvalues(val: np.ndarray, dof: np.ndarray) -> np.ndarray:
    """P-valor bilateral de una correlacion parcial; `NaN` sin valor o con `dof <= 0`."""
    valid = np.isfinite(val) & (dof > 0)
    rest = 1.0 - np.where(valid, val, 0.0) ** 2
    t_value = np.full(val.shape, np.inf)
    np.divide(
        np.abs(val) * np.sqrt(np.where(valid, dof, 1)),
        np.sqrt(np.clip(rest, 0.0, None)),
        out=t_value,
        where=valid & (rest > 0),
    )
    return np.where(valid, 2.0 * stats.t.sf(t_value, np.where(valid, dof, 1)), np.nan)


def decompose_pairs(
    residuals: pd.DataFrame,
    *,
    alpha: float = 0.05,
    pc_alpha: float = 0.05,
    vol_window: int | None = 12,
    vol_min_periods: int | None = 6,
    min_obs: int = 1000,
    min_shift_rows: int = 288,
    min_valid_share: float = 0.5,
    seed: int = 64,
    val_tol: float = 1e-6,
) -> tuple[pd.DataFrame, float]:
    """Contrasta cada par ordenado paso a paso y da el motivo de cada arista que PCMCI quita.

    Devuelve los pares y `max |val_full - val_pcmci|`; si pasa de `val_tol`, `ValueError`.
    """
    residuals = residuals.rename(columns=str)
    # Sin fuga: tau_max=1 con tau_min=1, cada causa es anterior a su efecto dentro del train.
    result = run_pcmci(
        residuals,
        tau_max=_TAU_MAX,
        pc_alpha=pc_alpha,
        vol_window=vol_window,
        vol_min_periods=vol_min_periods,
        min_valid_share=min_valid_share,
        drop_unusable=True,
    )
    symbols = list(result.symbols)
    n = len(symbols)
    kept = residuals[symbols]
    simple = simple_corr_pvalues(
        kept, vol_window=vol_window, vol_min_periods=vol_min_periods, min_obs=min_obs
    )
    # Sin fuga: la volatilidad de t usa solo barras anteriores.
    values = scale_residuals(kept.astype("float64"), vol_window, vol_min_periods).to_numpy()
    first = 2 * _TAU_MAX
    # Sin fuga: la fila t de `lagged[k]` es la barra t-k (k >= 0), nunca una posterior a t.
    lagged = [values[first - lag : len(values) - lag] for lag in range(first + 1)]
    index = {symbol: k for k, symbol in enumerate(symbols)}
    parents = [[(index[s], lag) for s, lag in result.parents[symbol]] for symbol in symbols]

    source, target = np.nonzero(~np.eye(n, dtype=bool))
    size = len(source)
    val = {step: np.full(size, np.nan) for step in _STEPS}
    dof = {step: np.zeros(size, dtype="int64") for step in _STEPS}
    counts = {name: np.zeros(size, dtype="int64") for name in ("n_rows", "n_own", "n_others")}
    for k, (i, j) in enumerate(zip(source.tolist(), target.tolist(), strict=True)):
        # El condicionante MCI de tigramite: padres de Y sin (X, 1) y padres de X una barra atras.
        cond = [node for node in parents[j] if node != (i, 1)]
        # Sin fuga: desplazar los padres de X los lleva mas al pasado (retardos 2).
        cond += [(v, lag + 1) for v, lag in parents[i] if (v, lag + 1) not in cond]
        # Sin fuga: X en t-1 e Y en t; todo el condicionante tiene retardo >= 1.
        columns = [lagged[1][:, i], lagged[0][:, j]] + [lagged[lag][:, v] for v, lag in cond]
        block = np.column_stack(columns)
        block = block[np.isfinite(block).all(axis=1)]
        rows = len(block)
        counts["n_rows"][k] = rows
        if rows < 3:
            continue
        # Como tigramite: un condicionante constante en estas filas no cuenta.
        usable = block.std(axis=0) > 0
        usable[:2] = True
        block = block[:, usable]
        cond = [node for node, ok in zip(cond, usable[2:], strict=True) if ok]
        own = [2 + p for p, (v, _) in enumerate(cond) if v in (i, j)]
        others = [2 + p for p, (v, _) in enumerate(cond) if v not in (i, j)]
        counts["n_own"][k] = len(own)
        counts["n_others"][k] = len(others)
        corr = _correlation(block)
        given = {"rows": [], "own": own, "others": others, "full": own + others}
        for step, chosen in given.items():
            val[step][k] = _partial(corr, chosen)
            dof[step][k] = rows - 2 - len(chosen)
        if rows - min_shift_rows >= min_shift_rows:
            # Semilla por par: no depende del orden de ejecucion.
            rng = np.random.default_rng([seed, i, j])
            shift = int(rng.integers(min_shift_rows, rows - min_shift_rows + 1))
            shifted = block.copy()
            # Sin fuga: es un nulo dentro del train; rota las otras monedas todas a la vez.
            shifted[:, others] = np.roll(block[:, others], shift, axis=0)
            val["placebo"][k] = _partial(_correlation(shifted), own + others)
            dof["placebo"][k] = rows - 2 - len(cond)

    names = np.array(symbols, dtype=object)
    table = pd.DataFrame(
        {
            "source": names[source],
            "target": names[target],
            "n_obs": simple["n_obs"].to_numpy(),
            **counts,
            "val_simple": simple["corr"].to_numpy(),
            "val_pcmci": result.val[:, :, 1][source, target],
        }
    )
    val_pcmci = table["val_pcmci"].to_numpy()
    tested = np.isfinite(val_pcmci)
    gaps = np.abs(val["full"][tested] - val_pcmci[tested])
    max_val_gap = float(np.where(np.isnan(gaps), np.inf, gaps).max()) if gaps.size else np.nan
    if max_val_gap > val_tol:
        raise ValueError(
            f"la parcial completa no reproduce PCMCI (diferencia maxima {max_val_gap:g}): "
            "el reparto no vale"
        )

    p_values = {"simple": simple["p_value"].to_numpy()}
    p_values.update({step: _student_pvalues(val[step], dof[step]) for step in _STEPS})
    p_values["pcmci"] = result.p_value[:, :, 1][source, target]
    # Misma familia de BH en todos los pasos; el placebo no decide quien entra.
    family = np.ones(size, dtype=bool)
    for step, p_value in p_values.items():
        if step != "placebo":
            family &= np.isfinite(p_value)
    edges: dict[str, np.ndarray] = {}
    for step, p_value in p_values.items():
        p_value = np.where(family, p_value, np.nan)
        missing = family & np.isnan(p_value)
        # Un placebo sin hacer cuenta como p=1 para que la m de BH sea la de los demas pasos.
        q_value = benjamini_hochberg(np.where(missing, 1.0, p_value))
        q_value[missing] = np.nan
        table[f"q_{step}"] = q_value
        # NaN <= alpha es False: un contraste sin hacer nunca es arista.
        edges[step] = q_value <= alpha
    for step in _STEPS:
        table[f"val_{step}"] = val[step]

    dropped = edges["simple"] & ~edges["pcmci"]
    table["status"] = np.select(
        [~family, edges["simple"] & edges["pcmci"], dropped, edges["pcmci"]],
        ["untested", "survives", "dropped", "new"],
        default="none",
    )
    table["reason"] = np.select(
        [dropped & ~edges["rows"], dropped & ~edges["own"], dropped],
        ["rows", "own_past", "others"],
        default="",
    )
    table["reason_alt"] = np.select(
        [dropped & ~edges["rows"], dropped & ~edges["others"], dropped],
        ["rows", "others", "own_past"],
        default="",
    )
    return table[PAIR_TABLE_COLUMNS], max_val_gap


def summarize_pairs(table: pd.DataFrame, *, alpha: float = 0.05) -> dict[str, float]:
    """Aristas caidas por motivo, proporciones y control con placebo. `NaN` donde no hay base."""
    edge = {
        step: (table[f"q_{step}"].to_numpy(dtype="float64") <= alpha)
        for step in ("simple", *_STEPS, "pcmci")
    }
    dropped = edge["simple"] & ~edge["pcmci"]
    out: dict[str, float] = {
        "n_simple": int(edge["simple"].sum()),
        "n_pcmci": int(edge["pcmci"].sum()),
        "n_drop": int(dropped.sum()),
    }
    for suffix, column in (("", "reason"), ("_alt", "reason_alt")):
        for reason in ("rows", "own_past", "others"):
            out[f"drop_{reason}{suffix}"] = int((table[column] == reason).sum())
        indirect = out[f"drop_others{suffix}"]
        out[f"others_share_of_drop{suffix}"] = share(indirect, out["n_drop"])
        out[f"others_share_of_simple{suffix}"] = share(indirect, out["n_simple"])
        # Juzgables: las aristas simples que no caen solo por usar las filas de PCMCI.
        judged = out["n_simple"] - out[f"drop_rows{suffix}"]
        out[f"others_share_of_judged{suffix}"] = share(indirect, judged)
    # Control: aristas que aguantan las filas y el pasado propio, las mismas en las dos cifras.
    base = edge["simple"] & edge["rows"] & edge["own"]
    base &= np.isfinite(table["q_placebo"].to_numpy(dtype="float64"))
    out["lost_real"] = share((base & ~edge["full"]).sum(), base.sum())
    out["lost_placebo"] = share((base & ~edge["placebo"]).sum(), base.sum())
    val_own = np.abs(table["val_own"].to_numpy(dtype="float64"))
    shrunk = (table["reason"] == "others").to_numpy() & (val_own > 0)
    val_full = np.abs(table["val_full"].to_numpy(dtype="float64"))
    out["median_shrink"] = (
        float(np.median(val_full[shrunk] / val_own[shrunk])) if shrunk.any() else float("nan")
    )
    # Filas que conserva PCMCI de las que tiene el par, entre las aristas simples.
    n_obs = table["n_obs"].to_numpy(dtype="float64")
    known = edge["simple"] & (n_obs > 0)
    kept = table["n_rows"].to_numpy(dtype="float64")[known] / n_obs[known]
    out["median_row_share"] = float(np.median(kept)) if known.any() else float("nan")
    return out


def _fold_task(
    label: str,
    residuals: pd.DataFrame | None,
    n_symbols: int,
    error: str,
    params: dict[str, object],
) -> tuple[dict[str, object], pd.DataFrame | None]:
    """Fila y pares de un fold; es funcion de modulo para poder ejecutarse en otro proceso."""
    row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
    row.update(fold=label, n_symbols=n_symbols, dropped="", error=error)
    if residuals is None:
        return row, None
    try:
        table, max_val_gap = decompose_pairs(residuals, **params)  # type: ignore[arg-type]
    except ValueError as exc:
        logger.warning("Fold %s sin reparto: %s", label, exc)
        row["error"] = str(exc)
        return row, None
    present = set(table["source"])
    dropped = [str(c) for c in residuals.columns if str(c) not in present]
    row.update(
        n_symbols=len(present),
        n_dropped=len(dropped),
        dropped=";".join(dropped),
        max_val_gap=max_val_gap,
    )
    row.update(summarize_pairs(table, alpha=params["alpha"]))  # type: ignore[arg-type]
    table.insert(0, "fold", label)
    return row, table


def _summary_table(
    folds: pd.DataFrame, pairs: pd.DataFrame, excluded: set[str], *, alpha: float
) -> pd.DataFrame:
    """Mediana, extremos y agregado de cada metrica entre folds validos, por ambito."""
    valid = folds[folds["error"] == ""]
    scopes = {"all": valid, "without_pepe": valid[~valid["fold"].isin(excluded)]}
    rows: list[dict[str, object]] = []
    for scope, chosen in scopes.items():
        inside = pairs[pairs["fold"].isin(set(chosen["fold"]))]
        pooled = summarize_pairs(inside, alpha=alpha) if len(inside) else {}
        for metric in SUMMARY_METRICS:
            column = chosen[metric].astype("float64").dropna()
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "n_folds": len(column),
                    "median": float(column.median()),
                    "min": float(column.min()),
                    "max": float(column.max()),
                    "pooled": pooled.get(metric, np.nan) if metric in _PROPORTIONS else np.nan,
                }
            )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def study_indirect_edges(
    tests: Sequence[str] = DEFAULT_TESTS,
    *,
    universe: pd.DataFrame | None = None,
    jobs: int = 1,
    excluded_tests: Sequence[str] = PEPE_TESTS,
    alpha: float = 0.05,
    pc_alpha: float = 0.05,
    vol_window: int | None = 12,
    vol_min_periods: int | None = 6,
    min_obs: int = 1000,
    min_shift_rows: int = 288,
    min_valid_share: float = 0.5,
    seed: int = 64,
    val_tol: float = 1e-6,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
) -> IndirectEdgesResult:
    """Reparte en cada fold las aristas que PCMCI quita, sobre los residuos de 5 min del train.

    Con `jobs > 1` cada fold se calcula en un proceso; los datos se cargan en el proceso padre.
    `excluded_tests` son los folds que quedan fuera del resumen `without_pepe`.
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
    if min_obs < 3:
        raise ValueError(f"min_obs debe ser >= 3: {min_obs}")
    if min_shift_rows < 1:
        raise ValueError(f"min_shift_rows debe ser >= 1: {min_shift_rows}")
    if not 0 < min_valid_share <= 1:
        raise ValueError(f"min_valid_share debe estar en (0, 1]: {min_valid_share}")
    if seed < 0:
        raise ValueError(f"seed debe ser >= 0: {seed}")
    if not val_tol >= 0:
        raise ValueError(f"val_tol debe ser >= 0: {val_tol}")
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    excluded_starts = {pd.Timestamp(text, tz="UTC") for text in excluded_tests}
    frame = load_universe() if universe is None else universe
    params: dict[str, object] = {
        "alpha": alpha,
        "pc_alpha": pc_alpha,
        "vol_window": vol_window,
        "vol_min_periods": vol_min_periods,
        "min_obs": min_obs,
        "min_shift_rows": min_shift_rows,
        "min_valid_share": min_valid_share,
        "seed": seed,
        "val_tol": val_tol,
    }
    excluded: set[str] = set()

    def tasks() -> Iterator[tuple[pd.Timestamp, tuple[object, ...]]]:
        for test_start in starts:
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
            if test_start in excluded_starts:
                excluded.add(fold.label)
            residuals, error = None, ""
            try:
                # Sin fuga: solo el train del fold, con el factor ajustado en el (D-05).
                residuals = horizon_residuals(fold, MeanFactor, HORIZON, base_dir=base_dir)
            except ValueError as exc:
                logger.warning("Fold %s sin residuos: %s", fold.label, exc)
                error = str(exc)
            yield test_start, (fold.label, residuals, len(fold.kept), error, params)

    # En el orden de las tareas, que es el de los folds.
    outputs = list(run_bounded(_fold_task, tasks(), jobs).values())
    for row, _ in outputs:
        logger.info(
            "Fold %s: n_simple=%s n_drop=%s drop_rows=%s drop_own_past=%s drop_others=%s",
            row["fold"],
            row["n_simple"],
            row["n_drop"],
            row["drop_rows"],
            row["drop_own_past"],
            row["drop_others"],
        )
    folds = pd.DataFrame([row for row, _ in outputs], columns=FOLD_COLUMNS)
    tables = [table for _, table in outputs if table is not None]
    pairs = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=PAIR_COLUMNS)
    summary = _summary_table(folds, pairs, excluded, alpha=alpha)
    return IndirectEdgesResult(folds, pairs, summary)


def write_indirect_edges_tables(
    result: IndirectEdgesResult, *, out_dir: str | Path = TABLES_DIR
) -> list[Path]:
    """Escribe `indirect_edges_{folds,pairs,summary}.csv` y devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in result._asdict().items():
        path = directory / f"indirect_edges_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas de aristas indirectas: %s", ", ".join(map(str, paths)))
    return paths
