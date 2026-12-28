"""Calibracion de la poda del grafo de lead-lag (MIAX-068), fuera de los folds de D-37.

Por fold se construye el grafo una vez y se poda con cada combinacion de suelo de peso y maximo
de entrantes. La regla de eleccion esta fijada antes de ver los datos. Desde MIAX-235 el grafo
puede salir de los 12 meses de train (lead-lag a 1 min o PCMCI a 5 min), como los del modelo.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from miax.eval.beta_study import TABLES_DIR, FoldData, horizon_residuals, load_fold
from miax.eval.factor_sensitivity import SENSITIVITY_MAKERS, fold_edges, returns_edges
from miax.eval.pcmci_vs_corr import HORIZON as PCMCI_HORIZON
from miax.features.panel_store import PANEL_DIR
from miax.graph import METHODS, pcmci_edges, prune_edges, run_pcmci
from miax.ingest.store import DEFAULT_BASE_DIR
from miax.ingest.universe import load_universe
from miax.utils.io import resolve_repo_path
from miax.utils.logging import get_logger
from miax.utils.parallel import run_bounded

logger = get_logger(__name__)

_NUMBER_FORMAT = "%.10g"

DEFAULT_MAX_DENSITY = 0.20
DEFAULT_MIN_IN_COVERAGE = 0.90

WINDOWS = ("test", "train")

# Rejillas por defecto: la de test es la de 068; la de train, la de MIAX-235.
DEFAULT_FLOORS = (0.0, 0.01, 0.015, 0.02)
TRAIN_FLOORS = (0.0, 0.005, 0.01, 0.015, 0.02, 0.03)
DEFAULT_MAX_IN_DEGREES: tuple[int | None, ...] = (3, 5, 8, None)

# Cuatro trimestres de 2022: fuera de los 12 folds de D-37 (2023T1 a 2025T4), para no calibrar
# sobre lo que luego se evalua.
CALIBRATION_TESTS = ("2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01")

METRIC_COLUMNS = [
    "n_nodes",
    "n_edges_raw",
    "n_edges",
    "density",
    "in_coverage",
    "isolated_share",
    "weight_kept",
    "reciprocal_pairs",
]
_COUNT_COLUMNS = ["n_nodes", "n_edges_raw", "n_edges", "reciprocal_pairs"]
FOLD_COLUMNS = ["fold", "min_abs_corr", "max_in_degree", *METRIC_COLUMNS, "error"]
SUMMARY_COLUMNS = ["min_abs_corr", "max_in_degree", "n_folds", *METRIC_COLUMNS]


def _reciprocal_pairs(edges: pd.DataFrame) -> int:
    """Pares no ordenados {a, b} con arista en los dos sentidos."""
    both = edges[["source", "target"]].merge(
        edges[["source", "target"]].rename(columns={"source": "target", "target": "source"}),
        on=["source", "target"],
    )
    return len(both) // 2


def _graph_metrics(raw: pd.DataFrame, pruned: pd.DataFrame, n_nodes: int) -> dict[str, object]:
    """Metricas del grafo podado frente al grafo sin podar de un fold con `n_nodes` nodos."""
    n_edges = len(pruned)
    touched = pd.concat([pruned["source"], pruned["target"]]).nunique()
    raw_weight = float(raw["weight"].sum())
    return {
        "n_nodes": n_nodes,
        "n_edges_raw": len(raw),
        "n_edges": n_edges,
        "density": n_edges / (n_nodes * (n_nodes - 1)) if n_nodes >= 2 else 0.0,
        "in_coverage": pruned["target"].nunique() / n_nodes if n_nodes else np.nan,
        "isolated_share": (n_nodes - touched) / n_nodes if n_nodes else np.nan,
        "weight_kept": float(pruned["weight"].sum()) / raw_weight if len(raw) else np.nan,
        "reciprocal_pairs": _reciprocal_pairs(pruned),
    }


def _typed(table: pd.DataFrame) -> pd.DataFrame:
    """Fija los tipos: `max_in_degree` y los conteos como Int64 (con NA), el resto como float."""
    out = table.copy()
    out["max_in_degree"] = out["max_in_degree"].astype("Int64")
    for column in _COUNT_COLUMNS:
        out[column] = out[column].astype("Int64")
    for column in METRIC_COLUMNS:
        if column not in _COUNT_COLUMNS:
            out[column] = out[column].astype("float64")
    out["min_abs_corr"] = out["min_abs_corr"].astype("float64")
    return out


def _fold_graph(
    fold: FoldData,
    method: str,
    window: str,
    factor: str,
    params: dict[str, object],
    base_dir: str | Path,
) -> tuple[pd.DataFrame | None, str]:
    """Aristas sin podar de un fold, o su error; es funcion de modulo para otro proceso."""
    make_model = SENSITIVITY_MAKERS[factor]
    try:
        if window == "test":
            # El grafo usa un factor ajustado solo con train y aplicado a test (D-03, en
            # `fold_edges`): no anade fuga.
            raw = fold_edges(fold, make_model, **params)  # type: ignore[arg-type]
        elif method == "lead_lag":
            # Sin fuga: factor y grafo solo con [train_start, test_start), antes del test.
            residuals = horizon_residuals(fold, make_model, "1m", part="train")
            raw = returns_edges(residuals, **params)  # type: ignore[arg-type]
        else:
            # Sin fuga: residuos de 5 min solo del train, con barras que cierran antes del test.
            residuals = horizon_residuals(
                fold, make_model, PCMCI_HORIZON, part="train", base_dir=base_dir
            )
            # Sin fuga: tau_min=1, cada causa es anterior a su efecto dentro del train.
            result = run_pcmci(
                residuals,
                tau_max=params["tau_max"],  # type: ignore[arg-type]
                pc_alpha=params["pc_alpha"],  # type: ignore[arg-type]
                vol_window=params["vol_window"],  # type: ignore[arg-type]
                vol_min_periods=params["vol_min_periods"],  # type: ignore[arg-type]
                drop_unusable=True,
            )
            raw = pcmci_edges(
                result,
                alpha=params["alpha"],  # type: ignore[arg-type]
                method=params["fdr_method"],  # type: ignore[arg-type]
                one_per_pair=True,
            )
    except (ValueError, OSError) as exc:  # OSError incluye FileNotFoundError de la cache
        return None, str(exc)
    return raw[["source", "target", "weight"]], ""


def study_pruning(
    tests: Sequence[str] = CALIBRATION_TESTS,
    *,
    floors: Sequence[float] | None = None,
    max_in_degrees: Sequence[int | None] = DEFAULT_MAX_IN_DEGREES,
    universe: pd.DataFrame | None = None,
    factor: str = "mean",
    alpha: float = 0.05,
    fdr_method: str = "bh",
    max_lag: int = 5,
    n_shifts: int = 199,
    min_obs: int = 1000,
    min_shift_rows: int = 1440,
    train_months: int = 12,
    test_months: int = 3,
    min_train_valid_share: float = 0.5,
    rebuild: bool = False,
    base_dir: str | Path = DEFAULT_BASE_DIR,
    cache_dir: str | Path = PANEL_DIR,
    method: str = "lead_lag",
    window: str = "test",
    jobs: int = 1,
    pc_alpha: float = 0.05,
    tau_max: int = 1,
    pcmci_vol_window: int | None = 12,
    pcmci_vol_min_periods: int | None = 6,
) -> pd.DataFrame:
    """Tabla por fold y combinacion (suelo, maximo de entrantes) con las metricas del grafo podado.

    El grafo de cada fold (test o train, segun `window`) se construye una vez y sin `floors` se usa
    la rejilla de esa ventana; un fold que falla deja sus filas con `error`.
    """
    # pcmci solo admite window="train"; con jobs > 1 cada fold va en un proceso.
    if method not in METHODS:
        raise ValueError(f"method {method!r} no esta entre {list(METHODS)}")
    if window not in WINDOWS:
        raise ValueError(f"window {window!r} no esta entre {list(WINDOWS)}")
    if method == "pcmci" and window != "train":
        raise ValueError("method='pcmci' solo admite window='train'")
    if jobs < 1:
        raise ValueError(f"jobs debe ser >= 1: {jobs}")
    if not 0 < pc_alpha < 1:
        raise ValueError(f"pc_alpha debe estar en (0, 1): {pc_alpha}")
    if tau_max < 1:
        raise ValueError(f"tau_max debe ser >= 1: {tau_max}")
    if pcmci_vol_window is not None:
        low = 2 if pcmci_vol_min_periods is None else pcmci_vol_min_periods
        if not 2 <= low <= pcmci_vol_window:
            raise ValueError("se requiere 2 <= pcmci_vol_min_periods <= pcmci_vol_window")
    if factor not in SENSITIVITY_MAKERS:
        raise ValueError(f"factor {factor!r} no esta entre {list(SENSITIVITY_MAKERS)}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha debe estar en (0, 1): {alpha}")
    if fdr_method not in ("bh", "by"):
        raise ValueError(f"fdr_method debe ser 'bh' o 'by': {fdr_method!r}")
    if max_lag < 1:
        raise ValueError(f"max_lag debe ser >= 1: {max_lag}")
    if n_shifts < 1:
        raise ValueError(f"n_shifts debe ser >= 1: {n_shifts}")
    if min_obs < 2:
        raise ValueError(f"min_obs debe ser >= 2: {min_obs}")
    if min_shift_rows <= max_lag:
        raise ValueError(f"min_shift_rows ({min_shift_rows}) debe ser > max_lag ({max_lag})")
    if floors is None:
        floors = TRAIN_FLOORS if window == "train" else DEFAULT_FLOORS
    combos = [(f, k) for f in dict.fromkeys(floors) for k in dict.fromkeys(max_in_degrees)]
    if not combos:
        raise ValueError("hacen falta al menos un suelo y un maximo de entrantes")
    probe = pd.DataFrame({"source": [], "target": [], "weight": []})
    for floor, k in combos:  # prune_edges valida cada valor
        prune_edges(probe, min_abs_corr=floor, max_in_degree=k)
    starts = sorted(dict.fromkeys(pd.Timestamp(text, tz="UTC") for text in tests))
    frame = load_universe() if universe is None else universe
    params: dict[str, object] = {"alpha": alpha, "fdr_method": fdr_method}
    if method == "lead_lag":
        params.update(
            max_lag=max_lag, n_shifts=n_shifts, min_obs=min_obs, min_shift_rows=min_shift_rows
        )
    else:
        params.update(
            pc_alpha=pc_alpha,
            tau_max=tau_max,
            vol_window=pcmci_vol_window,
            vol_min_periods=pcmci_vol_min_periods,
        )
    labels: list[str] = []
    n_nodes: dict[str, int] = {}
    failed: dict[str, str] = {}

    def tasks() -> Iterator[tuple[str, tuple[object, ...]]]:
        for test_start in starts:
            label = f"{test_start:%Y-%m-%d}"  # misma etiqueta que construye `load_fold`
            labels.append(label)
            try:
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
            except (ValueError, OSError) as exc:
                failed[label] = str(exc)
                continue
            n_nodes[label] = len(fold.kept)
            if window == "train":
                # Sin fuga: el test ni llega al calculo del grafo; PCMCI lee su train de la cache.
                fold = fold._replace(returns_test=fold.returns_test.iloc[0:0])
                if method == "pcmci":
                    fold = fold._replace(returns_train=fold.returns_train.iloc[0:0])
            yield label, (fold, method, window, factor, params, base_dir)
            del fold  # no retener los retornos mientras se espera hueco

    graphs = run_bounded(_fold_graph, tasks(), jobs)
    rows: list[dict[str, object]] = []
    for label in labels:
        raw, error = graphs.get(label, (None, failed.get(label, "")))
        if raw is None:
            logger.warning("Fold %s sin grafo: %s", label, error)
        for floor, k in combos:
            row: dict[str, object] = dict.fromkeys(FOLD_COLUMNS, np.nan)
            row.update(fold=label, min_abs_corr=floor, max_in_degree=k, error=error)
            if raw is not None:
                # La poda es una funcion pura sobre las aristas ya calculadas: no anade fuga.
                pruned = prune_edges(raw, min_abs_corr=floor, max_in_degree=k)
                row.update(_graph_metrics(raw, pruned, n_nodes[label]))
                logger.info(
                    "Fold %s floor=%s k=%s: %d de %d aristas",
                    label,
                    floor,
                    k,
                    len(pruned),
                    len(raw),
                )
            rows.append(row)
    return _typed(pd.DataFrame(rows, columns=FOLD_COLUMNS))


def summarize_pruning(folds: pd.DataFrame) -> pd.DataFrame:
    """Mediana entre folds sin error de cada metrica, por combinacion (suelo, maximo)."""
    rows: list[dict[str, object]] = []
    valid = folds[folds["error"] == ""]
    combos = folds[["min_abs_corr", "max_in_degree"]].drop_duplicates()
    for floor, k in combos.itertuples(index=False):
        same_k = valid["max_in_degree"].isna() if pd.isna(k) else valid["max_in_degree"] == k
        part = valid[(valid["min_abs_corr"] == floor) & same_k]
        row: dict[str, object] = {"min_abs_corr": floor, "max_in_degree": k, "n_folds": len(part)}
        for column in METRIC_COLUMNS:
            row[column] = float(part[column].astype("float64").median()) if len(part) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    out["max_in_degree"] = out["max_in_degree"].astype("Int64")
    return out


def choose_pruning(
    folds: pd.DataFrame,
    *,
    max_density: float = DEFAULT_MAX_DENSITY,
    min_in_coverage: float = DEFAULT_MIN_IN_COVERAGE,
) -> pd.Series | None:
    """Combinacion menos agresiva con densidad y cobertura de entrantes aceptables, o `None`.

    Regla fijada antes de ver datos, sobre las medianas entre folds sin error; si el grafo sin podar
    no llega a `min_in_coverage`, se exige su cobertura.
    """
    # Candidata: density <= max_density e in_coverage >= min_in_coverage. Gana la de mas aristas
    # (empate: menor suelo y luego mayor k, con None como infinito). Sin podar: suelo 0, sin maximo.
    lost = folds.loc[folds["error"] != "", "fold"].unique()
    if len(lost):
        logger.warning(
            "Se elige sin %d de %d folds, que tienen error: %s",
            len(lost),
            folds["fold"].nunique(),
            ", ".join(map(str, lost)),
        )
    summary = summarize_pruning(folds)
    unpruned = summary[(summary["min_abs_corr"] == 0) & summary["max_in_degree"].isna()]
    if unpruned.empty:
        logger.warning(
            "La rejilla no lleva (suelo 0, sin maximo): no se puede aplicar el caso de que el "
            "grafo sin podar no llegue a la cobertura"
        )
    elif unpruned["in_coverage"].iloc[0] < min_in_coverage:
        raw_coverage = float(unpruned["in_coverage"].iloc[0])
        logger.warning(
            "Ni el grafo sin podar llega a in_coverage >= %s (%s): se exige no perder cobertura",
            min_in_coverage,
            raw_coverage,
        )
        min_in_coverage = raw_coverage
    ok = (summary["density"] <= max_density) & (summary["in_coverage"] >= min_in_coverage)
    candidates = summary[ok.fillna(False)].copy()
    if candidates.empty:
        logger.warning(
            "Ninguna combinacion cumple density <= %s e in_coverage >= %s",
            max_density,
            min_in_coverage,
        )
        return None
    candidates["_k"] = candidates["max_in_degree"].astype("float64").fillna(np.inf)
    best = candidates.sort_values(
        ["n_edges", "min_abs_corr", "_k"], ascending=[False, True, False], kind="stable"
    ).iloc[0]
    return best.drop("_k")


def write_pruning_tables(
    folds: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    prefix: str,
    out_dir: str | Path = TABLES_DIR,
) -> list[Path]:
    """Escribe `prune_{prefix}_folds.csv` y `prune_{prefix}_summary.csv`; devuelve las rutas."""
    directory = resolve_repo_path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, table in (("folds", folds), ("summary", summary)):
        path = directory / f"prune_{prefix}_{name}.csv"
        table.to_csv(path, index=False, float_format=_NUMBER_FORMAT, lineterminator="\n")
        paths.append(path)
    logger.info("Tablas de poda: %s", ", ".join(str(p) for p in paths))
    return paths
