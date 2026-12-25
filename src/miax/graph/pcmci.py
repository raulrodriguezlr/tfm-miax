"""PCMCI con `ParCorr` sobre los residuos de un fold (MIAX-079)."""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from miax.graph.edges import EDGE_COLUMNS
from miax.graph.fdr import FdrMethod, benjamini_hochberg
from miax.graph.significance import DEFAULT_VOL_WINDOW, scale_residuals
from miax.graph.tigramite_input import to_tigramite
from miax.utils.logging import get_logger

log = get_logger(__name__)

# Las de `build_edges` sin `n_obs`: PCMCI no la da por contraste.
PCMCI_EDGE_COLUMNS = [c for c in EDGE_COLUMNS if c != "n_obs"]


@dataclass(frozen=True)
class PcmciResult:
    """Matrices `(N, N, tau_max+1)`: `[i, j, lag]` es `i` en `t-lag` -> `j` en `t` (D-47).

    El retardo 0 es `NaN` (no se contrasta); la diagonal son los autorretardos `i -> i`.
    """

    val: np.ndarray
    p_value: np.ndarray
    symbols: tuple[str, ...]
    tau_max: int
    pc_alpha: float
    vol_window: int | None
    dropped: tuple[str, ...]
    # Pares ordenados candidatos evaluados; `None` = PCMCI completo (MIAX-083).
    n_candidates: int | None = None
    # Condicionantes de la fase PC1 por moneda, como `(moneda, retardo >= 1)` (MIAX-086).
    parents: dict[str, tuple[tuple[str, int], ...]] | None = None


def _is_int_at_least(value: object, minimum: int) -> bool:
    """Indica si el valor es un entero (no `bool`) mayor o igual que `minimum`."""
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum


def _as_finite_float(residuals: pd.DataFrame) -> pd.DataFrame:
    """Pasa los residuos a `float64` y rechaza `inf`, que el escalado convertiria en `NaN`."""
    try:
        values = residuals.astype("float64")
    except (TypeError, ValueError) as exc:
        raise ValueError("los residuos deben ser numericos") from exc
    if np.isinf(values.to_numpy()).any():
        raise ValueError("los residuos no pueden contener inf")
    return values


def _check_common_rows(
    residuals: pd.DataFrame, symbols: tuple[str, ...], tau_max: int, max_shown: int = 5
) -> None:
    """Lanza `ValueError` si algun par ordenado no tiene filas completas en algun retardo."""
    kept = set(symbols)
    mask = np.isfinite(residuals.to_numpy())[:, [str(c) in kept for c in residuals.columns]]
    mask = mask.astype("float64")
    empty: list[str] = []
    for lag in range(1, tau_max + 1):
        # Sin fuga: solo cuenta filas con la causa en t-lag y el efecto en t, ambas del train.
        counts = mask[:-lag].T @ mask[lag:]
        empty += [
            f"{symbols[i]} -> {symbols[j]} (retardo {lag})" for i, j in np.argwhere(~(counts > 0))
        ]
    if empty:
        raise ValueError(
            f"{len(empty)} contrastes sin ninguna fila en comun: {', '.join(empty[:max_shown])}"
        )


def _mask_untestable(
    val: np.ndarray,
    p_value: np.ndarray,
    symbols: tuple[str, ...],
    max_shown: int = 5,
    testable: np.ndarray | None = None,
) -> None:
    """Pone `NaN` (en el sitio) en los contrastes que tigramite no hizo y avisa.

    Con `testable` (modo restringido) solo mira esos contrastes; el resto no se pidio.
    """
    # tigramite deja `val=0, p=1` o `NaN` segun la constante sea 0 o no.
    untested = ((val == 0) & (p_value == 1)) | np.isnan(p_value)
    untested[:, :, 0] = False
    if testable is not None:
        untested &= testable
    if not untested.any():
        return
    # NaN y no p=1: asi no cuentan en la `m` de BH (D-02, MIAX-080).
    val[untested] = np.nan
    p_value[untested] = np.nan
    shown = [
        f"{symbols[i]} -> {symbols[j]} (retardo {lag})"
        for i, j, lag in np.argwhere(untested)[:max_shown]
    ]
    log.warning(
        "PCMCI: %d contrastes sin hacer (serie constante o muy pocas filas), quedan NaN: %s",
        int(untested.sum()),
        ", ".join(shown),
    )


def _candidate_pairs(candidates: pd.DataFrame, known: set[str]) -> list[tuple[str, str]]:
    """Valida columnas, vacio y simbolos desconocidos de `candidates` y devuelve sus pares."""
    for column in ("source", "target"):
        if column not in candidates.columns:
            raise ValueError(f"candidates necesita la columna {column!r}")
    if candidates.empty:
        raise ValueError("candidates esta vacio: no hay ningun par que contrastar")
    pairs = [(str(a), str(b)) for a, b in zip(candidates["source"], candidates["target"])]
    unknown = sorted({s for pair in pairs for s in pair if s not in known})
    if unknown:
        raise ValueError(f"candidates tiene simbolos que no estan en los residuos: {unknown}")
    return pairs


def candidate_links(
    candidates: pd.DataFrame,
    symbols: Iterable[str],
    tau_max: int,
    *,
    known: Iterable[str] | None = None,
) -> dict[int, dict[tuple[int, int], str]]:
    """Construye el `link_assumptions` de tigramite: autorretardos y candidatos `source -> target`.

    Cada candidato lleva los retardos `1..tau_max` con tipo `'-?>'` (`'-->'` lo daria existente).
    Los simbolos fuera de `symbols` pero en `known` se ignoran con aviso; los no `known` dan error.
    """
    if not _is_int_at_least(tau_max, 1):
        raise ValueError(f"tau_max debe ser un entero >= 1: {tau_max!r}")
    symbols = tuple(symbols)
    index = {symbol: k for k, symbol in enumerate(symbols)}
    known_set = set(index) if known is None else {str(s) for s in known} | set(index)
    pairs = _candidate_pairs(candidates, known_set)
    absent = sorted({s for pair in pairs for s in pair if s not in index})
    if absent:
        log.warning("PCMCI: candidatos con monedas descartadas por validez, se ignoran: %s", absent)

    # Toda moneda es clave (tigramite supone ausente lo que falta) y lleva sus autorretardos.
    links: dict[int, dict[tuple[int, int], str]] = {
        j: {(j, -lag): "-?>" for lag in range(1, int(tau_max) + 1)} for j in range(len(symbols))
    }
    seen: set[tuple[int, int]] = set()
    for source, target in pairs:
        if source not in index or target not in index or source == target:
            continue
        i, j = index[source], index[target]
        if (i, j) in seen:
            continue
        seen.add((i, j))
        for lag in range(1, int(tau_max) + 1):
            links[j][(i, -lag)] = "-?>"
    if not seen:
        raise ValueError("ningun candidato util: todos son diagonal o monedas descartadas")
    return links


def run_pcmci(
    residuals: pd.DataFrame,
    tau_max: int = 5,
    *,
    pc_alpha: float = 0.05,
    vol_window: int | None = DEFAULT_VOL_WINDOW,
    vol_min_periods: int | None = None,
    max_conds_dim: int | None = None,
    max_conds_py: int | None = None,
    max_conds_px: int | None = None,
    min_valid_share: float = 0.5,
    drop_unusable: bool = False,
    candidates: pd.DataFrame | None = None,
) -> PcmciResult:
    """Ejecuta PCMCI con `ParCorr` en los retardos `1..tau_max`, sin corregir por FDR (MIAX-080).

    Con `vol_window` la serie se escala antes por su volatilidad pasada (D-49). Con `candidates`
    (`source`, `target`, de los mismos datos de train o anteriores: con datos de test seria fuga)
    solo se contrastan esos pares; el resto queda con `p=1` y `val=0` (MIAX-083).
    """
    if not _is_int_at_least(tau_max, 1):
        raise ValueError(f"tau_max debe ser un entero >= 1: {tau_max!r}")
    # None o una lista harian que tigramite eligiera pc_alpha por su cuenta: no se admiten.
    if not isinstance(pc_alpha, Real) or not 0 < pc_alpha < 1:
        raise ValueError(f"pc_alpha debe ser un numero en (0, 1): {pc_alpha!r}")
    limits = {
        "max_conds_dim": max_conds_dim,
        "max_conds_py": max_conds_py,
        "max_conds_px": max_conds_px,
    }
    for name, value in limits.items():
        if value is not None and not _is_int_at_least(value, 0):
            raise ValueError(f"{name} debe ser None o un entero >= 0: {value!r}")

    # Imports perezosos: importar miax.graph no debe cargar tigramite.
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    start = time.perf_counter()
    # Sin fuga: la volatilidad de t usa solo minutos anteriores (ParCorr supone que es fija).
    residuals = scale_residuals(_as_finite_float(residuals), vol_window, vol_min_periods)
    if candidates is not None:
        # Falla antes de adaptar los datos si la lista de candidatos es invalida.
        _candidate_pairs(candidates, {str(c) for c in residuals.columns})
    # Sin fuga: cada contraste usa solo sus filas completas, sin rellenar huecos con 0 (D-02).
    data = to_tigramite(residuals, min_valid_share=min_valid_share, drop_unusable=drop_unusable)
    _check_common_rows(residuals, data.symbols, int(tau_max))
    link_assumptions = None
    if candidates is not None:
        # Sin fuga: solo restringe que pares se contrastan; no mira filas ni nada posterior.
        link_assumptions = candidate_links(
            candidates, data.symbols, int(tau_max), known=[str(c) for c in residuals.columns]
        )
    # Sin `link_assumptions` la llamada es identica a la de siempre.
    extra = {} if link_assumptions is None else {"link_assumptions": link_assumptions}
    pcmci = PCMCI(
        dataframe=data.dataframe,
        cond_ind_test=ParCorr(significance="analytic"),
        verbosity=0,
    )
    # Sin fuga: tau_min=1, cada causa es estrictamente anterior a su efecto dentro del train.
    try:
        results = pcmci.run_pcmci(
            tau_min=1,
            tau_max=int(tau_max),
            pc_alpha=pc_alpha,
            max_conds_dim=max_conds_dim,
            max_conds_py=max_conds_py,
            max_conds_px=max_conds_px,
            fdr_method="none",
            **extra,
        )
    except ValueError as exc:
        if "No valid samples" not in str(exc):
            raise
        raise ValueError(
            "un contraste condicionado se ha quedado sin filas completas: "
            "los huecos de los residuos lo vacian"
        ) from exc
    val = np.array(results["val_matrix"], dtype="float64")
    p_value = np.array(results["p_matrix"], dtype="float64")
    # tigramite deja val=0 y p=1 en el retardo 0, que parecerian contrastes hechos.
    val[:, :, 0] = np.nan
    p_value[:, :, 0] = np.nan
    testable = None
    n_candidates = None
    if link_assumptions is not None:
        n = len(data.symbols)
        testable = np.zeros((n, n, int(tau_max) + 1), dtype=bool)
        for j, parents in link_assumptions.items():
            for i, neg_lag in parents:
                testable[i, j, -neg_lag] = True
        n_candidates = int(testable[:, :, 1].sum()) - n
        # Lo no pedido queda con p=1 y val=0 (no NaN): la familia de BH sigue siendo la completa.
        val[~testable] = 0.0
        p_value[~testable] = 1.0
        val[:, :, 0] = np.nan
        p_value[:, :, 0] = np.nan
    _mask_untestable(val, p_value, data.symbols, testable=testable)
    # tigramite da los padres como (indice, -retardo).
    parents = {
        data.symbols[j]: tuple((data.symbols[i], -int(neg_lag)) for i, neg_lag in chosen)
        for j, chosen in pcmci.all_parents.items()
    }
    log.info(
        "PCMCI: %d monedas, %d filas, tau_max=%d, pc_alpha=%g, vol_window=%s, %.1f s",
        len(data.symbols),
        len(data.index),
        tau_max,
        pc_alpha,
        vol_window,
        time.perf_counter() - start,
    )
    if n_candidates is not None:
        log.info("PCMCI restringido: %d candidatos", n_candidates)
    return PcmciResult(
        val=val,
        p_value=p_value,
        symbols=data.symbols,
        tau_max=int(tau_max),
        pc_alpha=float(pc_alpha),
        vol_window=vol_window,
        dropped=data.dropped,
        n_candidates=n_candidates,
        parents=parents,
    )


def pcmci_qvalues(result: PcmciResult, *, method: FdrMethod = "bh") -> np.ndarray:
    """Q-valores FDR `[i, j, lag]` de una ejecucion de PCMCI (MIAX-080).

    La diagonal, el retardo 0 y los contrastes sin hacer quedan `NaN`.
    """
    n = len(result.symbols)
    expected = (n, n, result.tau_max + 1)
    # Copia: las mascaras de abajo no pueden tocar result.p_value.
    p_value = np.array(result.p_value, dtype="float64")
    if p_value.shape != expected:
        raise ValueError(f"p_value tiene forma {p_value.shape} y se esperaba {expected}")
    # Familia: pares i != j y todos los retardos juntos, porque cada retardo es un contraste propio.
    p_value[:, :, 0] = np.nan
    # Los autorretardos no son aristas entre monedas y sus p pequenos aflojarian el corte.
    p_value[np.arange(n), np.arange(n), :] = np.nan
    q_value = benjamini_hochberg(p_value, method=method)
    log.info("FDR %s de PCMCI: m=%d", method, int(np.count_nonzero(~np.isnan(p_value))))
    return q_value


def pcmci_edges(
    result: PcmciResult,
    *,
    alpha: float = 0.05,
    method: FdrMethod = "bh",
    one_per_pair: bool = False,
) -> pd.DataFrame:
    """Aristas `source -> target` con `q <= alpha`, una por retardo (MIAX-081).

    Con `one_per_pair` (necesario para podar o montar el grafo) queda por par el retardo de mayor
    `|val|` (empate: el mas corto).
    """
    if not isinstance(alpha, Real) or not 0 < alpha < 1:
        raise ValueError(f"alpha debe ser un numero en (0, 1): {alpha!r}")
    q_value = pcmci_qvalues(result, method=method)
    val = np.asarray(result.val, dtype="float64")
    if val.shape != q_value.shape:
        raise ValueError(f"val tiene forma {val.shape} y p_value {q_value.shape}")

    # Sin fuga: funcion pura sobre un resultado ya calculado dentro del fold.
    # NaN <= alpha es False: un contraste sin hacer nunca es arista.
    source, target, lag = np.nonzero(q_value <= alpha)
    corr = val[source, target, lag]
    if not np.isfinite(corr).all():
        raise ValueError("hay contrastes significativos con val no finito")

    symbols = np.array(result.symbols, dtype=object)
    out = pd.DataFrame(
        {
            "source": pd.Series(symbols[source], dtype=str),
            "target": pd.Series(symbols[target], dtype=str),
            "lag": pd.array(lag, dtype="Int64"),
            "weight": np.abs(corr),
            "corr": corr,
            "sign": np.sign(corr).astype("int64"),
            "q_value": q_value[source, target, lag],
        },
        columns=PCMCI_EDGE_COLUMNS,
    )
    out = out.sort_values(
        ["weight", "source", "target", "lag"], ascending=[False, True, True, True], kind="stable"
    )
    if one_per_pair:
        # Con ese orden, la primera fila de cada par es la de mayor |val| y retardo mas corto.
        out = out.drop_duplicates(["source", "target"])
    out = out.reset_index(drop=True)
    m = int(np.count_nonzero(~np.isnan(q_value)))
    log.info("aristas PCMCI: %d de %d contrastes, alpha=%g, %s", len(out), m, alpha, method)
    return out
