"""Los dos productores de aristas sobre el contrato B -> C: correlacion a 1m y PCMCI a 5m."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from miax.graph import (
    build_edges,
    build_fold_graph,
    fdr_table,
    lead_lag_pvalues,
    load_fold_graph,
    pcmci_edges,
    prune_edges,
    run_pcmci,
    save_fold_graph,
)

TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
N_MINUTES = 20_000


def _train_panel() -> pd.DataFrame:
    """Residuos a 1m anteriores al test: AAA adelanta 2 min a BBB y 10 min a CCC."""
    noise = np.random.default_rng(74).normal(size=(N_MINUTES, 3))
    values = noise.copy()
    values[2:, 1] += 0.6 * noise[:-2, 0]
    values[10:, 2] += 0.6 * noise[:-10, 0]
    # Sin fuga: el panel termina un minuto antes del primer minuto de test.
    index = pd.date_range(end=TEST_START - pd.Timedelta(minutes=1), periods=N_MINUTES, freq="1min")
    return pd.DataFrame(values, index=index, columns=["AAA", "BBB", "CCC"])


def _edge_set(edges: pd.DataFrame) -> set[tuple[str, str, int, float]]:
    """Aristas como conjunto (source, target, lag, corr)."""
    return {(r.source, r.target, int(r.lag), float(r.corr)) for r in edges.itertuples()}


def test_both_producers_round_trip_same_fold(tmp_path: Path) -> None:
    """Las aristas de los dos metodos del mismo fold se guardan, recargan y no se pisan."""
    minute = _train_panel()
    bars = minute.resample("5min").sum()
    symbols = list(minute.columns)

    pvalues = lead_lag_pvalues(minute, n_shifts=99, min_shift_rows=100, seed=74)
    lead_lag = prune_edges(build_edges(fdr_table(pvalues)))
    pcmci = pcmci_edges(run_pcmci(bars, tau_max=3), one_per_pair=True)

    paths = {}
    for method, interval, edges in (("lead_lag", "1m", lead_lag), ("pcmci", "5m", pcmci)):
        graph = build_fold_graph(
            edges,
            symbols,
            test_start=TEST_START,
            estimation_start=minute.index[0],
            estimation_end=TEST_START,
            factor="mean",
            method=method,
            interval=interval,
        )
        paths[method] = save_fold_graph(graph, cache_dir=tmp_path)
    assert paths["lead_lag"] != paths["pcmci"]

    first, second = load_fold_graph(paths["lead_lag"]), load_fold_graph(paths["pcmci"])
    assert _edge_set(first.to_edges()) == _edge_set(lead_lag)
    assert _edge_set(second.to_edges()) == _edge_set(pcmci)

    # A 1m solo cabe el enlace de 2 min (max_lag 5); a 5m el de 10 min es el retardo 2.
    a, b, c = (first.symbols.index(s) for s in symbols)
    assert first.lag_minutes[a, b] == 2
    assert first.lag[a, c] == 0
    assert second.lag_minutes[a, c] == 10
    assert (second.method, second.interval) == ("pcmci", "5m")
