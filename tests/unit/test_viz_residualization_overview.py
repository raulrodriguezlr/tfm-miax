"""Tests de los ayudantes del notebook de residualizacion (MIAX-227)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax import viz
from miax.eval.beta_study import FoldData
from miax.features.factor_btc import BtcFactor
from miax.features.factor_mean import MeanFactor
from miax.features.factor_pca import PcaFactor
from miax.utils.config import REPO_ROOT
from miax.viz import (
    FACTOR_STYLE,
    FactorStyle,
    FloorSimulation,
    FoldExample,
    floor_simulation,
    fold_example,
    load_or_compute,
    relative_to_repo,
)
from tests.unit.leakage import assert_no_lookahead

N_TRAIN = 1500
N_TEST = 1200
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT"]
MAKERS = {
    "btc": lambda: BtcFactor(min_periods=100),
    "mean": lambda: MeanFactor(min_periods=100),
    "pca": lambda: PcaFactor(min_periods=100),
}


def _returns(n: int, start: str, seed: int) -> pd.DataFrame:
    """Retornos sinteticos con un factor comun y ruido propio, con indice de minutos UTC."""
    rng = np.random.default_rng(seed)
    market = rng.standard_normal(n)
    betas = np.linspace(0.6, 1.4, len(SYMBOLS))
    values = market[:, None] * betas[None, :] + 0.8 * rng.standard_normal((n, len(SYMBOLS)))
    index = pd.date_range(start, periods=n, freq="min", tz="UTC")
    return pd.DataFrame(values * 0.001, index=index, columns=SYMBOLS)


def _fold(test_seed: int = 2) -> FoldData:
    train = _returns(N_TRAIN, "2025-01-01", seed=1)
    test = _returns(N_TEST, train.index[-1] + pd.Timedelta(minutes=1), seed=test_seed)
    return FoldData(
        label="F",
        symbols=SYMBOLS,
        kept=SYMBOLS,
        train_valid=pd.Series(1.0, index=SYMBOLS),
        returns_train=train,
        returns_test=test,
        train_start=train.index[0],
        test_start=test.index[0],
        test_end=test.index[-1],
    )


# --- fold_example -----------------------------------------------------------------------------


def test_fold_example_one_entry_per_maker_with_test_index() -> None:
    """Fold example one entry per maker with test index."""
    fold = _fold()
    out = fold_example(fold, MAKERS)
    assert list(out) == ["btc", "mean", "pca"]
    for example in out.values():
        assert isinstance(example, FoldExample)
        assert example.factor.index.equals(fold.returns_test.index)
        assert example.residuals.index.equals(fold.returns_test.index)
        assert list(example.residuals.columns) == SYMBOLS


def test_fold_example_betas_ignore_test_but_follow_train() -> None:
    """Fold example betas ignore test but follow train."""
    fold = _fold()
    base = fold_example(fold, MAKERS)
    changed_test = fold_example(
        fold._replace(returns_test=_returns(N_TEST, "2025-02-01", 99)), MAKERS
    )
    changed_train = fold_example(
        fold._replace(returns_train=_returns(N_TRAIN, "2025-01-01", 98)), MAKERS
    )
    for name in MAKERS:
        pd.testing.assert_series_equal(base[name].betas, changed_test[name].betas, check_exact=True)
        assert base[name].explained_share == changed_test[name].explained_share or (
            np.isnan(base[name].explained_share) and np.isnan(changed_test[name].explained_share)
        )
        assert not np.allclose(base[name].betas.to_numpy(), changed_train[name].betas.to_numpy())


def test_fold_example_no_lookahead() -> None:
    """Fold example no lookahead."""
    fold = _fold()
    full = pd.concat([fold.returns_train, fold.returns_test])
    cut = fold.test_start

    def run(data: pd.DataFrame) -> object:
        part = fold._replace(
            returns_train=data[data.index < cut], returns_test=data[data.index >= cut]
        )
        out = fold_example(part, MAKERS)
        # Solo lo ajustado en train: betas por modelo (sin indice temporal, se compara entero).
        return {name: example.betas.round(15).to_dict() for name, example in out.items()}

    assert_no_lookahead(run, full, cut, what="fold_example")


def test_fold_example_btc_has_no_beta_against_itself() -> None:
    """Fold example btc has no beta against itself."""
    out = fold_example(_fold(), MAKERS)
    assert "BTCUSDT" not in out["btc"].betas.index
    assert list(out["btc"].betas.index) == SYMBOLS[1:]
    # Los modelos sin simbolo propio conservan todas las monedas.
    assert list(out["mean"].betas.index) == SYMBOLS
    assert list(out["pca"].betas.index) == SYMBOLS
    # El residuo de BTC contra si mismo es NaN, y por tanto su varianza quitada tambien.
    assert out["btc"].residuals["BTCUSDT"].isna().all()
    assert np.isnan(out["btc"].var_removed["BTCUSDT"])


def test_fold_example_explained_share_only_for_pca() -> None:
    """Fold example explained share only for pca."""
    out = fold_example(_fold(), MAKERS)
    assert np.isnan(out["btc"].explained_share)
    assert np.isnan(out["mean"].explained_share)
    assert 0.0 < out["pca"].explained_share <= 1.0


def test_fold_example_var_removed_matches_hand_computation() -> None:
    """Fold example var removed matches hand computation."""
    fold = _fold()
    out = fold_example(fold, MAKERS)
    for name in ("mean", "pca"):
        r, e = fold.returns_test, out[name].residuals
        expected = 1.0 - (e**2).sum() / (r**2).sum()
        pd.testing.assert_series_equal(
            out[name].var_removed, expected.rename("var_removed"), check_names=False, rtol=1e-12
        )
    # BTC: a mano para ETH con su beta de train.
    beta = out["btc"].betas["ETHUSDT"]
    r = fold.returns_test["ETHUSDT"]
    e = r - beta * fold.returns_test["BTCUSDT"]
    assert out["btc"].var_removed["ETHUSDT"] == pytest.approx(1.0 - (e**2).sum() / (r**2).sum())
    assert 0.0 < out["btc"].var_removed["ETHUSDT"] < 1.0


# --- floor_simulation -------------------------------------------------------------------------


@pytest.mark.parametrize("n_coins", [5, 10, 30])
def test_floor_simulation_residual_correlation_hits_floor(n_coins: int) -> None:
    """Floor simulation residual correlation hits floor."""
    sim = floor_simulation(n_coins, 5000)
    assert isinstance(sim, FloorSimulation)
    assert sim.floor == pytest.approx(-1.0 / (n_coins - 1))
    assert sim.residual_pair_mean == pytest.approx(sim.floor, abs=0.02)
    assert sim.raw_pair_mean == pytest.approx(0.5, abs=0.05)  # 1 / (1 + 1) con escalas 1
    assert sim.returns.shape == (5000, n_coins)
    assert sim.residuals.shape == sim.returns.shape


def test_floor_simulation_reproducible_and_seed_dependent() -> None:
    """Floor simulation reproducible and seed dependent."""
    a = floor_simulation(6, 1500, seed=7)
    b = floor_simulation(6, 1500, seed=7)
    c = floor_simulation(6, 1500, seed=8)
    pd.testing.assert_frame_equal(a.returns, b.returns, check_exact=True)
    pd.testing.assert_frame_equal(a.residuals, b.residuals, check_exact=True)
    assert a.residual_pair_mean == b.residual_pair_mean
    assert not a.returns.equals(c.returns)
    assert a.residual_pair_mean != c.residual_pair_mean


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_coins": 2, "n_rows": 2000},
        {"n_coins": 0, "n_rows": 2000},
        {"n_coins": 5, "n_rows": 999},
        {"n_coins": 5, "n_rows": 400, "min_periods": 500},
    ],
)
def test_floor_simulation_rejects_bad_arguments(kwargs: dict[str, int]) -> None:
    """Floor simulation rejects bad arguments."""
    with pytest.raises(ValueError):
        floor_simulation(**kwargs)


def test_floor_simulation_accepts_boundaries() -> None:
    """Floor simulation accepts boundaries."""
    sim = floor_simulation(3, 1000)
    assert sim.floor == pytest.approx(-0.5)


# --- load_or_compute --------------------------------------------------------------------------


class _Spy:
    """Cuenta llamadas a compute y write; write escribe un CSV por ruta."""

    def __init__(self, paths: list[Path], *, skip: Path | None = None) -> None:
        self.paths = paths
        self.skip = skip
        self.computed = 0
        self.written = 0

    def compute(self) -> int:
        self.computed += 1
        return self.computed

    def write(self, value: int) -> None:
        self.written += 1
        for path in self.paths:
            if path != self.skip:
                pd.DataFrame({"a": [value], "b": [2]}).to_csv(path, index=False)


def _paths(tmp_path: Path) -> list[Path]:
    return [tmp_path / "uno.csv", tmp_path / "dos.csv"]


def test_load_or_compute_reads_existing_without_computing(tmp_path: Path) -> None:
    """Load or compute reads existing without computing."""
    paths = _paths(tmp_path)
    for path in paths:
        pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
    spy = _Spy(paths)
    tables = load_or_compute(paths, spy.compute, spy.write)
    assert (spy.computed, spy.written) == (0, 0)
    assert list(tables) == ["uno", "dos"]
    assert tables["uno"].loc[0, "a"] == 1


def test_load_or_compute_computes_when_one_is_missing(tmp_path: Path) -> None:
    """Load or compute computes when one is missing."""
    paths = _paths(tmp_path)
    pd.DataFrame({"a": [0], "b": [0]}).to_csv(paths[0], index=False)
    spy = _Spy(paths)
    tables = load_or_compute(paths, spy.compute, spy.write)
    assert (spy.computed, spy.written) == (1, 1)
    assert paths[1].exists()
    assert tables["uno"].loc[0, "a"] == 1  # se ha sobrescrito con lo calculado


def test_load_or_compute_recompute_forces_calculation(tmp_path: Path) -> None:
    """Load or compute recompute forces calculation."""
    paths = _paths(tmp_path)
    spy = _Spy(paths)
    load_or_compute(paths, spy.compute, spy.write)
    load_or_compute(paths, spy.compute, spy.write)
    assert spy.computed == 1
    tables = load_or_compute(paths, spy.compute, spy.write, recompute=True)
    assert (spy.computed, spy.written) == (2, 2)
    assert tables["dos"].loc[0, "a"] == 2


def test_load_or_compute_missing_required_column(tmp_path: Path) -> None:
    """Load or compute missing required column."""
    paths = _paths(tmp_path)
    spy = _Spy(paths)
    with pytest.raises(ValueError, match="faltan columnas"):
        load_or_compute(paths, spy.compute, spy.write, required_columns={"uno": ["a", "zzz"]})
    tables = load_or_compute(paths, spy.compute, spy.write, required_columns={"uno": ["a", "b"]})
    assert set(tables) == {"uno", "dos"}


def test_load_or_compute_required_key_not_in_paths(tmp_path: Path) -> None:
    """Load or compute required key not in paths."""
    paths = _paths(tmp_path)
    spy = _Spy(paths)
    with pytest.raises(ValueError, match="no esta en paths"):
        load_or_compute(paths, spy.compute, spy.write, required_columns={"tres": ["a"]})


def test_load_or_compute_duplicate_stems(tmp_path: Path) -> None:
    """Load or compute duplicate stems."""
    (tmp_path / "sub").mkdir()
    paths = [tmp_path / "uno.csv", tmp_path / "sub" / "uno.csv"]
    spy = _Spy(paths)
    with pytest.raises(ValueError, match="repetidos"):
        load_or_compute(paths, spy.compute, spy.write)
    assert spy.computed == 0


def test_load_or_compute_empty_paths() -> None:
    """Load or compute empty paths."""
    with pytest.raises(ValueError, match="al menos una"):
        load_or_compute([], lambda: 0, lambda value: None)


def test_load_or_compute_write_that_leaves_file_missing(tmp_path: Path) -> None:
    """Load or compute write that leaves file missing."""
    paths = _paths(tmp_path)
    spy = _Spy(paths, skip=paths[1])
    with pytest.raises(ValueError, match="no ha escrito"):
        load_or_compute(paths, spy.compute, spy.write)
    assert (spy.computed, spy.written) == (1, 1)


# --- FACTOR_STYLE -----------------------------------------------------------------------------

BASES = {"raw": None, "btc": None, "mean": None, "pca": None}
VARIANTS = {
    "loo_mean": "mean",
    "loo_pca": "pca",
    "btc_lag": "btc",
    "mean_lag": "mean",
    "pca_lag": "pca",
}


def test_factor_style_keys_and_plan_colors() -> None:
    """Factor style keys and plan colors."""
    assert set(FACTOR_STYLE) == {
        "raw", "btc", "mean", "pca", "loo_mean", "loo_pca", "btc_lag", "mean_lag", "pca_lag",
    }  # fmt: skip
    assert FACTOR_STYLE["raw"].color == "#4a4a4a"
    assert FACTOR_STYLE["btc"].color == "#eb6834"
    assert FACTOR_STYLE["mean"].color == "#2a78d6"
    assert FACTOR_STYLE["pca"].color == "#1baf7a"


@pytest.mark.parametrize(("variant", "base"), VARIANTS.items())
def test_factor_style_variants_share_color_and_marker_with_base(variant: str, base: str) -> None:
    """Factor style variants share color and marker with base."""
    style, base_style = FACTOR_STYLE[variant], FACTOR_STYLE[base]
    assert style.color == base_style.color
    assert style.marker == base_style.marker
    assert style.linestyle == "--"
    assert style.label != base_style.label


@pytest.mark.parametrize("base", list(BASES))
def test_factor_style_bases_are_solid(base: str) -> None:
    """Factor style bases are solid."""
    assert FACTOR_STYLE[base].linestyle == "-"


def test_factor_style_labels_non_empty_and_unique() -> None:
    """Factor style labels non empty and unique."""
    labels = [style.label for style in FACTOR_STYLE.values()]
    assert all(label.strip() for label in labels)
    assert len(set(labels)) == len(labels)


def test_factor_style_is_immutable() -> None:
    """Factor style is immutable."""
    style = FACTOR_STYLE["btc"]
    assert isinstance(style, FactorStyle)
    with pytest.raises(dataclasses.FrozenInstanceError):
        style.color = "#000000"  # type: ignore[misc]


# --- relative_to_repo -------------------------------------------------------------------------


def test_relative_to_repo_inside_repo() -> None:
    """Relative to repo inside repo."""
    result = relative_to_repo(REPO_ROOT / "docs" / "datos" / "x.csv")
    assert result == "docs/datos/x.csv"
    assert not Path(result).is_absolute()
    assert str(REPO_ROOT) not in result


def test_relative_to_repo_accepts_relative_path() -> None:
    """Relative to repo accepts relative path."""
    assert relative_to_repo("src/miax") == "src/miax"


def test_relative_to_repo_outside_repo_raises(tmp_path: Path) -> None:
    """Relative to repo outside repo raises."""
    # Comportamiento actual: una ruta fuera del repo da ValueError (Path.relative_to).
    with pytest.raises(ValueError):
        relative_to_repo(tmp_path / "fuera.csv")


# --- exports ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "FACTOR_STYLE",
        "FactorStyle",
        "FloorSimulation",
        "FoldExample",
        "floor_simulation",
        "fold_example",
        "load_or_compute",
        "relative_to_repo",
    ],
)
def test_public_names_exported_from_viz(name: str) -> None:
    """Public names exported from viz."""
    assert name in viz.__all__
    assert hasattr(viz, name)
