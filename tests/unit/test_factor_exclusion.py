"""Tests de la exclusion de monedas del factor comun y de quien la aplica (MIAX-246)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from miax.eval import beta_study, epps_control, idiosyncratic_signal, loo_factor, market_lag
from miax.eval.beta_study import FoldData, compare_schemes, drop_symbols, horizon_residuals
from miax.eval.factor_sensitivity import fold_edges, fold_residuals
from miax.features.factor import FactorModel, NoFactor, ols_betas
from miax.features.factor_btc import BtcFactor
from miax.features.factor_lagged import LaggedFactor
from miax.features.factor_loo import LooMeanFactor, LooPcaFactor
from miax.features.factor_mean import MeanFactor
from miax.features.factor_pca import PcaFactor
from miax.viz.residualization_overview import fold_example
from tests.unit.synthetic_fold import SYMBOLS as CACHE_SYMBOLS
from tests.unit.synthetic_fold import load_short, synthetic_data, write_cache

COINS = ["BTCUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "XXXUSDT"]
OUT = "XXXUSDT"
USED = [c for c in COINS if c != OUT]

MEAN_MAKERS: dict[str, Callable[[], FactorModel]] = {
    "mean": lambda: MeanFactor(min_periods=100),
    "loo_mean": lambda: LooMeanFactor(min_periods=100),
    "lagged_mean": lambda: LaggedFactor(MeanFactor(min_periods=100), min_periods=100),
}
OTHER_MAKERS: dict[str, Callable[[], FactorModel]] = {
    "pca": lambda: PcaFactor(min_periods=100),
    "btc": lambda: BtcFactor(min_periods=100),
    "loo_pca": lambda: LooPcaFactor(min_periods=100),
    "none": NoFactor,
}


def _returns(start: str, rows: int, seed: int) -> pd.DataFrame:
    """Retornos de 1 min con un factor comun."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=rows, freq="min", tz="UTC")
    common = rng.normal(0.0, 0.001, (rows, 1))
    data = common * np.linspace(0.5, 1.5, len(COINS)) + rng.normal(0.0, 0.001, (rows, len(COINS)))
    return pd.DataFrame(data, index=index, columns=COINS)


def _train_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _returns("2024-03-29", 4320, 1), _returns("2024-04-01", 2880, 2)


def _altered(returns: pd.DataFrame) -> pd.DataFrame:
    """Los mismos retornos salvo los de la moneda excluida."""
    out = returns.copy()
    out[OUT] = np.random.default_rng(99).normal(0.0, 0.5, len(out))
    return out


# --- modelos -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(MEAN_MAKERS))
def test_excluded_coin_does_not_move_the_factor(name: str) -> None:
    """Alterar la excluida no cambia ni un bit del factor ni de los residuos de las demas."""
    train, test = _train_test()
    make = MEAN_MAKERS[name]
    base = make().excluding([OUT]).fit(train)
    other = make().excluding([OUT]).fit(_altered(train))
    factors, altered_factors = base.factors(test), other.factors(_altered(test))
    residuals, altered_residuals = base.transform(test), other.transform(_altered(test))
    pd.testing.assert_frame_equal(factors, altered_factors, check_exact=True)
    if name == "loo_mean":
        loo, altered_loo = base.loo_factors(test), other.loo_factors(_altered(test))
        pd.testing.assert_frame_equal(loo[USED], altered_loo[USED], check_exact=True)
    pd.testing.assert_frame_equal(residuals[USED], altered_residuals[USED], check_exact=True)
    assert not residuals[OUT].equals(altered_residuals[OUT])
    # Control: sin excluir, la alteracion si mueve los residuos de las demas.
    plain = make().fit(train).transform(test)
    assert not plain[USED].equals(make().fit(_altered(train)).transform(_altered(test))[USED])


@pytest.mark.parametrize("name", ["mean", "lagged_mean"])
def test_factor_is_the_hand_mean_and_excluded_keeps_beta_and_residual(name: str) -> None:
    """El factor es la media a mano de las no excluidas; la excluida tiene beta y residuo."""
    train, test = _train_test()
    model = MEAN_MAKERS[name]().excluding([OUT]).fit(train)
    factor = model.factors(test).iloc[:, 0]
    np.testing.assert_allclose(factor, test[USED].mean(axis=1), rtol=0, atol=1e-15)
    betas = model.betas
    expected = ols_betas(train, train[USED].mean(axis=1), min_periods=100)
    assert list(betas.index) == COINS
    np.testing.assert_allclose(betas[OUT], expected[OUT])
    residual = model.transform(test)[OUT]
    assert residual.notna().mean() > 0.99
    if name == "mean":
        np.testing.assert_allclose(residual, test[OUT] - betas[OUT] * factor, atol=1e-15)


def test_loo_factor_is_the_hand_mean_of_the_other_included_coins() -> None:
    """LOO: media de las demas no excluidas; la excluida recibe la media de todas las incluidas."""
    train, test = _train_test()
    model = MEAN_MAKERS["loo_mean"]().excluding([OUT]).fit(train)
    factors, residuals = model.loo_factors(test), model.transform(test)
    np.testing.assert_allclose(model.factors(test).iloc[:, 0], test[USED].mean(axis=1), atol=1e-15)
    for k, coin in enumerate(COINS):
        others = [c for c in USED if c != coin]
        np.testing.assert_allclose(factors.iloc[:, k], test[others].mean(axis=1), atol=1e-15)
    assert residuals[OUT].notna().all()


def test_min_valid_share_counts_only_included_coins() -> None:
    """La fraccion de validos se mide sobre las no excluidas, en los dos sentidos."""
    train, test = _train_test()
    coins = ["AAAUSDT", "BBBUSDT", "CCCUSDT", OUT]
    train, test = train[coins], test[coins].copy()
    test.iloc[0, [1, 2]] = np.nan  # solo AAA y la excluida: 1/3 de las incluidas
    test.iloc[1, [2, 3]] = np.nan  # AAA y BBB: 2/3 de las incluidas, 2/4 del total
    mean = MeanFactor(min_valid_share=0.5, min_periods=100).excluding([OUT]).fit(train)
    assert np.isnan(mean.factors(test).iloc[0, 0])
    strict = MeanFactor(min_valid_share=0.6, min_periods=100).excluding([OUT]).fit(train)
    assert strict.factors(test).iloc[1, 0] == pytest.approx(test.iloc[1, [0, 1]].mean())
    loo = LooMeanFactor(min_valid_share=0.6, min_periods=100).excluding([OUT]).fit(train)
    factors = loo.loo_factors(test)
    # Para la excluida cuentan 3 incluidas (2/3 valen); para CCC, las otras 2 (2/2).
    assert factors.iloc[1, 3] == pytest.approx(test.iloc[1, [0, 1]].mean())
    assert factors.iloc[1, 2] == pytest.approx(test.iloc[1, [0, 1]].mean())
    # Para AAA las otras incluidas son BBB y CCC: en la fila 1 solo hay 1/2.
    assert np.isnan(factors.iloc[1, 0])


@pytest.mark.parametrize("name", list(MEAN_MAKERS))
@pytest.mark.parametrize("symbols", [(), ("NOPEUSDT",)])
def test_nothing_to_exclude_gives_the_exact_same_result(
    name: str, symbols: tuple[str, ...]
) -> None:
    """Sin excluidas, o con excluidas que no estan en la entrada, todo es identico."""
    train, test = _train_test()
    plain = MEAN_MAKERS[name]().fit(train)
    other = MEAN_MAKERS[name]().excluding(symbols).fit(train)
    pd.testing.assert_frame_equal(plain.transform(test), other.transform(test), check_exact=True)
    pd.testing.assert_frame_equal(plain.factors(test), other.factors(test), check_exact=True)


@pytest.mark.parametrize("name", list(MEAN_MAKERS))
def test_all_excluded_and_exclude_after_fit_raise(name: str) -> None:
    """Sin ninguna moneda para la media hay error claro; excluir tras `fit`, tambien."""
    train, test = _train_test()
    with pytest.raises(ValueError, match="todas excluidas"):
        MEAN_MAKERS[name]().excluding(COINS).fit(train)
    fitted = MEAN_MAKERS[name]().fit(train)
    before = fitted.transform(test)
    with pytest.raises(ValueError, match="antes de fit"):
        fitted.excluding([OUT])
    pd.testing.assert_frame_equal(before, fitted.transform(test), check_exact=True)


@pytest.mark.parametrize("name", list(OTHER_MAKERS))
def test_other_models_ignore_excluding(name: str) -> None:
    """PCA, BTC, LOO-PCA y sin factor no cambian nada con `excluding`."""
    train, test = _train_test()
    plain = OTHER_MAKERS[name]().fit(train)
    other = OTHER_MAKERS[name]().excluding([OUT, "BTCUSDT"]).fit(train)
    pd.testing.assert_frame_equal(plain.transform(test), other.transform(test), check_exact=True)
    pd.testing.assert_frame_equal(plain.factors(test), other.factors(test), check_exact=True)


# --- consumidores ------------------------------------------------------------------------------


def _fold(excluded: tuple[str, ...] = (OUT,)) -> FoldData:
    train, test = _train_test()
    return FoldData(
        "2024-04-01",
        list(COINS),
        list(COINS),
        pd.Series(1.0, index=COINS),
        train,
        test,
        pd.Timestamp("2024-03-29", tz="UTC"),
        pd.Timestamp("2024-04-01", tz="UTC"),
        pd.Timestamp("2024-04-03", tz="UTC"),
        excluded,
    )


def test_drop_symbols_cleans_factor_excluded() -> None:
    """Quitar una moneda la borra tambien de `factor_excluded`."""
    fold = _fold(("AAAUSDT", OUT))
    assert drop_symbols(fold, [OUT]).factor_excluded == ("AAAUSDT",)
    assert drop_symbols(fold, ["AAAUSDT", OUT]).factor_excluded == ()
    assert drop_symbols(fold, ["BBBUSDT"]).factor_excluded == ("AAAUSDT", OUT)
    # El fold reducido se puede residualizar sin la moneda quitada.
    assert list(fold_residuals(drop_symbols(fold, [OUT]), MeanFactor).columns) == COINS[:-1]


def _call_schemes(fold: FoldData, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(beta_study, "load_fold", lambda start, **kw: fold)
    compare_schemes(
        [fold.test_start],
        universe=pd.DataFrame(),
        factors={"mean": MeanFactor},
        horizons=(),
        windows=(1,),
        step_days=1,
    )


def _call_signal(fold: FoldData, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(idiosyncratic_signal, "load_fold", lambda start, **kw: fold)
    idiosyncratic_signal.study_signal(
        [fold.test_start],
        universe=pd.DataFrame(),
        factors={"mean": MeanFactor},
        horizons=("1m",),
        n_shifts=5,
        min_obs=200,
    )


def _call_loo(fold: FoldData, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(loo_factor, "load_fold", lambda start, **kw: fold)
    loo_factor.compare_loo(
        ["2024-04-01"], universe=pd.DataFrame(), makers={"mean": MeanFactor}, min_obs=200
    )


def _call_market_lag(fold: FoldData, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(market_lag, "load_fold", lambda start, **kw: fold)
    market_lag.compare_market_lag(
        ["2024-04-01"], universe=pd.DataFrame(), makers={"mean": MeanFactor}, run_signal=False
    )


def _call_epps(fold: FoldData, patch: pytest.MonkeyPatch) -> None:
    edges = pd.DataFrame(
        {"source": ["AAAUSDT"], "target": ["BBBUSDT"], "lag": [1], "weight": [0.3], "corr": [0.3]}
    )
    index = fold.returns_train.index.append(fold.returns_test.index)
    trades = pd.DataFrame(
        np.random.default_rng(3).integers(1, 60, (len(index), len(COINS))).astype(float),
        index=index,
        columns=COINS,
    )
    # Solo queda real el `project_fixed` de `_fold_epps`; las aristas se prueban aparte.
    patch.setattr(epps_control, "fold_edges", lambda *a, **k: edges.copy())
    patch.setattr(epps_control, "_edges_5m", lambda *a, **k: edges.copy())
    patch.setattr(epps_control, "load_trades_grid", lambda *a, **k: trades)
    epps_control._fold_epps(
        fold,
        quantile=0.5,
        max_ratio=0.5,
        epps_lag=1,
        min_group_obs=5,
        min_abs_corr_low=1e-3,
        alpha=0.05,
        n_shifts=5,
        min_obs=200,
        min_shift_rows=10,
        base_dir=".",
    )


CONSUMERS: dict[str, Callable[[FoldData, pytest.MonkeyPatch], object]] = {
    "horizon_residuals": lambda fold, patch: horizon_residuals(fold, MeanFactor, "1m"),
    "fold_residuals": lambda fold, patch: fold_residuals(fold, MeanFactor),
    "fold_edges": lambda fold, patch: fold_edges(
        fold, MeanFactor, n_shifts=5, min_obs=200, min_shift_rows=10
    ),
    "compare_schemes": _call_schemes,
    "study_signal": _call_signal,
    "compare_loo": _call_loo,
    "market_lag": _call_market_lag,
    "epps": _call_epps,
    "fold_example": lambda fold, patch: fold_example(fold, {"mean": MeanFactor}),
}


@pytest.mark.parametrize("excluded", [(OUT,), ()], ids=["excluded", "none"])
@pytest.mark.parametrize("name", list(CONSUMERS))
def test_every_consumer_fits_with_the_fold_exclusion(
    monkeypatch: pytest.MonkeyPatch, name: str, excluded: tuple[str, ...]
) -> None:
    """Todos los ajustes del factor media reciben las excluidas del fold."""
    seen: list[tuple[str, ...]] = []
    real_fit = MeanFactor._fit

    def spy(self: MeanFactor, returns: pd.DataFrame) -> None:
        seen.append(self._excluded)
        real_fit(self, returns)

    monkeypatch.setattr(MeanFactor, "_fit", spy)
    CONSUMERS[name](_fold(excluded), monkeypatch)
    assert seen and set(seen) == {excluded}
    if name == "compare_schemes":
        assert len(seen) == 3  # beta del fold y dos bloques de beta movil


def test_model_dataset_uses_the_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`load_fold_dataset` ajusta el factor sin la moneda de precio a saltos y la conserva."""
    data = synthetic_data()
    n = len(data["CCCUSDT"]["close"])
    data["CCCUSDT"]["close"] = np.where(np.arange(n) % 2 == 0, 1.0, 1.01)
    base = write_cache(tmp_path, data)
    seen = SimpleNamespace(excluded=[])
    real_fit = MeanFactor._fit

    def spy(self: MeanFactor, returns: pd.DataFrame) -> None:
        seen.excluded.append(self._excluded)
        real_fit(self, returns)

    monkeypatch.setattr(MeanFactor, "_fit", spy)
    dataset = load_short(base, "5m")
    assert seen.excluded == [("CCCUSDT",)]
    assert dataset.symbols == tuple(CACHE_SYMBOLS)
    residual = dataset.x[..., dataset.features.index("residual")]
    assert np.isfinite(residual[:, list(dataset.symbols).index("CCCUSDT")]).mean() > 0.9
