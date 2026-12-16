"""Tests del adaptador de residuos al formato de tigramite (MIAX-078)."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miax.graph import MISSING_FLAG, TigramiteInput, to_tigramite
from tests.unit.leakage import perturb_after

SEED = 78
N_OBS = 2000
HOLE_SHARE = 0.1
LINK_COEF = 0.6
SYMBOLS = ["ETHUSDT", "BTCUSDT", "ADAUSDT"]  # a proposito sin orden alfabetico
REPO_ROOT = Path(__file__).resolve().parents[2]

# Cotas fijadas con una unica calibracion (semilla 78, 2000 filas, 10 % de huecos): tigramite
# usa una muestra menos que pandas (1607 frente a 1608 pares) y la correlacion difiere 1,9e-4;
# se deja 2e-3 (10x). Con NaN -> 0 la diferencia es de decenas de milesimas, mucho mayor.
PEARSON_TOL = 2e-3
ZERO_FILL_MIN_GAP = 0.03
LINK_P_MAX = 1e-10
LINK_VAL = 0.5  # correlacion esperada 0,6 / sqrt(1 + 0,6^2) = 0,514 (bivci condiciona a su pasado)
LINK_VAL_TOL = 0.05


def make_residuals(
    n_obs: int = N_OBS, *, holes: bool = True, link: bool = True, tail_clean: bool = False
) -> pd.DataFrame:
    """Tres series con x0(t-1) -> x1(t) y huecos al azar, indice UTC por minuto."""
    rng = np.random.default_rng(SEED)
    data = rng.standard_normal((n_obs, 3))
    if link:
        # x1(t) usa x0(t-1): el enlace va hacia adelante en el tiempo.
        data[1:, 1] += LINK_COEF * data[:-1, 0]
    index = pd.date_range("2025-01-01", periods=n_obs, freq="min", tz="UTC")
    frame = pd.DataFrame(data, index=index, columns=SYMBOLS)
    if holes:
        mask = rng.random(frame.shape) < HOLE_SHARE
        if tail_clean:
            mask[-5:, :] = False
        frame = frame.mask(mask)
    return frame


def test_shape_order_and_nan_preserved() -> None:
    """Simbolos, indice y valores salen iguales que entran, con los huecos en NaN y no en 0."""
    residuals = make_residuals()
    result = to_tigramite(residuals)

    assert isinstance(result, TigramiteInput)
    assert result.symbols == tuple(SYMBOLS)  # orden de entrada, no alfabetico
    assert result.dataframe.var_names == SYMBOLS
    pd.testing.assert_index_equal(result.index, residuals.index)
    assert result.dropped == ()
    values = result.dataframe.values[0]
    assert values.shape == residuals.shape
    np.testing.assert_array_equal(values, residuals.to_numpy())
    assert np.isnan(values).sum() == residuals.isna().to_numpy().sum() > 0
    assert (values == 0.0).sum() == 0


def test_missing_flag_is_the_sentinel_passed_to_tigramite() -> None:
    """El centinela que se pasa a tigramite es MISSING_FLAG y es enorme."""
    result = to_tigramite(make_residuals())

    assert result.dataframe.missing_flag == MISSING_FLAG
    assert MISSING_FLAG > 1e10


def test_pearson_matches_pandas_on_complete_pairs() -> None:
    """D-02: con huecos, ParCorr da la correlacion de pandas sobre pares completos, no NaN -> 0."""
    from tigramite.independence_tests.parcorr import ParCorr

    residuals = make_residuals()
    result = to_tigramite(residuals)
    test = ParCorr()
    test.set_dataframe(result.dataframe)

    val, _ = test.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[], tau_max=1)

    expected = residuals["BTCUSDT"].corr(residuals["ETHUSDT"].shift(1))
    zero_fill = residuals["BTCUSDT"].fillna(0.0).corr(residuals["ETHUSDT"].fillna(0.0).shift(1))
    assert val == pytest.approx(expected, abs=PEARSON_TOL)
    assert abs(val - zero_fill) > ZERO_FILL_MIN_GAP  # el test distingue NaN de 0


def test_pcmci_bivci_recovers_injected_link() -> None:
    """Con huecos del 10 %, run_bivci recupera x0 -> x1 a retardo 1 y no el inverso."""
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    result = to_tigramite(make_residuals())
    out = PCMCI(dataframe=result.dataframe, cond_ind_test=ParCorr(), verbosity=0).run_bivci(
        tau_max=1
    )

    assert out["val_matrix"].shape == (3, 3, 2)
    assert out["p_matrix"][0, 1, 1] < LINK_P_MAX
    assert out["val_matrix"][0, 1, 1] == pytest.approx(LINK_VAL, abs=LINK_VAL_TOL)
    assert out["p_matrix"][1, 0, 1] > 1e-3


def test_remove_missing_flag_reaches_dataframe() -> None:
    """`remove_missing_upto_maxlag` llega al DataFrame de tigramite, con False por defecto."""
    residuals = make_residuals()

    default = to_tigramite(residuals)
    asked = to_tigramite(residuals, remove_missing_upto_maxlag=True)

    assert default.dataframe.remove_missing_upto_maxlag is False
    assert asked.dataframe.remove_missing_upto_maxlag is True


def test_remove_missing_upto_maxlag_works_with_clean_tail() -> None:
    """Con las ultimas filas completas, `remove_missing_upto_maxlag=True` corre y es sensato."""
    from tigramite.independence_tests.parcorr import ParCorr

    residuals = make_residuals(tail_clean=True)
    result = to_tigramite(residuals, remove_missing_upto_maxlag=True)
    test = ParCorr()
    test.set_dataframe(result.dataframe)

    val, _ = test.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[], tau_max=1)

    # Se descartan ademas los instantes siguientes a cada hueco: el conjunto cambia algo.
    assert val == pytest.approx(residuals["BTCUSDT"].corr(residuals["ETHUSDT"].shift(1)), abs=0.05)


def test_tigramite_fails_with_remove_missing_and_nan_in_tail() -> None:
    """Fallo conocido de tigramite 5.2.10.1: un hueco en las ultimas filas rompe el contraste."""
    from tigramite.independence_tests.parcorr import ParCorr

    residuals = make_residuals()
    assert residuals.iloc[-3:].isna().any().any()  # 2 * tau_max + 1 = 3 filas
    result = to_tigramite(residuals, remove_missing_upto_maxlag=True)
    test = ParCorr()
    test.set_dataframe(result.dataframe)

    # Si una version nueva lo arregla, este test avisa: entonces el defecto puede pasar a True.
    # Ver la D-?? de MIAX-078 en ESTADO: falla con NaN en las ultimas 2*tau_max+1 filas.
    with pytest.raises(IndexError, match="out of bounds"):
        test.run_test(X=[(0, -1)], Y=[(1, 0)], Z=[], tau_max=1)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda df: df.iloc[[0, 2, 3, 4]], "regular"),
        (lambda df: df.tz_localize(None), "sin zona horaria"),
        (lambda df: df.tz_convert("Europe/Madrid"), "no en UTC"),
        (lambda df: df.set_axis([1, "1", "c"], axis=1), "repetir"),
        (lambda df: df.reset_index(drop=True), "regular"),
        (lambda df: df.set_axis(["ETHUSDT", "ETHUSDT", "ADAUSDT"], axis=1), "repetir"),
        (lambda df: df.assign(BTCUSDT=np.inf), "inf"),
        (lambda df: df.assign(BTCUSDT=MISSING_FLAG), "centinela"),
        (lambda df: df[["ETHUSDT"]], "al menos"),
        (lambda df: df.iloc[0:0], "al menos"),
        (lambda df: df.assign(BTCUSDT="x"), "numericos"),
    ],
)
def test_invalid_input_raises(mutate, message: str) -> None:  # noqa: ANN001
    """Un panel invalido da ValueError explicito."""
    residuals = make_residuals(10, holes=False)

    with pytest.raises(ValueError, match=message):
        to_tigramite(mutate(residuals))


@pytest.mark.parametrize("tz", ["UTC", "Etc/UTC", UTC])
def test_utc_aliases_accepted(tz) -> None:  # noqa: ANN001
    """Las formas habituales de UTC se aceptan."""
    residuals = make_residuals(10, holes=False)
    residuals.index = residuals.index.tz_convert(tz)

    assert to_tigramite(residuals).dataframe.values[0].shape == (10, 3)


def test_min_valid_share_out_of_range_raises() -> None:
    """`min_valid_share` fuera de (0, 1] es ValueError."""
    for share in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError, match="min_valid_share"):
            to_tigramite(make_residuals(10, holes=False), min_valid_share=share)


@pytest.mark.parametrize("constant", [0.1, 1 / 3, 123.456, 1e-4, 1e-9])
def test_nonzero_constant_columns_are_unusable(constant: float) -> None:
    """Una constante distinta de cero se rechaza aunque la varianza salga != 0 por redondeo."""
    residuals = make_residuals(holes=False).assign(BTCUSDT=constant)

    with pytest.raises(ValueError, match="BTCUSDT"):
        to_tigramite(residuals)
    result = to_tigramite(residuals, drop_unusable=True)
    assert result.dropped == ("BTCUSDT",)
    assert result.symbols == ("ETHUSDT", "ADAUSDT")


def test_nearly_constant_column_is_accepted() -> None:
    """Una columna casi constante (1 + 1e-12 * k) no es constante: max != min y se acepta."""
    residuals = make_residuals(holes=False)
    residuals["BTCUSDT"] = 1.0 + 1e-12 * np.arange(N_OBS)

    assert to_tigramite(residuals).dropped == ()


def test_unusable_columns_raise_with_names() -> None:
    """Una columna constante y otra con pocos datos dan ValueError con sus nombres."""
    residuals = make_residuals(holes=False).assign(BTCUSDT=1.0)
    residuals.loc[residuals.index[50:], "ADAUSDT"] = np.nan

    with pytest.raises(ValueError, match="BTCUSDT.*ADAUSDT"):
        to_tigramite(residuals)


def test_drop_unusable_removes_and_lists_them() -> None:
    """Con `drop_unusable`, las columnas inutilizables se quitan y quedan en `dropped`."""
    residuals = make_residuals(holes=False)
    residuals["DDDUSDT"] = 0.0
    residuals["EEEUSDT"] = np.nan

    result = to_tigramite(residuals, drop_unusable=True)

    assert result.dropped == ("DDDUSDT", "EEEUSDT")
    assert result.symbols == tuple(SYMBOLS)
    assert result.dataframe.var_names == list(result.symbols)
    assert result.dataframe.values[0].shape == (N_OBS, 3)


def test_drop_unusable_leaving_one_column_raises() -> None:
    """Si al descartar queda una sola columna, es error."""
    residuals = make_residuals(holes=False).assign(BTCUSDT=1.0, ADAUSDT=1.0)

    with pytest.raises(ValueError, match="menos de 2"):
        to_tigramite(residuals, drop_unusable=True)


def test_does_not_mutate_input() -> None:
    """La entrada queda intacta, con sus NaN, y la salida es float64 contiguo."""
    residuals = make_residuals()
    before = residuals.copy()

    result = to_tigramite(residuals)

    pd.testing.assert_frame_equal(residuals, before, check_exact=True)
    values = result.dataframe.values[0]
    assert values.dtype == np.float64
    assert values.flags["C_CONTIGUOUS"]
    assert not np.shares_memory(values, residuals.to_numpy())


def test_no_lookahead() -> None:
    """Cambiar el futuro no cambia ninguna fila anterior de la salida (D-03)."""
    residuals = make_residuals()
    cut = residuals.index[N_OBS // 2]
    perturbed = perturb_after(residuals, cut)

    def rows(frame: pd.DataFrame) -> pd.DataFrame:
        result = to_tigramite(frame)
        return pd.DataFrame(
            result.dataframe.values[0], index=result.index, columns=list(result.symbols)
        )

    before, after = rows(residuals), rows(perturbed)
    assert not before.equals(after)  # la perturbacion es real
    pd.testing.assert_frame_equal(before[before.index < cut], after[after.index < cut])


def test_importing_miax_graph_does_not_load_tigramite() -> None:
    """Importar `miax.graph` no carga tigramite: el import es perezoso."""
    code = "import sys, miax.graph; assert 'tigramite' not in sys.modules"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}

    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
