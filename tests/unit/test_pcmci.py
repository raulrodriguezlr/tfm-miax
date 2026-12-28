"""Tests de PCMCI con `ParCorr` sobre los residuos de un fold (MIAX-079)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from tigramite.data_processing import DataFrame
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

from miax.graph import (
    PcmciResult,
    candidate_links,
    pcmci_edges,
    pcmci_qvalues,
    run_pcmci,
    scale_by_past_volatility,
)
from miax.graph import pcmci as pcmci_module
from miax.graph.significance import scale_residuals
from tests.unit.leakage import assert_no_lookahead, perturb_after

SEED = 79
N_OBS = 1500
SYMBOLS = ["ETHUSDT", "BTCUSDT", "ADAUSDT"]  # a proposito sin orden alfabetico

# Cotas fijadas antes de ejecutar. Con x1(t) = c*x0(t-l) + e y c = 0,5 la correlacion parcial
# esperada es c / sqrt(1 + c^2) = 0,447, con error tipico (1 - r^2) / sqrt(n) = 0,021: +-0,1 son
# casi 5 errores tipicos y el p-valor esperado esta muy por debajo de 1e-10.
COEF = 0.5
EXPECTED_VAL = COEF / np.sqrt(1 + COEF**2)
VAL_TOL = 0.1
LINK_P_MAX = 1e-10
NULL_P_MIN = 1e-3  # sin enlace (semilla fija)
NULL_VAL_MAX = 0.1
HOLE_SHARE = 0.2
ZERO_FILL_MIN_GAP = 0.03


def make_panel(n_obs: int = N_OBS, n_cols: int = 3, seed: int = SEED) -> pd.DataFrame:
    """Ruido gaussiano independiente con indice UTC por minuto."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=n_obs, freq="min", tz="UTC")
    names = [*SYMBOLS, "SOLUSDT"][:n_cols]
    return pd.DataFrame(rng.standard_normal((n_obs, n_cols)), index=index, columns=names)


def make_linked(lag: int = 1, coef: float = COEF, n_obs: int = N_OBS) -> pd.DataFrame:
    """Panel con el enlace columna0(t-lag) -> columna1(t)."""
    data = make_panel(n_obs).to_numpy(copy=True)
    # La causa es anterior al efecto: x1(t) usa x0(t-lag).
    data[lag:, 1] += coef * data[:-lag, 0]
    return pd.DataFrame(data, index=make_panel(n_obs).index, columns=SYMBOLS)


def make_holed() -> pd.DataFrame:
    """Panel enlazado con un 20 % de huecos al azar."""
    frame = make_linked()
    rng = np.random.default_rng(SEED + 1)
    return frame.mask(rng.random(frame.shape) < HOLE_SHARE)


def assert_same_result(a: PcmciResult, b: PcmciResult) -> None:
    """Las dos ejecuciones dan exactamente las mismas matrices y simbolos."""
    assert a.symbols == b.symbols
    np.testing.assert_array_equal(a.val, b.val)
    np.testing.assert_array_equal(a.p_value, b.p_value)


@pytest.fixture(scope="module")
def linked_result() -> PcmciResult:
    """Ejecucion por defecto sobre el enlace a retardo 1."""
    return run_pcmci(make_linked())


@pytest.fixture
def warnings_log(caplog: pytest.LogCaptureFixture):  # noqa: ANN201
    """Hace visible en `caplog` el logger del modulo, que no propaga al raiz."""
    pcmci_module.log.addHandler(caplog.handler)
    yield caplog
    pcmci_module.log.removeHandler(caplog.handler)


def test_shape_dtype_order_and_metadata(linked_result: PcmciResult) -> None:
    """Matrices (N, N, tau_max+1) en float64, simbolos en orden de entrada y metadatos."""
    result = linked_result

    assert result.val.shape == result.p_value.shape == (3, 3, 6)
    assert result.val.dtype == result.p_value.dtype == np.float64
    assert result.symbols == tuple(SYMBOLS)
    assert (result.tau_max, result.pc_alpha, result.vol_window) == (5, 0.05, 60)
    assert result.dropped == ()


def test_lag_zero_is_nan_and_the_rest_finite(linked_result: PcmciResult) -> None:
    """El retardo 0 es NaN en ambas matrices y los retardos >= 1 son finitos."""
    for matrix in (linked_result.val, linked_result.p_value):
        assert np.isnan(matrix[:, :, 0]).all()
        assert np.isfinite(matrix[:, :, 1:]).all()
    assert ((linked_result.p_value[:, :, 1:] >= 0) & (linked_result.p_value[:, :, 1:] <= 1)).all()


def test_diagonal_holds_the_autolag() -> None:
    """Un AR(1) inyectado sale en [i, i, 1] y no en las demas monedas."""
    data = make_panel().to_numpy(copy=True)
    for t in range(1, N_OBS):
        data[t, 2] += COEF * data[t - 1, 2]  # AR(1): solo usa el pasado
    frame = pd.DataFrame(data, index=make_panel().index, columns=SYMBOLS)

    result = run_pcmci(frame, tau_max=2)

    assert result.val[2, 2, 1] == pytest.approx(COEF, abs=VAL_TOL)
    assert result.p_value[2, 2, 1] < LINK_P_MAX
    assert result.p_value[0, 0, 1] > NULL_P_MIN
    assert result.p_value[1, 1, 1] > NULL_P_MIN


@pytest.mark.parametrize("lag", [1, 3])
@pytest.mark.parametrize("sign", [1, -1])
def test_injected_link_recovered_with_lag_and_sign(lag: int, sign: int) -> None:
    """A(t-l) -> B(t) sale en [A, B, l] con su signo, y el inverso no sale."""
    result = run_pcmci(make_linked(lag, sign * COEF))

    assert result.val[0, 1, lag] == pytest.approx(sign * EXPECTED_VAL, abs=VAL_TOL)
    assert result.p_value[0, 1, lag] < LINK_P_MAX
    assert int(np.argmin(result.p_value[0, 1, 1:])) + 1 == lag
    assert result.p_value[1, 0, lag] > NULL_P_MIN
    assert abs(result.val[1, 0, lag]) < NULL_VAL_MAX


def test_tau_max_limits_the_lags_seen() -> None:
    """Un enlace a retardo 4 no se ve con tau_max=2 y si con tau_max=5."""
    frame = make_linked(4)

    short = run_pcmci(frame, tau_max=2)
    long = run_pcmci(frame, tau_max=5)

    assert short.val.shape == (3, 3, 3)
    assert short.tau_max == 2
    assert (short.p_value[0, 1, 1:] > NULL_P_MIN).all()
    assert (np.abs(short.val[0, 1, 1:]) < NULL_VAL_MAX).all()
    assert long.val.shape == (3, 3, 6)
    assert long.p_value[0, 1, 4] < LINK_P_MAX
    assert long.val[0, 1, 4] == pytest.approx(EXPECTED_VAL, abs=VAL_TOL)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (
            {
                "tau_max": 2,
                "pc_alpha": 0.123,
                "max_conds_dim": 1,
                "max_conds_py": 2,
                "max_conds_px": 3,
            },
            (2, 0.123, 1, 2, 3),
        ),
        ({"tau_max": 3, "max_conds_px": 0}, (3, 0.05, None, None, 0)),
        ({}, (5, 0.05, None, None, None)),
    ],
)
def test_parameters_reach_tigramite(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict, expected: tuple
) -> None:
    """tau_max, pc_alpha y los max_conds_* llegan a tigramite, con tau_min=1 y sin FDR."""
    seen: list[dict] = []
    original = PCMCI.run_pcmci

    def spy(self: PCMCI, **options: object) -> dict:
        seen.append(options)
        return original(self, **options)

    monkeypatch.setattr(PCMCI, "run_pcmci", spy)

    run_pcmci(make_linked(n_obs=600), **kwargs)

    (options,) = seen
    tau_max, pc_alpha, dim, py, px = expected
    assert options == {
        "tau_min": 1,
        "tau_max": tau_max,
        "pc_alpha": pc_alpha,
        "max_conds_dim": dim,
        "max_conds_py": py,
        "max_conds_px": px,
        "fdr_method": "none",
    }


def test_gaps_are_kept_as_missing_not_zero_filled() -> None:
    """D-02: con huecos coincide con tigramite con NaN conservados y difiere del relleno a 0."""
    frame = make_holed()
    before = frame.copy()

    result = run_pcmci(frame, tau_max=2, vol_window=None)

    pd.testing.assert_frame_equal(frame, before, check_exact=True)  # no muta la entrada
    direct = PCMCI(
        dataframe=DataFrame(frame.fillna(999.0).to_numpy(), missing_flag=999.0),
        cond_ind_test=ParCorr(significance="analytic"),
        verbosity=0,
    ).run_pcmci(tau_min=1, tau_max=2, pc_alpha=0.05, fdr_method="none")
    np.testing.assert_allclose(result.val[:, :, 1:], direct["val_matrix"][:, :, 1:], rtol=1e-12)
    np.testing.assert_allclose(result.p_value[:, :, 1:], direct["p_matrix"][:, :, 1:], rtol=1e-9)
    zero_filled = run_pcmci(frame.fillna(0.0), tau_max=2, vol_window=None)
    assert abs(result.val[0, 1, 1] - zero_filled.val[0, 1, 1]) > ZERO_FILL_MIN_GAP


def test_input_is_not_mutated_with_scaling() -> None:
    """Con el escalado por defecto la entrada tampoco cambia."""
    frame = make_holed()
    before = frame.copy()

    run_pcmci(frame, tau_max=1)

    pd.testing.assert_frame_equal(frame, before, check_exact=True)


def test_same_input_same_result(linked_result: PcmciResult) -> None:
    """Dos ejecuciones sobre los mismos datos dan las mismas matrices."""
    assert_same_result(run_pcmci(make_linked()), linked_result)


def make_bursty() -> pd.DataFrame:
    """Panel enlazado cuya volatilidad cambia por tramos, para que escalar se note."""
    frame = make_linked()
    scale = np.where((np.arange(N_OBS) // 200) % 2 == 0, 1.0, 6.0)
    return frame.mul(scale, axis=0)


def test_vol_window_equals_scaling_beforehand() -> None:
    """D-49: vol_window=60 es escalar antes (min_periods=30) y pasar vol_window=None."""
    frame = make_bursty()
    scaled = scale_by_past_volatility(frame, 60, min_periods=30)

    inside = run_pcmci(frame, tau_max=2, vol_window=60)
    outside = run_pcmci(scaled, tau_max=2, vol_window=None)
    default = run_pcmci(frame, tau_max=2)
    raw = run_pcmci(frame, tau_max=2, vol_window=None)

    assert_same_result(inside, outside)
    assert_same_result(default, inside)
    assert raw.vol_window is None
    # La igualdad de arriba no es vacia: sin escalar sale otra matriz.
    assert not np.array_equal(raw.val, inside.val, equal_nan=True)


def test_vol_min_periods_reaches_the_scaling() -> None:
    """`vol_min_periods` explicito se usa al escalar."""
    frame = make_bursty()

    inside = run_pcmci(frame, tau_max=1, vol_window=60, vol_min_periods=5)
    outside = run_pcmci(
        scale_by_past_volatility(frame, 60, min_periods=5), tau_max=1, vol_window=None
    )

    assert_same_result(inside, outside)


def test_scale_residuals_none_and_default_min_periods() -> None:
    """Sin ventana devuelve lo mismo; `min_periods` es min(30, ventana) salvo que se pase."""
    frame = make_bursty()

    pd.testing.assert_frame_equal(scale_residuals(frame, None), frame, check_exact=True)
    for window, min_periods in ((60, 30), (10, 10)):
        pd.testing.assert_frame_equal(
            scale_residuals(frame, window),
            scale_by_past_volatility(frame, window, min_periods=min_periods),
            check_exact=True,
        )
    pd.testing.assert_frame_equal(
        scale_residuals(frame, 60, 5),
        scale_by_past_volatility(frame, 60, min_periods=5),
        check_exact=True,
    )


def test_scale_residuals_uses_only_previous_minutes() -> None:
    """Antifuga: el valor en t se divide por la desviacion de t-60..t-1, sin el propio t."""
    frame = make_bursty()

    scaled = scale_residuals(frame, 60)

    for t in (30, 200, 201, 1000):
        past = frame.iloc[max(0, t - 60) : t]
        np.testing.assert_allclose(scaled.iloc[t], frame.iloc[t] / past.std(), rtol=1e-9)


@pytest.mark.parametrize("cut_at", [200, 750, 1201])
def test_no_lookahead_in_scaling_and_pcmci(cut_at: int) -> None:
    """Antifuga: cambiar las filas >= k no cambia el escalado ni el PCMCI de lo anterior a k."""
    frame = make_bursty()
    cut = frame.index[cut_at]

    assert_no_lookahead(lambda df: scale_residuals(df, 60), frame, cut, what="scale_residuals")

    # Se escala el panel entero y se recorta despues: una fuga en el escalado cambiaria el pasado.
    perturbed = perturb_after(frame, cut)
    before = run_pcmci(scale_residuals(frame, 60)[frame.index < cut], tau_max=2, vol_window=None)
    after = run_pcmci(
        scale_residuals(perturbed, 60)[perturbed.index < cut], tau_max=2, vol_window=None
    )
    assert_same_result(before, after)
    assert_same_result(run_pcmci(perturbed[perturbed.index < cut], tau_max=2), before)


@pytest.mark.parametrize("constant", [0.0, 0.1, 1 / 3])
def test_untestable_contrast_is_nan_with_warning(
    constant: float, warnings_log: pytest.LogCaptureFixture
) -> None:
    """A constante en las filas comunes con B da NaN y aviso, no val=0 / p=1."""
    frame = make_panel(1000)
    frame.iloc[350:, 0] = constant
    frame.iloc[:400, 1] = np.nan

    result = run_pcmci(frame, tau_max=2, vol_window=None)

    for i, j in ((0, 1), (1, 0)):
        assert np.isnan(result.val[i, j, 1:]).all(), (i, j, result.val[i, j, 1:])
        assert np.isnan(result.p_value[i, j, 1:]).all(), (i, j, result.p_value[i, j, 1:])
    assert np.isfinite(result.val[2, 1, 1:]).all()  # los demas contrastes si se hacen
    assert np.isfinite(result.p_value[2, 2, 1:]).all()
    messages = [r.getMessage() for r in warnings_log.records if r.levelno == logging.WARNING]
    assert any("sin hacer" in m and "ETHUSDT -> BTCUSDT" in m for m in messages), messages


def test_pair_without_common_rows_raises_with_names() -> None:
    """Un par ordenado sin filas en comun da ValueError que lo nombra, solo en ese sentido."""
    frame = make_panel(1000)
    frame.iloc[500:, 0] = np.nan  # ETH solo antes
    frame.iloc[:500, 1] = np.nan  # BTC solo despues: BTC(t-l) -> ETH(t) no existe

    with pytest.raises(ValueError, match=r"BTCUSDT -> ETHUSDT \(retardo 1\)") as excinfo:
        run_pcmci(frame, tau_max=2, vol_window=None)

    assert "sin ninguna fila en comun" in str(excinfo.value)
    assert "ETHUSDT -> BTCUSDT" not in str(excinfo.value)


def test_no_valid_samples_gets_own_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """El "No valid samples" de tigramite se traduce y conserva la causa."""
    original = ValueError("No valid samples")

    def fail(self: PCMCI, **options: object) -> dict:
        raise original

    monkeypatch.setattr(PCMCI, "run_pcmci", fail)

    with pytest.raises(ValueError, match="sin filas completas") as excinfo:
        run_pcmci(make_linked(n_obs=600))

    assert excinfo.value.__cause__ is original


def test_other_value_errors_propagate_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cualquier otro ValueError de tigramite sale tal cual."""
    original = ValueError("otra cosa")

    def fail(self: PCMCI, **options: object) -> dict:
        raise original

    monkeypatch.setattr(PCMCI, "run_pcmci", fail)

    with pytest.raises(ValueError) as excinfo:
        run_pcmci(make_linked(n_obs=600))

    assert excinfo.value is original


@pytest.mark.parametrize("vol_window", [None, 60])
@pytest.mark.parametrize("row", [0, 300])
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_inf_raises(value: float, row: int, vol_window: int | None) -> None:
    """Un inf, tambien en la primera fila, es ValueError con y sin escalado."""
    frame = make_panel(600)
    frame.iloc[row, 1] = value

    with pytest.raises(ValueError, match="inf"):
        run_pcmci(frame, vol_window=vol_window)


@pytest.mark.parametrize("vol_window", [None, 60])
def test_non_numeric_raises(vol_window: int | None) -> None:
    """Una columna no numerica es ValueError."""
    frame = make_panel(600).assign(BTCUSDT="x")

    with pytest.raises(ValueError, match="numericos"):
        run_pcmci(frame, vol_window=vol_window)


@pytest.mark.parametrize(
    "name, value",
    [
        *[("tau_max", v) for v in (0, -1, 1.5, 2.0, True, None, "3")],
        *[("pc_alpha", v) for v in (0, 1, -0.1, 1.5, np.nan, True, False, None, "0.05", [0.05])],
        *[
            (limit, v)
            for limit in ("max_conds_dim", "max_conds_py", "max_conds_px")
            for v in (-1, 1.5, True, "2")
        ],
    ],
)
def test_invalid_parameters_raise(name: str, value: object) -> None:
    """Un tau_max, pc_alpha o max_conds_* invalido es ValueError que nombra el parametro."""
    with pytest.raises(ValueError, match=name):
        run_pcmci(make_panel(100), **{name: value})


def test_drop_unusable_keeps_matrices_aligned_with_symbols() -> None:
    """La moneda inutilizable va a `dropped` y las matrices cuadran con `symbols`."""
    frame = make_linked()
    with_dead = frame.copy()
    with_dead.insert(0, "DEADUSDT", np.nan)  # delante, para que los indices se desplacen

    result = run_pcmci(with_dead, tau_max=2, drop_unusable=True)

    assert result.dropped == ("DEADUSDT",)
    assert result.symbols == tuple(SYMBOLS)
    assert result.val.shape == result.p_value.shape == (3, 3, 3)
    assert_same_result(result, run_pcmci(frame, tau_max=2))
    with pytest.raises(ValueError, match="DEADUSDT"):
        run_pcmci(with_dead, tau_max=2)


def test_min_valid_share_reaches_the_adapter() -> None:
    """`min_valid_share` decide que monedas se descartan."""
    frame = make_panel(600, n_cols=4)
    frame.iloc[::4, 3] = np.nan  # SOL con el 75 % de filas validas

    kept = run_pcmci(frame, tau_max=1, vol_window=None, drop_unusable=True)
    strict = run_pcmci(frame, tau_max=1, vol_window=None, drop_unusable=True, min_valid_share=0.9)

    assert kept.dropped == ()
    assert strict.dropped == ("SOLUSDT",)
    assert strict.val.shape == (3, 3, 2)


# --- Restriccion a candidatos (MIAX-083) ---


def cand(*pairs: tuple[str, str]) -> pd.DataFrame:
    """Lista de candidatos `source`, `target`."""
    return pd.DataFrame(list(pairs), columns=["source", "target"])


def make_chain(n_obs: int = N_OBS) -> pd.DataFrame:
    """ETH(t-1) -> BTC(t) con signo + y BTC(t-2) -> ADA(t) con signo -."""
    data = make_panel(n_obs).to_numpy(copy=True)
    # Causas estrictamente anteriores al efecto.
    data[1:, 1] += 0.5 * data[:-1, 0]
    data[2:, 2] -= 0.5 * data[:-2, 1]
    return pd.DataFrame(data, index=make_panel(n_obs).index, columns=SYMBOLS)


def test_candidate_links_structure() -> None:
    """Todas las monedas son clave, con autorretardos y todos los retardos por candidato."""
    links = candidate_links(cand(("ETHUSDT", "BTCUSDT")), SYMBOLS, 3)

    assert set(links) == {0, 1, 2}
    for j in (0, 1, 2):
        for lag in (1, 2, 3):
            assert links[j][(j, -lag)] == "-?>"
    assert {k for k in links[1] if k[0] == 0} == {(0, -1), (0, -2), (0, -3)}
    assert {k for k in links[0] if k[0] != 0} == set()
    assert {v for parents in links.values() for v in parents.values()} == {"-?>"}


def test_candidate_links_ignores_diagonal_duplicates_and_dropped(
    warnings_log: pytest.LogCaptureFixture,
) -> None:
    """Diagonal y duplicados no suman; una moneda descartada se ignora con aviso."""
    candidates = cand(
        ("ETHUSDT", "ETHUSDT"),
        ("ETHUSDT", "BTCUSDT"),
        ("ETHUSDT", "BTCUSDT"),
        ("SOLUSDT", "BTCUSDT"),
    )
    links = candidate_links(candidates, SYMBOLS, 2, known=[*SYMBOLS, "SOLUSDT"])

    assert links[1] == {(1, -1): "-?>", (1, -2): "-?>", (0, -1): "-?>", (0, -2): "-?>"}
    assert links[0] == {(0, -1): "-?>", (0, -2): "-?>"}
    assert "SOLUSDT" in warnings_log.text


@pytest.mark.parametrize(
    "candidates",
    [
        cand(),
        cand(("ETHUSDT", "NOPEUSDT")),
        cand(("ETHUSDT", "ETHUSDT")),
        pd.DataFrame({"source": ["ETHUSDT"]}),
    ],
)
def test_candidate_links_invalid_candidates_raise(candidates: pd.DataFrame) -> None:
    """Vacios, simbolos desconocidos, solo diagonal o sin columnas dan ValueError."""
    with pytest.raises(ValueError):
        candidate_links(candidates, SYMBOLS, 2)


def test_candidate_links_empty_candidates_has_specific_message() -> None:
    """Candidatos vacios fallan por vacios, no por quedarse sin candidatos utiles."""
    empty = pd.DataFrame({"source": [], "target": []})

    with pytest.raises(ValueError, match="vacio"):
        candidate_links(empty, SYMBOLS, 2)


@pytest.mark.parametrize("tau_max", [0, -1, 1.5, True])
def test_candidate_links_invalid_tau_max_raises(tau_max: object) -> None:
    """tau_max debe ser un entero >= 1."""
    with pytest.raises(ValueError):
        candidate_links(cand(("ETHUSDT", "BTCUSDT")), SYMBOLS, tau_max)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def chain_restricted() -> PcmciResult:
    """Cadena con los dos candidatos verdaderos."""
    return run_pcmci(
        make_chain(), tau_max=3, candidates=cand(("ETHUSDT", "BTCUSDT"), ("BTCUSDT", "ADAUSDT"))
    )


def test_restricted_recovers_injected_links_and_nothing_else(
    chain_restricted: PcmciResult,
) -> None:
    """Se recuperan A->B (lag 1, +) y B->C (lag 2, -); los no candidatos quedan con p=1."""
    result = chain_restricted

    assert result.n_candidates == 2
    assert result.val[0, 1, 1] > 0.3 and result.p_value[0, 1, 1] < LINK_P_MAX
    assert result.val[1, 2, 2] < -0.3 and result.p_value[1, 2, 2] < LINK_P_MAX
    edges = pcmci_edges(result)
    assert {(r.source, r.target, r.lag) for r in edges.itertuples()} == {
        ("ETHUSDT", "BTCUSDT", 1),
        ("BTCUSDT", "ADAUSDT", 2),
    }
    for i, j in [(1, 0), (0, 2), (2, 0), (2, 1)]:
        assert (result.p_value[i, j, 1:] == 1).all()
        assert (result.val[i, j, 1:] == 0).all()


def test_candidate_link_type_never_asserts_the_link(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con '-->' tigramite daria p=0 sin contrastar: aqui los retardos sin efecto no son 0."""
    seen: dict[int, dict[tuple[int, int], str]] = {}
    original = PCMCI.run_pcmci

    def spy(self: PCMCI, *args: object, **kwargs: object) -> object:
        seen.update(kwargs["link_assumptions"])  # type: ignore[arg-type]
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PCMCI, "run_pcmci", spy)
    result = run_pcmci(make_chain(), tau_max=3, candidates=cand(("ETHUSDT", "BTCUSDT")))

    assert "-->" not in {t for parents in seen.values() for t in parents.values()}
    # ETH -> BTC solo existe en el retardo 1: en 2 y 3 hay que contrastar y no salir significativo.
    assert result.p_value[0, 1, 2] > NULL_P_MIN
    assert result.p_value[0, 1, 3] > NULL_P_MIN


def test_false_candidate_is_not_significant_after_fdr() -> None:
    """Un candidato ruido -> ruido no sale como arista."""
    result = run_pcmci(make_chain(), tau_max=3, candidates=cand(("ADAUSDT", "ETHUSDT")))

    assert pcmci_edges(result).empty


def test_restricted_keeps_the_full_bh_family(chain_restricted: PcmciResult) -> None:
    """Los no candidatos son p=1 (no NaN): `m` de BH es la del PCMCI completo."""
    full = run_pcmci(make_chain(), tau_max=3)

    m_full = np.count_nonzero(~np.isnan(pcmci_qvalues(full)))
    m_restricted = np.count_nonzero(~np.isnan(pcmci_qvalues(chain_restricted)))
    assert m_restricted == m_full == 3 * 2 * 3
    np.testing.assert_allclose(chain_restricted.p_value[0, 1, 1], full.p_value[0, 1, 1], atol=1e-6)
    np.testing.assert_allclose(chain_restricted.val[0, 1, 1], full.val[0, 1, 1], atol=0.05)


def test_candidates_none_is_identical_to_default(linked_result: PcmciResult) -> None:
    """`candidates=None` da exactamente el resultado de siempre."""
    result = run_pcmci(make_linked(), candidates=None)

    assert_same_result(result, linked_result)
    assert result.n_candidates is None


def test_restricted_does_not_zero_fill_gaps_nor_flood_warnings(
    warnings_log: pytest.LogCaptureFixture,
) -> None:
    """Con huecos, el restringido es finito y los no candidatos no generan avisos."""
    result = run_pcmci(make_holed(), candidates=cand(("ETHUSDT", "BTCUSDT")))

    assert np.isfinite(result.p_value[:, :, 1:]).all()
    assert "sin hacer" not in warnings_log.text
    assert result.p_value[0, 1, 1] < LINK_P_MAX


def test_restricted_with_dropped_coin_maps_indices_to_kept_symbols() -> None:
    """Una moneda descartada en medio no desplaza los indices del candidato valido."""
    frame = make_chain()
    frame.insert(1, "DEADUSDT", np.nan)  # en medio: ETH, DEAD, BTC, ADA

    result = run_pcmci(
        frame,
        tau_max=3,
        drop_unusable=True,
        candidates=cand(("DEADUSDT", "BTCUSDT"), ("ETHUSDT", "BTCUSDT")),
    )

    assert result.symbols == tuple(SYMBOLS)
    assert result.dropped == ("DEADUSDT",)
    assert result.n_candidates == 1
    assert result.val[0, 1, 1] > 0.3 and result.p_value[0, 1, 1] < LINK_P_MAX
    assert {(r.source, r.target, r.lag) for r in pcmci_edges(result).itertuples()} == {
        ("ETHUSDT", "BTCUSDT", 1)
    }


@pytest.mark.parametrize(
    "candidates",
    [
        cand(),
        cand(("ETHUSDT", "ETHUSDT")),
        cand(("DEADUSDT", "BTCUSDT")),
        cand(("ETHUSDT", "NOPEUSDT")),
        pd.DataFrame({"source": ["ETHUSDT"]}),
    ],
)
def test_run_pcmci_invalid_candidates_raise(candidates: pd.DataFrame) -> None:
    """Vacios, solo diagonal/descartadas, desconocidos o sin columnas dan ValueError."""
    frame = make_chain()
    frame.insert(1, "DEADUSDT", np.nan)

    with pytest.raises(ValueError):
        run_pcmci(frame, tau_max=2, drop_unusable=True, candidates=candidates)


def test_invalid_candidates_fail_before_adapting_data() -> None:
    """La validacion de candidatos ocurre antes que la de los datos (aqui, una moneda vacia)."""
    frame = make_chain()
    frame.insert(1, "DEADUSDT", np.nan)

    with pytest.raises(ValueError, match="no estan en los residuos"):
        run_pcmci(frame, tau_max=2, candidates=cand(("ETHUSDT", "NOPEUSDT")))


@pytest.mark.parametrize("cut_at", [300, 1000])
def test_restricted_has_no_lookahead(cut_at: int) -> None:
    """Perturbar las filas >= corte no cambia el PCMCI restringido de lo anterior al corte."""
    frame = make_chain()
    cut = frame.index[cut_at]
    candidates = cand(("ETHUSDT", "BTCUSDT"))
    perturbed = perturb_after(frame, cut)

    before = run_pcmci(frame[frame.index < cut], tau_max=3, candidates=candidates)
    after = run_pcmci(perturbed[perturbed.index < cut], tau_max=3, candidates=candidates)
    assert_same_result(before, after)


# --- Padres de la fase PC1 (MIAX-086) ---


def test_parents_match_tigramite_symbols_and_lags() -> None:
    """`parents` traduce los `all_parents` de tigramite a (moneda, retardo >= 1)."""
    frame = make_chain()

    result = run_pcmci(frame, tau_max=2, vol_window=None)

    direct = PCMCI(
        dataframe=DataFrame(frame.to_numpy()),
        cond_ind_test=ParCorr(significance="analytic"),
        verbosity=0,
    )
    direct.run_pcmci(tau_min=1, tau_max=2, pc_alpha=0.05, fdr_method="none")
    assert result.parents == {
        SYMBOLS[j]: tuple((SYMBOLS[i], -lag) for i, lag in chosen)
        for j, chosen in direct.all_parents.items()
    }
    assert ("ETHUSDT", 1) in result.parents["BTCUSDT"]
    assert ("BTCUSDT", 2) in result.parents["ADAUSDT"]


def test_parents_with_candidates_only_hold_requested_links() -> None:
    """Restringido y con una moneda descartada en medio: solo autorretardos y candidatos."""
    frame = make_chain()
    frame.insert(1, "DEADUSDT", np.nan)

    result = run_pcmci(
        frame, tau_max=2, drop_unusable=True, candidates=cand(("ETHUSDT", "BTCUSDT"))
    )

    assert set(result.parents) == set(SYMBOLS)
    assert ("ETHUSDT", 1) in result.parents["BTCUSDT"]
    for target, chosen in result.parents.items():
        allowed = {target} | ({"ETHUSDT"} if target == "BTCUSDT" else set())
        assert {s for s, _ in chosen} <= allowed
        assert all(lag in (1, 2) for _, lag in chosen)
