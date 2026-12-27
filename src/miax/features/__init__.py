"""Retornos, residualizacion y features por nodo."""

from miax.features.activity import (
    log_relative_to_past,
    relative_activity_from_cache,
    relative_trades_from_cache,
    relative_volume_from_cache,
)
from miax.features.alignment import align_frame, align_klines, build_time_grid, shift_to_close
from miax.features.contract import FEATURE_SPECS, FeatureSpec, validate_panel
from miax.features.correlation import (
    count_missing_pairs,
    explained_variance,
    off_diagonal,
    raw_correlation,
    symbols_without_data,
)
from miax.features.factor import (
    FactorModel,
    NoFactor,
    NotFittedError,
    ols_betas,
    ols_betas_paired,
)
from miax.features.factor_btc import BtcFactor
from miax.features.factor_lagged import LaggedFactor
from miax.features.factor_loo import LooMeanFactor, LooPcaFactor
from miax.features.factor_mean import MeanFactor
from miax.features.factor_metrics import correlation_drop
from miax.features.factor_pca import PcaFactor
from miax.features.gaps import (
    GapCause,
    cause_counts,
    classify_klines,
    classify_slots,
    download_ends_from_universe,
    gap_runs,
    listings_from_universe,
)
from miax.features.panel import FEATURE_NAMES, FEATURES_VERSION, Panel, build_panel, period_panels
from miax.features.panel_store import (
    PANEL_DIR,
    PANEL_FORMAT_VERSION,
    cache_fingerprint,
    cached_panel,
    cached_period_panels,
    load_panel,
    panel_path,
    save_panel,
)
from miax.features.resample import (
    bar_factor,
    horizon_returns_from_cache,
    resample_fields,
    resample_from_cache,
    resample_validity,
)
from miax.features.returns import log_returns, returns_from_cache
from miax.features.tails import clip_returns, fit_clip_bounds, tail_report
from miax.features.tick import (
    DEFAULT_MAX_TICK_BPS,
    coarse_tick_symbols,
    monthly_tick_bps,
    price_tick_share,
)
from miax.features.validity import mask_invalid, return_validity, validity_mask
from miax.features.volatility import realized_volatility, realized_volatility_from_cache

__all__ = [
    "DEFAULT_MAX_TICK_BPS",
    "FEATURES_VERSION",
    "FEATURE_NAMES",
    "FEATURE_SPECS",
    "PANEL_DIR",
    "PANEL_FORMAT_VERSION",
    "BtcFactor",
    "FactorModel",
    "FeatureSpec",
    "GapCause",
    "LaggedFactor",
    "LooMeanFactor",
    "LooPcaFactor",
    "MeanFactor",
    "NoFactor",
    "NotFittedError",
    "Panel",
    "PcaFactor",
    "align_frame",
    "align_klines",
    "bar_factor",
    "build_panel",
    "build_time_grid",
    "cache_fingerprint",
    "cached_panel",
    "cached_period_panels",
    "cause_counts",
    "classify_klines",
    "classify_slots",
    "clip_returns",
    "coarse_tick_symbols",
    "correlation_drop",
    "count_missing_pairs",
    "download_ends_from_universe",
    "explained_variance",
    "fit_clip_bounds",
    "gap_runs",
    "horizon_returns_from_cache",
    "listings_from_universe",
    "load_panel",
    "log_relative_to_past",
    "log_returns",
    "mask_invalid",
    "monthly_tick_bps",
    "off_diagonal",
    "ols_betas",
    "ols_betas_paired",
    "panel_path",
    "period_panels",
    "price_tick_share",
    "raw_correlation",
    "realized_volatility",
    "realized_volatility_from_cache",
    "relative_activity_from_cache",
    "relative_trades_from_cache",
    "relative_volume_from_cache",
    "resample_fields",
    "resample_from_cache",
    "resample_validity",
    "return_validity",
    "returns_from_cache",
    "save_panel",
    "shift_to_close",
    "symbols_without_data",
    "tail_report",
    "validate_panel",
    "validity_mask",
]
