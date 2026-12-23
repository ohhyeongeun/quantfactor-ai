"""10-style factor library, cross-sectional preprocessing, and validation analytics."""

from quantfactor.factors.analytics import (
    compute_factor_analytics,
    compute_factor_correlation,
    compute_factor_returns,
    compute_ic_series,
)
from quantfactor.factors.library import (
    FACTOR_CATALOG,
    FactorEngine,
    compute_all_factor_scores,
)
from quantfactor.factors.preprocessing import (
    mad_clip,
    normalize_cross_section,
    sector_neutralize,
    winsorize,
)

__all__ = [
    "FACTOR_CATALOG",
    "FactorEngine",
    "compute_all_factor_scores",
    "winsorize",
    "mad_clip",
    "normalize_cross_section",
    "sector_neutralize",
    "compute_ic_series",
    "compute_factor_returns",
    "compute_factor_correlation",
    "compute_factor_analytics",
]
