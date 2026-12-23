"""Factor risk modeling, risk-adjusted metrics, stress testing, and performance attribution (Ch. 17)."""

from quantfactor.risk.attribution import (
    compute_brinson_attribution,
    compute_factor_attribution,
)
from quantfactor.risk.metrics import (
    compute_performance_metrics,
    run_stress_tests,
)
from quantfactor.risk.risk_model import (
    FactorCrashGuard,
    FactorRiskModel,
)

__all__ = [
    "FactorRiskModel",
    "FactorCrashGuard",
    "compute_performance_metrics",
    "run_stress_tests",
    "compute_factor_attribution",
    "compute_brinson_attribution",
]
