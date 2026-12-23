"""Factor timing, macro regime-switching, and AI/ML factor rotation models (Ch. 15.5 & Ch. 16)."""

from quantfactor.timing.ai_models import (
    AdaptiveBanditFactorRotator,
    GradientBoostedFactorModel,
    LassoFactorSelector,
    RidgeFactorPredictor,
    apply_partial_timing,
    ts_momentum_factor_weights,
)
from quantfactor.timing.regime import (
    GaussianRegimeModel,
    MacroCycleTimer,
)

__all__ = [
    "MacroCycleTimer",
    "GaussianRegimeModel",
    "RidgeFactorPredictor",
    "LassoFactorSelector",
    "GradientBoostedFactorModel",
    "AdaptiveBanditFactorRotator",
    "ts_momentum_factor_weights",
    "apply_partial_timing",
]
