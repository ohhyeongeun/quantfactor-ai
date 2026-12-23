"""QuantFactor AI — Open-Source AI Quant Multi-Factor Portfolio Engine & Studio."""

from quantfactor.backtest.engine import run_backtest, run_strategy_comparison
from quantfactor.data.loader import load_custom_csv
from quantfactor.data.simulator import generate_market_dataset
from quantfactor.factors.analytics import (
    compute_factor_analytics,
    compute_factor_correlation,
    compute_factor_returns,
)
from quantfactor.factors.library import FACTOR_CATALOG, FactorEngine, compute_all_factor_scores
from quantfactor.portfolio.optimizers import (
    correlation_aware_weights,
    equal_weights,
    inverse_volatility_weights,
    ir_weights,
    max_sharpe_weights,
    minimum_variance_weights,
    optimize_factor_weights,
    risk_parity_weights,
)
from quantfactor.risk.metrics import compute_performance_metrics, run_stress_tests
from quantfactor.types import (
    FACTOR_LABELS,
    FACTOR_STYLES,
    BacktestConfig,
    BacktestResult,
    MarketDataset,
    PortfolioConstraints,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "FACTOR_STYLES",
    "FACTOR_LABELS",
    "FACTOR_CATALOG",
    "MarketDataset",
    "PortfolioConstraints",
    "BacktestConfig",
    "BacktestResult",
    "generate_market_dataset",
    "load_custom_csv",
    "FactorEngine",
    "compute_all_factor_scores",
    "compute_factor_returns",
    "compute_factor_correlation",
    "compute_factor_analytics",
    "equal_weights",
    "inverse_volatility_weights",
    "ir_weights",
    "correlation_aware_weights",
    "risk_parity_weights",
    "minimum_variance_weights",
    "max_sharpe_weights",
    "optimize_factor_weights",
    "compute_performance_metrics",
    "run_stress_tests",
    "run_backtest",
    "run_strategy_comparison",
]
