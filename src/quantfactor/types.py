"""Shared data structures and configuration models for QuantFactor AI."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FACTOR_STYLES: list[str] = [
    "value",
    "growth",
    "quality",
    "momentum",
    "dividend",
    "volatility",
    "efficiency",
    "analyst",
    "investor_activity",
    "size",
]

FACTOR_LABELS: dict[str, str] = {
    "value": "Value (가치)",
    "growth": "Growth (성장)",
    "quality": "Quality (퀄리티)",
    "momentum": "Momentum (모멘텀)",
    "dividend": "Dividend (배당)",
    "volatility": "Low Volatility (저변동성)",
    "efficiency": "Efficiency (효율성)",
    "analyst": "Analyst Forecasts (애널리스트 예측)",
    "investor_activity": "Investor Activity (투자자 활동)",
    "size": "Size (소형주 규모)",
}

SECTORS: list[str] = [
    "Technology",
    "Financials",
    "Healthcare",
    "Industrials",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Materials",
    "Utilities",
    "Communication Services",
]


@dataclass
class MarketDataset:
    """Monthly multi-asset panel dataset containing prices, returns, fundamentals, and macro series.

    Shapes:
        T = number of monthly periods
        N = number of stocks
    """

    dates: list[str]
    tickers: list[str]
    names: list[str]
    sectors: list[str]
    prices: np.ndarray  # (T, N)
    returns: np.ndarray  # (T, N) monthly simple returns
    benchmark_returns: np.ndarray  # (T,) cap-weighted market benchmark returns
    market_cap: np.ndarray  # (T, N) in billions USD
    adv_usd: np.ndarray  # (T, N) average daily dollar volume in millions USD
    raw_metrics: dict[str, np.ndarray]  # metric_name -> (T, N)
    macro: dict[str, np.ndarray]  # macro_name -> (T,)
    true_regimes: np.ndarray | None = None  # (T,) integer regime IDs if simulated

    @property
    def n_periods(self) -> int:
        return int(self.returns.shape[0])

    @property
    def n_assets(self) -> int:
        return int(self.returns.shape[1])


@dataclass
class PortfolioConstraints:
    """Practical portfolio construction constraints."""

    max_weight: float = 0.08
    min_weight: float = 0.0
    max_turnover: float | None = 0.35
    sector_neutral: bool = False
    max_sector_weight: float = 0.30
    min_adv_usd: float = 1.0  # Minimum average daily dollar volume ($M)
    top_n: int = 25


@dataclass
class BacktestConfig:
    """Configuration for multi-factor walk-forward backtesting."""

    selected_factors: list[str] = field(
        default_factory=lambda: ["value", "quality", "momentum", "volatility", "growth"]
    )
    weighting_method: str = "risk_parity"
    # Options: equal, inverse_vol, ir_weighted, correlation_aware, risk_parity,
    #          min_variance, max_sharpe, hybrid, ml_ridge, ml_gbdt, rl_adaptive
    combination_mode: str = "blending"  # blending | layering
    normalization: str = "zscore"  # zscore | rank | minmax
    winsor_pct: float = 0.025
    rebalance_mode: str = "periodic"  # periodic | threshold | cost_aware | adaptive_rl
    rebalance_freq: int = 1  # months (1=monthly, 3=quarterly)
    drift_threshold: float = 0.04
    timing_mode: str = "none"  # none | macro | regime_switching | ts_momentum | partial_timing | ai_rotation
    timing_tilt: float = 0.35  # Max tilt strength for partial timing
    crash_protection: bool = True
    target_te: float | None = None  # Annualized tracking error cap (e.g., 0.06)
    transaction_cost_bps: float = 15.0  # Round-trip/one-way cost per unit turnover in bps
    lookback: int = 24  # Rolling estimation window in months
    risk_free_rate: float = 0.025  # Annualized risk-free rate
    hybrid_alpha: float = 0.5  # Blend between factor-score weights and risk weights
    constraints: PortfolioConstraints = field(default_factory=PortfolioConstraints)


@dataclass
class BacktestResult:
    """Comprehensive walk-forward backtest results."""

    config: BacktestConfig
    dates: list[str]
    portfolio_returns: np.ndarray  # (T_eval,) net returns
    gross_returns: np.ndarray  # (T_eval,) gross returns
    benchmark_returns: np.ndarray  # (T_eval,)
    equity_curve: np.ndarray  # (T_eval,) cumulative wealth (starts ~1.0)
    benchmark_curve: np.ndarray  # (T_eval,)
    drawdowns: np.ndarray  # (T_eval,)
    turnovers: np.ndarray  # (T_eval,)
    weights_history: np.ndarray  # (T_eval, N)
    factor_weights_history: dict[str, list[float]]
    regime_history: list[str]
    crash_scale_history: list[float]
    metrics: dict[str, float]
    attribution: dict[str, object]
    latest_holdings: list[dict[str, object]]
