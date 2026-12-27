//! QuantFactor AI — High-performance Rust multi-factor quantitative portfolio engine.

pub mod backtest;
pub mod data;
pub mod factors;
pub mod linalg;
pub mod portfolio;
pub mod risk;
pub mod timing;
pub mod types;

pub use backtest::{run_backtest, run_strategy_comparison, StrategyComparisonRow};
pub use data::{export_dataset_json, generate_market_dataset, load_custom_csv, REGIME_NAMES};
pub use factors::{
    compute_all_factor_scores, compute_factor_analytics, compute_factor_correlation,
    compute_factor_returns, factor_catalog, FactorEngine, FactorStats,
};
pub use types::{
    factor_label, BacktestConfig, BacktestResult, HoldingRow, MarketDataset, PortfolioConstraints,
    FACTOR_STYLES, SECTORS,
};
