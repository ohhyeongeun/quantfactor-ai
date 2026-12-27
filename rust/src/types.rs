//! Shared data structures and configuration models for QuantFactor AI.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::linalg::Matrix;

pub const FACTOR_STYLES: [&str; 10] = [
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
];

pub fn factor_label(style: &str) -> &'static str {
    match style {
        "value" => "Value (가치)",
        "growth" => "Growth (성장)",
        "quality" => "Quality (퀄리티)",
        "momentum" => "Momentum (모멘텀)",
        "dividend" => "Dividend (배당)",
        "volatility" => "Low Volatility (저변동성)",
        "efficiency" => "Efficiency (효율성)",
        "analyst" => "Analyst Forecasts (애널리스트 예측)",
        "investor_activity" => "Investor Activity (투자자 활동)",
        "size" => "Size (소형주 규모)",
        _ => "Unknown",
    }
}

pub const SECTORS: [&str; 10] = [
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
];

/// Monthly multi-asset panel dataset containing prices, returns, fundamentals, and macro series.
#[derive(Debug, Clone)]
pub struct MarketDataset {
    pub dates: Vec<String>,
    pub tickers: Vec<String>,
    pub names: Vec<String>,
    pub sectors: Vec<String>,
    /// (T, N)
    pub prices: Matrix,
    /// (T, N) monthly simple returns
    pub returns: Matrix,
    /// (T,) cap-weighted market benchmark returns
    pub benchmark_returns: Vec<f64>,
    /// (T, N) market cap in billions USD
    pub market_cap: Matrix,
    /// (T, N) average daily dollar volume in millions USD
    pub adv_usd: Matrix,
    /// metric_name -> (T, N)
    pub raw_metrics: BTreeMap<String, Matrix>,
    /// macro_name -> (T,)
    pub macro_series: BTreeMap<String, Vec<f64>>,
    /// (T,) integer regime IDs if simulated
    pub true_regimes: Option<Vec<usize>>,
}

impl MarketDataset {
    pub fn n_periods(&self) -> usize {
        self.returns.rows
    }

    pub fn n_assets(&self) -> usize {
        self.returns.cols
    }
}

/// Practical portfolio construction constraints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortfolioConstraints {
    pub max_weight: f64,
    pub min_weight: f64,
    pub max_turnover: Option<f64>,
    pub sector_neutral: bool,
    pub max_sector_weight: f64,
    pub min_adv_usd: f64,
    pub top_n: usize,
}

impl Default for PortfolioConstraints {
    fn default() -> Self {
        Self {
            max_weight: 0.08,
            min_weight: 0.0,
            max_turnover: Some(0.35),
            sector_neutral: false,
            max_sector_weight: 0.30,
            min_adv_usd: 1.0,
            top_n: 25,
        }
    }
}

/// Configuration for multi-factor walk-forward backtesting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestConfig {
    pub selected_factors: Vec<String>,
    pub weighting_method: String,
    pub combination_mode: String,
    pub normalization: String,
    pub winsor_pct: f64,
    pub rebalance_mode: String,
    pub rebalance_freq: usize,
    pub drift_threshold: f64,
    pub timing_mode: String,
    pub timing_tilt: f64,
    pub crash_protection: bool,
    pub target_te: Option<f64>,
    pub transaction_cost_bps: f64,
    pub lookback: usize,
    pub risk_free_rate: f64,
    pub hybrid_alpha: f64,
    pub constraints: PortfolioConstraints,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            selected_factors: vec![
                "value".into(),
                "quality".into(),
                "momentum".into(),
                "volatility".into(),
                "growth".into(),
            ],
            weighting_method: "risk_parity".into(),
            combination_mode: "blending".into(),
            normalization: "zscore".into(),
            winsor_pct: 0.025,
            rebalance_mode: "periodic".into(),
            rebalance_freq: 1,
            drift_threshold: 0.04,
            timing_mode: "none".into(),
            timing_tilt: 0.35,
            crash_protection: true,
            target_te: None,
            transaction_cost_bps: 15.0,
            lookback: 24,
            risk_free_rate: 0.025,
            hybrid_alpha: 0.5,
            constraints: PortfolioConstraints::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoldingRow {
    pub ticker: String,
    pub name: String,
    pub sector: String,
    pub weight: f64,
    pub composite_score: f64,
    pub market_cap_b: f64,
    pub adv_m: f64,
    pub factor_scores: BTreeMap<String, f64>,
}

/// Comprehensive walk-forward backtest results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BacktestResult {
    pub config: BacktestConfig,
    pub dates: Vec<String>,
    pub portfolio_returns: Vec<f64>,
    pub gross_returns: Vec<f64>,
    pub benchmark_returns: Vec<f64>,
    pub equity_curve: Vec<f64>,
    pub benchmark_curve: Vec<f64>,
    pub drawdowns: Vec<f64>,
    pub turnovers: Vec<f64>,
    pub weights_history: Matrix,
    pub factor_weights_history: BTreeMap<String, Vec<f64>>,
    pub regime_history: Vec<String>,
    pub crash_scale_history: Vec<f64>,
    pub metrics: BTreeMap<String, f64>,
    pub attribution: serde_json::Value,
    pub latest_holdings: Vec<HoldingRow>,
}
