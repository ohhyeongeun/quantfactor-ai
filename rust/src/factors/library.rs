//! Complete 10-Factor Style Library (50 single-factor signals + smart enhancements).

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::factors::preprocessing::{normalize_cross_section, sector_neutralize};
use crate::linalg::{median, quantile, round_dp, Matrix};
use crate::types::{MarketDataset, FACTOR_STYLES};

#[derive(Debug, Clone, Copy)]
pub struct SingleFactorSpec {
    pub metric: &'static str,
    pub direction: f64,
    pub weight: f64,
    pub description: &'static str,
}

pub fn factor_catalog(style: &str) -> Option<&'static [SingleFactorSpec]> {
    static VALUE: [SingleFactorSpec; 5] = [
        SingleFactorSpec { metric: "pe", direction: -1.0, weight: 0.25, description: "Price-to-Earnings (inverse)" },
        SingleFactorSpec { metric: "pb", direction: -1.0, weight: 0.20, description: "Price-to-Book (inverse)" },
        SingleFactorSpec { metric: "ps", direction: -1.0, weight: 0.15, description: "Price-to-Sales (inverse)" },
        SingleFactorSpec { metric: "pcf", direction: -1.0, weight: 0.20, description: "Price-to-Cash-Flow (inverse)" },
        SingleFactorSpec { metric: "ev_ebitda", direction: -1.0, weight: 0.20, description: "EV/EBITDA (inverse)" },
    ];
    static GROWTH: [SingleFactorSpec; 5] = [
        SingleFactorSpec { metric: "sales_growth", direction: 1.0, weight: 0.25, description: "Sales Growth Rate" },
        SingleFactorSpec { metric: "op_income_growth", direction: 1.0, weight: 0.20, description: "Operating Income Growth Rate" },
        SingleFactorSpec { metric: "net_income_growth", direction: 1.0, weight: 0.15, description: "Net Income Growth Rate" },
        SingleFactorSpec { metric: "eps_growth", direction: 1.0, weight: 0.25, description: "EPS Growth Rate" },
        SingleFactorSpec { metric: "roe_growth", direction: 1.0, weight: 0.15, description: "ROE Growth Rate" },
    ];
    static QUALITY: [SingleFactorSpec; 5] = [
        SingleFactorSpec { metric: "roe", direction: 1.0, weight: 0.25, description: "Return on Equity (ROE)" },
        SingleFactorSpec { metric: "roa", direction: 1.0, weight: 0.20, description: "Return on Assets (ROA)" },
        SingleFactorSpec { metric: "debt_to_equity", direction: -1.0, weight: 0.20, description: "Debt-to-Equity Ratio (inverse)" },
        SingleFactorSpec { metric: "earnings_quality", direction: 1.0, weight: 0.20, description: "Earnings Quality (CFO/NI)" },
        SingleFactorSpec { metric: "earnings_variability", direction: -1.0, weight: 0.15, description: "Earnings Variability (inverse)" },
    ];
    static MOMENTUM: [SingleFactorSpec; 5] = [
        SingleFactorSpec { metric: "mom_12_1", direction: 1.0, weight: 0.35, description: "12-1M Intermediate Price Momentum" },
        SingleFactorSpec { metric: "sales_momentum", direction: 1.0, weight: 0.15, description: "Sales Momentum" },
        SingleFactorSpec { metric: "earnings_momentum", direction: 1.0, weight: 0.20, description: "Earnings Momentum" },
        SingleFactorSpec { metric: "revision_momentum", direction: 1.0, weight: 0.20, description: "Earnings Revision Momentum" },
        SingleFactorSpec { metric: "rsi_14", direction: 1.0, weight: 0.10, description: "Relative Strength Index (RSI)" },
    ];
    static DIVIDEND: [SingleFactorSpec; 4] = [
        SingleFactorSpec { metric: "dividend_yield", direction: 1.0, weight: 0.30, description: "Dividend Yield" },
        SingleFactorSpec { metric: "dividend_growth", direction: 1.0, weight: 0.25, description: "Dividend Growth Rate" },
        SingleFactorSpec { metric: "dividend_coverage", direction: 1.0, weight: 0.20, description: "Dividend Coverage Ratio" },
        SingleFactorSpec { metric: "fcf_to_dividend", direction: 1.0, weight: 0.25, description: "Free Cash Flow to Dividend" },
    ];
    static VOLATILITY: [SingleFactorSpec; 5] = [
        SingleFactorSpec { metric: "hist_vol", direction: -1.0, weight: 0.25, description: "Historical Volatility (inverse)" },
        SingleFactorSpec { metric: "ivol", direction: -1.0, weight: 0.25, description: "Idiosyncratic Volatility (inverse)" },
        SingleFactorSpec { metric: "downside_vol", direction: -1.0, weight: 0.20, description: "Downside Volatility (inverse)" },
        SingleFactorSpec { metric: "beta", direction: -1.0, weight: 0.15, description: "Market Beta (inverse)" },
        SingleFactorSpec { metric: "rolling_mdd", direction: -1.0, weight: 0.15, description: "Rolling Max Drawdown (inverse)" },
    ];
    static EFFICIENCY: [SingleFactorSpec; 5] = [
        SingleFactorSpec { metric: "asset_turnover", direction: 1.0, weight: 0.30, description: "Asset Turnover Ratio" },
        SingleFactorSpec { metric: "inventory_turnover", direction: 1.0, weight: 0.20, description: "Inventory Turnover" },
        SingleFactorSpec { metric: "working_capital_eff", direction: 1.0, weight: 0.20, description: "Working Capital Efficiency" },
        SingleFactorSpec { metric: "receivables_turnover", direction: 1.0, weight: 0.15, description: "Receivables Turnover" },
        SingleFactorSpec { metric: "operating_leverage", direction: -1.0, weight: 0.15, description: "Operating Leverage Risk (inverse)" },
    ];
    static ANALYST: [SingleFactorSpec; 5] = [
        SingleFactorSpec { metric: "earnings_surprise", direction: 1.0, weight: 0.25, description: "Earnings Surprise (SUE)" },
        SingleFactorSpec { metric: "earnings_revision", direction: 1.0, weight: 0.25, description: "Earnings Estimate Revisions" },
        SingleFactorSpec { metric: "rec_change", direction: 1.0, weight: 0.15, description: "Recommendation Changes" },
        SingleFactorSpec { metric: "forecast_dispersion", direction: -1.0, weight: 0.15, description: "Forecast Dispersion (inverse)" },
        SingleFactorSpec { metric: "target_price_premium", direction: 1.0, weight: 0.20, description: "Target Price Premium (TPP)" },
    ];
    static INVESTOR_ACTIVITY: [SingleFactorSpec; 5] = [
        SingleFactorSpec { metric: "insider_buying", direction: 1.0, weight: 0.25, description: "Net Insider Buying" },
        SingleFactorSpec { metric: "short_interest", direction: -1.0, weight: 0.25, description: "Short Interest Ratio (inverse)" },
        SingleFactorSpec { metric: "inst_ownership_chg", direction: 1.0, weight: 0.25, description: "Institutional Ownership Flow" },
        SingleFactorSpec { metric: "turnover_ratio", direction: 1.0, weight: 0.10, description: "Trading Turnover Ratio" },
        SingleFactorSpec { metric: "abnormal_volume", direction: 1.0, weight: 0.15, description: "Abnormal Volume Signal" },
    ];
    static SIZE: [SingleFactorSpec; 5] = [
        SingleFactorSpec { metric: "market_cap", direction: -1.0, weight: 0.30, description: "Market Capitalization (inverse)" },
        SingleFactorSpec { metric: "free_float_mcap", direction: -1.0, weight: 0.25, description: "Free-Float Market Cap (inverse)" },
        SingleFactorSpec { metric: "enterprise_value", direction: -1.0, weight: 0.15, description: "Enterprise Value (inverse)" },
        SingleFactorSpec { metric: "sales_size", direction: -1.0, weight: 0.15, description: "Revenue Size (inverse)" },
        SingleFactorSpec { metric: "total_assets", direction: -1.0, weight: 0.15, description: "Total Assets Size (inverse)" },
    ];

    match style {
        "value" => Some(&VALUE),
        "growth" => Some(&GROWTH),
        "quality" => Some(&QUALITY),
        "momentum" => Some(&MOMENTUM),
        "dividend" => Some(&DIVIDEND),
        "volatility" => Some(&VOLATILITY),
        "efficiency" => Some(&EFFICIENCY),
        "analyst" => Some(&ANALYST),
        "investor_activity" => Some(&INVESTOR_ACTIVITY),
        "size" => Some(&SIZE),
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuPontRow {
    pub ticker: String,
    pub sector: String,
    pub roe: f64,
    pub profit_margin: f64,
    pub asset_turnover: f64,
    pub equity_multiplier: f64,
}

#[derive(Debug, Clone)]
pub struct FactorEngine {
    pub normalization: String,
    pub winsor_pct: f64,
    pub sector_neutral: bool,
    pub avoid_value_trap: bool,
    pub vol_managed_momentum: bool,
    pub dynamic_quality_trend: bool,
    pub dividend_cut_filter: bool,
}

impl Default for FactorEngine {
    fn default() -> Self {
        Self {
            normalization: "zscore".into(),
            winsor_pct: 0.025,
            sector_neutral: false,
            avoid_value_trap: true,
            vol_managed_momentum: true,
            dynamic_quality_trend: true,
            dividend_cut_filter: true,
        }
    }
}

impl FactorEngine {
    pub fn with_options(normalization: &str, winsor_pct: f64, sector_neutral: bool) -> Self {
        Self {
            normalization: normalization.to_string(),
            winsor_pct,
            sector_neutral,
            ..Self::default()
        }
    }

    fn score_style_at_t(
        &self,
        dataset: &MarketDataset,
        style: &str,
        t: usize,
    ) -> Result<Vec<f64>, String> {
        let specs = factor_catalog(style)
            .ok_or_else(|| format!("Unknown factor style: {}", style))?;
        let n = dataset.n_assets();
        let mut accum = vec![0.0; n];
        let mut total_w = 0.0;

        for spec in specs {
            let Some(mat) = dataset.raw_metrics.get(spec.metric) else {
                continue;
            };
            let raw_vec: Vec<f64> = mat.row(t).iter().map(|&v| v * spec.direction).collect();
            let norm_vec = normalize_cross_section(
                &raw_vec,
                &self.normalization,
                self.winsor_pct,
                false,
            )?;
            for i in 0..n {
                accum[i] += spec.weight * norm_vec[i];
            }
            total_w += spec.weight;
        }

        if total_w <= 0.0 {
            return Ok(vec![0.0; n]);
        }

        let mut score: Vec<f64> = accum.iter().map(|&v| v / total_w).collect();

        if style == "momentum" && self.vol_managed_momentum {
            if let Some(hvol_mat) = dataset.raw_metrics.get("hist_vol") {
                let vol: Vec<f64> = hvol_mat.row(t).iter().map(|&v| v.clamp(0.10, 0.80)).collect();
                let med_vol = median(&vol).max(1e-8);
                for i in 0..n {
                    score[i] /= (vol[i] / med_vol).sqrt();
                }
            }
        }

        if style == "dividend" && self.dividend_cut_filter {
            if let Some(pr_mat) = dataset.raw_metrics.get("payout_ratio") {
                let payout = pr_mat.row(t);
                for i in 0..n {
                    if payout[i] > 0.85 {
                        score[i] -= (payout[i] - 0.85) * 2.5;
                    }
                }
            }
        }

        if self.sector_neutral {
            Ok(sector_neutralize(&score, &dataset.sectors))
        } else {
            normalize_cross_section(&score, &self.normalization, self.winsor_pct, false)
        }
    }

    /// Compute `(T, N)` factor score matrices for the requested factor styles in parallel.
    pub fn compute_scores(
        &self,
        dataset: &MarketDataset,
        styles: Option<&[String]>,
    ) -> Result<BTreeMap<String, Matrix>, String> {
        let target_styles: Vec<String> = match styles {
            Some(s) => s.to_vec(),
            None => FACTOR_STYLES.iter().map(|s| s.to_string()).collect(),
        };

        let mut needed = target_styles.clone();
        if self.avoid_value_trap
            && target_styles.iter().any(|s| s == "value")
            && !needed.iter().any(|s| s == "quality")
        {
            needed.push("quality".into());
        }

        let t_len = dataset.n_periods();
        let n_len = dataset.n_assets();

        // Parallelize across factor styles using Rayon
        let computed: Result<Vec<(String, Matrix)>, String> = needed
            .par_iter()
            .map(|style| {
                if factor_catalog(style).is_none() {
                    return Err(format!("Unknown factor style: {}", style));
                }
                let mut panel = Matrix::zeros(t_len, n_len);
                for t in 0..t_len {
                    let row = self.score_style_at_t(dataset, style, t)?;
                    panel.row_mut(t).copy_from_slice(&row);
                }

                // Dynamic Quality Improvement Trend: blend level + 3M delta Q
                if style == "quality" && self.dynamic_quality_trend && t_len > 3 {
                    let orig = panel.clone();
                    for t in 3..t_len {
                        let delta_q: Vec<f64> = (0..n_len)
                            .map(|i| orig[(t, i)] - orig[(t - 3, i)])
                            .collect();
                        let trend_z = normalize_cross_section(
                            &delta_q,
                            &self.normalization,
                            self.winsor_pct,
                            false,
                        )?;
                        let blended: Vec<f64> = (0..n_len)
                            .map(|i| 0.80 * orig[(t, i)] + 0.20 * trend_z[i])
                            .collect();
                        let normed = normalize_cross_section(
                            &blended,
                            &self.normalization,
                            self.winsor_pct,
                            false,
                        )?;
                        panel.row_mut(t).copy_from_slice(&normed);
                    }
                }
                Ok((style.clone(), panel))
            })
            .collect();

        let mut scores: BTreeMap<String, Matrix> = computed?.into_iter().collect();

        // Value-Trap Avoidance: penalize deep value stocks with bottom-15% quality
        if self.avoid_value_trap && scores.contains_key("value") && scores.contains_key("quality") {
            let qua_panel = scores["quality"].clone();
            let val_panel = scores.get_mut("value").unwrap();
            for t in 0..t_len {
                let q_row = qua_panel.row(t);
                let q_cut = quantile(q_row, 0.15);
                let mut v_row = val_panel.row(t).to_vec();
                for i in 0..n_len {
                    if q_row[i] < q_cut {
                        v_row[i] -= 0.65;
                    }
                }
                let normed = normalize_cross_section(
                    &v_row,
                    &self.normalization,
                    self.winsor_pct,
                    false,
                )?;
                val_panel.row_mut(t).copy_from_slice(&normed);
            }
        }

        let mut out = BTreeMap::new();
        for s in target_styles {
            if let Some(m) = scores.remove(&s) {
                out.insert(s, m);
            }
        }
        Ok(out)
    }

    /// Compute GARP (Growth at a Reasonable Price) composite score.
    pub fn compute_garp_score(&self, dataset: &MarketDataset) -> Result<Matrix, String> {
        let styles = vec!["growth".into(), "value".into(), "quality".into()];
        let scores = self.compute_scores(dataset, Some(&styles))?;
        let t_len = dataset.n_periods();
        let n_len = dataset.n_assets();
        let mut garp = Matrix::zeros(t_len, n_len);
        for t in 0..t_len {
            let g = scores["growth"].row(t);
            let v = scores["value"].row(t);
            let q = scores["quality"].row(t);
            let combo: Vec<f64> = (0..n_len)
                .map(|i| 0.45 * g[i] + 0.35 * v[i] + 0.20 * q[i])
                .collect();
            let normed = normalize_cross_section(
                &combo,
                &self.normalization,
                self.winsor_pct,
                false,
            )?;
            garp.row_mut(t).copy_from_slice(&normed);
        }
        Ok(garp)
    }

    /// DuPont Decomposition linking Efficiency and Profitability.
    pub fn compute_dupont_decomposition(
        &self,
        dataset: &MarketDataset,
        t: Option<usize>,
    ) -> Result<Vec<DuPontRow>, String> {
        let idx = t.unwrap_or_else(|| dataset.n_periods().saturating_sub(1));
        let roe = dataset
            .raw_metrics
            .get("roe")
            .ok_or("Missing roe metric")?
            .row(idx);
        let roa = dataset
            .raw_metrics
            .get("roa")
            .ok_or("Missing roa metric")?
            .row(idx);
        let at = dataset
            .raw_metrics
            .get("asset_turnover")
            .ok_or("Missing asset_turnover metric")?
            .row(idx);
        let de = dataset
            .raw_metrics
            .get("debt_to_equity")
            .ok_or("Missing debt_to_equity metric")?
            .row(idx);

        let mut rows = Vec::with_capacity(dataset.n_assets());
        for i in 0..dataset.n_assets() {
            let profit_margin = roa[i] / at[i].max(1e-4);
            let equity_multiplier = 1.0 + de[i];
            rows.push(DuPontRow {
                ticker: dataset.tickers[i].clone(),
                sector: dataset.sectors[i].clone(),
                roe: round_dp(roe[i], 4),
                profit_margin: round_dp(profit_margin, 4),
                asset_turnover: round_dp(at[i], 4),
                equity_multiplier: round_dp(equity_multiplier, 4),
            });
        }
        Ok(rows)
    }
}

pub fn compute_all_factor_scores(
    dataset: &MarketDataset,
    normalization: &str,
    winsor_pct: f64,
    sector_neutral: bool,
) -> Result<BTreeMap<String, Matrix>, String> {
    let engine = FactorEngine::with_options(normalization, winsor_pct, sector_neutral);
    engine.compute_scores(dataset, None)
}
