//! Risk-adjusted performance metrics and multi-scenario stress testing.

use std::collections::BTreeMap;

use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StudentT};
use serde_json::{json, Value};

use crate::linalg::{mean, median, quantile, round_dp, std_dev, variance};

/// Compute institutional risk-adjusted metrics suite (Sharpe, Sortino, Treynor, Calmar, IR, VaR/CVaR).
pub fn compute_performance_metrics(
    portfolio_returns: &[f64],
    benchmark_returns: &[f64],
    turnovers: &[f64],
    risk_free_annual: f64,
) -> BTreeMap<String, f64> {
    let t_len = portfolio_returns.len();
    let mut out = BTreeMap::new();
    if t_len < 2 {
        return out;
    }

    let rf_m = risk_free_annual / 12.0;
    let mut wealth = Vec::with_capacity(t_len);
    let mut bm_wealth = Vec::with_capacity(t_len);
    let mut w_cur = 1.0;
    let mut b_cur = 1.0;
    for i in 0..t_len {
        w_cur *= 1.0 + portfolio_returns[i];
        b_cur *= 1.0 + benchmark_returns[i];
        wealth.push(w_cur);
        bm_wealth.push(b_cur);
    }

    let total_ret = wealth[t_len - 1] - 1.0;
    let bm_total_ret = bm_wealth[t_len - 1] - 1.0;
    let years = t_len as f64 / 12.0;
    let cagr = wealth[t_len - 1].max(1e-12).powf(1.0 / years.max(1e-6)) - 1.0;
    let bm_cagr = bm_wealth[t_len - 1].max(1e-12).powf(1.0 / years.max(1e-6)) - 1.0;

    let ann_vol = std_dev(portfolio_returns, 1) * 12.0_f64.sqrt();
    let bm_vol = std_dev(benchmark_returns, 1) * 12.0_f64.sqrt();
    let excess: Vec<f64> = portfolio_returns.iter().map(|&r| r - rf_m).collect();
    let sharpe = (mean(&excess) * 12.0) / ann_vol.max(1e-10);

    // Downside deviation for Sortino Ratio
    let downside_sq: f64 = excess.iter().map(|&e| e.min(0.0).powi(2)).sum::<f64>() / t_len as f64;
    let downside_dev = downside_sq.sqrt() * 12.0_f64.sqrt();
    let sortino = (mean(&excess) * 12.0) / downside_dev.max(1e-10);

    // Drawdowns & Calmar Ratio
    let mut peak = 1.0_f64; // initial wealth, so an initial loss is a drawdown
    let mut mdd = 0.0_f64;
    for &w in &wealth {
        if w > peak {
            peak = w;
        }
        let dd = w / peak - 1.0;
        if dd < mdd {
            mdd = dd;
        }
    }
    let mut bm_peak = 1.0_f64;
    let mut bm_mdd = 0.0_f64;
    for &bw in &bm_wealth {
        if bw > bm_peak {
            bm_peak = bw;
        }
        let dd = bw / bm_peak - 1.0;
        if dd < bm_mdd {
            bm_mdd = dd;
        }
    }
    let calmar = cagr / mdd.abs().max(1e-10);

    // CAPM Alpha / Beta & Treynor
    let rb_ex: Vec<f64> = benchmark_returns.iter().map(|&r| r - rf_m).collect();
    let var_b = variance(&rb_ex, 1);
    let m_ex = mean(&excess);
    let m_rb = mean(&rb_ex);
    let cov_pb = if var_b > 1e-12 {
        excess
            .iter()
            .zip(rb_ex.iter())
            .map(|(&a, &b)| (a - m_ex) * (b - m_rb))
            .sum::<f64>()
            / (t_len - 1) as f64
    } else {
        0.0
    };
    let beta = cov_pb / var_b.max(1e-12);
    let alpha_ann = (m_ex - beta * m_rb) * 12.0;
    let treynor = (m_ex * 12.0) / beta.abs().max(1e-6);

    // Active return, Tracking Error, Information Ratio
    let active: Vec<f64> = portfolio_returns
        .iter()
        .zip(benchmark_returns.iter())
        .map(|(&p, &b)| p - b)
        .collect();
    let active_ann = mean(&active) * 12.0;
    let te = std_dev(&active, 1) * 12.0_f64.sqrt();
    let ir = active_ann / te.max(1e-10);

    // Tail risk: Historical VaR & CVaR at 95% and 99%
    let var_95 = quantile(portfolio_returns, 0.05);
    let tail_95: Vec<f64> = portfolio_returns
        .iter()
        .copied()
        .filter(|&r| r <= var_95)
        .collect();
    let cvar_95 = if tail_95.is_empty() {
        var_95
    } else {
        mean(&tail_95)
    };
    let var_99 = quantile(portfolio_returns, 0.01);
    let tail_99: Vec<f64> = portfolio_returns
        .iter()
        .copied()
        .filter(|&r| r <= var_99)
        .collect();
    let cvar_99 = if tail_99.is_empty() {
        var_99
    } else {
        mean(&tail_99)
    };

    // Upside / Downside capture ratios
    let up_p: Vec<f64> = portfolio_returns
        .iter()
        .zip(benchmark_returns.iter())
        .filter(|(_, &b)| b > 0.0)
        .map(|(&p, _)| p)
        .collect();
    let up_b: Vec<f64> = benchmark_returns.iter().copied().filter(|&b| b > 0.0).collect();
    let up_capture = if !up_b.is_empty() {
        mean(&up_p) / mean(&up_b)
    } else {
        1.0
    };

    let dn_p: Vec<f64> = portfolio_returns
        .iter()
        .zip(benchmark_returns.iter())
        .filter(|(_, &b)| b < 0.0)
        .map(|(&p, _)| p)
        .collect();
    let dn_b: Vec<f64> = benchmark_returns.iter().copied().filter(|&b| b < 0.0).collect();
    let down_capture = if !dn_b.is_empty() {
        mean(&dn_p) / mean(&dn_b)
    } else {
        1.0
    };

    let win_rate =
        portfolio_returns.iter().filter(|&&r| r > 0.0).count() as f64 / t_len as f64;
    let active_hit_rate = active.iter().filter(|&&a| a > 0.0).count() as f64 / t_len as f64;

    out.insert("total_return".into(), round_dp(total_ret, 4));
    out.insert("benchmark_total_return".into(), round_dp(bm_total_ret, 4));
    out.insert("cagr".into(), round_dp(cagr, 4));
    out.insert("benchmark_cagr".into(), round_dp(bm_cagr, 4));
    out.insert("excess_cagr".into(), round_dp(cagr - bm_cagr, 4));
    out.insert("ann_volatility".into(), round_dp(ann_vol, 4));
    out.insert("benchmark_volatility".into(), round_dp(bm_vol, 4));
    out.insert("sharpe_ratio".into(), round_dp(sharpe, 4));
    out.insert("sortino_ratio".into(), round_dp(sortino, 4));
    out.insert("treynor_ratio".into(), round_dp(treynor, 4));
    out.insert("calmar_ratio".into(), round_dp(calmar, 4));
    out.insert("information_ratio".into(), round_dp(ir, 4));
    out.insert("tracking_error".into(), round_dp(te, 4));
    out.insert("alpha_ann".into(), round_dp(alpha_ann, 4));
    out.insert("beta".into(), round_dp(beta, 4));
    out.insert("max_drawdown".into(), round_dp(mdd, 4));
    out.insert("benchmark_mdd".into(), round_dp(bm_mdd, 4));
    out.insert("var_95_monthly".into(), round_dp(var_95, 4));
    out.insert("cvar_95_monthly".into(), round_dp(cvar_95, 4));
    out.insert("var_99_monthly".into(), round_dp(var_99, 4));
    out.insert("cvar_99_monthly".into(), round_dp(cvar_99, 4));
    out.insert("win_rate".into(), round_dp(win_rate, 4));
    out.insert("active_hit_rate".into(), round_dp(active_hit_rate, 4));
    out.insert("upside_capture".into(), round_dp(up_capture, 4));
    out.insert("downside_capture".into(), round_dp(down_capture, 4));
    out.insert("avg_monthly_turnover".into(), round_dp(mean(turnovers), 4));

    out
}

struct StressScenario {
    name: &'static str,
    kind: &'static str,
    market_shock: f64,
    factor_shocks: &'static [(&'static str, f64)],
    description: &'static str,
}

const STRESS_SCENARIOS: [StressScenario; 5] = [
    StressScenario {
        name: "2008 Global Financial Crisis (GFC)",
        kind: "Historical",
        market_shock: -0.38,
        factor_shocks: &[
            ("value", -0.10), ("growth", -0.04), ("quality", 0.14), ("momentum", -0.06),
            ("dividend", -0.05), ("volatility", 0.18), ("efficiency", 0.06),
            ("analyst", -0.04), ("investor_activity", -0.05), ("size", -0.12),
        ],
        description: "Severe credit crisis, flight-to-quality, and sharp equity drawdown.",
    },
    StressScenario {
        name: "2020 COVID-19 Liquidity Shock",
        kind: "Historical",
        market_shock: -0.26,
        factor_shocks: &[
            ("value", -0.14), ("growth", 0.11), ("quality", 0.12), ("momentum", 0.07),
            ("dividend", -0.09), ("volatility", 0.10), ("efficiency", 0.05),
            ("analyst", 0.03), ("investor_activity", 0.02), ("size", -0.15),
        ],
        description: "Sudden global lockdown shock; high-quality growth outperformed deep value/small-cap.",
    },
    StressScenario {
        name: "2022 Aggressive Rate-Hike & Inflation Regime",
        kind: "Historical",
        market_shock: -0.19,
        factor_shocks: &[
            ("value", 0.12), ("growth", -0.16), ("quality", 0.04), ("momentum", -0.03),
            ("dividend", 0.11), ("volatility", 0.09), ("efficiency", 0.05),
            ("analyst", -0.02), ("investor_activity", -0.03), ("size", -0.06),
        ],
        description: "Rapid monetary tightening compressing long-duration growth multiples.",
    },
    StressScenario {
        name: "Momentum Crash & Sharp Reversal",
        kind: "Hypothetical",
        market_shock: 0.12,
        factor_shocks: &[
            ("value", 0.11), ("growth", -0.05), ("quality", -0.06), ("momentum", -0.22),
            ("dividend", 0.02), ("volatility", -0.10), ("efficiency", -0.02),
            ("analyst", -0.07), ("investor_activity", -0.04), ("size", 0.09),
        ],
        description: "Violent V-shaped rebound crushing past winners (Momentum Crash, Ch. 7.4).",
    },
    StressScenario {
        name: "Global Simultaneous Liquidity Freeze",
        kind: "Hypothetical",
        market_shock: -0.22,
        factor_shocks: &[
            ("value", -0.08), ("growth", -0.08), ("quality", 0.10), ("momentum", -0.11),
            ("dividend", 0.03), ("volatility", 0.14), ("efficiency", 0.04),
            ("analyst", -0.05), ("investor_activity", -0.12), ("size", -0.18),
        ],
        description: "Cross-market liquidity evaporation hitting small-cap and high-turnover names.",
    },
];

/// Run Historical, Hypothetical, Reverse Stress Test, and Fat-Tail Student-t Monte Carlo.
pub fn run_stress_tests(
    portfolio_beta: f64,
    portfolio_factor_exposures: &BTreeMap<String, f64>,
    portfolio_returns: &[f64],
    target_reverse_loss: f64,
    n_mc_sims: usize,
    seed: u64,
) -> Value {
    let mut scenario_results = Vec::with_capacity(STRESS_SCENARIOS.len());
    for sc in &STRESS_SCENARIOS {
        let mut factor_pnl = 0.0;
        for (fname, &exp) in portfolio_factor_exposures {
            if let Some(&(_, shock)) = sc.factor_shocks.iter().find(|(k, _)| *k == fname.as_str()) {
                factor_pnl += exp * shock * 0.35;
            }
        }
        let crash_amp = if sc.market_shock < -0.20 { 1.12 } else { 1.0 };
        let est_pnl = (portfolio_beta * sc.market_shock + factor_pnl) * crash_amp;
        let rel_vs_bm = est_pnl - sc.market_shock;

        scenario_results.push(json!({
            "name": sc.name,
            "type": sc.kind,
            "market_shock": round_dp(sc.market_shock, 4),
            "estimated_portfolio_return": round_dp(est_pnl, 4),
            "relative_vs_benchmark": round_dp(rel_vs_bm, 4),
            "factor_impact": round_dp(factor_pnl, 4),
            "description": sc.description,
        }));
    }

    // Reverse Stress Test
    let eff_beta = portfolio_beta.abs().max(0.35);
    let required_mkt_shock = target_reverse_loss / (eff_beta * 1.10);
    let dominant_vuln = portfolio_factor_exposures
        .iter()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(k, _)| k.as_str())
        .unwrap_or("market");

    let reverse_stress = json!({
        "target_loss": round_dp(target_reverse_loss, 4),
        "implied_market_shock": round_dp(required_mkt_shock, 4),
        "implied_vix_level": round_dp((16.0 + required_mkt_shock.abs() * 140.0).min(85.0), 1),
        "dominant_vulnerability": dominant_vuln,
    });

    // Fat-tail Student-t (df=4) Monte Carlo simulation
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mu_m = mean(portfolio_returns);
    let vol_m = std_dev(portfolio_returns, 1) + 1e-6;
    let df = 4.0_f64;
    let t_dist = StudentT::new(df).unwrap();
    let scale = (df / (df - 2.0)).sqrt();

    let mut sim_annual = Vec::with_capacity(n_mc_sims);
    for _ in 0..n_mc_sims {
        let mut wealth = 1.0;
        for _ in 0..12 {
            let draw = t_dist.sample(&mut rng) / scale;
            let r_m = (mu_m + vol_m * draw).clamp(-0.60, 0.80);
            wealth *= 1.0 + r_m;
        }
        sim_annual.push(wealth - 1.0);
    }

    let p05 = quantile(&sim_annual, 0.05);
    let p01 = quantile(&sim_annual, 0.01);
    let tail_05: Vec<f64> = sim_annual.iter().copied().filter(|&v| v <= p05).collect();
    let cvar_05 = if tail_05.is_empty() { p05 } else { mean(&tail_05) };
    let prob_loss_10 =
        sim_annual.iter().filter(|&&v| v < -0.10).count() as f64 / n_mc_sims.max(1) as f64;

    let mc_summary = json!({
        "simulations": n_mc_sims,
        "distribution": "Student-t (df=4, fat tails)",
        "median_1y_return": round_dp(median(&sim_annual), 4),
        "p05_1y_return": round_dp(p05, 4),
        "p01_1y_return": round_dp(p01, 4),
        "cvar_05_1y": round_dp(cvar_05, 4),
        "prob_loss_gt_10pct": round_dp(prob_loss_10, 4),
    });

    json!({
        "scenarios": scenario_results,
        "reverse_stress_test": reverse_stress,
        "monte_carlo_tail": mc_summary,
    })
}
