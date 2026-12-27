//! Multi-factor portfolio construction: Blending vs Layering and practical constraints.

use std::collections::{BTreeMap, BTreeSet};

use crate::linalg::{argsort_asc, Matrix};
use crate::portfolio::optimizers::{
    ledoit_wolf_covariance, project_capped_simplex, risk_parity_weights,
};
use crate::types::PortfolioConstraints;

fn apply_sector_caps(
    weights: &[f64],
    sectors: &[String],
    max_sector_weight: f64,
    sector_neutral: bool,
    benchmark_weights: Option<&[f64]>,
) -> Vec<f64> {
    let n = weights.len();
    let mut w = weights.to_vec();
    let unique_secs: Vec<&str> = sectors
        .iter()
        .map(|s| s.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    if sector_neutral {
        if let Some(bm) = benchmark_weights {
            let mut out = vec![0.0; n];
            for sec in &unique_secs {
                let idx: Vec<usize> = sectors
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| if s == sec { Some(i) } else { None })
                    .collect();
                let target_sec_w: f64 = idx.iter().map(|&i| bm[i]).sum();
                let cur_sec_w: f64 = idx.iter().map(|&i| w[i]).sum();
                if cur_sec_w > 1e-12 {
                    for &i in &idx {
                        out[i] = w[i] * (target_sec_w / cur_sec_w);
                    }
                }
                // A sector with no current weight stays at zero: equal-weighting
                // it here would revive names the liquidity filter excluded.
                // Remaining sectors are renormalized below.
            }
            let s: f64 = out.iter().sum();
            return if s > 1e-12 {
                out.iter().map(|&v| v / s).collect()
            } else {
                w
            };
        }
    }

    for _ in 0..15 {
        let mut excess = 0.0;
        let mut capped = vec![false; n];
        for sec in &unique_secs {
            let idx: Vec<usize> = sectors
                .iter()
                .enumerate()
                .filter_map(|(i, s)| if s == sec { Some(i) } else { None })
                .collect();
            let sw: f64 = idx.iter().map(|&i| w[i]).sum();
            if sw > max_sector_weight + 1e-9 {
                excess += sw - max_sector_weight;
                let ratio = max_sector_weight / sw;
                for &i in &idx {
                    w[i] *= ratio;
                    capped[i] = true;
                }
            }
        }
        if excess < 1e-9 {
            break;
        }
        let free_sum: f64 = (0..n)
            .filter(|&i| !capped[i] && w[i] > 1e-12)
            .map(|i| w[i])
            .sum();
        if free_sum > 1e-12 {
            for i in 0..n {
                if !capped[i] && w[i] > 1e-12 {
                    w[i] += excess * (w[i] / free_sum);
                }
            }
        } else {
            break;
        }
    }

    let s: f64 = w.iter().sum();
    if s > 1e-12 {
        w.iter().map(|&v| v / s).collect()
    } else {
        weights.to_vec()
    }
}

/// Apply liquidity filter, concentration limits, sector controls, and turnover cap.
pub fn apply_portfolio_constraints(
    raw_weights: &[f64],
    sectors: &[String],
    adv_usd: &[f64],
    constraints: &PortfolioConstraints,
    prev_weights: Option<&[f64]>,
    benchmark_weights: Option<&[f64]>,
) -> Vec<f64> {
    let n = raw_weights.len();
    let mut w: Vec<f64> = raw_weights.iter().map(|&v| v.max(0.0)).collect();

    // 1. Liquidity constraint
    let liquid: Vec<bool> = adv_usd.iter().map(|&a| a >= constraints.min_adv_usd).collect();
    let any_liquid = liquid.iter().any(|&b| b);
    if any_liquid {
        for i in 0..n {
            if !liquid[i] {
                w[i] = 0.0;
            }
        }
    }
    let s: f64 = w.iter().sum();
    if s <= 1e-12 {
        for i in 0..n {
            w[i] = if !any_liquid || liquid[i] { 1.0 } else { 0.0 };
        }
    }
    let s: f64 = w.iter().sum();
    for wi in &mut w {
        *wi /= s;
    }

    // 2. Concentration limit (max single-stock weight)
    let active_idx: Vec<usize> = (0..n).filter(|&i| w[i] > 1e-12).collect();
    if !active_idx.is_empty() {
        let eff_cap = constraints.max_weight.max(1.0 / active_idx.len() as f64 + 1e-6);
        let sub: Vec<f64> = active_idx.iter().map(|&i| w[i]).collect();
        let w_sub = project_capped_simplex(&sub, constraints.min_weight, eff_cap, 1.0);
        let mut w_new = vec![0.0; n];
        for (&idx, &val) in active_idx.iter().zip(w_sub.iter()) {
            w_new[idx] = val;
        }
        w = w_new;
    }

    // 3. Sector neutralization or sector concentration cap
    w = apply_sector_caps(
        &w,
        sectors,
        constraints.max_sector_weight,
        constraints.sector_neutral,
        benchmark_weights,
    );

    // Re-enforce single-stock max weight after sector redistribution
    let active_idx: Vec<usize> = (0..n).filter(|&i| w[i] > 1e-12).collect();
    if !active_idx.is_empty() {
        let eff_cap = constraints.max_weight.max(1.0 / active_idx.len() as f64 + 1e-6);
        let sub: Vec<f64> = active_idx.iter().map(|&i| w[i]).collect();
        let w_sub = project_capped_simplex(&sub, 0.0, eff_cap, 1.0);
        let mut w_new = vec![0.0; n];
        for (&idx, &val) in active_idx.iter().zip(w_sub.iter()) {
            w_new[idx] = val;
        }
        w = w_new;
    }

    // 4. Turnover constraint (one-way turnover = 0.5 * sum(|w - prev_w|))
    if let (Some(prev), Some(max_to)) = (prev_weights, constraints.max_turnover) {
        let turnover: f64 = 0.5
            * w.iter()
                .zip(prev.iter())
                .map(|(&a, &b)| (a - b).abs())
                .sum::<f64>();
        if turnover > max_to && turnover > 1e-12 {
            let blend = max_to / turnover;
            for i in 0..n {
                w[i] = (prev[i] + blend * (w[i] - prev[i])).max(0.0);
            }
            let s: f64 = w.iter().sum();
            if s > 1e-12 {
                for wi in &mut w {
                    *wi /= s;
                }
            }
        }
    }

    // Liquidity is a hard constraint: sector redistribution and turnover
    // blending must not revive excluded names.
    if any_liquid {
        for i in 0..n {
            if !liquid[i] {
                w[i] = 0.0;
            }
        }
        let s: f64 = w.iter().sum();
        if s > 1e-12 {
            for wi in &mut w {
                *wi /= s;
            }
        }
    }

    w
}

/// Factor Blending (Integrated Multi-Factor Score Construction).
#[allow(clippy::too_many_arguments)]
pub fn construct_blended_portfolio(
    factor_scores_t: &BTreeMap<String, Vec<f64>>,
    factor_weights: &BTreeMap<String, f64>,
    returns_window: &Matrix,
    sectors: &[String],
    adv_usd: &[f64],
    constraints: &PortfolioConstraints,
    weighting_mode: &str,
    hybrid_alpha: f64,
    prev_weights: Option<&[f64]>,
    benchmark_weights: Option<&[f64]>,
) -> Vec<f64> {
    let n = factor_scores_t.values().next().map(|v| v.len()).unwrap_or(0);
    let mut composite = vec![0.0; n];
    for (name, &fw) in factor_weights {
        if let Some(sc) = factor_scores_t.get(name) {
            for i in 0..n {
                composite[i] += fw * sc[i];
            }
        }
    }

    let liquid_count = adv_usd.iter().filter(|&&a| a >= constraints.min_adv_usd).count();
    let adj_score: Vec<f64> = (0..n)
        .map(|i| {
            if adv_usd[i] >= constraints.min_adv_usd {
                composite[i]
            } else {
                -1e9
            }
        })
        .collect();
    let top_k = constraints.top_n.min(if liquid_count > 0 { liquid_count } else { n });
    let order = argsort_asc(&adj_score);
    let selected: Vec<usize> = order[n - top_k..].to_vec();

    let min_sel = selected
        .iter()
        .map(|&i| composite[i])
        .fold(f64::INFINITY, f64::min);
    let sel_scores: Vec<f64> = selected
        .iter()
        .map(|&i| composite[i] - min_sel + 0.25)
        .collect();
    let s_sum: f64 = sel_scores.iter().sum();
    let w_score: Vec<f64> = sel_scores.iter().map(|&x| x / s_sum).collect();

    let w_risk = if returns_window.rows >= 6 && selected.len() >= 2 {
        let sub_ret = returns_window.select_cols(&selected);
        let sub_cov = ledoit_wolf_covariance(&sub_ret);
        if matches!(weighting_mode, "risk_parity" | "min_variance" | "inverse_vol") {
            risk_parity_weights(&sub_cov, None, constraints.max_weight, 300, 1e-9)
        } else {
            let inv_vols: Vec<f64> = sub_cov
                .diag()
                .iter()
                .map(|&v| 1.0 / v.max(1e-10).sqrt())
                .collect();
            let iv_sum: f64 = inv_vols.iter().sum();
            inv_vols.iter().map(|&x| x / iv_sum).collect()
        }
    } else {
        vec![1.0 / selected.len().max(1) as f64; selected.len()]
    };

    let w_sel: Vec<f64> = w_score
        .iter()
        .zip(w_risk.iter())
        .map(|(&ws, &wr)| {
            if matches!(weighting_mode, "risk_parity" | "min_variance" | "inverse_vol") {
                0.35 * ws + 0.65 * wr
            } else if weighting_mode == "hybrid" {
                hybrid_alpha * ws + (1.0 - hybrid_alpha) * wr
            } else {
                0.70 * ws + 0.30 * wr
            }
        })
        .collect();

    let mut raw = vec![0.0; n];
    for (&idx, &val) in selected.iter().zip(w_sel.iter()) {
        raw[idx] = val;
    }

    apply_portfolio_constraints(
        &raw,
        sectors,
        adv_usd,
        constraints,
        prev_weights,
        benchmark_weights,
    )
}

/// Factor Layering (Portfolio-of-Factor-Sleeves Construction).
#[allow(clippy::too_many_arguments)]
pub fn construct_layered_portfolio(
    factor_scores_t: &BTreeMap<String, Vec<f64>>,
    factor_weights: &BTreeMap<String, f64>,
    _returns_window: &Matrix,
    sectors: &[String],
    adv_usd: &[f64],
    constraints: &PortfolioConstraints,
    prev_weights: Option<&[f64]>,
    benchmark_weights: Option<&[f64]>,
) -> Vec<f64> {
    let n = factor_scores_t.values().next().map(|v| v.len()).unwrap_or(0);
    let liquid_count = adv_usd.iter().filter(|&&a| a >= constraints.min_adv_usd).count();
    let top_k = constraints.top_n.min(if liquid_count > 0 { liquid_count } else { n });

    let mut combined = vec![0.0; n];
    for (name, &fw) in factor_weights {
        if fw <= 1e-9 {
            continue;
        }
        let Some(f_sc) = factor_scores_t.get(name) else {
            continue;
        };
        let score: Vec<f64> = (0..n)
            .map(|i| {
                if adv_usd[i] >= constraints.min_adv_usd {
                    f_sc[i]
                } else {
                    -1e9
                }
            })
            .collect();
        let order = argsort_asc(&score);
        let selected = &order[n - top_k..];
        let min_s = selected
            .iter()
            .map(|&i| score[i])
            .fold(f64::INFINITY, f64::min);
        let sel_s: Vec<f64> = selected.iter().map(|&i| score[i] - min_s + 0.25).collect();
        let s_sum: f64 = sel_s.iter().sum();
        for (&idx, &val) in selected.iter().zip(sel_s.iter()) {
            combined[idx] += fw * (val / s_sum);
        }
    }

    apply_portfolio_constraints(
        &combined,
        sectors,
        adv_usd,
        constraints,
        prev_weights,
        benchmark_weights,
    )
}
