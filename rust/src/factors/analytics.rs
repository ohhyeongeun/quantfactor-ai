//! Factor validation analytics: IC, Rank IC, IR, Breadth, Factor Returns, and Correlations.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::linalg::{argsort_asc, mean, pearson_corr, round_dp, spearman_corr, std_dev, Matrix};
use crate::types::MarketDataset;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorStats {
    pub ic_mean: f64,
    pub rank_ic_mean: f64,
    pub ic_ir: f64,
    pub ic_t_stat: f64,
    pub hit_rate: f64,
    pub ls_ann_return: f64,
    pub ls_ann_vol: f64,
    pub ls_sharpe: f64,
    pub active_ann_return: f64,
    pub tracking_error: f64,
    pub information_ratio: f64,
    pub avg_monthly_turnover: f64,
    pub implied_breadth: f64,
}

/// Compute monthly Pearson IC and Spearman Rank IC between `score[t-1]` and `return[t]`.
pub fn compute_ic_series(factor_scores: &Matrix, forward_returns: &Matrix) -> (Vec<f64>, Vec<f64>) {
    let t_len = factor_scores.rows;
    if t_len <= 1 {
        return (vec![], vec![]);
    }
    let mut ic = vec![0.0; t_len - 1];
    let mut rank_ic = vec![0.0; t_len - 1];
    for t in 1..t_len {
        let x = factor_scores.row(t - 1);
        let y = forward_returns.row(t);
        ic[t - 1] = pearson_corr(x, y);
        rank_ic[t - 1] = spearman_corr(x, y);
    }
    (ic, rank_ic)
}

/// Compute monthly factor mimicking portfolio returns (lagged scores -> next-month returns).
pub fn compute_factor_returns(
    factor_scores: &BTreeMap<String, Matrix>,
    returns: &Matrix,
    quantile_frac: f64,
    long_only: bool,
) -> BTreeMap<String, Vec<f64>> {
    let t_len = returns.rows;
    let n_len = returns.cols;
    let k = ((n_len as f64 * quantile_frac).round() as usize).max(2).min(n_len);
    let mut out = BTreeMap::new();

    for (name, panel) in factor_scores {
        let mut fret = vec![0.0; t_len];
        for t in 1..t_len {
            let order = argsort_asc(panel.row(t - 1));
            let top_idx = &order[n_len - k..];
            let bot_idx = &order[..k];
            let ret_row = returns.row(t);
            let top_mean = top_idx.iter().map(|&i| ret_row[i]).sum::<f64>() / k as f64;
            if long_only {
                fret[t] = top_mean;
            } else {
                let bot_mean = bot_idx.iter().map(|&i| ret_row[i]).sum::<f64>() / k as f64;
                fret[t] = top_mean - bot_mean;
            }
        }
        out.insert(name.clone(), fret);
    }
    out
}

/// Compute the cross-factor return correlation matrix.
pub fn compute_factor_correlation(
    factor_returns: &BTreeMap<String, Vec<f64>>,
    ordered_names: Option<&[String]>,
) -> (Vec<String>, Matrix) {
    let names: Vec<String> = match ordered_names {
        Some(list) => list.to_vec(),
        None => factor_returns.keys().cloned().collect(),
    };
    let k = names.len();
    let mut corr = Matrix::eye(k);
    for i in 0..k {
        let xi = &factor_returns[&names[i]][1..];
        for j in (i + 1)..k {
            let xj = &factor_returns[&names[j]][1..];
            let c = pearson_corr(xi, xj);
            corr[(i, j)] = c;
            corr[(j, i)] = c;
        }
    }
    (names, corr)
}

/// Compute comprehensive factor validation statistics.
pub fn compute_factor_analytics(
    dataset: &MarketDataset,
    factor_scores: &BTreeMap<String, Matrix>,
    quantile_frac: f64,
) -> BTreeMap<String, FactorStats> {
    let ls_returns = compute_factor_returns(factor_scores, &dataset.returns, quantile_frac, false);
    let lo_returns = compute_factor_returns(factor_scores, &dataset.returns, quantile_frac, true);
    let t_len = dataset.n_periods();
    let n_len = dataset.n_assets();
    let k = ((n_len as f64 * quantile_frac).round() as usize).max(2).min(n_len);
    let mut stats = BTreeMap::new();

    for (name, panel) in factor_scores {
        let (ic, rank_ic) = compute_ic_series(panel, &dataset.returns);
        let ls = &ls_returns[name][1..];
        let lo = &lo_returns[name][1..];
        let bm = &dataset.benchmark_returns[1..];
        let active: Vec<f64> = lo.iter().zip(bm.iter()).map(|(a, b)| a - b).collect();

        let ann_ret_ls = mean(ls) * 12.0;
        let ann_vol_ls = std_dev(ls, 1) * 12.0_f64.sqrt() + 1e-12;
        let sharpe_ls = ann_ret_ls / ann_vol_ls;

        let ann_active = mean(&active) * 12.0;
        let te = std_dev(&active, 1) * 12.0_f64.sqrt() + 1e-12;
        let ir = ann_active / te;

        // Monthly top-quantile turnover
        let mut turnovers = Vec::with_capacity(t_len.saturating_sub(1));
        let mut prev_set: HashSet<usize> = argsort_asc(panel.row(0))[n_len - k..]
            .iter()
            .copied()
            .collect();
        for t in 1..t_len {
            let cur_set: HashSet<usize> = argsort_asc(panel.row(t))[n_len - k..]
                .iter()
                .copied()
                .collect();
            let diff_count = cur_set.difference(&prev_set).count();
            turnovers.push(diff_count as f64 / k as f64);
            prev_set = cur_set;
        }

        let ic_mean = mean(&ic);
        let ic_std = std_dev(&ic, 1) + 1e-12;
        let ic_ir = ic_mean / ic_std;
        let t_stat = ic_mean / (ic_std / (ic.len().max(1) as f64).sqrt());
        let implied_breadth = (ir.abs() / ic_mean.abs().max(0.01)).powi(2).min(500.0);
        let hit_rate = ls.iter().filter(|&&v| v > 0.0).count() as f64 / ls.len().max(1) as f64;

        stats.insert(
            name.clone(),
            FactorStats {
                ic_mean: round_dp(ic_mean, 4),
                rank_ic_mean: round_dp(mean(&rank_ic), 4),
                ic_ir: round_dp(ic_ir, 4),
                ic_t_stat: round_dp(t_stat, 3),
                hit_rate: round_dp(hit_rate, 4),
                ls_ann_return: round_dp(ann_ret_ls, 4),
                ls_ann_vol: round_dp(ann_vol_ls, 4),
                ls_sharpe: round_dp(sharpe_ls, 4),
                active_ann_return: round_dp(ann_active, 4),
                tracking_error: round_dp(te, 4),
                information_ratio: round_dp(ir, 4),
                avg_monthly_turnover: round_dp(mean(&turnovers), 4),
                implied_breadth: round_dp(implied_breadth, 1),
            },
        );
    }
    stats
}
