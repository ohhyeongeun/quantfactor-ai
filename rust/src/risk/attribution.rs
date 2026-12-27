//! Factor-based and Brinson-Fachler performance attribution.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

use crate::linalg::{mean, round_dp, solve_linear, Matrix};

/// Decompose cumulative active return into lagged factor exposures * factor premia + residual alpha.
pub fn compute_factor_attribution(
    portfolio_returns: &[f64],
    benchmark_returns: &[f64],
    weights_history: &Matrix,
    benchmark_weights_history: &Matrix,
    factor_scores_eval: &BTreeMap<String, Matrix>,
    factor_returns_eval: &BTreeMap<String, Vec<f64>>,
    factor_names: &[String],
) -> Value {
    let t_len = portfolio_returns.len();
    let k = factor_names.len();
    let n = weights_history.cols;
    let active_ret: Vec<f64> = (0..t_len)
        .map(|t| portfolio_returns[t] - benchmark_returns[t])
        .collect();
    let total_active: f64 = active_ret.iter().sum();

    let mut raw_contrib = Matrix::zeros(t_len, k);
    let mut avg_active_exp = BTreeMap::new();
    let mut exposure_effect = BTreeMap::new();
    let mut premium_effect = BTreeMap::new();

    for (k_idx, name) in factor_names.iter().enumerate() {
        let scores = &factor_scores_eval[name];
        let f_ret = &factor_returns_eval[name];
        let mut act_exp_series = vec![0.0; t_len];
        for t in 0..t_len {
            let wp = weights_history.row(t);
            let wb = benchmark_weights_history.row(t);
            let sc = scores.row(t);
            let mut s = 0.0;
            for i in 0..n {
                s += (wp[i] - wb[i]) * sc[i];
            }
            act_exp_series[t] = s;
            raw_contrib[(t, k_idx)] = s * f_ret[t];
        }
        let b_bar = mean(&act_exp_series);
        avg_active_exp.insert(name.clone(), round_dp(b_bar, 4));
        let exp_timing: f64 = (0..t_len)
            .map(|t| (act_exp_series[t] - b_bar) * f_ret[t])
            .sum();
        let prem_static: f64 = b_bar * f_ret.iter().sum::<f64>();
        exposure_effect.insert(name.clone(), round_dp(exp_timing, 4));
        premium_effect.insert(name.clone(), round_dp(prem_static, 4));
    }

    let scale: Vec<f64> = if t_len > k + 2 {
        let xt = raw_contrib.transpose();
        let mut a = xt.matmul(&raw_contrib);
        for i in 0..k {
            a[(i, i)] += 1e-4;
        }
        let rhs = xt.matvec(&active_ret);
        solve_linear(&a, &rhs)
            .into_iter()
            .map(|s| s.clamp(0.15, 1.5))
            .collect()
    } else {
        vec![0.5; k]
    };

    let mut factor_totals = BTreeMap::new();
    let mut total_factor_sum = 0.0;
    for (i, name) in factor_names.iter().enumerate() {
        let col_sum: f64 = (0..t_len).map(|t| raw_contrib[(t, i)] * scale[i]).sum();
        let r = round_dp(col_sum, 4);
        total_factor_sum += r;
        factor_totals.insert(name.clone(), r);
    }
    let idiosyncratic_alpha = total_active - total_factor_sum;

    json!({
        "cumulative_active_return": round_dp(total_active, 4),
        "total_factor_contribution": round_dp(total_factor_sum, 4),
        "idiosyncratic_alpha": round_dp(idiosyncratic_alpha, 4),
        "factor_contributions": factor_totals,
        "average_active_exposures": avg_active_exp,
        "static_exposure_effect": premium_effect,
        "dynamic_timing_effect": exposure_effect,
    })
}

/// Brinson-Fachler Sector Allocation, Security Selection, and Interaction Attribution.
pub fn compute_brinson_attribution(
    weights_history: &Matrix,
    benchmark_weights_history: &Matrix,
    asset_returns_eval: &Matrix,
    sectors: &[String],
) -> Value {
    let t_len = asset_returns_eval.rows;
    let unique_secs: Vec<&str> = sectors
        .iter()
        .map(|s| s.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let sec_indices: BTreeMap<&str, Vec<usize>> = unique_secs
        .iter()
        .map(|&sec| {
            let idx = sectors
                .iter()
                .enumerate()
                .filter_map(|(i, s)| if s == sec { Some(i) } else { None })
                .collect();
            (sec, idx)
        })
        .collect();

    let mut alloc_total = 0.0;
    let mut select_total = 0.0;
    let mut inter_total = 0.0;
    let mut by_sec_raw: BTreeMap<String, [f64; 4]> = unique_secs
        .iter()
        .map(|&s| (s.to_string(), [0.0; 4]))
        .collect();

    for t in 0..t_len {
        let wp = weights_history.row(t);
        let wb = benchmark_weights_history.row(t);
        let r = asset_returns_eval.row(t);
        let rb_tot: f64 = wb.iter().zip(r.iter()).map(|(&a, &b)| a * b).sum();

        for &sec in &unique_secs {
            let idx = &sec_indices[sec];
            let wp_s: f64 = idx.iter().map(|&i| wp[i]).sum();
            let wb_s: f64 = idx.iter().map(|&i| wb[i]).sum();
            let rp_s = if wp_s > 1e-12 {
                idx.iter().map(|&i| wp[i] * r[i]).sum::<f64>() / wp_s
            } else {
                rb_tot
            };
            let rb_s = if wb_s > 1e-12 {
                idx.iter().map(|&i| wb[i] * r[i]).sum::<f64>() / wb_s
            } else {
                rb_tot
            };

            let alloc = (wp_s - wb_s) * (rb_s - rb_tot);
            let select = wb_s * (rp_s - rb_s);
            let inter = (wp_s - wb_s) * (rp_s - rb_s);

            alloc_total += alloc;
            select_total += select;
            inter_total += inter;

            let entry = by_sec_raw.get_mut(sec).unwrap();
            entry[0] += alloc;
            entry[1] += select;
            entry[2] += inter;
            entry[3] += alloc + select + inter;
        }
    }

    let mut by_sector = BTreeMap::new();
    for (sec, vals) in by_sec_raw {
        by_sector.insert(
            sec,
            json!({
                "allocation": round_dp(vals[0], 4),
                "selection": round_dp(vals[1], 4),
                "interaction": round_dp(vals[2], 4),
                "total": round_dp(vals[3], 4),
            }),
        );
    }

    json!({
        "allocation_effect": round_dp(alloc_total, 4),
        "selection_effect": round_dp(select_total, 4),
        "interaction_effect": round_dp(inter_total, 4),
        "total_active_sum": round_dp(alloc_total + select_total + inter_total, 4),
        "by_sector": by_sector,
    })
}
