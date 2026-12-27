//! Macro-based factor timing and Gaussian Markov Regime-Switching models (HMM).

use std::collections::BTreeMap;

use crate::data::REGIME_NAMES;
use crate::linalg::{argsort_desc, quantile, round_dp, variance, Matrix};
use crate::portfolio::optimizers::project_capped_simplex;

/// Economically grounded strategic tilts per macro regime.
pub fn regime_factor_tilt(regime: &str, factor: &str) -> f64 {
    match regime {
        "Recovery" => match factor {
            "value" => 1.45,
            "size" => 1.35,
            "growth" => 1.15,
            "efficiency" => 1.10,
            "analyst" => 1.05,
            "investor_activity" => 1.05,
            "quality" => 0.85,
            "momentum" => 0.80,
            "dividend" => 0.80,
            "volatility" => 0.70,
            _ => 1.0,
        },
        "Expansion" => match factor {
            "momentum" => 1.45,
            "growth" => 1.35,
            "analyst" => 1.25,
            "investor_activity" => 1.15,
            "quality" => 1.05,
            "efficiency" => 1.05,
            "value" => 0.90,
            "size" => 0.95,
            "dividend" => 0.80,
            "volatility" => 0.80,
            _ => 1.0,
        },
        "Slowdown" => match factor {
            "quality" => 1.40,
            "volatility" => 1.35,
            "dividend" => 1.25,
            "efficiency" => 1.20,
            "analyst" => 0.95,
            "value" => 0.90,
            "momentum" => 0.85,
            "investor_activity" => 0.85,
            "growth" => 0.75,
            "size" => 0.65,
            _ => 1.0,
        },
        "Contraction" => match factor {
            "volatility" => 1.55,
            "quality" => 1.50,
            "dividend" => 1.35,
            "efficiency" => 1.10,
            "analyst" => 0.85,
            "investor_activity" => 0.80,
            "value" => 0.75,
            "growth" => 0.60,
            "momentum" => 0.55,
            "size" => 0.55,
            _ => 1.0,
        },
        _ => 1.0,
    }
}

#[derive(Debug, Default, Clone)]
pub struct MacroCycleTimer;

impl MacroCycleTimer {
    pub fn new() -> Self {
        Self
    }

    /// Return `(regime_name, soft_regime_probabilities)` using only information available at `<= t`.
    pub fn classify(
        &self,
        macro_series: &BTreeMap<String, Vec<f64>>,
        t: usize,
    ) -> (String, BTreeMap<String, f64>) {
        let gdp = macro_series["gdp_growth"][t];
        let inf = macro_series["inflation"][t];
        let spread = macro_series["credit_spread"][t];
        let vix = macro_series["vix"][t];
        let gdp_prev = macro_series["gdp_growth"][t.saturating_sub(3)];
        let gdp_delta = gdp - gdp_prev;

        let obs = [gdp, inf, spread, vix, gdp_delta];
        let centroids: [[f64; 5]; 4] = [
            [2.6, 1.9, 1.5, 17.5, 0.9],   // Recovery
            [3.1, 2.5, 1.0, 14.0, 0.2],   // Expansion
            [1.1, 3.8, 2.2, 22.0, -0.8],  // Slowdown
            [-1.4, 2.2, 4.0, 33.0, -1.2], // Contraction
        ];
        let scales = [1.6, 1.2, 1.0, 7.0, 1.0];

        let mut logits = [0.0_f64; 4];
        let mut max_logit = f64::NEG_INFINITY;
        for r in 0..4 {
            let mut dist = 0.0;
            for j in 0..5 {
                let d = (obs[j] - centroids[r][j]) / scales[j];
                dist += d * d;
            }
            logits[r] = -0.5 * dist;
            if logits[r] > max_logit {
                max_logit = logits[r];
            }
        }

        let mut probs = [0.0_f64; 4];
        let mut p_sum = 0.0;
        for r in 0..4 {
            probs[r] = (logits[r] - max_logit).exp();
            p_sum += probs[r];
        }
        let mut best_idx = 0;
        let mut best_p = -1.0;
        let mut prob_map = BTreeMap::new();
        for r in 0..4 {
            probs[r] /= p_sum;
            if probs[r] > best_p {
                best_p = probs[r];
                best_idx = r;
            }
            prob_map.insert(REGIME_NAMES[r].to_string(), round_dp(probs[r], 4));
        }

        (REGIME_NAMES[best_idx].to_string(), prob_map)
    }

    /// Apply probability-weighted macro regime tilts to strategic factor weights.
    pub fn tilted_weights(
        &self,
        base_weights: &[f64],
        factor_names: &[String],
        regime_probs: &BTreeMap<String, f64>,
        tilt_strength: f64,
    ) -> Vec<f64> {
        let k = factor_names.len();
        let mut multipliers = vec![0.0; k];
        for (reg_name, &prob) in regime_probs {
            for (i, fname) in factor_names.iter().enumerate() {
                multipliers[i] += prob * regime_factor_tilt(reg_name, fname);
            }
        }
        let mut w: Vec<f64> = (0..k)
            .map(|i| {
                let blended = (1.0 - tilt_strength) + tilt_strength * multipliers[i];
                (base_weights[i] * blended).max(0.01)
            })
            .collect();
        let s: f64 = w.iter().sum();
        for wi in &mut w {
            *wi /= s;
        }
        project_capped_simplex(&w, 0.02, 0.60, 1.0)
    }
}

/// 2-to-4 state Gaussian Markov Regime-Switching Model (HMM forward filter).
#[derive(Debug, Clone)]
pub struct GaussianRegimeModel {
    pub n_states: usize,
}

impl GaussianRegimeModel {
    pub fn new(n_states: usize) -> Self {
        Self {
            n_states: n_states.max(2),
        }
    }

    /// Fit a diagonal-Gaussian HMM via EM on the rolling window and return `(state_probs_t, regime_weights)`.
    pub fn fit_and_filter(
        &self,
        benchmark_window: &[f64],
        factor_returns_window: &Matrix,
    ) -> (Vec<f64>, Vec<f64>) {
        let t_len = benchmark_window.len();
        let k = factor_returns_window.cols;
        let s_cnt = self.n_states;
        if t_len < 12 {
            return (vec![1.0 / s_cnt as f64; s_cnt], vec![1.0 / k.max(1) as f64; k]);
        }

        let f0: Vec<f64> = benchmark_window.to_vec();
        let f1: Vec<f64> = benchmark_window.iter().map(|v| v.abs()).collect();

        let mut means = vec![[0.0_f64; 2]; s_cnt];
        for s in 0..s_cnt {
            let q = if s_cnt > 1 {
                0.2 + 0.6 * (s as f64 / (s_cnt - 1) as f64)
            } else {
                0.5
            };
            means[s][0] = quantile(&f0, q);
            means[s][1] = quantile(&f1, 1.0 - q);
        }

        let v0 = variance(&f0, 0) + 1e-5;
        let v1 = variance(&f1, 0) + 1e-5;
        let mut variances = vec![[v0, v1]; s_cnt];

        let off_diag = 0.10 / (s_cnt - 1).max(1) as f64;
        let mut trans = vec![vec![off_diag; s_cnt]; s_cnt];
        for s in 0..s_cnt {
            trans[s][s] = 0.90;
        }

        let two_pi = 2.0 * std::f64::consts::PI;
        let mut gamma = vec![vec![1.0 / s_cnt as f64; s_cnt]; t_len];

        for _ in 0..12 {
            // Emission likelihoods
            let mut b_mat = vec![vec![0.0_f64; s_cnt]; t_len];
            for t in 0..t_len {
                let mut log_b = vec![0.0_f64; s_cnt];
                let mut max_lb = f64::NEG_INFINITY;
                for s in 0..s_cnt {
                    let d0 = f0[t] - means[s][0];
                    let d1 = f1[t] - means[s][1];
                    let lb = -0.5
                        * ((two_pi * variances[s][0]).ln()
                            + (d0 * d0) / variances[s][0]
                            + (two_pi * variances[s][1]).ln()
                            + (d1 * d1) / variances[s][1]);
                    log_b[s] = lb;
                    if lb > max_lb {
                        max_lb = lb;
                    }
                }
                for s in 0..s_cnt {
                    b_mat[t][s] = (log_b[s] - max_lb).exp() + 1e-12;
                }
            }

            // Forward pass (filtered probabilities — zero look-ahead)
            let mut alpha = vec![vec![0.0_f64; s_cnt]; t_len];
            let mut a0_sum = 0.0;
            for s in 0..s_cnt {
                alpha[0][s] = (1.0 / s_cnt as f64) * b_mat[0][s];
                a0_sum += alpha[0][s];
            }
            for s in 0..s_cnt {
                alpha[0][s] /= a0_sum;
            }

            for t in 1..t_len {
                let mut a_sum = 0.0;
                for s in 0..s_cnt {
                    let mut pred = 0.0;
                    for prev_s in 0..s_cnt {
                        pred += alpha[t - 1][prev_s] * trans[prev_s][s];
                    }
                    alpha[t][s] = pred * b_mat[t][s];
                    a_sum += alpha[t][s];
                }
                for s in 0..s_cnt {
                    alpha[t][s] /= a_sum;
                }
            }
            gamma = alpha;

            // M-step
            for s in 0..s_cnt {
                let denom: f64 = gamma.iter().map(|row| row[s]).sum::<f64>() + 1e-8;
                let mut m0 = 0.0;
                let mut m1 = 0.0;
                for t in 0..t_len {
                    m0 += gamma[t][s] * f0[t];
                    m1 += gamma[t][s] * f1[t];
                }
                means[s][0] = m0 / denom;
                means[s][1] = m1 / denom;

                let mut s0 = 0.0;
                let mut s1 = 0.0;
                for t in 0..t_len {
                    let d0 = f0[t] - means[s][0];
                    let d1 = f1[t] - means[s][1];
                    s0 += gamma[t][s] * d0 * d0;
                    s1 += gamma[t][s] * d1 * d1;
                }
                variances[s][0] = s0 / denom + 1e-5;
                variances[s][1] = s1 / denom + 1e-5;
            }
        }

        // Sort states by mean return descending (0=Bull, 1=Neutral, 2=Stress)
        let mean_rets: Vec<f64> = means.iter().map(|m| m[0]).collect();
        let order = argsort_desc(&mean_rets);
        let mut sorted_gamma = vec![vec![0.0_f64; s_cnt]; t_len];
        for t in 0..t_len {
            for (new_s, &old_s) in order.iter().enumerate() {
                sorted_gamma[t][new_s] = gamma[t][old_s];
            }
        }

        // Probability-weighted expected factor IR in each state
        let mut state_weights = vec![vec![0.0_f64; k]; s_cnt];
        for s in 0..s_cnt {
            let w_sum: f64 = sorted_gamma.iter().map(|row| row[s]).sum::<f64>() + 1e-8;
            let mut mu_s = vec![0.0_f64; k];
            for t in 0..t_len {
                let wt = sorted_gamma[t][s] / w_sum;
                let row = factor_returns_window.row(t);
                for j in 0..k {
                    mu_s[j] += wt * row[j];
                }
            }
            let mut var_s = vec![1e-5_f64; k];
            for t in 0..t_len {
                let wt = sorted_gamma[t][s] / w_sum;
                let row = factor_returns_window.row(t);
                for j in 0..k {
                    let d = row[j] - mu_s[j];
                    var_s[j] += wt * d * d;
                }
            }
            let mut ir_s = vec![0.0_f64; k];
            let mut ir_sum = 0.0;
            for j in 0..k {
                ir_s[j] = (mu_s[j] / var_s[j].sqrt()).max(0.02);
                ir_sum += ir_s[j];
            }
            for j in 0..k {
                state_weights[s][j] = ir_s[j] / ir_sum;
            }
        }

        // Next-period predicted state probability
        let last_g = &sorted_gamma[t_len - 1];
        let mut cur_prob = vec![0.0_f64; s_cnt];
        let mut cp_sum = 0.0;
        for s in 0..s_cnt {
            for prev_s in 0..s_cnt {
                cur_prob[s] += last_g[prev_s] * trans[prev_s][s];
            }
            cp_sum += cur_prob[s];
        }
        for p in &mut cur_prob {
            *p /= cp_sum;
        }

        let mut w_dyn = vec![0.0_f64; k];
        for s in 0..s_cnt {
            for j in 0..k {
                w_dyn[j] += cur_prob[s] * state_weights[s][j];
            }
        }
        let w_dyn = project_capped_simplex(&w_dyn, 0.03, 0.55, 1.0);
        (cur_prob, w_dyn)
    }
}
