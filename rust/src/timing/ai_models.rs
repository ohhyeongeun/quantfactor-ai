//! Pure-Rust AI & Machine Learning engines for factor selection, weighting, and dynamic rotation.

use std::collections::BTreeMap;

use crate::linalg::{mean, quantile, round_dp, solve_linear_matrix, std_dev, Matrix};
use crate::portfolio::optimizers::project_capped_simplex;

fn build_lagged_features(
    factor_returns: &Matrix,
    macro_matrix: Option<&Matrix>,
) -> (Matrix, Matrix) {
    let t_len = factor_returns.rows;
    let k = factor_returns.cols;
    let m_cols = macro_matrix.map(|m| m.cols).unwrap_or(0);
    let p = 3 * k + m_cols;
    let n_samples = t_len.saturating_sub(3);

    let mut x = Matrix::zeros(n_samples, p);
    let mut y = Matrix::zeros(n_samples, k);

    for (row_idx, t) in (3..t_len).enumerate() {
        // f_1m
        let f_1m = factor_returns.row(t - 1);
        for j in 0..k {
            x[(row_idx, j)] = f_1m[j];
        }
        // f_3m
        for j in 0..k {
            let s = factor_returns[(t - 3, j)]
                + factor_returns[(t - 2, j)]
                + factor_returns[(t - 1, j)];
            x[(row_idx, k + j)] = s / 3.0;
        }
        // f_vol over [max(0, t-6)..t]
        let v_start = t.saturating_sub(6);
        for j in 0..k {
            let col: Vec<f64> = (v_start..t).map(|r| factor_returns[(r, j)]).collect();
            x[(row_idx, 2 * k + j)] = std_dev(&col, 0);
        }
        // macro at t-1
        if let Some(m_mat) = macro_matrix {
            let m_row = m_mat.row(t - 1);
            for j in 0..m_cols {
                x[(row_idx, 3 * k + j)] = m_row[j];
            }
        }
        y.row_mut(row_idx).copy_from_slice(factor_returns.row(t));
    }
    (x, y)
}

fn latest_feature_vector(factor_returns: &Matrix, macro_matrix: Option<&Matrix>) -> Vec<f64> {
    let t_len = factor_returns.rows;
    let k = factor_returns.cols;
    let m_cols = macro_matrix.map(|m| m.cols).unwrap_or(0);
    let mut feat = Vec::with_capacity(3 * k + m_cols);

    feat.extend_from_slice(factor_returns.row(t_len - 1));
    let s3 = t_len.saturating_sub(3);
    for j in 0..k {
        let col: Vec<f64> = (s3..t_len).map(|r| factor_returns[(r, j)]).collect();
        feat.push(mean(&col));
    }
    let s6 = t_len.saturating_sub(6);
    for j in 0..k {
        let col: Vec<f64> = (s6..t_len).map(|r| factor_returns[(r, j)]).collect();
        feat.push(std_dev(&col, 0));
    }
    if let Some(m_mat) = macro_matrix {
        feat.extend_from_slice(m_mat.row(m_mat.rows - 1));
    }
    feat
}

/// Multi-output Ridge Regression for factor return prediction & weight optimization.
#[derive(Debug, Clone)]
pub struct RidgeFactorPredictor {
    pub l2_alpha: f64,
}

impl RidgeFactorPredictor {
    pub fn new(l2_alpha: f64) -> Self {
        Self { l2_alpha }
    }

    pub fn fit_predict_weights(
        &self,
        factor_returns_window: &Matrix,
        macro_window: Option<&Matrix>,
        max_weight: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let t_len = factor_returns_window.rows;
        let k = factor_returns_window.cols;
        if t_len < 10 {
            return (vec![0.0; k], vec![1.0 / k.max(1) as f64; k]);
        }

        let (x, y) = build_lagged_features(factor_returns_window, macro_window);
        let n = x.rows;
        let p = x.cols;

        let mut mean_x = vec![0.0; p];
        let mut std_x = vec![0.0; p];
        for j in 0..p {
            let col = x.col(j);
            mean_x[j] = mean(&col);
            std_x[j] = std_dev(&col, 0) + 1e-8;
        }
        let mut xn = Matrix::zeros(n, p);
        for i in 0..n {
            for j in 0..p {
                xn[(i, j)] = (x[(i, j)] - mean_x[j]) / std_x[j];
            }
        }

        let mut mean_y = vec![0.0; k];
        for j in 0..k {
            mean_y[j] = mean(&y.col(j));
        }
        let mut yc = Matrix::zeros(n, k);
        for i in 0..n {
            for j in 0..k {
                yc[(i, j)] = y[(i, j)] - mean_y[j];
            }
        }

        let xnt = xn.transpose();
        let mut a = xnt.matmul(&xn);
        for i in 0..p {
            a[(i, i)] += self.l2_alpha;
        }
        let b = xnt.matmul(&yc);
        let coef = solve_linear_matrix(&a, &b); // (p, k)

        let x_now = latest_feature_vector(factor_returns_window, macro_window);
        let x_now_n: Vec<f64> = (0..p).map(|j| (x_now[j] - mean_x[j]) / std_x[j]).collect();

        let mut pred = vec![0.0; k];
        for j in 0..k {
            let mut s = mean_y[j];
            for r in 0..p {
                s += x_now_n[r] * coef[(r, j)];
            }
            pred[j] = s;
        }

        let f_vols: Vec<f64> = (0..k)
            .map(|j| std_dev(&factor_returns_window.col(j), 0) + 1e-6)
            .collect();
        let scores: Vec<f64> = (0..k).map(|j| (pred[j] / f_vols[j]).clamp(-2.5, 2.5)).collect();
        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut w: Vec<f64> = scores.iter().map(|&s| (1.8 * (s - max_s)).exp()).collect();
        let ws: f64 = w.iter().sum();
        for wi in &mut w {
            *wi /= ws;
        }
        (pred, project_capped_simplex(&w, 0.03, max_weight, 1.0))
    }
}

/// Coordinate-Descent Lasso for sparse factor selection and feature importance.
#[derive(Debug, Clone)]
pub struct LassoFactorSelector {
    pub l1_alpha: f64,
    pub max_iter: usize,
}

impl Default for LassoFactorSelector {
    fn default() -> Self {
        Self {
            l1_alpha: 0.002,
            max_iter: 200,
        }
    }
}

impl LassoFactorSelector {
    pub fn new(l1_alpha: f64, max_iter: usize) -> Self {
        Self { l1_alpha, max_iter }
    }

    pub fn fit_importance(
        &self,
        factor_returns: &Matrix,
        target_returns: &[f64],
        factor_names: &[String],
    ) -> BTreeMap<String, f64> {
        let t_len = factor_returns.rows;
        let k = factor_returns.cols;
        if t_len < 6 {
            return factor_names
                .iter()
                .map(|n| (n.clone(), round_dp(1.0 / k.max(1) as f64, 4)))
                .collect();
        }

        let mut xn = Matrix::zeros(t_len, k);
        let mut col_norm_sq = vec![0.0; k];
        for j in 0..k {
            let col = factor_returns.col(j);
            let m = mean(&col);
            let sd = std_dev(&col, 0) + 1e-8;
            let mut sq = 0.0;
            for i in 0..t_len {
                let v = (col[i] - m) / sd;
                xn[(i, j)] = v;
                sq += v * v;
            }
            col_norm_sq[j] = sq / t_len as f64 + 1e-12;
        }

        let ym = mean(target_returns);
        let yc: Vec<f64> = target_returns.iter().map(|&v| v - ym).collect();
        let mut beta = vec![0.0; k];

        for _ in 0..self.max_iter {
            let beta_old = beta.clone();
            for j in 0..k {
                let mut rho = 0.0;
                for i in 0..t_len {
                    let mut pred_i = 0.0;
                    for c in 0..k {
                        if c != j {
                            pred_i += xn[(i, c)] * beta[c];
                        }
                    }
                    rho += xn[(i, j)] * (yc[i] - pred_i);
                }
                rho /= t_len as f64;
                beta[j] = if rho > self.l1_alpha {
                    (rho - self.l1_alpha) / col_norm_sq[j]
                } else if rho < -self.l1_alpha {
                    (rho + self.l1_alpha) / col_norm_sq[j]
                } else {
                    0.0
                };
            }
            let max_diff = beta
                .iter()
                .zip(beta_old.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            if max_diff < 1e-6 {
                break;
            }
        }

        let imp_raw: Vec<f64> = beta.iter().map(|b| b.abs()).collect();
        let s: f64 = imp_raw.iter().sum();
        let imp: Vec<f64> = if s < 1e-10 {
            vec![1.0 / k as f64; k]
        } else {
            imp_raw.iter().map(|&v| v / s).collect()
        };

        factor_names
            .iter()
            .zip(imp.iter())
            .map(|(n, &v)| (n.clone(), round_dp(v, 4)))
            .collect()
    }
}

#[derive(Debug, Default, Clone)]
struct DecisionStump {
    feature_idx: usize,
    threshold: f64,
    left_val: f64,
    right_val: f64,
}

impl DecisionStump {
    fn fit(x: &Matrix, y: &[f64]) -> Self {
        let n_samples = x.rows;
        let n_features = x.cols;
        let mut best = Self::default();
        let mut best_loss = f64::INFINITY;

        for j in 0..n_features {
            let col = x.col(j);
            let qs = [quantile(&col, 0.25), quantile(&col, 0.5), quantile(&col, 0.75)];
            for &thr in &qs {
                let mut l_sum = 0.0;
                let mut l_cnt = 0_usize;
                let mut r_sum = 0.0;
                let mut r_cnt = 0_usize;
                for i in 0..n_samples {
                    if col[i] <= thr {
                        l_sum += y[i];
                        l_cnt += 1;
                    } else {
                        r_sum += y[i];
                        r_cnt += 1;
                    }
                }
                if l_cnt < 2 || r_cnt < 2 {
                    continue;
                }
                let lv = l_sum / l_cnt as f64;
                let rv = r_sum / r_cnt as f64;
                let mut loss = 0.0;
                for i in 0..n_samples {
                    let diff = if col[i] <= thr { y[i] - lv } else { y[i] - rv };
                    loss += diff * diff;
                }
                if loss < best_loss {
                    best_loss = loss;
                    best.feature_idx = j;
                    best.threshold = thr;
                    best.left_val = lv;
                    best.right_val = rv;
                }
            }
        }
        best
    }

    #[inline]
    fn predict_row(&self, row: &[f64]) -> f64 {
        if row[self.feature_idx] <= self.threshold {
            self.left_val
        } else {
            self.right_val
        }
    }
}

/// Pure-Rust Gradient Boosted Decision Trees (GBDT) for nonlinear factor return prediction.
#[derive(Debug, Clone)]
pub struct GradientBoostedFactorModel {
    pub n_estimators: usize,
    pub learning_rate: f64,
}

impl GradientBoostedFactorModel {
    pub fn new(n_estimators: usize, learning_rate: f64) -> Self {
        Self {
            n_estimators,
            learning_rate,
        }
    }

    pub fn fit_predict_weights(
        &self,
        factor_returns_window: &Matrix,
        macro_window: Option<&Matrix>,
        max_weight: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let t_len = factor_returns_window.rows;
        let k = factor_returns_window.cols;
        if t_len < 12 {
            return (vec![0.0; k], vec![1.0 / k.max(1) as f64; k]);
        }

        let (x, y) = build_lagged_features(factor_returns_window, macro_window);
        let x_now = latest_feature_vector(factor_returns_window, macro_window);
        let n = y.rows;

        let mut preds = vec![0.0; k];
        for fk in 0..k {
            let yk = y.col(fk);
            let base = mean(&yk);
            let mut pred_train = vec![base; n];
            let mut pred_test = base;
            for _ in 0..self.n_estimators {
                let resid: Vec<f64> = (0..n).map(|i| yk[i] - pred_train[i]).collect();
                let stump = DecisionStump::fit(&x, &resid);
                for i in 0..n {
                    pred_train[i] += self.learning_rate * stump.predict_row(x.row(i));
                }
                pred_test += self.learning_rate * stump.predict_row(&x_now);
            }
            preds[fk] = pred_test;
        }

        let f_vols: Vec<f64> = (0..k)
            .map(|j| std_dev(&factor_returns_window.col(j), 0) + 1e-6)
            .collect();
        let z: Vec<f64> = (0..k).map(|j| (preds[j] / f_vols[j]).clamp(-2.5, 2.5)).collect();
        let max_z = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut w: Vec<f64> = z.iter().map(|&zi| (1.6 * (zi - max_z)).exp()).collect();
        let ws: f64 = w.iter().sum();
        for wi in &mut w {
            *wi /= ws;
        }
        (preds, project_capped_simplex(&w, 0.03, max_weight, 1.0))
    }
}

/// RL-inspired Multiplicative-Weights / Policy-Gradient IR Optimizer.
#[derive(Debug, Clone)]
pub struct AdaptiveBanditFactorRotator {
    pub lr: f64,
    pub risk_aversion: f64,
    pub cost_penalty: f64,
    pub logits: Vec<f64>,
    pub weights: Vec<f64>,
}

impl AdaptiveBanditFactorRotator {
    pub fn new(n_factors: usize, learning_rate: f64, risk_aversion: f64, cost_penalty: f64) -> Self {
        Self {
            lr: learning_rate,
            risk_aversion,
            cost_penalty,
            logits: vec![0.0; n_factors],
            weights: vec![1.0 / n_factors.max(1) as f64; n_factors],
        }
    }

    pub fn step(&mut self, realized_factor_returns: &[f64], factor_vols: &[f64]) -> Vec<f64> {
        let k = self.logits.len();
        let rewards: Vec<f64> = (0..k)
            .map(|i| realized_factor_returns[i] - self.risk_aversion * factor_vols[i] * factor_vols[i])
            .collect();
        let r_mean = mean(&rewards);
        for i in 0..k {
            self.logits[i] = 0.90 * self.logits[i] + self.lr * (rewards[i] - r_mean);
        }
        let max_l = self.logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut w: Vec<f64> = self.logits.iter().map(|&l| (l - max_l).exp()).collect();
        let ws: f64 = w.iter().sum();
        for wi in &mut w {
            *wi /= ws;
        }
        let new_w: Vec<f64> = (0..k)
            .map(|i| 0.65 * self.weights[i] + 0.35 * w[i])
            .collect();
        self.weights = project_capped_simplex(&new_w, 0.03, 0.55, 1.0);
        self.weights.clone()
    }
}

/// Time-Series Momentum Adaptive Factor Timing.
pub fn ts_momentum_factor_weights(
    factor_returns_window: &Matrix,
    lookback_short: usize,
    lookback_long: usize,
    max_weight: f64,
) -> Vec<f64> {
    let t_len = factor_returns_window.rows;
    let k = factor_returns_window.cols;
    if t_len < 4 {
        return vec![1.0 / k.max(1) as f64; k];
    }
    let s_start = t_len.saturating_sub(lookback_short.min(t_len));
    let l_start = t_len.saturating_sub(lookback_long.min(t_len));

    let mut signal = vec![0.0; k];
    for j in 0..k {
        let s_col: Vec<f64> = (s_start..t_len).map(|r| factor_returns_window[(r, j)]).collect();
        let l_col: Vec<f64> = (l_start..t_len).map(|r| factor_returns_window[(r, j)]).collect();
        let s_ret = mean(&s_col);
        let l_ret = mean(&l_col);
        let vol = std_dev(&l_col, 0) + 1e-6;
        signal[j] = ((0.45 * s_ret + 0.55 * l_ret) / vol).clamp(-2.5, 2.5);
    }

    let max_s = signal.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut w: Vec<f64> = signal.iter().map(|&s| (1.4 * (s - max_s)).exp()).collect();
    let ws: f64 = w.iter().sum();
    for wi in &mut w {
        *wi /= ws;
    }
    project_capped_simplex(&w, 0.03, max_weight, 1.0)
}

/// Partial Timing Approach: blend strategic core + bounded tactical tilt.
pub fn apply_partial_timing(
    static_weights: &[f64],
    tactical_weights: &[f64],
    tilt_strength: f64,
    max_weight: f64,
) -> Vec<f64> {
    let lam = tilt_strength.clamp(0.0, 1.0);
    let w: Vec<f64> = static_weights
        .iter()
        .zip(tactical_weights.iter())
        .map(|(&s, &t)| (1.0 - lam) * s + lam * t)
        .collect();
    project_capped_simplex(&w, 0.02, max_weight, 1.0)
}
