//! Factor Risk Model (Sigma = B * Sigma_F * B^T + D), TE Targeting, and Crash Protection.

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::linalg::{dot, lstsq_matrix, mean, round_dp, std_dev, variance, Matrix};
use crate::portfolio::optimizers::{ewma_covariance, ledoit_wolf_covariance};

/// Decomposes portfolio variance into systematic factor risk and idiosyncratic stock risk.
#[derive(Debug, Clone)]
pub struct FactorRiskModel {
    pub use_ewma: bool,
    pub ewma_decay: f64,
}

impl FactorRiskModel {
    pub fn new(use_ewma: bool, ewma_decay: f64) -> Self {
        Self {
            use_ewma,
            ewma_decay,
        }
    }

    pub fn estimate_and_decompose(
        &self,
        portfolio_weights: &[f64],
        benchmark_weights: &[f64],
        exposures_t: &Matrix,           // (N, K)
        factor_returns_window: &Matrix, // (W, K)
        asset_returns_window: &Matrix,  // (W, N)
        factor_names: &[String],
    ) -> (Value, BTreeMap<String, f64>) {
        let n = portfolio_weights.len();
        let w_len = asset_returns_window.rows;
        let k = factor_returns_window.cols;

        let active_w: Vec<f64> = (0..n)
            .map(|i| portfolio_weights[i] - benchmark_weights[i])
            .collect();

        let sigma_f = if self.use_ewma {
            ewma_covariance(factor_returns_window, self.ewma_decay)
        } else {
            ledoit_wolf_covariance(factor_returns_window)
        };

        // Estimate idiosyncratic variance per asset via regression residuals
        let mut idio_var = vec![1e-6_f64; n];
        if w_len > k + 2 {
            let mut x = Matrix::zeros(w_len, k + 1);
            for t in 0..w_len {
                x[(t, 0)] = 1.0;
                for j in 0..k {
                    x[(t, j + 1)] = factor_returns_window[(t, j)];
                }
            }
            let coef = lstsq_matrix(&x, asset_returns_window); // (k+1, N)
            let pred = x.matmul(&coef);
            for j in 0..n {
                let resid: Vec<f64> = (0..w_len)
                    .map(|t| asset_returns_window[(t, j)] - pred[(t, j)])
                    .collect();
                idio_var[j] = variance(&resid, 1).max(1e-6);
            }
        } else {
            for j in 0..n {
                idio_var[j] = (variance(&asset_returns_window.col(j), 0) * 0.5).max(1e-6);
            }
        }

        // port_exp = w @ B  (K,)
        let mut port_exp = vec![0.0; k];
        let mut act_exp = vec![0.0; k];
        for i in 0..n {
            let b_row = exposures_t.row(i);
            for j in 0..k {
                port_exp[j] += portfolio_weights[i] * b_row[j];
                act_exp[j] += active_w[i] * b_row[j];
            }
        }

        let sigma_f_beta = sigma_f.matvec(&port_exp);
        let sys_var_m = dot(&port_exp, &sigma_f_beta);
        let idio_var_m: f64 = (0..n)
            .map(|i| portfolio_weights[i] * portfolio_weights[i] * idio_var[i])
            .sum();
        let total_var_m = (sys_var_m + idio_var_m).max(1e-12);

        let sigma_f_act = sigma_f.matvec(&act_exp);
        let act_sys_var_m = dot(&act_exp, &sigma_f_act);
        let act_idio_var_m: f64 = (0..n)
            .map(|i| active_w[i] * active_w[i] * idio_var[i])
            .sum();
        let act_total_var_m = (act_sys_var_m + act_idio_var_m).max(1e-12);

        let mut factor_rc = BTreeMap::new();
        let mut active_factor_exposures = BTreeMap::new();
        let mut portfolio_factor_exposures = BTreeMap::new();
        for (i, name) in factor_names.iter().enumerate() {
            let rc = (port_exp[i] * sigma_f_beta[i]) / sys_var_m.max(1e-12);
            factor_rc.insert(name.clone(), round_dp(rc, 4));
            active_factor_exposures.insert(name.clone(), round_dp(act_exp[i], 4));
            portfolio_factor_exposures.insert(name.clone(), round_dp(port_exp[i], 4));
        }

        let cov_ann: Vec<Vec<f64>> = (0..k)
            .map(|r| (0..k).map(|c| sigma_f[(r, c)] * 12.0).collect())
            .collect();

        let val = json!({
            "total_ann_vol": round_dp((total_var_m * 12.0).sqrt(), 4),
            "systematic_ann_vol": round_dp((sys_var_m.max(0.0) * 12.0).sqrt(), 4),
            "idiosyncratic_ann_vol": round_dp((idio_var_m.max(0.0) * 12.0).sqrt(), 4),
            "systematic_risk_share": round_dp(sys_var_m / total_var_m, 4),
            "idiosyncratic_risk_share": round_dp(idio_var_m / total_var_m, 4),
            "predicted_tracking_error": round_dp((act_total_var_m * 12.0).sqrt(), 4),
            "active_factor_exposures": active_factor_exposures,
            "portfolio_factor_exposures": portfolio_factor_exposures,
            "factor_risk_contributions": factor_rc,
            "factor_covariance_ann": cov_ann,
        });

        (val, portfolio_factor_exposures)
    }
}

/// Dynamic Factor Crash Protection & Tracking-Error Targeting.
#[derive(Debug, Clone)]
pub struct FactorCrashGuard {
    pub vol_spike_ratio: f64,
    pub dd_trigger: f64,
    pub target_te: Option<f64>,
    pub min_active_scale: f64,
}

impl FactorCrashGuard {
    pub fn new(
        vol_spike_ratio: f64,
        dd_trigger: f64,
        target_te: Option<f64>,
        min_active_scale: f64,
    ) -> Self {
        Self {
            vol_spike_ratio,
            dd_trigger,
            target_te,
            min_active_scale,
        }
    }

    pub fn adjust_weights(
        &self,
        target_weights: &[f64],
        benchmark_weights: &[f64],
        portfolio_returns_so_far: &[f64],
        factor_returns_window: &Matrix,
        asset_returns_window: &Matrix,
    ) -> (Vec<f64>, f64) {
        let mut scale = 1.0_f64;

        // 1. Volatility spike detection across active factor sleeves
        if factor_returns_window.rows >= 12 {
            let k = factor_returns_window.cols;
            let w_len = factor_returns_window.rows;
            let short_vols: Vec<f64> = (0..k)
                .map(|j| {
                    let col: Vec<f64> = (w_len - 3..w_len)
                        .map(|t| factor_returns_window[(t, j)])
                        .collect();
                    std_dev(&col, 0)
                })
                .collect();
            let long_vols: Vec<f64> = (0..k)
                .map(|j| std_dev(&factor_returns_window.col(j), 0))
                .collect();
            let short_vol = mean(&short_vols);
            let long_vol = mean(&long_vols) + 1e-8;
            let ratio = short_vol / long_vol;
            if ratio > self.vol_spike_ratio {
                scale = scale.min((self.vol_spike_ratio / ratio).max(self.min_active_scale));
            }
        }

        // 2. Trailing portfolio drawdown circuit breaker
        if portfolio_returns_so_far.len() >= 4 {
            let mut wealth = 1.0;
            let mut peak = 1.0_f64;
            for &r in portfolio_returns_so_far {
                wealth *= 1.0 + r;
                if wealth > peak {
                    peak = wealth;
                }
            }
            let cur_dd = wealth / peak - 1.0;
            if cur_dd < self.dd_trigger {
                let dd_scale =
                    (1.0 + (cur_dd - self.dd_trigger) * 3.0).clamp(self.min_active_scale, 1.0);
                scale = scale.min(dd_scale);
            }
        }

        // 3. Ex-ante Tracking Error targeting
        if let Some(target_te) = self.target_te {
            if asset_returns_window.rows >= 8 {
                let n = target_weights.len();
                let act_w: Vec<f64> = (0..n)
                    .map(|i| target_weights[i] - benchmark_weights[i])
                    .collect();
                let act_rets = asset_returns_window.matvec(&act_w);
                let est_te = std_dev(&act_rets, 1) * 12.0_f64.sqrt();
                if est_te > target_te && est_te > 1e-8 {
                    scale = scale.min((target_te / est_te).max(self.min_active_scale));
                }
            }
        }

        scale = scale.clamp(self.min_active_scale, 1.0);
        if scale >= 0.999 {
            return (target_weights.to_vec(), 1.0);
        }

        let mut adjusted: Vec<f64> = target_weights
            .iter()
            .zip(benchmark_weights.iter())
            .map(|(&tw, &bw)| (bw + scale * (tw - bw)).max(0.0))
            .collect();
        let s: f64 = adjusted.iter().sum();
        if s > 1e-12 {
            for wi in &mut adjusted {
                *wi /= s;
            }
        }
        (adjusted, round_dp(scale, 4))
    }
}
