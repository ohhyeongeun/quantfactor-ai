//! Exact Rust port of `quantfactor/portfolio/optimizers.py`.

use crate::linalg::{dot, l1_norm_diff, l2_norm, Matrix};

pub fn ledoit_wolf_covariance(returns: &Matrix) -> Matrix {
    let t = returns.rows;
    let n = returns.cols;
    if t < 3 || n == 0 {
        return Matrix::eye(n.max(1)).floor_eigenvalues(0.01);
    }

    let means = returns.col_means();
    let mut xc = Matrix::zeros(t, n);
    for r in 0..t {
        for c in 0..n {
            xc.set(r, c, returns.get(r, c) - means[c]);
        }
    }

    let denom = (t - 1).max(1) as f64;
    let mut s = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mut sum = 0.0;
            for r in 0..t {
                sum += xc.get(r, i) * xc.get(r, j);
            }
            let val = sum / denom;
            s.set(i, j, val);
            s.set(j, i, val);
        }
    }

    let var = s.diag();
    let std: Vec<f64> = var.iter().map(|&v| v.max(1e-12).sqrt()).collect();

    let mut corr_off_sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i != j {
                let outer = (std[i] * std[j]).max(1e-12);
                corr_off_sum += s.get(i, j) / outer;
            }
        }
    }
    let r_bar = if n > 1 {
        corr_off_sum / (n * (n - 1)) as f64
    } else {
        0.0
    };

    let mut f = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                f.set(i, j, var[i]);
            } else {
                f.set(i, j, r_bar * std[i] * std[j]);
            }
        }
    }

    let mut gamma = 0.0;
    for i in 0..n {
        for j in 0..n {
            let d = s.get(i, j) - f.get(i, j);
            gamma += d * d;
        }
    }
    if gamma < 1e-14 {
        return s.add_diag(1e-8);
    }

    let mut pi_sum = 0.0;
    for r in 0..t {
        for i in 0..n {
            let xi = xc.get(r, i);
            for j in 0..n {
                let d = xi * xc.get(r, j) - s.get(i, j);
                pi_sum += d * d;
            }
        }
    }
    pi_sum /= t as f64;
    let delta = ((pi_sum / t as f64) / gamma).clamp(0.05, 0.85);

    let mut shrunk = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            shrunk.set(i, j, delta * f.get(i, j) + (1.0 - delta) * s.get(i, j));
        }
    }
    shrunk.floor_eigenvalues(1e-8)
}

pub fn ewma_covariance(returns: &Matrix, decay: f64) -> Matrix {
    let t = returns.rows;
    let n = returns.cols;
    if t < 3 {
        let mut out = Matrix::zeros(n, n);
        for i in 0..n {
            out.set(i, i, 0.01);
        }
        return out;
    }

    let mut weights: Vec<f64> = (0..t).map(|i| decay.powi((t - 1 - i) as i32)).collect();
    let wsum: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= wsum;
    }

    let mut means = vec![0.0; n];
    for r in 0..t {
        for c in 0..n {
            means[c] += returns.get(r, c) * weights[r];
        }
    }

    let mut cov = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mut sum = 0.0;
            for r in 0..t {
                sum += weights[r] * (returns.get(r, i) - means[i]) * (returns.get(r, j) - means[j]);
            }
            cov.set(i, j, sum);
            cov.set(j, i, sum);
        }
    }
    cov.floor_eigenvalues(1e-8)
}

pub fn project_capped_simplex(v: &[f64], lower: f64, upper: f64, total: f64) -> Vec<f64> {
    let n = v.len();
    if n == 0 {
        return Vec::new();
    }
    let eff_upper = upper.max(total / n as f64 + 1e-9);
    let eff_lower = lower.min(total / n as f64 - 1e-9);

    let vmin = v.iter().copied().fold(f64::INFINITY, f64::min);
    let vmax = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lo = vmin - eff_upper;
    let mut hi = vmax - eff_lower;

    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let w: Vec<f64> = v.iter().map(|&x| (x - mid).clamp(eff_lower, eff_upper)).collect();
        let s: f64 = w.iter().sum();
        if (s - total).abs() < 1e-11 {
            return w;
        }
        if s > total {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mid = 0.5 * (lo + hi);
    let mut w: Vec<f64> = v.iter().map(|&x| (x - mid).clamp(eff_lower, eff_upper)).collect();
    let s: f64 = w.iter().sum();
    if s > 1e-12 {
        for x in &mut w {
            *x = (*x / s) * total;
        }
        w
    } else {
        vec![total / n as f64; n]
    }
}

pub fn risk_contributions(weights: &[f64], cov: &Matrix) -> Vec<f64> {
    let sigma_w = cov.mul_vec(weights);
    let port_var = dot(weights, &sigma_w);
    if port_var < 1e-14 {
        return vec![1.0 / weights.len() as f64; weights.len()];
    }
    weights
        .iter()
        .zip(sigma_w.iter())
        .map(|(&w, &sw)| (w * sw) / port_var)
        .collect()
}

pub fn equal_weights(n: usize) -> Vec<f64> {
    vec![1.0 / n.max(1) as f64; n]
}

pub fn inverse_volatility_weights(cov: &Matrix, max_weight: f64) -> Vec<f64> {
    let inv: Vec<f64> = cov
        .diag()
        .into_iter()
        .map(|v| 1.0 / v.max(1e-10).sqrt())
        .collect();
    let sum: f64 = inv.iter().sum();
    let w: Vec<f64> = inv.into_iter().map(|x| x / sum).collect();
    project_capped_simplex(&w, 0.0, max_weight, 1.0)
}

pub fn ir_weights(
    expected_returns: &[f64],
    cov: &Matrix,
    max_weight: f64,
    min_weight: f64,
) -> Vec<f64> {
    let diag = cov.diag();
    let pos: Vec<f64> = expected_returns
        .iter()
        .zip(diag.iter())
        .map(|(&mu, &v)| (mu / v.max(1e-10).sqrt()).max(0.0))
        .collect();
    let sum: f64 = pos.iter().sum();
    let w = if sum < 1e-10 {
        equal_weights(expected_returns.len())
    } else {
        pos.into_iter().map(|x| x / sum).collect()
    };
    project_capped_simplex(&w, min_weight, max_weight, 1.0)
}

pub fn correlation_aware_weights(
    expected_returns: &[f64],
    cov: &Matrix,
    corr_penalty: f64,
    max_weight: f64,
) -> Vec<f64> {
    let n = expected_returns.len();
    let vols: Vec<f64> = cov.diag().into_iter().map(|v| v.max(1e-10).sqrt()).collect();
    let denom_n = (n - 1).max(1) as f64;
    let mut raw = vec![0.0; n];
    for i in 0..n {
        let mut corr_sum = 0.0;
        for j in 0..n {
            if i != j {
                let c = cov.get(i, j) / (vols[i] * vols[j]).max(1e-12);
                corr_sum += c.max(0.0);
            }
        }
        let avg_corr = corr_sum / denom_n;
        let ir = (expected_returns[i] / vols[i]).max(0.05);
        raw[i] = ir / (1.0 + corr_penalty * avg_corr);
    }
    let sum: f64 = raw.iter().sum();
    let w: Vec<f64> = raw.into_iter().map(|x| x / sum).collect();
    project_capped_simplex(&w, 0.0, max_weight, 1.0)
}

pub fn risk_parity_weights(
    cov: &Matrix,
    budget: Option<&[f64]>,
    max_weight: f64,
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    let n = cov.rows;
    if n == 1 {
        return vec![1.0];
    }
    let b: Vec<f64> = match budget {
        Some(raw) => {
            let s: f64 = raw.iter().sum();
            raw.iter().map(|&x| x / s).collect()
        }
        None => vec![1.0 / n as f64; n],
    };

    let s = cov.add_diag(1e-9);
    let mut y: Vec<f64> = (0..n).map(|i| 1.0 / s.get(i, i).max(1e-10).sqrt()).collect();

    for _ in 0..max_iter {
        let y_prev = y.clone();
        for i in 0..n {
            let a = s.get(i, i);
            let mut row_dot = 0.0;
            for j in 0..n {
                row_dot += s.get(i, j) * y[j];
            }
            let c = row_dot - a * y[i];
            let disc = (c * c + 4.0 * a * b[i]).max(1e-16);
            y[i] = (-c + disc.sqrt()) / (2.0 * a);
        }
        let max_diff = y
            .iter()
            .zip(y_prev.iter())
            .map(|(&a, &p)| (a - p).abs())
            .fold(0.0_f64, f64::max);
        let max_y = y.iter().copied().fold(0.0_f64, f64::max);
        if max_diff < tol * (1.0 + max_y) {
            break;
        }
    }

    let sum: f64 = y.iter().sum();
    let mut w: Vec<f64> = y.into_iter().map(|x| x / sum).collect();
    if max_weight < 1.0 - 1e-9 {
        w = project_capped_simplex(&w, 0.0, max_weight, 1.0);
    }
    w
}

pub fn minimum_variance_weights(cov: &Matrix, max_weight: f64, max_iter: usize) -> Vec<f64> {
    let n = cov.rows;
    if n == 1 {
        return vec![1.0];
    }
    let s = cov.add_diag(1e-8);
    let (eigvals, _) = s.sym_eigh();
    let eig_max = eigvals.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let step = 1.0 / (2.0 * eig_max).max(1e-8);

    let mut w = inverse_volatility_weights(&s, max_weight);
    let mut z = w.clone();
    let mut t_k = 1.0_f64;

    for _ in 0..max_iter {
        let sz = s.mul_vec(&z);
        let cand: Vec<f64> = z
            .iter()
            .zip(sz.iter())
            .map(|(&zi, &szi)| zi - step * 2.0 * szi)
            .collect();
        let w_next = project_capped_simplex(&cand, 0.0, max_weight, 1.0);
        if l1_norm_diff(&w_next, &w) < 1e-9 {
            w = w_next;
            break;
        }
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_k * t_k).sqrt());
        let beta = (t_k - 1.0) / t_next;
        for i in 0..n {
            z[i] = w_next[i] + beta * (w_next[i] - w[i]);
        }
        w = w_next;
        t_k = t_next;
    }
    w
}

pub fn max_sharpe_weights(
    expected_returns: &[f64],
    cov: &Matrix,
    risk_free_monthly: f64,
    max_weight: f64,
    max_iter: usize,
) -> Vec<f64> {
    let n = expected_returns.len();
    if n == 1 {
        return vec![1.0];
    }
    let s = cov.add_diag(1e-8);
    let mu_raw: Vec<f64> = expected_returns.iter().map(|&r| r - risk_free_monthly).collect();
    let mu_mean: f64 = mu_raw.iter().sum::<f64>() / n as f64;
    let mu: Vec<f64> = mu_raw.iter().map(|&r| 0.70 * r + 0.30 * mu_mean).collect();
    let mu_max = mu.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if mu_max <= 1e-8 {
        return minimum_variance_weights(&s, max_weight, 400);
    }

    let init: Vec<f64> = mu.iter().map(|&m| m.max(0.01)).collect();
    let mut w = project_capped_simplex(&init, 0.0, max_weight, 1.0);
    let mut best_w = w.clone();
    let mut best_sr = -1e9_f64;
    let lr = 0.08_f64;

    for it in 0..max_iter {
        let port_ret = dot(&w, &mu);
        let sigma_w = s.mul_vec(&w);
        let port_var = dot(&w, &sigma_w).max(1e-12);
        let port_vol = port_var.sqrt();
        let sr = port_ret / port_vol;
        if sr > best_sr {
            best_sr = sr;
            best_w = w.clone();
        }
        let grad: Vec<f64> = (0..n)
            .map(|i| (mu[i] * port_vol - port_ret * (sigma_w[i] / port_vol)) / port_var)
            .collect();
        let gnorm = l2_norm(&grad) + 1e-12;
        let step = lr / (1.0 + 0.01 * it as f64);
        let cand: Vec<f64> = (0..n).map(|i| w[i] + step * (grad[i] / gnorm)).collect();
        let w_next = project_capped_simplex(&cand, 0.0, max_weight, 1.0);
        if l1_norm_diff(&w_next, &w) < 1e-7 {
            break;
        }
        w = w_next;
    }
    best_w
}

pub fn hybrid_weights(
    expected_returns: &[f64],
    cov: &Matrix,
    alpha: f64,
    max_weight: f64,
) -> Vec<f64> {
    let w_factor = ir_weights(expected_returns, cov, max_weight, 0.02);
    let w_risk = risk_parity_weights(cov, None, max_weight, 300, 1e-9);
    let combined: Vec<f64> = w_factor
        .iter()
        .zip(w_risk.iter())
        .map(|(&wf, &wr)| alpha * wf + (1.0 - alpha) * wr)
        .collect();
    project_capped_simplex(&combined, 0.0, max_weight, 1.0)
}

pub fn optimize_factor_weights(
    method: &str,
    window: &Matrix,
    risk_free_annual: f64,
    hybrid_alpha: f64,
    max_factor_weight: f64,
    use_ewma: bool,
) -> Result<Vec<f64>, String> {
    let k = window.cols;
    if k == 1 {
        return Ok(vec![1.0]);
    }
    if window.rows < 4 {
        return Ok(equal_weights(k));
    }
    let cov = if use_ewma {
        ewma_covariance(window, 0.94)
    } else {
        ledoit_wolf_covariance(window)
    };
    let mu = window.col_means();
    let rf_m = risk_free_annual / 12.0;

    match method {
        "equal" => Ok(equal_weights(k)),
        "inverse_vol" => Ok(inverse_volatility_weights(&cov, max_factor_weight)),
        "ir_weighted" => Ok(ir_weights(&mu, &cov, max_factor_weight, 0.02)),
        "correlation_aware" => Ok(correlation_aware_weights(&mu, &cov, 0.5, max_factor_weight)),
        "risk_parity" => Ok(risk_parity_weights(&cov, None, max_factor_weight, 300, 1e-9)),
        "min_variance" => Ok(minimum_variance_weights(&cov, max_factor_weight, 400)),
        "max_sharpe" => Ok(max_sharpe_weights(&mu, &cov, rf_m, max_factor_weight, 500)),
        "hybrid" => Ok(hybrid_weights(&mu, &cov, hybrid_alpha, max_factor_weight)),
        other => Err(format!("Unknown factor weighting method: {}", other)),
    }
}
