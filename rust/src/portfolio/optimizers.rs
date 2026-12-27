//! Factor & portfolio covariance estimators and optimization engines.

use crate::linalg::{dot, eigh_symmetric, reconstruct_symmetric, Matrix};

/// Ledoit-Wolf constant-correlation shrinkage covariance estimator.
pub fn ledoit_wolf_covariance(returns: &Matrix) -> Matrix {
    let t_len = returns.rows;
    let n = returns.cols;
    if t_len < 3 || n == 0 {
        let mut eye = Matrix::eye(n.max(1));
        for i in 0..eye.rows {
            eye[(i, i)] = 0.01;
        }
        return eye;
    }

    // Center columns
    let mut means = vec![0.0; n];
    for t in 0..t_len {
        let r = returns.row(t);
        for j in 0..n {
            means[j] += r[j];
        }
    }
    for m in &mut means {
        *m /= t_len as f64;
    }

    let mut xc = Matrix::zeros(t_len, n);
    for t in 0..t_len {
        for j in 0..n {
            xc[(t, j)] = returns[(t, j)] - means[j];
        }
    }

    let denom = (t_len - 1).max(1) as f64;
    let mut s = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for t in 0..t_len {
                sum += xc[(t, i)] * xc[(t, j)];
            }
            let val = sum / denom;
            s[(i, j)] = val;
            s[(j, i)] = val;
        }
    }

    // Constant-correlation target matrix F
    let var = s.diag();
    let std: Vec<f64> = var.iter().map(|&v| v.max(1e-12).sqrt()).collect();
    let mut corr_sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i != j {
                corr_sum += s[(i, j)] / (std[i] * std[j]).max(1e-12);
            }
        }
    }
    let r_bar = if n > 1 {
        corr_sum / (n * (n - 1)) as f64
    } else {
        0.0
    };

    let mut f_mat = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            f_mat[(i, j)] = if i == j {
                var[i]
            } else {
                r_bar * std[i] * std[j]
            };
        }
    }

    let mut gamma = 0.0;
    for i in 0..n {
        for j in 0..n {
            let d = s[(i, j)] - f_mat[(i, j)];
            gamma += d * d;
        }
    }
    if gamma < 1e-14 {
        for i in 0..n {
            s[(i, i)] += 1e-8;
        }
        return s;
    }

    let mut pi_sum = 0.0;
    for t in 0..t_len {
        let row = xc.row(t);
        for i in 0..n {
            for j in 0..n {
                let d = row[i] * row[j] - s[(i, j)];
                pi_sum += d * d;
            }
        }
    }
    pi_sum /= t_len as f64;
    let delta = ((pi_sum / t_len as f64) / gamma).clamp(0.05, 0.85);

    let mut shrunk = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            shrunk[(i, j)] = delta * f_mat[(i, j)] + (1.0 - delta) * s[(i, j)];
        }
    }

    let (mut eigvals, eigvecs) = eigh_symmetric(&shrunk);
    for v in &mut eigvals {
        *v = v.max(1e-8);
    }
    reconstruct_symmetric(&eigvals, &eigvecs)
}

/// Exponentially Weighted Moving Average (EWMA) covariance matrix.
pub fn ewma_covariance(returns: &Matrix, decay: f64) -> Matrix {
    let t_len = returns.rows;
    let n = returns.cols;
    if t_len < 3 || n == 0 {
        let mut eye = Matrix::eye(n.max(1));
        for i in 0..eye.rows {
            eye[(i, i)] = 0.01;
        }
        return eye;
    }

    let mut weights = vec![0.0; t_len];
    let mut w_sum = 0.0;
    for t in 0..t_len {
        let w = decay.powi((t_len - 1 - t) as i32);
        weights[t] = w;
        w_sum += w;
    }
    for w in &mut weights {
        *w /= w_sum;
    }

    let mut means = vec![0.0; n];
    for t in 0..t_len {
        let w = weights[t];
        let r = returns.row(t);
        for j in 0..n {
            means[j] += w * r[j];
        }
    }

    let mut cov = Matrix::zeros(n, n);
    for t in 0..t_len {
        let w = weights[t];
        let r = returns.row(t);
        for i in 0..n {
            let di = r[i] - means[i];
            for j in 0..=i {
                let dj = r[j] - means[j];
                cov[(i, j)] += w * di * dj;
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            cov[(j, i)] = cov[(i, j)];
        }
    }

    let (mut eigvals, eigvecs) = eigh_symmetric(&cov);
    for v in &mut eigvals {
        *v = v.max(1e-8);
    }
    reconstruct_symmetric(&eigvals, &eigvecs)
}

/// Project vector `v` onto `{w : sum(w) = total, lower <= w_i <= upper}` via bisection.
pub fn project_capped_simplex(v: &[f64], lower: f64, upper: f64, total: f64) -> Vec<f64> {
    let n = v.len();
    if n == 0 {
        return vec![];
    }
    let eff_upper = upper.max(total / n as f64 + 1e-9);
    let eff_lower = lower.min(total / n as f64 - 1e-9);

    let vmin = v.iter().copied().fold(f64::INFINITY, f64::min);
    let vmax = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lo = vmin - eff_upper;
    let mut hi = vmax - eff_lower;

    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let mut s = 0.0;
        for &vi in v {
            s += (vi - mid).clamp(eff_lower, eff_upper);
        }
        if (s - total).abs() < 1e-11 {
            return v.iter().map(|&vi| (vi - mid).clamp(eff_lower, eff_upper)).collect();
        }
        if s > total {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let mid = 0.5 * (lo + hi);
    let mut w: Vec<f64> = v.iter().map(|&vi| (vi - mid).clamp(eff_lower, eff_upper)).collect();
    let s: f64 = w.iter().sum();
    if s > 1e-12 {
        for wi in &mut w {
            *wi = *wi / s * total;
        }
        w
    } else {
        vec![total / n as f64; n]
    }
}

/// Compute fractional risk contribution `RC_i = w_i * (Sigma w)_i / (w^T Sigma w)`.
pub fn risk_contributions(weights: &[f64], cov: &Matrix) -> Vec<f64> {
    let sigma_w = cov.matvec(weights);
    let port_var = dot(weights, &sigma_w);
    if port_var < 1e-14 {
        return vec![1.0 / weights.len().max(1) as f64; weights.len()];
    }
    weights
        .iter()
        .zip(sigma_w.iter())
        .map(|(&w, &sw)| (w * sw) / port_var)
        .collect()
}

/// 1/N Equal-Weight allocation.
pub fn equal_weights(n: usize) -> Vec<f64> {
    vec![1.0 / n.max(1) as f64; n]
}

/// Volatility-Weighted (Inverse Volatility) allocation.
pub fn inverse_volatility_weights(cov: &Matrix, max_weight: f64) -> Vec<f64> {
    let vols: Vec<f64> = cov.diag().iter().map(|&v| v.max(1e-10).sqrt()).collect();
    let inv: Vec<f64> = vols.iter().map(|&v| 1.0 / v).collect();
    let s: f64 = inv.iter().sum();
    let w: Vec<f64> = inv.iter().map(|&x| x / s).collect();
    project_capped_simplex(&w, 0.0, max_weight, 1.0)
}

/// Information-Ratio-based factor weights with non-negative floor.
pub fn ir_weights(
    expected_returns: &[f64],
    cov: &Matrix,
    max_weight: f64,
    min_weight: f64,
) -> Vec<f64> {
    let vols: Vec<f64> = cov.diag().iter().map(|&v| v.max(1e-10).sqrt()).collect();
    let pos: Vec<f64> = expected_returns
        .iter()
        .zip(vols.iter())
        .map(|(&r, &v)| (r / v).max(0.0))
        .collect();
    let s: f64 = pos.iter().sum();
    let w = if s < 1e-10 {
        equal_weights(expected_returns.len())
    } else {
        pos.iter().map(|&x| x / s).collect()
    };
    project_capped_simplex(&w, min_weight, max_weight, 1.0)
}

/// Correlation-Aware factor selection & weighting.
pub fn correlation_aware_weights(
    expected_returns: &[f64],
    cov: &Matrix,
    corr_penalty: f64,
    max_weight: f64,
) -> Vec<f64> {
    let n = expected_returns.len();
    let vols: Vec<f64> = cov.diag().iter().map(|&v| v.max(1e-10).sqrt()).collect();
    let mut avg_corr = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            if i != j {
                let c = cov[(i, j)] / (vols[i] * vols[j]).max(1e-12);
                s += c.max(0.0);
            }
        }
        avg_corr[i] = s / (n.saturating_sub(1)).max(1) as f64;
    }
    let raw: Vec<f64> = (0..n)
        .map(|i| (expected_returns[i] / vols[i]).max(0.05) / (1.0 + corr_penalty * avg_corr[i]))
        .collect();
    let s: f64 = raw.iter().sum();
    let w: Vec<f64> = raw.iter().map(|&x| x / s).collect();
    project_capped_simplex(&w, 0.0, max_weight, 1.0)
}

/// Equal Risk Contribution (Full Risk Parity) via Spinu Cyclical Coordinate Descent.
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
    let mut b: Vec<f64> = match budget {
        Some(bg) => bg.to_vec(),
        None => vec![1.0 / n as f64; n],
    };
    let b_sum: f64 = b.iter().sum();
    for bi in &mut b {
        *bi /= b_sum;
    }

    let mut s = cov.clone();
    for i in 0..n {
        s[(i, i)] += 1e-9;
    }

    let mut y: Vec<f64> = (0..n).map(|i| 1.0 / s[(i, i)].max(1e-10).sqrt()).collect();

    for _ in 0..max_iter {
        let y_prev = y.clone();
        for i in 0..n {
            let a = s[(i, i)];
            let c = dot(s.row(i), &y) - a * y[i];
            let disc = (c * c + 4.0 * a * b[i]).max(1e-16);
            y[i] = (-c + disc.sqrt()) / (2.0 * a);
        }
        let max_diff = y
            .iter()
            .zip(y_prev.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_y = y.iter().copied().fold(0.0_f64, f64::max);
        if max_diff < tol * (1.0 + max_y) {
            break;
        }
    }

    let y_sum: f64 = y.iter().sum();
    let mut w: Vec<f64> = y.iter().map(|&yi| yi / y_sum).collect();
    if max_weight < 1.0 - 1e-9 {
        w = project_capped_simplex(&w, 0.0, max_weight, 1.0);
    }
    w
}

/// Long-only Minimum Variance Portfolio (MVP) via accelerated projected gradient (FISTA).
pub fn minimum_variance_weights(cov: &Matrix, max_weight: f64, max_iter: usize) -> Vec<f64> {
    let n = cov.rows;
    if n == 1 {
        return vec![1.0];
    }
    let mut s = cov.clone();
    for i in 0..n {
        s[(i, i)] += 1e-8;
    }
    let (eigvals, _) = eigh_symmetric(&s);
    let eig_max = eigvals.iter().copied().fold(0.0_f64, f64::max);
    let step = 1.0 / (2.0 * eig_max).max(1e-8);

    let mut w = inverse_volatility_weights(&s, max_weight);
    let mut z = w.clone();
    let mut t_k = 1.0_f64;

    for _ in 0..max_iter {
        let sz = s.matvec(&z);
        let cand: Vec<f64> = z
            .iter()
            .zip(sz.iter())
            .map(|(&zi, &szi)| zi - step * 2.0 * szi)
            .collect();
        let w_next = project_capped_simplex(&cand, 0.0, max_weight, 1.0);
        let l1_diff: f64 = w_next.iter().zip(w.iter()).map(|(&a, &b)| (a - b).abs()).sum();
        if l1_diff < 1e-9 {
            w = w_next;
            break;
        }
        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_k * t_k).sqrt());
        let mom = (t_k - 1.0) / t_next;
        for i in 0..n {
            z[i] = w_next[i] + mom * (w_next[i] - w[i]);
        }
        w = w_next;
        t_k = t_next;
    }
    w
}

/// Long-only Maximum Sharpe Ratio (Tangency) portfolio with shrinkage-stabilized returns.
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
    let mut s = cov.clone();
    for i in 0..n {
        s[(i, i)] += 1e-8;
    }
    let mu_raw: Vec<f64> = expected_returns.iter().map(|&r| r - risk_free_monthly).collect();
    let mu_mean = mu_raw.iter().sum::<f64>() / n as f64;
    let mu: Vec<f64> = mu_raw.iter().map(|&r| 0.70 * r + 0.30 * mu_mean).collect();
    let max_mu = mu.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max_mu <= 1e-8 {
        return minimum_variance_weights(&s, max_weight, 400);
    }

    let init: Vec<f64> = mu.iter().map(|&m| m.max(0.01)).collect();
    let mut w = project_capped_simplex(&init, 0.0, max_weight, 1.0);
    let mut best_w = w.clone();
    let mut best_sr = -1e9_f64;
    let lr = 0.08_f64;

    for it in 0..max_iter {
        let port_ret = dot(&w, &mu);
        let sigma_w = s.matvec(&w);
        let port_var = dot(&w, &sigma_w).max(1e-12);
        let port_vol = port_var.sqrt();
        let sr = port_ret / port_vol;
        if sr > best_sr {
            best_sr = sr;
            best_w = w.clone();
        }

        let mut grad = vec![0.0; n];
        let mut grad_sq = 0.0;
        for i in 0..n {
            grad[i] = (mu[i] * port_vol - port_ret * (sigma_w[i] / port_vol)) / port_var;
            grad_sq += grad[i] * grad[i];
        }
        let grad_norm = grad_sq.sqrt() + 1e-12;
        let step = lr / (1.0 + 0.01 * it as f64);
        let cand: Vec<f64> = (0..n).map(|i| w[i] + step * (grad[i] / grad_norm)).collect();
        let w_next = project_capped_simplex(&cand, 0.0, max_weight, 1.0);
        let l1_diff: f64 = w_next.iter().zip(w.iter()).map(|(&a, &b)| (a - b).abs()).sum();
        if l1_diff < 1e-7 {
            break;
        }
        w = w_next;
    }
    best_w
}

/// Hybrid Factor-Return + Risk-Parity Weighting.
pub fn hybrid_weights(
    expected_returns: &[f64],
    cov: &Matrix,
    alpha: f64,
    max_weight: f64,
) -> Vec<f64> {
    let w_factor = ir_weights(expected_returns, cov, max_weight, 0.02);
    let w_risk = risk_parity_weights(cov, None, max_weight, 300, 1e-9);
    let w: Vec<f64> = w_factor
        .iter()
        .zip(w_risk.iter())
        .map(|(&a, &b)| alpha * a + (1.0 - alpha) * b)
        .collect();
    project_capped_simplex(&w, 0.0, max_weight, 1.0)
}

/// Dispatch factor combination optimization across all canonical methods.
pub fn optimize_factor_weights(
    method: &str,
    factor_returns_window: &Matrix,
    risk_free_annual: f64,
    hybrid_alpha: f64,
    max_factor_weight: f64,
    use_ewma: bool,
) -> Result<Vec<f64>, String> {
    let k = factor_returns_window.cols;
    if k == 1 {
        return Ok(vec![1.0]);
    }
    if factor_returns_window.rows < 4 {
        return Ok(equal_weights(k));
    }

    let cov = if use_ewma {
        ewma_covariance(factor_returns_window, 0.94)
    } else {
        ledoit_wolf_covariance(factor_returns_window)
    };
    let mut mu = vec![0.0; k];
    for t in 0..factor_returns_window.rows {
        let r = factor_returns_window.row(t);
        for j in 0..k {
            mu[j] += r[j];
        }
    }
    for m in &mut mu {
        *m /= factor_returns_window.rows as f64;
    }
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
