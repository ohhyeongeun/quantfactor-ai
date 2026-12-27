//! Zero-dependency high-speed Rust quantitative core for `quantfactor-ai`.
//!
//! Implements:
//! - Cross-sectional winsorized Z-score standardization
//! - Box-constrained simplex projection (`project_capped_simplex`)
//! - Spinu (2013) Cyclical Coordinate Descent Equal Risk Contribution (`risk_parity_ccd`)
//! - Fractional risk contribution calculator (`risk_contributions`)

pub fn project_capped_simplex(v: &[f64], lower: f64, upper: f64, total: f64) -> Vec<f64> {
    let n = v.len();
    if n == 0 {
        return Vec::new();
    }
    let eff_upper = upper.max(total / n as f64 + 1e-9);
    let eff_lower = lower.min(total / n as f64 - 1e-9);

    let mut lo = v.iter().copied().fold(f64::INFINITY, f64::min) - eff_upper;
    let mut hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max) - eff_lower;
    let mut w = vec![0.0; n];

    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let mut s = 0.0;
        for i in 0..n {
            let val = (v[i] - mid).clamp(eff_lower, eff_upper);
            w[i] = val;
            s += val;
        }
        if (s - total).abs() < 1e-11 {
            return w;
        }
        if s > total {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s: f64 = w.iter().sum();
    if s > 1e-12 {
        for x in &mut w {
            *x = *x / s * total;
        }
    } else {
        w.fill(total / n as f64);
    }
    w
}

/// Spinu (2013) Cyclical Coordinate Descent for Equal Risk Contribution (Risk Parity).
/// `cov` is a flattened N x N positive-definite covariance matrix.
pub fn risk_parity_ccd(cov: &[f64], n: usize, max_iter: usize, tol: f64) -> Vec<f64> {
    assert_eq!(cov.len(), n * n);
    if n == 0 {
        return Vec::new();
    }
    let b = 1.0 / n as f64;
    let mut x = vec![1.0 / (n as f64).sqrt(); n];
    let mut sigma_x = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += cov[i * n + j] * x[j];
        }
        sigma_x[i] = s;
    }

    for _ in 0..max_iter {
        let mut max_diff = 0.0_f64;
        for i in 0..n {
            let a_ii = cov[i * n + i].max(1e-12);
            let old_xi = x[i];
            let s_i = sigma_x[i] - a_ii * old_xi;
            let disc = (s_i * s_i + 4.0 * a_ii * b).max(0.0).sqrt();
            let new_xi = ((-s_i + disc) / (2.0 * a_ii)).max(1e-12);
            let delta = new_xi - old_xi;
            if delta.abs() > max_diff {
                max_diff = delta.abs();
            }
            x[i] = new_xi;
            for j in 0..n {
                sigma_x[j] += cov[j * n + i] * delta;
            }
        }
        if max_diff < tol {
            break;
        }
    }

    let sum: f64 = x.iter().sum();
    for val in &mut x {
        *val /= sum;
    }
    x
}

pub fn risk_contributions(weights: &[f64], cov: &[f64]) -> Vec<f64> {
    let n = weights.len();
    let mut sw = vec![0.0; n];
    let mut port_var = 0.0;
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += cov[i * n + j] * weights[j];
        }
        sw[i] = s;
        port_var += weights[i] * s;
    }
    if port_var < 1e-14 {
        return vec![1.0 / n as f64; n];
    }
    (0..n).map(|i| weights[i] * sw[i] / port_var).collect()
}

pub fn winsorize_zscore(values: &[f64], clip_z: f64) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let var = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n as f64;
    let std = var.sqrt().max(1e-12);
    values
        .iter()
        .map(|&v| ((v - mean) / std).clamp(-clip_z, clip_z))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_risk_parity_equal_contributions() {
        let cov = vec![
            0.04, 0.01, 0.005,
            0.01, 0.09, 0.015,
            0.005, 0.015, 0.16,
        ];
        let w = risk_parity_ccd(&cov, 3, 200, 1e-10);
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        let rc = risk_contributions(&w, &cov);
        for c in rc {
            assert!((c - 1.0 / 3.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_capped_simplex_bounds() {
        let w = project_capped_simplex(&[0.8, 0.1, 0.05, 0.05], 0.05, 0.40, 1.0);
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        for x in w {
            assert!(x >= 0.05 - 1e-9 && x <= 0.40 + 1e-9);
        }
    }
}
