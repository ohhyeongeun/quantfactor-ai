//! Cross-sectional outlier treatment, standardization, normalization, and sector neutralization.

use std::collections::BTreeSet;

use crate::linalg::{argsort_asc, mean, median, quantile, std_dev};

/// Winsorize a 1D cross-sectional slice at given quantile bounds.
pub fn winsorize(values: &[f64], lower_pct: f64, upper_pct: f64) -> Vec<f64> {
    let valid: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if valid.len() < 3 {
        return values
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
    }
    let lo = quantile(&valid, lower_pct);
    let hi = quantile(&valid, upper_pct);
    let clipped_valid: Vec<f64> = valid.iter().map(|&v| v.clamp(lo, hi)).collect();
    let med = median(&clipped_valid);
    values
        .iter()
        .map(|&v| if v.is_finite() { v.clamp(lo, hi) } else { med })
        .collect()
}

/// Robust Median Absolute Deviation (MAD) outlier clipping.
pub fn mad_clip(values: &[f64], n_mad: f64) -> Vec<f64> {
    let valid: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if valid.len() < 3 {
        return values
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
    }
    let med = median(&valid);
    let abs_dev: Vec<f64> = valid.iter().map(|&v| (v - med).abs()).collect();
    let mad = median(&abs_dev);
    let scale = 1.4826 * mad;
    let lo = med - n_mad * scale;
    let hi = med + n_mad * scale;
    values
        .iter()
        .map(|&v| {
            if v.is_finite() {
                if scale > 1e-12 {
                    v.clamp(lo, hi)
                } else {
                    v
                }
            } else {
                med
            }
        })
        .collect()
}

/// Apply outlier handling and cross-sectional standardization/normalization.
/// Supported methods: `"zscore"`, `"rank"`, `"minmax"`.
pub fn normalize_cross_section(
    values: &[f64],
    method: &str,
    winsor_pct: f64,
    use_mad: bool,
) -> Result<Vec<f64>, String> {
    let cleaned = if use_mad {
        mad_clip(values, 3.5)
    } else {
        winsorize(values, winsor_pct, 1.0 - winsor_pct)
    };
    let n = cleaned.len();

    match method {
        "zscore" => {
            let sd = std_dev(&cleaned, 0);
            if sd < 1e-12 {
                return Ok(vec![0.0; n]);
            }
            let m = mean(&cleaned);
            Ok(cleaned.iter().map(|&v| (v - m) / sd).collect())
        }
        "rank" => {
            if n <= 1 {
                return Ok(vec![0.0; n]);
            }
            let order = argsort_asc(&cleaned);
            let mut ranks = vec![0.0; n];
            let step = 2.0 / (n - 1) as f64;
            for (pos, &idx) in order.iter().enumerate() {
                ranks[idx] = -1.0 + pos as f64 * step;
            }
            Ok(ranks)
        }
        "minmax" => {
            if n == 0 {
                return Ok(vec![]);
            }
            let lo = cleaned.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = cleaned.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if hi - lo < 1e-12 {
                return Ok(vec![0.0; n]);
            }
            Ok(cleaned.iter().map(|&v| 2.0 * (v - lo) / (hi - lo) - 1.0).collect())
        }
        other => Err(format!("Unsupported normalization method: {}", other)),
    }
}

/// Demean and re-standardize cross-sectional scores within each sector.
pub fn sector_neutralize(scores: &[f64], sectors: &[String]) -> Vec<f64> {
    let n = scores.len();
    let mut out = vec![0.0; n];
    let unique: BTreeSet<&str> = sectors.iter().map(|s| s.as_str()).collect();
    for sec in unique {
        let indices: Vec<usize> = sectors
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if s == sec { Some(i) } else { None })
            .collect();
        if indices.len() <= 1 {
            for &i in &indices {
                out[i] = 0.0;
            }
        } else {
            let sub: Vec<f64> = indices.iter().map(|&i| scores[i]).collect();
            let m = mean(&sub);
            let sd = std_dev(&sub, 0);
            let denom = if sd > 1e-12 { sd } else { 1.0 };
            for &i in &indices {
                out[i] = (scores[i] - m) / denom;
            }
        }
    }
    out
}
