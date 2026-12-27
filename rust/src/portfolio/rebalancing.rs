//! Portfolio rebalancing strategies: Periodic, Threshold, Cost-Aware, and Adaptive RL.

#[derive(Debug, Clone)]
pub struct RebalanceController {
    pub mode: String,
    pub freq_months: usize,
    pub drift_threshold: f64,
    pub cost_rate: f64,
}

impl RebalanceController {
    pub fn new(mode: &str, freq_months: usize, drift_threshold: f64, cost_bps: f64) -> Self {
        Self {
            mode: mode.to_string(),
            freq_months: freq_months.max(1),
            drift_threshold,
            cost_rate: cost_bps / 10000.0,
        }
    }

    /// Return `(executed_weights, one_way_turnover, did_rebalance)`.
    pub fn decide(
        &self,
        step_idx: usize,
        current_weights: &[f64],
        target_weights: &[f64],
        expected_alpha_gain: f64,
        market_vol: f64,
    ) -> Result<(Vec<f64>, f64, bool), String> {
        self.decide_with_risk_override(
            step_idx,
            current_weights,
            target_weights,
            expected_alpha_gain,
            market_vol,
            false,
        )
    }

    /// Like `decide`, but a risk override (e.g. the factor crash guard
    /// de-risking toward the benchmark) executes the target immediately:
    /// defensive trades must not be blocked by the cost/alpha gate, whose
    /// expected-alpha estimate is typically zero or negative for them.
    pub fn decide_with_risk_override(
        &self,
        step_idx: usize,
        current_weights: &[f64],
        target_weights: &[f64],
        expected_alpha_gain: f64,
        market_vol: f64,
        risk_override: bool,
    ) -> Result<(Vec<f64>, f64, bool), String> {
        if step_idx == 0 {
            return Ok((target_weights.to_vec(), 0.0, true));
        }
        if risk_override {
            let turnover: f64 = 0.5
                * target_weights
                    .iter()
                    .zip(current_weights.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .sum::<f64>();
            return Ok((target_weights.to_vec(), turnover, true));
        }

        let n = current_weights.len();
        let diff: Vec<f64> = (0..n)
            .map(|i| target_weights[i] - current_weights[i])
            .collect();
        let full_turnover: f64 = 0.5 * diff.iter().map(|d| d.abs()).sum::<f64>();
        let max_drift: f64 = diff.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);

        match self.mode.as_str() {
            "periodic" => {
                if step_idx % self.freq_months == 0 {
                    Ok((target_weights.to_vec(), full_turnover, true))
                } else {
                    Ok((current_weights.to_vec(), 0.0, false))
                }
            }
            "threshold" => {
                if full_turnover >= self.drift_threshold || max_drift >= self.drift_threshold * 0.6
                {
                    Ok((target_weights.to_vec(), full_turnover, true))
                } else {
                    Ok((current_weights.to_vec(), 0.0, false))
                }
            }
            "cost_aware" => {
                let est_cost = 2.0 * self.cost_rate * full_turnover;
                if expected_alpha_gain <= est_cost * 1.15 {
                    return Ok((current_weights.to_vec(), 0.0, false));
                }
                let mut new_w: Vec<f64> = (0..n)
                    .map(|i| {
                        let tr = if diff[i].abs() < 0.004 { 0.0 } else { diff[i] };
                        (current_weights[i] + tr).max(0.0)
                    })
                    .collect();
                let s: f64 = new_w.iter().sum();
                if s > 1e-12 {
                    for wi in &mut new_w {
                        *wi /= s;
                    }
                } else {
                    new_w = current_weights.to_vec();
                }
                let to: f64 = 0.5
                    * new_w
                        .iter()
                        .zip(current_weights.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .sum::<f64>();
                Ok((new_w, to, to > 1e-6))
            }
            "adaptive_rl" => {
                let vol_ratio = (market_vol / 0.16).clamp(0.6, 2.5);
                let dynamic_band = self.drift_threshold * (0.65 + 0.55 * vol_ratio);
                if full_turnover < dynamic_band {
                    return Ok((current_weights.to_vec(), 0.0, false));
                }
                let move_frac =
                    (1.0 - (dynamic_band * 0.5) / full_turnover.max(1e-9)).clamp(0.25, 1.0);
                let mut new_w: Vec<f64> = (0..n)
                    .map(|i| (current_weights[i] + move_frac * diff[i]).max(0.0))
                    .collect();
                let s: f64 = new_w.iter().sum();
                if s > 1e-12 {
                    for wi in &mut new_w {
                        *wi /= s;
                    }
                }
                let to: f64 = 0.5
                    * new_w
                        .iter()
                        .zip(current_weights.iter())
                        .map(|(&a, &b)| (a - b).abs())
                        .sum::<f64>();
                Ok((new_w, to, true))
            }
            other => Err(format!("Unknown rebalance mode: {}", other)),
        }
    }
}
