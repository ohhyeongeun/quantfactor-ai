//! Exact Rust port of `quantfactor/risk/metrics.py` (`compute_performance_metrics`).

#[derive(Debug, Clone)]
pub struct PerformanceMetrics {
    pub total_return: f64,
    pub benchmark_total_return: f64,
    pub cagr: f64,
    pub benchmark_cagr: f64,
    pub excess_cagr: f64,
    pub ann_volatility: f64,
    pub benchmark_volatility: f64,
    pub sharpe_ratio: f64,
    pub sortino_ratio: f64,
    pub treynor_ratio: f64,
    pub calmar_ratio: f64,
    pub information_ratio: f64,
    pub tracking_error: f64,
    pub alpha_ann: f64,
    pub beta: f64,
    pub max_drawdown: f64,
    pub benchmark_mdd: f64,
    pub var_95_monthly: f64,
    pub cvar_95_monthly: f64,
    pub var_99_monthly: f64,
    pub cvar_99_monthly: f64,
    pub win_rate: f64,
    pub active_hit_rate: f64,
    pub upside_capture: f64,
    pub downside_capture: f64,
    pub avg_monthly_turnover: f64,
}

fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn sample_std(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    let var: f64 = xs.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64;
    var.sqrt()
}

fn sample_cov(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 2 || x.len() != y.len() {
        return 0.0;
    }
    let mx = mean(x);
    let my = mean(y);
    let sum: f64 = x
        .iter()
        .zip(y.iter())
        .map(|(&a, &b)| (a - mx) * (b - my))
        .sum();
    sum / (x.len() - 1) as f64
}

fn quantile_linear(xs: &[f64], q: f64) -> f64 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if s.is_empty() {
        return 0.0;
    }
    let pos = q * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    s[lo] * (1.0 - frac) + s[hi] * frac
}

fn max_dd(wealth: &[f64]) -> f64 {
    let mut peak = f64::NEG_INFINITY;
    let mut mdd = 0.0_f64;
    for &w in wealth {
        if w > peak {
            peak = w;
        }
        let dd = w / peak - 1.0;
        if dd < mdd {
            mdd = dd;
        }
    }
    mdd
}

pub fn compute_performance_metrics(
    portfolio_returns: &[f64],
    benchmark_returns: &[f64],
    turnovers: &[f64],
    risk_free_annual: f64,
) -> Option<PerformanceMetrics> {
    let t = portfolio_returns.len();
    if t < 2 || benchmark_returns.len() != t {
        return None;
    }

    let rf_m = risk_free_annual / 12.0;
    let mut wealth = Vec::with_capacity(t);
    let mut bm_wealth = Vec::with_capacity(t);
    let (mut wp, mut wb) = (1.0, 1.0);
    for i in 0..t {
        wp *= 1.0 + portfolio_returns[i];
        wb *= 1.0 + benchmark_returns[i];
        wealth.push(wp);
        bm_wealth.push(wb);
    }

    let total_ret = wealth[t - 1] - 1.0;
    let bm_total_ret = bm_wealth[t - 1] - 1.0;
    let years = (t as f64 / 12.0).max(1e-6);
    let cagr = wealth[t - 1].powf(1.0 / years) - 1.0;
    let bm_cagr = bm_wealth[t - 1].powf(1.0 / years) - 1.0;

    let ann_vol = sample_std(portfolio_returns) * 12.0_f64.sqrt();
    let bm_vol = sample_std(benchmark_returns) * 12.0_f64.sqrt();
    let excess: Vec<f64> = portfolio_returns.iter().map(|&r| r - rf_m).collect();
    let mean_ex = mean(&excess);
    let sharpe = (mean_ex * 12.0) / ann_vol.max(1e-10);

    let downside_sq_mean: f64 = portfolio_returns
        .iter()
        .map(|&r| (r - rf_m).min(0.0).powi(2))
        .sum::<f64>()
        / t as f64;
    let downside_dev = downside_sq_mean.sqrt() * 12.0_f64.sqrt();
    let sortino = (mean_ex * 12.0) / downside_dev.max(1e-10);

    let mdd = max_dd(&wealth);
    let bm_mdd = max_dd(&bm_wealth);
    let calmar = cagr / mdd.abs().max(1e-10);

    let rb_ex: Vec<f64> = benchmark_returns.iter().map(|&r| r - rf_m).collect();
    let var_b = sample_std(&rb_ex).powi(2);
    let cov_pb = if var_b > 1e-12 {
        sample_cov(&excess, &rb_ex)
    } else {
        0.0
    };
    let beta = cov_pb / var_b.max(1e-12);
    let alpha_ann = (mean_ex - beta * mean(&rb_ex)) * 12.0;
    let treynor = (mean_ex * 12.0) / beta.abs().max(1e-6);

    let active: Vec<f64> = portfolio_returns
        .iter()
        .zip(benchmark_returns.iter())
        .map(|(&p, &b)| p - b)
        .collect();
    let active_ann = mean(&active) * 12.0;
    let te = sample_std(&active) * 12.0_f64.sqrt();
    let ir = active_ann / te.max(1e-10);

    let var_95 = quantile_linear(portfolio_returns, 0.05);
    let tail_95: Vec<f64> = portfolio_returns.iter().copied().filter(|&r| r <= var_95).collect();
    let cvar_95 = if tail_95.is_empty() { var_95 } else { mean(&tail_95) };
    let var_99 = quantile_linear(portfolio_returns, 0.01);
    let tail_99: Vec<f64> = portfolio_returns.iter().copied().filter(|&r| r <= var_99).collect();
    let cvar_99 = if tail_99.is_empty() { var_99 } else { mean(&tail_99) };

    let win_rate = portfolio_returns.iter().filter(|&&r| r > 0.0).count() as f64 / t as f64;
    let active_hit_rate = active.iter().filter(|&&a| a > 0.0).count() as f64 / t as f64;

    let up_p: Vec<f64> = (0..t).filter(|&i| benchmark_returns[i] > 0.0).map(|i| portfolio_returns[i]).collect();
    let up_b: Vec<f64> = (0..t).filter(|&i| benchmark_returns[i] > 0.0).map(|i| benchmark_returns[i]).collect();
    let up_capture = if up_p.is_empty() { 1.0 } else { mean(&up_p) / mean(&up_b) };

    let dn_p: Vec<f64> = (0..t).filter(|&i| benchmark_returns[i] < 0.0).map(|i| portfolio_returns[i]).collect();
    let dn_b: Vec<f64> = (0..t).filter(|&i| benchmark_returns[i] < 0.0).map(|i| benchmark_returns[i]).collect();
    let down_capture = if dn_p.is_empty() { 1.0 } else { mean(&dn_p) / mean(&dn_b) };

    Some(PerformanceMetrics {
        total_return: round4(total_ret),
        benchmark_total_return: round4(bm_total_ret),
        cagr: round4(cagr),
        benchmark_cagr: round4(bm_cagr),
        excess_cagr: round4(cagr - bm_cagr),
        ann_volatility: round4(ann_vol),
        benchmark_volatility: round4(bm_vol),
        sharpe_ratio: round4(sharpe),
        sortino_ratio: round4(sortino),
        treynor_ratio: round4(treynor),
        calmar_ratio: round4(calmar),
        information_ratio: round4(ir),
        tracking_error: round4(te),
        alpha_ann: round4(alpha_ann),
        beta: round4(beta),
        max_drawdown: round4(mdd),
        benchmark_mdd: round4(bm_mdd),
        var_95_monthly: round4(var_95),
        cvar_95_monthly: round4(cvar_95),
        var_99_monthly: round4(var_99),
        cvar_99_monthly: round4(cvar_99),
        win_rate: round4(win_rate),
        active_hit_rate: round4(active_hit_rate),
        upside_capture: round4(up_capture),
        downside_capture: round4(down_capture),
        avg_monthly_turnover: round4(mean(turnovers)),
    })
}
