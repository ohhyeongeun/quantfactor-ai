//! Realistic 10-factor multi-sector equity & macro regime market simulator.

use std::collections::BTreeMap;

use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal, Uniform, WeightedIndex};

use crate::linalg::{cholesky, mean, std_dev, variance, Matrix};
use crate::types::{MarketDataset, SECTORS};

pub const REGIME_NAMES: [&str; 4] = ["Recovery", "Expansion", "Slowdown", "Contraction"];

const TRANSITION: [[f64; 4]; 4] = [
    [0.80, 0.16, 0.03, 0.01],
    [0.03, 0.86, 0.09, 0.02],
    [0.02, 0.08, 0.78, 0.12],
    [0.18, 0.02, 0.08, 0.72],
];

const REGIME_PREMIA: [[f64; 10]; 4] = [
    [0.0055, 0.0040, 0.0020, 0.0010, 0.0015, 0.0005, 0.0032, 0.0030, 0.0028, 0.0048],
    [0.0018, 0.0046, 0.0032, 0.0055, 0.0012, 0.0018, 0.0028, 0.0042, 0.0035, 0.0016],
    [0.0010, 0.0008, 0.0048, 0.0015, 0.0036, 0.0045, 0.0035, 0.0020, 0.0015, -0.0015],
    [-0.0012, -0.0020, 0.0060, -0.0032, 0.0042, 0.0068, 0.0025, 0.0012, 0.0005, -0.0035],
];

const REGIME_MARKET_MEAN: [f64; 4] = [0.014, 0.010, 0.002, -0.018];
const REGIME_MARKET_VOL: [f64; 4] = [0.038, 0.032, 0.044, 0.068];

const COMPANY_PREFIXES: [&str; 30] = [
    "Apex", "Nova", "Vertex", "Quantum", "Aegis", "Meridian", "Stratos", "Helios",
    "Vanguardia", "Kinetix", "Solstice", "Pinnacle", "Cortex", "Orion", "Cobalt",
    "Zenith", "Veloce", "Atlas", "Luminary", "Nexon", "Polaris", "Equinox",
    "Titan", "Horizon", "Catalyst", "Crest", "Synergy", "Optima", "Vector", "Pulse",
];

const COMPANY_SUFFIXES: [&str; 10] = [
    "Tech", "Holdings", "Bio", "Industries", "Capital", "Energy", "Labs", "Corp", "Group", "Systems",
];

fn make_month_labels(n_periods: usize, start_year: i32) -> Vec<String> {
    let mut dates = Vec::with_capacity(n_periods);
    let mut year = start_year;
    let mut month = 1_i32;
    for _ in 0..n_periods {
        dates.push(format!("{:04}-{:02}", year, month));
        month += 1;
        if month > 12 {
            month = 1;
            year += 1;
        }
    }
    dates
}

#[inline]
fn sample_normal(rng: &mut ChaCha8Rng, mu: f64, sigma: f64) -> f64 {
    if sigma <= 0.0 {
        return mu;
    }
    Normal::new(mu, sigma).unwrap().sample(rng)
}

/// Generate a realistic 10-factor monthly equity market panel with business cycles.
pub fn generate_market_dataset(
    n_assets: usize,
    n_periods: usize,
    seed: u64,
    start_year: i32,
) -> MarketDataset {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let dates = make_month_labels(n_periods, start_year);

    let mut sectors = Vec::with_capacity(n_assets);
    let mut tickers = Vec::with_capacity(n_assets);
    let mut names = Vec::with_capacity(n_assets);
    let mut sector_ids = Vec::with_capacity(n_assets);

    for i in 0..n_assets {
        let sec_idx = i % SECTORS.len();
        let sec = SECTORS[sec_idx];
        sectors.push(sec.to_string());
        sector_ids.push(sec_idx);
        let pref = COMPANY_PREFIXES[i % COMPANY_PREFIXES.len()];
        let suf = COMPANY_SUFFIXES[(i / COMPANY_PREFIXES.len() + i) % COMPANY_SUFFIXES.len()];
        let sec_code: String = sec.chars().take(2).collect::<String>().to_uppercase();
        let pref_code: String = pref.chars().take(3).collect::<String>().to_uppercase();
        tickers.push(format!("{}{}{:02}", pref_code, sec_code, i + 1));
        names.push(format!("{} {}", pref, suf));
    }

    // 1. Simulate Markov business cycle regimes
    let mut regimes = vec![0_usize; n_periods];
    if n_periods > 0 {
        regimes[0] = 1;
    }
    let trans_dists: Vec<WeightedIndex<f64>> = TRANSITION
        .iter()
        .map(|row| WeightedIndex::new(row).unwrap())
        .collect();
    for t in 1..n_periods {
        regimes[t] = trans_dists[regimes[t - 1]].sample(&mut rng);
    }

    // 2. Simulate macro indicators consistent with regimes
    let mut gdp_growth = vec![0.0; n_periods];
    let mut inflation = vec![0.0; n_periods];
    let mut rate_level = vec![0.0; n_periods];
    let mut credit_spread = vec![0.0; n_periods];
    let mut vix = vec![0.0; n_periods];

    let gdp_targets = [2.8, 3.2, 1.1, -1.5];
    let inf_targets = [1.8, 2.5, 4.1, 2.2];
    let rate_targets = [1.8, 3.0, 4.6, 1.5];
    let spread_targets = [1.4, 1.0, 2.1, 4.2];
    let vix_targets = [17.0, 14.0, 22.0, 34.0];

    for t in 0..n_periods {
        let r = regimes[t];
        let prev = t.saturating_sub(1);
        let alpha = if t > 0 { 0.35 } else { 1.0 };
        gdp_growth[t] =
            (1.0 - alpha) * gdp_growth[prev] + alpha * gdp_targets[r] + sample_normal(&mut rng, 0.0, 0.35);
        inflation[t] = ((1.0 - alpha) * inflation[prev]
            + alpha * inf_targets[r]
            + sample_normal(&mut rng, 0.0, 0.30))
        .max(0.2);
        rate_level[t] = ((1.0 - alpha) * rate_level[prev]
            + alpha * rate_targets[r]
            + sample_normal(&mut rng, 0.0, 0.20))
        .max(0.1);
        credit_spread[t] = ((1.0 - alpha) * credit_spread[prev]
            + alpha * spread_targets[r]
            + sample_normal(&mut rng, 0.0, 0.25))
        .max(0.5);
        vix[t] = ((1.0 - alpha) * vix[prev]
            + alpha * vix_targets[r]
            + sample_normal(&mut rng, 0.0, 2.5))
        .clamp(10.0, 70.0);
    }

    // 3. Latent firm factor exposures evolving smoothly via AR(1)
    let mut corr_latent = Matrix::eye(10);
    corr_latent[(0, 1)] = -0.38;
    corr_latent[(1, 0)] = -0.38;
    corr_latent[(2, 5)] = 0.42;
    corr_latent[(5, 2)] = 0.42;
    corr_latent[(2, 6)] = 0.48;
    corr_latent[(6, 2)] = 0.48;
    corr_latent[(0, 4)] = 0.35;
    corr_latent[(4, 0)] = 0.35;
    corr_latent[(4, 5)] = 0.32;
    corr_latent[(5, 4)] = 0.32;
    corr_latent[(3, 7)] = 0.35;
    corr_latent[(7, 3)] = 0.35;
    corr_latent[(5, 9)] = -0.30;
    corr_latent[(9, 5)] = -0.30;
    let chol = cholesky(&corr_latent);

    // latent[t][i][k]
    let mut latent = vec![vec![[0.0_f64; 10]; n_assets]; n_periods];
    let phi: [f64; 10] = [0.95, 0.92, 0.96, 0.80, 0.97, 0.95, 0.96, 0.78, 0.75, 0.98];
    let mut innov_scale = [0.0_f64; 10];
    for k in 0..10 {
        innov_scale[k] = (1.0 - phi[k] * phi[k]).sqrt();
    }

    let std_norm = Normal::new(0.0, 1.0).unwrap();
    for t in 0..n_periods {
        for i in 0..n_assets {
            let mut z = [0.0_f64; 10];
            for k in 0..10 {
                z[k] = std_norm.sample(&mut rng);
            }
            let mut shock = [0.0_f64; 10];
            for r in 0..10 {
                let mut s = 0.0;
                for c in 0..=r {
                    s += chol[(r, c)] * z[c];
                }
                shock[r] = s;
            }
            if t == 0 {
                latent[0][i] = shock;
            } else {
                for k in 0..10 {
                    latent[t][i][k] = phi[k] * latent[t - 1][i][k] + innov_scale[k] * shock[k];
                }
            }
        }
    }

    let mut sector_beta_shift = vec![0.0; SECTORS.len()];
    for s in &mut sector_beta_shift {
        *s = sample_normal(&mut rng, 0.0, 0.15);
    }
    let mut betas_base = Matrix::zeros(n_periods, n_assets);
    for t in 0..n_periods {
        for i in 0..n_assets {
            betas_base[(t, i)] =
                (1.0 - 0.28 * latent[t][i][5] + sector_beta_shift[sector_ids[i]]).clamp(0.35, 1.9);
        }
    }

    // 4. Simulate returns with factor premia + sector shocks + idiosyncratic noise
    let mut sector_shocks = Matrix::zeros(n_periods, SECTORS.len());
    for t in 0..n_periods {
        for s in 0..SECTORS.len() {
            sector_shocks[(t, s)] = sample_normal(&mut rng, 0.0, 0.018);
        }
    }
    let mut factor_noise = vec![[0.0_f64; 10]; n_periods];
    for t in 0..n_periods {
        for k in 0..10 {
            factor_noise[t][k] = sample_normal(&mut rng, 0.0, 0.011);
        }
    }

    let mut returns = Matrix::zeros(n_periods, n_assets);
    let mut prices = Matrix::full(n_periods, n_assets, 100.0);
    let price0_dist = Uniform::new(25.0, 220.0);

    for t in 0..n_periods {
        let r = regimes[t];
        let mkt = sample_normal(&mut rng, REGIME_MARKET_MEAN[r], REGIME_MARKET_VOL[r]);
        let mut f_prem = [0.0_f64; 10];
        for k in 0..10 {
            f_prem[k] = REGIME_PREMIA[r][k] + factor_noise[t][k];
        }
        let lag_t = t.saturating_sub(1);

        for i in 0..n_assets {
            let exp_i = &latent[lag_t][i];
            let idio_vol = (0.055 - 0.018 * exp_i[5]).clamp(0.022, 0.105);
            let idio = sample_normal(&mut rng, 0.0, idio_vol);
            let value_trap = if exp_i[0] > 1.0 && exp_i[2] < -1.0 {
                -0.008
            } else {
                0.0
            };
            let mut factor_dot = 0.0;
            for k in 0..10 {
                factor_dot += exp_i[k] * f_prem[k];
            }
            let ret_t = (betas_base[(t, i)] * mkt
                + factor_dot
                + sector_shocks[(t, sector_ids[i])]
                + value_trap
                + idio)
                .clamp(-0.45, 0.60);
            returns[(t, i)] = ret_t;
            if t > 0 {
                prices[(t, i)] = prices[(t - 1, i)] * (1.0 + ret_t);
            } else {
                prices[(0, i)] = price0_dist.sample(&mut rng);
            }
        }
    }

    // Market cap ($B) inversely related to Small-Size exposure (latent[:, :, 9])
    let mut market_cap = Matrix::zeros(n_periods, n_assets);
    for t in 0..n_periods {
        for i in 0..n_assets {
            let log_mcap =
                3.2 - 1.35 * latent[t][i][9] + (prices[(t, i)] / prices[(0, i)]).ln() * 0.35;
            market_cap[(t, i)] = log_mcap.clamp(-0.5, 6.2).exp();
        }
    }

    // Cap-weighted benchmark returns
    let mut cap_weights = Matrix::zeros(n_periods, n_assets);
    for t in 0..n_periods {
        let row_sum: f64 = market_cap.row(t).iter().sum();
        for i in 0..n_assets {
            cap_weights[(t, i)] = market_cap[(t, i)] / row_sum.max(1e-12);
        }
    }
    let mut benchmark_returns = vec![0.0; n_periods];
    if n_periods > 0 {
        benchmark_returns[0] = mean(returns.row(0));
    }
    for t in 1..n_periods {
        let mut s = 0.0;
        for i in 0..n_assets {
            s += cap_weights[(t - 1, i)] * returns[(t, i)];
        }
        benchmark_returns[t] = s;
    }

    // Average daily dollar volume ($M)
    let mut adv_usd = Matrix::zeros(n_periods, n_assets);
    for t in 0..n_periods {
        for i in 0..n_assets {
            let mult = (sample_normal(&mut rng, 1.2, 0.35) + 0.25 * latent[t][i][8]).exp();
            adv_usd[(t, i)] = (market_cap[(t, i)] * mult).clamp(0.4, 5000.0);
        }
    }

    // 5. Realized trailing 12-1M price momentum, rolling vol, downside vol, MDD, beta, RSI
    let mut mom_12_1 = Matrix::zeros(n_periods, n_assets);
    let mut rolling_vol = Matrix::zeros(n_periods, n_assets);
    let mut downside_vol = Matrix::zeros(n_periods, n_assets);
    let mut rolling_mdd = Matrix::zeros(n_periods, n_assets);
    let mut rolling_beta = Matrix::zeros(n_periods, n_assets);
    let mut rsi_14 = Matrix::zeros(n_periods, n_assets);

    for t in 0..n_periods {
        for i in 0..n_assets {
            if t >= 12 {
                mom_12_1[(t, i)] = (prices[(t - 1, i)] / prices[(t - 12, i)].max(1e-6) - 1.0) * 0.65
                    + 0.12 * latent[t][i][3];
            } else {
                mom_12_1[(t, i)] =
                    0.08 + 0.14 * latent[t][i][3] + sample_normal(&mut rng, 0.0, 0.05);
            }
        }

        let w0 = t.saturating_sub(11);
        let win_len = t - w0 + 1;
        if win_len >= 4 {
            let bm_slice = &benchmark_returns[w0..=t];
            let bm_mean = mean(bm_slice);
            let bm_var = variance(bm_slice, 0) + 1e-8;

            for i in 0..n_assets {
                let win_i: Vec<f64> = (w0..=t).map(|k| returns[(k, i)]).collect();
                let vol_est = std_dev(&win_i, 0) * 12.0_f64.sqrt();
                rolling_vol[(t, i)] =
                    0.6 * vol_est + 0.4 * (0.28 - 0.07 * latent[t][i][5]).clamp(0.10, 0.55);

                let neg_sq_mean =
                    win_i.iter().map(|&x| x.min(0.0).powi(2)).sum::<f64>() / win_len as f64;
                downside_vol[(t, i)] = neg_sq_mean.sqrt() * 12.0_f64.sqrt();

                let mut cum = 1.0;
                let mut peak = 1.0;
                let mut min_dd = 0.0_f64;
                for &r_val in &win_i {
                    cum *= 1.0 + r_val;
                    if cum > peak {
                        peak = cum;
                    }
                    let dd = cum / peak - 1.0;
                    if dd < min_dd {
                        min_dd = dd;
                    }
                }
                rolling_mdd[(t, i)] = min_dd.abs();

                let m_i = mean(&win_i);
                let cov_i = win_i
                    .iter()
                    .zip(bm_slice.iter())
                    .map(|(&a, &b)| (a - m_i) * (b - bm_mean))
                    .sum::<f64>()
                    / win_len as f64;
                rolling_beta[(t, i)] =
                    (0.5 * (cov_i / bm_var) + 0.5 * betas_base[(t, i)]).clamp(0.3, 2.2);

                let gains = win_i.iter().map(|&x| x.max(0.0)).sum::<f64>() / win_len as f64;
                let losses =
                    win_i.iter().map(|&x| (-x).max(0.0)).sum::<f64>() / win_len as f64 + 1e-6;
                let rs = gains / losses;
                rsi_14[(t, i)] = 100.0 - (100.0 / (1.0 + rs));
            }
        } else {
            for i in 0..n_assets {
                let rv = (0.28 - 0.07 * latent[t][i][5]).clamp(0.10, 0.55);
                rolling_vol[(t, i)] = rv;
                downside_vol[(t, i)] = rv * 0.68;
                rolling_mdd[(t, i)] = rv * 0.85;
                rolling_beta[(t, i)] = betas_base[(t, i)];
                rsi_14[(t, i)] = (50.0 + 12.0 * latent[t][i][3]).clamp(15.0, 85.0);
            }
        }
    }

    // Helper closure to synthesize a (T, N) metric matrix
    let mut make_metric = |f: &dyn Fn(usize, usize, f64) -> f64, noise_std: f64| -> Matrix {
        let mut m = Matrix::zeros(n_periods, n_assets);
        for t in 0..n_periods {
            for i in 0..n_assets {
                let eps = sample_normal(&mut rng, 0.0, noise_std);
                m[(t, i)] = f(t, i, eps);
            }
        }
        m
    };

    let mut raw_metrics: BTreeMap<String, Matrix> = BTreeMap::new();

    // 1. Value
    raw_metrics.insert(
        "pe".into(),
        make_metric(&|t, i, e| (2.85 - 0.38 * latent[t][i][0] + e).exp().clamp(4.0, 95.0), 0.18),
    );
    raw_metrics.insert(
        "pb".into(),
        make_metric(&|t, i, e| (0.95 - 0.42 * latent[t][i][0] + e).exp().clamp(0.3, 25.0), 0.18),
    );
    raw_metrics.insert(
        "ps".into(),
        make_metric(&|t, i, e| (0.80 - 0.40 * latent[t][i][0] + e).exp().clamp(0.2, 20.0), 0.20),
    );
    raw_metrics.insert(
        "pcf".into(),
        make_metric(&|t, i, e| (2.45 - 0.36 * latent[t][i][0] + e).exp().clamp(3.0, 70.0), 0.18),
    );
    raw_metrics.insert(
        "ev_ebitda".into(),
        make_metric(&|t, i, e| (2.35 - 0.35 * latent[t][i][0] + e).exp().clamp(3.0, 55.0), 0.16),
    );

    // 2. Growth
    raw_metrics.insert(
        "sales_growth".into(),
        make_metric(&|t, i, e| 0.09 + 0.085 * latent[t][i][1] + e, 0.03),
    );
    raw_metrics.insert(
        "op_income_growth".into(),
        make_metric(&|t, i, e| 0.11 + 0.11 * latent[t][i][1] + e, 0.045),
    );
    raw_metrics.insert(
        "net_income_growth".into(),
        make_metric(&|t, i, e| 0.11 + 0.12 * latent[t][i][1] + e, 0.05),
    );
    raw_metrics.insert(
        "eps_growth".into(),
        make_metric(&|t, i, e| 0.12 + 0.125 * latent[t][i][1] + e, 0.05),
    );
    raw_metrics.insert(
        "roe_growth".into(),
        make_metric(&|t, i, e| 0.02 + 0.045 * latent[t][i][1] + 0.015 * latent[t][i][2] + e, 0.02),
    );

    // 3. Quality
    raw_metrics.insert(
        "roe".into(),
        make_metric(&|t, i, e| (0.14 + 0.075 * latent[t][i][2] + e).clamp(-0.25, 0.65), 0.025),
    );
    raw_metrics.insert(
        "roa".into(),
        make_metric(&|t, i, e| (0.07 + 0.04 * latent[t][i][2] + e).clamp(-0.15, 0.35), 0.015),
    );
    raw_metrics.insert(
        "debt_to_equity".into(),
        make_metric(&|t, i, e| (-0.15 - 0.45 * latent[t][i][2] + e).exp().clamp(0.05, 6.0), 0.25),
    );
    raw_metrics.insert(
        "earnings_quality".into(),
        make_metric(&|t, i, e| (1.05 + 0.28 * latent[t][i][2] + e).clamp(0.1, 2.5), 0.12),
    );
    raw_metrics.insert(
        "earnings_variability".into(),
        make_metric(&|t, i, e| (-2.1 - 0.40 * latent[t][i][2] + e).exp().clamp(0.01, 0.8), 0.20),
    );

    // 4. Momentum
    raw_metrics.insert("mom_12_1".into(), mom_12_1);
    raw_metrics.insert(
        "sales_momentum".into(),
        make_metric(&|t, i, e| 0.04 + 0.05 * latent[t][i][3] + 0.025 * latent[t][i][1] + e, 0.025),
    );
    raw_metrics.insert(
        "earnings_momentum".into(),
        make_metric(&|t, i, e| 0.05 + 0.07 * latent[t][i][3] + 0.03 * latent[t][i][7] + e, 0.03),
    );
    raw_metrics.insert(
        "revision_momentum".into(),
        make_metric(&|t, i, e| 0.01 + 0.04 * latent[t][i][3] + 0.035 * latent[t][i][7] + e, 0.02),
    );
    raw_metrics.insert("rsi_14".into(), rsi_14);

    // 5. Dividend
    raw_metrics.insert(
        "dividend_yield".into(),
        make_metric(&|t, i, e| (0.024 + 0.016 * latent[t][i][4] + e).clamp(0.0, 0.095), 0.005),
    );
    raw_metrics.insert(
        "payout_ratio".into(),
        make_metric(
            &|t, i, e| (0.42 + 0.12 * latent[t][i][4] - 0.08 * latent[t][i][2] + e).clamp(0.0, 1.2),
            0.08,
        ),
    );
    raw_metrics.insert(
        "dividend_growth".into(),
        make_metric(&|t, i, e| 0.05 + 0.055 * latent[t][i][4] + 0.02 * latent[t][i][2] + e, 0.025),
    );
    raw_metrics.insert(
        "dividend_coverage".into(),
        make_metric(
            &|t, i, e| (2.8 + 1.1 * latent[t][i][4] + 0.6 * latent[t][i][2] + e).clamp(0.5, 10.0),
            0.45,
        ),
    );
    raw_metrics.insert(
        "fcf_to_dividend".into(),
        make_metric(
            &|t, i, e| (1.8 + 0.7 * latent[t][i][4] + 0.5 * latent[t][i][2] + e).clamp(0.2, 8.0),
            0.35,
        ),
    );

    // 6. Volatility
    let ivol = make_metric(
        &|t, i, e| (rolling_vol[(t, i)] * (0.72 - 0.08 * latent[t][i][5] + e)).clamp(0.06, 0.48),
        0.06,
    );
    raw_metrics.insert("hist_vol".into(), rolling_vol);
    raw_metrics.insert("ivol".into(), ivol);
    raw_metrics.insert("downside_vol".into(), downside_vol);
    raw_metrics.insert("beta".into(), rolling_beta);
    raw_metrics.insert("rolling_mdd".into(), rolling_mdd);

    // 7. Efficiency
    raw_metrics.insert(
        "asset_turnover".into(),
        make_metric(&|t, i, e| (0.95 + 0.38 * latent[t][i][6] + e).clamp(0.15, 3.5), 0.12),
    );
    raw_metrics.insert(
        "inventory_turnover".into(),
        make_metric(&|t, i, e| (7.5 + 2.8 * latent[t][i][6] + e).clamp(1.0, 25.0), 1.0),
    );
    raw_metrics.insert(
        "working_capital_eff".into(),
        make_metric(&|t, i, e| (4.2 + 1.5 * latent[t][i][6] + e).clamp(0.5, 15.0), 0.5),
    );
    raw_metrics.insert(
        "receivables_turnover".into(),
        make_metric(&|t, i, e| (8.2 + 2.5 * latent[t][i][6] + e).clamp(1.5, 24.0), 0.9),
    );
    raw_metrics.insert(
        "operating_leverage".into(),
        make_metric(&|t, i, e| (2.0 - 0.45 * latent[t][i][6] + e).clamp(0.5, 6.0), 0.3),
    );

    // 8. Analyst Forecasts
    raw_metrics.insert(
        "earnings_surprise".into(),
        make_metric(&|t, i, e| 0.03 + 0.06 * latent[t][i][7] + e, 0.03),
    );
    raw_metrics.insert(
        "earnings_revision".into(),
        make_metric(&|t, i, e| 0.01 + 0.045 * latent[t][i][7] + e, 0.02),
    );
    raw_metrics.insert(
        "rec_change".into(),
        make_metric(&|t, i, e| 0.05 + 0.38 * latent[t][i][7] + e, 0.18),
    );
    raw_metrics.insert(
        "forecast_dispersion".into(),
        make_metric(
            &|t, i, e| (-2.2 - 0.40 * latent[t][i][7] - 0.20 * latent[t][i][2] + e).exp().clamp(0.01, 0.6),
            0.22,
        ),
    );
    raw_metrics.insert(
        "target_price_premium".into(),
        make_metric(&|t, i, e| 0.11 + 0.09 * latent[t][i][7] + 0.03 * latent[t][i][0] + e, 0.045),
    );

    // 9. Investor Activity
    raw_metrics.insert(
        "insider_buying".into(),
        make_metric(&|t, i, e| 0.45 * latent[t][i][8] + e, 0.25),
    );
    raw_metrics.insert(
        "short_interest".into(),
        make_metric(
            &|t, i, e| (-3.2 - 0.45 * latent[t][i][8] - 0.25 * latent[t][i][2] + e).exp().clamp(0.003, 0.28),
            0.25,
        ),
    );
    raw_metrics.insert(
        "inst_ownership_chg".into(),
        make_metric(&|t, i, e| 0.005 + 0.028 * latent[t][i][8] + e, 0.012),
    );
    raw_metrics.insert(
        "turnover_ratio".into(),
        make_metric(&|t, i, e| (-1.6 + 0.32 * latent[t][i][8] + e).exp().clamp(0.03, 1.5), 0.25),
    );
    raw_metrics.insert(
        "abnormal_volume".into(),
        make_metric(&|t, i, e| 0.55 * latent[t][i][8] + 0.20 * latent[t][i][3] + e, 0.30),
    );

    // 10. Size
    let free_float = make_metric(
        &|t, i, e| market_cap[(t, i)] * (0.84 + e).clamp(0.35, 1.0),
        0.08,
    );
    let ev = make_metric(
        &|t, i, e| market_cap[(t, i)] * (1.18 - 0.08 * latent[t][i][2] + e).clamp(0.85, 2.2),
        0.10,
    );
    let sales_size = make_metric(
        &|t, i, e| market_cap[(t, i)] / (0.80 - 0.40 * latent[t][i][0] + e).exp().clamp(0.2, 20.0),
        0.20,
    );
    let total_assets = make_metric(
        &|t, i, e| market_cap[(t, i)] * (1.45 + e).clamp(0.4, 5.0),
        0.25,
    );
    raw_metrics.insert("market_cap".into(), market_cap.clone());
    raw_metrics.insert("free_float_mcap".into(), free_float);
    raw_metrics.insert("enterprise_value".into(), ev);
    raw_metrics.insert("sales_size".into(), sales_size);
    raw_metrics.insert("total_assets".into(), total_assets);

    let mut macro_series = BTreeMap::new();
    macro_series.insert("gdp_growth".into(), gdp_growth);
    macro_series.insert("inflation".into(), inflation);
    macro_series.insert("rate_level".into(), rate_level);
    macro_series.insert("credit_spread".into(), credit_spread);
    macro_series.insert("vix".into(), vix);

    MarketDataset {
        dates,
        tickers,
        names,
        sectors,
        prices,
        returns,
        benchmark_returns,
        market_cap,
        adv_usd,
        raw_metrics,
        macro_series,
        true_regimes: Some(regimes),
    }
}
