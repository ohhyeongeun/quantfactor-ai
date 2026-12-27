//! Zero-look-ahead Walk-Forward Multi-Factor Backtesting Engine.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::factors::{compute_factor_returns, FactorEngine};
use crate::linalg::{argsort_desc, dot, round_dp, std_dev, Matrix};
use crate::portfolio::{
    construct_blended_portfolio, construct_layered_portfolio, optimize_factor_weights,
    project_capped_simplex, RebalanceController,
};
use crate::risk::{
    compute_brinson_attribution, compute_factor_attribution, compute_performance_metrics,
    run_stress_tests, FactorCrashGuard, FactorRiskModel,
};
use crate::timing::{
    apply_partial_timing, ts_momentum_factor_weights, AdaptiveBanditFactorRotator,
    GaussianRegimeModel, GradientBoostedFactorModel, MacroCycleTimer, RidgeFactorPredictor,
};
use crate::types::{BacktestConfig, BacktestResult, HoldingRow, MarketDataset};

fn macro_matrix(dataset: &MarketDataset) -> Matrix {
    let keys = ["gdp_growth", "inflation", "rate_level", "credit_spread", "vix"];
    let cols: Vec<Vec<f64>> = keys
        .iter()
        .filter_map(|&k| dataset.macro_series.get(k).cloned())
        .collect();
    if cols.is_empty() {
        Matrix::zeros(dataset.n_periods(), 1)
    } else {
        Matrix::from_cols(&cols)
    }
}

/// Execute a strict walk-forward multi-factor portfolio backtest with zero look-ahead bias.
pub fn run_backtest(
    dataset: &MarketDataset,
    config: &BacktestConfig,
    precomputed_scores: Option<&BTreeMap<String, Matrix>>,
) -> Result<BacktestResult, String> {
    let factors = config.selected_factors.clone();
    if factors.is_empty() {
        return Err("At least one factor must be selected.".into());
    }

    let t_len = dataset.n_periods();
    let n_len = dataset.n_assets();
    let k = factors.len();
    if t_len < 10 {
        return Err(format!("Insufficient periods ({}) for backtest.", t_len));
    }
    let lookback = config.lookback.max(6).min(t_len.saturating_sub(4));

    // 1. Compute standardized factor score panels
    let owned_scores;
    let factor_scores: BTreeMap<String, &Matrix> = match precomputed_scores {
        Some(pre) if factors.iter().all(|f| pre.contains_key(f)) => {
            factors.iter().map(|f| (f.clone(), &pre[f])).collect()
        }
        _ => {
            let f_engine = FactorEngine::with_options(
                &config.normalization,
                config.winsor_pct,
                config.constraints.sector_neutral,
            );
            owned_scores = f_engine.compute_scores(dataset, Some(&factors))?;
            factors.iter().map(|f| (f.clone(), &owned_scores[f])).collect()
        }
    };

    // 2. Historical factor mimicking returns (L/S)
    let scores_owned_map: BTreeMap<String, Matrix> = factor_scores
        .iter()
        .map(|(k, &v)| (k.clone(), v.clone()))
        .collect();
    let ls_factor_returns =
        compute_factor_returns(&scores_owned_map, &dataset.returns, 0.25, false);
    let f_cols: Vec<Vec<f64>> = factors
        .iter()
        .map(|f| ls_factor_returns[f].clone())
        .collect();
    let f_mat = Matrix::from_cols(&f_cols); // (T, K)
    let m_mat = macro_matrix(dataset); // (T, M)

    // Cap-weighted benchmark weights per period
    let mut cap_weights = Matrix::zeros(t_len, n_len);
    for t in 0..t_len {
        let s: f64 = dataset.market_cap.row(t).iter().sum::<f64>().max(1e-8);
        for i in 0..n_len {
            cap_weights[(t, i)] = dataset.market_cap[(t, i)] / s;
        }
    }

    let macro_timer = MacroCycleTimer::new();
    let hmm_model = GaussianRegimeModel::new(3);
    let ridge_model = RidgeFactorPredictor::new(12.0);
    let gbdt_model = GradientBoostedFactorModel::new(16, 0.12);
    let mut bandit = AdaptiveBanditFactorRotator::new(k, 1.8, 4.0, 0.002);
    let rebalancer = RebalanceController::new(
        &config.rebalance_mode,
        config.rebalance_freq,
        config.drift_threshold,
        config.transaction_cost_bps,
    );
    let crash_guard = FactorCrashGuard::new(1.65, -0.10, config.target_te, 0.35);
    let risk_model = FactorRiskModel::new(true, 0.94);

    let eval_indices: Vec<usize> = (lookback..t_len).collect();
    let t_eval = eval_indices.len();

    let mut port_rets = vec![0.0; t_eval];
    let mut gross_rets = vec![0.0; t_eval];
    let mut bm_rets = vec![0.0; t_eval];
    let mut turnovers = vec![0.0; t_eval];
    let mut weights_hist = Matrix::zeros(t_eval, n_len);
    let mut bm_weights_hist = Matrix::zeros(t_eval, n_len);
    let mut fw_hist: BTreeMap<String, Vec<f64>> = factors
        .iter()
        .map(|f| (f.clone(), Vec::with_capacity(t_eval)))
        .collect();
    let mut regime_hist = Vec::with_capacity(t_eval);
    let mut crash_scale_hist = Vec::with_capacity(t_eval);

    let cost_rate = config.transaction_cost_bps / 10000.0;
    let mut cur_weights: Option<Vec<f64>> = None;
    let mut realized_port_list: Vec<f64> = Vec::with_capacity(t_eval);

    for (step, &t) in eval_indices.iter().enumerate() {
        let w_start = t.saturating_sub(lookback).max(1);
        let f_win = f_mat.slice_rows(w_start, t);
        let r_win = dataset.returns.slice_rows(w_start, t);
        let bm_win = &dataset.benchmark_returns[w_start..t];
        let m_win = m_mat.slice_rows(w_start, t);

        let (regime_label, regime_probs) = macro_timer.classify(&dataset.macro_series, t - 1);
        regime_hist.push(regime_label);

        let vol_start = f_win.rows.saturating_sub(12);
        let f_vols_recent: Vec<f64> = (0..k)
            .map(|j| {
                let col: Vec<f64> = (vol_start..f_win.rows).map(|r| f_win[(r, j)]).collect();
                std_dev(&col, 0) + 1e-6
            })
            .collect();
        let bandit_w = bandit.step(f_mat.row(t - 1), &f_vols_recent);

        // A. Base strategic factor weights
        let base_fw = match config.weighting_method.as_str() {
            "ml_ridge" => ridge_model.fit_predict_weights(&f_win, Some(&m_win), 0.55).1,
            "ml_gbdt" => gbdt_model.fit_predict_weights(&f_win, Some(&m_win), 0.55).1,
            "rl_adaptive" => bandit_w.clone(),
            method => optimize_factor_weights(
                method,
                &f_win,
                config.risk_free_rate,
                config.hybrid_alpha,
                0.60,
                false,
            )?,
        };

        // B. Dynamic factor timing overlay
        let mut fw = match config.timing_mode.as_str() {
            "none" => base_fw,
            "macro" => macro_timer.tilted_weights(&base_fw, &factors, &regime_probs, config.timing_tilt),
            "regime_switching" => {
                let (_, hmm_w) = hmm_model.fit_and_filter(bm_win, &f_win);
                apply_partial_timing(&base_fw, &hmm_w, config.timing_tilt, 0.60)
            }
            "ts_momentum" => {
                let ts_w = ts_momentum_factor_weights(&f_win, 3, 12, 0.55);
                apply_partial_timing(&base_fw, &ts_w, config.timing_tilt, 0.60)
            }
            "partial_timing" => {
                let macro_w = macro_timer.tilted_weights(&base_fw, &factors, &regime_probs, 0.6);
                let ts_w = ts_momentum_factor_weights(&f_win, 3, 12, 0.55);
                let tactical: Vec<f64> = macro_w
                    .iter()
                    .zip(ts_w.iter())
                    .map(|(&a, &b)| 0.5 * a + 0.5 * b)
                    .collect();
                apply_partial_timing(&base_fw, &tactical, config.timing_tilt, 0.60)
            }
            "ai_rotation" => {
                let (_, ridge_w) = ridge_model.fit_predict_weights(&f_win, Some(&m_win), 0.55);
                let (_, gbdt_w) = gbdt_model.fit_predict_weights(&f_win, Some(&m_win), 0.55);
                let ai_ens: Vec<f64> = (0..k)
                    .map(|i| 0.40 * ridge_w[i] + 0.35 * gbdt_w[i] + 0.25 * bandit_w[i])
                    .collect();
                apply_partial_timing(&base_fw, &ai_ens, config.timing_tilt.max(0.50), 0.60)
            }
            other => return Err(format!("Unknown timing mode: {}", other)),
        };

        fw = project_capped_simplex(&fw, 0.0, 0.70, 1.0);
        let mut fw_dict = BTreeMap::new();
        for (i, f) in factors.iter().enumerate() {
            fw_dict.insert(f.clone(), fw[i]);
            fw_hist.get_mut(f).unwrap().push(round_dp(fw[i], 4));
        }

        // C. Construct target stock portfolio using scores at t-1
        let scores_prev: BTreeMap<String, Vec<f64>> = factors
            .iter()
            .map(|f| (f.clone(), factor_scores[f].row(t - 1).to_vec()))
            .collect();
        let bm_w_prev = cap_weights.row(t - 1);

        let mut target_w = if config.combination_mode == "layering" {
            construct_layered_portfolio(
                &scores_prev,
                &fw_dict,
                &r_win,
                &dataset.sectors,
                dataset.adv_usd.row(t - 1),
                &config.constraints,
                cur_weights.as_deref(),
                Some(bm_w_prev),
            )
        } else {
            construct_blended_portfolio(
                &scores_prev,
                &fw_dict,
                &r_win,
                &dataset.sectors,
                dataset.adv_usd.row(t - 1),
                &config.constraints,
                &config.weighting_method,
                config.hybrid_alpha,
                cur_weights.as_deref(),
                Some(bm_w_prev),
            )
        };

        // D. Factor Crash Protection & Ex-ante Tracking Error control
        let c_scale = if config.crash_protection {
            let (adj_w, sc) = crash_guard.adjust_weights(
                &target_w,
                bm_w_prev,
                &realized_port_list,
                &f_win,
                &r_win,
            );
            target_w = adj_w;
            sc
        } else {
            1.0
        };
        crash_scale_hist.push(c_scale);

        // E. Rebalance decision
        let (exec_w, to) = match &cur_weights {
            None => (target_w.clone(), 0.0),
            Some(cw) => {
                let mut comp_score = vec![0.0; n_len];
                for f in &factors {
                    let w_f = fw_dict[f];
                    let sc = &scores_prev[f];
                    for i in 0..n_len {
                        comp_score[i] += w_f * sc[i];
                    }
                }
                let diff_dot: f64 = (0..n_len)
                    .map(|i| (target_w[i] - cw[i]) * comp_score[i])
                    .sum();
                let alpha_gain = diff_dot.max(0.0) * 0.004;
                let mkt_vol = if bm_win.len() >= 3 {
                    let s = bm_win.len().saturating_sub(6);
                    std_dev(&bm_win[s..], 0) * 12.0_f64.sqrt()
                } else {
                    0.16
                };
                // Crash-guard de-risking (c_scale < 1) is a risk override:
                // the cost gate must not veto defensive trades.
                let (ew, turnover, _) = rebalancer.decide_with_risk_override(
                    step,
                    cw,
                    &target_w,
                    alpha_gain,
                    mkt_vol,
                    c_scale < 0.999,
                )?;
                (ew, turnover)
            }
        };

        // F. Realize month-t returns and update drifted weights
        let r_t = dataset.returns.row(t);
        let g_ret = dot(&exec_w, r_t);
        let t_cost = 2.0 * cost_rate * to;
        let net_ret = g_ret - t_cost;

        gross_rets[step] = g_ret;
        port_rets[step] = net_ret;
        bm_rets[step] = dataset.benchmark_returns[t];
        turnovers[step] = to;
        weights_hist.row_mut(step).copy_from_slice(&exec_w);
        bm_weights_hist.row_mut(step).copy_from_slice(bm_w_prev);
        realized_port_list.push(net_ret);

        let mut drifted: Vec<f64> = (0..n_len).map(|i| exec_w[i] * (1.0 + r_t[i])).collect();
        let s_drift: f64 = drifted.iter().sum();
        if s_drift > 1e-12 {
            for d in &mut drifted {
                *d /= s_drift;
            }
            cur_weights = Some(drifted);
        } else {
            cur_weights = Some(exec_w);
        }
    }

    // 3. Equity curves & drawdowns
    let mut equity_curve = Vec::with_capacity(t_eval);
    let mut benchmark_curve = Vec::with_capacity(t_eval);
    let mut drawdowns = Vec::with_capacity(t_eval);
    let mut eq = 1.0;
    let mut bmq = 1.0;
    let mut peak = 1.0_f64;
    for i in 0..t_eval {
        eq *= 1.0 + port_rets[i];
        bmq *= 1.0 + bm_rets[i];
        if eq > peak {
            peak = eq;
        }
        equity_curve.push(eq);
        benchmark_curve.push(bmq);
        drawdowns.push(eq / peak - 1.0);
    }

    // 4. Performance metrics, risk model decomposition, attribution & stress tests
    let metrics = compute_performance_metrics(
        &port_rets,
        &bm_rets,
        &turnovers,
        config.risk_free_rate,
    );

    let eval_scores_lagged: BTreeMap<String, Matrix> = factors
        .iter()
        .map(|f| (f.clone(), factor_scores[f].slice_rows(lookback - 1, t_len - 1)))
        .collect();
    let eval_f_returns: BTreeMap<String, Vec<f64>> = factors
        .iter()
        .map(|f| (f.clone(), ls_factor_returns[f][lookback..t_len].to_vec()))
        .collect();

    let factor_attr = compute_factor_attribution(
        &port_rets,
        &bm_rets,
        &weights_hist,
        &bm_weights_hist,
        &eval_scores_lagged,
        &eval_f_returns,
        &factors,
    );
    let brinson_attr = compute_brinson_attribution(
        &weights_hist,
        &bm_weights_hist,
        &dataset.returns.slice_rows(lookback, t_len),
        &dataset.sectors,
    );

    // Latest period factor risk decomposition & stress tests
    let latest_exp_cols: Vec<Vec<f64>> = factors
        .iter()
        .map(|f| factor_scores[f].row(t_len - 1).to_vec())
        .collect();
    let latest_exposures = Matrix::from_cols(&latest_exp_cols); // (N, K)
    let rm_start = t_len.saturating_sub(36).max(1);
    let (risk_decomp, port_factor_exps) = risk_model.estimate_and_decompose(
        weights_hist.row(t_eval - 1),
        bm_weights_hist.row(t_eval - 1),
        &latest_exposures,
        &f_mat.slice_rows(rm_start, t_len),
        &dataset.returns.slice_rows(rm_start, t_len),
        &factors,
    );
    let stress = run_stress_tests(
        *metrics.get("beta").unwrap_or(&1.0),
        &port_factor_exps,
        &port_rets,
        -0.15,
        2000,
        42,
    );

    // Latest holdings table
    let latest_w = weights_hist.row(t_eval - 1);
    let mut latest_comp = vec![0.0; n_len];
    for f in &factors {
        let fw_last = *fw_hist[f].last().unwrap_or(&0.0);
        let sc_last = factor_scores[f].row(t_len - 1);
        for i in 0..n_len {
            latest_comp[i] += fw_last * sc_last[i];
        }
    }
    let order = argsort_desc(latest_w);
    let mut holdings = Vec::new();
    for idx in order {
        if latest_w[idx] < 1e-4 {
            continue;
        }
        let mut f_map = BTreeMap::new();
        for f in &factors {
            f_map.insert(f.clone(), round_dp(factor_scores[f][(t_len - 1, idx)], 2));
        }
        holdings.push(HoldingRow {
            ticker: dataset.tickers[idx].clone(),
            name: dataset.names[idx].clone(),
            sector: dataset.sectors[idx].clone(),
            weight: round_dp(latest_w[idx], 4),
            composite_score: round_dp(latest_comp[idx], 3),
            market_cap_b: round_dp(dataset.market_cap[(t_len - 1, idx)], 2),
            adv_m: round_dp(dataset.adv_usd[(t_len - 1, idx)], 2),
            factor_scores: f_map,
        });
    }

    Ok(BacktestResult {
        config: config.clone(),
        dates: dataset.dates[lookback..t_len].to_vec(),
        portfolio_returns: port_rets,
        gross_returns: gross_rets,
        benchmark_returns: bm_rets,
        equity_curve,
        benchmark_curve,
        drawdowns,
        turnovers,
        weights_history: weights_hist,
        factor_weights_history: fw_hist,
        regime_history: regime_hist,
        crash_scale_history: crash_scale_hist,
        metrics,
        attribution: json!({
            "factor_attribution": factor_attr,
            "brinson_attribution": brinson_attr,
            "risk_decomposition": risk_decomp,
            "stress_tests": stress,
        }),
        latest_holdings: holdings,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyComparisonRow {
    pub method: String,
    pub timing_mode: String,
    pub metrics: BTreeMap<String, f64>,
    pub latest_factor_weights: BTreeMap<String, f64>,
    pub equity_curve: Vec<f64>,
    pub dates: Vec<String>,
}

/// Benchmark multiple weighting & AI rotation methods side-by-side in parallel using Rayon.
pub fn run_strategy_comparison(
    dataset: &MarketDataset,
    selected_factors: Option<&[String]>,
    methods: Option<&[String]>,
) -> Result<Vec<StrategyComparisonRow>, String> {
    let factors: Vec<String> = match selected_factors {
        Some(f) => f.to_vec(),
        None => vec![
            "value".into(),
            "quality".into(),
            "momentum".into(),
            "volatility".into(),
            "growth".into(),
        ],
    };
    let method_list: Vec<String> = match methods {
        Some(m) => m.to_vec(),
        None => vec![
            "equal".into(),
            "inverse_vol".into(),
            "ir_weighted".into(),
            "correlation_aware".into(),
            "risk_parity".into(),
            "min_variance".into(),
            "max_sharpe".into(),
            "hybrid".into(),
            "ml_ridge".into(),
            "ml_gbdt".into(),
            "rl_adaptive".into(),
        ],
    };

    let precomputed = FactorEngine::default().compute_scores(dataset, Some(&factors))?;

    method_list
        .par_iter()
        .map(|m| {
            let timing = if matches!(m.as_str(), "ml_ridge" | "ml_gbdt" | "rl_adaptive") {
                "ai_rotation"
            } else {
                "none"
            };
            let cfg = BacktestConfig {
                selected_factors: factors.clone(),
                weighting_method: m.clone(),
                timing_mode: timing.into(),
                crash_protection: true,
                ..BacktestConfig::default()
            };
            let res = run_backtest(dataset, &cfg, Some(&precomputed))?;
            let latest_fw: BTreeMap<String, f64> = factors
                .iter()
                .map(|f| (f.clone(), *res.factor_weights_history[f].last().unwrap_or(&0.0)))
                .collect();
            let eq: Vec<f64> = res.equity_curve.iter().map(|&x| round_dp(x, 4)).collect();
            Ok(StrategyComparisonRow {
                method: m.clone(),
                timing_mode: timing.into(),
                metrics: res.metrics,
                latest_factor_weights: latest_fw,
                equity_curve: eq,
                dates: res.dates,
            })
        })
        .collect()
}
