//! Comprehensive unit & integration test suite matching Python `tests/`.

use std::process::Command;

use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use tempfile::tempdir;

use quantfactor_rs::backtest::{run_backtest, run_strategy_comparison};
use quantfactor_rs::data::{generate_market_dataset, load_custom_csv};
use quantfactor_rs::factors::{
    compute_factor_analytics, compute_factor_correlation, compute_factor_returns, factor_catalog,
    mad_clip, normalize_cross_section, sector_neutralize, winsorize, FactorEngine,
};
use quantfactor_rs::linalg::{dot, eigh_symmetric, mean, spearman_corr, std_dev, Matrix};
use quantfactor_rs::portfolio::{
    apply_portfolio_constraints, correlation_aware_weights, equal_weights, ewma_covariance,
    hybrid_weights, inverse_volatility_weights, ir_weights, ledoit_wolf_covariance,
    max_sharpe_weights, minimum_variance_weights, risk_contributions, risk_parity_weights,
    RebalanceController,
};
use quantfactor_rs::risk::{
    compute_performance_metrics, run_stress_tests, FactorCrashGuard, FactorRiskModel,
};
use quantfactor_rs::timing::{
    apply_partial_timing, ts_momentum_factor_weights, AdaptiveBanditFactorRotator,
    GaussianRegimeModel, GradientBoostedFactorModel, LassoFactorSelector, MacroCycleTimer,
    RidgeFactorPredictor,
};
use quantfactor_rs::types::{BacktestConfig, PortfolioConstraints, FACTOR_STYLES};

fn sample_returns() -> Matrix {
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    let norm = Normal::new(0.005, 1.0).unwrap();
    let scales = [0.02, 0.03, 0.05, 0.015, 0.04];
    let mut m = Matrix::zeros(60, 5);
    for t in 0..60 {
        for j in 0..5 {
            m[(t, j)] = norm.sample(&mut rng) * scales[j];
        }
        m[(t, 1)] += 0.3 * m[(t, 0)];
    }
    m
}

// =========================================================================
// 1. Factors & Preprocessing Tests (matching test_factors.py)
// =========================================================================

#[test]
fn test_preprocessing_methods() {
    let raw = [-100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 500.0];
    let w = winsorize(&raw, 0.1, 0.9);
    let w_min = w.iter().copied().fold(f64::INFINITY, f64::min);
    let w_max = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(w_min > -100.0 && w_max < 500.0);

    let m = mad_clip(&raw, 3.0);
    let m_max = m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(m_max < 50.0);

    let z = normalize_cross_section(&raw, "zscore", 0.025, false).unwrap();
    assert!(mean(&z).abs() < 1e-9);
    assert!((std_dev(&z, 0) - 1.0).abs() < 1e-6);

    let r = normalize_cross_section(&raw, "rank", 0.025, false).unwrap();
    let r_min = r.iter().copied().fold(f64::INFINITY, f64::min);
    let r_max = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!((r_min + 1.0).abs() < 1e-9 && (r_max - 1.0).abs() < 1e-9);

    let mm = normalize_cross_section(&raw, "minmax", 0.025, false).unwrap();
    let mm_min = mm.iter().copied().fold(f64::INFINITY, f64::min);
    let mm_max = mm.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!((mm_min + 1.0).abs() < 1e-9 && (mm_max - 1.0).abs() < 1e-9);
}

#[test]
fn test_sector_neutralization() {
    let scores = [1.0, 2.0, 3.0, 10.0, 12.0, 14.0];
    let sectors: Vec<String> = ["Tech", "Tech", "Tech", "Fin", "Fin", "Fin"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let sn = sector_neutralize(&scores, &sectors);
    assert!(mean(&sn[..3]).abs() < 1e-9);
    assert!(mean(&sn[3..]).abs() < 1e-9);
}

#[test]
fn test_all_10_factors_and_analytics() {
    assert_eq!(FACTOR_STYLES.len(), 10);
    for style in FACTOR_STYLES {
        assert!(factor_catalog(style).is_some());
    }

    let ds = generate_market_dataset(40, 60, 11, 2016);
    let engine = FactorEngine::with_options("zscore", 0.025, true);
    let scores = engine.compute_scores(&ds, None).unwrap();
    assert_eq!(scores.len(), 10);
    for panel in scores.values() {
        assert_eq!((panel.rows, panel.cols), (60, 40));
        assert!(panel.data.iter().all(|v| v.is_finite()));
    }

    let garp = engine.compute_garp_score(&ds).unwrap();
    assert_eq!((garp.rows, garp.cols), (60, 40));

    let dupont = engine.compute_dupont_decomposition(&ds, None).unwrap();
    assert_eq!(dupont.len(), 40);

    let analytics = compute_factor_analytics(&ds, &scores, 0.25);
    assert_eq!(analytics.len(), 10);
    for s in analytics.values() {
        assert!((-1.0..=1.0).contains(&s.ic_mean));
        assert!((0.0..=1.0).contains(&s.hit_rate));
    }

    let ls = compute_factor_returns(&scores, &ds.returns, 0.25, false);
    let (_, corr) = compute_factor_correlation(&ls, None);
    assert_eq!((corr.rows, corr.cols), (10, 10));
    for i in 0..10 {
        assert!((corr[(i, i)] - 1.0).abs() < 1e-6);
    }
}

// =========================================================================
// 2. Optimizers, Constraints & Rebalancing Tests (matching test_optimizers.py)
// =========================================================================

#[test]
fn test_covariance_positive_definite() {
    let x = sample_returns();
    let lw = ledoit_wolf_covariance(&x);
    let ew = ewma_covariance(&x, 0.94);
    assert_eq!((lw.rows, lw.cols), (5, 5));
    let (lw_eigs, _) = eigh_symmetric(&lw);
    let (ew_eigs, _) = eigh_symmetric(&ew);
    assert!(lw_eigs.iter().all(|&e| e > 0.0));
    assert!(ew_eigs.iter().all(|&e| e > 0.0));
}

#[test]
fn test_risk_parity_equalizes_risk_contributions() {
    let x = sample_returns();
    let cov = ledoit_wolf_covariance(&x);
    let w_rp = risk_parity_weights(&cov, None, 1.0, 300, 1e-9);
    let sum_w: f64 = w_rp.iter().sum();
    assert!((sum_w - 1.0).abs() < 1e-6);
    assert!(w_rp.iter().all(|&w| w > 0.0));

    let rc = risk_contributions(&w_rp, &cov);
    for &r in &rc {
        assert!((r - 0.20).abs() < 1e-3, "RC {} not close to 0.20", r);
    }
}

#[test]
fn test_all_optimizers_valid_simplex() {
    let x = sample_returns();
    let cov = ledoit_wolf_covariance(&x);
    let mu: Vec<f64> = (0..5).map(|j| mean(&x.col(j))).collect();

    let candidates = vec![
        equal_weights(5),
        inverse_volatility_weights(&cov, 0.5),
        ir_weights(&mu, &cov, 0.5, 0.02),
        correlation_aware_weights(&mu, &cov, 0.5, 0.5),
        risk_parity_weights(&cov, None, 0.5, 300, 1e-9),
        minimum_variance_weights(&cov, 0.5, 400),
        max_sharpe_weights(&mu, &cov, 0.0, 0.5, 500),
        hybrid_weights(&mu, &cov, 0.5, 0.5),
    ];

    for w in candidates {
        let s: f64 = w.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(w.iter().all(|&v| v >= -1e-9));
        assert!(w.iter().all(|&v| v <= 0.5001));
    }

    let w_eq = equal_weights(5);
    let w_mvp = minimum_variance_weights(&cov, 1.0, 400);
    let var_eq = dot(&w_eq, &cov.matvec(&w_eq));
    let var_mvp = dot(&w_mvp, &cov.matvec(&w_mvp));
    assert!(var_mvp <= var_eq + 1e-8);
}

#[test]
fn test_constraints_and_rebalancing() {
    let raw = [0.40, 0.30, 0.15, 0.10, 0.05];
    let sectors: Vec<String> = ["Tech", "Tech", "Fin", "Health", "Energy"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let adv = [50.0, 50.0, 50.0, 0.1, 50.0];
    let constraints = PortfolioConstraints {
        max_weight: 0.35,
        max_sector_weight: 0.60,
        min_adv_usd: 1.0,
        max_turnover: Some(0.20),
        ..PortfolioConstraints::default()
    };
    let prev = [0.25, 0.25, 0.25, 0.0, 0.25];

    let w = apply_portfolio_constraints(&raw, &sectors, &adv, &constraints, Some(&prev), None);
    let s: f64 = w.iter().sum();
    assert!((s - 1.0).abs() < 1e-6);
    assert_eq!(w[3], 0.0);
    let to: f64 = 0.5 * w.iter().zip(prev.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>();
    assert!(to <= 0.2001);

    for mode in ["periodic", "threshold", "cost_aware", "adaptive_rl"] {
        let ctrl = RebalanceController::new(mode, 1, 0.05, 15.0);
        let (w_exec, to_exec, _) = ctrl.decide(1, &prev, &w, 0.01, 0.18).unwrap();
        let ws: f64 = w_exec.iter().sum();
        assert!((ws - 1.0).abs() < 1e-6);
        assert!(to_exec >= 0.0);
    }
}

// =========================================================================
// 3. Timing, AI Models, Risk Model & Stress Tests (matching test_timing_risk.py)
// =========================================================================

#[test]
fn test_macro_and_hmm_timing() {
    let ds = generate_market_dataset(30, 60, 5, 2016);
    let factors: Vec<String> = ["value", "quality", "momentum", "volatility"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let scores = FactorEngine::default().compute_scores(&ds, Some(&factors)).unwrap();
    let ls = compute_factor_returns(&scores, &ds.returns, 0.25, false);
    let f_cols: Vec<Vec<f64>> = factors.iter().map(|f| ls[f][1..].to_vec()).collect();
    let f_mat = Matrix::from_cols(&f_cols);

    let timer = MacroCycleTimer::new();
    let (reg, probs) = timer.classify(&ds.macro_series, 40);
    assert!(probs.contains_key(&reg));
    let p_sum: f64 = probs.values().sum();
    assert!((p_sum - 1.0).abs() < 1e-3);

    let tilted = timer.tilted_weights(&[0.25; 4], &factors, &probs, 0.5);
    assert!((tilted.iter().sum::<f64>() - 1.0).abs() < 1e-6);

    let hmm = GaussianRegimeModel::new(3);
    let (s_prob, w_hmm) = hmm.fit_and_filter(&ds.benchmark_returns[1..], &f_mat);
    assert!((s_prob.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    assert!((w_hmm.iter().sum::<f64>() - 1.0).abs() < 1e-6);
}

#[test]
fn test_ai_ml_models_and_partial_timing() {
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let nf = Normal::new(0.004, 0.025).unwrap();
    let nm = Normal::new(0.0, 1.0).unwrap();

    let mut f_mat = Matrix::zeros(48, 5);
    let mut m_mat = Matrix::zeros(48, 3);
    for t in 0..48 {
        for j in 0..5 {
            f_mat[(t, j)] = nf.sample(&mut rng);
        }
        for j in 0..3 {
            m_mat[(t, j)] = nm.sample(&mut rng);
        }
    }

    let (_, w_ridge) = RidgeFactorPredictor::new(10.0).fit_predict_weights(&f_mat, Some(&m_mat), 0.55);
    let (_, w_gbdt) = GradientBoostedFactorModel::new(10, 0.12).fit_predict_weights(&f_mat, Some(&m_mat), 0.55);
    let w_ts = ts_momentum_factor_weights(&f_mat, 3, 12, 0.55);
    let w_part = apply_partial_timing(&[0.2; 5], &w_ridge, 0.35, 0.60);

    for w in [&w_ridge, &w_gbdt, &w_ts, &w_part] {
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-6);
        assert!(w.iter().all(|&v| v >= 0.0));
    }

    let target: Vec<f64> = (0..48)
        .map(|t| {
            0.4 * f_mat[(t, 0)] + 0.3 * f_mat[(t, 1)] + 0.2 * f_mat[(t, 3)] + 0.1 * f_mat[(t, 4)]
        })
        .collect();
    let fnames: Vec<String> = ["a", "b", "c", "d", "e"].iter().map(|s| s.to_string()).collect();
    let imp = LassoFactorSelector::default().fit_importance(&f_mat, &target, &fnames);
    assert!((imp.values().sum::<f64>() - 1.0).abs() < 1e-3);

    let mut bandit = AdaptiveBanditFactorRotator::new(5, 1.8, 4.0, 0.002);
    let f_vols: Vec<f64> = (0..5).map(|j| std_dev(&f_mat.col(j), 0)).collect();
    let wb = bandit.step(f_mat.row(47), &f_vols);
    assert!((wb.iter().sum::<f64>() - 1.0).abs() < 1e-6);
}

#[test]
fn test_risk_model_crash_guard_and_stress() {
    let ds = generate_market_dataset(30, 60, 19, 2016);
    let factors: Vec<String> = ["value", "quality", "momentum"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let scores = FactorEngine::default().compute_scores(&ds, Some(&factors)).unwrap();
    let ls = compute_factor_returns(&scores, &ds.returns, 0.25, false);
    let f_cols: Vec<Vec<f64>> = factors.iter().map(|f| ls[f][1..].to_vec()).collect();
    let f_mat = Matrix::from_cols(&f_cols);
    let exp_cols: Vec<Vec<f64>> = factors.iter().map(|f| scores[f].row(59).to_vec()).collect();
    let exp_t = Matrix::from_cols(&exp_cols);

    let w = vec![1.0 / 30.0; 30];
    let cap_last = ds.market_cap.row(59);
    let cap_sum: f64 = cap_last.iter().sum();
    let wb: Vec<f64> = cap_last.iter().map(|&c| c / cap_sum).collect();

    let rm = FactorRiskModel::new(true, 0.94);
    let f_win = f_mat.slice_rows(f_mat.rows - 24, f_mat.rows);
    let r_win = ds.returns.slice_rows(ds.returns.rows - 24, ds.returns.rows);
    let (decomp, port_exp) = rm.estimate_and_decompose(&w, &wb, &exp_t, &f_win, &r_win, &factors);
    assert!(decomp["total_ann_vol"].as_f64().unwrap() > 0.0);
    let sys_share = decomp["systematic_risk_share"].as_f64().unwrap();
    let idio_share = decomp["idiosyncratic_risk_share"].as_f64().unwrap();
    assert!((sys_share + idio_share - 1.0).abs() < 1e-3);

    let guard = FactorCrashGuard::new(1.65, -0.05, None, 0.35);
    let (w_adj, scale) = guard.adjust_weights(&w, &wb, &[-0.04, -0.05, -0.04, -0.03], &f_win, &r_win);
    assert!(scale < 1.0);
    assert!((w_adj.iter().sum::<f64>() - 1.0).abs() < 1e-6);

    let bm_slice = &ds.benchmark_returns[1..];
    let port_plus: Vec<f64> = bm_slice.iter().map(|&r| r + 0.002).collect();
    let metrics = compute_performance_metrics(&port_plus, bm_slice, &vec![0.1; 59], 0.025);
    assert!(metrics.contains_key("sharpe_ratio") && metrics.contains_key("cvar_95_monthly"));

    let stress = run_stress_tests(0.92, &port_exp, bm_slice, -0.15, 2000, 42);
    assert_eq!(stress["scenarios"].as_array().unwrap().len(), 5);
    assert!(stress["reverse_stress_test"]["implied_market_shock"].as_f64().unwrap() < 0.0);
}

// =========================================================================
// 4. Backtest, Strategy Comparison, CSV Loader & CLI Integration Tests
// =========================================================================

#[test]
fn test_walk_forward_backtest_modes() {
    let ds = generate_market_dataset(35, 60, 42, 2016);
    for combo in ["blending", "layering"] {
        for timing in [
            "none",
            "macro",
            "regime_switching",
            "ts_momentum",
            "partial_timing",
            "ai_rotation",
        ] {
            let cfg = BacktestConfig {
                selected_factors: vec![
                    "value".into(),
                    "quality".into(),
                    "momentum".into(),
                    "volatility".into(),
                ],
                weighting_method: "risk_parity".into(),
                combination_mode: combo.into(),
                timing_mode: timing.into(),
                lookback: 18,
                constraints: PortfolioConstraints {
                    top_n: 15,
                    max_weight: 0.12,
                    ..PortfolioConstraints::default()
                },
                ..BacktestConfig::default()
            };
            let res = run_backtest(&ds, &cfg, None).unwrap();
            assert_eq!(res.dates.len(), 42);
            assert!(res.equity_curve.iter().all(|v| v.is_finite()));
            assert!(res.attribution.get("factor_attribution").is_some());
            assert!(res.attribution.get("brinson_attribution").is_some());
            assert!(res.attribution.get("stress_tests").is_some());
            assert!(!res.latest_holdings.is_empty());
        }
    }
}

#[test]
fn test_strategy_comparison_subset() {
    let ds = generate_market_dataset(30, 54, 42, 2016);
    let factors: Vec<String> = ["value", "quality", "momentum"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let methods: Vec<String> = [
        "equal",
        "risk_parity",
        "max_sharpe",
        "ml_ridge",
        "ml_gbdt",
        "rl_adaptive",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let rows = run_strategy_comparison(&ds, Some(&factors), Some(&methods)).unwrap();
    assert_eq!(rows.len(), 6);
    assert!(rows.iter().all(|r| r.metrics.contains_key("sharpe_ratio")));
}

#[test]
fn test_csv_loader() {
    let dir = tempdir().unwrap();
    let csv_file = dir.path().join("sample.csv");
    let mut lines = vec!["date,ticker,sector,close,market_cap,pe,roe".to_string()];
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let norm = Normal::new(0.008, 0.04).unwrap();
    let tickers: Vec<String> = (0..12).map(|i| format!("STK{:02}", i)).collect();
    let mut prices = vec![100.0; 12];
    for m in 1..=36 {
        let yr = 2022 + (m - 1) / 12;
        let mo = (m - 1) % 12 + 1;
        for i in 0..12 {
            prices[i] *= 1.0 + norm.sample(&mut rng);
            lines.push(format!(
                "{:04}-{:02},{},Tech,{:.2},{},{},{:.3}",
                yr,
                mo,
                tickers[i],
                prices[i],
                10 + i * 2,
                12 + i,
                0.1 + i as f64 * 0.01
            ));
        }
    }
    std::fs::write(&csv_file, lines.join("\n")).unwrap();

    let ds = load_custom_csv(&csv_file).unwrap();
    assert_eq!(ds.n_assets(), 12);
    assert_eq!(ds.n_periods(), 36);
    assert!(ds.raw_metrics.contains_key("mom_12_1"));
}

#[test]
fn test_cli_commands() {
    let bin = env!("CARGO_BIN_EXE_quantfactor");
    let dir = tempdir().unwrap();
    let json_out = dir.path().join("report.json");

    let cases: Vec<Vec<String>> = vec![
        vec!["--version".into()],
        vec!["factors".into(), "--assets".into(), "30".into(), "--periods".into(), "48".into()],
        vec!["screen".into(), "--top".into(), "5".into(), "--assets".into(), "30".into(), "--periods".into(), "48".into()],
        vec![
            "backtest".into(),
            "--method".into(),
            "risk_parity".into(),
            "--timing".into(),
            "macro".into(),
            "--assets".into(),
            "30".into(),
            "--periods".into(),
            "48".into(),
            "--export-json".into(),
            json_out.to_string_lossy().to_string(),
        ],
        vec!["compare".into(), "--assets".into(), "30".into(), "--periods".into(), "48".into()],
    ];

    for args in cases {
        let out = Command::new(bin).args(&args).output().unwrap();
        assert!(
            out.status.success(),
            "CLI failed for {:?}\nstdout:\n{}\nstderr:\n{}",
            args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    assert!(json_out.exists());
    let text = std::fs::read_to_string(&json_out).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert!(parsed.get("metrics").is_some());
    assert!(parsed.get("attribution").is_some());
}


// =========================================================================
// Regression tests for Codex review findings on PR #5
// =========================================================================

#[test]
fn test_max_drawdown_includes_initial_loss() {
    // Wealth starts at 1.0, so a first-period loss is a drawdown from the
    // initial peak, not from the post-loss wealth level.
    let port = [-0.20, 0.10, 0.05];
    let bm = [-0.10, 0.05, 0.02];
    let m = compute_performance_metrics(&port, &bm, &[0.0; 3], 0.0);
    assert!((m["max_drawdown"] - (-0.20)).abs() < 1e-9, "{:?}", m["max_drawdown"]);
    assert!((m["benchmark_mdd"] - (-0.10)).abs() < 1e-9, "{:?}", m["benchmark_mdd"]);
}

#[test]
fn test_spearman_average_ranks_for_ties() {
    // Tied x values share the average rank; arbitrary tie ordering would
    // report a spurious perfect correlation here.
    let x = [1.0, 1.0, 2.0, 3.0];
    let y = [1.0, 2.0, 3.0, 4.0];
    let rho = spearman_corr(&x, &y);
    assert!((rho - 0.948683).abs() < 1e-6, "rho={rho}");
}

#[test]
fn test_sector_neutralization_does_not_revive_illiquid() {
    // The only Energy name is illiquid and excluded; sector neutralization
    // toward a benchmark holding Energy must not resurrect it.
    let raw = [0.60, 0.40, 0.0];
    let sectors: Vec<String> = ["Tech", "Fin", "Energy"].iter().map(|s| s.to_string()).collect();
    let adv = [50.0, 50.0, 0.1];
    let constraints = PortfolioConstraints {
        max_weight: 0.80,
        max_sector_weight: 0.80,
        min_adv_usd: 1.0,
        sector_neutral: true,
        max_turnover: None,
        ..PortfolioConstraints::default()
    };
    let bm = [0.40, 0.30, 0.30];
    let w = apply_portfolio_constraints(&raw, &sectors, &adv, &constraints, None, Some(&bm));
    assert_eq!(w[2], 0.0, "illiquid name revived: {w:?}");
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-6);
}

#[test]
fn test_risk_override_bypasses_cost_gate() {
    // A defensive (crash-guard) trade has no expected alpha gain, so the
    // cost gate alone would veto it; the risk override must execute it.
    let ctrl = RebalanceController::new("cost_aware", 1, 0.05, 100.0);
    let cur = [1.0, 0.0];
    let target = [0.5, 0.5];
    let (w, to, did) = ctrl.decide(1, &cur, &target, 0.0, 0.18).unwrap();
    assert!(!did && to == 0.0 && w == cur.to_vec());
    let (w, to, did) = ctrl
        .decide_with_risk_override(1, &cur, &target, 0.0, 0.18, true)
        .unwrap();
    assert!(did && (to - 0.5).abs() < 1e-12 && w == target.to_vec());
}

#[test]
fn test_csv_loader_no_prelisting_backfill() {
    // BBB lists in month 3: earlier prices must stay NaN (no look-ahead
    // backfill from the first traded price) and returns start after listing.
    let dir = tempdir().unwrap();
    let csv_file = dir.path().join("listing.csv");
    let csv = "\
date,ticker,sector,close,market_cap,adv_usd
2024-01,AAA,Tech,100,10,50
2024-02,AAA,Tech,110,10,50
2024-03,AAA,Tech,121,10,50
2024-04,AAA,Tech,133.1,10,50
2024-03,BBB,Tech,50,10,50
2024-04,BBB,Tech,55,10,50
";
    std::fs::write(&csv_file, csv).unwrap();
    let ds = load_custom_csv(&csv_file).unwrap();
    let bbb = ds.tickers.iter().position(|t| t == "BBB").unwrap();
    assert!(ds.prices[(0, bbb)].is_nan() && ds.prices[(1, bbb)].is_nan());
    assert_eq!(ds.prices[(2, bbb)], 50.0);
    assert_eq!(ds.returns[(2, bbb)], 0.0);
    assert!((ds.returns[(3, bbb)] - 0.10).abs() < 1e-12);
}
