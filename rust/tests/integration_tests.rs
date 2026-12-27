use quantfactor_rs::linalg::Matrix;
use quantfactor_rs::metrics::compute_performance_metrics;
use quantfactor_rs::optimizers::{
    ewma_covariance, ledoit_wolf_covariance, max_sharpe_weights, minimum_variance_weights,
    optimize_factor_weights, project_capped_simplex, risk_contributions, risk_parity_weights,
};

#[test]
fn test_simplex_projection_constraints() {
    let w = project_capped_simplex(&[0.9, 0.4, -0.2, 0.1], 0.05, 0.50, 1.0);
    let sum: f64 = w.iter().sum();
    assert!((sum - 1.0).abs() < 1e-9);
    for &x in &w {
        assert!(x >= 0.05 - 1e-9 && x <= 0.50 + 1e-9);
    }
}

#[test]
fn test_covariance_and_optimizers() {
    let rows = vec![
        vec![0.02, 0.01, -0.01, 0.03],
        vec![-0.01, 0.02, 0.01, -0.02],
        vec![0.03, -0.01, 0.02, 0.01],
        vec![0.01, 0.01, 0.00, 0.02],
        vec![-0.02, 0.00, 0.03, -0.01],
        vec![0.02, 0.02, -0.01, 0.01],
    ];
    let ret = Matrix::from_rows(&rows);
    let lw = ledoit_wolf_covariance(&ret);
    let ew = ewma_covariance(&ret, 0.94);
    assert_eq!(lw.rows, 4);
    assert_eq!(ew.rows, 4);

    let rp = risk_parity_weights(&lw, None, 1.0, 300, 1e-9);
    let rc = risk_contributions(&rp, &lw);
    for &r in &rc {
        assert!((r - 0.25).abs() < 1e-3, "RC={} should be ~0.25", r);
    }

    let mu = ret.col_means();
    let mvp = minimum_variance_weights(&lw, 0.60, 400);
    let ms = max_sharpe_weights(&mu, &lw, 0.002, 0.60, 500);
    assert!((mvp.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    assert!((ms.iter().sum::<f64>() - 1.0).abs() < 1e-6);

    for m in ["equal", "inverse_vol", "ir_weighted", "correlation_aware", "risk_parity", "min_variance", "max_sharpe", "hybrid"] {
        let w = optimize_factor_weights(m, &ret, 0.025, 0.5, 0.60, false).unwrap();
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-6, "method {} sum != 1", m);
    }
}

#[test]
fn test_performance_metrics() {
    let port = [0.02, -0.01, 0.03, 0.01, -0.02, 0.04, 0.015, 0.005, -0.005, 0.02, 0.01, 0.025];
    let bm = [0.01, -0.015, 0.02, 0.005, -0.025, 0.03, 0.01, 0.0, -0.01, 0.015, 0.005, 0.02];
    let to = [0.15; 12];
    let m = compute_performance_metrics(&port, &bm, &to, 0.025).unwrap();
    assert!(m.total_return > m.benchmark_total_return);
    assert!(m.sharpe_ratio > 0.0);
    assert!(m.max_drawdown <= 0.0);
}
