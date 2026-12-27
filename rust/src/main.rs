use std::env;
use std::process;
use std::time::Instant;

use quantfactor_rs::linalg::Matrix;
use quantfactor_rs::metrics::compute_performance_metrics;
use quantfactor_rs::optimizers::{
    ewma_covariance, ledoit_wolf_covariance, max_sharpe_weights, minimum_variance_weights,
    optimize_factor_weights, risk_contributions, risk_parity_weights,
};

fn fmt_vec(v: &[f64]) -> String {
    let parts: Vec<String> = v.iter().map(|x| format!("{:.12e}", x)).collect();
    format!("[{}]", parts.join(", "))
}

fn fmt_mat(m: &Matrix) -> String {
    let mut rows = Vec::with_capacity(m.rows);
    for r in 0..m.rows {
        let row: Vec<f64> = (0..m.cols).map(|c| m.get(r, c)).collect();
        rows.push(fmt_vec(&row));
    }
    format!("[{}]", rows.join(", "))
}

fn deterministic_returns(t: usize, n: usize) -> Matrix {
    let mut data = Vec::with_capacity(t * n);
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next = || -> f64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let u = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        (u - 0.45) * 0.08
    };
    for r in 0..t {
        let mkt = next() * 0.6;
        for c in 0..n {
            let drift = (c as f64 - 2.0) * 0.002 + (r as f64 % 5.0 - 2.0) * 0.001;
            data.push(mkt + next() + drift);
        }
    }
    Matrix { rows: t, cols: n, data }
}

fn cmd_verify_math() {
    let ret = deterministic_returns(60, 6);
    let lw = ledoit_wolf_covariance(&ret);
    let ew = ewma_covariance(&ret, 0.94);
    let mu = ret.col_means();
    let rp = risk_parity_weights(&lw, None, 0.60, 300, 1e-9);
    let rc = risk_contributions(&rp, &lw);
    let mvp = minimum_variance_weights(&lw, 0.60, 400);
    let ms = max_sharpe_weights(&mu, &lw, 0.025 / 12.0, 0.60, 500);
    let hyb = optimize_factor_weights("hybrid", &ret, 0.025, 0.5, 0.60, false).unwrap();

    let port: Vec<f64> = (0..60).map(|i| ret.get(i, 0) * 0.5 + ret.get(i, 1) * 0.5).collect();
    let bm: Vec<f64> = (0..60).map(|i| ret.get(i, 2) * 0.6 + ret.get(i, 3) * 0.4).collect();
    let to: Vec<f64> = (0..60).map(|i| 0.15 + (i % 4) as f64 * 0.02).collect();
    let m = compute_performance_metrics(&port, &bm, &to, 0.025).unwrap();

    println!("{{");
    println!("  \"returns\": {},", fmt_mat(&ret));
    println!("  \"ledoit_wolf_cov\": {},", fmt_mat(&lw));
    println!("  \"ewma_cov\": {},", fmt_mat(&ew));
    println!("  \"risk_parity_w\": {},", fmt_vec(&rp));
    println!("  \"risk_contrib\": {},", fmt_vec(&rc));
    println!("  \"min_variance_w\": {},", fmt_vec(&mvp));
    println!("  \"max_sharpe_w\": {},", fmt_vec(&ms));
    println!("  \"hybrid_w\": {},", fmt_vec(&hyb));
    println!(
        "  \"metrics\": {{\"total_return\": {}, \"cagr\": {}, \"ann_volatility\": {}, \"sharpe_ratio\": {}, \"sortino_ratio\": {}, \"calmar_ratio\": {}, \"beta\": {}, \"alpha_ann\": {}, \"max_drawdown\": {}, \"var_95_monthly\": {}, \"cvar_95_monthly\": {}, \"information_ratio\": {}}}",
        m.total_return, m.cagr, m.ann_volatility, m.sharpe_ratio, m.sortino_ratio, m.calmar_ratio, m.beta, m.alpha_ann, m.max_drawdown, m.var_95_monthly, m.cvar_95_monthly, m.information_ratio
    );
    println!("}}");
}

fn cmd_bench(iters: usize) {
    let ret = deterministic_returns(60, 10);
    let t0 = Instant::now();
    let mut acc = 0.0_f64;
    for _ in 0..iters {
        let lw = ledoit_wolf_covariance(&ret);
        let mu = ret.col_means();
        let rp = risk_parity_weights(&lw, None, 0.60, 300, 1e-9);
        let ms = max_sharpe_weights(&mu, &lw, 0.025 / 12.0, 0.60, 500);
        acc += rp[0] + ms[0];
    }
    println!(
        "quantfactor-rs bench ({} iters, 60x10): {:.3}s (checksum={:.6})",
        iters,
        t0.elapsed().as_secs_f64(),
        acc
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("verify-math") => cmd_verify_math(),
        Some("bench") => {
            let iters: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(200);
            cmd_bench(iters);
        }
        _ => {
            eprintln!("Usage: quantfactor-rs <verify-math | bench [iters]>");
            process::exit(1);
        }
    }
}
