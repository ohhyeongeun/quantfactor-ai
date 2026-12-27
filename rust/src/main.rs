//! Benchmark CLI for `quantfactor-rs` Spinu Risk Parity CCD + Capped Simplex Projection.

use quantfactor_rs::{project_capped_simplex, risk_parity_ccd};
use std::time::Instant;

fn main() {
    let n = 10usize;
    let mut cov = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let vol_i = 0.10 + 0.02 * i as f64;
            let vol_j = 0.10 + 0.02 * j as f64;
            let corr = if i == j { 1.0 } else { 0.25 };
            cov[i * n + j] = vol_i * vol_j * corr;
        }
    }

    let iters = 10_000usize;
    let t0 = Instant::now();
    let mut checksum = 0.0_f64;
    for k in 0..iters {
        cov[0] = 0.01 + (k % 10) as f64 * 0.0005;
        let w = risk_parity_ccd(&cov, n, 200, 1e-10);
        let wp = project_capped_simplex(&w, 0.02, 0.30, 1.0);
        checksum += wp[0];
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "quantfactor-rs: {iters} 10-factor Risk Parity + Simplex solves in {dt:.4}s ({:.0} solves/s) | checksum={checksum:.4}",
        iters as f64 / dt.max(1e-6)
    );
}
