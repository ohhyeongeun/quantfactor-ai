"""Cross-verification and benchmark comparing Python (NumPy) quantfactor-ai vs Rust quantfactor-rs."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from quantfactor.portfolio.optimizers import (
    ewma_covariance,
    ledoit_wolf_covariance,
    max_sharpe_weights,
    minimum_variance_weights,
    optimize_factor_weights,
    risk_contributions,
    risk_parity_weights,
)
from quantfactor.risk.metrics import compute_performance_metrics

RUST_BIN = ROOT / "rust" / "target" / "release" / "quantfactor-rs.exe"
TOL = 1e-6


def verify_math() -> None:
    raw = subprocess.check_output([str(RUST_BIN), "verify-math"], text=True)
    rs = json.loads(raw)

    ret = np.array(rs["returns"], dtype=float)
    py_lw = ledoit_wolf_covariance(ret)
    py_ew = ewma_covariance(ret, decay=0.94)
    mu = np.mean(ret, axis=0)
    py_rp = risk_parity_weights(py_lw, max_weight=0.60)
    py_rc = risk_contributions(py_rp, py_lw)
    py_mvp = minimum_variance_weights(py_lw, max_weight=0.60)
    py_ms = max_sharpe_weights(mu, py_lw, risk_free_monthly=0.025 / 12.0, max_weight=0.60)
    py_hyb = optimize_factor_weights("hybrid", ret, risk_free_annual=0.025, hybrid_alpha=0.5, max_factor_weight=0.60)

    port = 0.5 * ret[:, 0] + 0.5 * ret[:, 1]
    bm = 0.6 * ret[:, 2] + 0.4 * ret[:, 3]
    to = np.array([0.15 + (i % 4) * 0.02 for i in range(60)])
    py_m = compute_performance_metrics(port, bm, to, risk_free_annual=0.025)

    checks = {
        "ledoit_wolf_cov": float(np.max(np.abs(np.array(rs["ledoit_wolf_cov"]) - py_lw))),
        "ewma_cov": float(np.max(np.abs(np.array(rs["ewma_cov"]) - py_ew))),
        "risk_parity_w": float(np.max(np.abs(np.array(rs["risk_parity_w"]) - py_rp))),
        "risk_contrib": float(np.max(np.abs(np.array(rs["risk_contrib"]) - py_rc))),
        "min_variance_w": float(np.max(np.abs(np.array(rs["min_variance_w"]) - py_mvp))),
        "max_sharpe_w": float(np.max(np.abs(np.array(rs["max_sharpe_w"]) - py_ms))),
        "hybrid_w": float(np.max(np.abs(np.array(rs["hybrid_w"]) - py_hyb))),
        "metrics_max_diff": max(abs(rs["metrics"][k] - py_m[k]) for k in rs["metrics"]),
    }

    print("=== Python (NumPy) <-> Rust Cross-Verification ===")
    overall_max = 0.0
    for name, err in checks.items():
        status = "PASS" if err < TOL else "FAIL"
        print(f"  {name:20s}: max_abs_err = {err:.3e} [{status}]")
        overall_max = max(overall_max, err)
        if err >= TOL:
            raise AssertionError(f"{name} exceeded tolerance {TOL}: {err}")
    print(f"Overall max error: {overall_max:.3e} (tolerance={TOL:.1e})")


def benchmark(iters: int = 200) -> None:
    rng = np.random.default_rng(7)
    ret = rng.normal(0.005, 0.03, size=(60, 10))
    print(f"\n=== Benchmark: {iters}x (Ledoit-Wolf + Risk Parity + Max Sharpe, 60x10) ===")

    t0 = time.perf_counter()
    for _ in range(iters):
        lw = ledoit_wolf_covariance(ret)
        mu = np.mean(ret, axis=0)
        _ = risk_parity_weights(lw, max_weight=0.60)
        _ = max_sharpe_weights(mu, lw, risk_free_monthly=0.025 / 12.0, max_weight=0.60)
    py_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    subprocess.check_call([str(RUST_BIN), "bench", str(iters)], stdout=subprocess.DEVNULL)
    rs_sec = time.perf_counter() - t1

    speedup = py_sec / rs_sec if rs_sec > 0 else float("inf")
    print(f"  Python (NumPy) : {py_sec:.3f}s")
    print(f"  Rust (release) : {rs_sec:.3f}s")
    print(f"  Speedup        : {speedup:.1f}x")


if __name__ == "__main__":
    verify_math()
    benchmark(iters=200)
