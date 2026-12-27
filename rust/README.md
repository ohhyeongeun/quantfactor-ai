# QuantFactor AI — Rust CLI & Portfolio Engine (`quantfactor-rs`)

High-performance native Rust port of the `quantfactor-ai` CLI and multi-factor quantitative portfolio engine.

## Features
- **10 Factor Styles & 50 Signals**: Value (with value-trap guard), Growth (+ GARP), Quality (+ 3M ΔQ trend), Momentum (+ volatility-managed momentum), Dividend (+ payout-ratio cut guard), Low Volatility, Efficiency (+ DuPont decomposition), Analyst Forecasts, Investor Activity, and Size — computed in parallel via `rayon`.
- **11 Factor Weighting & Optimization Methods**: `equal`, `inverse_vol`, `ir_weighted`, `correlation_aware`, `risk_parity` (Spinu CCD), `min_variance` (FISTA projected gradient), `max_sharpe`, `hybrid`, `ml_ridge`, `ml_gbdt` (pure-Rust GBDT), and `rl_adaptive` (bandit/policy-gradient rotator).
- **Dynamic Factor Timing**: `none`, `macro` (4-regime soft centroid classifier), `regime_switching` (Gaussian HMM forward filter), `ts_momentum`, `partial_timing`, and `ai_rotation` (Ridge + GBDT + Bandit ensemble).
- **Portfolio Construction & Rebalancing**: Blending vs Layering, liquidity/concentration/sector/turnover constraints, and `periodic`, `threshold`, `cost_aware`, and `adaptive_rl` rebalancing.
- **Risk Modeling, Stress Lab & Attribution**: EWMA/Ledoit-Wolf covariance, factor risk decomposition ($\Sigma = B\Sigma_F B^T + D$), Factor Crash Guard + TE targeting, 5 historical/hypothetical stress scenarios, reverse stress test, fat-tail Student-$t$ Monte Carlo, factor attribution, and Brinson-Fachler attribution.
- **Zero C/BLAS Dependencies**: Pure Rust dense linear algebra (Cholesky, Jacobi symmetric eigendecomposition, Gaussian elimination) compiling cleanly to a small LTO-stripped native binary.

## Build & Test
```bash
cd rust
cargo test --all-targets
cargo build --release
```

## CLI Usage
```bash
# 10-factor validation analytics, Lasso importance & correlation matrix
./target/release/quantfactor factors

# Multi-factor stock screener + GARP
./target/release/quantfactor screen --factors value,quality,momentum,volatility,growth --top 15

# Walk-forward backtest with Risk Parity + Partial Timing + Crash Guard
./target/release/quantfactor backtest \
  --factors value,quality,momentum,volatility,growth \
  --method risk_parity \
  --timing partial_timing \
  --rebalance cost_aware \
  --cost-bps 15 \
  --export-json report.json

# Parallel leaderboard comparing all 11 weighting strategies
./target/release/quantfactor compare --factors value,quality,momentum,volatility,growth

# Run on custom long-format CSV panel
./target/release/quantfactor backtest --csv path/to/panel.csv --method ml_gbdt --timing ai_rotation
```
