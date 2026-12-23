# QuantFactor AI

**Open-Source AI Quant Multi-Factor Portfolio Engine, CLI Program & Interactive Web Studio**

> **AI 퀀트 멀티 팩터 포트폴리오 운용 엔진 · CLI 프로그램 · 인터랙티브 웹 스튜디오**  
> 10대 팩터 스타일(50개 싱글 팩터 시그널), 리스크 패리티/최소분산/최대샤프/AI·ML·RL 최적화, 거시·국면전환(HMM)·AI 동적 팩터 타이밍, 팩터 리스크 모델링, 스트레스 테스트, 팩터·브린슨 성과기여도 분석까지 하나의 오픈소스 프레임워크로 구현했습니다.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20Studio-009688.svg)](https://fastapi.tiangolo.com/)

---

## Core Architecture & Features

### 1. 10 Factor Styles & 50 Single-Factor Signals (`quantfactor.factors`)
| # | Factor Style | Single-Factor Signals | Domain Enhancements |
|---|---|---|---|
| 1 | **Value (가치)** | P/E, P/B, P/S, P/CF, EV/EBITDA | Value-Trap avoidance via bottom-quality penalty |
| 2 | **Growth (성장)** | Sales, Operating Income, Net Income, EPS, ROE Growth | GARP (Growth at a Reasonable Price) composite |
| 3 | **Quality (퀄리티)** | ROE, ROA, Debt/Equity, Earnings Quality (CFO/NI), Earnings Variability | Dynamic Quality Improvement Trend ($\Delta Q_{i,t}$) |
| 4 | **Momentum (모멘텀)** | 12-1M Price, Sales, Earnings, Revision Momentum, RSI | Volatility-Managed Momentum for crash mitigation |
| 5 | **Dividend (배당)** | Yield, Growth, Coverage, FCF-to-Dividend | Dividend-Cut Risk penalty for extreme payout ratios |
| 6 | **Low Volatility (저변동성)** | Historical Vol, Idiosyncratic Vol (IVOL), Downside Vol, Beta, Rolling MDD | Low-Volatility Anomaly & defensive tilt |
| 7 | **Efficiency (효율성)** | Asset/Inventory/Receivables Turnover, Working Capital, Operating Leverage | DuPont ROE Decomposition |
| 8 | **Analyst Forecasts (애널리스트 예측)** | Earnings Surprise (SUE), Revisions, Rec Changes, Dispersion, Target Price Premium | Post-Earnings Announcement Drift (PEAD) |
| 9 | **Investor Activity (투자자 활동)** | Insider Buying, Short Interest (inv), Institutional Flow, Turnover, Abnormal Volume | Smart-Money flow signals |
| 10 | **Size (규모)** | Market Cap, Free Float Cap, Enterprise Value, Sales Size, Total Assets | Liquidity (ADV) constrained small-cap capture |

- **Preprocessing**: Winsorization, MAD outlier clipping, Z-score / Rank Percentile / Min-Max normalization, and intra-sector neutralization.
- **Validation Analytics**: Pearson IC, Spearman Rank IC, IC-IR, $t$-stat, Hit Rate, Long-Short Sharpe, Information Ratio ($IR = IC \times \sqrt{BR}$), Turnover, Cross-Factor Correlation Matrix, and Lasso L1 Feature Importance.

### 2. Multi-Factor Combination, Optimization & Rebalancing (`quantfactor.portfolio`)
- **Covariance Estimators**: Ledoit-Wolf Constant-Correlation Shrinkage & EWMA Dynamic Covariance.
- **11 Factor Weighting & Optimization Methods**:
  - `equal` (1/N Equal Weight)
  - `inverse_vol` (Volatility-Weighted)
  - `ir_weighted` (Information Ratio Weighted)
  - `correlation_aware` (Correlation-Penalized Optimization)
  - `risk_parity` (Full Equal Risk Contribution via Spinu Cyclical Coordinate Descent)
  - `min_variance` (Long-Only Minimum Variance Portfolio via Accelerated Projected Gradient)
  - `max_sharpe` (Shrinkage-Stabilized Tangency Portfolio)
  - `hybrid` (Factor-Return + Risk-Parity Blend)
  - `ml_ridge` (Multi-Output L2 Ridge Factor Predictor)
  - `ml_gbdt` (Pure-NumPy Gradient Boosted Decision Trees)
  - `rl_adaptive` (RL-Inspired Policy-Gradient / Bandit IR Maximizer)
- **Construction Modes**: **Factor Blending** (integrated security score) vs **Factor Layering** (portfolio of factor sleeves).
- **Practical Constraints**: Single-stock concentration caps, sector caps / sector neutralization, minimum liquidity (ADV) filter, and turnover caps.
- **Rebalancing**: Periodic, Threshold Drift Band, Transaction-Cost Optimized, and Adaptive Dynamic Band (RL-style volatility-scaled no-trade zone).

### 3. Dynamic Factor Timing & AI Rotation (`quantfactor.timing`)
- **Macro Business Cycle Timing**: Soft probability classification across Recovery, Expansion, Slowdown, and Contraction regimes.
- **Gaussian Markov Regime-Switching Model (HMM)**: Forward-filtered state probabilities (zero look-ahead) with state-conditional factor allocation.
- **Time-Series Factor Momentum & Partial Timing**: Blends strategic core weights with bounded tactical tilts to manage timing error and turnover.
- **AI Ensemble Rotation**: Combines Ridge, GBDT, and Adaptive Bandit signals dynamically.

### 4. Factor Risk Modeling, Stress Testing & Attribution (`quantfactor.risk`)
- **Factor Risk Decomposition**: $\Sigma = B\Sigma_F B^T + D$ separating systematic factor variance from idiosyncratic risk and ex-ante tracking error.
- **Factor Crash Guard**: Dynamic active-risk scaling triggered by factor volatility spikes, portfolio drawdown breaches, or ex-ante TE targets.
- **Metrics Suite**: CAGR, Volatility, Sharpe, Sortino, Treynor, Calmar, Information Ratio, Tracking Error, CAPM Alpha/Beta, MDD, VaR/CVaR (95% & 99%), Upside/Downside Capture.
- **Multi-Scenario Stress Lab**: 2008 GFC, 2020 COVID Shock, 2022 Rate Hike, Momentum Crash, Liquidity Freeze, Reverse Stress Test, and Fat-Tail Student-$t$ Monte Carlo.
- **Performance Attribution**: Look-ahead-free lagged Factor Attribution + Brinson-Fachler Sector Allocation / Security Selection / Interaction Attribution.

---

## Quick Start

### Installation
```bash
git clone https://github.com/ohhyeongeun/quantfactor-ai.git
cd quantfactor-ai
pip install -e ".[dev]"
```

> Pure-NumPy quantitative core — installs in seconds on Python 3.10–3.14 without heavy C-compiler build issues.

### 1. Launch Interactive Web Studio & REST API
```bash
quantfactor serve --host 127.0.0.1 --port 8000
```
- **Web Dashboard**: `http://127.0.0.1:8000`
- **Swagger / OpenAPI Docs**: `http://127.0.0.1:8000/docs`
- Supports uploading your own equity panel CSV directly in the browser (`5. Factor Screener & CSV Lab`).

### 2. CLI Program Usage
```bash
# Analyze all 10 factor styles (IC, IR, Sharpe, Correlations, Lasso AI Importance)
quantfactor factors

# Screen top-ranked stocks across chosen factors + GARP
quantfactor screen --factors value,quality,momentum,volatility,growth --top 15

# Run a walk-forward backtest with Risk Parity + Partial Timing + Crash Guard
quantfactor backtest \
  --factors value,quality,momentum,volatility,growth \
  --method risk_parity \
  --timing partial_timing \
  --rebalance cost_aware \
  --cost-bps 15 \
  --export-json report.json

# Benchmark all 11 static, risk-based, ML, and RL weighting methods side-by-side
quantfactor compare --factors value,quality,momentum,volatility,growth

# Use your own custom CSV market dataset
quantfactor backtest --csv path/to/panel.csv --method ml_gbdt --timing ai_rotation
```

### 3. Python Library Usage
```python
from quantfactor import (
    BacktestConfig,
    PortfolioConstraints,
    generate_market_dataset,
    run_backtest,
)

dataset = generate_market_dataset(n_assets=60, n_periods=120, seed=42)

config = BacktestConfig(
    selected_factors=["value", "quality", "momentum", "volatility", "growth"],
    weighting_method="risk_parity",
    combination_mode="blending",
    timing_mode="partial_timing",
    rebalance_mode="adaptive_rl",
    crash_protection=True,
    transaction_cost_bps=15.0,
    constraints=PortfolioConstraints(top_n=25, max_weight=0.08, max_turnover=0.35),
)

result = run_backtest(dataset, config)
print("Metrics:", result.metrics)
print("Factor Attribution:", result.attribution["factor_attribution"])
```

### 4. Docker Deployment
```bash
docker build -t quantfactor-ai .
docker run -p 8000:8000 quantfactor-ai
```

---

## Custom CSV Format
To run QuantFactor AI on real market data (via CLI `--csv` or Web UI upload), provide a long-format CSV with:
- **Required columns**: `date`, `ticker`, `close`
- **Optional columns**: `name`, `sector`, `market_cap`, `adv_usd`, plus any of the 50 supported metric columns (`pe`, `pb`, `ps`, `pcf`, `ev_ebitda`, `sales_growth`, `roe`, `roa`, `debt_to_equity`, `dividend_yield`, `hist_vol`, `beta`, `asset_turnover`, `earnings_surprise`, `short_interest`, etc.). Missing price-based metrics (`mom_12_1`, `hist_vol`) are automatically derived from `close`.

---

## Running Tests & Linting
```bash
pytest -v
ruff check src tests
```

## Disclaimer
This software is provided for quantitative research, education, and software engineering purposes only and does not constitute investment advice.

## License
MIT License — see [LICENSE](LICENSE).
