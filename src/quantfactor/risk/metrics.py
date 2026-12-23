"""Risk-adjusted performance metrics and multi-scenario stress testing (Ch. 17.2 & Ch. 17.4.3)."""

from __future__ import annotations

import numpy as np


def compute_performance_metrics(
    portfolio_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    turnovers: np.ndarray,
    risk_free_annual: float = 0.025,
) -> dict[str, float]:
    """Compute institutional risk-adjusted metrics suite (Sharpe, Sortino, Treynor, Calmar, IR, VaR/CVaR)."""
    rp = np.asarray(portfolio_returns, dtype=float)
    rb = np.asarray(benchmark_returns, dtype=float)
    T = len(rp)
    if T < 2:
        return {}

    rf_m = risk_free_annual / 12.0
    wealth = np.cumprod(1.0 + rp)
    bm_wealth = np.cumprod(1.0 + rb)

    total_ret = float(wealth[-1] - 1.0)
    bm_total_ret = float(bm_wealth[-1] - 1.0)
    years = T / 12.0
    cagr = float(wealth[-1] ** (1.0 / max(years, 1e-6)) - 1.0)
    bm_cagr = float(bm_wealth[-1] ** (1.0 / max(years, 1e-6)) - 1.0)

    ann_vol = float(np.std(rp, ddof=1) * np.sqrt(12))
    bm_vol = float(np.std(rb, ddof=1) * np.sqrt(12))
    excess = rp - rf_m
    sharpe = float((np.mean(excess) * 12.0) / max(ann_vol, 1e-10))

    # Downside deviation for Sortino Ratio (Ch. 17.4.3)
    downside = np.minimum(0.0, rp - rf_m)
    downside_dev = float(np.sqrt(np.mean(downside**2)) * np.sqrt(12))
    sortino = float((np.mean(excess) * 12.0) / max(downside_dev, 1e-10))

    # Drawdowns & Calmar Ratio
    peaks = np.maximum.accumulate(wealth)
    dd_series = wealth / peaks - 1.0
    mdd = float(np.min(dd_series))
    bm_peaks = np.maximum.accumulate(bm_wealth)
    bm_mdd = float(np.min(bm_wealth / bm_peaks - 1.0))
    calmar = float(cagr / max(abs(mdd), 1e-10))

    # Alpha / Beta decomposition (CAPM) & Treynor Ratio (Ch. 17.2.4)
    rb_ex = rb - rf_m
    var_b = float(np.var(rb_ex, ddof=1))
    cov_pb = float(np.cov(excess, rb_ex, ddof=1)[0, 1]) if var_b > 1e-12 else 0.0
    beta = cov_pb / max(var_b, 1e-12)
    alpha_ann = float((np.mean(excess) - beta * np.mean(rb_ex)) * 12.0)
    treynor = float((np.mean(excess) * 12.0) / max(abs(beta), 1e-6))

    # Active return, Tracking Error, Information Ratio
    active = rp - rb
    active_ann = float(np.mean(active) * 12.0)
    te = float(np.std(active, ddof=1) * np.sqrt(12))
    ir = float(active_ann / max(te, 1e-10))

    # Tail risk: Historical VaR & CVaR (Expected Shortfall) at 95% and 99% (Ch. 17.2.6)
    var_95 = float(np.quantile(rp, 0.05))
    cvar_95 = float(np.mean(rp[rp <= var_95])) if np.any(rp <= var_95) else var_95
    var_99 = float(np.quantile(rp, 0.01))
    cvar_99 = float(np.mean(rp[rp <= var_99])) if np.any(rp <= var_99) else var_99

    # Upside / Downside capture ratios
    up_mask = rb > 0
    down_mask = rb < 0
    up_capture = float(np.mean(rp[up_mask]) / np.mean(rb[up_mask])) if np.any(up_mask) else 1.0
    down_capture = float(np.mean(rp[down_mask]) / np.mean(rb[down_mask])) if np.any(down_mask) else 1.0

    return {
        "total_return": round(total_ret, 4),
        "benchmark_total_return": round(bm_total_ret, 4),
        "cagr": round(cagr, 4),
        "benchmark_cagr": round(bm_cagr, 4),
        "excess_cagr": round(cagr - bm_cagr, 4),
        "ann_volatility": round(ann_vol, 4),
        "benchmark_volatility": round(bm_vol, 4),
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "treynor_ratio": round(treynor, 4),
        "calmar_ratio": round(calmar, 4),
        "information_ratio": round(ir, 4),
        "tracking_error": round(te, 4),
        "alpha_ann": round(alpha_ann, 4),
        "beta": round(beta, 4),
        "max_drawdown": round(mdd, 4),
        "benchmark_mdd": round(bm_mdd, 4),
        "var_95_monthly": round(var_95, 4),
        "cvar_95_monthly": round(cvar_95, 4),
        "var_99_monthly": round(var_99, 4),
        "cvar_99_monthly": round(cvar_99, 4),
        "win_rate": round(float(np.mean(rp > 0.0)), 4),
        "active_hit_rate": round(float(np.mean(active > 0.0)), 4),
        "upside_capture": round(up_capture, 4),
        "downside_capture": round(down_capture, 4),
        "avg_monthly_turnover": round(float(np.mean(turnovers)), 4),
    }


# Canonical historical & hypothetical factor shock scenarios (Ch. 17.2.3)
STRESS_SCENARIOS: list[dict[str, object]] = [
    {
        "name": "2008 Global Financial Crisis (GFC)",
        "type": "Historical",
        "market_shock": -0.38,
        "factor_shocks": {
            "value": -0.10, "growth": -0.04, "quality": 0.14, "momentum": -0.06,
            "dividend": -0.05, "volatility": 0.18, "efficiency": 0.06,
            "analyst": -0.04, "investor_activity": -0.05, "size": -0.12,
        },
        "description": "Severe credit crisis, flight-to-quality, and sharp equity drawdown.",
    },
    {
        "name": "2020 COVID-19 Liquidity Shock",
        "type": "Historical",
        "market_shock": -0.26,
        "factor_shocks": {
            "value": -0.14, "growth": 0.11, "quality": 0.12, "momentum": 0.07,
            "dividend": -0.09, "volatility": 0.10, "efficiency": 0.05,
            "analyst": 0.03, "investor_activity": 0.02, "size": -0.15,
        },
        "description": "Sudden global lockdown shock; high-quality growth outperformed deep value/small-cap.",
    },
    {
        "name": "2022 Aggressive Rate-Hike & Inflation Regime",
        "type": "Historical",
        "market_shock": -0.19,
        "factor_shocks": {
            "value": 0.12, "growth": -0.16, "quality": 0.04, "momentum": -0.03,
            "dividend": 0.11, "volatility": 0.09, "efficiency": 0.05,
            "analyst": -0.02, "investor_activity": -0.03, "size": -0.06,
        },
        "description": "Rapid monetary tightening compressing long-duration growth multiples.",
    },
    {
        "name": "Momentum Crash & Sharp Reversal",
        "type": "Hypothetical",
        "market_shock": 0.12,
        "factor_shocks": {
            "value": 0.11, "growth": -0.05, "quality": -0.06, "momentum": -0.22,
            "dividend": 0.02, "volatility": -0.10, "efficiency": -0.02,
            "analyst": -0.07, "investor_activity": -0.04, "size": 0.09,
        },
        "description": "Violent V-shaped rebound crushing past winners (Momentum Crash, Ch. 7.4).",
    },
    {
        "name": "Global Simultaneous Liquidity Freeze",
        "type": "Hypothetical",
        "market_shock": -0.22,
        "factor_shocks": {
            "value": -0.08, "growth": -0.08, "quality": 0.10, "momentum": -0.11,
            "dividend": 0.03, "volatility": 0.14, "efficiency": 0.04,
            "analyst": -0.05, "investor_activity": -0.12, "size": -0.18,
        },
        "description": "Cross-market liquidity evaporation hitting small-cap and high-turnover names.",
    },
]


def run_stress_tests(
    portfolio_beta: float,
    portfolio_factor_exposures: dict[str, float],
    portfolio_returns: np.ndarray,
    target_reverse_loss: float = -0.15,
    n_mc_sims: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Run Historical, Hypothetical, Reverse Stress Test, and Fat-Tail Monte Carlo (Ch. 17.2.3)."""
    scenario_results = []
    for sc in STRESS_SCENARIOS:
        mkt = float(sc["market_shock"])  # type: ignore[arg-type]
        f_shocks: dict[str, float] = sc["factor_shocks"]  # type: ignore[assignment]
        factor_pnl = sum(
            portfolio_factor_exposures.get(fname, 0.0) * f_shocks.get(fname, 0.0) * 0.35
            for fname in portfolio_factor_exposures
        )
        # Nonlinear correlation-breakdown amplifier in severe selloffs
        crash_amp = 1.12 if mkt < -0.20 else 1.0
        est_pnl = (portfolio_beta * mkt + factor_pnl) * crash_amp
        rel_vs_bm = est_pnl - mkt
        scenario_results.append({
            "name": sc["name"],
            "type": sc["type"],
            "market_shock": round(mkt, 4),
            "estimated_portfolio_return": round(float(est_pnl), 4),
            "relative_vs_benchmark": round(float(rel_vs_bm), 4),
            "factor_impact": round(float(factor_pnl), 4),
            "description": sc["description"],
        })

    # Reverse Stress Test: solve minimum market + volatility shock causing `target_reverse_loss`
    eff_beta = max(abs(portfolio_beta), 0.35)
    required_mkt_shock = target_reverse_loss / (eff_beta * 1.10)
    reverse_stress = {
        "target_loss": round(target_reverse_loss, 4),
        "implied_market_shock": round(float(required_mkt_shock), 4),
        "implied_vix_level": round(float(min(85.0, 16.0 + abs(required_mkt_shock) * 140.0)), 1),
        "dominant_vulnerability": max(
            portfolio_factor_exposures.items(),
            key=lambda kv: abs(kv[1]),
            default=("market", 1.0),
        )[0],
    }

    # Fat-tail Student-t (df=4) Monte Carlo simulation for annual drawdown / tail distribution
    rng = np.random.default_rng(seed)
    mu_m = float(np.mean(portfolio_returns))
    vol_m = float(np.std(portfolio_returns, ddof=1)) + 1e-6
    df = 4.0
    # Scale Student-t to match unit variance: var(t_df) = df / (df - 2)
    t_draws = rng.standard_t(df, size=(n_mc_sims, 12)) / np.sqrt(df / (df - 2.0))
    sim_monthly = np.clip(mu_m + vol_m * t_draws, -0.60, 0.80)
    sim_annual = np.prod(1.0 + sim_monthly, axis=1) - 1.0
    mc_summary = {
        "simulations": n_mc_sims,
        "distribution": "Student-t (df=4, fat tails)",
        "median_1y_return": round(float(np.median(sim_annual)), 4),
        "p05_1y_return": round(float(np.quantile(sim_annual, 0.05)), 4),
        "p01_1y_return": round(float(np.quantile(sim_annual, 0.01)), 4),
        "cvar_05_1y": round(float(np.mean(sim_annual[sim_annual <= np.quantile(sim_annual, 0.05)])), 4),
        "prob_loss_gt_10pct": round(float(np.mean(sim_annual < -0.10)), 4),
    }

    return {
        "scenarios": scenario_results,
        "reverse_stress_test": reverse_stress,
        "monte_carlo_tail": mc_summary,
    }
