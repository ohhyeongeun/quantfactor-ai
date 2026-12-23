"""Realistic 10-factor multi-sector equity & macro regime market simulator."""

from __future__ import annotations

import numpy as np

from quantfactor.types import SECTORS, MarketDataset

REGIME_NAMES: dict[int, str] = {
    0: "Recovery",
    1: "Expansion",
    2: "Slowdown",
    3: "Contraction",
}

# Markov transition matrix across 4 business-cycle regimes:
# Recovery -> Expansion -> Slowdown -> Contraction -> Recovery
_TRANSITION = np.array(
    [
        [0.80, 0.16, 0.03, 0.01],
        [0.03, 0.86, 0.09, 0.02],
        [0.02, 0.08, 0.78, 0.12],
        [0.18, 0.02, 0.08, 0.72],
    ],
    dtype=float,
)

# Monthly regime-dependent factor premia (decimal monthly returns per +1 sigma factor exposure)
# Order: value, growth, quality, momentum, dividend, low_vol, efficiency, analyst, investor, size
_REGIME_PREMIA = np.array(
    [
        # Recovery: Value, Size, Growth, Efficiency rebound strongly
        [0.0055, 0.0040, 0.0020, 0.0010, 0.0015, 0.0005, 0.0032, 0.0030, 0.0028, 0.0048],
        # Expansion: Momentum, Growth, Analyst, Quality thrive
        [0.0018, 0.0046, 0.0032, 0.0055, 0.0012, 0.0018, 0.0028, 0.0042, 0.0035, 0.0016],
        # Slowdown: Quality, Low Volatility, Efficiency, Dividend outperform
        [0.0010, 0.0008, 0.0048, 0.0015, 0.0036, 0.0045, 0.0035, 0.0020, 0.0015, -0.0015],
        # Contraction: Quality, Low Volatility, Dividend defend; Momentum/Size suffer
        [-0.0012, -0.0020, 0.0060, -0.0032, 0.0042, 0.0068, 0.0025, 0.0012, 0.0005, -0.0035],
    ],
    dtype=float,
)

_REGIME_MARKET_MEAN = np.array([0.014, 0.010, 0.002, -0.018], dtype=float)
_REGIME_MARKET_VOL = np.array([0.038, 0.032, 0.044, 0.068], dtype=float)

_COMPANY_PREFIXES = [
    "Apex", "Nova", "Vertex", "Quantum", "Aegis", "Meridian", "Stratos", "Helios",
    "Vanguardia", "Kinetix", "Solstice", "Pinnacle", "Cortex", "Orion", "Cobalt",
    "Zenith", "Veloce", "Atlas", "Luminary", "Nexon", "Polaris", "Equinox",
    "Titan", "Horizon", "Catalyst", "Crest", "Synergy", "Optima", "Vector", "Pulse",
]
_COMPANY_SUFFIXES = [
    "Tech", "Holdings", "Bio", "Industries", "Capital", "Energy", "Labs", "Corp", "Group", "Systems"
]


def _make_month_labels(n_periods: int, start_year: int = 2016) -> list[str]:
    dates: list[str] = []
    year, month = start_year, 1
    for _ in range(n_periods):
        dates.append(f"{year:04d}-{month:02d}")
        month += 1
        if month > 12:
            month = 1
            year += 1
    return dates


def generate_market_dataset(
    n_assets: int = 60,
    n_periods: int = 120,
    seed: int = 42,
    start_year: int = 2016,
) -> MarketDataset:
    """Generate a realistic 10-factor monthly equity market panel with business cycles.

    All 50 single-factor raw financial, market, analyst, and flow metrics are
    generated coherently from latent firm factor exposures and macroeconomic states.
    """
    rng = np.random.default_rng(seed)
    dates = _make_month_labels(n_periods, start_year=start_year)

    # Assign sectors evenly
    sectors = [SECTORS[i % len(SECTORS)] for i in range(n_assets)]
    tickers: list[str] = []
    names: list[str] = []
    for i in range(n_assets):
        pref = _COMPANY_PREFIXES[i % len(_COMPANY_PREFIXES)]
        suf = _COMPANY_SUFFIXES[(i // len(_COMPANY_PREFIXES) + i) % len(_COMPANY_SUFFIXES)]
        sec_code = sectors[i][:2].upper()
        tickers.append(f"{pref[:3].upper()}{sec_code}{i + 1:02d}")
        names.append(f"{pref} {suf}")

    # 1. Simulate Markov business cycle regimes
    regimes = np.zeros(n_periods, dtype=int)
    regimes[0] = 1  # Start in Expansion
    for t in range(1, n_periods):
        regimes[t] = rng.choice(4, p=_TRANSITION[regimes[t - 1]])

    # 2. Simulate macro indicators consistent with regimes
    gdp_growth = np.zeros(n_periods)
    inflation = np.zeros(n_periods)
    rate_level = np.zeros(n_periods)
    credit_spread = np.zeros(n_periods)
    vix = np.zeros(n_periods)

    gdp_targets = np.array([2.8, 3.2, 1.1, -1.5])
    inf_targets = np.array([1.8, 2.5, 4.1, 2.2])
    rate_targets = np.array([1.8, 3.0, 4.6, 1.5])
    spread_targets = np.array([1.4, 1.0, 2.1, 4.2])
    vix_targets = np.array([17.0, 14.0, 22.0, 34.0])

    for t in range(n_periods):
        r = regimes[t]
        prev = max(0, t - 1)
        alpha = 0.35 if t > 0 else 1.0
        gdp_growth[t] = (1 - alpha) * gdp_growth[prev] + alpha * gdp_targets[r] + rng.normal(0, 0.35)
        inflation[t] = max(0.2, (1 - alpha) * inflation[prev] + alpha * inf_targets[r] + rng.normal(0, 0.3))
        rate_level[t] = max(0.1, (1 - alpha) * rate_level[prev] + alpha * rate_targets[r] + rng.normal(0, 0.2))
        credit_spread[t] = max(0.5, (1 - alpha) * credit_spread[prev] + alpha * spread_targets[r] + rng.normal(0, 0.25))
        vix[t] = np.clip((1 - alpha) * vix[prev] + alpha * vix_targets[r] + rng.normal(0, 2.5), 10.0, 70.0)

    # 3. Latent firm factor exposures evolving smoothly via AR(1)
    # 10 styles: value, growth, quality, momentum_latent, dividend, low_vol, efficiency, analyst, investor, size
    # Inject realistic cross-factor correlation (e.g., Value vs Growth negative, Quality vs LowVol positive)
    corr_latent = np.eye(10)
    corr_latent[0, 1] = corr_latent[1, 0] = -0.38  # Value vs Growth
    corr_latent[2, 5] = corr_latent[5, 2] = 0.42   # Quality vs LowVol
    corr_latent[2, 6] = corr_latent[6, 2] = 0.48   # Quality vs Efficiency
    corr_latent[0, 4] = corr_latent[4, 0] = 0.35   # Value vs Dividend
    corr_latent[4, 5] = corr_latent[5, 4] = 0.32   # Dividend vs LowVol
    corr_latent[3, 7] = corr_latent[7, 3] = 0.35   # Momentum vs Analyst
    corr_latent[5, 9] = corr_latent[9, 5] = -0.30  # LowVol vs Small-Cap Size
    chol = np.linalg.cholesky(corr_latent)

    latent = np.zeros((n_periods, n_assets, 10), dtype=float)
    latent[0] = rng.normal(0, 1, size=(n_assets, 10)) @ chol.T
    phi = np.array([0.95, 0.92, 0.96, 0.80, 0.97, 0.95, 0.96, 0.78, 0.75, 0.98])
    innov_scale = np.sqrt(1.0 - phi**2)
    for t in range(1, n_periods):
        shocks = rng.normal(0, 1, size=(n_assets, 10)) @ chol.T
        latent[t] = phi * latent[t - 1] + innov_scale * shocks

    # Sector factor tilts so sector neutralization has real impact
    sector_ids = np.array([SECTORS.index(s) for s in sectors])
    sector_beta_shift = rng.normal(0, 0.15, size=len(SECTORS))
    betas_base = np.clip(1.0 - 0.28 * latent[:, :, 5] + sector_beta_shift[sector_ids][None, :], 0.35, 1.9)

    # 4. Simulate returns with factor premia + sector shocks + idiosyncratic noise
    market_ret = np.zeros(n_periods)
    sector_shocks = rng.normal(0, 0.018, size=(n_periods, len(SECTORS)))
    factor_noise = rng.normal(0, 0.011, size=(n_periods, 10))

    returns = np.zeros((n_periods, n_assets), dtype=float)
    prices = np.full((n_periods, n_assets), 100.0, dtype=float)

    for t in range(n_periods):
        r = regimes[t]
        mkt = rng.normal(_REGIME_MARKET_MEAN[r], _REGIME_MARKET_VOL[r])
        market_ret[t] = mkt

        # Realized factor premia for month t
        f_prem = _REGIME_PREMIA[r] + factor_noise[t]
        # Use lagged latent exposure (t-1) so signals at t-1 predict returns at t (zero look-ahead!)
        exp_t = latent[max(0, t - 1)]

        # Idiosyncratic vol is inversely related to low_vol exposure
        idio_vol = np.clip(0.055 - 0.018 * exp_t[:, 5], 0.022, 0.105)
        idio = rng.normal(0.0, idio_vol)

        # Value trap effect: deep value with very poor quality suffers drag
        value_trap = np.where((exp_t[:, 0] > 1.0) & (exp_t[:, 2] < -1.0), -0.008, 0.0)

        ret_t = (
            betas_base[t] * mkt
            + exp_t @ f_prem
            + sector_shocks[t, sector_ids]
            + value_trap
            + idio
        )
        ret_t = np.clip(ret_t, -0.45, 0.60)
        returns[t] = ret_t
        if t > 0:
            prices[t] = prices[t - 1] * (1.0 + ret_t)
        else:
            prices[0] = rng.uniform(25.0, 220.0, size=n_assets)

    # Market cap ($B) inversely related to Small-Size exposure (latent[:, :, 9])
    log_mcap = 3.2 - 1.35 * latent[:, :, 9] + np.log(prices / prices[0:1]) * 0.35
    market_cap = np.exp(np.clip(log_mcap, -0.5, 6.2))  # ~$0.6B to ~$490B

    # Cap-weighted benchmark returns
    cap_weights = market_cap / np.sum(market_cap, axis=1, keepdims=True)
    benchmark_returns = np.sum(np.roll(cap_weights, 1, axis=0) * returns, axis=1)
    benchmark_returns[0] = float(np.mean(returns[0]))

    # Average daily dollar volume ($M) correlated with market cap + investor activity
    adv_usd = np.clip(
        market_cap * np.exp(rng.normal(1.2, 0.35, size=(n_periods, n_assets)) + 0.25 * latent[:, :, 8]),
        0.4,
        5000.0,
    )

    # 5. Synthesize all 50 single-factor raw financial & market metrics (T, N)
    def noisy(base: np.ndarray | float, scale: float) -> np.ndarray:
        shape = base.shape if isinstance(base, np.ndarray) else (n_periods, n_assets)
        return base + rng.normal(0.0, scale, size=shape)

    z_val = latent[:, :, 0]
    z_gro = latent[:, :, 1]
    z_qua = latent[:, :, 2]
    z_mom = latent[:, :, 3]
    z_div = latent[:, :, 4]
    z_lvol = latent[:, :, 5]
    z_eff = latent[:, :, 6]
    z_ana = latent[:, :, 7]
    z_inv = latent[:, :, 8]

    # Realized trailing 12-1M price momentum blended with latent momentum
    mom_12_1 = np.zeros((n_periods, n_assets))
    rolling_vol = np.zeros((n_periods, n_assets))
    downside_vol = np.zeros((n_periods, n_assets))
    rolling_mdd = np.zeros((n_periods, n_assets))
    rolling_beta = np.zeros((n_periods, n_assets))
    rsi_14 = np.zeros((n_periods, n_assets))

    for t in range(n_periods):
        if t >= 12:
            mom_12_1[t] = (prices[t - 1] / np.maximum(prices[t - 12], 1e-6) - 1.0) * 0.65 + 0.12 * z_mom[t]
        else:
            mom_12_1[t] = 0.08 + 0.14 * z_mom[t] + rng.normal(0, 0.05, n_assets)

        w0 = max(0, t - 11)
        win = returns[w0 : t + 1]
        if win.shape[0] >= 4:
            vol_est = np.std(win, axis=0) * np.sqrt(12)
            rolling_vol[t] = 0.6 * vol_est + 0.4 * np.clip(0.28 - 0.07 * z_lvol[t], 0.10, 0.55)
            neg = np.minimum(win, 0.0)
            downside_vol[t] = np.sqrt(np.mean(neg**2, axis=0)) * np.sqrt(12)
            # Rolling MDD
            cum = np.cumprod(1.0 + win, axis=0)
            peak = np.maximum.accumulate(cum, axis=0)
            rolling_mdd[t] = np.abs(np.min(cum / peak - 1.0, axis=0))
            # Rolling beta vs benchmark
            bm = benchmark_returns[w0 : t + 1]
            bm_var = float(np.var(bm)) + 1e-8
            covs = np.mean((win - win.mean(axis=0)) * (bm - bm.mean())[:, None], axis=0)
            rolling_beta[t] = np.clip(0.5 * (covs / bm_var) + 0.5 * betas_base[t], 0.3, 2.2)
            # RSI-like momentum oscillator (0..100)
            gains = np.mean(np.maximum(win, 0.0), axis=0)
            losses = np.mean(np.maximum(-win, 0.0), axis=0) + 1e-6
            rs = gains / losses
            rsi_14[t] = 100.0 - (100.0 / (1.0 + rs))
        else:
            rolling_vol[t] = np.clip(0.28 - 0.07 * z_lvol[t], 0.10, 0.55)
            downside_vol[t] = rolling_vol[t] * 0.68
            rolling_mdd[t] = rolling_vol[t] * 0.85
            rolling_beta[t] = betas_base[t]
            rsi_14[t] = np.clip(50.0 + 12.0 * z_mom[t], 15.0, 85.0)

    raw_metrics: dict[str, np.ndarray] = {
        # 1. Value (lower is cheaper / better value)
        "pe": np.clip(np.exp(noisy(2.85 - 0.38 * z_val, 0.18)), 4.0, 95.0),
        "pb": np.clip(np.exp(noisy(0.95 - 0.42 * z_val, 0.18)), 0.3, 25.0),
        "ps": np.clip(np.exp(noisy(0.80 - 0.40 * z_val, 0.20)), 0.2, 20.0),
        "pcf": np.clip(np.exp(noisy(2.45 - 0.36 * z_val, 0.18)), 3.0, 70.0),
        "ev_ebitda": np.clip(np.exp(noisy(2.35 - 0.35 * z_val, 0.16)), 3.0, 55.0),
        # 2. Growth (higher is better)
        "sales_growth": noisy(0.09 + 0.085 * z_gro, 0.03),
        "op_income_growth": noisy(0.11 + 0.11 * z_gro, 0.045),
        "net_income_growth": noisy(0.11 + 0.12 * z_gro, 0.05),
        "eps_growth": noisy(0.12 + 0.125 * z_gro, 0.05),
        "roe_growth": noisy(0.02 + 0.045 * z_gro + 0.015 * z_qua, 0.02),
        # 3. Quality (higher ROE/ROA/EQ, lower D/E and Earnings Variability)
        "roe": np.clip(noisy(0.14 + 0.075 * z_qua, 0.025), -0.25, 0.65),
        "roa": np.clip(noisy(0.07 + 0.04 * z_qua, 0.015), -0.15, 0.35),
        "debt_to_equity": np.clip(np.exp(noisy(-0.15 - 0.45 * z_qua, 0.25)), 0.05, 6.0),
        "earnings_quality": np.clip(noisy(1.05 + 0.28 * z_qua, 0.12), 0.1, 2.5),  # CFO / NI
        "earnings_variability": np.clip(np.exp(noisy(-2.1 - 0.40 * z_qua, 0.20)), 0.01, 0.8),
        # 4. Momentum (higher is better)
        "mom_12_1": mom_12_1,
        "sales_momentum": noisy(0.04 + 0.05 * z_mom + 0.025 * z_gro, 0.025),
        "earnings_momentum": noisy(0.05 + 0.07 * z_mom + 0.03 * z_ana, 0.03),
        "revision_momentum": noisy(0.01 + 0.04 * z_mom + 0.035 * z_ana, 0.02),
        "rsi_14": rsi_14,
        # 5. Dividend (higher yield/growth/coverage/fcf_to_div; moderate payout preferred)
        "dividend_yield": np.clip(noisy(0.024 + 0.016 * z_div, 0.005), 0.0, 0.095),
        "payout_ratio": np.clip(noisy(0.42 + 0.12 * z_div - 0.08 * z_qua, 0.08), 0.0, 1.2),
        "dividend_growth": noisy(0.05 + 0.055 * z_div + 0.02 * z_qua, 0.025),
        "dividend_coverage": np.clip(noisy(2.8 + 1.1 * z_div + 0.6 * z_qua, 0.45), 0.5, 10.0),
        "fcf_to_dividend": np.clip(noisy(1.8 + 0.7 * z_div + 0.5 * z_qua, 0.35), 0.2, 8.0),
        # 6. Volatility (lower is better for Low-Volatility factor)
        "hist_vol": rolling_vol,
        "ivol": np.clip(rolling_vol * noisy(0.72 - 0.08 * z_lvol, 0.06), 0.06, 0.48),
        "downside_vol": downside_vol,
        "beta": rolling_beta,
        "rolling_mdd": rolling_mdd,
        # 7. Efficiency (higher turnover & working capital efficiency; lower operating leverage risk)
        "asset_turnover": np.clip(noisy(0.95 + 0.38 * z_eff, 0.12), 0.15, 3.5),
        "inventory_turnover": np.clip(noisy(7.5 + 2.8 * z_eff, 1.0), 1.0, 25.0),
        "working_capital_eff": np.clip(noisy(4.2 + 1.5 * z_eff, 0.5), 0.5, 15.0),
        "receivables_turnover": np.clip(noisy(8.2 + 2.5 * z_eff, 0.9), 1.5, 24.0),
        "operating_leverage": np.clip(noisy(2.0 - 0.45 * z_eff, 0.3), 0.5, 6.0),
        # 8. Analyst Forecasts (higher surprise/revision/rec/tpp, lower dispersion)
        "earnings_surprise": noisy(0.03 + 0.06 * z_ana, 0.03),
        "earnings_revision": noisy(0.01 + 0.045 * z_ana, 0.02),
        "rec_change": noisy(0.05 + 0.38 * z_ana, 0.18),
        "forecast_dispersion": np.clip(np.exp(noisy(-2.2 - 0.40 * z_ana - 0.20 * z_qua, 0.22)), 0.01, 0.6),
        "target_price_premium": noisy(0.11 + 0.09 * z_ana + 0.03 * z_val, 0.045),
        # 9. Investor Activity (higher insider buying/inst flow/abnormal volume; lower short interest)
        "insider_buying": noisy(0.0 + 0.45 * z_inv, 0.25),
        "short_interest": np.clip(np.exp(noisy(-3.2 - 0.45 * z_inv - 0.25 * z_qua, 0.25)), 0.003, 0.28),
        "inst_ownership_chg": noisy(0.005 + 0.028 * z_inv, 0.012),
        "turnover_ratio": np.clip(np.exp(noisy(-1.6 + 0.32 * z_inv, 0.25)), 0.03, 1.5),
        "abnormal_volume": noisy(0.0 + 0.55 * z_inv + 0.20 * z_mom, 0.3),
        # 10. Size (lower size -> higher Small-Cap factor score)
        "market_cap": market_cap,
        "free_float_mcap": market_cap * np.clip(noisy(0.84, 0.08), 0.35, 1.0),
        "enterprise_value": market_cap * np.clip(noisy(1.18 - 0.08 * z_qua, 0.10), 0.85, 2.2),
        "sales_size": market_cap / np.clip(np.exp(noisy(0.80 - 0.40 * z_val, 0.20)), 0.2, 20.0),
        "total_assets": market_cap * np.clip(noisy(1.45, 0.25), 0.4, 5.0),
    }

    macro = {
        "gdp_growth": gdp_growth,
        "inflation": inflation,
        "rate_level": rate_level,
        "credit_spread": credit_spread,
        "vix": vix,
    }

    return MarketDataset(
        dates=dates,
        tickers=tickers,
        names=names,
        sectors=sectors,
        prices=prices,
        returns=returns,
        benchmark_returns=benchmark_returns,
        market_cap=market_cap,
        adv_usd=adv_usd,
        raw_metrics=raw_metrics,
        macro=macro,
        true_regimes=regimes,
    )
