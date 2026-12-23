"""Zero-look-ahead Walk-Forward Multi-Factor Backtesting Engine (Parts I-III Integrated)."""

from __future__ import annotations

import numpy as np

from quantfactor.factors.analytics import compute_factor_returns
from quantfactor.factors.library import FactorEngine
from quantfactor.portfolio.construction import (
    construct_blended_portfolio,
    construct_layered_portfolio,
)
from quantfactor.portfolio.optimizers import (
    optimize_factor_weights,
    project_capped_simplex,
)
from quantfactor.portfolio.rebalancing import RebalanceController
from quantfactor.risk.attribution import (
    compute_brinson_attribution,
    compute_factor_attribution,
)
from quantfactor.risk.metrics import compute_performance_metrics, run_stress_tests
from quantfactor.risk.risk_model import FactorCrashGuard, FactorRiskModel
from quantfactor.timing.ai_models import (
    AdaptiveBanditFactorRotator,
    GradientBoostedFactorModel,
    RidgeFactorPredictor,
    apply_partial_timing,
    ts_momentum_factor_weights,
)
from quantfactor.timing.regime import GaussianRegimeModel, MacroCycleTimer
from quantfactor.types import BacktestConfig, BacktestResult, MarketDataset


def _macro_matrix(dataset: MarketDataset) -> np.ndarray:
    cols = [dataset.macro[k] for k in ("gdp_growth", "inflation", "rate_level", "credit_spread", "vix") if k in dataset.macro]
    return np.column_stack(cols) if cols else np.zeros((dataset.n_periods, 1))


def run_backtest(
    dataset: MarketDataset,
    config: BacktestConfig | None = None,
    precomputed_scores: dict[str, np.ndarray] | None = None,
) -> BacktestResult:
    """Execute a strict walk-forward multi-factor portfolio backtest with zero look-ahead bias."""
    cfg = config or BacktestConfig()
    factors = list(cfg.selected_factors)
    if not factors:
        raise ValueError("At least one factor must be selected.")

    T, N = dataset.n_periods, dataset.n_assets
    lookback = min(max(6, cfg.lookback), T - 4)

    # 1. Compute standardized factor score panels
    if precomputed_scores is not None and all(f in precomputed_scores for f in factors):
        factor_scores = {f: precomputed_scores[f] for f in factors}
    else:
        f_engine = FactorEngine(
            normalization=cfg.normalization,
            winsor_pct=cfg.winsor_pct,
            sector_neutral=cfg.constraints.sector_neutral,
        )
        factor_scores = f_engine.compute_scores(dataset, styles=factors)

    # 2. Compute historical factor mimicking returns (L/S) for factor weighting & timing
    ls_factor_returns = compute_factor_returns(factor_scores, dataset.returns, quantile=0.25, long_only=False)
    F_mat = np.column_stack([ls_factor_returns[f] for f in factors])  # (T, K)
    M_mat = _macro_matrix(dataset)  # (T, M)

    # Cap-weighted benchmark weights per period
    cap_weights = dataset.market_cap / np.maximum(np.sum(dataset.market_cap, axis=1, keepdims=True), 1e-8)

    # Initialize timing, AI, rebalancing, and crash protection components
    macro_timer = MacroCycleTimer()
    hmm_model = GaussianRegimeModel(n_states=3)
    ridge_model = RidgeFactorPredictor(l2_alpha=12.0)
    gbdt_model = GradientBoostedFactorModel(n_estimators=16, learning_rate=0.12)
    bandit = AdaptiveBanditFactorRotator(n_factors=len(factors))
    rebalancer = RebalanceController(
        mode=cfg.rebalance_mode,
        freq_months=cfg.rebalance_freq,
        drift_threshold=cfg.drift_threshold,
        cost_bps=cfg.transaction_cost_bps,
    )
    crash_guard = FactorCrashGuard(target_te=cfg.target_te)
    risk_model = FactorRiskModel(use_ewma=True)

    eval_indices = list(range(lookback, T))
    T_eval = len(eval_indices)

    port_rets = np.zeros(T_eval, dtype=float)
    gross_rets = np.zeros(T_eval, dtype=float)
    bm_rets = np.zeros(T_eval, dtype=float)
    turnovers = np.zeros(T_eval, dtype=float)
    weights_hist = np.zeros((T_eval, N), dtype=float)
    bm_weights_hist = np.zeros((T_eval, N), dtype=float)
    fw_hist: dict[str, list[float]] = {f: [] for f in factors}
    regime_hist: list[str] = []
    crash_scale_hist: list[float] = []

    cost_rate = cfg.transaction_cost_bps / 10000.0
    cur_weights: np.ndarray | None = None
    realized_port_list: list[float] = []

    for step, t in enumerate(eval_indices):
        # Strictly lagged information up to t-1 (zero look-ahead!)
        w_start = max(1, t - lookback)
        f_win = F_mat[w_start:t]  # factor returns up to t-1
        r_win = dataset.returns[w_start:t]  # stock returns up to t-1
        bm_win = dataset.benchmark_returns[w_start:t]
        m_win = M_mat[w_start:t]

        # Classify macro regime at t-1
        regime_label, regime_probs = macro_timer.classify(dataset.macro, t - 1)
        regime_hist.append(regime_label)

        # Update RL bandit with previous realized factor return at t-1
        f_vols_recent = np.std(f_win[-min(len(f_win), 12) :], axis=0) + 1e-6
        bandit_w = bandit.step(F_mat[t - 1], f_vols_recent)

        # A. Base strategic factor weights
        if cfg.weighting_method == "ml_ridge":
            _, base_fw = ridge_model.fit_predict_weights(f_win, m_win)
        elif cfg.weighting_method == "ml_gbdt":
            _, base_fw = gbdt_model.fit_predict_weights(f_win, m_win)
        elif cfg.weighting_method == "rl_adaptive":
            base_fw = bandit_w
        else:
            base_fw = optimize_factor_weights(
                method=cfg.weighting_method,
                factor_returns_window=f_win,
                risk_free_annual=cfg.risk_free_rate,
                hybrid_alpha=cfg.hybrid_alpha,
            )

        # B. Dynamic factor timing overlay
        if cfg.timing_mode == "none":
            fw = base_fw
        elif cfg.timing_mode == "macro":
            fw = macro_timer.tilted_weights(base_fw, factors, regime_probs, tilt_strength=cfg.timing_tilt)
        elif cfg.timing_mode == "regime_switching":
            _, hmm_w = hmm_model.fit_and_filter(bm_win, f_win)
            fw = apply_partial_timing(base_fw, hmm_w, tilt_strength=cfg.timing_tilt)
        elif cfg.timing_mode == "ts_momentum":
            ts_w = ts_momentum_factor_weights(f_win)
            fw = apply_partial_timing(base_fw, ts_w, tilt_strength=cfg.timing_tilt)
        elif cfg.timing_mode == "partial_timing":
            macro_w = macro_timer.tilted_weights(base_fw, factors, regime_probs, tilt_strength=0.6)
            ts_w = ts_momentum_factor_weights(f_win)
            tactical = 0.5 * macro_w + 0.5 * ts_w
            fw = apply_partial_timing(base_fw, tactical, tilt_strength=cfg.timing_tilt)
        elif cfg.timing_mode == "ai_rotation":
            _, ridge_w = ridge_model.fit_predict_weights(f_win, m_win)
            _, gbdt_w = gbdt_model.fit_predict_weights(f_win, m_win)
            ai_ens = 0.40 * ridge_w + 0.35 * gbdt_w + 0.25 * bandit_w
            fw = apply_partial_timing(base_fw, ai_ens, tilt_strength=max(cfg.timing_tilt, 0.50))
        else:
            raise ValueError(f"Unknown timing mode: {cfg.timing_mode}")

        fw = project_capped_simplex(fw, 0.0, 0.70)
        fw_dict = {f: float(fw[i]) for i, f in enumerate(factors)}
        for f in factors:
            fw_hist[f].append(round(fw_dict[f], 4))

        # C. Construct target stock portfolio using scores at t-1
        scores_prev = {f: factor_scores[f][t - 1] for f in factors}
        bm_w_prev = cap_weights[t - 1]
        if cfg.combination_mode == "layering":
            target_w = construct_layered_portfolio(
                factor_scores_t=scores_prev,
                factor_weights=fw_dict,
                returns_window=r_win,
                sectors=dataset.sectors,
                adv_usd=dataset.adv_usd[t - 1],
                constraints=cfg.constraints,
                prev_weights=cur_weights,
                benchmark_weights=bm_w_prev,
            )
        else:
            target_w = construct_blended_portfolio(
                factor_scores_t=scores_prev,
                factor_weights=fw_dict,
                returns_window=r_win,
                sectors=dataset.sectors,
                adv_usd=dataset.adv_usd[t - 1],
                constraints=cfg.constraints,
                weighting_mode=cfg.weighting_method,
                hybrid_alpha=cfg.hybrid_alpha,
                prev_weights=cur_weights,
                benchmark_weights=bm_w_prev,
            )

        # D. Factor Crash Protection & Ex-ante Tracking Error control
        if cfg.crash_protection:
            target_w, c_scale = crash_guard.adjust_weights(
                target_weights=target_w,
                benchmark_weights=bm_w_prev,
                portfolio_returns_so_far=realized_port_list,
                factor_returns_window=f_win,
                asset_returns_window=r_win,
            )
        else:
            c_scale = 1.0
        crash_scale_hist.append(c_scale)

        # E. Rebalance decision (Periodic / Threshold / Cost-Aware / Adaptive RL)
        if cur_weights is None:
            exec_w = target_w.copy()
            to = 0.0
        else:
            # Expected marginal alpha gain from shifting toward target_w
            comp_score = sum(fw_dict[f] * scores_prev[f] for f in factors)
            alpha_gain = float(max(0.0, (target_w - cur_weights) @ comp_score) * 0.004)
            mkt_vol = float(np.std(bm_win[-min(len(bm_win), 6) :]) * np.sqrt(12)) if len(bm_win) >= 3 else 0.16
            exec_w, to, _ = rebalancer.decide(
                step_idx=step,
                current_weights=cur_weights,
                target_weights=target_w,
                expected_alpha_gain=alpha_gain,
                market_vol=mkt_vol,
            )

        # F. Realize month-t returns and update drifted weights
        r_t = dataset.returns[t]
        g_ret = float(exec_w @ r_t)
        t_cost = 2.0 * cost_rate * to  # round-trip cost on buys + sells
        net_ret = g_ret - t_cost

        gross_rets[step] = g_ret
        port_rets[step] = net_ret
        bm_rets[step] = float(dataset.benchmark_returns[t])
        turnovers[step] = to
        weights_hist[step] = exec_w
        bm_weights_hist[step] = bm_w_prev
        realized_port_list.append(net_ret)

        # Drift weights naturally after month-t return
        drifted = exec_w * (1.0 + r_t)
        s_drift = float(np.sum(drifted))
        cur_weights = drifted / s_drift if s_drift > 1e-12 else exec_w.copy()

    # 3. Equity curves & drawdowns
    equity_curve = np.cumprod(1.0 + port_rets)
    benchmark_curve = np.cumprod(1.0 + bm_rets)
    peaks = np.maximum.accumulate(equity_curve)
    drawdowns = equity_curve / peaks - 1.0

    # 4. Performance metrics, risk model decomposition, attribution & stress tests
    metrics = compute_performance_metrics(
        portfolio_returns=port_rets,
        benchmark_returns=bm_rets,
        turnovers=turnovers,
        risk_free_annual=cfg.risk_free_rate,
    )

    eval_scores_lagged = {f: factor_scores[f][lookback - 1 : T - 1] for f in factors}
    eval_f_returns = {f: ls_factor_returns[f][lookback:T] for f in factors}
    factor_attr = compute_factor_attribution(
        portfolio_returns=port_rets,
        benchmark_returns=bm_rets,
        weights_history=weights_hist,
        benchmark_weights_history=bm_weights_hist,
        factor_scores_eval=eval_scores_lagged,
        factor_returns_eval=eval_f_returns,
    )
    brinson_attr = compute_brinson_attribution(
        weights_history=weights_hist,
        benchmark_weights_history=bm_weights_hist,
        asset_returns_eval=dataset.returns[lookback:T],
        sectors=dataset.sectors,
    )

    # Latest period factor risk decomposition & stress tests
    latest_exposures = np.column_stack([factor_scores[f][-1] for f in factors])
    risk_decomp = risk_model.estimate_and_decompose(
        portfolio_weights=weights_hist[-1],
        benchmark_weights=bm_weights_hist[-1],
        exposures_t=latest_exposures,
        factor_returns_window=F_mat[max(1, T - 36) : T],
        asset_returns_window=dataset.returns[max(1, T - 36) : T],
        factor_names=factors,
    )
    stress = run_stress_tests(
        portfolio_beta=metrics.get("beta", 1.0),
        portfolio_factor_exposures=risk_decomp["portfolio_factor_exposures"],  # type: ignore[arg-type]
        portfolio_returns=port_rets,
    )

    # Latest holdings table
    latest_w = weights_hist[-1]
    latest_fw = {f: fw_hist[f][-1] for f in factors}
    latest_comp = sum(latest_fw[f] * factor_scores[f][-1] for f in factors)
    order = np.argsort(latest_w)[::-1]
    holdings: list[dict[str, object]] = []
    for idx in order:
        if latest_w[idx] < 1e-4:
            continue
        holdings.append({
            "ticker": dataset.tickers[idx],
            "name": dataset.names[idx],
            "sector": dataset.sectors[idx],
            "weight": round(float(latest_w[idx]), 4),
            "composite_score": round(float(latest_comp[idx]), 3),
            "market_cap_b": round(float(dataset.market_cap[-1, idx]), 2),
            "adv_m": round(float(dataset.adv_usd[-1, idx]), 2),
            "factor_scores": {f: round(float(factor_scores[f][-1, idx]), 2) for f in factors},
        })

    return BacktestResult(
        config=cfg,
        dates=dataset.dates[lookback:T],
        portfolio_returns=port_rets,
        gross_returns=gross_rets,
        benchmark_returns=bm_rets,
        equity_curve=equity_curve,
        benchmark_curve=benchmark_curve,
        drawdowns=drawdowns,
        turnovers=turnovers,
        weights_history=weights_hist,
        factor_weights_history=fw_hist,
        regime_history=regime_hist,
        crash_scale_history=crash_scale_hist,
        metrics=metrics,
        attribution={
            "factor_attribution": factor_attr,
            "brinson_attribution": brinson_attr,
            "risk_decomposition": risk_decomp,
            "stress_tests": stress,
        },
        latest_holdings=holdings,
    )


def run_strategy_comparison(
    dataset: MarketDataset,
    selected_factors: list[str] | None = None,
    methods: list[str] | None = None,
) -> list[dict[str, object]]:
    """Benchmark multiple weighting & AI rotation methods side-by-side on identical data."""
    factors = selected_factors or ["value", "quality", "momentum", "volatility", "growth"]
    method_list = methods or [
        "equal",
        "inverse_vol",
        "ir_weighted",
        "correlation_aware",
        "risk_parity",
        "min_variance",
        "max_sharpe",
        "hybrid",
        "ml_ridge",
        "ml_gbdt",
        "rl_adaptive",
    ]
    precomputed = FactorEngine().compute_scores(dataset, styles=factors)
    rows: list[dict[str, object]] = []
    for m in method_list:
        timing = "ai_rotation" if m in ("ml_ridge", "ml_gbdt", "rl_adaptive") else "none"
        cfg = BacktestConfig(
            selected_factors=factors,
            weighting_method=m,
            timing_mode=timing,
            crash_protection=True,
        )
        res = run_backtest(dataset, cfg, precomputed_scores=precomputed)
        rows.append({
            "method": m,
            "timing_mode": timing,
            **res.metrics,
            "latest_factor_weights": {f: res.factor_weights_history[f][-1] for f in factors},
            "equity_curve": [round(float(x), 4) for x in res.equity_curve],
            "dates": res.dates,
        })
    return rows
