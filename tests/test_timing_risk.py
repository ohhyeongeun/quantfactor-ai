"""Unit tests for macro/HMM timing, pure-NumPy AI models, risk model, and stress testing."""

import numpy as np

from quantfactor.data.simulator import generate_market_dataset
from quantfactor.factors.analytics import compute_factor_returns
from quantfactor.factors.library import FactorEngine
from quantfactor.risk.metrics import compute_performance_metrics, run_stress_tests
from quantfactor.risk.risk_model import FactorCrashGuard, FactorRiskModel
from quantfactor.timing.ai_models import (
    AdaptiveBanditFactorRotator,
    GradientBoostedFactorModel,
    LassoFactorSelector,
    RidgeFactorPredictor,
    apply_partial_timing,
    ts_momentum_factor_weights,
)
from quantfactor.timing.regime import GaussianRegimeModel, MacroCycleTimer


def test_macro_and_hmm_timing():
    ds = generate_market_dataset(n_assets=30, n_periods=60, seed=5)
    factors = ["value", "quality", "momentum", "volatility"]
    scores = FactorEngine().compute_scores(ds, styles=factors)
    ls = compute_factor_returns(scores, ds.returns)
    F_mat = np.column_stack([ls[f][1:] for f in factors])

    timer = MacroCycleTimer()
    reg, probs = timer.classify(ds.macro, 40)
    assert reg in probs
    assert np.isclose(sum(probs.values()), 1.0, atol=1e-3)
    tilted = timer.tilted_weights(np.full(4, 0.25), factors, probs, tilt_strength=0.5)
    assert np.isclose(np.sum(tilted), 1.0, atol=1e-6)

    hmm = GaussianRegimeModel(n_states=3)
    s_prob, w_hmm = hmm.fit_and_filter(ds.benchmark_returns[1:], F_mat)
    assert np.isclose(np.sum(s_prob), 1.0, atol=1e-6)
    assert np.isclose(np.sum(w_hmm), 1.0, atol=1e-6)


def test_ai_ml_models_and_partial_timing():
    rng = np.random.default_rng(9)
    F = rng.normal(0.004, 0.025, size=(48, 5))
    M = rng.normal(0.0, 1.0, size=(48, 3))

    _, w_ridge = RidgeFactorPredictor().fit_predict_weights(F, M)
    _, w_gbdt = GradientBoostedFactorModel(n_estimators=10).fit_predict_weights(F, M)
    w_ts = ts_momentum_factor_weights(F)
    w_part = apply_partial_timing(np.full(5, 0.2), w_ridge, tilt_strength=0.35)

    for w in (w_ridge, w_gbdt, w_ts, w_part):
        assert np.isclose(np.sum(w), 1.0, atol=1e-6)
        assert np.all(w >= 0)

    imp = LassoFactorSelector().fit_importance(F, F @ np.array([0.4, 0.3, 0.0, 0.2, 0.1]), ["a", "b", "c", "d", "e"])
    assert np.isclose(sum(imp.values()), 1.0, atol=1e-3)

    bandit = AdaptiveBanditFactorRotator(n_factors=5)
    wb = bandit.step(F[-1], np.std(F, axis=0))
    assert np.isclose(np.sum(wb), 1.0, atol=1e-6)


def test_risk_model_crash_guard_and_stress():
    ds = generate_market_dataset(n_assets=30, n_periods=60, seed=19)
    factors = ["value", "quality", "momentum"]
    scores = FactorEngine().compute_scores(ds, styles=factors)
    ls = compute_factor_returns(scores, ds.returns)
    F_mat = np.column_stack([ls[f][1:] for f in factors])
    exp_t = np.column_stack([scores[f][-1] for f in factors])

    w = np.full(30, 1.0 / 30)
    wb = ds.market_cap[-1] / np.sum(ds.market_cap[-1])
    rm = FactorRiskModel(use_ewma=True)
    decomp = rm.estimate_and_decompose(w, wb, exp_t, F_mat[-24:], ds.returns[-24:], factors)
    assert decomp["total_ann_vol"] > 0
    assert np.isclose(decomp["systematic_risk_share"] + decomp["idiosyncratic_risk_share"], 1.0, atol=1e-3)

    guard = FactorCrashGuard(dd_trigger=-0.05)
    w_adj, scale = guard.adjust_weights(w, wb, [-0.04, -0.05, -0.04, -0.03], F_mat[-24:], ds.returns[-24:])
    assert scale < 1.0
    assert np.isclose(np.sum(w_adj), 1.0, atol=1e-6)

    metrics = compute_performance_metrics(ds.benchmark_returns[1:] + 0.002, ds.benchmark_returns[1:], np.full(59, 0.1))
    assert "sharpe_ratio" in metrics and "cvar_95_monthly" in metrics

    stress = run_stress_tests(0.92, decomp["portfolio_factor_exposures"], ds.benchmark_returns[1:])
    assert len(stress["scenarios"]) == 5
    assert stress["reverse_stress_test"]["implied_market_shock"] < 0
