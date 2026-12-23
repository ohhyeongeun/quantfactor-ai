"""Unit tests for covariance estimators, portfolio optimizers, constraints, and rebalancing."""

import numpy as np

from quantfactor.portfolio.construction import apply_portfolio_constraints
from quantfactor.portfolio.optimizers import (
    correlation_aware_weights,
    equal_weights,
    ewma_covariance,
    hybrid_weights,
    inverse_volatility_weights,
    ir_weights,
    ledoit_wolf_covariance,
    max_sharpe_weights,
    minimum_variance_weights,
    risk_contributions,
    risk_parity_weights,
)
from quantfactor.portfolio.rebalancing import RebalanceController
from quantfactor.types import PortfolioConstraints


def _sample_returns():
    rng = np.random.default_rng(123)
    scales = np.array([0.02, 0.03, 0.05, 0.015, 0.04])
    base = rng.normal(0.005, 1.0, size=(60, 5)) * scales
    base[:, 1] += 0.3 * base[:, 0]
    return base


def test_covariance_positive_definite():
    X = _sample_returns()
    lw = ledoit_wolf_covariance(X)
    ew = ewma_covariance(X)
    assert lw.shape == (5, 5)
    assert np.all(np.linalg.eigvalsh(lw) > 0)
    assert np.all(np.linalg.eigvalsh(ew) > 0)


def test_risk_parity_equalizes_risk_contributions():
    X = _sample_returns()
    cov = ledoit_wolf_covariance(X)
    w_rp = risk_parity_weights(cov)
    assert np.isclose(np.sum(w_rp), 1.0, atol=1e-6)
    assert np.all(w_rp > 0)
    rc = risk_contributions(w_rp, cov)
    # All 5 risk contributions should be very close to 1/5 = 0.20
    assert np.allclose(rc, 0.20, atol=1e-3)


def test_all_optimizers_valid_simplex():
    X = _sample_returns()
    cov = ledoit_wolf_covariance(X)
    mu = np.mean(X, axis=0)

    for w in [
        equal_weights(5),
        inverse_volatility_weights(cov, max_weight=0.5),
        ir_weights(mu, cov, max_weight=0.5),
        correlation_aware_weights(mu, cov, max_weight=0.5),
        risk_parity_weights(cov, max_weight=0.5),
        minimum_variance_weights(cov, max_weight=0.5),
        max_sharpe_weights(mu, cov, max_weight=0.5),
        hybrid_weights(mu, cov, alpha=0.5, max_weight=0.5),
    ]:
        assert np.isclose(np.sum(w), 1.0, atol=1e-6)
        assert np.all(w >= -1e-9)
        assert np.max(w) <= 0.5001

    # MVP should have lower or equal variance than Equal Weight
    w_eq = equal_weights(5)
    w_mvp = minimum_variance_weights(cov)
    assert float(w_mvp @ cov @ w_mvp) <= float(w_eq @ cov @ w_eq) + 1e-8


def test_constraints_and_rebalancing():
    raw = np.array([0.40, 0.30, 0.15, 0.10, 0.05])
    sectors = ["Tech", "Tech", "Fin", "Health", "Energy"]
    adv = np.array([50.0, 50.0, 50.0, 0.1, 50.0])  # Stock 3 is illiquid
    constraints = PortfolioConstraints(max_weight=0.35, max_sector_weight=0.60, min_adv_usd=1.0, max_turnover=0.20)
    prev = np.array([0.25, 0.25, 0.25, 0.0, 0.25])

    w = apply_portfolio_constraints(raw, sectors, adv, constraints, prev_weights=prev)
    assert np.isclose(np.sum(w), 1.0, atol=1e-6)
    assert w[3] == 0.0
    assert 0.5 * np.sum(np.abs(w - prev)) <= 0.2001

    for mode in ("periodic", "threshold", "cost_aware", "adaptive_rl"):
        ctrl = RebalanceController(mode=mode, freq_months=1, drift_threshold=0.05)
        w_exec, to, _ = ctrl.decide(1, prev, w, expected_alpha_gain=0.01, market_vol=0.18)
        assert np.isclose(np.sum(w_exec), 1.0, atol=1e-6)
        assert to >= 0.0
