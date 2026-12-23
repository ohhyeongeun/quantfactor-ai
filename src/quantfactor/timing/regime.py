"""Macro-based factor timing and Gaussian Markov Regime-Switching models (Ch. 16.2 & Ch. 16.3)."""

from __future__ import annotations

import numpy as np

from quantfactor.data.simulator import REGIME_NAMES
from quantfactor.portfolio.optimizers import project_capped_simplex

# Economically grounded strategic tilts per macro regime (Ch. 16.2)
REGIME_FACTOR_TILTS: dict[str, dict[str, float]] = {
    "Recovery": {
        "value": 1.45,
        "size": 1.35,
        "growth": 1.15,
        "efficiency": 1.10,
        "analyst": 1.05,
        "investor_activity": 1.05,
        "quality": 0.85,
        "momentum": 0.80,
        "dividend": 0.80,
        "volatility": 0.70,
    },
    "Expansion": {
        "momentum": 1.45,
        "growth": 1.35,
        "analyst": 1.25,
        "investor_activity": 1.15,
        "quality": 1.05,
        "efficiency": 1.05,
        "value": 0.90,
        "size": 0.95,
        "dividend": 0.80,
        "volatility": 0.80,
    },
    "Slowdown": {
        "quality": 1.40,
        "volatility": 1.35,
        "dividend": 1.25,
        "efficiency": 1.20,
        "analyst": 0.95,
        "value": 0.90,
        "momentum": 0.85,
        "investor_activity": 0.85,
        "growth": 0.75,
        "size": 0.65,
    },
    "Contraction": {
        "volatility": 1.55,
        "quality": 1.50,
        "dividend": 1.35,
        "efficiency": 1.10,
        "analyst": 0.85,
        "investor_activity": 0.80,
        "value": 0.75,
        "growth": 0.60,
        "momentum": 0.55,
        "size": 0.55,
    },
}


class MacroCycleTimer:
    """Classifies macroeconomic state from growth, inflation, rates, credit spreads, and VIX."""

    def classify(self, macro: dict[str, np.ndarray], t: int) -> tuple[str, dict[str, float]]:
        """Return (regime_name, soft_regime_probabilities) using only information available at <= t."""
        gdp = float(macro["gdp_growth"][t])
        inf = float(macro["inflation"][t])
        spread = float(macro["credit_spread"][t])
        vix = float(macro["vix"][t])
        gdp_prev = float(macro["gdp_growth"][max(0, t - 3)])
        gdp_delta = gdp - gdp_prev

        # Soft distance-based scoring against canonical macro centroids
        # (gdp, inflation, credit_spread, vix, gdp_delta)
        obs = np.array([gdp, inf, spread, vix, gdp_delta], dtype=float)
        centroids = np.array(
            [
                [2.6, 1.9, 1.5, 17.5, 0.9],   # Recovery
                [3.1, 2.5, 1.0, 14.0, 0.2],   # Expansion
                [1.1, 3.8, 2.2, 22.0, -0.8],  # Slowdown
                [-1.4, 2.2, 4.0, 33.0, -1.2], # Contraction
            ],
            dtype=float,
        )
        scales = np.array([1.6, 1.2, 1.0, 7.0, 1.0], dtype=float)
        dists = np.sum(((obs[None, :] - centroids) / scales[None, :]) ** 2, axis=1)
        logits = -0.5 * dists
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)

        best_idx = int(np.argmax(probs))
        prob_map = {REGIME_NAMES[i]: round(float(probs[i]), 4) for i in range(4)}
        return REGIME_NAMES[best_idx], prob_map

    def tilted_weights(
        self,
        base_weights: np.ndarray,
        factor_names: list[str],
        regime_probs: dict[str, float],
        tilt_strength: float = 0.5,
    ) -> np.ndarray:
        """Apply probability-weighted macro regime tilts to strategic factor weights."""
        multipliers = np.zeros(len(factor_names), dtype=float)
        for reg_name, prob in regime_probs.items():
            tilt_dict = REGIME_FACTOR_TILTS[reg_name]
            for i, fname in enumerate(factor_names):
                multipliers[i] += prob * tilt_dict.get(fname, 1.0)

        blended_mult = (1.0 - tilt_strength) + tilt_strength * multipliers
        w = base_weights * blended_mult
        w = np.maximum(w, 0.01)
        w /= np.sum(w)
        return project_capped_simplex(w, 0.02, 0.60)


class GaussianRegimeModel:
    """2-to-4 state Gaussian Markov Regime-Switching Model (HMM filter, Ch. 16.3.2).

    Identifies calm/bullish vs stressed/bearish regimes from benchmark returns and volatility,
    then allocates dynamically toward factors that excelled in each filtered state.
    """

    def __init__(self, n_states: int = 3) -> None:
        self.n_states = n_states
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None
        self.trans_: np.ndarray | None = None
        self.state_factor_ir_: np.ndarray | None = None

    def fit_and_filter(
        self,
        benchmark_window: np.ndarray,
        factor_returns_window: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit a diagonal-Gaussian HMM via EM on the rolling window and return (state_probs_t, regime_weights)."""
        T = len(benchmark_window)
        K = factor_returns_window.shape[1]
        if T < 12:
            return np.full(self.n_states, 1.0 / self.n_states), np.full(K, 1.0 / K)

        # Feature vector per month: [return, abs(return) as vol proxy]
        feats = np.column_stack([benchmark_window, np.abs(benchmark_window)])
        # Initialize states ordered from worst (bear/stress) to best (bull/calm)
        qs = np.linspace(0.2, 0.8, self.n_states)
        means = np.column_stack([
            np.quantile(feats[:, 0], qs),
            np.quantile(feats[:, 1], 1.0 - qs),
        ])
        variances = np.tile(np.var(feats, axis=0) + 1e-5, (self.n_states, 1))
        trans = np.full((self.n_states, self.n_states), 0.10 / max(self.n_states - 1, 1))
        np.fill_diagonal(trans, 0.90)

        # Run lightweight EM (12 iterations is plenty for 2D rolling macro series)
        gamma = np.full((T, self.n_states), 1.0 / self.n_states)
        for _ in range(12):
            # Emission likelihoods
            log_b = np.zeros((T, self.n_states))
            for s in range(self.n_states):
                diff = feats - means[s]
                log_b[:, s] = -0.5 * np.sum(np.log(2 * np.pi * variances[s]) + (diff**2) / variances[s], axis=1)
            log_b -= np.max(log_b, axis=1, keepdims=True)
            B = np.exp(log_b) + 1e-12

            # Forward pass (filtered probabilities — zero look-ahead!)
            alpha = np.zeros((T, self.n_states))
            alpha[0] = (1.0 / self.n_states) * B[0]
            alpha[0] /= np.sum(alpha[0])
            for t in range(1, T):
                pred = alpha[t - 1] @ trans
                alpha[t] = pred * B[t]
                alpha[t] /= np.sum(alpha[t])
            gamma = alpha

            # M-step
            for s in range(self.n_states):
                w_s = gamma[:, s]
                denom = float(np.sum(w_s)) + 1e-8
                means[s] = np.sum(w_s[:, None] * feats, axis=0) / denom
                diff = feats - means[s]
                variances[s] = np.sum(w_s[:, None] * (diff**2), axis=0) / denom + 1e-5

        # Sort states by mean return descending (0=Bull, 1=Neutral, 2=Stress)
        order = np.argsort(means[:, 0])[::-1]
        gamma = gamma[:, order]
        self.means_ = means[order]
        self.vars_ = variances[order]
        self.trans_ = trans

        # Compute probability-weighted expected factor IR in each state
        state_weights = np.zeros((self.n_states, K))
        for s in range(self.n_states):
            ws = gamma[:, s]
            ws = ws / (np.sum(ws) + 1e-8)
            mu_s = np.sum(ws[:, None] * factor_returns_window, axis=0)
            var_s = np.sum(ws[:, None] * ((factor_returns_window - mu_s) ** 2), axis=0) + 1e-5
            ir_s = np.maximum(mu_s / np.sqrt(var_s), 0.02)
            state_weights[s] = ir_s / np.sum(ir_s)

        # Next-period predicted state probability
        cur_prob = gamma[-1] @ trans
        cur_prob /= np.sum(cur_prob)
        w_dyn = cur_prob @ state_weights
        w_dyn = project_capped_simplex(w_dyn, 0.03, 0.55)
        return cur_prob, w_dyn
