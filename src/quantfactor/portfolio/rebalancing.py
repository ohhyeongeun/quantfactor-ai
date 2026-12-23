"""Portfolio rebalancing strategies: Periodic, Threshold, Cost-Aware, and Adaptive RL (Ch. 15.4)."""

from __future__ import annotations

import numpy as np


class RebalanceController:
    """Controls trade execution timing and partial trade sizing to optimize net return after costs."""

    def __init__(
        self,
        mode: str = "periodic",
        freq_months: int = 1,
        drift_threshold: float = 0.04,
        cost_bps: float = 15.0,
    ) -> None:
        self.mode = mode
        self.freq_months = max(1, freq_months)
        self.drift_threshold = drift_threshold
        self.cost_rate = cost_bps / 10000.0

    def decide(
        self,
        step_idx: int,
        current_weights: np.ndarray,
        target_weights: np.ndarray,
        expected_alpha_gain: float = 0.002,
        market_vol: float = 0.16,
    ) -> tuple[np.ndarray, float, bool]:
        """Return (executed_weights, one_way_turnover, did_rebalance)."""
        if step_idx == 0:
            return target_weights.copy(), 0.0, True

        diff = target_weights - current_weights
        full_turnover = 0.5 * float(np.sum(np.abs(diff)))
        max_drift = float(np.max(np.abs(diff)))

        if self.mode == "periodic":
            if step_idx % self.freq_months == 0:
                return target_weights.copy(), full_turnover, True
            return current_weights.copy(), 0.0, False

        if self.mode == "threshold":
            # Rebalance only when L1 drift or max weight drift exceeds threshold
            if full_turnover >= self.drift_threshold or max_drift >= self.drift_threshold * 0.6:
                return target_weights.copy(), full_turnover, True
            return current_weights.copy(), 0.0, False

        if self.mode == "cost_aware":
            # Transaction-Cost Optimization (Ch. 15.4.3):
            # Execute a partial trade only where marginal alpha gain exceeds round-trip cost
            est_cost = 2.0 * self.cost_rate * full_turnover
            if expected_alpha_gain <= est_cost * 1.15:
                return current_weights.copy(), 0.0, False
            # Soft-threshold tiny weight changes (< 0.4%) to suppress churn
            trade = np.where(np.abs(diff) < 0.004, 0.0, diff)
            new_w = np.maximum(current_weights + trade, 0.0)
            s = float(np.sum(new_w))
            new_w = new_w / s if s > 1e-12 else current_weights.copy()
            to = 0.5 * float(np.sum(np.abs(new_w - current_weights)))
            return new_w, to, to > 1e-6

        if self.mode == "adaptive_rl":
            # Adaptive dynamic threshold (Ch. 15.4.4):
            # Raise drift band when volatility spikes to avoid costly whipsaw trades;
            # tighten band in calm trending markets.
            vol_ratio = np.clip(market_vol / 0.16, 0.6, 2.5)
            dynamic_band = self.drift_threshold * (0.65 + 0.55 * vol_ratio)
            if full_turnover < dynamic_band:
                return current_weights.copy(), 0.0, False
            # Partial move toward target (no-trade zone boundary projection)
            move_frac = np.clip(1.0 - (dynamic_band * 0.5) / max(full_turnover, 1e-9), 0.25, 1.0)
            new_w = current_weights + move_frac * diff
            new_w = np.maximum(new_w, 0.0)
            new_w /= np.sum(new_w)
            to = 0.5 * float(np.sum(np.abs(new_w - current_weights)))
            return new_w, to, True

        raise ValueError(f"Unknown rebalance mode: {self.mode}")
