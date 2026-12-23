"""Factor Risk Model (Sigma = B * Sigma_F * B^T + D), TE Targeting, and Crash Protection (Ch. 17.1 & 17.4.4)."""

from __future__ import annotations

import numpy as np

from quantfactor.portfolio.optimizers import ewma_covariance, ledoit_wolf_covariance


class FactorRiskModel:
    """Decomposes portfolio variance into systematic factor risk and idiosyncratic stock risk."""

    def __init__(self, use_ewma: bool = True, ewma_decay: float = 0.94) -> None:
        self.use_ewma = use_ewma
        self.ewma_decay = ewma_decay

    def estimate_and_decompose(
        self,
        portfolio_weights: np.ndarray,
        benchmark_weights: np.ndarray,
        exposures_t: np.ndarray,  # (N, K) cross-sectional factor exposures at t
        factor_returns_window: np.ndarray,  # (W, K)
        asset_returns_window: np.ndarray,  # (W, N)
        factor_names: list[str],
    ) -> dict[str, object]:
        """Estimate factor covariance Sigma_F and idiosyncratic variance D, and decompose risk."""
        w = np.asarray(portfolio_weights, dtype=float)
        wb = np.asarray(benchmark_weights, dtype=float)
        active_w = w - wb
        B = np.asarray(exposures_t, dtype=float)  # (N, K)

        if self.use_ewma:
            sigma_f = ewma_covariance(factor_returns_window, decay=self.ewma_decay)
        else:
            sigma_f = ledoit_wolf_covariance(factor_returns_window)

        # Estimate idiosyncratic variance per asset via regression residuals
        W, N = asset_returns_window.shape
        K = factor_returns_window.shape[1]
        if W > K + 2:
            X = np.column_stack([np.ones(W), factor_returns_window])
            coef, _, _, _ = np.linalg.lstsq(X, asset_returns_window, rcond=None)
            resid = asset_returns_window - X @ coef
            idio_var = np.var(resid, axis=0, ddof=1)
        else:
            idio_var = np.var(asset_returns_window, axis=0) * 0.5
        idio_var = np.maximum(idio_var, 1e-6)

        # Portfolio systematic vs idiosyncratic variance (annualized)
        port_exp = w @ B  # (K,)
        sys_var_m = float(port_exp @ sigma_f @ port_exp)
        idio_var_m = float(np.sum((w**2) * idio_var))
        total_var_m = max(sys_var_m + idio_var_m, 1e-12)

        # Active tracking error decomposition
        act_exp = active_w @ B
        act_sys_var_m = float(act_exp @ sigma_f @ act_exp)
        act_idio_var_m = float(np.sum((active_w**2) * idio_var))
        act_total_var_m = max(act_sys_var_m + act_idio_var_m, 1e-12)

        # Factor-level marginal risk contributions to systematic variance
        sigma_f_beta = sigma_f @ port_exp
        factor_rc: dict[str, float] = {}
        for i, name in enumerate(factor_names):
            rc = float(port_exp[i] * sigma_f_beta[i]) / max(sys_var_m, 1e-12)
            factor_rc[name] = round(rc, 4)

        return {
            "total_ann_vol": round(float(np.sqrt(total_var_m * 12)), 4),
            "systematic_ann_vol": round(float(np.sqrt(max(sys_var_m, 0.0) * 12)), 4),
            "idiosyncratic_ann_vol": round(float(np.sqrt(max(idio_var_m, 0.0) * 12)), 4),
            "systematic_risk_share": round(float(sys_var_m / total_var_m), 4),
            "idiosyncratic_risk_share": round(float(idio_var_m / total_var_m), 4),
            "predicted_tracking_error": round(float(np.sqrt(act_total_var_m * 12)), 4),
            "active_factor_exposures": {name: round(float(act_exp[i]), 4) for i, name in enumerate(factor_names)},
            "portfolio_factor_exposures": {name: round(float(port_exp[i]), 4) for i, name in enumerate(factor_names)},
            "factor_risk_contributions": factor_rc,
            "factor_covariance_ann": (sigma_f * 12.0).tolist(),
        }


class FactorCrashGuard:
    """Dynamic Factor Crash Protection & Tracking-Error Targeting (Ch. 7.4 & Ch. 17.4.4).

    Monitors realized drawdown, factor volatility spikes, and predicted tracking error,
    blending active portfolio weights smoothly toward the benchmark during stress episodes.
    """

    def __init__(
        self,
        vol_spike_ratio: float = 1.65,
        dd_trigger: float = -0.10,
        target_te: float | None = None,
        min_active_scale: float = 0.35,
    ) -> None:
        self.vol_spike_ratio = vol_spike_ratio
        self.dd_trigger = dd_trigger
        self.target_te = target_te
        self.min_active_scale = min_active_scale

    def adjust_weights(
        self,
        target_weights: np.ndarray,
        benchmark_weights: np.ndarray,
        portfolio_returns_so_far: list[float],
        factor_returns_window: np.ndarray,
        asset_returns_window: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Return (risk_adjusted_weights, active_scale_in_[min_scale, 1.0])."""
        scale = 1.0

        # 1. Volatility spike detection across active factor sleeves
        if factor_returns_window.shape[0] >= 12:
            short_vol = float(np.mean(np.std(factor_returns_window[-3:], axis=0)))
            long_vol = float(np.mean(np.std(factor_returns_window, axis=0))) + 1e-8
            ratio = short_vol / long_vol
            if ratio > self.vol_spike_ratio:
                scale = min(scale, max(self.min_active_scale, self.vol_spike_ratio / ratio))

        # 2. Trailing portfolio drawdown circuit breaker
        if len(portfolio_returns_so_far) >= 4:
            r_arr = np.asarray(portfolio_returns_so_far, dtype=float)
            wealth = np.cumprod(1.0 + r_arr)
            cur_dd = float(wealth[-1] / np.max(wealth) - 1.0)
            if cur_dd < self.dd_trigger:
                dd_scale = np.clip(1.0 + (cur_dd - self.dd_trigger) * 3.0, self.min_active_scale, 1.0)
                scale = min(scale, float(dd_scale))

        # 3. Ex-ante Tracking Error targeting (if target_te configured)
        if self.target_te is not None and asset_returns_window.shape[0] >= 8:
            act_w = target_weights - benchmark_weights
            act_rets = asset_returns_window @ act_w
            est_te = float(np.std(act_rets, ddof=1) * np.sqrt(12))
            if est_te > self.target_te and est_te > 1e-8:
                scale = min(scale, max(self.min_active_scale, self.target_te / est_te))

        scale = float(np.clip(scale, self.min_active_scale, 1.0))
        if scale >= 0.999:
            return target_weights, 1.0

        # Shrink active bet (w - w_bm) toward benchmark while preserving sum=1, w>=0
        adjusted = benchmark_weights + scale * (target_weights - benchmark_weights)
        adjusted = np.maximum(adjusted, 0.0)
        adjusted /= np.sum(adjusted)
        return adjusted, round(scale, 4)
