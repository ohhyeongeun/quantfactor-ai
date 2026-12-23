"""Pure-NumPy AI & Machine Learning engines for factor selection, weighting, and dynamic rotation.

Implements:
    - RidgeFactorPredictor (L2-regularized factor return forecasting, Ch. 14.3.5)
    - LassoFactorSelector (L1 coordinate descent sparse factor selection & importance, Ch. 14.2.4)
    - GradientBoostedFactorModel (Pure-NumPy GBDT for nonlinear factor interactions, Ch. 15.5)
    - AdaptiveBanditFactorRotator (RL/Policy-Gradient IR-maximizing factor rotation, Ch. 15.5.4 & 17.4.2)
    - Time-Series Momentum & Partial Timing (Ch. 16.3.4 & 16.4.3)
"""

from __future__ import annotations

import numpy as np

from quantfactor.portfolio.optimizers import project_capped_simplex


def _build_lagged_features(
    factor_returns: np.ndarray,
    macro_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build lagged features X[t-1] -> target Y[t] (zero look-ahead)."""
    T, K = factor_returns.shape
    rows = []
    targets = []
    for t in range(3, T):
        f_1m = factor_returns[t - 1]
        f_3m = np.mean(factor_returns[t - 3 : t], axis=0)
        f_vol = np.std(factor_returns[max(0, t - 6) : t], axis=0)
        feat = np.concatenate([f_1m, f_3m, f_vol])
        if macro_matrix is not None:
            feat = np.concatenate([feat, macro_matrix[t - 1]])
        rows.append(feat)
        targets.append(factor_returns[t])
    return np.asarray(rows, dtype=float), np.asarray(targets, dtype=float)


class RidgeFactorPredictor:
    """Multi-output Ridge Regression for factor return prediction & weight optimization."""

    def __init__(self, l2_alpha: float = 10.0) -> None:
        self.l2_alpha = l2_alpha
        self.coef_: np.ndarray | None = None
        self.mean_x_: np.ndarray | None = None
        self.std_x_: np.ndarray | None = None
        self.mean_y_: np.ndarray | None = None

    def fit_predict_weights(
        self,
        factor_returns_window: np.ndarray,
        macro_window: np.ndarray | None = None,
        max_weight: float = 0.55,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit on rolling window and predict next-period factor returns & optimal weights."""
        T, K = factor_returns_window.shape
        if T < 10:
            return np.zeros(K), np.full(K, 1.0 / K)

        X, Y = _build_lagged_features(factor_returns_window, macro_window)
        self.mean_x_ = np.mean(X, axis=0)
        self.std_x_ = np.std(X, axis=0) + 1e-8
        Xn = (X - self.mean_x_) / self.std_x_
        self.mean_y_ = np.mean(Y, axis=0)
        Yc = Y - self.mean_y_

        p = Xn.shape[1]
        A = Xn.T @ Xn + self.l2_alpha * np.eye(p)
        B = Xn.T @ Yc
        self.coef_ = np.linalg.solve(A, B)

        # Latest feature vector at time T-1 (predicting T)
        f_1m = factor_returns_window[-1]
        f_3m = np.mean(factor_returns_window[-3:], axis=0)
        f_vol = np.std(factor_returns_window[max(0, T - 6) :], axis=0)
        x_now = np.concatenate([f_1m, f_3m, f_vol])
        if macro_window is not None:
            x_now = np.concatenate([x_now, macro_window[-1]])
        x_now_n = (x_now - self.mean_x_) / self.std_x_

        pred = self.mean_y_ + x_now_n @ self.coef_
        # Convert predicted returns to risk-scaled softmax weights
        f_vols = np.std(factor_returns_window, axis=0) + 1e-6
        scores = pred / f_vols
        scores = np.clip(scores, -2.5, 2.5)
        w = np.exp(1.8 * (scores - np.max(scores)))
        w /= np.sum(w)
        return pred, project_capped_simplex(w, 0.03, max_weight)


class LassoFactorSelector:
    """Coordinate-Descent Lasso for sparse factor selection and feature importance (Ch. 14.2.4)."""

    def __init__(self, l1_alpha: float = 0.002, max_iter: int = 200) -> None:
        self.l1_alpha = l1_alpha
        self.max_iter = max_iter

    def fit_importance(
        self,
        factor_returns: np.ndarray,
        target_returns: np.ndarray,
        factor_names: list[str],
    ) -> dict[str, float]:
        """Compute normalized L1 factor importance scores."""
        X = np.asarray(factor_returns, dtype=float)
        y = np.asarray(target_returns, dtype=float)
        T, K = X.shape
        if T < 6:
            return {n: round(1.0 / K, 4) for n in factor_names}

        Xn = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-8)
        yc = y - np.mean(y)
        beta = np.zeros(K, dtype=float)
        col_norm_sq = np.sum(Xn**2, axis=0) / T + 1e-12

        for _ in range(self.max_iter):
            beta_old = beta.copy()
            for j in range(K):
                resid = yc - (Xn @ beta - Xn[:, j] * beta[j])
                rho = float(Xn[:, j] @ resid) / T
                if rho > self.l1_alpha:
                    beta[j] = (rho - self.l1_alpha) / col_norm_sq[j]
                elif rho < -self.l1_alpha:
                    beta[j] = (rho + self.l1_alpha) / col_norm_sq[j]
                else:
                    beta[j] = 0.0
            if np.max(np.abs(beta - beta_old)) < 1e-6:
                break

        imp = np.abs(beta)
        s = float(np.sum(imp))
        if s < 1e-10:
            imp = np.full(K, 1.0 / K)
        else:
            imp = imp / s
        return {name: round(float(val), 4) for name, val in zip(factor_names, imp, strict=True)}


class _DecisionStump:
    """Lightweight depth-1 regression stump for pure-NumPy GBDT."""

    def __init__(self) -> None:
        self.feature_idx: int = 0
        self.threshold: float = 0.0
        self.left_val: float = 0.0
        self.right_val: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> _DecisionStump:
        n_samples, n_features = X.shape
        best_loss = float("inf")
        for j in range(n_features):
            col = X[:, j]
            qs = np.quantile(col, [0.25, 0.5, 0.75])
            for thr in qs:
                left = col <= thr
                right = ~left
                if np.sum(left) < 2 or np.sum(right) < 2:
                    continue
                lv = float(np.mean(y[left]))
                rv = float(np.mean(y[right]))
                loss = float(np.sum((y[left] - lv) ** 2) + np.sum((y[right] - rv) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    self.feature_idx = j
                    self.threshold = float(thr)
                    self.left_val = lv
                    self.right_val = rv
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(X[:, self.feature_idx] <= self.threshold, self.left_val, self.right_val)


class GradientBoostedFactorModel:
    """Pure-NumPy Gradient Boosted Trees (GBDT) for nonlinear factor return prediction (Ch. 15.5.2)."""

    def __init__(self, n_estimators: int = 18, learning_rate: float = 0.12) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.feature_importance_: np.ndarray | None = None

    def fit_predict_weights(
        self,
        factor_returns_window: np.ndarray,
        macro_window: np.ndarray | None = None,
        max_weight: float = 0.55,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Train an ensemble of boosted trees per factor and derive nonlinear dynamic factor weights."""
        T, K = factor_returns_window.shape
        if T < 12:
            return np.zeros(K), np.full(K, 1.0 / K)

        X, Y = _build_lagged_features(factor_returns_window, macro_window)
        f_1m = factor_returns_window[-1]
        f_3m = np.mean(factor_returns_window[-3:], axis=0)
        f_vol = np.std(factor_returns_window[max(0, T - 6) :], axis=0)
        x_now = np.concatenate([f_1m, f_3m, f_vol])
        if macro_window is not None:
            x_now = np.concatenate([x_now, macro_window[-1]])
        x_now = x_now.reshape(1, -1)

        preds = np.zeros(K, dtype=float)
        feat_counts = np.zeros(X.shape[1], dtype=float)

        for k in range(K):
            yk = Y[:, k]
            base = float(np.mean(yk))
            pred_train = np.full(len(yk), base)
            pred_test = base
            for _ in range(self.n_estimators):
                resid = yk - pred_train
                stump = _DecisionStump().fit(X, resid)
                pred_train += self.learning_rate * stump.predict(X)
                pred_test += self.learning_rate * float(stump.predict(x_now)[0])
                feat_counts[stump.feature_idx] += 1.0
            preds[k] = pred_test

        self.feature_importance_ = feat_counts / max(float(np.sum(feat_counts)), 1.0)
        f_vols = np.std(factor_returns_window, axis=0) + 1e-6
        z = np.clip(preds / f_vols, -2.5, 2.5)
        w = np.exp(1.6 * (z - np.max(z)))
        w /= np.sum(w)
        return preds, project_capped_simplex(w, 0.03, max_weight)


class AdaptiveBanditFactorRotator:
    """RL-inspired Multiplicative-Weights / Policy-Gradient IR Optimizer (Ch. 15.5.4 & 17.4.2).

    Maximizes risk- and cost-adjusted reward:
        Reward_t = alpha_t - lambda_risk * var_t - cost_penalty * turnover_t
    """

    def __init__(
        self,
        n_factors: int,
        learning_rate: float = 1.8,
        risk_aversion: float = 4.0,
        cost_penalty: float = 0.002,
    ) -> None:
        self.n_factors = n_factors
        self.lr = learning_rate
        self.risk_aversion = risk_aversion
        self.cost_penalty = cost_penalty
        self.logits = np.zeros(n_factors, dtype=float)
        self.weights = np.full(n_factors, 1.0 / max(n_factors, 1), dtype=float)

    def step(self, realized_factor_returns: np.ndarray, factor_vols: np.ndarray) -> np.ndarray:
        """Update policy weights using realized risk-adjusted factor rewards."""
        rewards = realized_factor_returns - self.risk_aversion * (factor_vols**2)
        centered = rewards - float(np.mean(rewards))
        # Decay logits gently for mean-reverting non-stationary markets
        self.logits = 0.90 * self.logits + self.lr * centered
        shifted = self.logits - np.max(self.logits)
        w = np.exp(shifted)
        w /= np.sum(w)
        # Cost-aware smoothing toward new weights
        new_w = 0.65 * self.weights + 0.35 * w
        self.weights = project_capped_simplex(new_w, 0.03, 0.55)
        return self.weights.copy()


def ts_momentum_factor_weights(
    factor_returns_window: np.ndarray,
    lookback_short: int = 3,
    lookback_long: int = 12,
    max_weight: float = 0.55,
) -> np.ndarray:
    """Time-Series Momentum Adaptive Factor Timing (Ch. 16.3.4)."""
    T, K = factor_returns_window.shape
    if T < 4:
        return np.full(K, 1.0 / K)
    s_ret = np.mean(factor_returns_window[-min(T, lookback_short) :], axis=0)
    l_ret = np.mean(factor_returns_window[-min(T, lookback_long) :], axis=0)
    vol = np.std(factor_returns_window[-min(T, lookback_long) :], axis=0) + 1e-6
    signal = (0.45 * s_ret + 0.55 * l_ret) / vol
    signal = np.clip(signal, -2.5, 2.5)
    w = np.exp(1.4 * (signal - np.max(signal)))
    w /= np.sum(w)
    return project_capped_simplex(w, 0.03, max_weight)


def apply_partial_timing(
    static_weights: np.ndarray,
    tactical_weights: np.ndarray,
    tilt_strength: float = 0.35,
    max_weight: float = 0.60,
) -> np.ndarray:
    """Partial Timing Approach (Ch. 16.4.3): blend strategic core + bounded tactical tilt."""
    lam = float(np.clip(tilt_strength, 0.0, 1.0))
    w = (1.0 - lam) * static_weights + lam * tactical_weights
    return project_capped_simplex(w, 0.02, max_weight)
