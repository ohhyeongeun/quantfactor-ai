"""Factor & portfolio covariance estimators and optimization engines (Ch. 14 & Ch. 15).

All solvers are pure NumPy with deterministic convergence and strict simplex / box constraints.
"""

from __future__ import annotations

import numpy as np


def ledoit_wolf_covariance(returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf constant-correlation shrinkage covariance estimator (Ch. 14.3.3 & 17.1.1)."""
    X = np.asarray(returns, dtype=float)
    if X.ndim != 2 or X.shape[0] < 3:
        k = X.shape[1] if X.ndim == 2 else 1
        return np.eye(k) * 0.01
    T, N = X.shape
    Xc = X - np.mean(X, axis=0, keepdims=True)
    S = (Xc.T @ Xc) / max(T - 1, 1)

    # Constant-correlation target matrix F
    var = np.diag(S)
    std = np.sqrt(np.maximum(var, 1e-12))
    outer_std = np.outer(std, std)
    corr = S / np.maximum(outer_std, 1e-12)
    np.fill_diagonal(corr, 1.0)
    if N > 1:
        r_bar = (np.sum(corr) - N) / (N * (N - 1))
    else:
        r_bar = 0.0
    F = r_bar * outer_std
    np.fill_diagonal(F, var)

    # Analytical shrinkage intensity (simplified Ledoit-Wolf)
    gamma = float(np.sum((S - F) ** 2))
    if gamma < 1e-14:
        return S + np.eye(N) * 1e-8

    pi_mat = np.zeros((N, N), dtype=float)
    for t in range(T):
        outer = np.outer(Xc[t], Xc[t])
        pi_mat += (outer - S) ** 2
    pi_sum = float(np.sum(pi_mat)) / T
    delta = float(np.clip((pi_sum / T) / gamma, 0.05, 0.85))
    shrunk = delta * F + (1.0 - delta) * S
    # Ensure positive definiteness
    eigvals, eigvecs = np.linalg.eigh(shrunk)
    eigvals = np.maximum(eigvals, 1e-8)
    return (eigvecs * eigvals) @ eigvecs.T


def ewma_covariance(returns: np.ndarray, decay: float = 0.94) -> np.ndarray:
    """Exponentially Weighted Moving Average (EWMA) covariance matrix (Ch. 15.2.2)."""
    X = np.asarray(returns, dtype=float)
    T, N = X.shape
    if T < 3:
        return np.eye(N) * 0.01
    weights = decay ** np.arange(T - 1, -1, -1, dtype=float)
    weights /= np.sum(weights)
    mean = np.sum(X * weights[:, None], axis=0, keepdims=True)
    Xc = X - mean
    cov = (Xc * weights[:, None]).T @ Xc
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-8)
    return (eigvecs * eigvals) @ eigvecs.T


def project_capped_simplex(
    v: np.ndarray,
    lower: float = 0.0,
    upper: float = 1.0,
    total: float = 1.0,
) -> np.ndarray:
    """Project vector v onto {w : sum(w) = total, lower <= w_i <= upper} via bisection."""
    vec = np.asarray(v, dtype=float)
    n = len(vec)
    if n == 0:
        return vec
    eff_upper = max(upper, total / n + 1e-9)
    eff_lower = min(lower, total / n - 1e-9)

    lo = float(np.min(vec) - eff_upper)
    hi = float(np.max(vec) - eff_lower)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        w = np.clip(vec - mid, eff_lower, eff_upper)
        s = float(np.sum(w))
        if abs(s - total) < 1e-11:
            return w
        if s > total:
            lo = mid
        else:
            hi = mid
    w = np.clip(vec - 0.5 * (lo + hi), eff_lower, eff_upper)
    s = float(np.sum(w))
    return w / s * total if s > 1e-12 else np.full(n, total / n)


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Compute fractional risk contribution RC_i = w_i * (Sigma w)_i / (w^T Sigma w)."""
    w = np.asarray(weights, dtype=float)
    sigma_w = cov @ w
    port_var = float(w @ sigma_w)
    if port_var < 1e-14:
        return np.full_like(w, 1.0 / len(w))
    return (w * sigma_w) / port_var


def equal_weights(n: int) -> np.ndarray:
    """1/N Equal-Weight allocation (Ch. 14.3.1)."""
    return np.full(n, 1.0 / max(n, 1), dtype=float)


def inverse_volatility_weights(cov: np.ndarray, max_weight: float = 1.0) -> np.ndarray:
    """Volatility-Weighted (Inverse Volatility) allocation (Ch. 14.3.2)."""
    vols = np.sqrt(np.maximum(np.diag(cov), 1e-10))
    inv = 1.0 / vols
    w = inv / np.sum(inv)
    return project_capped_simplex(w, 0.0, max_weight)


def ir_weights(
    expected_returns: np.ndarray,
    cov: np.ndarray,
    max_weight: float = 0.60,
    min_weight: float = 0.02,
) -> np.ndarray:
    """Information-Ratio-based factor weights with non-negative floor (Ch. 14.2.1)."""
    vols = np.sqrt(np.maximum(np.diag(cov), 1e-10))
    ir = expected_returns / vols
    pos = np.maximum(ir, 0.0)
    if float(np.sum(pos)) < 1e-10:
        w = equal_weights(len(expected_returns))
    else:
        w = pos / np.sum(pos)
    return project_capped_simplex(w, min_weight, max_weight)


def correlation_aware_weights(
    expected_returns: np.ndarray,
    cov: np.ndarray,
    corr_penalty: float = 0.5,
    max_weight: float = 0.60,
) -> np.ndarray:
    """Correlation-Aware factor selection & weighting (Ch. 14.2.2).

    Penalizes factors with high average pairwise correlation to boost diversification.
    """
    n = len(expected_returns)
    vols = np.sqrt(np.maximum(np.diag(cov), 1e-10))
    corr = cov / np.maximum(np.outer(vols, vols), 1e-12)
    np.fill_diagonal(corr, 0.0)
    avg_corr = np.sum(np.maximum(corr, 0.0), axis=1) / max(n - 1, 1)
    ir = np.maximum(expected_returns / vols, 0.05)
    raw = ir / (1.0 + corr_penalty * avg_corr)
    w = raw / np.sum(raw)
    return project_capped_simplex(w, 0.0, max_weight)


def risk_parity_weights(
    cov: np.ndarray,
    budget: np.ndarray | None = None,
    max_weight: float = 1.0,
    max_iter: int = 300,
    tol: float = 1e-9,
) -> np.ndarray:
    """Equal Risk Contribution (Full Risk Parity) via Cyclical Coordinate Descent (Ch. 14.3.3 & 15.2.2).

    Solves the convex Spinu formulation:
        min_y  0.5 * y^T Sigma y - sum_i b_i * log(y_i)   for y > 0, then w = y / sum(y).
    """
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0])
    b = np.full(n, 1.0 / n) if budget is None else np.asarray(budget, dtype=float)
    b = b / np.sum(b)

    # Regularize slightly for numerical stability
    S = cov + np.eye(n) * 1e-9
    y = 1.0 / np.sqrt(np.maximum(np.diag(S), 1e-10))

    for _ in range(max_iter):
        y_prev = y.copy()
        for i in range(n):
            a = float(S[i, i])
            c = float(S[i] @ y - a * y[i])
            disc = max(c * c + 4.0 * a * b[i], 1e-16)
            y[i] = (-c + np.sqrt(disc)) / (2.0 * a)
        if np.max(np.abs(y - y_prev)) < tol * (1.0 + np.max(y)):
            break

    w = y / np.sum(y)
    if max_weight < 1.0 - 1e-9:
        w = project_capped_simplex(w, 0.0, max_weight)
    return w


def minimum_variance_weights(
    cov: np.ndarray,
    max_weight: float = 1.0,
    max_iter: int = 400,
) -> np.ndarray:
    """Long-only Minimum Variance Portfolio (MVP) via accelerated projected gradient (Ch. 9.4.2 & 14.3.3)."""
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0])
    S = cov + np.eye(n) * 1e-8
    eig_max = float(np.max(np.linalg.eigvalsh(S)))
    step = 1.0 / max(2.0 * eig_max, 1e-8)

    w = inverse_volatility_weights(S, max_weight=max_weight)
    z = w.copy()
    t_k = 1.0
    for _ in range(max_iter):
        grad = 2.0 * (S @ z)
        w_next = project_capped_simplex(z - step * grad, 0.0, max_weight)
        if np.linalg.norm(w_next - w, ord=1) < 1e-9:
            w = w_next
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
        z = w_next + ((t_k - 1.0) / t_next) * (w_next - w)
        w = w_next
        t_k = t_next
    return w


def max_sharpe_weights(
    expected_returns: np.ndarray,
    cov: np.ndarray,
    risk_free_monthly: float = 0.0,
    max_weight: float = 0.65,
    max_iter: int = 500,
) -> np.ndarray:
    """Long-only Maximum Sharpe Ratio (Tangency) portfolio with shrinkage-stabilized returns (Ch. 14.3.3)."""
    n = len(expected_returns)
    if n == 1:
        return np.array([1.0])
    S = cov + np.eye(n) * 1e-8
    # Shrink expected returns slightly toward cross-sectional mean to control estimation error
    mu_raw = np.asarray(expected_returns, dtype=float) - risk_free_monthly
    mu = 0.70 * mu_raw + 0.30 * float(np.mean(mu_raw))
    if np.max(mu) <= 1e-8:
        return minimum_variance_weights(S, max_weight=max_weight)

    w = project_capped_simplex(np.maximum(mu, 0.01), 0.0, max_weight)
    best_w = w.copy()
    best_sr = -1e9
    lr = 0.08

    for it in range(max_iter):
        port_ret = float(w @ mu)
        sigma_w = S @ w
        port_var = max(float(w @ sigma_w), 1e-12)
        port_vol = np.sqrt(port_var)
        sr = port_ret / port_vol
        if sr > best_sr:
            best_sr = sr
            best_w = w.copy()

        # Gradient of Sharpe ratio w.r.t. w
        grad = (mu * port_vol - port_ret * (sigma_w / port_vol)) / port_var
        grad_norm = float(np.linalg.norm(grad)) + 1e-12
        step = lr / (1.0 + 0.01 * it)
        w_next = project_capped_simplex(w + step * (grad / grad_norm), 0.0, max_weight)
        if np.linalg.norm(w_next - w, ord=1) < 1e-7:
            break
        w = w_next
    return best_w


def hybrid_weights(
    expected_returns: np.ndarray,
    cov: np.ndarray,
    alpha: float = 0.5,
    max_weight: float = 0.65,
) -> np.ndarray:
    """Hybrid Factor-Return + Risk-Parity Weighting (Ch. 15.2.3)."""
    w_factor = ir_weights(expected_returns, cov, max_weight=max_weight)
    w_risk = risk_parity_weights(cov, max_weight=max_weight)
    w = alpha * w_factor + (1.0 - alpha) * w_risk
    return project_capped_simplex(w, 0.0, max_weight)


def optimize_factor_weights(
    method: str,
    factor_returns_window: np.ndarray,
    risk_free_annual: float = 0.025,
    hybrid_alpha: float = 0.5,
    max_factor_weight: float = 0.60,
    use_ewma: bool = False,
) -> np.ndarray:
    """Dispatch factor combination optimization across all canonical book methods."""
    k = factor_returns_window.shape[1]
    if k == 1:
        return np.array([1.0])
    if factor_returns_window.shape[0] < 4:
        return equal_weights(k)

    cov = ewma_covariance(factor_returns_window) if use_ewma else ledoit_wolf_covariance(factor_returns_window)
    mu = np.mean(factor_returns_window, axis=0)
    rf_m = risk_free_annual / 12.0

    if method == "equal":
        return equal_weights(k)
    if method == "inverse_vol":
        return inverse_volatility_weights(cov, max_weight=max_factor_weight)
    if method == "ir_weighted":
        return ir_weights(mu, cov, max_weight=max_factor_weight)
    if method == "correlation_aware":
        return correlation_aware_weights(mu, cov, max_weight=max_factor_weight)
    if method == "risk_parity":
        return risk_parity_weights(cov, max_weight=max_factor_weight)
    if method == "min_variance":
        return minimum_variance_weights(cov, max_weight=max_factor_weight)
    if method == "max_sharpe":
        return max_sharpe_weights(mu, cov, risk_free_monthly=rf_m, max_weight=max_factor_weight)
    if method == "hybrid":
        return hybrid_weights(mu, cov, alpha=hybrid_alpha, max_weight=max_factor_weight)

    raise ValueError(f"Unknown factor weighting method: {method}")
