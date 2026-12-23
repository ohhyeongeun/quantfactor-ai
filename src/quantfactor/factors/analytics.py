"""Factor validation analytics: IC, Rank IC, IR, Breadth, Factor Returns, and Correlations."""

from __future__ import annotations

import numpy as np

from quantfactor.types import MarketDataset


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 3:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    sx, sy = np.std(rx), np.std(ry)
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def compute_ic_series(factor_scores: np.ndarray, forward_returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute monthly Pearson IC and Spearman Rank IC between score[t-1] and return[t]."""
    T = factor_scores.shape[0]
    ic = np.zeros(T - 1, dtype=float)
    rank_ic = np.zeros(T - 1, dtype=float)
    for t in range(1, T):
        x = factor_scores[t - 1]
        y = forward_returns[t]
        sx, sy = np.std(x), np.std(y)
        ic[t - 1] = float(np.corrcoef(x, y)[0, 1]) if sx > 1e-12 and sy > 1e-12 else 0.0
        rank_ic[t - 1] = _spearman_corr(x, y)
    return ic, rank_ic


def compute_factor_returns(
    factor_scores: dict[str, np.ndarray],
    returns: np.ndarray,
    quantile: float = 0.25,
    long_only: bool = False,
) -> dict[str, np.ndarray]:
    """Compute monthly factor mimicking portfolio returns (lagged scores -> next-month returns).

    If long_only=False: Long top quantile minus Short bottom quantile (dollar-neutral factor premium).
    If long_only=True: Long top quantile minus cross-sectional mean (active smart-beta sleeve).
    """
    T, N = returns.shape
    k = max(2, int(round(N * quantile)))
    out: dict[str, np.ndarray] = {}

    for name, panel in factor_scores.items():
        fret = np.zeros(T, dtype=float)
        for t in range(1, T):
            order = np.argsort(panel[t - 1])
            top_idx = order[-k:]
            bot_idx = order[:k]
            if long_only:
                fret[t] = float(np.mean(returns[t, top_idx]))
            else:
                fret[t] = float(np.mean(returns[t, top_idx]) - np.mean(returns[t, bot_idx]))
        out[name] = fret
    return out


def compute_factor_correlation(factor_returns: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """Compute the cross-factor return correlation matrix."""
    names = list(factor_returns.keys())
    mat = np.column_stack([factor_returns[n][1:] for n in names])
    corr = np.corrcoef(mat, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    return names, corr


def compute_factor_analytics(
    dataset: MarketDataset,
    factor_scores: dict[str, np.ndarray],
    quantile: float = 0.25,
) -> dict[str, dict[str, float]]:
    """Compute comprehensive factor validation statistics (Ch. 2.1.5 & Ch. 14.2)."""
    ls_returns = compute_factor_returns(factor_scores, dataset.returns, quantile=quantile, long_only=False)
    lo_returns = compute_factor_returns(factor_scores, dataset.returns, quantile=quantile, long_only=True)
    T, N = dataset.returns.shape
    k = max(2, int(round(N * quantile)))
    stats: dict[str, dict[str, float]] = {}

    for name, panel in factor_scores.items():
        ic, rank_ic = compute_ic_series(panel, dataset.returns)
        ls = ls_returns[name][1:]
        lo = lo_returns[name][1:]
        bm = dataset.benchmark_returns[1:]
        active = lo - bm

        ann_ret_ls = float(np.mean(ls) * 12)
        ann_vol_ls = float(np.std(ls, ddof=1) * np.sqrt(12)) + 1e-12
        sharpe_ls = ann_ret_ls / ann_vol_ls

        ann_active = float(np.mean(active) * 12)
        te = float(np.std(active, ddof=1) * np.sqrt(12)) + 1e-12
        ir = ann_active / te

        # Monthly top-quantile turnover
        turnovers = []
        prev_set = set(np.argsort(panel[0])[-k:].tolist())
        for t in range(1, T):
            cur_set = set(np.argsort(panel[t])[-k:].tolist())
            turnovers.append(len(cur_set - prev_set) / k)
            prev_set = cur_set

        ic_mean = float(np.mean(ic))
        ic_std = float(np.std(ic, ddof=1)) + 1e-12
        ic_ir = ic_mean / ic_std
        t_stat = ic_mean / (ic_std / np.sqrt(len(ic)))
        # Fundamental Law implied breadth: BR = (IR / IC)^2 capped sensibly
        implied_breadth = float(min(500.0, (abs(ir) / max(abs(ic_mean), 0.01)) ** 2))

        stats[name] = {
            "ic_mean": round(ic_mean, 4),
            "rank_ic_mean": round(float(np.mean(rank_ic)), 4),
            "ic_ir": round(ic_ir, 4),
            "ic_t_stat": round(float(t_stat), 3),
            "hit_rate": round(float(np.mean(ls > 0.0)), 4),
            "ls_ann_return": round(ann_ret_ls, 4),
            "ls_ann_vol": round(ann_vol_ls, 4),
            "ls_sharpe": round(sharpe_ls, 4),
            "active_ann_return": round(ann_active, 4),
            "tracking_error": round(te, 4),
            "information_ratio": round(ir, 4),
            "avg_monthly_turnover": round(float(np.mean(turnovers)), 4),
            "implied_breadth": round(implied_breadth, 1),
        }
    return stats
