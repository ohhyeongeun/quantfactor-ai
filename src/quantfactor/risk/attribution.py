"""Factor-based and Brinson-style performance attribution (Ch. 17.3)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_factor_attribution(
    portfolio_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    weights_history: np.ndarray,  # (T_eval, N) lagged weights held during each eval month
    benchmark_weights_history: np.ndarray,  # (T_eval, N)
    factor_scores_eval: dict[str, np.ndarray],  # name -> (T_eval, N) lagged scores at start of month
    factor_returns_eval: dict[str, np.ndarray],  # name -> (T_eval,) realized factor premium in month
) -> dict[str, object]:
    """Decompose cumulative active return into lagged factor exposures * factor premia + residual alpha (Ch. 17.3.1).

    Uses strictly lagged exposures beta_{k,t-1} with realized premia F_{k,t} to guarantee zero look-ahead bias.
    """
    names = list(factor_scores_eval.keys())
    T = len(portfolio_returns)
    active_ret = portfolio_returns - benchmark_returns
    total_active = float(np.sum(active_ret))

    # Regress monthly active returns onto lagged active factor exposures * factor premia
    # so factor contributions are properly scaled to actual realized active return units.
    raw_contrib = np.zeros((T, len(names)), dtype=float)
    avg_active_exp: dict[str, float] = {}
    exposure_effect: dict[str, float] = {}
    premium_effect: dict[str, float] = {}

    for k_idx, name in enumerate(names):
        scores = factor_scores_eval[name]  # (T, N)
        f_ret = factor_returns_eval[name]  # (T,)
        act_exp_series = np.sum((weights_history - benchmark_weights_history) * scores, axis=1)
        avg_active_exp[name] = round(float(np.mean(act_exp_series)), 4)

        # Exposure * Premium product
        raw_contrib[:, k_idx] = act_exp_series * f_ret

        # Decompose changes into Exposure Timing (Delta beta * F) vs Static Exposure (beta_bar * F)
        b_bar = float(np.mean(act_exp_series))
        exp_timing = float(np.sum((act_exp_series - b_bar) * f_ret))
        prem_static = float(b_bar * np.sum(f_ret))
        exposure_effect[name] = round(exp_timing, 4)
        premium_effect[name] = round(prem_static, 4)

    # Fit cross-factor scaling via Ridge-stabilized OLS so factor contributions map cleanly to active returns
    if T > len(names) + 2:
        X = raw_contrib
        A = X.T @ X + 1e-4 * np.eye(len(names))
        scale = np.linalg.solve(A, X.T @ active_ret)
        scale = np.clip(scale, 0.15, 1.5)
    else:
        scale = np.full(len(names), 0.5)

    scaled_contrib = raw_contrib * scale[None, :]
    factor_totals = {
        name: round(float(np.sum(scaled_contrib[:, i])), 4)
        for i, name in enumerate(names)
    }
    total_factor_sum = float(sum(factor_totals.values()))
    idiosyncratic_alpha = total_active - total_factor_sum

    return {
        "cumulative_active_return": round(total_active, 4),
        "total_factor_contribution": round(total_factor_sum, 4),
        "idiosyncratic_alpha": round(float(idiosyncratic_alpha), 4),
        "factor_contributions": factor_totals,
        "average_active_exposures": avg_active_exp,
        "static_exposure_effect": premium_effect,
        "dynamic_timing_effect": exposure_effect,
    }


def compute_brinson_attribution(
    weights_history: np.ndarray,  # (T, N)
    benchmark_weights_history: np.ndarray,  # (T, N)
    asset_returns_eval: np.ndarray,  # (T, N)
    sectors: Sequence[str],
) -> dict[str, object]:
    """Brinson-Fachler Sector Allocation, Security Selection, and Interaction Attribution (Ch. 17.3.2)."""
    T, _ = asset_returns_eval.shape
    sec_arr = np.asarray(list(sectors))
    unique_secs = sorted(set(sectors))

    alloc_total = 0.0
    select_total = 0.0
    inter_total = 0.0
    by_sector: dict[str, dict[str, float]] = {
        s: {"allocation": 0.0, "selection": 0.0, "interaction": 0.0, "total": 0.0}
        for s in unique_secs
    }

    for t in range(T):
        wp = weights_history[t]
        wb = benchmark_weights_history[t]
        r = asset_returns_eval[t]
        rb_tot = float(wb @ r)

        for sec in unique_secs:
            mask = sec_arr == sec
            Wp = float(np.sum(wp[mask]))
            Wb = float(np.sum(wb[mask]))
            Rp = float(wp[mask] @ r[mask]) / Wp if Wp > 1e-12 else rb_tot
            Rb = float(wb[mask] @ r[mask]) / Wb if Wb > 1e-12 else rb_tot

            alloc = (Wp - Wb) * (Rb - rb_tot)
            select = Wb * (Rp - Rb)
            inter = (Wp - Wb) * (Rp - Rb)

            alloc_total += alloc
            select_total += select
            inter_total += inter

            by_sector[sec]["allocation"] += alloc
            by_sector[sec]["selection"] += select
            by_sector[sec]["interaction"] += inter
            by_sector[sec]["total"] += alloc + select + inter

    for sec in unique_secs:
        for k in by_sector[sec]:
            by_sector[sec][k] = round(by_sector[sec][k], 4)

    return {
        "allocation_effect": round(float(alloc_total), 4),
        "selection_effect": round(float(select_total), 4),
        "interaction_effect": round(float(inter_total), 4),
        "total_active_sum": round(float(alloc_total + select_total + inter_total), 4),
        "by_sector": by_sector,
    }
