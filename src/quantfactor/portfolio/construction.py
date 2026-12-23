"""Multi-factor portfolio construction: Blending vs Layering and practical constraints (Ch. 14.3.4 & Ch. 15.3)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from quantfactor.portfolio.optimizers import (
    ledoit_wolf_covariance,
    project_capped_simplex,
    risk_parity_weights,
)
from quantfactor.types import PortfolioConstraints


def _apply_sector_caps(
    weights: np.ndarray,
    sectors: Sequence[str],
    max_sector_weight: float,
    sector_neutral: bool,
    benchmark_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Enforce either sector caps or sector-neutral benchmark matching."""
    w = weights.copy()
    sec_arr = np.asarray(list(sectors))
    unique_secs = sorted(set(sectors))

    if sector_neutral and benchmark_weights is not None:
        # Match sector weights to benchmark sector weights while preserving intra-sector relative weights
        out = np.zeros_like(w)
        for sec in unique_secs:
            mask = sec_arr == sec
            target_sec_w = float(np.sum(benchmark_weights[mask]))
            cur_sec_w = float(np.sum(w[mask]))
            if cur_sec_w > 1e-12:
                out[mask] = w[mask] * (target_sec_w / cur_sec_w)
            elif np.sum(mask) > 0:
                out[mask] = target_sec_w / np.sum(mask)
        s = float(np.sum(out))
        return out / s if s > 1e-12 else w

    # Iterative sector cap enforcement
    for _ in range(15):
        excess = 0.0
        capped_mask = np.zeros_like(w, dtype=bool)
        for sec in unique_secs:
            mask = sec_arr == sec
            sw = float(np.sum(w[mask]))
            if sw > max_sector_weight + 1e-9:
                excess += sw - max_sector_weight
                w[mask] *= max_sector_weight / sw
                capped_mask |= mask
        if excess < 1e-9:
            break
        free_mask = (~capped_mask) & (w > 1e-12)
        free_sum = float(np.sum(w[free_mask]))
        if free_sum > 1e-12:
            w[free_mask] += excess * (w[free_mask] / free_sum)
        else:
            break
    s = float(np.sum(w))
    return w / s if s > 1e-12 else weights


def apply_portfolio_constraints(
    raw_weights: np.ndarray,
    sectors: Sequence[str],
    adv_usd: np.ndarray,
    constraints: PortfolioConstraints,
    prev_weights: np.ndarray | None = None,
    benchmark_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Apply liquidity filter, concentration limits, sector controls, and turnover cap (Ch. 15.3)."""
    w = np.maximum(np.asarray(raw_weights, dtype=float), 0.0)
    n = len(w)

    # 1. Liquidity constraint: zero out stocks below minimum ADV threshold
    liquid_mask = adv_usd >= constraints.min_adv_usd
    if np.any(liquid_mask):
        w = np.where(liquid_mask, w, 0.0)

    if float(np.sum(w)) <= 1e-12:
        w = np.where(liquid_mask, 1.0, 0.0)
    w /= np.sum(w)

    # 2. Concentration limit (max single-stock weight)
    active_idx = np.where(w > 1e-12)[0]
    if len(active_idx) > 0:
        eff_cap = max(constraints.max_weight, 1.0 / len(active_idx) + 1e-6)
        w_sub = project_capped_simplex(w[active_idx], constraints.min_weight, eff_cap, total=1.0)
        w_new = np.zeros(n, dtype=float)
        w_new[active_idx] = w_sub
        w = w_new

    # 3. Sector neutralization or sector concentration cap
    w = _apply_sector_caps(
        w,
        sectors=sectors,
        max_sector_weight=constraints.max_sector_weight,
        sector_neutral=constraints.sector_neutral,
        benchmark_weights=benchmark_weights,
    )

    # Re-enforce single-stock max weight after sector redistribution
    active_idx = np.where(w > 1e-12)[0]
    if len(active_idx) > 0:
        eff_cap = max(constraints.max_weight, 1.0 / len(active_idx) + 1e-6)
        w_sub = project_capped_simplex(w[active_idx], 0.0, eff_cap, total=1.0)
        w_new = np.zeros(n, dtype=float)
        w_new[active_idx] = w_sub
        w = w_new

    # 4. Turnover constraint (one-way turnover = 0.5 * sum(|w - prev_w|))
    if prev_weights is not None and constraints.max_turnover is not None:
        turnover = 0.5 * float(np.sum(np.abs(w - prev_weights)))
        if turnover > constraints.max_turnover and turnover > 1e-12:
            blend = constraints.max_turnover / turnover
            w = prev_weights + blend * (w - prev_weights)
            w = np.maximum(w, 0.0)
            w /= np.sum(w)

    return w


def construct_blended_portfolio(
    factor_scores_t: dict[str, np.ndarray],
    factor_weights: dict[str, float],
    returns_window: np.ndarray,
    sectors: Sequence[str],
    adv_usd: np.ndarray,
    constraints: PortfolioConstraints,
    weighting_mode: str = "hybrid",
    hybrid_alpha: float = 0.5,
    prev_weights: np.ndarray | None = None,
    benchmark_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Factor Blending (Integrated Multi-Factor Score Construction, Ch. 14.3.4).

    Combines standardized factor scores at the security level before selecting top-N
    and computing stock weights (factor-weighted, risk-weighted, or hybrid).
    """
    names = list(factor_weights.keys())
    n = len(next(iter(factor_scores_t.values())))
    composite = np.zeros(n, dtype=float)
    for name in names:
        composite += factor_weights[name] * factor_scores_t[name]

    # Filter illiquid securities prior to selection
    liquid_mask = adv_usd >= constraints.min_adv_usd
    adj_score = np.where(liquid_mask, composite, -1e9)
    top_k = min(constraints.top_n, int(np.sum(liquid_mask)) or n)
    selected = np.argsort(adj_score)[-top_k:]

    # Factor-tilt stock weights via temperature-scaled softmax / positive score tilt
    sel_scores = composite[selected]
    sel_scores = sel_scores - np.min(sel_scores) + 0.25
    w_score = sel_scores / np.sum(sel_scores)

    # Risk-based stock weights on selected subset
    if returns_window.shape[0] >= 6 and len(selected) >= 2:
        sub_cov = ledoit_wolf_covariance(returns_window[:, selected])
        if weighting_mode in ("risk_parity", "min_variance", "inverse_vol"):
            w_risk = risk_parity_weights(sub_cov, max_weight=constraints.max_weight)
        else:
            vols = np.sqrt(np.maximum(np.diag(sub_cov), 1e-10))
            w_risk = (1.0 / vols) / np.sum(1.0 / vols)
    else:
        w_risk = np.full(len(selected), 1.0 / len(selected))

    if weighting_mode in ("risk_parity", "min_variance", "inverse_vol"):
        w_sel = 0.35 * w_score + 0.65 * w_risk
    elif weighting_mode == "hybrid":
        w_sel = hybrid_alpha * w_score + (1.0 - hybrid_alpha) * w_risk
    else:
        w_sel = 0.70 * w_score + 0.30 * w_risk

    raw = np.zeros(n, dtype=float)
    raw[selected] = w_sel
    return apply_portfolio_constraints(
        raw,
        sectors=sectors,
        adv_usd=adv_usd,
        constraints=constraints,
        prev_weights=prev_weights,
        benchmark_weights=benchmark_weights,
    )


def construct_layered_portfolio(
    factor_scores_t: dict[str, np.ndarray],
    factor_weights: dict[str, float],
    returns_window: np.ndarray,
    sectors: Sequence[str],
    adv_usd: np.ndarray,
    constraints: PortfolioConstraints,
    prev_weights: np.ndarray | None = None,
    benchmark_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Factor Layering (Portfolio-of-Factor-Sleeves Construction, Ch. 14.3.4).

    Builds an independent single-factor sleeve for each style and combines them
    using the optimized factor weights.
    """
    n = len(next(iter(factor_scores_t.values())))
    liquid_mask = adv_usd >= constraints.min_adv_usd
    top_k = min(constraints.top_n, int(np.sum(liquid_mask)) or n)

    combined = np.zeros(n, dtype=float)
    for name, fw in factor_weights.items():
        if fw <= 1e-9:
            continue
        score = np.where(liquid_mask, factor_scores_t[name], -1e9)
        selected = np.argsort(score)[-top_k:]
        sel_s = score[selected] - np.min(score[selected]) + 0.25
        sleeve = np.zeros(n, dtype=float)
        sleeve[selected] = sel_s / np.sum(sel_s)
        combined += fw * sleeve

    return apply_portfolio_constraints(
        combined,
        sectors=sectors,
        adv_usd=adv_usd,
        constraints=constraints,
        prev_weights=prev_weights,
        benchmark_weights=benchmark_weights,
    )
