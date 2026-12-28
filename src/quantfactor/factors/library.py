"""Complete 10-Factor Style Library (50 single-factor signals + smart enhancements).

Covers all 10 canonical factor styles:
    1. Value (+ Value-Trap quality guard)
    2. Growth (+ GARP option)
    3. Quality (+ Dynamic Quality Trend delta Q)
    4. Momentum (+ Volatility-Managed Momentum to mitigate momentum crashes)
    5. Dividend (+ Dividend-Cut safety adjustment)
    6. Volatility (Low-Volatility Anomaly)
    7. Efficiency (+ DuPont Profitability-Efficiency link)
    8. Analyst Forecasts (+ PEAD & revision momentum)
    9. Investor Activity (+ Smart-Money & Short Interest signals)
   10. Size (Small-Cap premium with liquidity awareness)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quantfactor.factors.preprocessing import normalize_cross_section, sector_neutralize
from quantfactor.types import FACTOR_STYLES, MarketDataset


@dataclass(frozen=True)
class SingleFactorSpec:
    """Definition of an individual factor metric and its economic direction."""

    metric: str
    direction: float  # +1.0 = higher is better; -1.0 = lower is better
    weight: float
    description: str


FACTOR_CATALOG: dict[str, list[SingleFactorSpec]] = {
    "value": [
        SingleFactorSpec("pe", -1.0, 0.25, "Price-to-Earnings (inverse)"),
        SingleFactorSpec("pb", -1.0, 0.20, "Price-to-Book (inverse)"),
        SingleFactorSpec("ps", -1.0, 0.15, "Price-to-Sales (inverse)"),
        SingleFactorSpec("pcf", -1.0, 0.20, "Price-to-Cash-Flow (inverse)"),
        SingleFactorSpec("ev_ebitda", -1.0, 0.20, "EV/EBITDA (inverse)"),
    ],
    "growth": [
        SingleFactorSpec("sales_growth", 1.0, 0.25, "Sales Growth Rate"),
        SingleFactorSpec("op_income_growth", 1.0, 0.20, "Operating Income Growth Rate"),
        SingleFactorSpec("net_income_growth", 1.0, 0.15, "Net Income Growth Rate"),
        SingleFactorSpec("eps_growth", 1.0, 0.25, "EPS Growth Rate"),
        SingleFactorSpec("roe_growth", 1.0, 0.15, "ROE Growth Rate"),
    ],
    "quality": [
        SingleFactorSpec("roe", 1.0, 0.25, "Return on Equity (ROE)"),
        SingleFactorSpec("roa", 1.0, 0.20, "Return on Assets (ROA)"),
        SingleFactorSpec("debt_to_equity", -1.0, 0.20, "Debt-to-Equity Ratio (inverse)"),
        SingleFactorSpec("earnings_quality", 1.0, 0.20, "Earnings Quality (CFO/NI)"),
        SingleFactorSpec("earnings_variability", -1.0, 0.15, "Earnings Variability (inverse)"),
    ],
    "momentum": [
        SingleFactorSpec("mom_12_1", 1.0, 0.35, "12-1M Intermediate Price Momentum"),
        SingleFactorSpec("sales_momentum", 1.0, 0.15, "Sales Momentum"),
        SingleFactorSpec("earnings_momentum", 1.0, 0.20, "Earnings Momentum"),
        SingleFactorSpec("revision_momentum", 1.0, 0.20, "Earnings Revision Momentum"),
        SingleFactorSpec("rsi_14", 1.0, 0.10, "Relative Strength Index (RSI)"),
    ],
    "dividend": [
        SingleFactorSpec("dividend_yield", 1.0, 0.30, "Dividend Yield"),
        SingleFactorSpec("dividend_growth", 1.0, 0.25, "Dividend Growth Rate"),
        SingleFactorSpec("dividend_coverage", 1.0, 0.20, "Dividend Coverage Ratio"),
        SingleFactorSpec("fcf_to_dividend", 1.0, 0.25, "Free Cash Flow to Dividend"),
    ],
    "volatility": [
        SingleFactorSpec("hist_vol", -1.0, 0.25, "Historical Volatility (inverse)"),
        SingleFactorSpec("ivol", -1.0, 0.25, "Idiosyncratic Volatility (inverse)"),
        SingleFactorSpec("downside_vol", -1.0, 0.20, "Downside Volatility (inverse)"),
        SingleFactorSpec("beta", -1.0, 0.15, "Market Beta (inverse)"),
        SingleFactorSpec("rolling_mdd", -1.0, 0.15, "Rolling Max Drawdown (inverse)"),
    ],
    "efficiency": [
        SingleFactorSpec("asset_turnover", 1.0, 0.30, "Asset Turnover Ratio"),
        SingleFactorSpec("inventory_turnover", 1.0, 0.20, "Inventory Turnover"),
        SingleFactorSpec("working_capital_eff", 1.0, 0.20, "Working Capital Efficiency"),
        SingleFactorSpec("receivables_turnover", 1.0, 0.15, "Receivables Turnover"),
        SingleFactorSpec("operating_leverage", -1.0, 0.15, "Operating Leverage Risk (inverse)"),
    ],
    "analyst": [
        SingleFactorSpec("earnings_surprise", 1.0, 0.25, "Earnings Surprise (SUE)"),
        SingleFactorSpec("earnings_revision", 1.0, 0.25, "Earnings Estimate Revisions"),
        SingleFactorSpec("rec_change", 1.0, 0.15, "Recommendation Changes"),
        SingleFactorSpec("forecast_dispersion", -1.0, 0.15, "Forecast Dispersion (inverse)"),
        SingleFactorSpec("target_price_premium", 1.0, 0.20, "Target Price Premium (TPP)"),
    ],
    "investor_activity": [
        SingleFactorSpec("insider_buying", 1.0, 0.25, "Net Insider Buying"),
        SingleFactorSpec("short_interest", -1.0, 0.25, "Short Interest Ratio (inverse)"),
        SingleFactorSpec("inst_ownership_chg", 1.0, 0.25, "Institutional Ownership Flow"),
        SingleFactorSpec("turnover_ratio", 1.0, 0.10, "Trading Turnover Ratio"),
        SingleFactorSpec("abnormal_volume", 1.0, 0.15, "Abnormal Volume Signal"),
    ],
    "size": [
        SingleFactorSpec("market_cap", -1.0, 0.30, "Market Capitalization (inverse)"),
        SingleFactorSpec("free_float_mcap", -1.0, 0.25, "Free-Float Market Cap (inverse)"),
        SingleFactorSpec("enterprise_value", -1.0, 0.15, "Enterprise Value (inverse)"),
        SingleFactorSpec("sales_size", -1.0, 0.15, "Revenue Size (inverse)"),
        SingleFactorSpec("total_assets", -1.0, 0.15, "Total Assets Size (inverse)"),
    ],
}


class FactorEngine:
    """Computes standardized 10-style factor score panels with domain enhancements."""

    def __init__(
        self,
        normalization: str = "zscore",
        winsor_pct: float = 0.025,
        sector_neutral: bool = False,
        avoid_value_trap: bool = True,
        vol_managed_momentum: bool = True,
        dynamic_quality_trend: bool = True,
        dividend_cut_filter: bool = True,
    ) -> None:
        self.normalization = normalization
        self.winsor_pct = winsor_pct
        self.sector_neutral = sector_neutral
        self.avoid_value_trap = avoid_value_trap
        self.vol_managed_momentum = vol_managed_momentum
        self.dynamic_quality_trend = dynamic_quality_trend
        self.dividend_cut_filter = dividend_cut_filter

    def _score_style_at_t(
        self,
        dataset: MarketDataset,
        style: str,
        t: int,
    ) -> np.ndarray:
        specs = FACTOR_CATALOG[style]
        n = dataset.n_assets
        accum = np.zeros(n, dtype=float)
        total_w = 0.0

        for spec in specs:
            mat = dataset.raw_metrics.get(spec.metric)
            if mat is None:
                continue
            raw_vec = mat[t] * spec.direction
            norm_vec = normalize_cross_section(
                raw_vec,
                method=self.normalization,
                winsor_pct=self.winsor_pct,
            )
            accum += spec.weight * norm_vec
            total_w += spec.weight

        if total_w <= 0.0:
            return np.zeros(n, dtype=float)

        score = accum / total_w

        # Style-specific domain enhancements
        if style == "momentum" and self.vol_managed_momentum and "hist_vol" in dataset.raw_metrics:
            # Volatility-Managed Momentum (Ch. 7.4.2): scale raw momentum by inverse realized vol
            vol = np.clip(dataset.raw_metrics["hist_vol"][t], 0.10, 0.80)
            score = score / np.sqrt(vol / np.median(vol))

        if style == "dividend" and self.dividend_cut_filter and "payout_ratio" in dataset.raw_metrics:
            # Penalize unsustainable payout ratios (> 85%) to mitigate dividend-cut risk (Ch. 8.4.3)
            payout = dataset.raw_metrics["payout_ratio"][t]
            penalty = np.where(payout > 0.85, (payout - 0.85) * 2.5, 0.0)
            score = score - penalty

        if self.sector_neutral:
            score = sector_neutralize(score, dataset.sectors)
        else:
            score = normalize_cross_section(score, method=self.normalization, winsor_pct=self.winsor_pct)

        return score

    def compute_scores(
        self,
        dataset: MarketDataset,
        styles: list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute (T, N) factor score matrices for the requested factor styles."""
        target_styles = styles or list(FACTOR_STYLES)
        # Ensure quality is computed if needed for value-trap guard
        needed = list(dict.fromkeys(target_styles + (["quality"] if self.avoid_value_trap and "value" in target_styles else [])))

        scores: dict[str, np.ndarray] = {}
        T, N = dataset.n_periods, dataset.n_assets
        for style in needed:
            if style not in FACTOR_CATALOG:
                raise ValueError(f"Unknown factor style: {style}")
            panel = np.zeros((T, N), dtype=float)
            for t in range(T):
                panel[t] = self._score_style_at_t(dataset, style, t)

            # Dynamic Quality Improvement Trend (Ch. 6.4.1): blend level + 3M delta Q
            if style == "quality" and self.dynamic_quality_trend and T > 3:
                delta_q = np.zeros_like(panel)
                delta_q[3:] = panel[3:] - panel[:-3]
                for t in range(3, T):
                    trend_z = normalize_cross_section(delta_q[t], method=self.normalization, winsor_pct=self.winsor_pct)
                    panel[t] = normalize_cross_section(
                        0.80 * panel[t] + 0.20 * trend_z,
                        method=self.normalization,
                        winsor_pct=self.winsor_pct,
                    )
            scores[style] = panel

        # Value-Trap Avoidance (Ch. 4.4.1): penalize deep value stocks with bottom-decile quality
        if self.avoid_value_trap and "value" in scores and "quality" in scores:
            val_panel = scores["value"].copy()
            qua_panel = scores["quality"]
            for t in range(T):
                q_cut = float(np.quantile(qua_panel[t], 0.15))
                trap_mask = qua_panel[t] < q_cut
                val_panel[t, trap_mask] -= 0.65
                val_panel[t] = normalize_cross_section(
                    val_panel[t], method=self.normalization, winsor_pct=self.winsor_pct
                )
            scores["value"] = val_panel

        return {s: scores[s] for s in target_styles}

    def compute_garp_score(self, dataset: MarketDataset) -> np.ndarray:
        """Compute GARP (Growth at a Reasonable Price) composite score (Ch. 5.4.1)."""
        scores = self.compute_scores(dataset, styles=["growth", "value", "quality"])
        T, N = dataset.n_periods, dataset.n_assets
        garp = np.zeros((T, N), dtype=float)
        for t in range(T):
            combo = 0.45 * scores["growth"][t] + 0.35 * scores["value"][t] + 0.20 * scores["quality"][t]
            garp[t] = normalize_cross_section(combo, method=self.normalization, winsor_pct=self.winsor_pct)
        return garp

    def compute_dupont_decomposition(self, dataset: MarketDataset, t: int = -1) -> list[dict[str, float | str]]:
        """DuPont Decomposition linking Efficiency and Profitability (Ch. 10.3.1)."""
        required = ("roe", "roa", "asset_turnover", "debt_to_equity")
        if any(metric not in dataset.raw_metrics for metric in required):
            return []
        roe = dataset.raw_metrics["roe"][t]
        roa = dataset.raw_metrics["roa"][t]
        at = dataset.raw_metrics["asset_turnover"][t]
        de = dataset.raw_metrics["debt_to_equity"][t]
        profit_margin = roa / np.maximum(at, 1e-4)
        equity_multiplier = 1.0 + de
        rows: list[dict[str, float | str]] = []
        for i in range(dataset.n_assets):
            rows.append({
                "ticker": dataset.tickers[i],
                "sector": dataset.sectors[i],
                "roe": round(float(roe[i]), 4),
                "profit_margin": round(float(profit_margin[i]), 4),
                "asset_turnover": round(float(at[i]), 4),
                "equity_multiplier": round(float(equity_multiplier[i]), 4),
            })
        return rows


def compute_all_factor_scores(
    dataset: MarketDataset,
    normalization: str = "zscore",
    winsor_pct: float = 0.025,
    sector_neutral: bool = False,
) -> dict[str, np.ndarray]:
    """Convenience wrapper to compute all 10 factor style panels."""
    engine = FactorEngine(
        normalization=normalization,
        winsor_pct=winsor_pct,
        sector_neutral=sector_neutral,
    )
    return engine.compute_scores(dataset, styles=list(FACTOR_STYLES))
