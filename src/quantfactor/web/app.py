"""FastAPI REST Service & Interactive Multi-Factor Quant Studio Backend."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from quantfactor.backtest.engine import run_backtest, run_strategy_comparison
from quantfactor.data.loader import load_custom_csv
from quantfactor.data.simulator import generate_market_dataset
from quantfactor.factors.analytics import (
    compute_factor_analytics,
    compute_factor_correlation,
    compute_factor_returns,
)
from quantfactor.factors.library import FACTOR_CATALOG, FactorEngine
from quantfactor.timing.ai_models import LassoFactorSelector
from quantfactor.types import (
    FACTOR_LABELS,
    FACTOR_STYLES,
    BacktestConfig,
    MarketDataset,
    PortfolioConstraints,
)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="QuantFactor AI — Multi-Factor Portfolio Studio API",
    description=(
        "Open-source AI Quant Multi-Factor Portfolio Management Service covering "
        "10 Factor Styles, Risk Parity / Mean-Variance / AI-ML-RL Optimizers, "
        "Macro & HMM Factor Timing, Factor Risk Modeling, Stress Testing, and Attribution."
    ),
    version="0.1.0",
)

# The bundled UI is served from this same app, so it needs no CORS at all.
# Allow other origins only when they are listed explicitly, e.g.
# QUANTFACTOR_CORS_ORIGINS="http://localhost:5173,https://example.com"
_CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("QUANTFACTOR_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if _CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory cache for default dataset and optional user-uploaded CSV dataset
_STATE: dict[str, object] = {
    "dataset": generate_market_dataset(n_assets=60, n_periods=120, seed=42),
    "source": "Simulated 10-Factor Multi-Sector Equity Universe (60 stocks, 10 years)",
}


def _get_dataset(seed: int = 42, n_assets: int = 60, n_periods: int = 120, use_active: bool = True) -> MarketDataset:
    if use_active and seed == 42 and n_assets == 60 and n_periods == 120:
        return _STATE["dataset"]  # type: ignore[return-value]
    return generate_market_dataset(n_assets=n_assets, n_periods=n_periods, seed=seed)


class BacktestRequest(BaseModel):
    selected_factors: list[str] = Field(
        default_factory=lambda: ["value", "quality", "momentum", "volatility", "growth"]
    )
    weighting_method: str = "risk_parity"
    combination_mode: str = "blending"
    normalization: str = "zscore"
    rebalance_mode: str = "periodic"
    rebalance_freq: int = Field(default=1, ge=1, le=12)
    drift_threshold: float = Field(default=0.04, ge=0.005, le=0.25)
    timing_mode: str = "partial_timing"
    timing_tilt: float = Field(default=0.35, ge=0.0, le=1.0)
    crash_protection: bool = True
    target_te: float | None = None
    transaction_cost_bps: float = Field(default=15.0, ge=0.0, le=200.0)
    top_n: int = Field(default=25, ge=5, le=100)
    max_weight: float = Field(default=0.08, ge=0.02, le=0.50)
    max_turnover: float | None = Field(default=0.35, ge=0.05, le=1.0)
    sector_neutral: bool = False
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    seed: int = 42


class ScreenRequest(BaseModel):
    factor_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "value": 0.25,
            "quality": 0.25,
            "momentum": 0.20,
            "volatility": 0.15,
            "growth": 0.15,
        }
    )
    sector_neutral: bool = False
    sector_filter: str | None = None
    top_n: int = Field(default=25, ge=5, le=100)


class CompareRequest(BaseModel):
    selected_factors: list[str] = Field(
        default_factory=lambda: ["value", "quality", "momentum", "volatility", "growth"]
    )
    methods: list[str] | None = None


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI assets not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health() -> dict[str, object]:
    ds: MarketDataset = _STATE["dataset"]  # type: ignore[assignment]
    return {
        "status": "ok",
        "version": "0.1.0",
        "dataset_source": _STATE["source"],
        "n_assets": ds.n_assets,
        "n_periods": ds.n_periods,
        "date_range": [ds.dates[0], ds.dates[-1]],
    }


@app.get("/api/catalog")
def get_catalog() -> dict[str, object]:
    return {
        "factor_styles": [
            {
                "id": style,
                "label": FACTOR_LABELS[style],
                "signals": [
                    {
                        "metric": spec.metric,
                        "direction": "higher" if spec.direction > 0 else "lower",
                        "weight": spec.weight,
                        "description": spec.description,
                    }
                    for spec in FACTOR_CATALOG[style]
                ],
            }
            for style in FACTOR_STYLES
        ],
        "weighting_methods": [
            {"id": "equal", "label": "Equal Weight (1/N)"},
            {"id": "inverse_vol", "label": "Volatility-Weighted (Inverse Vol)"},
            {"id": "ir_weighted", "label": "Information Ratio (IR) Weighted"},
            {"id": "correlation_aware", "label": "Correlation-Aware Optimization"},
            {"id": "risk_parity", "label": "Risk Parity (Full ERC)"},
            {"id": "min_variance", "label": "Minimum Variance (MVP)"},
            {"id": "max_sharpe", "label": "Max Sharpe (Tangency)"},
            {"id": "hybrid", "label": "Hybrid Factor + Risk"},
            {"id": "ml_ridge", "label": "AI: Ridge Regression"},
            {"id": "ml_gbdt", "label": "AI: Gradient Boosted Trees (GBDT)"},
            {"id": "rl_adaptive", "label": "AI: RL Adaptive Policy Bandit"},
        ],
        "timing_modes": [
            {"id": "none", "label": "Static (No Timing)"},
            {"id": "macro", "label": "Macro Business Cycle Timing"},
            {"id": "regime_switching", "label": "HMM Regime-Switching Model"},
            {"id": "ts_momentum", "label": "Time-Series Factor Momentum"},
            {"id": "partial_timing", "label": "Partial Timing (Core + Bounded Tilt)"},
            {"id": "ai_rotation", "label": "AI Ensemble Dynamic Rotation"},
        ],
        "rebalance_modes": [
            {"id": "periodic", "label": "Periodic Rebalancing"},
            {"id": "threshold", "label": "Threshold Drift Band"},
            {"id": "cost_aware", "label": "Transaction-Cost Optimized"},
            {"id": "adaptive_rl", "label": "Adaptive Dynamic Band (RL-Style)"},
        ],
    }


@app.get("/api/factors/analytics")
def factor_analytics(sector_neutral: bool = False) -> dict[str, object]:
    ds: MarketDataset = _STATE["dataset"]  # type: ignore[assignment]
    engine = FactorEngine(sector_neutral=sector_neutral)
    scores = engine.compute_scores(ds)
    stats = compute_factor_analytics(ds, scores)
    ls_returns = compute_factor_returns(scores, ds.returns, long_only=False)
    names, corr = compute_factor_correlation(ls_returns)

    F_mat = np.column_stack([ls_returns[n][1:] for n in names])
    lasso_imp = LassoFactorSelector().fit_importance(F_mat, ds.benchmark_returns[1:], names)

    # Cumulative L/S factor return curves for visualization
    cum_curves = {
        n: [round(float(v), 4) for v in np.cumprod(1.0 + ls_returns[n])]
        for n in names
    }
    return {
        "dates": ds.dates,
        "factors": names,
        "labels": FACTOR_LABELS,
        "analytics": stats,
        "lasso_importance": lasso_imp,
        "correlation_matrix": [[round(float(x), 3) for x in row] for row in corr],
        "cumulative_ls_curves": cum_curves,
    }


@app.post("/api/screen")
def screen_stocks(req: ScreenRequest) -> dict[str, object]:
    ds: MarketDataset = _STATE["dataset"]  # type: ignore[assignment]
    valid_weights = {k: float(v) for k, v in req.factor_weights.items() if k in FACTOR_STYLES and float(v) > 0}
    if not valid_weights:
        raise HTTPException(status_code=400, detail="Provide at least one valid positive factor weight.")
    tot = sum(valid_weights.values())
    norm_w = {k: v / tot for k, v in valid_weights.items()}

    engine = FactorEngine(sector_neutral=req.sector_neutral)
    scores = engine.compute_scores(ds, styles=list(FACTOR_STYLES))
    garp = engine.compute_garp_score(ds)[-1]
    dupont = {row["ticker"]: row for row in engine.compute_dupont_decomposition(ds, t=-1)}

    composite = np.zeros(ds.n_assets, dtype=float)
    for k, w in norm_w.items():
        composite += w * scores[k][-1]

    order = np.argsort(composite)[::-1]
    rows = []
    for idx in order:
        if req.sector_filter and ds.sectors[idx] != req.sector_filter:
            continue
        tk = ds.tickers[idx]
        rows.append({
            "ticker": tk,
            "name": ds.names[idx],
            "sector": ds.sectors[idx],
            "price": round(float(ds.prices[-1, idx]), 2),
            "market_cap_b": round(float(ds.market_cap[-1, idx]), 2),
            "adv_m": round(float(ds.adv_usd[-1, idx]), 2),
            "composite_score": round(float(composite[idx]), 3),
            "garp_score": round(float(garp[idx]), 3),
            "factor_scores": {s: round(float(scores[s][-1, idx]), 2) for s in FACTOR_STYLES},
            "dupont": dupont.get(tk, {}),
        })
        if len(rows) >= req.top_n:
            break

    return {
        "as_of": ds.dates[-1],
        "weights_used": {k: round(v, 4) for k, v in norm_w.items()},
        "sectors": sorted(set(ds.sectors)),
        "stocks": rows,
    }


@app.post("/api/backtest")
def run_backtest_api(req: BacktestRequest) -> dict[str, object]:
    invalid = [f for f in req.selected_factors if f not in FACTOR_STYLES]
    if invalid:
        raise HTTPException(status_code=400, detail=f"Invalid factor styles: {invalid}")
    ds = _get_dataset(seed=req.seed, use_active=(req.seed == 42))

    cfg = BacktestConfig(
        selected_factors=req.selected_factors,
        weighting_method=req.weighting_method,
        combination_mode=req.combination_mode,
        normalization=req.normalization,
        rebalance_mode=req.rebalance_mode,
        rebalance_freq=req.rebalance_freq,
        drift_threshold=req.drift_threshold,
        timing_mode=req.timing_mode,
        timing_tilt=req.timing_tilt,
        crash_protection=req.crash_protection,
        target_te=req.target_te,
        transaction_cost_bps=req.transaction_cost_bps,
        hybrid_alpha=req.hybrid_alpha,
        constraints=PortfolioConstraints(
            top_n=req.top_n,
            max_weight=req.max_weight,
            max_turnover=req.max_turnover,
            sector_neutral=req.sector_neutral,
        ),
    )
    res = run_backtest(ds, cfg)
    return {
        "dates": res.dates,
        "metrics": res.metrics,
        "equity_curve": [round(float(x), 4) for x in res.equity_curve],
        "benchmark_curve": [round(float(x), 4) for x in res.benchmark_curve],
        "drawdowns": [round(float(x), 4) for x in res.drawdowns],
        "turnovers": [round(float(x), 4) for x in res.turnovers],
        "factor_weights_history": res.factor_weights_history,
        "regime_history": res.regime_history,
        "crash_scale_history": res.crash_scale_history,
        "attribution": res.attribution,
        "latest_holdings": res.latest_holdings,
    }


@app.post("/api/compare")
def compare_strategies_api(req: CompareRequest) -> dict[str, object]:
    invalid = [f for f in req.selected_factors if f not in FACTOR_STYLES]
    if invalid:
        raise HTTPException(status_code=400, detail=f"Invalid factor styles: {invalid}")
    ds: MarketDataset = _STATE["dataset"]  # type: ignore[assignment]
    rows = run_strategy_comparison(ds, selected_factors=req.selected_factors, methods=req.methods)
    return {
        "selected_factors": req.selected_factors,
        "strategies": rows,
    }


@app.post("/api/upload-csv")
async def upload_custom_csv(file: UploadFile = File(...)) -> dict[str, object]:
    """Upload a custom long-format equity panel CSV (columns: date, ticker, close, ...)."""
    content = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        ds = load_custom_csv(tmp_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    _STATE["dataset"] = ds
    _STATE["source"] = f"Custom CSV: {file.filename} ({ds.n_assets} assets, {ds.n_periods} periods)"
    return {
        "status": "loaded",
        "source": _STATE["source"],
        "n_assets": ds.n_assets,
        "n_periods": ds.n_periods,
        "date_range": [ds.dates[0], ds.dates[-1]],
        "available_metrics": sorted(ds.raw_metrics.keys()),
    }


@app.post("/api/reset-dataset")
def reset_dataset(seed: int = 42) -> dict[str, object]:
    ds = generate_market_dataset(n_assets=60, n_periods=120, seed=seed)
    _STATE["dataset"] = ds
    _STATE["source"] = f"Simulated 10-Factor Equity Universe (seed={seed}, 60 stocks, 120 months)"
    return {
        "status": "reset",
        "source": _STATE["source"],
        "n_assets": ds.n_assets,
        "n_periods": ds.n_periods,
    }
