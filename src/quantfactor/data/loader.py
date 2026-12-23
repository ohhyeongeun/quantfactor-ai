"""CSV/JSON custom equity panel loader and dataset exporter."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from quantfactor.types import MarketDataset


def load_custom_csv(csv_path: str | Path) -> MarketDataset:
    """Load a long-format panel CSV into a MarketDataset.

    Required columns:
        date, ticker, close
    Optional columns:
        name, sector, market_cap, adv_usd, and any single-factor raw metric columns
        (e.g., pe, pb, roe, sales_growth, dividend_yield, beta, ...).
    """
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV file is empty: {path}")

    required = {"date", "ticker", "close"}
    cols = set(rows[0].keys())
    missing = required - cols
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    dates = sorted({r["date"].strip() for r in rows})
    tickers = sorted({r["ticker"].strip() for r in rows})
    d_idx = {d: i for i, d in enumerate(dates)}
    t_idx = {tk: i for i, tk in enumerate(tickers)}
    T, N = len(dates), len(tickers)

    prices = np.full((T, N), np.nan, dtype=float)
    market_cap = np.full((T, N), 10.0, dtype=float)
    adv_usd = np.full((T, N), 25.0, dtype=float)
    names_map: dict[str, str] = {}
    sectors_map: dict[str, str] = {}

    meta_cols = {"date", "ticker", "name", "sector", "close", "market_cap", "adv_usd"}
    metric_cols = [c for c in rows[0].keys() if c not in meta_cols]
    raw_metrics: dict[str, np.ndarray] = {c: np.full((T, N), np.nan, dtype=float) for c in metric_cols}

    for r in rows:
        ti = d_idx[r["date"].strip()]
        ni = t_idx[r["ticker"].strip()]
        tk = r["ticker"].strip()
        names_map.setdefault(tk, (r.get("name") or tk).strip())
        sectors_map.setdefault(tk, (r.get("sector") or "General").strip())
        prices[ti, ni] = float(r["close"])
        if r.get("market_cap"):
            market_cap[ti, ni] = float(r["market_cap"])
        if r.get("adv_usd"):
            adv_usd[ti, ni] = float(r["adv_usd"])
        for mc in metric_cols:
            val = r.get(mc)
            if val is not None and str(val).strip() != "":
                raw_metrics[mc][ti, ni] = float(val)

    # Forward-fill missing prices and replace remaining NaNs with cross-sectional median
    for j in range(N):
        for i in range(1, T):
            if np.isnan(prices[i, j]):
                prices[i, j] = prices[i - 1, j]
        if np.isnan(prices[0, j]):
            valid = prices[:, j][~np.isnan(prices[:, j])]
            prices[:, j] = np.where(np.isnan(prices[:, j]), valid[0] if len(valid) else 100.0, prices[:, j])

    returns = np.zeros((T, N), dtype=float)
    if T > 1:
        returns[1:] = prices[1:] / np.maximum(prices[:-1], 1e-8) - 1.0

    # Derive price-based momentum and volatility if not supplied
    if "mom_12_1" not in raw_metrics:
        mom = np.zeros((T, N))
        for t in range(12, T):
            mom[t] = prices[t - 1] / np.maximum(prices[t - 12], 1e-8) - 1.0
        raw_metrics["mom_12_1"] = mom
    if "hist_vol" not in raw_metrics:
        hvol = np.full((T, N), 0.25)
        for t in range(3, T):
            w0 = max(0, t - 11)
            hvol[t] = np.std(returns[w0 : t + 1], axis=0) * np.sqrt(12)
        raw_metrics["hist_vol"] = hvol
    if "market_cap" not in raw_metrics:
        raw_metrics["market_cap"] = market_cap

    cap_w = market_cap / np.maximum(np.sum(market_cap, axis=1, keepdims=True), 1e-8)
    benchmark_returns = np.sum(np.roll(cap_w, 1, axis=0) * returns, axis=1)
    benchmark_returns[0] = float(np.mean(returns[0]))

    # Minimal macro series derived from benchmark volatility
    bm_vol = np.array([
        float(np.std(benchmark_returns[max(0, t - 5) : t + 1]) * np.sqrt(12) * 100.0)
        if t >= 2
        else 16.0
        for t in range(T)
    ])
    macro = {
        "gdp_growth": np.full(T, 2.0),
        "inflation": np.full(T, 2.2),
        "rate_level": np.full(T, 3.0),
        "credit_spread": np.clip(bm_vol / 10.0, 0.8, 5.0),
        "vix": np.clip(bm_vol, 10.0, 65.0),
    }

    return MarketDataset(
        dates=dates,
        tickers=tickers,
        names=[names_map[tk] for tk in tickers],
        sectors=[sectors_map[tk] for tk in tickers],
        prices=prices,
        returns=returns,
        benchmark_returns=benchmark_returns,
        market_cap=market_cap,
        adv_usd=adv_usd,
        raw_metrics=raw_metrics,
        macro=macro,
        true_regimes=None,
    )


def export_dataset_json(dataset: MarketDataset, output_path: str | Path) -> Path:
    """Export dataset summary metadata to JSON."""
    path = Path(output_path)
    payload = {
        "n_periods": dataset.n_periods,
        "n_assets": dataset.n_assets,
        "date_range": [dataset.dates[0], dataset.dates[-1]],
        "tickers": dataset.tickers,
        "sectors": dataset.sectors,
        "available_metrics": sorted(dataset.raw_metrics.keys()),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
