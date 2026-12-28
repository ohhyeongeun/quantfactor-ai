"""Integration tests for walk-forward backtester, CSV loader, CLI, and FastAPI REST service."""

from pathlib import Path

import numpy as np
from click.testing import CliRunner
from fastapi.testclient import TestClient

from quantfactor.backtest.engine import run_backtest, run_strategy_comparison
from quantfactor.cli.main import cli
from quantfactor.data.loader import load_custom_csv
from quantfactor.data.simulator import generate_market_dataset
from quantfactor.types import BacktestConfig, PortfolioConstraints
from quantfactor.web.app import app


def test_walk_forward_backtest_modes():
    ds = generate_market_dataset(n_assets=35, n_periods=60, seed=42)
    for combo in ("blending", "layering"):
        for timing in ("none", "macro", "regime_switching", "ts_momentum", "partial_timing", "ai_rotation"):
            cfg = BacktestConfig(
                selected_factors=["value", "quality", "momentum", "volatility"],
                weighting_method="risk_parity",
                combination_mode=combo,
                timing_mode=timing,
                lookback=18,
                constraints=PortfolioConstraints(top_n=15, max_weight=0.12),
            )
            res = run_backtest(ds, cfg)
            assert len(res.dates) == 42
            assert np.all(np.isfinite(res.equity_curve))
            assert "factor_attribution" in res.attribution
            assert "brinson_attribution" in res.attribution
            assert "stress_tests" in res.attribution
            assert len(res.latest_holdings) > 0


def test_strategy_comparison_subset():
    ds = generate_market_dataset(n_assets=30, n_periods=54, seed=42)
    rows = run_strategy_comparison(
        ds,
        selected_factors=["value", "quality", "momentum"],
        methods=["equal", "risk_parity", "max_sharpe", "ml_ridge", "ml_gbdt", "rl_adaptive"],
    )
    assert len(rows) == 6
    assert all("sharpe_ratio" in r for r in rows)


def test_csv_loader(tmp_path: Path):
    csv_file = tmp_path / "sample.csv"
    lines = ["date,ticker,sector,close,market_cap,pe,roe"]
    rng = np.random.default_rng(7)
    tickers = [f"STK{i:02d}" for i in range(12)]
    prices = np.full(12, 100.0)
    for m in range(1, 37):
        yr = 2022 + (m - 1) // 12
        mo = (m - 1) % 12 + 1
        prices = prices * (1.0 + rng.normal(0.008, 0.04, 12))
        for i, tk in enumerate(tickers):
            lines.append(f"{yr:04d}-{mo:02d},{tk},Tech,{prices[i]:.2f},{10 + i*2},{12 + i},{0.1 + i*0.01:.3f}")
    csv_file.write_text("\n".join(lines), encoding="utf-8")

    ds = load_custom_csv(csv_file)
    assert ds.n_assets == 12
    assert ds.n_periods == 36
    assert "mom_12_1" in ds.raw_metrics


def test_screen_without_financial_metrics():
    rows = ["date,ticker,name,sector,close"]
    for month in range(1, 37):
        date = f"{2020 + (month - 1) // 12}-{(month - 1) % 12 + 1:02d}-28"
        for i in range(12):
            price = 100 + month * (i % 5 + 1) * 0.3 + (month * (i + 3)) % 7
            rows.append(f"{date},T{i},Name {i},Sector {i % 3},{price}")

    client = TestClient(app)
    try:
        upload = client.post(
            "/api/upload-csv",
            files={"file": ("prices.csv", "\n".join(rows).encode())},
        )
        assert upload.status_code == 200, upload.text

        screen = client.post(
            "/api/screen",
            json={"factor_weights": {"momentum": 1}, "top_n": 5},
        )
        assert screen.status_code == 200, screen.text
        assert len(screen.json()["stocks"]) == 5
        assert all(stock["dupont"] == {} for stock in screen.json()["stocks"])
    finally:
        client.post("/api/reset-dataset")


def test_fastapi_endpoints():
    client = TestClient(app)

    r = client.get("/")
    assert r.status_code == 200
    assert "QuantFactor AI" in r.text

    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r = client.get("/api/catalog")
    assert r.status_code == 200
    assert len(r.json()["factor_styles"]) == 10

    r = client.get("/api/factors/analytics")
    assert r.status_code == 200
    assert len(r.json()["factors"]) == 10

    r = client.post("/api/screen", json={"factor_weights": {"value": 0.5, "quality": 0.5}, "top_n": 10})
    assert r.status_code == 200
    assert len(r.json()["stocks"]) == 10

    r = client.post(
        "/api/backtest",
        json={
            "selected_factors": ["value", "quality", "momentum", "volatility"],
            "weighting_method": "risk_parity",
            "timing_mode": "partial_timing",
            "top_n": 20,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert "metrics" in body and "equity_curve" in body and "attribution" in body

    r = client.post(
        "/api/compare",
        json={
            "selected_factors": ["value", "quality", "momentum"],
            "methods": ["equal", "risk_parity", "ml_ridge"],
        },
    )
    assert r.status_code == 200
    assert len(r.json()["strategies"]) == 3


def test_cli_commands():
    runner = CliRunner()
    for args in [
        ["--version"],
        ["factors", "--assets", "30", "--periods", "48"],
        ["screen", "--top", "5", "--assets", "30", "--periods", "48"],
        ["backtest", "--method", "risk_parity", "--timing", "macro", "--assets", "30", "--periods", "48"],
    ]:
        res = runner.invoke(cli, args)
        assert res.exit_code == 0, res.output
