"""Quickstart example: run a walk-forward multi-factor backtest and strategy comparison."""

from quantfactor import (
    BacktestConfig,
    PortfolioConstraints,
    generate_market_dataset,
    run_backtest,
    run_strategy_comparison,
)


def main() -> None:
    dataset = generate_market_dataset(n_assets=60, n_periods=120, seed=42)

    config = BacktestConfig(
        selected_factors=["value", "quality", "momentum", "volatility", "growth"],
        weighting_method="risk_parity",
        combination_mode="blending",
        timing_mode="partial_timing",
        rebalance_mode="adaptive_rl",
        crash_protection=True,
        transaction_cost_bps=15.0,
        constraints=PortfolioConstraints(top_n=25, max_weight=0.08),
    )

    res = run_backtest(dataset, config)
    print("=== Risk Parity + Partial Timing Backtest ===")
    for k, v in res.metrics.items():
        print(f"  {k:24s}: {v}")

    print("\n=== Top 5 Holdings ===")
    for h in res.latest_holdings[:5]:
        print(f"  {h['ticker']:8s} ({h['sector']:22s}) weight={h['weight']:.2%} score={h['composite_score']:+.2f}")

    print("\n=== 11-Strategy Leaderboard (by Sharpe) ===")
    rows = sorted(run_strategy_comparison(dataset), key=lambda r: r["sharpe_ratio"], reverse=True)
    for r in rows:
        print(
            f"  {r['method']:18s} | CAGR={r['cagr']*100:+6.2f}% | Sharpe={r['sharpe_ratio']:.3f} | "
            f"IR={r['information_ratio']:+.3f} | MDD={r['max_drawdown']*100:+6.2f}%"
        )


if __name__ == "__main__":
    main()
