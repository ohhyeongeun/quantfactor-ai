"""Factor research example: compute all 10 factor styles, GARP, DuPont, and correlations."""

from quantfactor import (
    FactorEngine,
    compute_factor_analytics,
    compute_factor_correlation,
    compute_factor_returns,
    generate_market_dataset,
)


def main() -> None:
    ds = generate_market_dataset(n_assets=60, n_periods=120, seed=7)
    engine = FactorEngine(sector_neutral=True)
    scores = engine.compute_scores(ds)
    analytics = compute_factor_analytics(ds, scores)

    print("=== 10-Factor Validation Summary ===")
    for name, s in analytics.items():
        print(
            f"  {name:18s} | IC={s['ic_mean']:+.4f} | IR={s['information_ratio']:+.3f} | "
            f"Sharpe={s['ls_sharpe']:+.2f} | Turnover={s['avg_monthly_turnover']*100:.1f}%"
        )

    ls_rets = compute_factor_returns(scores, ds.returns)
    names, corr = compute_factor_correlation(ls_rets)
    print(f"\nComputed {len(names)}x{len(names)} factor correlation matrix (mean off-diag={corr[corr < 0.999].mean():+.3f})")

    dupont = engine.compute_dupont_decomposition(ds, t=-1)
    print("\nSample DuPont Decomposition:", dupont[:3])


if __name__ == "__main__":
    main()
