"""Rich CLI program for AI Quant Multi-Factor Portfolio Research, Backtesting, and Serving."""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantfactor.backtest.engine import run_backtest, run_strategy_comparison
from quantfactor.data.loader import load_custom_csv
from quantfactor.data.simulator import generate_market_dataset
from quantfactor.factors.analytics import (
    compute_factor_analytics,
    compute_factor_correlation,
    compute_factor_returns,
)
from quantfactor.factors.library import FactorEngine
from quantfactor.timing.ai_models import LassoFactorSelector
from quantfactor.types import (
    FACTOR_LABELS,
    FACTOR_STYLES,
    BacktestConfig,
    MarketDataset,
    PortfolioConstraints,
)

console = Console()


def _load_dataset(csv_path: str | None, n_assets: int, n_periods: int, seed: int) -> MarketDataset:
    if csv_path:
        console.print(f"[cyan]Loading custom CSV dataset:[/cyan] {csv_path}")
        return load_custom_csv(csv_path)
    return generate_market_dataset(n_assets=n_assets, n_periods=n_periods, seed=seed)


def _parse_factors(factors_str: str) -> list[str]:
    if factors_str.strip().lower() == "all":
        return list(FACTOR_STYLES)
    parsed = [f.strip().lower() for f in factors_str.split(",") if f.strip()]
    invalid = [f for f in parsed if f not in FACTOR_STYLES]
    if invalid:
        raise click.BadParameter(f"Unknown factor(s): {invalid}. Valid: {FACTOR_STYLES}")
    return parsed


@click.group()
@click.version_option(version="0.1.0", prog_name="quantfactor")
def cli() -> None:
    """QuantFactor AI — AI Quant Multi-Factor Portfolio Engine & Web Studio."""


@cli.command()
@click.option("--csv", "csv_path", type=click.Path(exists=True), default=None, help="Optional custom panel CSV.")
@click.option("--assets", default=60, show_default=True, help="Simulated universe size.")
@click.option("--periods", default=120, show_default=True, help="Simulated monthly periods.")
@click.option("--seed", default=42, show_default=True, help="Random seed.")
def factors(csv_path: str | None, assets: int, periods: int, seed: int) -> None:
    """Analyze all 10 factor styles (IC, IR, Sharpe, Turnover, Breadth, AI Importance)."""
    ds = _load_dataset(csv_path, assets, periods, seed)
    engine = FactorEngine()
    scores = engine.compute_scores(ds)
    stats = compute_factor_analytics(ds, scores)
    ls_ret = compute_factor_returns(scores, ds.returns, long_only=False)
    F_mat = np.column_stack([ls_ret[f][1:] for f in FACTOR_STYLES])
    imp = LassoFactorSelector().fit_importance(F_mat, ds.benchmark_returns[1:], list(FACTOR_STYLES))

    tbl = Table(title="10-Factor Style Validation Analytics (Part II)", show_lines=False)
    tbl.add_column("Factor Style", style="bold cyan")
    tbl.add_column("IC", justify="right")
    tbl.add_column("Rank IC", justify="right")
    tbl.add_column("t-stat", justify="right")
    tbl.add_column("L/S Return", justify="right")
    tbl.add_column("L/S Sharpe", justify="right")
    tbl.add_column("Info Ratio", justify="right", style="bold green")
    tbl.add_column("Turnover", justify="right")
    tbl.add_column("Lasso Imp", justify="right", style="magenta")

    for f in FACTOR_STYLES:
        s = stats[f]
        tbl.add_row(
            FACTOR_LABELS[f],
            f"{s['ic_mean']:+.4f}",
            f"{s['rank_ic_mean']:+.4f}",
            f"{s['ic_t_stat']:+.2f}",
            f"{s['ls_ann_return'] * 100:+.2f}%",
            f"{s['ls_sharpe']:+.2f}",
            f"{s['information_ratio']:+.2f}",
            f"{s['avg_monthly_turnover'] * 100:.1f}%",
            f"{imp[f] * 100:.1f}%",
        )
    console.print(tbl)

    names, corr = compute_factor_correlation(ls_ret)
    ctbl = Table(title="Cross-Factor Return Correlation Matrix (Ch. 14.1.2)")
    ctbl.add_column("Factor", style="bold")
    for n in names:
        ctbl.add_column(n[:5], justify="right")
    for i, n in enumerate(names):
        ctbl.add_row(n[:8], *[f"{corr[i, j]:+.2f}" for j in range(len(names))])
    console.print(ctbl)


@cli.command()
@click.option("--factors", "factors_str", default="value,quality,momentum,volatility,growth", show_default=True)
@click.option("--top", default=15, show_default=True, help="Number of top-ranked stocks to show.")
@click.option("--sector-neutral", is_flag=True, default=False, help="Sector-neutralize factor scores.")
@click.option("--csv", "csv_path", type=click.Path(exists=True), default=None)
@click.option("--assets", default=60, show_default=True)
@click.option("--periods", default=120, show_default=True)
@click.option("--seed", default=42, show_default=True)
def screen(
    factors_str: str,
    top: int,
    sector_neutral: bool,
    csv_path: str | None,
    assets: int,
    periods: int,
    seed: int,
) -> None:
    """Screen and rank equities by multi-factor composite score."""
    selected = _parse_factors(factors_str)
    ds = _load_dataset(csv_path, assets, periods, seed)
    engine = FactorEngine(sector_neutral=sector_neutral)
    scores = engine.compute_scores(ds, styles=selected)
    garp = engine.compute_garp_score(ds)[-1]

    comp = sum(scores[f][-1] for f in selected) / len(selected)
    order = np.argsort(comp)[::-1][:top]

    tbl = Table(title=f"Multi-Factor Stock Screener — Top {top} ({', '.join(selected)})")
    tbl.add_column("Rank", justify="right", style="dim")
    tbl.add_column("Ticker", style="bold cyan")
    tbl.add_column("Name")
    tbl.add_column("Sector", style="yellow")
    tbl.add_column("Composite", justify="right", style="bold green")
    tbl.add_column("GARP", justify="right")
    for f in selected:
        tbl.add_column(f[:6].title(), justify="right")

    for rank, idx in enumerate(order, 1):
        tbl.add_row(
            str(rank),
            ds.tickers[idx],
            ds.names[idx],
            ds.sectors[idx],
            f"{comp[idx]:+.2f}",
            f"{garp[idx]:+.2f}",
            *[f"{scores[f][-1, idx]:+.2f}" for f in selected],
        )
    console.print(tbl)


@cli.command()
@click.option("--factors", "factors_str", default="value,quality,momentum,volatility,growth", show_default=True)
@click.option(
    "--method",
    type=click.Choice([
        "equal", "inverse_vol", "ir_weighted", "correlation_aware",
        "risk_parity", "min_variance", "max_sharpe", "hybrid",
        "ml_ridge", "ml_gbdt", "rl_adaptive",
    ]),
    default="risk_parity",
    show_default=True,
)
@click.option(
    "--timing",
    type=click.Choice(["none", "macro", "regime_switching", "ts_momentum", "partial_timing", "ai_rotation"]),
    default="partial_timing",
    show_default=True,
)
@click.option("--combination", type=click.Choice(["blending", "layering"]), default="blending", show_default=True)
@click.option("--rebalance", type=click.Choice(["periodic", "threshold", "cost_aware", "adaptive_rl"]), default="periodic", show_default=True)
@click.option("--top-n", default=25, show_default=True)
@click.option("--max-weight", default=0.08, show_default=True)
@click.option("--cost-bps", default=15.0, show_default=True)
@click.option("--sector-neutral", is_flag=True, default=False)
@click.option("--no-crash-guard", is_flag=True, default=False)
@click.option("--csv", "csv_path", type=click.Path(exists=True), default=None)
@click.option("--assets", default=60, show_default=True)
@click.option("--periods", default=120, show_default=True)
@click.option("--seed", default=42, show_default=True)
@click.option("--export-json", type=click.Path(), default=None, help="Export full result JSON to file.")
def backtest(
    factors_str: str,
    method: str,
    timing: str,
    combination: str,
    rebalance: str,
    top_n: int,
    max_weight: float,
    cost_bps: float,
    sector_neutral: bool,
    no_crash_guard: bool,
    csv_path: str | None,
    assets: int,
    periods: int,
    seed: int,
    export_json: str | None,
) -> None:
    """Run a walk-forward multi-factor portfolio backtest with risk & attribution analysis."""
    selected = _parse_factors(factors_str)
    ds = _load_dataset(csv_path, assets, periods, seed)
    cfg = BacktestConfig(
        selected_factors=selected,
        weighting_method=method,
        combination_mode=combination,
        rebalance_mode=rebalance,
        timing_mode=timing,
        crash_protection=not no_crash_guard,
        transaction_cost_bps=cost_bps,
        constraints=PortfolioConstraints(
            top_n=top_n,
            max_weight=max_weight,
            sector_neutral=sector_neutral,
        ),
    )
    res = run_backtest(ds, cfg)
    m = res.metrics

    console.print(
        Panel.fit(
            f"[bold cyan]QuantFactor AI Walk-Forward Backtest[/bold cyan]\n"
            f"Period: {res.dates[0]} -> {res.dates[-1]} ({len(res.dates)} months)\n"
            f"Method: [bold]{method}[/bold] | Timing: [bold]{timing}[/bold] | Mode: [bold]{combination}[/bold] | Rebalance: [bold]{rebalance}[/bold]",
            border_style="cyan",
        )
    )

    mtbl = Table(title="Performance & Risk Summary (Ch. 17.4.3)")
    mtbl.add_column("Metric", style="bold")
    mtbl.add_column("Portfolio", justify="right", style="bold green")
    mtbl.add_column("Benchmark / Reference", justify="right", style="dim")

    mtbl.add_row("CAGR", f"{m['cagr']*100:+.2f}%", f"{m['benchmark_cagr']*100:+.2f}%")
    mtbl.add_row("Total Return", f"{m['total_return']*100:+.2f}%", f"{m['benchmark_total_return']*100:+.2f}%")
    mtbl.add_row("Annualized Volatility", f"{m['ann_volatility']*100:.2f}%", f"{m['benchmark_volatility']*100:.2f}%")
    mtbl.add_row("Sharpe Ratio", f"{m['sharpe_ratio']:.3f}", "-")
    mtbl.add_row("Sortino / Calmar", f"{m['sortino_ratio']:.3f} / {m['calmar_ratio']:.3f}", "-")
    mtbl.add_row("Information Ratio (IR)", f"{m['information_ratio']:+.3f}", f"TE: {m['tracking_error']*100:.2f}%")
    mtbl.add_row("Alpha (ann.) / Beta", f"{m['alpha_ann']*100:+.2f}% / {m['beta']:.2f}", "CAPM")
    mtbl.add_row("Max Drawdown (MDD)", f"{m['max_drawdown']*100:.2f}%", f"{m['benchmark_mdd']*100:.2f}%")
    mtbl.add_row("Monthly VaR95 / CVaR95", f"{m['var_95_monthly']*100:.2f}% / {m['cvar_95_monthly']*100:.2f}%", "Tail Risk")
    mtbl.add_row("Avg Monthly Turnover", f"{m['avg_monthly_turnover']*100:.2f}%", f"Cost: {cost_bps:.0f} bps")
    console.print(mtbl)

    # Factor Attribution Table
    fattr = res.attribution["factor_attribution"]
    atbl = Table(title="Factor-Based Performance Attribution (Ch. 17.3.1)")
    atbl.add_column("Factor", style="cyan")
    atbl.add_column("Avg Active Exp", justify="right")
    atbl.add_column("Contribution", justify="right", style="bold")
    for f, c in fattr["factor_contributions"].items():
        atbl.add_row(FACTOR_LABELS[f], f"{fattr['average_active_exposures'][f]:+.3f}", f"{c*100:+.2f}%")
    atbl.add_row("Idiosyncratic Alpha", "-", f"{fattr['idiosyncratic_alpha']*100:+.2f}%")
    atbl.add_row("Total Cumulative Active", "-", f"{fattr['cumulative_active_return']*100:+.2f}%")
    console.print(atbl)

    # Stress Test Table
    stbl = Table(title="Multi-Scenario Stress Tests (Ch. 17.2.3)")
    stbl.add_column("Scenario", style="bold")
    stbl.add_column("Type")
    stbl.add_column("Market Shock", justify="right")
    stbl.add_column("Est. Portfolio", justify="right", style="yellow")
    stbl.add_column("Relative vs BM", justify="right", style="green")
    for sc in res.attribution["stress_tests"]["scenarios"]:
        stbl.add_row(
            sc["name"],
            sc["type"],
            f"{sc['market_shock']*100:+.1f}%",
            f"{sc['estimated_portfolio_return']*100:+.1f}%",
            f"{sc['relative_vs_benchmark']*100:+.1f}%",
        )
    console.print(stbl)

    if export_json:
        payload = {
            "dates": res.dates,
            "metrics": res.metrics,
            "equity_curve": [round(float(x), 4) for x in res.equity_curve],
            "benchmark_curve": [round(float(x), 4) for x in res.benchmark_curve],
            "factor_weights_history": res.factor_weights_history,
            "attribution": res.attribution,
            "latest_holdings": res.latest_holdings,
        }
        Path(export_json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"[green]Exported backtest report -> {export_json}[/green]")


@cli.command()
@click.option("--factors", "factors_str", default="value,quality,momentum,volatility,growth", show_default=True)
@click.option("--csv", "csv_path", type=click.Path(exists=True), default=None)
@click.option("--assets", default=60, show_default=True)
@click.option("--periods", default=120, show_default=True)
@click.option("--seed", default=42, show_default=True)
def compare(factors_str: str, csv_path: str | None, assets: int, periods: int, seed: int) -> None:
    """Compare all 11 static, risk-based, ML, and RL factor weighting strategies."""
    selected = _parse_factors(factors_str)
    ds = _load_dataset(csv_path, assets, periods, seed)
    rows = run_strategy_comparison(ds, selected_factors=selected)
    rows.sort(key=lambda r: float(r["sharpe_ratio"]), reverse=True)

    tbl = Table(title="Multi-Factor Weighting & AI Rotation Leaderboard (Ch. 14–16)")
    tbl.add_column("Method", style="bold cyan")
    tbl.add_column("Timing")
    tbl.add_column("CAGR", justify="right")
    tbl.add_column("Vol", justify="right")
    tbl.add_column("Sharpe", justify="right", style="bold green")
    tbl.add_column("Info Ratio", justify="right", style="magenta")
    tbl.add_column("MDD", justify="right", style="red")
    tbl.add_column("Turnover", justify="right")

    for r in rows:
        tbl.add_row(
            str(r["method"]),
            str(r["timing_mode"]),
            f"{float(r['cagr'])*100:+.2f}%",
            f"{float(r['ann_volatility'])*100:.2f}%",
            f"{float(r['sharpe_ratio']):.3f}",
            f"{float(r['information_ratio']):+.3f}",
            f"{float(r['max_drawdown'])*100:.2f}%",
            f"{float(r['avg_monthly_turnover'])*100:.1f}%",
        )
    console.print(tbl)


@cli.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host address.")
@click.option("--port", default=8000, show_default=True, type=int, help="Bind port.")
@click.option("--reload", is_flag=True, default=False, help="Enable auto-reload for development.")
def serve(host: str, port: int, reload: bool) -> None:
    """Launch the QuantFactor AI FastAPI REST Service & Interactive Web Studio."""
    import uvicorn

    console.print(
        Panel.fit(
            f"[bold green]QuantFactor AI Web Studio & REST API[/bold green]\n"
            f"Dashboard: [cyan]http://{host}:{port}[/cyan]\n"
            f"API Docs:  [cyan]http://{host}:{port}/docs[/cyan]",
            border_style="green",
        )
    )
    uvicorn.run("quantfactor.web.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    cli()
