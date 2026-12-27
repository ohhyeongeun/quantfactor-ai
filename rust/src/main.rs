//! High-performance Rust CLI for QuantFactor AI Multi-Factor Portfolio Research & Backtesting.

use std::fs;
use std::path::PathBuf;
use std::process;

use clap::{Parser, Subcommand, ValueEnum};
use serde_json::json;

use quantfactor_rs::backtest::{run_backtest, run_strategy_comparison};
use quantfactor_rs::data::{generate_market_dataset, load_custom_csv};
use quantfactor_rs::factors::{
    compute_factor_analytics, compute_factor_correlation, compute_factor_returns, FactorEngine,
};
use quantfactor_rs::linalg::{argsort_desc, round_dp, Matrix};
use quantfactor_rs::timing::LassoFactorSelector;
use quantfactor_rs::types::{
    factor_label, BacktestConfig, MarketDataset, PortfolioConstraints, FACTOR_STYLES,
};

#[derive(Parser, Debug)]
#[command(
    name = "quantfactor",
    version = "0.1.0",
    about = "QuantFactor AI — High-Performance Rust Multi-Factor Portfolio Engine & CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Debug, ValueEnum)]
#[value(rename_all = "snake_case")]
enum WeightingMethod {
    Equal,
    InverseVol,
    IrWeighted,
    CorrelationAware,
    RiskParity,
    MinVariance,
    MaxSharpe,
    Hybrid,
    MlRidge,
    MlGbdt,
    RlAdaptive,
}

impl WeightingMethod {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Equal => "equal",
            Self::InverseVol => "inverse_vol",
            Self::IrWeighted => "ir_weighted",
            Self::CorrelationAware => "correlation_aware",
            Self::RiskParity => "risk_parity",
            Self::MinVariance => "min_variance",
            Self::MaxSharpe => "max_sharpe",
            Self::Hybrid => "hybrid",
            Self::MlRidge => "ml_ridge",
            Self::MlGbdt => "ml_gbdt",
            Self::RlAdaptive => "rl_adaptive",
        }
    }
}

#[derive(Clone, Debug, ValueEnum)]
#[value(rename_all = "snake_case")]
enum TimingMode {
    None,
    Macro,
    RegimeSwitching,
    TsMomentum,
    PartialTiming,
    AiRotation,
}

impl TimingMode {
    fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Macro => "macro",
            Self::RegimeSwitching => "regime_switching",
            Self::TsMomentum => "ts_momentum",
            Self::PartialTiming => "partial_timing",
            Self::AiRotation => "ai_rotation",
        }
    }
}

#[derive(Clone, Debug, ValueEnum)]
#[value(rename_all = "snake_case")]
enum CombinationMode {
    Blending,
    Layering,
}

impl CombinationMode {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Blending => "blending",
            Self::Layering => "layering",
        }
    }
}

#[derive(Clone, Debug, ValueEnum)]
#[value(rename_all = "snake_case")]
enum RebalanceMode {
    Periodic,
    Threshold,
    CostAware,
    AdaptiveRl,
}

impl RebalanceMode {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Periodic => "periodic",
            Self::Threshold => "threshold",
            Self::CostAware => "cost_aware",
            Self::AdaptiveRl => "adaptive_rl",
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Analyze all 10 factor styles (IC, IR, Sharpe, Turnover, Breadth, AI Importance).
    Factors {
        /// Optional custom panel CSV.
        #[arg(long = "csv")]
        csv_path: Option<PathBuf>,
        /// Simulated universe size.
        #[arg(long, default_value_t = 60)]
        assets: usize,
        /// Simulated monthly periods.
        #[arg(long, default_value_t = 120)]
        periods: usize,
        /// Random seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Screen and rank equities by multi-factor composite score.
    Screen {
        #[arg(long = "factors", default_value = "value,quality,momentum,volatility,growth")]
        factors_str: String,
        /// Number of top-ranked stocks to show.
        #[arg(long, default_value_t = 15)]
        top: usize,
        /// Sector-neutralize factor scores.
        #[arg(long, default_value_t = false)]
        sector_neutral: bool,
        #[arg(long = "csv")]
        csv_path: Option<PathBuf>,
        #[arg(long, default_value_t = 60)]
        assets: usize,
        #[arg(long, default_value_t = 120)]
        periods: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run a walk-forward multi-factor portfolio backtest with risk & attribution analysis.
    Backtest {
        #[arg(long = "factors", default_value = "value,quality,momentum,volatility,growth")]
        factors_str: String,
        #[arg(long, value_enum, default_value = "risk_parity")]
        method: WeightingMethod,
        #[arg(long, value_enum, default_value = "partial_timing")]
        timing: TimingMode,
        #[arg(long, value_enum, default_value = "blending")]
        combination: CombinationMode,
        #[arg(long, value_enum, default_value = "periodic")]
        rebalance: RebalanceMode,
        #[arg(long = "top-n", default_value_t = 25)]
        top_n: usize,
        #[arg(long = "max-weight", default_value_t = 0.08)]
        max_weight: f64,
        #[arg(long = "cost-bps", default_value_t = 15.0)]
        cost_bps: f64,
        #[arg(long = "sector-neutral", default_value_t = false)]
        sector_neutral: bool,
        #[arg(long = "no-crash-guard", default_value_t = false)]
        no_crash_guard: bool,
        #[arg(long = "csv")]
        csv_path: Option<PathBuf>,
        #[arg(long, default_value_t = 60)]
        assets: usize,
        #[arg(long, default_value_t = 120)]
        periods: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Export full result JSON to file.
        #[arg(long = "export-json")]
        export_json: Option<PathBuf>,
    },
    /// Compare all 11 static, risk-based, ML, and RL factor weighting strategies.
    Compare {
        #[arg(long = "factors", default_value = "value,quality,momentum,volatility,growth")]
        factors_str: String,
        #[arg(long = "csv")]
        csv_path: Option<PathBuf>,
        #[arg(long, default_value_t = 60)]
        assets: usize,
        #[arg(long, default_value_t = 120)]
        periods: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

fn load_dataset(
    csv_path: Option<&PathBuf>,
    assets: usize,
    periods: usize,
    seed: u64,
) -> Result<MarketDataset, String> {
    if let Some(p) = csv_path {
        println!("Loading custom CSV dataset: {}", p.display());
        load_custom_csv(p)
    } else {
        Ok(generate_market_dataset(assets, periods, seed, 2016))
    }
}

fn parse_factors(factors_str: &str) -> Result<Vec<String>, String> {
    let trimmed = factors_str.trim().to_lowercase();
    if trimmed == "all" {
        return Ok(FACTOR_STYLES.iter().map(|s| s.to_string()).collect());
    }
    let parsed: Vec<String> = trimmed
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let invalid: Vec<&String> = parsed
        .iter()
        .filter(|f| !FACTOR_STYLES.contains(&f.as_str()))
        .collect();
    if !invalid.is_empty() {
        return Err(format!(
            "Unknown factor(s): {:?}. Valid: {:?}",
            invalid, FACTOR_STYLES
        ));
    }
    if parsed.is_empty() {
        return Err("At least one factor must be specified.".into());
    }
    Ok(parsed)
}

fn print_table(title: &str, headers: &[String], rows: &[Vec<String>], right_align: &[bool]) {
    let cols = headers.len();
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for r in rows {
        for (i, cell) in r.iter().enumerate().take(cols) {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    let total_w: usize = widths.iter().sum::<usize>() + 3 * cols + 1;
    let sep = "-".repeat(total_w);
    println!("\n{}", title);
    println!("{}", sep);
    print!("|");
    for (i, h) in headers.iter().enumerate() {
        if right_align.get(i).copied().unwrap_or(false) {
            print!(" {:>w$} |", h, w = widths[i]);
        } else {
            print!(" {:<w$} |", h, w = widths[i]);
        }
    }
    println!("\n{}", sep);
    for r in rows {
        print!("|");
        for (i, cell) in r.iter().enumerate().take(cols) {
            if right_align.get(i).copied().unwrap_or(false) {
                print!(" {:>w$} |", cell, w = widths[i]);
            } else {
                print!(" {:<w$} |", cell, w = widths[i]);
            }
        }
        println!();
    }
    println!("{}", sep);
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Factors {
            csv_path,
            assets,
            periods,
            seed,
        } => {
            let ds = load_dataset(csv_path.as_ref(), assets, periods, seed)?;
            let engine = FactorEngine::default();
            let scores = engine.compute_scores(&ds, None)?;
            let stats = compute_factor_analytics(&ds, &scores, 0.25);
            let ls_ret = compute_factor_returns(&scores, &ds.returns, 0.25, false);

            let ordered: Vec<String> = FACTOR_STYLES.iter().map(|s| s.to_string()).collect();
            let f_cols: Vec<Vec<f64>> = ordered.iter().map(|f| ls_ret[f][1..].to_vec()).collect();
            let f_mat = Matrix::from_cols(&f_cols);
            let imp = LassoFactorSelector::default().fit_importance(
                &f_mat,
                &ds.benchmark_returns[1..],
                &ordered,
            );

            let headers: Vec<String> = [
                "Factor Style", "IC", "Rank IC", "t-stat", "L/S Return", "L/S Sharpe",
                "Info Ratio", "Turnover", "Lasso Imp",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect();
            let align = [false, true, true, true, true, true, true, true, true];
            let mut rows = Vec::new();
            for f in &ordered {
                let s = &stats[f];
                rows.push(vec![
                    factor_label(f).to_string(),
                    format!("{:+.4}", s.ic_mean),
                    format!("{:+.4}", s.rank_ic_mean),
                    format!("{:+.2}", s.ic_t_stat),
                    format!("{:+.2}%", s.ls_ann_return * 100.0),
                    format!("{:+.2}", s.ls_sharpe),
                    format!("{:+.2}", s.information_ratio),
                    format!("{:.1}%", s.avg_monthly_turnover * 100.0),
                    format!("{:.1}%", imp[f] * 100.0),
                ]);
            }
            print_table(
                "10-Factor Style Validation Analytics (Part II)",
                &headers,
                &rows,
                &align,
            );

            let (names, corr) = compute_factor_correlation(&ls_ret, Some(&ordered));
            let mut cheaders = vec!["Factor".to_string()];
            let mut calign = vec![false];
            for n in &names {
                cheaders.push(n.chars().take(5).collect());
                calign.push(true);
            }
            let mut crows = Vec::new();
            for (i, n) in names.iter().enumerate() {
                let mut row = vec![n.chars().take(8).collect()];
                for j in 0..names.len() {
                    row.push(format!("{:+.2}", corr[(i, j)]));
                }
                crows.push(row);
            }
            print_table(
                "Cross-Factor Return Correlation Matrix (Ch. 14.1.2)",
                &cheaders,
                &crows,
                &calign,
            );
        }

        Commands::Screen {
            factors_str,
            top,
            sector_neutral,
            csv_path,
            assets,
            periods,
            seed,
        } => {
            let selected = parse_factors(&factors_str)?;
            let ds = load_dataset(csv_path.as_ref(), assets, periods, seed)?;
            let engine = FactorEngine::with_options("zscore", 0.025, sector_neutral);
            let scores = engine.compute_scores(&ds, Some(&selected))?;
            let garp = engine.compute_garp_score(&ds)?;
            let last_t = ds.n_periods() - 1;
            let n = ds.n_assets();

            let mut comp = vec![0.0; n];
            for f in &selected {
                let row = scores[f].row(last_t);
                for i in 0..n {
                    comp[i] += row[i] / selected.len() as f64;
                }
            }
            let order = argsort_desc(&comp);
            let top_k = top.min(n);

            let mut headers = vec![
                "Rank".into(),
                "Ticker".into(),
                "Name".into(),
                "Sector".into(),
                "Composite".into(),
                "GARP".into(),
            ];
            let mut align = vec![true, false, false, false, true, true];
            for f in &selected {
                let short: String = f.chars().take(6).collect();
                headers.push(short);
                align.push(true);
            }
            let mut rows = Vec::with_capacity(top_k);
            for (rank, &idx) in order.iter().take(top_k).enumerate() {
                let mut row = vec![
                    (rank + 1).to_string(),
                    ds.tickers[idx].clone(),
                    ds.names[idx].clone(),
                    ds.sectors[idx].clone(),
                    format!("{:+.2}", comp[idx]),
                    format!("{:+.2}", garp[(last_t, idx)]),
                ];
                for f in &selected {
                    row.push(format!("{:+.2}", scores[f][(last_t, idx)]));
                }
                rows.push(row);
            }
            print_table(
                &format!("Multi-Factor Stock Screener — Top {} ({})", top_k, selected.join(", ")),
                &headers,
                &rows,
                &align,
            );
        }

        Commands::Backtest {
            factors_str,
            method,
            timing,
            combination,
            rebalance,
            top_n,
            max_weight,
            cost_bps,
            sector_neutral,
            no_crash_guard,
            csv_path,
            assets,
            periods,
            seed,
            export_json,
        } => {
            let selected = parse_factors(&factors_str)?;
            let ds = load_dataset(csv_path.as_ref(), assets, periods, seed)?;
            let cfg = BacktestConfig {
                selected_factors: selected,
                weighting_method: method.as_str().into(),
                combination_mode: combination.as_str().into(),
                rebalance_mode: rebalance.as_str().into(),
                timing_mode: timing.as_str().into(),
                crash_protection: !no_crash_guard,
                transaction_cost_bps: cost_bps,
                constraints: PortfolioConstraints {
                    top_n,
                    max_weight,
                    sector_neutral,
                    ..PortfolioConstraints::default()
                },
                ..BacktestConfig::default()
            };
            let res = run_backtest(&ds, &cfg, None)?;
            let m = &res.metrics;

            println!("==================================================================");
            println!("QuantFactor AI Walk-Forward Backtest (Rust Engine)");
            println!(
                "Period: {} -> {} ({} months)",
                res.dates.first().map(|s| s.as_str()).unwrap_or("-"),
                res.dates.last().map(|s| s.as_str()).unwrap_or("-"),
                res.dates.len()
            );
            println!(
                "Method: {} | Timing: {} | Mode: {} | Rebalance: {}",
                method.as_str(),
                timing.as_str(),
                combination.as_str(),
                rebalance.as_str()
            );
            println!("==================================================================");

            let mheaders = vec!["Metric".into(), "Portfolio".into(), "Benchmark / Reference".into()];
            let malign = [false, true, true];
            let mrows = vec![
                vec!["CAGR".into(), format!("{:+.2}%", m["cagr"] * 100.0), format!("{:+.2}%", m["benchmark_cagr"] * 100.0)],
                vec!["Total Return".into(), format!("{:+.2}%", m["total_return"] * 100.0), format!("{:+.2}%", m["benchmark_total_return"] * 100.0)],
                vec!["Annualized Volatility".into(), format!("{:.2}%", m["ann_volatility"] * 100.0), format!("{:.2}%", m["benchmark_volatility"] * 100.0)],
                vec!["Sharpe Ratio".into(), format!("{:.3}", m["sharpe_ratio"]), "-".into()],
                vec!["Sortino / Calmar".into(), format!("{:.3} / {:.3}", m["sortino_ratio"], m["calmar_ratio"]), "-".into()],
                vec!["Information Ratio (IR)".into(), format!("{:+.3}", m["information_ratio"]), format!("TE: {:.2}%", m["tracking_error"] * 100.0)],
                vec!["Alpha (ann.) / Beta".into(), format!("{:+.2}% / {:.2}", m["alpha_ann"] * 100.0, m["beta"]), "CAPM".into()],
                vec!["Max Drawdown (MDD)".into(), format!("{:.2}%", m["max_drawdown"] * 100.0), format!("{:.2}%", m["benchmark_mdd"] * 100.0)],
                vec!["Monthly VaR95 / CVaR95".into(), format!("{:.2}% / {:.2}%", m["var_95_monthly"] * 100.0, m["cvar_95_monthly"] * 100.0), "Tail Risk".into()],
                vec!["Avg Monthly Turnover".into(), format!("{:.2}%", m["avg_monthly_turnover"] * 100.0), format!("Cost: {:.0} bps", cost_bps)],
            ];
            print_table("Performance & Risk Summary (Ch. 17.4.3)", &mheaders, &mrows, &malign);

            // Factor Attribution Table
            let fattr = &res.attribution["factor_attribution"];
            let aheaders = vec!["Factor".into(), "Avg Active Exp".into(), "Contribution".into()];
            let aalign = [false, true, true];
            let mut arows = Vec::new();
            if let Some(contribs) = fattr["factor_contributions"].as_object() {
                for (f, c) in contribs {
                    let exp = fattr["average_active_exposures"][f].as_f64().unwrap_or(0.0);
                    let cv = c.as_f64().unwrap_or(0.0);
                    arows.push(vec![
                        factor_label(f).to_string(),
                        format!("{:+.3}", exp),
                        format!("{:+.2}%", cv * 100.0),
                    ]);
                }
            }
            arows.push(vec![
                "Idiosyncratic Alpha".into(),
                "-".into(),
                format!("{:+.2}%", fattr["idiosyncratic_alpha"].as_f64().unwrap_or(0.0) * 100.0),
            ]);
            arows.push(vec![
                "Total Cumulative Active".into(),
                "-".into(),
                format!("{:+.2}%", fattr["cumulative_active_return"].as_f64().unwrap_or(0.0) * 100.0),
            ]);
            print_table("Factor-Based Performance Attribution (Ch. 17.3.1)", &aheaders, &arows, &aalign);

            // Stress Test Table
            let sheaders = vec![
                "Scenario".into(),
                "Type".into(),
                "Market Shock".into(),
                "Est. Portfolio".into(),
                "Relative vs BM".into(),
            ];
            let salign = [false, false, true, true, true];
            let mut srows = Vec::new();
            if let Some(scenarios) = res.attribution["stress_tests"]["scenarios"].as_array() {
                for sc in scenarios {
                    srows.push(vec![
                        sc["name"].as_str().unwrap_or("").to_string(),
                        sc["type"].as_str().unwrap_or("").to_string(),
                        format!("{:+.1}%", sc["market_shock"].as_f64().unwrap_or(0.0) * 100.0),
                        format!("{:+.1}%", sc["estimated_portfolio_return"].as_f64().unwrap_or(0.0) * 100.0),
                        format!("{:+.1}%", sc["relative_vs_benchmark"].as_f64().unwrap_or(0.0) * 100.0),
                    ]);
                }
            }
            print_table("Multi-Scenario Stress Tests (Ch. 17.2.3)", &sheaders, &srows, &salign);

            if let Some(out_path) = export_json {
                let payload = json!({
                    "dates": res.dates,
                    "metrics": res.metrics,
                    "equity_curve": res.equity_curve.iter().map(|&x| round_dp(x, 4)).collect::<Vec<_>>(),
                    "benchmark_curve": res.benchmark_curve.iter().map(|&x| round_dp(x, 4)).collect::<Vec<_>>(),
                    "factor_weights_history": res.factor_weights_history,
                    "attribution": res.attribution,
                    "latest_holdings": res.latest_holdings,
                });
                let text = serde_json::to_string_pretty(&payload)
                    .map_err(|e| format!("JSON serialization error: {}", e))?;
                fs::write(&out_path, text)
                    .map_err(|e| format!("Failed to write {}: {}", out_path.display(), e))?;
                println!("Exported backtest report -> {}", out_path.display());
            }
        }

        Commands::Compare {
            factors_str,
            csv_path,
            assets,
            periods,
            seed,
        } => {
            let selected = parse_factors(&factors_str)?;
            let ds = load_dataset(csv_path.as_ref(), assets, periods, seed)?;
            let mut rows_data = run_strategy_comparison(&ds, Some(&selected), None)?;
            rows_data.sort_by(|a, b| {
                let sa = a.metrics.get("sharpe_ratio").copied().unwrap_or(0.0);
                let sb = b.metrics.get("sharpe_ratio").copied().unwrap_or(0.0);
                sb.total_cmp(&sa)
            });

            let headers: Vec<String> = [
                "Method", "Timing", "CAGR", "Vol", "Sharpe", "Info Ratio", "MDD", "Turnover",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect();
            let align = [false, false, true, true, true, true, true, true];
            let mut rows = Vec::new();
            for r in &rows_data {
                rows.push(vec![
                    r.method.clone(),
                    r.timing_mode.clone(),
                    format!("{:+.2}%", r.metrics.get("cagr").copied().unwrap_or(0.0) * 100.0),
                    format!("{:.2}%", r.metrics.get("ann_volatility").copied().unwrap_or(0.0) * 100.0),
                    format!("{:.3}", r.metrics.get("sharpe_ratio").copied().unwrap_or(0.0)),
                    format!("{:+.3}", r.metrics.get("information_ratio").copied().unwrap_or(0.0)),
                    format!("{:.2}%", r.metrics.get("max_drawdown").copied().unwrap_or(0.0) * 100.0),
                    format!("{:.1}%", r.metrics.get("avg_monthly_turnover").copied().unwrap_or(0.0) * 100.0),
                ]);
            }
            print_table(
                "Multi-Factor Weighting & AI Rotation Leaderboard (Ch. 14-16)",
                &headers,
                &rows,
                &align,
            );
        }
    }

    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {}", e);
        process::exit(1);
    }
}
