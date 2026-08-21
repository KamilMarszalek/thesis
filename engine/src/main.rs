use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use engine::backtest::{self, BacktestConfig, CostModel};
use engine::baselines::{BuyHold, RsiThreshold, SmaCrossover};
use engine::lstm_strategy::LstmStrategy;
use engine::market::MarketData;
use engine::metrics;
use engine::report::{self, BacktestReport, ReportConfig};
use engine::strategy::Strategy;
use engine::sweep::{self, AdmissibilityRule, Grid, SweepReport, Window};
use std::path::PathBuf;

// Frozen by decisions.md §4: the baselines are fixed for phase 2, not swept.
const SMA_FAST: usize = 24;
const SMA_SLOW: usize = 168;
const RSI_OVERSOLD: f64 = 30.0;
const RSI_OVERBOUGHT: f64 = 70.0;

#[derive(Parser)]
#[command(
    name = "engine",
    version,
    about = "Backtest engine for the crypto LSTM thesis"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Backtest an exported LSTM bundle against the three baselines over one window.
    Backtest(BacktestArgs),
    /// Score a grid of probability thresholds over one window, reusing a single forward pass.
    Sweep(SweepArgs),
}

#[derive(Args)]
struct BacktestArgs {
    /// Directory holding model.onnx, scaler.json, model_card.json and parity_case.json.
    #[arg(long)]
    bundle: PathBuf,
    /// Labeled parquet file for the same symbol as the bundle.
    #[arg(long)]
    data: PathBuf,
    /// Directory the per-symbol reports are written under.
    #[arg(long)]
    out: PathBuf,
    /// First bar of the window, as YYYY-MM-DD or an RFC 3339 timestamp.
    #[arg(long, default_value = "2024-01-01")]
    test_start: String,
    /// Exclusive upper bound of the window, same format. Omit to run to the end of the data.
    /// Pass 2024-01-01 together with --test-start 2023-01-01 to sweep thresholds on the
    /// validation split instead of the test split.
    #[arg(long)]
    test_end: Option<String>,
    #[arg(long, default_value_t = 0.55)]
    p_hi: f64,
    #[arg(long, default_value_t = 0.45)]
    p_lo: f64,
    #[arg(long, default_value_t = 10.0)]
    commission_bps: f64,
    #[arg(long, default_value_t = 5.0)]
    slippage_bps: f64,
    #[arg(long, default_value_t = 10_000.0)]
    initial_equity: f64,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Backtest(args) => backtest_command(&args),
        Command::Sweep(args) => sweep_command(&args),
    }
}

fn backtest_command(args: &BacktestArgs) -> Result<()> {
    let lstm = LstmStrategy::load(&args.bundle, args.p_lo, args.p_hi)
        .with_context(|| format!("Loading bundle {}", args.bundle.display()))?;
    let seq_length = lstm.seq_length();
    let features_hash = lstm.features_hash().to_string();

    let mut market = MarketData::load_parquet(&args.data, lstm.feature_cols())
        .with_context(|| format!("Loading market data {}", args.data.display()))?
        .slice_from_timestamp(parse_timestamp(&args.test_start)?)
        .with_context(|| format!("Slicing the window from {}", args.test_start))?;
    if let Some(test_end) = &args.test_end {
        market = market
            .slice_until_timestamp(parse_timestamp(test_end)?)
            .with_context(|| format!("Slicing the window until {test_end}"))?;
    }

    let strategies: Vec<Box<dyn Strategy>> = vec![
        Box::new(lstm),
        Box::new(BuyHold),
        Box::new(SmaCrossover::new(SMA_FAST, SMA_SLOW)?),
        Box::new(RsiThreshold::new(RSI_OVERSOLD, RSI_OVERBOUGHT)?),
    ];
    // Every strategy is scored over the same bars, so the slowest warm-up sets the start for
    // all of them. Otherwise buy&hold would win on range rather than on quality.
    let warmup_bars = strategies
        .iter()
        .map(|strategy| strategy.warmup_bars())
        .max()
        .unwrap_or(0);
    let config = BacktestConfig {
        initial_equity: args.initial_equity,
        costs: CostModel {
            commission_bps: args.commission_bps,
            slippage_bps: args.slippage_bps,
        },
        first_execution_index: warmup_bars + 1,
    };

    let mut reports = Vec::with_capacity(strategies.len());
    for strategy in &strategies {
        let run = backtest::run(strategy.as_ref(), &market, &config)
            .with_context(|| format!("Backtesting {}", strategy.name()))?;
        let report = BacktestReport {
            symbol: run.symbol.clone(),
            strategy: run.strategy.clone(),
            config: ReportConfig {
                p_lo: args.p_lo,
                p_hi: args.p_hi,
                commission_bps: args.commission_bps,
                slippage_bps: args.slippage_bps,
                initial_equity: args.initial_equity,
                seq_length,
                features_hash: features_hash.clone(),
                test_start: args.test_start.clone(),
                test_end: args.test_end.clone(),
                first_execution_index: config.first_execution_index,
                first_execution_time: report::format_timestamp(run.timestamps[0])?,
                last_execution_time: report::format_timestamp(
                    run.timestamps[run.timestamps.len() - 1],
                )?,
            },
            metrics: metrics::compute(&run)?,
            n_time_gaps: market.n_time_gaps(),
        };

        let json_path = report::write_report(&report, &args.out)?;
        let csv_path = report::write_equity_curve(&run, &args.out)?;
        println!("{}  ->  {}", json_path.display(), csv_path.display());
        reports.push(report);
    }

    print_summary(&reports);
    Ok(())
}

#[derive(Args)]
struct SweepArgs {
    #[arg(long)]
    bundle: PathBuf,
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = "2023-01-01")]
    test_start: String,
    #[arg(long)]
    test_end: Option<String>,
    /// Comma-separated entry thresholds.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "0.50,0.55,0.60,0.65,0.70"
    )]
    p_hi_grid: Vec<f64>,
    /// Comma-separated exit thresholds.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "0.30,0.35,0.40,0.45,0.50"
    )]
    p_lo_grid: Vec<f64>,
    #[arg(long, default_value_t = 10.0)]
    commission_bps: f64,
    #[arg(long, default_value_t = 5.0)]
    slippage_bps: f64,
    #[arg(long, default_value_t = 10_000.0)]
    initial_equity: f64,
    #[arg(long, default_value_t = 10)]
    min_trades: usize,
    #[arg(long, default_value_t = 0.05)]
    min_exposure: f64,
}

fn sweep_command(args: &SweepArgs) -> Result<()> {
    // Any threshold pair loads the same model and the same probabilities, so the pair used
    // here only has to be valid - the grid supplies the ones that are actually scored.
    let lstm = LstmStrategy::load(&args.bundle, 0.45, 0.55)
        .with_context(|| format!("Loading bundle {}", args.bundle.display()))?;

    let mut market = MarketData::load_parquet(&args.data, lstm.feature_cols())
        .with_context(|| format!("Loading market data {}", args.data.display()))?
        .slice_from_timestamp(parse_timestamp(&args.test_start)?)
        .with_context(|| format!("Slicing the window from {}", args.test_start))?;
    if let Some(test_end) = &args.test_end {
        market = market
            .slice_until_timestamp(parse_timestamp(test_end)?)
            .with_context(|| format!("Slicing the window until {test_end}"))?;
    }

    let baselines: Vec<Box<dyn Strategy>> = vec![
        Box::new(BuyHold),
        Box::new(SmaCrossover::new(SMA_FAST, SMA_SLOW)?),
        Box::new(RsiThreshold::new(RSI_OVERSOLD, RSI_OVERBOUGHT)?),
    ];
    // The same rule as `backtest`: the slowest warm-up opens the window for everyone, LSTM
    // included, or the grid would be scored over more bars than the baselines.
    let warmup_bars = baselines
        .iter()
        .map(|baseline| baseline.warmup_bars())
        .chain(std::iter::once(lstm.warmup_bars()))
        .max()
        .unwrap_or(0);
    let config = BacktestConfig {
        initial_equity: args.initial_equity,
        costs: CostModel {
            commission_bps: args.commission_bps,
            slippage_bps: args.slippage_bps,
        },
        first_execution_index: warmup_bars + 1,
    };
    let rule = AdmissibilityRule {
        min_trades: args.min_trades,
        min_exposure: args.min_exposure,
    };

    let refs: Vec<&dyn Strategy> = baselines.iter().map(|boxed| boxed.as_ref()).collect();
    let report = sweep::run(
        &lstm,
        &refs,
        &market,
        &Grid::new(args.p_lo_grid.clone(), args.p_hi_grid.clone())?,
        &config,
        &rule,
        &Window {
            start: args.test_start.clone(),
            end: args.test_end.clone(),
        },
    )?;

    let path = sweep::write_sweep(&report, &args.out)?;
    println!("{}", path.display());
    print_sweep_summary(&report);
    Ok(())
}

fn print_sweep_summary(report: &SweepReport) {
    println!(
        "\n{:>6} {:>6} {:>11} {:>9} {:>8} {:>9} {:>6}",
        "p_lo", "p_hi", "total_ret", "sharpe", "trades", "exposure", "ok"
    );
    for point in &report.grid {
        println!(
            "{:>6.2} {:>6.2} {:>10.2}% {:>9} {:>8} {:>9.3} {:>6}",
            point.p_lo,
            point.p_hi,
            point.metrics.total_return * 100.0,
            optional(point.metrics.sharpe),
            point.metrics.n_trades,
            point.metrics.exposure,
            if point.admissible { "yes" } else { "NO" }
        );
    }
}

fn parse_timestamp(value: &str) -> Result<i64> {
    if let Ok(time) = chrono::DateTime::parse_from_rfc3339(value) {
        return Ok(time.timestamp_millis());
    }
    let date = chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d").with_context(|| {
        format!("Cannot read {value} as a date (YYYY-MM-DD) or an RFC 3339 timestamp")
    })?;
    Ok(date
        .and_hms_opt(0, 0, 0)
        .context("Midnight is a valid time")?
        .and_utc()
        .timestamp_millis())
}

fn print_summary(reports: &[BacktestReport]) {
    println!(
        "\n{:<22} {:>11} {:>9} {:>9} {:>9} {:>8} {:>9} {:>9}",
        "strategy", "total_ret", "cagr", "sharpe", "max_dd", "trades", "exposure", "turnover"
    );
    for report in reports {
        let metrics = &report.metrics;
        println!(
            "{:<22} {:>10.2}% {:>8.2}% {:>9} {:>8.2}% {:>8} {:>9.3} {:>9.1}",
            report.strategy,
            metrics.total_return * 100.0,
            metrics.cagr * 100.0,
            optional(metrics.sharpe),
            metrics.max_drawdown * 100.0,
            metrics.n_trades,
            metrics.exposure,
            metrics.turnover
        );
    }
}

fn optional(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_string(), |value| format!("{value:.3}"))
}
