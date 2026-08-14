use crate::backtest::BacktestRun;
use crate::metrics::Metrics;
use anyhow::Result;
use chrono::DateTime;
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Everything needed to reproduce a result: the thresholds and costs it was run with, and
/// `features_hash`, which pins it to one exported bundle.
#[derive(Debug, Serialize)]
pub struct ReportConfig {
    pub p_lo: f64,
    pub p_hi: f64,
    pub commission_bps: f64,
    pub slippage_bps: f64,
    pub initial_equity: f64,
    pub seq_length: usize,
    pub features_hash: String,
    pub test_start: String,
    pub test_end: Option<String>,
    pub first_execution_index: usize,
    pub first_execution_time: String,
    pub last_execution_time: String,
}

#[derive(Debug, Serialize)]
pub struct BacktestReport {
    pub symbol: String,
    pub strategy: String,
    pub config: ReportConfig,
    pub metrics: Metrics,
    pub n_time_gaps: usize,
}

pub fn write_report(report: &BacktestReport, out_dir: &Path) -> Result<PathBuf> {
    let path = prepare_path(
        out_dir,
        &report.symbol,
        &format!("{}.json", report.strategy),
    )?;
    std::fs::write(&path, serde_json::to_string_pretty(report)? + "\n")?;
    Ok(path)
}

pub fn write_equity_curve(run: &BacktestRun, out_dir: &Path) -> Result<PathBuf> {
    use std::fmt::Write;

    let path = prepare_path(
        out_dir,
        &run.symbol,
        &format!("{}_equity.csv", run.strategy),
    )?;
    let mut csv = String::from("timestamp,position,bar_return,equity\n");
    for bar in 0..run.equity.len() {
        writeln!(
            csv,
            "{},{},{},{}",
            format_timestamp(run.timestamps[bar])?,
            run.positions[bar],
            run.bar_returns[bar],
            run.equity[bar]
        )?;
    }
    std::fs::write(&path, csv)?;
    Ok(path)
}

pub fn format_timestamp(millis: i64) -> Result<String> {
    DateTime::from_timestamp_millis(millis)
        .map(|time| time.format("%Y-%m-%dT%H:%M:%SZ").to_string())
        .ok_or_else(|| anyhow::anyhow!("Timestamp {millis} cannot be represented as a date"))
}

fn prepare_path(out_dir: &Path, symbol: &str, file_name: &str) -> Result<PathBuf> {
    if symbol.is_empty() {
        anyhow::bail!("Cannot write a report for an unnamed symbol");
    }
    let dir = out_dir.join(symbol);
    std::fs::create_dir_all(&dir)?;
    Ok(dir.join(file_name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backtest::Trade;

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("engine-report-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn run() -> BacktestRun {
        BacktestRun {
            strategy: "buy_and_hold".to_string(),
            symbol: "BTCUSDT-1h".to_string(),
            initial_equity: 10_000.0,
            timestamps: vec![1_704_672_000_000, 1_704_675_600_000],
            positions: vec![1.0, 1.0],
            bar_returns: vec![-0.0015, 0.25],
            equity: vec![9_985.0, 12_481.25],
            trades: vec![Trade {
                entry_index: 0,
                exit_index: 1,
                entry_price: 100.0,
                exit_price: 125.0,
                gross_return: 0.25,
                net_return: 0.248125,
                bars_held: 2,
                closed: false,
            }],
        }
    }

    fn report() -> BacktestReport {
        let run = run();
        BacktestReport {
            symbol: run.symbol.clone(),
            strategy: run.strategy.clone(),
            config: ReportConfig {
                p_lo: 0.45,
                p_hi: 0.55,
                commission_bps: 10.0,
                slippage_bps: 5.0,
                initial_equity: 10_000.0,
                seq_length: 168,
                features_hash: "f9c02031".to_string(),
                test_start: "2024-01-01".to_string(),
                test_end: None,
                first_execution_index: 168,
                first_execution_time: format_timestamp(run.timestamps[0]).unwrap(),
                last_execution_time: format_timestamp(run.timestamps[1]).unwrap(),
            },
            metrics: crate::metrics::compute(&run).unwrap(),
            n_time_gaps: 0,
        }
    }

    #[test]
    fn timestamps_are_written_as_utc_iso_8601() {
        assert_eq!(
            format_timestamp(1_704_672_000_000).unwrap(),
            "2024-01-08T00:00:00Z"
        );
        assert_eq!(
            format_timestamp(1_546_905_600_000).unwrap(),
            "2019-01-08T00:00:00Z"
        );
    }

    #[test]
    fn a_report_lands_under_its_symbol_and_parses_back() {
        let out_dir = scratch_dir("json");

        let path = write_report(&report(), &out_dir).unwrap();

        assert_eq!(path, out_dir.join("BTCUSDT-1h").join("buy_and_hold.json"));
        let written: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(written["symbol"], "BTCUSDT-1h");
        assert_eq!(written["config"]["features_hash"], "f9c02031");
        assert_eq!(
            written["config"]["first_execution_time"],
            "2024-01-08T00:00:00Z"
        );
        assert_eq!(written["metrics"]["n_trades"], 1);
    }

    #[test]
    fn an_equity_curve_has_one_row_per_executed_bar() {
        let out_dir = scratch_dir("csv");

        let path = write_equity_curve(&run(), &out_dir).unwrap();

        assert_eq!(
            path,
            out_dir.join("BTCUSDT-1h").join("buy_and_hold_equity.csv")
        );
        let lines: Vec<String> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(lines[0], "timestamp,position,bar_return,equity");
        assert_eq!(lines[1], "2024-01-08T00:00:00Z,1,-0.0015,9985");
        assert_eq!(lines.len(), 3, "header plus one row per executed bar");
    }

    #[test]
    fn writing_twice_produces_identical_bytes() {
        let out_dir = scratch_dir("deterministic");

        let json = std::fs::read(write_report(&report(), &out_dir).unwrap()).unwrap();
        let csv = std::fs::read(write_equity_curve(&run(), &out_dir).unwrap()).unwrap();
        let json_again = std::fs::read(write_report(&report(), &out_dir).unwrap()).unwrap();
        let csv_again = std::fs::read(write_equity_curve(&run(), &out_dir).unwrap()).unwrap();

        assert_eq!(json, json_again);
        assert_eq!(csv, csv_again);
    }

    #[test]
    fn an_unnamed_symbol_is_rejected_instead_of_writing_to_the_output_root() {
        let out_dir = scratch_dir("unnamed");
        let mut report = report();
        report.symbol = String::new();

        assert!(write_report(&report, &out_dir).is_err());
    }
}
