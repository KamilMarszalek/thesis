use crate::backtest::{self, BacktestConfig};
use crate::lstm_strategy::{BandedProbabilities, LstmStrategy};
use crate::market::MarketData;
use crate::metrics::{self, Metrics};
use crate::strategy::Strategy;
use anyhow::Result;
use serde::Serialize;
use std::path::{Path, PathBuf};

/// The threshold pairs to score. Kept as a type so the "exit must not exceed entry" rule is
/// enforced once, at the edge, instead of at every use.
#[derive(Debug, Clone)]
pub struct Grid {
    p_lo: Vec<f64>,
    p_hi: Vec<f64>,
}

impl Grid {
    pub fn new(p_lo: Vec<f64>, p_hi: Vec<f64>) -> Result<Self> {
        for (name, values) in [("exit", &p_lo), ("entry", &p_hi)] {
            if values.is_empty() {
                anyhow::bail!("The {name} grid is empty");
            }
            if let Some(value) = values
                .iter()
                .find(|value| !value.is_finite() || **value <= 0.0 || **value >= 1.0)
            {
                anyhow::bail!("Every {name} threshold must lie inside (0, 1), got {value}");
            }
        }
        Ok(Self { p_lo, p_hi })
    }

    /// Every admissible pair, in a deterministic order so two runs produce identical files.
    pub fn pairs(&self) -> Vec<(f64, f64)> {
        let mut pairs = Vec::new();
        for p_lo in &self.p_lo {
            for p_hi in &self.p_hi {
                if p_lo <= p_hi {
                    pairs.push((*p_lo, *p_hi));
                }
            }
        }
        pairs
    }
}

/// A configuration that trades three times can post any Sharpe at all. Below these floors a
/// result is recorded but marked unrepresentative, never silently dropped.
#[derive(Debug, Clone, Serialize)]
pub struct AdmissibilityRule {
    pub min_trades: usize,
    pub min_exposure: f64,
}

impl AdmissibilityRule {
    pub fn admits(&self, metrics: &Metrics) -> bool {
        metrics.n_trades >= self.min_trades && metrics.exposure >= self.min_exposure
    }
}

#[derive(Debug, Serialize)]
pub struct SweepConfig {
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
    pub admissibility: AdmissibilityRule,
}

#[derive(Debug, Serialize)]
pub struct StrategyMetrics {
    pub strategy: String,
    pub metrics: Metrics,
}

#[derive(Debug, Serialize)]
pub struct GridPoint {
    pub p_lo: f64,
    pub p_hi: f64,
    pub metrics: Metrics,
    pub admissible: bool,
}

#[derive(Debug, Serialize)]
pub struct SweepReport {
    pub symbol: String,
    pub config: SweepConfig,
    pub baselines: Vec<StrategyMetrics>,
    pub grid: Vec<GridPoint>,
    pub n_time_gaps: usize,
}

/// The window boundaries exactly as the caller wrote them, so the report records the request
/// rather than the first bar that happened to satisfy it.
#[derive(Debug, Clone)]
pub struct Window {
    pub start: String,
    pub end: Option<String>,
}

/// Score every threshold pair over one window, reusing a single forward pass.
///
/// The baselines do not depend on the thresholds, so they are scored once. They are still
/// passed in rather than constructed here, because `first_execution_index` in `config` is the
/// maximum warm-up across the same list - building a different list here would silently score
/// the grid over a different window than the baselines.
pub fn run(
    strategy: &LstmStrategy,
    baselines: &[&dyn Strategy],
    market: &MarketData,
    grid: &Grid,
    config: &BacktestConfig,
    rule: &AdmissibilityRule,
    window: &Window,
) -> Result<SweepReport> {
    let probabilities = strategy.probabilities(market)?;
    let warmup_bars = strategy.warmup_bars();

    let mut points = Vec::new();
    for (p_lo, p_hi) in grid.pairs() {
        let banded = BandedProbabilities::new(probabilities.clone(), warmup_bars, p_lo, p_hi)?;
        let run = backtest::run(&banded, market, config)?;
        let metrics = metrics::compute(&run)?;
        points.push(GridPoint {
            p_lo,
            p_hi,
            admissible: rule.admits(&metrics),
            metrics,
        });
    }

    let mut baseline_metrics = Vec::with_capacity(baselines.len());
    for baseline in baselines {
        let run = backtest::run(*baseline, market, config)?;
        baseline_metrics.push(StrategyMetrics {
            strategy: run.strategy.clone(),
            metrics: metrics::compute(&run)?,
        });
    }

    Ok(SweepReport {
        symbol: market.symbol().to_string(),
        config: build_config(strategy, market, config, rule, window)?,
        baselines: baseline_metrics,
        grid: points,
        n_time_gaps: market.n_time_gaps(),
    })
}

pub fn write_sweep(report: &SweepReport, out_dir: &Path) -> Result<PathBuf> {
    if report.symbol.is_empty() {
        anyhow::bail!("Cannot write a sweep for an unnamed symbol");
    }
    let dir = out_dir.join(&report.symbol);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("sweep.json");
    std::fs::write(&path, serde_json::to_string_pretty(report)? + "\n")?;
    Ok(path)
}

fn build_config(
    strategy: &LstmStrategy,
    market: &MarketData,
    config: &BacktestConfig,
    rule: &AdmissibilityRule,
    window: &Window,
) -> Result<SweepConfig> {
    let last_bar = market.len() - 2;
    Ok(SweepConfig {
        commission_bps: config.costs.commission_bps,
        slippage_bps: config.costs.slippage_bps,
        initial_equity: config.initial_equity,
        seq_length: strategy.seq_length(),
        features_hash: strategy.features_hash().to_string(),
        test_start: window.start.clone(),
        test_end: window.end.clone(),
        first_execution_index: config.first_execution_index,
        first_execution_time: crate::report::format_timestamp(
            market.timestamps()[config.first_execution_index],
        )?,
        last_execution_time: crate::report::format_timestamp(market.timestamps()[last_bar])?,
        admissibility: rule.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule() -> AdmissibilityRule {
        AdmissibilityRule {
            min_trades: 10,
            min_exposure: 0.05,
        }
    }

    fn metrics_with(n_trades: usize, exposure: f64) -> Metrics {
        Metrics {
            total_return: 0.0,
            cagr: 0.0,
            annualized_volatility: 0.0,
            sharpe: None,
            sortino: None,
            max_drawdown: 0.0,
            calmar: None,
            win_rate: None,
            profit_factor: None,
            turnover: 0.0,
            n_trades,
            avg_holding_bars: None,
            exposure,
            n_bars: 100,
            sharpe_in_market: None,
        }
    }

    #[test]
    fn the_grid_keeps_only_pairs_where_the_exit_is_not_above_the_entry() {
        let grid = Grid::new(vec![0.40, 0.50], vec![0.45, 0.55]).unwrap();

        assert_eq!(grid.pairs(), vec![(0.40, 0.45), (0.40, 0.55), (0.50, 0.55)]);
    }

    #[test]
    fn the_grid_order_is_deterministic() {
        let grid = Grid::new(vec![0.40, 0.45], vec![0.50, 0.55]).unwrap();

        assert_eq!(grid.pairs(), grid.pairs());
    }

    #[test]
    fn a_degenerate_pair_where_both_thresholds_match_is_kept() {
        let grid = Grid::new(vec![0.50], vec![0.50]).unwrap();

        assert_eq!(grid.pairs(), vec![(0.50, 0.50)]);
    }

    #[test]
    fn grid_rejects_impossible_thresholds() {
        let cases: [(&str, Vec<f64>, Vec<f64>); 5] = [
            ("empty exit grid", vec![], vec![0.55]),
            ("empty entry grid", vec![0.45], vec![]),
            ("exit at zero", vec![0.0], vec![0.55]),
            ("entry at one", vec![0.45], vec![1.0]),
            ("non-finite entry", vec![0.45], vec![f64::NAN]),
        ];

        for (case_name, p_lo, p_hi) in cases {
            assert!(
                Grid::new(p_lo, p_hi).is_err(),
                "case should fail: {case_name}"
            );
        }
    }

    #[test]
    fn admissibility_floors_are_inclusive() {
        assert!(rule().admits(&metrics_with(10, 0.05)));
        assert!(!rule().admits(&metrics_with(9, 0.05)));
        assert!(!rule().admits(&metrics_with(10, 0.049)));
    }

    #[test]
    fn a_lucky_pair_of_trades_is_marked_unrepresentative() {
        assert!(!rule().admits(&metrics_with(2, 0.010)));
    }
}
