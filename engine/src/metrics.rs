use crate::backtest::{BacktestRun, Trade};
use anyhow::Result;
use serde::Serialize;

pub const BARS_PER_YEAR: f64 = 8760.0;

#[derive(Debug, Serialize)]
pub struct Metrics {
    pub total_return: f64,
    pub cagr: f64,
    pub annualized_volatility: f64,
    pub sharpe: Option<f64>,
    pub sortino: Option<f64>,
    pub max_drawdown: f64,
    pub calmar: Option<f64>,
    pub win_rate: Option<f64>,
    pub profit_factor: Option<f64>,
    pub turnover: f64,
    pub n_trades: usize,
    pub avg_holding_bars: Option<f64>,
    pub exposure: f64,
    pub n_bars: usize,
    pub sharpe_in_market: Option<f64>,
}

pub fn compute(run: &BacktestRun) -> Result<Metrics> {
    validate(run)?;

    let n_bars = run.equity.len();
    let final_equity = run.equity[n_bars - 1];
    let growth = final_equity / run.initial_equity;
    let max_drawdown = max_drawdown(run.initial_equity, &run.equity);
    let cagr = growth.powf(BARS_PER_YEAR / n_bars as f64) - 1.0;

    Ok(Metrics {
        total_return: growth - 1.0,
        cagr,
        annualized_volatility: sample_std(&run.bar_returns) * BARS_PER_YEAR.sqrt(),
        sharpe: sharpe(&run.bar_returns),
        sortino: sortino(&run.bar_returns),
        max_drawdown,
        calmar: (max_drawdown != 0.0).then(|| cagr / max_drawdown.abs()),
        win_rate: win_rate(&run.trades),
        profit_factor: profit_factor(&run.trades),
        turnover: turnover(&run.positions),
        n_trades: run.trades.len(),
        avg_holding_bars: avg_holding_bars(&run.trades),
        exposure: in_market_bars(&run.positions) as f64 / n_bars as f64,
        n_bars,
        sharpe_in_market: sharpe(&in_market_returns(run)),
    })
}

fn validate(run: &BacktestRun) -> Result<()> {
    let n_bars = run.equity.len();
    if n_bars < 2 {
        anyhow::bail!("Metrics need at least two executed bars, got {n_bars}");
    }
    if run.positions.len() != n_bars
        || run.bar_returns.len() != n_bars
        || run.timestamps.len() != n_bars
    {
        anyhow::bail!(
            "Backtest run series must have equal lengths: equity {}, positions {}, bar returns {}, timestamps {}",
            n_bars,
            run.positions.len(),
            run.bar_returns.len(),
            run.timestamps.len()
        );
    }
    if !run.initial_equity.is_finite() || run.initial_equity <= 0.0 {
        anyhow::bail!(
            "Initial equity must be positive and finite, got {}",
            run.initial_equity
        );
    }
    if let Some(bar) = run
        .equity
        .iter()
        .position(|value| !value.is_finite() || *value <= 0.0)
    {
        anyhow::bail!(
            "Equity must stay positive and finite, but bar {bar} is {}",
            run.equity[bar]
        );
    }
    if let Some(bar) = run.bar_returns.iter().position(|value| !value.is_finite()) {
        anyhow::bail!(
            "Bar returns must be finite, but bar {bar} is {}",
            run.bar_returns[bar]
        );
    }

    if let Some(bar) = run
        .positions
        .iter()
        .position(|value| !value.is_finite() || *value < 0.0)
    {
        anyhow::bail!(
            "Positions must be non-negative and finite, but bar {bar} is {}",
            run.positions[bar]
        );
    }
    if let Some(index) = run
        .trades
        .iter()
        .position(|trade| !trade.net_return.is_finite())
    {
        anyhow::bail!("Trade net returns must be finite, but trade {index} is not");
    }
    Ok(())
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn sample_std(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let mean = mean(values);
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (values.len() - 1) as f64;
    variance.sqrt()
}

fn sharpe(returns: &[f64]) -> Option<f64> {
    if returns.len() < 2 {
        return None;
    }
    let std = sample_std(returns);
    (std != 0.0).then(|| mean(returns) / std * BARS_PER_YEAR.sqrt())
}

fn sortino(returns: &[f64]) -> Option<f64> {
    if returns.len() < 2 {
        return None;
    }
    let downside = (returns
        .iter()
        .map(|value| value.min(0.0).powi(2))
        .sum::<f64>()
        / returns.len() as f64)
        .sqrt();
    (downside != 0.0).then(|| mean(returns) / downside * BARS_PER_YEAR.sqrt())
}

fn max_drawdown(initial_equity: f64, equity: &[f64]) -> f64 {
    let mut peak = initial_equity;
    let mut worst = 0.0;
    for value in equity {
        peak = peak.max(*value);
        worst = f64::min(worst, value / peak - 1.0);
    }
    worst
}

fn turnover(positions: &[f64]) -> f64 {
    let mut previous = 0.0;
    let mut total = 0.0;
    for position in positions {
        total += (position - previous).abs();
        previous = *position;
    }
    total
}

fn in_market_bars(positions: &[f64]) -> usize {
    positions.iter().filter(|position| **position > 0.0).count()
}

fn in_market_returns(run: &BacktestRun) -> Vec<f64> {
    run.positions
        .iter()
        .zip(run.bar_returns.iter())
        .filter(|(position, _)| **position > 0.0)
        .map(|(_, bar_return)| *bar_return)
        .collect()
}

fn win_rate(trades: &[Trade]) -> Option<f64> {
    if trades.is_empty() {
        return None;
    }
    let wins = trades.iter().filter(|trade| trade.net_return > 0.0).count();
    Some(wins as f64 / trades.len() as f64)
}

fn profit_factor(trades: &[Trade]) -> Option<f64> {
    let profit: f64 = trades
        .iter()
        .map(|trade| trade.net_return)
        .filter(|value| *value > 0.0)
        .sum();
    let loss: f64 = trades
        .iter()
        .map(|trade| trade.net_return)
        .filter(|value| *value < 0.0)
        .sum::<f64>()
        .abs();
    (loss != 0.0).then_some(profit / loss)
}

fn avg_holding_bars(trades: &[Trade]) -> Option<f64> {
    if trades.is_empty() {
        return None;
    }
    let total: usize = trades.iter().map(|trade| trade.bars_held).sum();
    Some(total as f64 / trades.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1e-12;

    fn assert_close(actual: f64, expected: f64, label: &str) {
        assert!(
            (actual - expected).abs() < TOLERANCE,
            "{label}: expected {expected}, got {actual}"
        );
    }

    fn trade(net_return: f64, bars_held: usize) -> Trade {
        Trade {
            entry_index: 0,
            exit_index: bars_held,
            entry_price: 100.0,
            exit_price: 100.0 * (1.0 + net_return),
            gross_return: net_return,
            net_return,
            bars_held,
            closed: true,
        }
    }

    fn run_from_equity(initial_equity: f64, equity: Vec<f64>, positions: Vec<f64>) -> BacktestRun {
        let mut bar_returns = Vec::with_capacity(equity.len());
        let mut previous = initial_equity;
        for value in &equity {
            bar_returns.push(value / previous - 1.0);
            previous = *value;
        }
        BacktestRun {
            strategy: "test".to_string(),
            symbol: "BTCUSDT-1h".to_string(),
            initial_equity,
            timestamps: (0..equity.len() as i64).collect(),
            positions,
            bar_returns,
            equity,
            trades: Vec::new(),
        }
    }

    fn flat_run(equity: Vec<f64>) -> BacktestRun {
        let positions = vec![1.0; equity.len()];
        run_from_equity(100.0, equity, positions)
    }

    #[test]
    fn total_return_and_max_drawdown_on_a_hand_computed_path() {
        let metrics = compute(&flat_run(vec![100.0, 110.0, 99.0])).unwrap();

        assert_close(metrics.total_return, -0.01, "total_return");
        assert_close(metrics.max_drawdown, 99.0 / 110.0 - 1.0, "max_drawdown");
        assert_eq!(metrics.n_bars, 3);
    }

    #[test]
    fn max_drawdown_measures_from_the_initial_equity() {
        let metrics = compute(&flat_run(vec![90.0, 80.0, 95.0])).unwrap();

        assert_close(metrics.max_drawdown, -0.2, "max_drawdown");
    }

    #[test]
    fn cagr_of_a_doubling_over_exactly_one_year_is_one() {
        let mut equity = vec![100.0; 8760];
        equity[8759] = 200.0;
        let metrics = compute(&flat_run(equity)).unwrap();

        assert_close(metrics.cagr, 1.0, "cagr");
    }

    #[test]
    fn constant_returns_give_no_sharpe_instead_of_infinity() {
        let metrics = compute(&flat_run(vec![200.0, 400.0, 800.0])).unwrap();

        assert_eq!(metrics.sharpe, None);
        assert_eq!(metrics.annualized_volatility, 0.0);
    }

    #[test]
    fn a_path_without_losses_has_no_sortino() {
        let metrics = compute(&flat_run(vec![110.0, 130.0, 131.0])).unwrap();

        assert_eq!(metrics.sortino, None);
        assert!(metrics.sharpe.is_some());
    }

    #[test]
    fn a_flat_path_has_no_drawdown_and_no_calmar() {
        let metrics = compute(&flat_run(vec![100.0, 100.0, 100.0])).unwrap();

        assert_eq!(metrics.max_drawdown, 0.0);
        assert_eq!(metrics.calmar, None);
        assert_close(metrics.total_return, 0.0, "total_return");
    }

    #[test]
    fn calmar_is_cagr_over_the_drawdown_depth() {
        let metrics = compute(&flat_run(vec![100.0, 110.0, 99.0])).unwrap();

        assert_close(
            metrics.calmar.unwrap(),
            metrics.cagr / metrics.max_drawdown.abs(),
            "calmar",
        );
    }

    #[test]
    fn a_run_without_trades_reports_none_instead_of_zero() {
        let metrics = compute(&flat_run(vec![100.0, 100.0])).unwrap();

        assert_eq!(metrics.n_trades, 0);
        assert_eq!(metrics.win_rate, None);
        assert_eq!(metrics.profit_factor, None);
        assert_eq!(metrics.avg_holding_bars, None);
    }

    #[test]
    fn trade_statistics_are_computed_over_closed_and_open_trades_alike() {
        let mut run = flat_run(vec![100.0, 100.0]);
        run.trades = vec![trade(0.10, 4), trade(-0.05, 2), trade(0.20, 6)];

        let metrics = compute(&run).unwrap();

        assert_eq!(metrics.n_trades, 3);
        assert_close(metrics.win_rate.unwrap(), 2.0 / 3.0, "win_rate");
        assert_close(metrics.profit_factor.unwrap(), 0.30 / 0.05, "profit_factor");
        assert_close(metrics.avg_holding_bars.unwrap(), 4.0, "avg_holding_bars");
    }

    #[test]
    fn profit_factor_is_none_when_nothing_lost() {
        let mut run = flat_run(vec![100.0, 100.0]);
        run.trades = vec![trade(0.10, 1), trade(0.20, 1)];

        let metrics = compute(&run).unwrap();

        assert_eq!(metrics.profit_factor, None);
        assert_close(metrics.win_rate.unwrap(), 1.0, "win_rate");
    }

    #[test]
    fn exposure_and_turnover_count_bars_and_sides() {
        let run = run_from_equity(
            100.0,
            vec![100.0, 100.0, 100.0, 100.0],
            vec![0.0, 1.0, 1.0, 0.0],
        );

        let metrics = compute(&run).unwrap();

        assert_close(metrics.exposure, 0.5, "exposure");
        assert_close(metrics.turnover, 2.0, "turnover");
    }

    #[test]
    fn buy_and_hold_turns_over_exactly_once() {
        let metrics = compute(&flat_run(vec![100.0, 110.0, 120.0])).unwrap();

        assert_close(metrics.turnover, 1.0, "turnover");
        assert_close(metrics.exposure, 1.0, "exposure");
    }

    #[test]
    fn sharpe_in_market_ignores_flat_bars() {
        let run = run_from_equity(100.0, vec![200.0, 200.0, 400.0], vec![1.0, 0.0, 1.0]);

        let metrics = compute(&run).unwrap();

        assert!(metrics.sharpe.is_some(), "the flat bar creates variance");
        assert_eq!(metrics.sharpe_in_market, None, "both traded bars double");
        assert_close(metrics.exposure, 2.0 / 3.0, "exposure");
    }

    #[test]
    fn sharpe_in_market_differs_from_sharpe_when_flat_bars_dilute() {
        let run = run_from_equity(100.0, vec![200.0, 200.0, 100.0], vec![1.0, 0.0, 1.0]);

        let metrics = compute(&run).unwrap();

        assert!(metrics.sharpe.is_some());
        assert!(metrics.sharpe_in_market.is_some());
        assert!(
            metrics.sharpe.unwrap() != metrics.sharpe_in_market.unwrap(),
            "flat bars must not be averaged into the in-market Sharpe"
        );
    }

    type RunCorruptor = fn(&mut BacktestRun);

    fn shorten_positions(run: &mut BacktestRun) {
        run.positions.pop();
    }

    fn shorten_bar_returns(run: &mut BacktestRun) {
        run.bar_returns.pop();
    }

    fn shorten_timestamps(run: &mut BacktestRun) {
        run.timestamps.pop();
    }

    fn zero_initial_equity(run: &mut BacktestRun) {
        run.initial_equity = 0.0;
    }

    fn wipe_out_equity(run: &mut BacktestRun) {
        run.equity[1] = 0.0;
    }

    fn insert_nan_equity(run: &mut BacktestRun) {
        run.equity[1] = f64::NAN;
    }

    fn insert_nan_bar_return(run: &mut BacktestRun) {
        run.bar_returns[1] = f64::NAN;
    }

    fn insert_short_position(run: &mut BacktestRun) {
        run.positions[1] = -1.0;
    }

    fn drop_to_a_single_bar(run: &mut BacktestRun) {
        run.equity.truncate(1);
        run.positions.truncate(1);
        run.bar_returns.truncate(1);
        run.timestamps.truncate(1);
    }

    #[test]
    fn compute_rejects_inconsistent_runs() {
        let cases: [(&str, RunCorruptor); 9] = [
            ("positions shorter than equity", shorten_positions),
            ("bar returns shorter than equity", shorten_bar_returns),
            ("timestamps shorter than equity", shorten_timestamps),
            ("zero initial equity", zero_initial_equity),
            ("equity wiped out", wipe_out_equity),
            ("non-finite equity", insert_nan_equity),
            ("non-finite bar return", insert_nan_bar_return),
            ("short position in a long-only run", insert_short_position),
            ("single executed bar", drop_to_a_single_bar),
        ];

        for (case_name, corrupt) in cases {
            let mut run = flat_run(vec![100.0, 110.0, 120.0]);
            corrupt(&mut run);

            assert!(compute(&run).is_err(), "case should fail: {case_name}");
        }
    }
}
