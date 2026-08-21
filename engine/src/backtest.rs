use crate::market::MarketData;
use crate::strategy::{Signal, Strategy};
use anyhow::Result;

#[derive(Debug, Clone)]
pub struct CostModel {
    pub commission_bps: f64,
    pub slippage_bps: f64,
}

impl CostModel {
    pub fn per_side(&self) -> f64 {
        (self.commission_bps + self.slippage_bps) / 10_000.0
    }
}

#[derive(Debug, Clone)]
pub struct BacktestConfig {
    pub initial_equity: f64,
    pub costs: CostModel,
    pub first_execution_index: usize,
}

#[derive(Debug, Clone)]
pub struct Trade {
    pub entry_index: usize,
    pub exit_index: usize,
    pub entry_price: f64,
    pub exit_price: f64,
    pub gross_return: f64,
    pub net_return: f64,
    pub bars_held: usize,
    pub closed: bool,
}

#[derive(Debug)]
pub struct BacktestRun {
    pub strategy: String,
    pub symbol: String,
    pub initial_equity: f64,
    pub timestamps: Vec<i64>,
    pub positions: Vec<f64>,
    pub bar_returns: Vec<f64>,
    pub equity: Vec<f64>,
    pub trades: Vec<Trade>,
}

pub fn run(
    strategy: &dyn Strategy,
    market: &MarketData,
    config: &BacktestConfig,
) -> Result<BacktestRun> {
    validate_market_and_config(market, config)?;
    let signals = strategy.signals(market)?;
    validate_signals(strategy, market, &signals, config)?;

    let first_bar = config.first_execution_index;
    let last_bar = market.len() - 2;
    let n_executed = last_bar - first_bar + 1;
    let per_side = config.costs.per_side();
    let open = market.open();

    let mut timestamps = Vec::with_capacity(n_executed);
    let mut positions = Vec::with_capacity(n_executed);
    let mut bar_returns = Vec::with_capacity(n_executed);
    let mut equity = Vec::with_capacity(n_executed);
    let mut previous_position: f64 = 0.0;
    let mut previous_equity = config.initial_equity;

    for bar in first_bar..=last_bar {
        let position = match signals[bar - 1] {
            Signal::Enter => 1.0,
            Signal::Exit => 0.0,
            Signal::Hold => previous_position,
        };
        let cost = (position - previous_position).abs() * per_side;
        let market_return = open[bar + 1] / open[bar] - 1.0;
        let current_equity = previous_equity * (1.0 - cost) * (1.0 + position * market_return);

        timestamps.push(market.timestamps()[bar]);
        positions.push(position);
        bar_returns.push(current_equity / previous_equity - 1.0);
        equity.push(current_equity);

        previous_position = position;
        previous_equity = current_equity;
    }

    let trades = extract_trades(market, first_bar, &positions, &bar_returns);

    Ok(BacktestRun {
        strategy: strategy.name().to_string(),
        symbol: market.symbol().to_string(),
        initial_equity: config.initial_equity,
        timestamps,
        positions,
        bar_returns,
        equity,
        trades,
    })
}

fn validate_market_and_config(market: &MarketData, config: &BacktestConfig) -> Result<()> {
    let n_bars = market.len();
    if n_bars < 2 {
        anyhow::bail!("Backtest needs at least two bars to price a return, got {n_bars}");
    }
    if config.first_execution_index == 0 {
        anyhow::bail!(
            "First execution index must be at least 1, because the position on a bar comes from the signal on the previous bar"
        );
    }
    if config.first_execution_index > n_bars - 2 {
        anyhow::bail!(
            "First execution index {} leaves no executable bar in a market of {n_bars} bars",
            config.first_execution_index
        );
    }
    if !config.initial_equity.is_finite() || config.initial_equity <= 0.0 {
        anyhow::bail!(
            "Initial equity must be positive and finite, got {}",
            config.initial_equity
        );
    }
    if !config.costs.commission_bps.is_finite() || config.costs.commission_bps < 0.0 {
        anyhow::bail!(
            "Commission must be a non-negative number of basis points, got {}",
            config.costs.commission_bps
        );
    }
    if !config.costs.slippage_bps.is_finite() || config.costs.slippage_bps < 0.0 {
        anyhow::bail!(
            "Slippage must be a non-negative number of basis points, got {}",
            config.costs.slippage_bps
        );
    }
    if config.costs.per_side() >= 1.0 {
        anyhow::bail!(
            "Per-side cost must stay below the whole notional, got {}",
            config.costs.per_side()
        );
    }
    let traded = &market.open()[config.first_execution_index..];
    if let Some(offset) = traded.iter().position(|price| *price <= 0.0) {
        let bar = config.first_execution_index + offset;
        anyhow::bail!(
            "Open prices must be positive, but bar {bar} is {}",
            market.open()[bar]
        );
    }
    Ok(())
}

fn validate_signals(
    strategy: &dyn Strategy,
    market: &MarketData,
    signals: &[Signal],
    config: &BacktestConfig,
) -> Result<()> {
    let name = strategy.name();
    if signals.len() != market.len() {
        anyhow::bail!(
            "Strategy {name} returned {} signals for {} bars",
            signals.len(),
            market.len()
        );
    }
    let warmup_bars = strategy.warmup_bars();
    if config.first_execution_index <= warmup_bars {
        anyhow::bail!(
            "Strategy {name} needs {warmup_bars} warm-up bars, but execution starts at bar {}",
            config.first_execution_index
        );
    }
    if let Some(bar) = signals[..warmup_bars]
        .iter()
        .position(|signal| *signal != Signal::Hold)
    {
        anyhow::bail!(
            "Strategy {name} must hold through its {warmup_bars} warm-up bars, but bar {bar} is {:?}",
            signals[bar]
        );
    }
    Ok(())
}

fn extract_trades(
    market: &MarketData,
    first_execution_index: usize,
    positions: &[f64],
    bar_returns: &[f64],
) -> Vec<Trade> {
    let mut trades = Vec::new();
    let mut open_entry: Option<usize> = None;

    for (bar, position) in positions.iter().enumerate() {
        match (open_entry, *position > 0.0) {
            (None, true) => open_entry = Some(bar),
            (Some(entry_index), false) => {
                trades.push(build_trade(
                    market,
                    first_execution_index,
                    bar_returns,
                    entry_index,
                    bar - 1,
                    true,
                ));
                open_entry = None;
            }
            _ => {}
        }
    }
    if let Some(entry_index) = open_entry {
        trades.push(build_trade(
            market,
            first_execution_index,
            bar_returns,
            entry_index,
            positions.len() - 1,
            false,
        ));
    }
    trades
}

fn build_trade(
    market: &MarketData,
    first_execution_index: usize,
    bar_returns: &[f64],
    entry_index: usize,
    exit_index: usize,
    closed: bool,
) -> Trade {
    let entry_price = market.open()[first_execution_index + entry_index];
    let exit_price = market.open()[first_execution_index + exit_index + 1];
    let last_costed_bar = if closed { exit_index + 1 } else { exit_index };
    let net_return = bar_returns[entry_index..=last_costed_bar]
        .iter()
        .map(|bar_return| 1.0 + bar_return)
        .product::<f64>()
        - 1.0;

    Trade {
        entry_index,
        exit_index,
        entry_price,
        exit_price,
        gross_return: exit_price / entry_price - 1.0,
        net_return,
        bars_held: exit_index - entry_index + 1,
        closed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1e-12;
    const PER_SIDE: f64 = 0.0015;
    const INITIAL_EQUITY: f64 = 1000.0;

    struct Scripted {
        signals: Vec<Signal>,
        warmup_bars: usize,
    }

    impl Scripted {
        fn new(signals: Vec<Signal>) -> Self {
            Self {
                signals,
                warmup_bars: 0,
            }
        }
    }

    impl Strategy for Scripted {
        fn name(&self) -> &str {
            "scripted"
        }

        fn warmup_bars(&self) -> usize {
            self.warmup_bars
        }

        fn signals(&self, _market: &MarketData) -> Result<Vec<Signal>> {
            Ok(self.signals.clone())
        }
    }

    fn assert_close(actual: f64, expected: f64, label: &str) {
        assert!(
            (actual - expected).abs() < TOLERANCE,
            "{label}: expected {expected}, got {actual}"
        );
    }

    fn market(open: Vec<f64>) -> MarketData {
        let n_bars = open.len();
        MarketData::from_columns("BTCUSDT-1h", open.clone(), open, vec![50.0; n_bars])
    }

    fn config(first_execution_index: usize) -> BacktestConfig {
        BacktestConfig {
            initial_equity: INITIAL_EQUITY,
            costs: CostModel {
                commission_bps: 10.0,
                slippage_bps: 5.0,
            },
            first_execution_index,
        }
    }

    fn final_equity(run: &BacktestRun) -> f64 {
        run.equity[run.equity.len() - 1]
    }

    #[test]
    fn per_side_cost_is_commission_plus_slippage() {
        let costs = CostModel {
            commission_bps: 10.0,
            slippage_bps: 5.0,
        };

        assert_close(costs.per_side(), 0.0015, "per_side");
    }

    #[test]
    fn a_signal_is_executed_on_the_next_bar_not_the_current_one() {
        let market = market(vec![100.0, 100.0, 100.0, 100.0]);
        let strategy = Scripted::new(vec![
            Signal::Hold,
            Signal::Enter,
            Signal::Hold,
            Signal::Hold,
        ]);

        let run = run(&strategy, &market, &config(1)).unwrap();

        assert_eq!(run.positions, vec![0.0, 1.0]);
    }

    #[test]
    fn a_move_before_the_entry_bar_is_not_captured_but_the_next_one_is() {
        let strategy = Scripted::new(vec![Signal::Enter; 4]);
        let before = market(vec![100.0, 1000.0, 1000.0, 1000.0]);
        let after = market(vec![100.0, 100.0, 1000.0, 1000.0]);

        let missed = run(&strategy, &before, &config(1)).unwrap();
        let caught = run(&strategy, &after, &config(1)).unwrap();

        assert_close(
            final_equity(&missed),
            INITIAL_EQUITY * (1.0 - PER_SIDE),
            "equity after a move that happened before the entry",
        );
        assert_close(
            final_equity(&caught),
            INITIAL_EQUITY * (1.0 - PER_SIDE) * 10.0,
            "equity after a move that happened during the position",
        );
    }

    #[test]
    fn a_round_trip_on_flat_prices_costs_exactly_two_sides() {
        let market = market(vec![100.0; 5]);
        let strategy = Scripted::new(vec![
            Signal::Enter,
            Signal::Hold,
            Signal::Exit,
            Signal::Hold,
            Signal::Hold,
        ]);

        let run = run(&strategy, &market, &config(1)).unwrap();

        assert_eq!(run.positions, vec![1.0, 1.0, 0.0]);
        assert_close(
            final_equity(&run),
            INITIAL_EQUITY * (1.0 - PER_SIDE) * (1.0 - PER_SIDE),
            "equity",
        );
        assert_eq!(run.trades.len(), 1);
        let trade = &run.trades[0];
        assert!(trade.closed);
        assert_eq!((trade.entry_index, trade.exit_index), (0, 1));
        assert_eq!(trade.bars_held, 2);
        assert_close(trade.gross_return, 0.0, "gross_return");
        assert_close(
            trade.net_return,
            (1.0 - PER_SIDE) * (1.0 - PER_SIDE) - 1.0,
            "net_return",
        );
    }

    #[test]
    fn a_position_that_does_not_change_is_charged_nothing() {
        let market = market(vec![100.0; 6]);
        let strategy = Scripted::new(vec![Signal::Enter; 6]);

        let run = run(&strategy, &market, &config(1)).unwrap();

        assert_close(run.bar_returns[0], -PER_SIDE, "entry bar return");
        for (bar, bar_return) in run.bar_returns.iter().enumerate().skip(1) {
            assert_close(*bar_return, 0.0, &format!("bar {bar} return"));
        }
    }

    #[test]
    fn holding_forever_never_enters_the_market() {
        let market = market(vec![100.0, 200.0, 400.0, 800.0]);
        let strategy = Scripted::new(vec![Signal::Hold; 4]);

        let run = run(&strategy, &market, &config(1)).unwrap();

        assert_eq!(run.positions, vec![0.0, 0.0]);
        assert_eq!(run.equity, vec![INITIAL_EQUITY, INITIAL_EQUITY]);
        assert!(run.trades.is_empty());
    }

    #[test]
    fn holding_before_the_first_entry_stays_flat() {
        let market = market(vec![100.0; 6]);
        let strategy = Scripted::new(vec![
            Signal::Hold,
            Signal::Hold,
            Signal::Enter,
            Signal::Hold,
            Signal::Hold,
            Signal::Hold,
        ]);

        let run = run(&strategy, &market, &config(1)).unwrap();

        assert_eq!(run.positions, vec![0.0, 0.0, 1.0, 1.0]);
        assert_close(run.equity[0], INITIAL_EQUITY, "equity before entering");
    }

    #[test]
    fn a_position_open_at_the_end_pays_no_exit_cost() {
        let market = market(vec![100.0, 200.0, 400.0, 800.0]);
        let strategy = Scripted::new(vec![Signal::Enter; 4]);

        let run = run(&strategy, &market, &config(1)).unwrap();

        assert_close(
            final_equity(&run),
            INITIAL_EQUITY * (1.0 - PER_SIDE) * 4.0,
            "equity",
        );
        assert_eq!(run.trades.len(), 1);
        let trade = &run.trades[0];
        assert!(!trade.closed);
        assert_eq!(trade.bars_held, 2);
        assert_close(trade.entry_price, 200.0, "entry_price");
        assert_close(trade.exit_price, 800.0, "exit_price");
        assert_close(trade.gross_return, 3.0, "gross_return");
        assert_close(trade.net_return, 4.0 * (1.0 - PER_SIDE) - 1.0, "net_return");
        assert!(
            trade.net_return > 4.0 * (1.0 - PER_SIDE) * (1.0 - PER_SIDE) - 1.0,
            "an open position must not be charged for an exit that did not happen"
        );
    }

    #[test]
    fn re_entering_produces_two_separate_trades() {
        let market = market(vec![100.0; 8]);
        let strategy = Scripted::new(vec![
            Signal::Enter,
            Signal::Hold,
            Signal::Exit,
            Signal::Hold,
            Signal::Enter,
            Signal::Hold,
            Signal::Exit,
            Signal::Hold,
        ]);

        let run = run(&strategy, &market, &config(1)).unwrap();

        assert_eq!(run.positions, vec![1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
        assert_eq!(run.trades.len(), 2);
        assert_eq!(
            (run.trades[0].entry_index, run.trades[0].exit_index),
            (0, 1)
        );
        assert!(run.trades[0].closed);
        assert_eq!(
            (run.trades[1].entry_index, run.trades[1].exit_index),
            (4, 5)
        );
        assert!(!run.trades[1].closed);
    }

    #[test]
    fn the_run_is_labelled_by_the_strategy_that_produced_it() {
        let market = market(vec![100.0; 5]);
        let strategy = Scripted::new(vec![Signal::Hold; 5]);

        let run = run(&strategy, &market, &config(2)).unwrap();

        assert_eq!(run.strategy, strategy.name());
        assert_eq!(run.symbol, "BTCUSDT-1h");
        assert_eq!(run.initial_equity, INITIAL_EQUITY);
        assert_eq!(run.timestamps, market.timestamps()[2..=3].to_vec());
        assert_eq!(run.timestamps.len(), run.equity.len());
    }

    #[test]
    fn a_strategy_is_never_scored_on_its_warm_up_bars() {
        let market = market(vec![100.0; 6]);
        let mut strategy = Scripted::new(vec![Signal::Hold; 6]);
        strategy.warmup_bars = 2;

        assert!(
            run(&strategy, &market, &config(2)).is_err(),
            "execution must start after the warm-up, not on its last bar"
        );
        assert!(run(&strategy, &market, &config(3)).is_ok());
    }

    struct Scenario {
        strategy: Scripted,
        market: MarketData,
        config: BacktestConfig,
    }

    type ScenarioCorruptor = fn(&mut Scenario);

    fn scenario() -> Scenario {
        Scenario {
            strategy: Scripted::new(vec![Signal::Hold; 4]),
            market: market(vec![100.0, 100.0, 100.0, 100.0]),
            config: config(1),
        }
    }

    fn drop_a_signal(scenario: &mut Scenario) {
        scenario.strategy.signals.pop();
    }

    fn declare_a_warm_up_longer_than_the_window(scenario: &mut Scenario) {
        scenario.strategy.warmup_bars = 2;
    }

    fn trade_during_the_declared_warm_up(scenario: &mut Scenario) {
        scenario.strategy.warmup_bars = 1;
        scenario.strategy.signals[0] = Signal::Enter;
        scenario.config.first_execution_index = 2;
    }

    fn execute_from_the_first_bar(scenario: &mut Scenario) {
        scenario.config.first_execution_index = 0;
    }

    fn execute_past_the_last_priceable_bar(scenario: &mut Scenario) {
        scenario.config.first_execution_index = 3;
    }

    fn zero_initial_equity(scenario: &mut Scenario) {
        scenario.config.initial_equity = 0.0;
    }

    fn negative_commission(scenario: &mut Scenario) {
        scenario.config.costs.commission_bps = -1.0;
    }

    fn negative_slippage(scenario: &mut Scenario) {
        scenario.config.costs.slippage_bps = -1.0;
    }

    fn cost_above_the_whole_notional(scenario: &mut Scenario) {
        scenario.config.costs.commission_bps = 9_000.0;
        scenario.config.costs.slippage_bps = 2_000.0;
    }

    fn zero_open_price(scenario: &mut Scenario) {
        scenario.market = market(vec![100.0, 0.0, 100.0, 100.0]);
    }

    fn single_bar_market(scenario: &mut Scenario) {
        scenario.market = market(vec![100.0]);
        scenario.strategy = Scripted::new(vec![Signal::Hold]);
    }

    #[test]
    fn run_rejects_impossible_configurations() {
        let cases: [(&str, ScenarioCorruptor); 11] = [
            ("signal count below bar count", drop_a_signal),
            (
                "warm-up longer than the execution window",
                declare_a_warm_up_longer_than_the_window,
            ),
            (
                "signal other than hold inside the warm-up",
                trade_during_the_declared_warm_up,
            ),
            ("execution starts on bar zero", execute_from_the_first_bar),
            (
                "execution starts past the last priceable bar",
                execute_past_the_last_priceable_bar,
            ),
            ("zero initial equity", zero_initial_equity),
            ("negative commission", negative_commission),
            ("negative slippage", negative_slippage),
            (
                "cost above the whole notional",
                cost_above_the_whole_notional,
            ),
            ("zero open price", zero_open_price),
            ("market too short to price a return", single_bar_market),
        ];

        for (case_name, corrupt) in cases {
            let mut scenario = scenario();
            corrupt(&mut scenario);

            assert!(
                run(&scenario.strategy, &scenario.market, &scenario.config).is_err(),
                "case should fail: {case_name}"
            );
        }
    }
}
