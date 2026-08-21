use crate::market::MarketData;
use crate::strategy::{Signal, Strategy};
use anyhow::Result;

pub struct BuyHold;

impl Strategy for BuyHold {
    fn name(&self) -> &str {
        "buy_and_hold"
    }

    fn warmup_bars(&self) -> usize {
        0
    }

    fn signals(&self, market: &MarketData) -> Result<Vec<Signal>> {
        Ok(vec![Signal::Enter; market.len()])
    }
}

pub struct SmaCrossover {
    fast: usize,
    slow: usize,
    name: String,
}

impl SmaCrossover {
    pub fn new(fast: usize, slow: usize) -> Result<Self> {
        if fast == 0 {
            anyhow::bail!("Fast window must span at least one bar");
        }
        if fast >= slow {
            anyhow::bail!("Fast window must be shorter than the slow window: {fast} vs {slow}");
        }
        Ok(Self {
            fast,
            slow,
            name: format!("sma_crossover_{fast}_{slow}"),
        })
    }
}

impl Strategy for SmaCrossover {
    fn name(&self) -> &str {
        &self.name
    }

    fn warmup_bars(&self) -> usize {
        self.slow - 1
    }

    fn signals(&self, market: &MarketData) -> Result<Vec<Signal>> {
        let fast = rolling_mean(market.close(), self.fast);
        let slow = rolling_mean(market.close(), self.slow);
        Ok(fast
            .iter()
            .zip(slow.iter())
            .map(|averages| match averages {
                (Some(fast), Some(slow)) if fast > slow => Signal::Enter,
                (Some(_), Some(_)) => Signal::Exit,
                _ => Signal::Hold,
            })
            .collect())
    }
}

pub struct RsiThreshold {
    oversold: f64,
    overbought: f64,
    name: String,
}

impl RsiThreshold {
    pub fn new(oversold: f64, overbought: f64) -> Result<Self> {
        if !oversold.is_finite() || !overbought.is_finite() {
            anyhow::bail!("RSI thresholds must be finite, got {oversold} and {overbought}");
        }
        if oversold <= 0.0 || overbought >= 100.0 {
            anyhow::bail!(
                "RSI thresholds must lie inside (0, 100), got {oversold} and {overbought}"
            );
        }
        if oversold >= overbought {
            anyhow::bail!(
                "Oversold threshold must sit below the overbought one: {oversold} vs {overbought}"
            );
        }
        Ok(Self {
            oversold,
            overbought,
            name: format!("rsi_{oversold}_{overbought}"),
        })
    }
}

impl Strategy for RsiThreshold {
    fn name(&self) -> &str {
        &self.name
    }

    fn warmup_bars(&self) -> usize {
        1
    }

    fn signals(&self, market: &MarketData) -> Result<Vec<Signal>> {
        let rsi = market.rsi();
        Ok((0..rsi.len())
            .map(|bar| {
                if bar == 0 {
                    Signal::Hold
                } else if rsi[bar - 1] < self.oversold && rsi[bar] >= self.oversold {
                    Signal::Enter
                } else if rsi[bar] > self.overbought {
                    Signal::Exit
                } else {
                    Signal::Hold
                }
            })
            .collect())
    }
}

fn rolling_mean(values: &[f64], window: usize) -> Vec<Option<f64>> {
    (0..values.len())
        .map(|bar| {
            (bar + 1 >= window)
                .then(|| values[bar + 1 - window..=bar].iter().sum::<f64>() / window as f64)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backtest::{BacktestConfig, CostModel};
    use crate::metrics;

    fn market_from_close(close: Vec<f64>) -> MarketData {
        let n_bars = close.len();
        MarketData::from_columns("BTCUSDT-1h", close.clone(), close, vec![50.0; n_bars])
    }

    fn market_from_rsi(rsi: Vec<f64>) -> MarketData {
        let close = vec![100.0; rsi.len()];
        MarketData::from_columns("BTCUSDT-1h", close.clone(), close, rsi)
    }

    #[test]
    fn buy_and_hold_signals_every_bar_so_it_survives_a_shared_warm_up() {
        let market = market_from_close(vec![100.0; 5]);

        let signals = BuyHold.signals(&market).unwrap();

        assert_eq!(signals, vec![Signal::Enter; 5]);
        assert_eq!(BuyHold.warmup_bars(), 0);
        assert_eq!(BuyHold.name(), "buy_and_hold");
    }

    #[test]
    fn sma_crossover_switches_side_on_the_bar_the_averages_cross() {
        // fast(2) vs slow(4): 10 10 10 10 20 20 5 5
        // bar 3: 10.0 vs 10.00 -> flat
        // bar 4: 15.0 vs 12.50 -> long
        // bar 5: 20.0 vs 15.00 -> long
        // bar 6: 12.5 vs 13.75 -> flat
        let market = market_from_close(vec![10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 5.0, 5.0]);
        let strategy = SmaCrossover::new(2, 4).unwrap();

        let signals = strategy.signals(&market).unwrap();

        assert_eq!(
            signals,
            vec![
                Signal::Hold,
                Signal::Hold,
                Signal::Hold,
                Signal::Exit,
                Signal::Enter,
                Signal::Enter,
                Signal::Exit,
                Signal::Exit,
            ]
        );
    }

    #[test]
    fn sma_crossover_holds_until_the_slow_window_is_full() {
        let market = market_from_close(vec![10.0; 10]);
        let strategy = SmaCrossover::new(24, 168).unwrap();

        let signals = strategy.signals(&market).unwrap();

        assert_eq!(strategy.warmup_bars(), 167);
        assert_eq!(strategy.name(), "sma_crossover_24_168");
        assert_eq!(signals, vec![Signal::Hold; 10]);
    }

    #[test]
    fn rsi_enters_on_the_crossing_bar_and_exits_above_the_overbought_level() {
        let market = market_from_rsi(vec![50.0, 25.0, 35.0, 50.0, 75.0, 60.0, 28.0, 31.0]);
        let strategy = RsiThreshold::new(30.0, 70.0).unwrap();

        let signals = strategy.signals(&market).unwrap();

        assert_eq!(
            signals,
            vec![
                Signal::Hold,  // no predecessor
                Signal::Hold,  // falling into oversold is not an entry
                Signal::Enter, // 25 -> 35 crosses 30 upwards
                Signal::Hold,
                Signal::Exit, // 75 is above 70
                Signal::Hold,
                Signal::Hold,  // falling into oversold again
                Signal::Enter  // 28 -> 31 crosses 30 upwards
            ]
        );
        assert_eq!(strategy.warmup_bars(), 1);
        assert_eq!(strategy.name(), "rsi_30_70");
    }

    #[test]
    fn rsi_does_not_re_enter_while_it_stays_oversold() {
        let market = market_from_rsi(vec![50.0, 25.0, 20.0, 15.0, 35.0]);
        let strategy = RsiThreshold::new(30.0, 70.0).unwrap();

        let signals = strategy.signals(&market).unwrap();

        assert_eq!(
            signals,
            vec![
                Signal::Hold,
                Signal::Hold,
                Signal::Hold,
                Signal::Hold,
                Signal::Enter,
            ],
            "only the bar that climbs back through 30 is an entry"
        );
    }

    #[test]
    fn rsi_thresholds_are_inclusive_below_and_exclusive_above() {
        let strategy = RsiThreshold::new(30.0, 70.0).unwrap();

        let touching_oversold = market_from_rsi(vec![29.0, 30.0]);
        let touching_overbought = market_from_rsi(vec![50.0, 70.0]);

        assert_eq!(
            strategy.signals(&touching_oversold).unwrap()[1],
            Signal::Enter,
            "reaching exactly 30 completes the crossing"
        );
        assert_eq!(
            strategy.signals(&touching_overbought).unwrap()[1],
            Signal::Hold,
            "exactly 70 is not yet overbought"
        );
    }

    #[test]
    fn baseline_constructors_reject_impossible_parameters() {
        let sma_cases = [
            ("fast equals slow", 24, 24),
            ("fast above slow", 168, 24),
            ("zero fast window", 0, 24),
        ];
        for (case_name, fast, slow) in sma_cases {
            assert!(
                SmaCrossover::new(fast, slow).is_err(),
                "case should fail: {case_name}"
            );
        }

        let rsi_cases = [
            ("oversold equals overbought", 50.0, 50.0),
            ("oversold above overbought", 70.0, 30.0),
            ("oversold at zero", 0.0, 70.0),
            ("overbought at a hundred", 30.0, 100.0),
            ("non-finite threshold", f64::NAN, 70.0),
        ];
        for (case_name, oversold, overbought) in rsi_cases {
            assert!(
                RsiThreshold::new(oversold, overbought).is_err(),
                "case should fail: {case_name}"
            );
        }
    }

    /// Checks the plan's hand-computable acceptance criterion for buy&hold on the real test
    /// split: one trade, always in the market, and a total return that is exactly the price
    /// ratio minus a single entry cost. Ignored by default because it needs artifacts that
    /// are not in git.
    #[test]
    #[ignore = "requires data/labeled/BTCUSDT-1h.parquet"]
    fn buy_and_hold_on_the_real_test_split_is_the_price_ratio_minus_one_entry() {
        const FIRST_EXECUTION_INDEX: usize = 168;
        const PER_SIDE: f64 = 0.0015;

        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap();
        let market = MarketData::load_parquet(
            repo_root.join("data/labeled/BTCUSDT-1h.parquet"),
            &["rsi".to_string()],
        )
        .unwrap()
        .slice_from_timestamp(1_704_067_200_000)
        .unwrap();
        let config = BacktestConfig {
            initial_equity: 10_000.0,
            costs: CostModel {
                commission_bps: 10.0,
                slippage_bps: 5.0,
            },
            first_execution_index: FIRST_EXECUTION_INDEX,
        };

        let run = crate::backtest::run(&BuyHold, &market, &config).unwrap();
        let computed = metrics::compute(&run).unwrap();

        let entry_price = market.open()[FIRST_EXECUTION_INDEX];
        let exit_price = market.open()[market.len() - 1];
        let expected = (1.0 - PER_SIDE) * exit_price / entry_price - 1.0;

        assert!(
            (computed.total_return - expected).abs() < 1e-12,
            "total_return: expected {expected}, got {}",
            computed.total_return
        );
        assert_eq!(computed.n_trades, 1);
        assert_eq!(computed.n_bars, market.len() - FIRST_EXECUTION_INDEX - 1);
        assert_eq!(computed.exposure, 1.0);
        assert_eq!(computed.turnover, 1.0);
        assert!(!run.trades[0].closed);
    }
}
