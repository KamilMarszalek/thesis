use crate::bundle::Bundle;
use crate::market::MarketData;
use crate::model::OnnxModel;
use crate::scaler::Scaler;
use crate::strategy::{Signal, Strategy, band_signal};
use anyhow::Result;
use std::path::Path;

pub struct LstmStrategy {
    bundle: Bundle,
    scaler: Scaler,
    model: OnnxModel,
    p_lo: f64,
    p_hi: f64,
    name: String,
}

impl LstmStrategy {
    pub fn load(bundle_dir: impl AsRef<Path>, p_lo: f64, p_hi: f64) -> Result<Self> {
        validate_thresholds(p_lo, p_hi)?;
        let bundle = Bundle::load(bundle_dir)?;
        bundle.verify_contract()?;
        if bundle.card.seq_length == 0 {
            anyhow::bail!("Model card declares a sequence length of zero");
        }
        let scaler = Scaler::from_json(&bundle.scaler)?;
        let model = OnnxModel::load(
            bundle.onnx_path(),
            bundle.card.seq_length,
            scaler.n_features(),
        )?;
        Ok(Self {
            bundle,
            scaler,
            model,
            p_lo,
            p_hi,
            name: format!("lstm_{p_lo}_{p_hi}"),
        })
    }

    pub fn feature_cols(&self) -> &[String] {
        &self.bundle.card.feature_cols
    }

    pub fn seq_length(&self) -> usize {
        self.bundle.card.seq_length
    }

    pub fn features_hash(&self) -> &str {
        &self.bundle.card.features_hash
    }

    /// One probability per bar; `None` for bars before the first full window. Splitting this
    /// out lets a threshold sweep reuse a single forward pass instead of repeating the only
    /// expensive part of the strategy.
    pub fn probabilities(&self, market: &MarketData) -> Result<Vec<Option<f64>>> {
        self.check_market(market)?;

        let scaled = market
            .features()
            .iter()
            .map(|row| self.scaler.apply(row))
            .collect::<Result<Vec<Vec<f32>>>>()?;

        let seq_length = self.bundle.card.seq_length;
        let mut probabilities = vec![None; market.len()];
        for bar in self.warmup_bars()..market.len() {
            let logit = self.model.predict(&scaled[bar + 1 - seq_length..=bar])?;
            probabilities[bar] = Some(sigmoid(logit));
        }
        Ok(probabilities)
    }

    fn check_market(&self, market: &MarketData) -> Result<()> {
        if market.symbol() != self.bundle.card.symbol {
            anyhow::bail!(
                "Bundle was exported for {} but the market is {}",
                self.bundle.card.symbol,
                market.symbol()
            );
        }
        // The scaler only checks that a row is the right width, so a differently ordered list
        // of the same length would be scaled and fed to the model without any complaint.
        if market.feature_cols() != self.feature_cols() {
            anyhow::bail!(
                "Market was loaded with feature columns the bundle does not declare: {}",
                describe_column_mismatch(market.feature_cols(), self.feature_cols())
            );
        }
        Ok(())
    }
}

impl Strategy for LstmStrategy {
    fn name(&self) -> &str {
        &self.name
    }

    fn warmup_bars(&self) -> usize {
        self.bundle.card.seq_length - 1
    }

    fn signals(&self, market: &MarketData) -> Result<Vec<Signal>> {
        BandedProbabilities::new(
            self.probabilities(market)?,
            self.warmup_bars(),
            self.p_lo,
            self.p_hi,
        )?
        .signals(market)
    }
}

/// Probabilities that have already been computed, plus the neutral band that turns them into
/// signals. This is the only place the band is applied, so a swept threshold and a single
/// backtest cannot diverge.
pub struct BandedProbabilities {
    probabilities: Vec<Option<f64>>,
    warmup_bars: usize,
    p_lo: f64,
    p_hi: f64,
    name: String,
}

impl BandedProbabilities {
    pub fn new(
        probabilities: Vec<Option<f64>>,
        warmup_bars: usize,
        p_lo: f64,
        p_hi: f64,
    ) -> Result<Self> {
        validate_thresholds(p_lo, p_hi)?;
        if warmup_bars >= probabilities.len() {
            anyhow::bail!(
                "A warm-up of {warmup_bars} bars leaves nothing to band in {} probabilities",
                probabilities.len()
            );
        }
        if let Some(bar) = probabilities[..warmup_bars]
            .iter()
            .position(|probability| probability.is_some())
        {
            anyhow::bail!("Bar {bar} carries a probability inside the warm-up");
        }
        if let Some(offset) = probabilities[warmup_bars..]
            .iter()
            .position(|probability| probability.is_none())
        {
            anyhow::bail!(
                "Bar {} has no probability after the warm-up",
                warmup_bars + offset
            );
        }
        Ok(Self {
            probabilities,
            warmup_bars,
            p_lo,
            p_hi,
            name: format!("lstm_{p_lo}_{p_hi}"),
        })
    }
}

impl Strategy for BandedProbabilities {
    fn name(&self) -> &str {
        &self.name
    }

    fn warmup_bars(&self) -> usize {
        self.warmup_bars
    }

    fn signals(&self, market: &MarketData) -> Result<Vec<Signal>> {
        if self.probabilities.len() != market.len() {
            anyhow::bail!(
                "Banding {} probabilities over a market of {} bars",
                self.probabilities.len(),
                market.len()
            );
        }
        Ok(self
            .probabilities
            .iter()
            .map(|probability| match probability {
                Some(value) => band_signal(*value, self.p_lo, self.p_hi),
                None => Signal::Hold,
            })
            .collect())
    }
}

pub fn sigmoid(logit: f32) -> f64 {
    1.0 / (1.0 + (-(logit as f64)).exp())
}

fn describe_column_mismatch(actual: &[String], expected: &[String]) -> String {
    if actual.len() != expected.len() {
        return format!("{} columns instead of {}", actual.len(), expected.len());
    }
    match actual.iter().zip(expected).position(|(a, e)| a != e) {
        Some(index) => format!(
            "column {index} is {} instead of {}",
            actual[index], expected[index]
        ),
        None => "lists differ but no column does".to_string(),
    }
}

fn validate_thresholds(p_lo: f64, p_hi: f64) -> Result<()> {
    if !p_lo.is_finite() || !p_hi.is_finite() {
        anyhow::bail!("Probability thresholds must be finite, got {p_lo} and {p_hi}");
    }
    if p_lo <= 0.0 || p_hi >= 1.0 {
        anyhow::bail!("Probability thresholds must lie inside (0, 1), got {p_lo} and {p_hi}");
    }
    if p_lo > p_hi {
        anyhow::bail!("Exit threshold must not exceed the entry threshold: {p_lo} vs {p_hi}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundle_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("artifacts/bundles/BTCUSDT-1h")
    }

    fn labeled_parquet() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("data/labeled/BTCUSDT-1h.parquet")
    }

    #[test]
    fn sigmoid_maps_zero_to_a_half_and_stays_inside_the_unit_interval() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert!(sigmoid(-20.0) > 0.0);
        assert!(sigmoid(20.0) < 1.0);
        assert!(sigmoid(-1.0) < 0.5);
        assert!(sigmoid(1.0) > 0.5);
    }

    #[test]
    fn sigmoid_is_monotonic() {
        let logits = [-40.0, -5.0, -0.5, 0.0, 0.5, 5.0, 40.0];
        for pair in logits.windows(2) {
            assert!(
                sigmoid(pair[0]) <= sigmoid(pair[1]),
                "sigmoid({}) must not exceed sigmoid({})",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn sigmoid_saturates_instead_of_producing_nan() {
        assert_eq!(sigmoid(f32::MIN), 0.0);
        assert_eq!(sigmoid(f32::MAX), 1.0);
    }

    #[test]
    fn thresholds_outside_the_open_unit_interval_are_rejected() {
        validate_thresholds(0.45, 0.55).unwrap();
        validate_thresholds(0.5, 0.5).unwrap();

        let cases = [
            ("exit above entry", 0.55, 0.45),
            ("exit at zero", 0.0, 0.55),
            ("entry at one", 0.45, 1.0),
            ("negative exit", -0.1, 0.55),
            ("entry above one", 0.45, 1.5),
            ("non-finite entry", 0.45, f64::NAN),
        ];

        for (case_name, p_lo, p_hi) in cases {
            assert!(
                validate_thresholds(p_lo, p_hi).is_err(),
                "case should fail: {case_name}"
            );
        }
    }

    /// The exporter writes the last `seq_length` rows of the labeled frame as the parity case
    /// (`export_onnx.py` feeds `export_symbol` the whole labeled frame). So the window this
    /// strategy builds for the final bar must reproduce that array exactly, and running it
    /// must reproduce the logit Python recorded. This ties the Rust parquet reader, the
    /// scaler and the ONNX session to the Python pipeline in one assertion.
    #[test]
    #[ignore = "requires exported bundle and labeled parquet"]
    fn the_last_window_reproduces_the_exported_parity_case() {
        let strategy = LstmStrategy::load(bundle_dir(), 0.45, 0.55).unwrap();
        let market = MarketData::load_parquet(labeled_parquet(), strategy.feature_cols()).unwrap();
        let seq_length = strategy.bundle.card.seq_length;
        let last_bar = market.len() - 1;

        let window = &market.features()[last_bar + 1 - seq_length..=last_bar];

        assert_eq!(
            window,
            strategy.bundle.parity.raw_window.as_slice(),
            "the raw window read from parquet must match the exported one bit for bit"
        );

        let scaled = window
            .iter()
            .map(|row| strategy.scaler.apply(row))
            .collect::<Result<Vec<Vec<f32>>>>()
            .unwrap();
        let logit = strategy.model.predict(&scaled).unwrap();

        let expected = strategy.bundle.parity.expected_logit;
        assert!(
            (logit - expected).abs() <= strategy.bundle.parity.atol,
            "logit: expected {expected}, got {logit}"
        );
    }

    #[test]
    #[ignore = "requires exported bundle and labeled parquet"]
    fn signals_cover_every_bar_and_hold_through_the_warm_up() {
        let strategy = LstmStrategy::load(bundle_dir(), 0.45, 0.55).unwrap();
        let market = MarketData::load_parquet(labeled_parquet(), strategy.feature_cols())
            .unwrap()
            .slice_from_timestamp(1_704_067_200_000)
            .unwrap();

        let started = std::time::Instant::now();
        let signals = strategy.signals(&market).unwrap();
        let elapsed = started.elapsed();

        assert_eq!(signals.len(), market.len());
        assert_eq!(strategy.warmup_bars(), 167);
        assert!(
            signals[..strategy.warmup_bars()]
                .iter()
                .all(|signal| *signal == Signal::Hold),
            "no signal may be produced before the first full window"
        );
        assert!(
            signals[strategy.warmup_bars()..]
                .iter()
                .any(|signal| *signal != Signal::Hold),
            "a band that never fires would make the whole backtest vacuous"
        );

        println!(
            "{} predictions over {} bars in {elapsed:?}",
            market.len() - strategy.warmup_bars(),
            market.len()
        );
    }

    #[test]
    fn a_column_mismatch_names_the_first_column_that_differs() {
        let expected = ["rsi".to_string(), "atr_pct".to_string()];

        assert_eq!(
            describe_column_mismatch(&["rsi".to_string()], &expected),
            "1 columns instead of 2"
        );
        assert_eq!(
            describe_column_mismatch(&["rsi".to_string(), "bb_width".to_string()], &expected),
            "column 1 is bb_width instead of atr_pct"
        );
    }

    /// The scaler rejects a row of the wrong width, but a reordered list of the right width
    /// would sail through and feed every feature to the wrong weight.
    #[test]
    #[ignore = "requires exported bundle and labeled parquet"]
    fn a_reordered_feature_matrix_is_rejected_despite_having_the_right_width() {
        let strategy = LstmStrategy::load(bundle_dir(), 0.45, 0.55).unwrap();
        let mut reordered = strategy.feature_cols().to_vec();
        reordered.reverse();

        let market = MarketData::load_parquet(labeled_parquet(), &reordered).unwrap();

        assert_eq!(
            market.features()[0].len(),
            strategy.feature_cols().len(),
            "the matrix is the right width, which is exactly why width is not enough"
        );
        assert!(strategy.signals(&market).is_err());
    }

    #[test]
    #[ignore = "requires exported bundle and labeled parquet"]
    fn a_bundle_refuses_to_run_on_another_symbol() {
        let strategy = LstmStrategy::load(bundle_dir(), 0.45, 0.55).unwrap();
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let other = MarketData::load_parquet(
            repo_root.join("data/labeled/ETHUSDT-1h.parquet"),
            strategy.feature_cols(),
        )
        .unwrap();

        assert!(strategy.signals(&other).is_err());
    }

    #[test]
    fn banded_probabilities_holds_through_the_warm_up_and_bands_afterwards() {
        let probabilities = vec![None, None, Some(0.9), Some(0.5), Some(0.1)];
        let strategy = BandedProbabilities::new(probabilities, 2, 0.45, 0.55).unwrap();

        let market =
            MarketData::from_columns("BTCUSDT-1h", vec![100.0; 5], vec![100.0; 5], vec![50.0; 5]);

        assert_eq!(
            strategy.signals(&market).unwrap(),
            vec![
                Signal::Hold,
                Signal::Hold,
                Signal::Enter,
                Signal::Hold,
                Signal::Exit
            ]
        );
        assert_eq!(strategy.warmup_bars(), 2);
        assert_eq!(strategy.name(), "lstm_0.45_0.55");
    }

    #[test]
    fn banded_probabilities_rejects_inconsistent_inputs() {
        type Case = (&'static str, Vec<Option<f64>>, usize, f64, f64);
        let cases: [Case; 4] = [
            (
                "probability inside the warm-up",
                vec![Some(0.5), None],
                1,
                0.45,
                0.55,
            ),
            (
                "missing probability after the warm-up",
                vec![None, None],
                1,
                0.45,
                0.55,
            ),
            ("exit above entry", vec![None, Some(0.5)], 1, 0.55, 0.45),
            (
                "threshold outside the unit interval",
                vec![None, Some(0.5)],
                1,
                0.0,
                0.55,
            ),
        ];

        for (case_name, probabilities, warmup_bars, p_lo, p_hi) in cases {
            assert!(
                BandedProbabilities::new(probabilities, warmup_bars, p_lo, p_hi).is_err(),
                "case should fail: {case_name}"
            );
        }
    }

    #[test]
    fn a_signal_vector_shorter_than_the_market_is_rejected() {
        let strategy = BandedProbabilities::new(vec![None, Some(0.9)], 1, 0.45, 0.55).unwrap();
        let market =
            MarketData::from_columns("BTCUSDT-1h", vec![100.0; 5], vec![100.0; 5], vec![50.0; 5]);

        assert!(strategy.signals(&market).is_err());
    }

    /// The band lives in exactly one place, so routing the LSTM through it must not change a
    /// single signal. This is the invariant the sweep's single forward pass rests on.
    #[test]
    #[ignore = "requires exported bundle and labeled parquet"]
    fn banding_the_probabilities_reproduces_the_strategy_signals() {
        let strategy = LstmStrategy::load(bundle_dir(), 0.45, 0.55).unwrap();
        let market = MarketData::load_parquet(labeled_parquet(), strategy.feature_cols())
            .unwrap()
            .slice_from_timestamp(1_704_067_200_000)
            .unwrap();

        let direct = strategy.signals(&market).unwrap();
        let banded = BandedProbabilities::new(
            strategy.probabilities(&market).unwrap(),
            strategy.warmup_bars(),
            0.45,
            0.55,
        )
        .unwrap()
        .signals(&market)
        .unwrap();

        assert_eq!(direct, banded);
    }
}
