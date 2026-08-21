use crate::market::MarketData;
use anyhow::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Signal {
    Enter,
    Exit,
    Hold,
}

pub trait Strategy {
    fn name(&self) -> &str;

    fn warmup_bars(&self) -> usize;

    fn signals(&self, market: &MarketData) -> Result<Vec<Signal>>;
}

pub fn band_signal(probability: f64, p_lo: f64, p_hi: f64) -> Signal {
    if probability >= p_hi {
        Signal::Enter
    } else if probability <= p_lo {
        Signal::Exit
    } else {
        Signal::Hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P_LO: f64 = 0.45;
    const P_HI: f64 = 0.55;

    #[test]
    fn band_signal_uses_closed_bounds() {
        let cases = [
            ("well above the band", 0.60, Signal::Enter),
            ("exactly at p_hi", P_HI, Signal::Enter),
            ("just inside the band", 0.5001, Signal::Hold),
            ("mid band", 0.50, Signal::Hold),
            ("just above p_lo", 0.4501, Signal::Hold),
            ("exactly at p_lo", P_LO, Signal::Exit),
            ("well below the band", 0.40, Signal::Exit),
        ];

        for (case_name, probability, expected) in cases {
            assert_eq!(
                band_signal(probability, P_LO, P_HI),
                expected,
                "case: {case_name}"
            );
        }
    }

    #[test]
    fn a_degenerate_band_never_holds() {
        assert_eq!(band_signal(0.5, 0.5, 0.5), Signal::Enter);
        assert_eq!(band_signal(0.49, 0.5, 0.5), Signal::Exit);
    }
}
