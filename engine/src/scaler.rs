use crate::bundle::ScalerJson;
use anyhow::Result;

pub struct Scaler {
    mean: Vec<f32>,
    scale: Vec<f32>,
}

impl Scaler {
    pub fn from_json(json: &ScalerJson) -> Result<Self> {
        if json.mean.len() != json.scale.len() {
            anyhow::bail!(
                "Mean and scale vectors must have the same length: {} vs {}",
                json.mean.len(),
                json.scale.len()
            );
        }
        if json.mean.iter().any(|value| !value.is_finite()) {
            anyhow::bail!("Scaler mean contains a non-finite value");
        }
        if json
            .scale
            .iter()
            .any(|value| !value.is_finite() || *value == 0.0)
        {
            anyhow::bail!("Scaler scale contains a zero or non-finite value");
        }
        Ok(Self {
            mean: json.mean.clone(),
            scale: json.scale.clone(),
        })
    }

    pub fn n_features(&self) -> usize {
        self.mean.len()
    }

    pub fn apply(&self, row: &[f32]) -> Result<Vec<f32>> {
        if row.len() != self.mean.len() {
            anyhow::bail!(
                "Input row length does not match scaler mean length: {} vs {}",
                row.len(),
                self.mean.len()
            );
        }
        let scaled: Vec<f32> = row
            .iter()
            .zip(self.mean.iter().zip(self.scale.iter()))
            .map(|(x, (mean, scale))| (x - mean) / scale)
            .collect();
        Ok(scaled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scaler_json(mean: Vec<f32>, scale: Vec<f32>) -> ScalerJson {
        ScalerJson {
            feature_cols: vec!["a".to_string(), "b".to_string()],
            mean,
            scale,
        }
    }

    #[test]
    fn from_json_accepts_valid_scaler() {
        let json = scaler_json(vec![1.0, 2.0], vec![2.0, 4.0]);
        let scaler = Scaler::from_json(&json).unwrap();

        assert_eq!(scaler.n_features(), 2);
    }

    #[test]
    fn from_json_rejects_invalid_scalers() {
        let cases = [
            ("length mismatch", scaler_json(vec![0.0], vec![1.0, 1.0])),
            ("zero scale", scaler_json(vec![0.0, 0.0], vec![1.0, 0.0])),
            (
                "non-finite mean",
                scaler_json(vec![0.0, f32::NAN], vec![1.0, 1.0]),
            ),
            (
                "non-finite scale",
                scaler_json(vec![0.0, 0.0], vec![1.0, f32::INFINITY]),
            ),
        ];

        for (case_name, json) in cases {
            assert!(
                Scaler::from_json(&json).is_err(),
                "case should fail: {case_name}"
            );
        }
    }

    #[test]
    fn apply_scales_row() {
        let json = scaler_json(vec![1.0, 2.0], vec![2.0, 4.0]);
        let scaler = Scaler::from_json(&json).unwrap();

        assert_eq!(scaler.apply(&[3.0, 10.0]).unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn apply_rejects_wrong_row_length() {
        let json = scaler_json(vec![1.0, 2.0], vec![2.0, 4.0]);
        let scaler = Scaler::from_json(&json).unwrap();

        assert!(scaler.apply(&[3.0]).is_err());
    }
}
