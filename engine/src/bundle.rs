use anyhow::Result;
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
pub struct ScalerJson {
    pub feature_cols: Vec<String>,
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
}

#[derive(Debug, Deserialize)]
pub struct ParityCase {
    pub raw_window: Vec<Vec<f32>>,
    pub expected_logit: f32,
    pub atol: f32,
}
#[derive(Debug, Deserialize)]
pub struct ModelCard {
    pub symbol: String,
    pub seq_length: usize,
    pub feature_cols: Vec<String>,
    pub features_hash: String,
}

pub struct Bundle {
    pub dir: PathBuf,
    pub scaler: ScalerJson,
    pub parity: ParityCase,
    pub card: ModelCard,
}

impl Bundle {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let scaler: ScalerJson = serde_json::from_slice(&std::fs::read(dir.join("scaler.json"))?)?;
        let parity: ParityCase =
            serde_json::from_slice(&std::fs::read(dir.join("parity_case.json"))?)?;
        let card: ModelCard = serde_json::from_slice(&std::fs::read(dir.join("model_card.json"))?)?;
        Ok(Self {
            dir,
            scaler,
            parity,
            card,
        })
    }

    pub fn onnx_path(&self) -> PathBuf {
        self.dir.join("model.onnx")
    }

    pub fn verify_contract(&self) -> Result<()> {
        if self
            .card
            .feature_cols
            .iter()
            .any(|feature| !feature.is_ascii())
        {
            anyhow::bail!("Feature column names must be ASCII to match the Python hash contract");
        }

        let features_hash = features_hash(&self.card.feature_cols);
        if features_hash != self.card.features_hash {
            anyhow::bail!(
                "Features hash mismatch: expected {}, got {}",
                self.card.features_hash,
                features_hash
            );
        }
        if self.scaler.feature_cols != self.card.feature_cols {
            anyhow::bail!("Scaler feature columns do not match model card feature columns");
        }
        if self.scaler.mean.len() != self.card.feature_cols.len() {
            anyhow::bail!(
                "Scaler mean length does not match feature count: {} vs {}",
                self.scaler.mean.len(),
                self.card.feature_cols.len()
            );
        }
        if self.scaler.scale.len() != self.card.feature_cols.len() {
            anyhow::bail!(
                "Scaler scale length does not match feature count: {} vs {}",
                self.scaler.scale.len(),
                self.card.feature_cols.len()
            );
        }
        if self.parity.raw_window.len() != self.card.seq_length {
            anyhow::bail!(
                "Parity window length does not match sequence length: {} vs {}",
                self.parity.raw_window.len(),
                self.card.seq_length
            );
        }
        if self
            .parity
            .raw_window
            .iter()
            .any(|row| row.len() != self.card.feature_cols.len())
        {
            anyhow::bail!("Parity window row width does not match feature count");
        }
        Ok(())
    }
}

pub fn features_hash(features: &[String]) -> String {
    use sha2::{Digest, Sha256};
    let canonical =
        serde_json::to_string(features).expect("serializing feature column names should not fail");
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    let hash = hasher.finalize();
    hex::encode(hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_bundle() -> Bundle {
        let feature_cols = vec!["feat_0".to_string(), "feat_1".to_string()];
        Bundle {
            dir: PathBuf::from("unused"),
            scaler: ScalerJson {
                feature_cols: feature_cols.clone(),
                mean: vec![1.0, 2.0],
                scale: vec![3.0, 4.0],
            },
            parity: ParityCase {
                raw_window: vec![vec![10.0, 11.0], vec![12.0, 13.0]],
                expected_logit: 0.25,
                atol: 1e-4,
            },
            card: ModelCard {
                symbol: "BTCUSDT-1h".to_string(),
                seq_length: 2,
                feature_cols: feature_cols.clone(),
                features_hash: features_hash(&feature_cols),
            },
        }
    }

    #[test]
    fn features_hash_matches_python_contract() {
        let features = vec!["b".to_string(), "a".to_string(), "c".to_string()];
        assert_eq!(
            features_hash(&features),
            "f1d7b7b353ca5d84a3aff99495488a4625a5e948e877e04a3c1d5dc81a86f8f0"
        );
    }

    #[test]
    fn verify_contract_accepts_consistent_bundle() {
        valid_bundle().verify_contract().unwrap();
    }

    fn corrupt_features_hash(bundle: &mut Bundle) {
        bundle.card.features_hash = "not-a-valid-hash".to_string();
    }

    fn corrupt_scaler_features(bundle: &mut Bundle) {
        bundle.scaler.feature_cols.reverse();
    }

    fn corrupt_mean_len(bundle: &mut Bundle) {
        bundle.scaler.mean.pop();
    }

    fn corrupt_scale_len(bundle: &mut Bundle) {
        bundle.scaler.scale.pop();
    }

    fn corrupt_parity_seq_len(bundle: &mut Bundle) {
        bundle.parity.raw_window.pop();
    }

    fn corrupt_parity_feature_width(bundle: &mut Bundle) {
        bundle.parity.raw_window[0].pop();
    }

    fn corrupt_non_ascii_feature_name(bundle: &mut Bundle) {
        bundle.card.feature_cols[0] = "zażółć".to_string();
        bundle.card.features_hash = features_hash(&bundle.card.feature_cols);
        bundle.scaler.feature_cols = bundle.card.feature_cols.clone();
    }

    type BundleCorruptor = fn(&mut Bundle);

    #[test]
    fn verify_contract_rejects_invalid_bundles() {
        let cases: [(&str, BundleCorruptor); 7] = [
            ("features hash mismatch", corrupt_features_hash),
            ("scaler feature mismatch", corrupt_scaler_features),
            ("mean length mismatch", corrupt_mean_len),
            ("scale length mismatch", corrupt_scale_len),
            ("parity sequence length mismatch", corrupt_parity_seq_len),
            (
                "parity feature width mismatch",
                corrupt_parity_feature_width,
            ),
            ("non-ascii feature name", corrupt_non_ascii_feature_name),
        ];

        for (case_name, corrupt) in cases {
            let mut bundle = valid_bundle();
            corrupt(&mut bundle);

            assert!(
                bundle.verify_contract().is_err(),
                "case should fail: {case_name}"
            );
        }
    }
}
