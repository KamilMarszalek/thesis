use anyhow::{Context, Result};
use engine::bundle::Bundle;
use engine::model::OnnxModel;
use engine::scaler::Scaler;
use std::path::{Path, PathBuf};

#[test]
#[ignore = "requires exported ONNX bundle artifacts"]
fn exported_bundle_matches_python_parity_case() -> Result<()> {
    let bundle_dirs = bundle_dirs()?;

    if bundle_dirs.is_empty() {
        anyhow::bail!(
            "No exported bundles found. Run the Python exporter or set ENGINE_BUNDLE_DIR."
        );
    }

    for bundle_dir in bundle_dirs {
        check_bundle(&bundle_dir)
            .with_context(|| format!("parity check failed for {}", bundle_dir.display()))?;
    }

    Ok(())
}

fn bundle_dirs() -> Result<Vec<PathBuf>> {
    if let Ok(dir) = std::env::var("ENGINE_BUNDLE_DIR") {
        let dir = PathBuf::from(dir);
        if !dir.is_dir() {
            anyhow::bail!("ENGINE_BUNDLE_DIR is not a directory: {}", dir.display());
        }
        return Ok(vec![dir]);
    }

    let bundles_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../artifacts/bundles");
    if !bundles_root.is_dir() {
        return Ok(Vec::new());
    }

    let mut dirs = Vec::new();
    for entry in std::fs::read_dir(&bundles_root)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            dirs.push(path);
        }
    }
    dirs.sort();
    Ok(dirs)
}

fn check_bundle(bundle_dir: &Path) -> Result<()> {
    let bundle = Bundle::load(bundle_dir)?;
    bundle.verify_contract()?;

    let scaler = Scaler::from_json(&bundle.scaler)?;
    let scaled_window = bundle
        .parity
        .raw_window
        .iter()
        .map(|row| scaler.apply(row))
        .collect::<Result<Vec<_>>>()?;

    let model = OnnxModel::load(
        bundle.onnx_path(),
        bundle.card.seq_length,
        scaler.n_features(),
    )?;
    let actual_logit = model.predict(&scaled_window)?;

    let diff = (actual_logit - bundle.parity.expected_logit).abs();
    if diff > bundle.parity.atol {
        anyhow::bail!(
            "logit mismatch: expected {}, got {}, diff {} > atol {}",
            bundle.parity.expected_logit,
            actual_logit,
            diff,
            bundle.parity.atol
        );
    }

    Ok(())
}
