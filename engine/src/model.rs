use anyhow::{Context, Result};
use std::path::Path;
use std::sync::Arc;
use tract_onnx::prelude::*;

pub struct OnnxModel {
    model: Arc<TypedRunnableModel>,
    seq_length: usize,
    n_features: usize,
}

impl OnnxModel {
    pub fn load(path: impl AsRef<Path>, seq_length: usize, n_features: usize) -> Result<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(path.as_ref())?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(f32::datum_type(), tvec!(1, seq_length, n_features)),
            )?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self {
            model,
            seq_length,
            n_features,
        })
    }

    pub fn predict(&self, scaled_window: &[Vec<f32>]) -> Result<f32> {
        if scaled_window.len() != self.seq_length {
            anyhow::bail!(
                "Window length mismatch: expected {}, got {}",
                self.seq_length,
                scaled_window.len()
            );
        }

        if scaled_window.iter().any(|row| row.len() != self.n_features) {
            anyhow::bail!("Feature count mismatch in input window");
        }

        let input_tensor = tract_ndarray::Array3::from_shape_vec(
            (1, self.seq_length, self.n_features),
            scaled_window.iter().flatten().copied().collect(),
        )?;

        let result = self.model.run(tvec!(Tensor::from(input_tensor).into()))?;
        let output = result
            .first()
            .context("Model produced no outputs")?
            .to_plain_array_view::<f32>()?;

        output
            .as_slice_memory_order()
            .and_then(|slice| slice.first().copied())
            .context("Model output is empty or not contiguous")
    }
}
