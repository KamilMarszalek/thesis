"""Loading and verifying a versioned model package.

A package is a directory:
  manifest.json   ModelManifest (identity, architecture, checkpoint digest, features, ...)
  <checkpoint>    torch state_dict, verified against its SHA-256 before loading
  strategy.json   the approved strategy configuration the model is deployed with
  reference_performance.json   optional backtest, which must be of the same checkpoint

Loading refuses (ModelContractError) instead of adapting anything that does not fit.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from paper_trading.model import architectures
from paper_trading.model.contract import (
    SUPPORTED_FORMAT_VERSIONS,
    ModelContractError,
    ModelManifest,
)


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class ModelPackage:
    root: Path
    manifest: ModelManifest
    strategy: dict[str, Any]  # parsed strategy.json
    manifest_sha256: str

    @property
    def checkpoint_path(self) -> Path:
        return self.root / self.manifest.checkpoint.path

    @property
    def identity(self) -> dict[str, Any]:
        m = self.manifest
        return {
            "model_id": m.model_id,
            "model_version": m.model_version,
            "architecture": m.architecture.type,
            "checkpoint_sha256": m.checkpoint.sha256,
            "manifest_sha256": self.manifest_sha256,
            "sequence_length": m.sequence_length,
            "num_features": len(m.features),
            "feature_pipeline": f"{m.feature_pipeline.name}@{m.feature_pipeline.version}",
            "synthetic": m.synthetic,
        }


def load_package(path: Path | str) -> ModelPackage:
    root = Path(path)
    manifest_file = root / "manifest.json"
    if not manifest_file.is_file():
        raise ModelContractError(f"No manifest.json in {root}")
    raw = manifest_file.read_bytes()
    try:
        manifest = ModelManifest.model_validate_json(raw)
    except Exception as exc:  # pydantic.ValidationError, json errors
        raise ModelContractError(f"Invalid manifest: {exc}") from exc
    if manifest.format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ModelContractError(f"Unsupported package format {manifest.format_version}")
    if len(set(manifest.features)) != len(manifest.features):
        raise ModelContractError("Duplicate feature names in the manifest")
    if manifest.architecture.type not in architectures.REGISTRY:
        raise ModelContractError(f"Architecture '{manifest.architecture.type}' is not registered")
    checkpoint = root / manifest.checkpoint.path
    if not checkpoint.is_file():
        raise ModelContractError(f"Checkpoint {checkpoint} missing")
    digest = file_sha256(checkpoint)
    if digest != manifest.checkpoint.sha256:
        raise ModelContractError(
            f"Checkpoint digest {digest} != manifest {manifest.checkpoint.sha256}"
        )
    strategy_file = root / manifest.strategy_file
    if not strategy_file.is_file():
        raise ModelContractError(f"Strategy file {strategy_file} missing")
    strategy = json.loads(strategy_file.read_text(encoding="utf-8"))
    reference_file = root / "reference_performance.json"
    if reference_file.is_file():
        reference = json.loads(reference_file.read_text(encoding="utf-8"))
        if reference["available"] and reference["checkpoint_sha256"] != digest:
            raise ModelContractError(f"{reference_file} is a backtest of another checkpoint")
    return ModelPackage(root, manifest, strategy, hashlib.sha256(raw).hexdigest())


def build_model(
    package: ModelPackage, device: str = "cpu", threads: int = 1
) -> architectures.TorchRankingModel:
    """Instantiate the registered architecture and load the verified weights strictly."""
    m = package.manifest
    torch.set_num_threads(max(1, int(threads)))
    module, layout = architectures.build(
        m.architecture.type, m.architecture.config, m.sequence_length, len(m.features)
    )
    state = torch.load(package.checkpoint_path, map_location="cpu", weights_only=True)
    try:
        module.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ModelContractError(f"Checkpoint does not fit the architecture: {exc}") from exc
    model = architectures.TorchRankingModel(
        module, layout, m.sequence_length, len(m.features), device
    )
    # Smoke test of the contract on a neutral input before any real decision.
    model.score(np.zeros((2, m.sequence_length, len(m.features)), dtype=np.float32))
    return model
