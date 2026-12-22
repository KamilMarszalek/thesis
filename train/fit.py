"""Tail-weighted RankNet optimization and export to a new backend package."""

import hashlib
import json
import os
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from quant.features import SEQUENCE_LENGTH
from quant.models.tcn import TCNRankNet
from train.dataset import Dataset
from train.recipe import EPOCHS, REFERENCE, SEED, batches, reference, row_ids, verify


def ranknet(scores: Tensor, targets: Tensor, sizes: Tensor) -> Tensor:
    """Average normalized pair losses over hours with nonzero weight."""
    starts = sizes.cumsum(0) - sizes
    width = int(sizes.max())
    column = torch.arange(width, device=scores.device)
    mask = column[None, :] < sizes[:, None]
    index = torch.where(mask, starts[:, None] + column[None, :], 0)
    y = torch.where(mask, targets[index], 0.0)
    s = torch.where(mask, scores[index], 0.0)
    pairs = mask[:, :, None] & mask[:, None, :]
    lower = ((y[:, :, None] > y[:, None, :]) & pairs).sum(2).float()
    rank = lower / (sizes[:, None].float() - 1).clamp(min=1)
    tail = ((rank <= 0.2) | (rank >= 0.8)) & mask
    delta = y[:, :, None] - y[:, None, :]
    valid = pairs.triu(diagonal=1) & (delta.abs() > 0)
    multiplier = 1.0 + 2.0 * (tail[:, :, None] | tail[:, None, :]).float()
    weight = torch.where(valid, delta.abs() * multiplier, 0.0)
    diff = s[:, :, None] - s[:, None, :]
    loss = torch.nn.functional.softplus(-delta.sign() * diff)
    total = weight.sum(dim=(1, 2))
    active = total > 1e-8
    weighted = torch.where(valid, weight * loss, 0.0).sum(dim=(1, 2))
    per_hour = torch.where(active, weighted / total.clamp(min=1e-8), 0.0)
    return per_hour.sum() / active.sum().clamp(min=1).float()


def configure_training(device: str) -> None:
    """Configure this training process before creating any CUDA tensors."""
    if device == "cuda:0":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Install CUDA PyTorch or select --device cpu.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(SEED)


def optimize(data: Dataset, device: str) -> tuple[TCNRankNet, list[float]]:
    configure_training(device)
    sizes = data.rows.groupby("timestamp", sort=True).size().to_numpy(dtype=np.int64)
    offsets = np.r_[0, sizes.cumsum()]
    targets = torch.as_tensor(data.targets, device=device)
    model = TCNRankNet(sequence_length=SEQUENCE_LENGTH).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    history = []
    for epoch in range(EPOCHS):
        losses = []
        for batch in batches(sizes, epoch):
            rows = row_ids(batch, offsets)
            x = data.values[data.windows[rows]].transpose(0, 2, 1).copy()
            scores = model(torch.as_tensor(x, device=device)).squeeze(-1)
            y = targets[torch.as_tensor(rows, device=device)]
            loss = ranknet(scores, y, torch.as_tensor(sizes[batch], device=device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        print(f"Epoch {epoch + 1}/{EPOCHS}, mean loss {history[-1]:.9f}", flush=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite model parameters")
    return model, history


def export(model: TCNRankNet, output: Path, provenance: dict) -> None:
    manifest = reference()
    checkpoint = output / "checkpoint.pt"
    torch.save(model.state_dict(), checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    original = manifest["checkpoint"]["sha256"]
    manifest["checkpoint"] = {
        "path": checkpoint.name,
        "sha256": digest,
        "format": "torch_state_dict",
    }
    reference_protocol = manifest["training"].pop("protocol_sha256")
    manifest["training"].update(
        seed=SEED, epochs=EPOCHS, note="Pre-2026 fit with deterministic PyTorch algorithms."
    )
    manifest["model_version"] += f"+fit.{digest[:12]}"
    manifest["provenance"] = dict(
        **provenance,
        trained_at_utc=datetime.now(UTC).isoformat(),
        reference_checkpoint_sha256=original,
        reference_protocol_sha256=reference_protocol,
    )
    shutil.copyfile(REFERENCE / "strategy.json", output / "strategy.json")
    stats = output / "reference_performance.json"
    if digest == original:
        shutil.copyfile(REFERENCE / stats.name, stats)
    else:
        stats.write_text(
            json.dumps({"available": False, "checkpoint_sha256": digest}), encoding="utf-8"
        )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Checkpoint SHA-256 {digest}, identical to reference: {digest == original}")


def fit(data: Dataset, output: Path, device: str, allow_changed_metrics: bool = False) -> None:
    provenance = verify(data, allow_changed_metrics)
    root = Path(__file__).resolve().parents[1]
    sources = [
        *root.glob("train/*.py"),
        root / "quant/features.py",
        root / "quant/universe.py",
        root / "quant/models/tcn.py",
        root / "train/spot_archive_inventory.csv",
    ]
    provenance["source_sha256"] = {
        file.relative_to(root).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(sources)
    }
    output.mkdir(parents=True, exist_ok=False)
    model, losses = optimize(data, device)
    provenance.update(
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if device == "cuda:0"
        else None,
        cpu_threads=torch.get_num_threads(),
        device=device,
        gpu=torch.cuda.get_device_name() if device == "cuda:0" else None,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        epoch_mean_losses=losses,
    )
    export(model, output, provenance)
