"""Synthetic model packages for exchangeability tests.

These packages contain *randomly initialised, untrained* networks. They exist only to prove that
the application runs any registered architecture that satisfies the contract (other sequence
lengths, other layouts, a subset/permutation of features) and refuses incompatible ones. They
are marked `synthetic: true` and `training.trained: false`, and the UI labels them as test
models. They must never be presented as trained models.
"""

import json
import shutil
from pathlib import Path

import torch

from paper_trading.model import architectures
from paper_trading.model.package import file_sha256


def create_synthetic_package(root, *, architecture="mlp_ranker", sequence_length=12, features=None, config=None,
                             seed=0, strategy_from=None, model_id=None):
    from paper_trading.strategy.features import CATALOG  # local import: avoids a cycle at module import

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    features = list(features or CATALOG)
    config = dict(config or {})
    torch.manual_seed(seed)
    module, _ = architectures.build(architecture, config, sequence_length, len(features))
    checkpoint = root / "checkpoint.pt"
    torch.save(module.state_dict(), checkpoint)
    manifest = {
        "format_version": "1.0",
        "model_id": model_id or f"SYNTHETIC_{architecture.upper()}_L{sequence_length}_F{len(features)}",
        "model_version": "0.0.1-test",
        "display_name": f"Synthetic {architecture} (untrained, test only)",
        "architecture": {"type": architecture, "config": config},
        "checkpoint": {"path": "checkpoint.pt", "sha256": file_sha256(checkpoint), "format": "torch_state_dict"},
        "sequence_length": sequence_length,
        "features": features,
        "feature_pipeline": {"name": "xsec13_regime9", "version": "1.0"},
        "training": {"trained": False, "seed": seed, "note": "random initialisation; not a trained model"},
        "synthetic": True,
        "provenance": {"created_by": "paper_trading.model.testing.create_synthetic_package"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if strategy_from is not None:
        shutil.copyfile(Path(strategy_from) / "strategy.json", root / "strategy.json")
    return root
