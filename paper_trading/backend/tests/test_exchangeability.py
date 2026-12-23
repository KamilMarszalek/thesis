"""The model is exchangeable: any registered architecture that satisfies the contract runs.

The synthetic packages here are randomly initialised, untrained networks (manifest
`synthetic: true`, `training.trained: false`). They test the plumbing only, never the strategy.
The model layer takes any length and feature layout; the feature pipeline serves only its own.
"""

import json

import numpy as np
import pytest
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.model.contract import ModelContractError
from paper_trading.model.package import build_model, load_package
from paper_trading.model.testing import create_synthetic_package
from paper_trading.settings import ArchiveSources
from paper_trading.strategy.features import FEATURES, FeaturePipeline

SYNTHETIC = [
    ("mlp_ranker", 12, FEATURES[:7] + FEATURES[-2:], {"hidden": 16}),
    ("gru_ranker", 36, list(reversed(FEATURES)), {"hidden": 8}),
    ("tcn_ranknet", 24, FEATURES, {"hidden_channels": 8, "dilations": [1, 2]}),
]


@pytest.mark.parametrize("architecture, length, features, config", SYNTHETIC)
def test_synthetic_packages_satisfy_the_contract(
    tmp_path, package_path, architecture, length, features, config
):
    path = create_synthetic_package(
        tmp_path / architecture,
        architecture=architecture,
        sequence_length=length,
        features=features,
        config=config,
        seed=3,
        strategy_from=package_path,
    )
    package = load_package(path)
    assert package.manifest.synthetic is True and package.manifest.training.trained is False
    model = build_model(package)
    x = np.random.default_rng(0).normal(size=(9, length, len(features))).astype(np.float32)
    scores = model.score(x)
    assert scores.shape == (9,) and np.isfinite(scores).all()
    assert np.array_equal(scores, model.score(x))  # deterministic inference
    with pytest.raises(ModelContractError):
        model.score(x[:, :-1])  # a window of another length is refused
    with pytest.raises(ModelContractError):
        model.score(x[:, :, :-1])  # another feature count is refused


def test_a_checkpoint_from_another_shape_is_refused(tmp_path, package_path):
    path = create_synthetic_package(
        tmp_path / "p",
        architecture="mlp_ranker",
        sequence_length=12,
        seed=1,
        strategy_from=package_path,
    )
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["sequence_length"] = 13
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ModelContractError):
        build_model(load_package(path))


def test_the_pipeline_serves_a_synthetic_package_of_its_own_layout(tmp_path, package_path):
    path = create_synthetic_package(
        tmp_path / "own",
        architecture="mlp_ranker",
        config={"hidden": 8},
        seed=2,
        strategy_from=package_path,
    )
    FeaturePipeline(
        market=DirectoryMarketData(ArchiveSources()), manifest=load_package(path).manifest
    )
    other = create_synthetic_package(
        tmp_path / "other",
        architecture="mlp_ranker",
        sequence_length=12,
        config={"hidden": 8},
        seed=2,
        strategy_from=package_path,
    )
    with pytest.raises(ModelContractError, match="sequence length"):
        FeaturePipeline(
            market=DirectoryMarketData(ArchiveSources()), manifest=load_package(other).manifest
        )
