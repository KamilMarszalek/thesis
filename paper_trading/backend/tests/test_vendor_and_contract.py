import json
import shutil

import numpy as np
import pytest

from paper_trading import vendor
from paper_trading.model.architectures import TorchRankingModel, build
from paper_trading.model.contract import ModelContractError, check_scores
from paper_trading.model.package import build_model, load_package
from paper_trading.strategy.config import verify_strategy
from paper_trading.strategy.features import FeaturePipeline


def test_vendored_files_match_pins():
    report = vendor.verify()
    assert set(report) == set(vendor.PINS)
    assert all(len(r["sha256"]) == 64 for r in report.values())


def test_tampered_pin_is_refused(monkeypatch):
    name = "sequences.py"
    monkeypatch.setitem(vendor.PINS, name, ("0" * 64, vendor.PINS[name][1]))
    with pytest.raises(vendor.VendorIntegrityError):
        vendor.verify()


def test_final_package_loads_and_scores(package_path):
    package = load_package(package_path)
    assert package.identity["model_id"] == "TCN_L24_REPAIRED_FINAL_PRE2026"
    assert package.identity["checkpoint_sha256"].startswith("a0202de5")
    assert package.manifest.sequence_length == 24 and len(package.manifest.features) == 22
    model = build_model(package)
    scores = model.score(np.random.default_rng(0).normal(size=(5, 24, 22)).astype(np.float32))
    assert scores.shape == (5,) and scores.dtype == np.float64 and np.isfinite(scores).all()
    verify_strategy(package.strategy)


def _copy(package_path, tmp_path):
    target = tmp_path / "pkg"
    shutil.copytree(package_path, target)
    return target


def _edit(path, **changes):
    manifest = json.loads((path / "manifest.json").read_text())
    for key, value in changes.items():
        node = manifest
        parts = key.split("__")
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    (path / "manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    "change, message",
    [
        ({"checkpoint__sha256": "0" * 64}, "digest"),
        ({"architecture__type": "transformer_xl"}, "not registered"),
        ({"format_version": "9.9"}, "Unsupported"),
        ({"features": ["return_1h_rank", "return_1h_rank"]}, "Duplicate"),
    ],
)
def test_incompatible_packages_are_refused(package_path, tmp_path, change, message):
    path = _copy(package_path, tmp_path)
    _edit(path, **change)
    with pytest.raises(ModelContractError, match=message):
        load_package(path)


def test_checkpoint_that_does_not_fit_the_architecture_is_refused(package_path, tmp_path):
    path = _copy(package_path, tmp_path)
    _edit(path, sequence_length=12, features=json.loads((path / "manifest.json").read_text())["features"][:10])
    package = load_package(path)
    with pytest.raises(ModelContractError, match="does not fit|!= package"):
        build_model(package)


def test_strategy_mismatch_is_refused(package_path):
    raw = json.loads((package_path / "strategy.json").read_text())
    raw["sleeve_a"]["quantile"] = 0.1
    with pytest.raises(ModelContractError, match="quantile"):
        verify_strategy(raw)


def test_output_contract():
    with pytest.raises(ModelContractError):
        check_scores([1.0, np.nan], 2)
    with pytest.raises(ModelContractError):
        check_scores([1.0], 2)
    module, layout = build("mlp_ranker", {}, 4, 3)
    model = TorchRankingModel(module, layout, 4, 3)
    with pytest.raises(ModelContractError, match="Input"):
        model.score(np.zeros((2, 5, 3), dtype=np.float32))
    with pytest.raises(ModelContractError, match="dtype"):
        model.score(np.zeros((2, 4, 3), dtype=np.float64))
    assert model.score(np.zeros((0, 4, 3), dtype=np.float32)).shape == (0,)


def test_feature_pipeline_refuses_unknown_features(package_path, tmp_path):
    path = _copy(package_path, tmp_path)
    _edit(path, features=["return_1h_rank", "moon_phase"])
    package = load_package(path)
    with pytest.raises(ModelContractError, match="moon_phase"):
        FeaturePipeline(market=None, manifest=package.manifest)
    _edit(path, feature_pipeline__version="2.0")
    with pytest.raises(ModelContractError, match="pipeline"):
        FeaturePipeline(market=None, manifest=load_package(path).manifest)
