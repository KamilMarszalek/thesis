import hashlib
import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from paper_trading.__main__ import main
from paper_trading.market.sources import DirectoryMarketData
from paper_trading.model.architectures import TorchRankingModel, build
from paper_trading.model.contract import ModelContractError, check_scores
from paper_trading.model.package import build_model, load_package
from paper_trading.settings import ArchiveSources, Settings
from paper_trading.strategy.config import shared_constants, verify_strategy
from paper_trading.strategy.features import FeaturePipeline

from paper_trading import shared_code


def test_shared_code_report_covers_every_strategy_module():
    report = shared_code.report()
    assert set(report) == set(shared_code.MODULES)
    assert all(len(digest) == 64 for digest in report.values())
    for name in ("quant.no_trade_band", "quant.execution", "quant.features"):
        module = importlib.import_module(name)
        assert module.__file__ is not None
        path = Path(module.__file__)
        assert path.is_relative_to(shared_code.REPO_ROOT)  # imported in place, not a copy
        assert (
            report[name]
            == hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        )  # LF-normalised


def test_strategy_json_records_what_the_shared_code_implements(package_path):
    raw = json.loads((package_path / "strategy.json").read_text())
    verify_strategy(raw)
    constants = shared_constants()
    assert constants[("sleeve_a", "sleeves")] == 12
    assert (
        constants[("sleeve_a", "entry_offset_hours")],
        constants[("sleeve_a", "exit_offset_hours")],
    ) == (1, 13)
    assert (
        constants[("sleeve_a", "quantile")] == 0.2 and constants[("sleeve_a", "blend_ratio")] == 0.5
    )
    assert constants[("sleeve_a", "annual_turnover")] == 12.0
    assert constants[("sleeve_a", "no_trade_band_k")] == 0.5
    assert constants[("sleeve_a", "vol_band_window_hours")] == 168
    assert constants[("sleeve_a", "vol_band_min_periods")] == 120
    assert constants[("sleeve_a", "vol_band_lag_hours")] == 2


def test_final_package_loads_and_scores(package_path):
    package = load_package(package_path)
    assert package.identity["model_id"] == "TCN_L24_REPAIRED_FINAL_PRE2026"
    assert package.identity["checkpoint_sha256"].startswith("a0202de5")
    assert package.manifest.sequence_length == 24 and len(package.manifest.features) == 22
    model = build_model(package)
    scores = model.score(np.random.default_rng(0).normal(size=(5, 24, 22)).astype(np.float32))
    assert scores.shape == (5,) and scores.dtype == np.float64 and np.isfinite(scores).all()
    verify_strategy(package.strategy)


@pytest.mark.parametrize(
    "directory, version, digest",
    [
        (
            "tcn_l24_repaired_final_pre2026_v2",
            "2.0.0",
            "06660621db29967e61c9125b976222a0a3ffb36d71d916af5305bca918cbc4d4",
        ),
        (
            "tcn_l24_deterministic_pre2026",
            "2.1.0",
            "38f6d075dff0e03d855f5dda3d8c91d796bb1af26e41e9641d3b5230024d54d9",
        ),
    ],
)
def test_final_universe_package_loads_scores_and_matches_reference(
    package_path, directory, version, digest
):
    package = load_package(package_path.parent / directory)
    assert package.identity["model_id"] == "TCN_L24_REPAIRED_FINAL_PRE2026"
    assert package.identity["model_version"] == version
    assert package.identity["checkpoint_sha256"] == digest
    assert package.manifest.training.seed == 1735
    assert package.manifest.sequence_length == 24 and len(package.manifest.features) == 22
    model = build_model(package)
    scores = model.score(np.random.default_rng(0).normal(size=(5, 24, 22)).astype(np.float32))
    assert scores.shape == (5,) and scores.dtype == np.float64 and np.isfinite(scores).all()
    verify_strategy(package.strategy)
    ref = json.loads((package.root / "reference_performance.json").read_text(encoding="utf-8"))
    assert ref["available"] is True
    assert ref["days"] == 304
    assert ref["checkpoint_sha256"] == package.identity["checkpoint_sha256"]


def test_default_package_uses_deterministic_fit_and_original_strategy(package_path):
    package = load_package(Settings().model_package)
    previous = load_package(package_path.parent / "tcn_l24_repaired_final_pre2026_v2")
    assert package.root == package_path.parent / "tcn_l24_deterministic_pre2026"
    assert package.manifest.provenance["deterministic_algorithms"] is True
    assert (
        package.manifest.provenance["reference_checkpoint_sha256"]
        == previous.manifest.checkpoint.sha256
    )
    assert package.strategy == previous.strategy
    ref = json.loads((package.root / "reference_performance.json").read_text(encoding="utf-8"))
    assert ref["product_cumulative"] == 0.14016866521721347
    assert ref["product_sharpe"] == 2.1041912687975706
    assert ref["product_max_drawdown"] == -0.040186318578691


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
    _edit(
        path,
        sequence_length=12,
        features=json.loads((path / "manifest.json").read_text())["features"][:10],
    )
    package = load_package(path)
    with pytest.raises(ModelContractError, match="does not fit|!= package"):
        build_model(package)


def test_strategy_mismatch_is_refused(package_path):
    raw = json.loads((package_path / "strategy.json").read_text())
    raw["sleeve_a"]["quantile"] = 0.1
    with pytest.raises(ModelContractError, match="quantile"):
        verify_strategy(raw)
    raw = json.loads((package_path / "strategy.json").read_text())
    raw["sleeve_a"]["no_trade_band_k"] = 0.0
    with pytest.raises(ModelContractError, match="no_trade_band_k"):
        verify_strategy(raw)
    raw = json.loads((package_path / "strategy.json").read_text())
    raw["sleeve_a"]["annual_turnover"] = 24.0
    with pytest.raises(ModelContractError, match="annual_turnover"):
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
        FeaturePipeline(market=DirectoryMarketData(ArchiveSources()), manifest=package.manifest)
    _edit(path, feature_pipeline__version="2.0")
    with pytest.raises(ModelContractError, match="pipeline"):
        FeaturePipeline(
            market=DirectoryMarketData(ArchiveSources()), manifest=load_package(path).manifest
        )


def test_verify_model_checks_the_inputs_and_the_strategy(package_path, tmp_path, capsys):
    main(["verify-model", str(package_path)])
    assert json.loads(capsys.readouterr().out)["status"] == "OK"
    path = _copy(package_path, tmp_path)
    features = json.loads((path / "manifest.json").read_text())["features"]
    _edit(path, features=[features[1], features[0], *features[2:]])
    with pytest.raises(ModelContractError, match="in order"):
        main(["verify-model", str(path)])
    _edit(path, features=features)
    strategy = json.loads((path / "strategy.json").read_text())
    strategy["sleeve_a"]["cost_one_way"] = 0.0
    (path / "strategy.json").write_text(json.dumps(strategy))
    with pytest.raises(ModelContractError, match="cost_one_way"):
        main(["verify-model", str(path)])


def test_backtest_of_another_checkpoint_is_refused(package_path, tmp_path):
    path = _copy(package_path, tmp_path)
    file = path / "reference_performance.json"
    reference = json.loads(file.read_text(encoding="utf-8"))
    file.write_text(json.dumps(dict(reference, checkpoint_sha256="0" * 64)), encoding="utf-8")
    with pytest.raises(ModelContractError, match="another checkpoint"):
        load_package(path)
    # `train` writes a stub until the new checkpoint has a backtest
    file.write_text(json.dumps({"available": False, "checkpoint_sha256": "0" * 64}))
    load_package(path)
