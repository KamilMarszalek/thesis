"""The model is exchangeable: any registered architecture that satisfies the contract runs.

The synthetic packages here are randomly initialised, untrained networks (manifest
`synthetic: true`, `training.trained: false`). They test the plumbing only, never the strategy.
"""

import json

import numpy as np
import pandas as pd
import pytest

from paper_trading import vendor
from paper_trading.model.contract import ModelContractError
from paper_trading.model.package import build_model, load_package
from paper_trading.model.testing import create_synthetic_package
from paper_trading.strategy.features import BASE_FEATURES, CATALOG, REGIME_FEATURES, build_windows_general


def _source(seed=0, symbols=("AAA", "BBB", "CCC", "DDD"), hours=80):
    rng = np.random.default_rng(seed)
    stamps = pd.date_range("2026-03-01", periods=hours, freq="h", tz="UTC")
    rows = []
    for k, symbol in enumerate(symbols):
        keep = np.ones(hours, dtype=bool)
        if k == 1:
            keep[30] = False  # a missing hourly record
        for t in stamps[keep]:
            rows.append((t, symbol))
    frame = pd.DataFrame(rows, columns=["timestamp", "symbol"])
    for f in CATALOG:
        frame[f] = rng.normal(size=len(frame)).astype(np.float32)
    frame.loc[frame.sample(3, random_state=seed).index, CATALOG[0]] = np.nan  # invalid source rows
    frame["available_at"] = frame.timestamp + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    frame.loc[(frame.symbol == "DDD") & (frame.timestamp == stamps[60]), "available_at"] += pd.Timedelta(hours=2)
    frame["source_valid"] = np.isfinite(frame[CATALOG].to_numpy(dtype=np.float32)).all(axis=1)
    origins = pd.DataFrame([(t, s) for t in stamps[10:] for s in symbols + ("ZZZ",)], columns=["timestamp", "symbol"])
    return frame, origins


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_general_window_builder_equals_the_vendored_one_at_l24(seed):
    source, origins = _source(seed)
    ref = vendor.sequences().build_windows(source, origins, CATALOG)
    mine = build_windows_general(source, origins, CATALOG, 24)
    assert np.array_equal(ref.indices, mine.indices)
    assert np.array_equal(ref.timestamps_ns, mine.timestamps_ns)
    assert (ref.reasons == mine.reasons).all()
    assert set(mine.reasons) >= {"VALID", "MISSING_HOURLY_RECORD", "MISSING_ASSET_HISTORY", "INVALID_SOURCE_MASK",
                                 "UNAVAILABLE_CAUSAL_FEATURE"}


def test_shorter_windows_need_less_history():
    source, origins = _source(0)
    long = build_windows_general(source, origins, CATALOG, 24)
    short = build_windows_general(source, origins, CATALOG, 6)
    assert short.eligible.sum() > long.eligible.sum()
    both = long.eligible & short.eligible
    assert np.array_equal(long.indices[both][:, -6:], short.indices[both])


SYNTHETIC = [
    ("mlp_ranker", 12, BASE_FEATURES[:7] + REGIME_FEATURES[:2], {"hidden": 16}),
    ("gru_ranker", 36, list(reversed(CATALOG)), {"hidden": 8}),
    ("tcn_ranknet", 16, CATALOG, {"hidden_channels": 8, "dilations": [1, 2]}),
]


@pytest.mark.parametrize("architecture, length, features, config", SYNTHETIC)
def test_synthetic_packages_satisfy_the_contract(tmp_path, package_path, architecture, length, features, config):
    path = create_synthetic_package(tmp_path / architecture, architecture=architecture, sequence_length=length,
                                    features=features, config=config, seed=3, strategy_from=package_path)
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
    path = create_synthetic_package(tmp_path / "p", architecture="mlp_ranker", sequence_length=12, seed=1,
                                    strategy_from=package_path)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["sequence_length"] = 13
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ModelContractError):
        build_model(load_package(path))
