"""Regression tests for the pre-2026 training pipeline."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd
import pytest
import torch

from quant.models.tcn import TCNRankNet
from train import archives, recipe
from train.__main__ import load, save
from train.dataset import START, STOP, Dataset, delivery_weights, labels, prepare, windows
from train.fit import export, fit, optimize, ranknet


def test_inventory_includes_inactive_pairs_and_stops_before_2026():
    months = archives.inventory()
    assert len(months) == 641
    assert sum(map(len, months.values())) == 24091
    assert all(items == sorted(set(items)) and items[-1] <= "2025-12" for items in months.values())
    assert months["KLAYUSDT"][-1] < "2025-12"


@pytest.mark.parametrize("header", [True, False])
def test_mixed_kline_units(header):
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        fields = "open_time,o,h,l,c,v,t,q,n,b,a,i\n" if header else ""
        archive.writestr(
            "bars.csv",
            fields + "1704067200000,1,2,1,2,0,0,40,5,0,0,0\n"
            "1704070800000000,1,2,1,2,0,0,50,6,0,0,0\n",
        )
    bars = archives.klines(data.getvalue())
    assert bars.index.tolist() == list(pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"))
    assert bars.quote_volume.tolist() == [40, 50]
    assert bars.trades_count.tolist() == [5, 6]


def test_windows_ignore_future_observations_and_symbols_and_reject_gaps():
    hours = pd.date_range(START, periods=26, freq="h")
    keys = pd.DataFrame({"timestamp": hours, "symbol": "A"})
    keys.loc[25, "symbol"] = "B"
    values = np.ones((26, 22))
    values[24, 0] = np.nan
    full = windows(keys, values)
    np.testing.assert_array_equal(full[:24], windows(keys.iloc[:24], values[:24]))
    np.testing.assert_array_equal(full[23], np.arange(24))
    assert (full[24:] == -1).all()
    gap = keys.drop(index=5).reset_index(drop=True)
    assert (windows(gap, values[:25]) == -1).all()


def test_delivery_weights_follow_the_delayed_exposure_ramp():
    weights = delivery_weights()
    assert weights.dtype == np.float64
    assert weights[0] == 0.0
    assert weights.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(weights, np.arange(72) / 2556)


def test_winsor_bounds_accept_only_the_two_reproduced_pairs():
    original = recipe.reference()["provenance"]["winsor_bounds"]
    linear = np.array([-0.002052007371202173, 0.00426589865305417])
    assert recipe.winsor_bounds_match(np.array(original), original)
    assert recipe.winsor_bounds_match(linear, original)
    for i in range(2):
        changed = linear.copy()
        changed[i] = original[i]
        assert not recipe.winsor_bounds_match(changed, original)
        changed[i] = np.nextafter(linear[i], 2 * linear[i])
        assert not recipe.winsor_bounds_match(changed, original)
    assert not recipe.winsor_bounds_match(np.nextafter(original, 0.0), original)
    assert not recipe.winsor_bounds_match(linear.astype(np.float32), original)
    assert not recipe.winsor_bounds_match(np.array([np.nan, np.inf]), original)


def test_label_path_support_medians_and_purge():
    hours = pd.date_range(STOP - pd.Timedelta(hours=1), periods=75, freq="h")
    prices = pd.DataFrame(1.0, index=hours, columns=list("ABCDEFGHIJKLMNOPQRSTUV"))
    prices.iloc[-2, -1] = np.nan
    prices.iloc[30, -2] = np.nan
    prices.iloc[72, 0] = 2.0
    keys = pd.DataFrame({"timestamp": hours[:2].repeat(22), "symbol": list(prices.columns) * 2})
    target = labels(keys, prices)
    assert target.index.tolist() == list(range(20))
    assert target.iloc[0] == pytest.approx(np.log(2) / 36)
    assert (target.iloc[1:] == 0).all()
    prices.iloc[1, 2] = np.nan
    assert labels(keys, prices).empty


def test_batch_plan_keeps_entire_hours():
    sizes = np.array([10000, 3000, 4000, 8000, 2000])
    plan = recipe.batches(sizes, 0)
    assert all(sizes[batch].sum() <= recipe.BUDGET for batch in plan)
    np.testing.assert_array_equal(
        np.concatenate(plan), np.random.default_rng([1729, 0]).permutation(5)
    )
    np.testing.assert_array_equal(
        recipe.row_ids(np.array([2, 0]), np.array([0, 2, 5, 6])), [5, 0, 1]
    )


def test_ranknet_tail_weights_ties_and_padding():
    scores = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], requires_grad=True)
    targets = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 0.0, 2.0, 2.0])
    loss = ranknet(scores, targets, torch.tensor([6, 2, 2]))
    # Independent pair enumeration for the first hour. Second hour has one pair, last is tied.
    pairs = [
        ((j - i) * (3 if i <= 1 or j >= 4 else 1), float(scores[i].item() - scores[j].item()))
        for i in range(6)
        for j in range(i + 1, 6)
    ]
    first = sum(w * np.logaddexp(0, d) for w, d in pairs) / sum(w for w, _ in pairs)
    assert loss.item() == pytest.approx((first + np.logaddexp(0, -1)) / 2)
    loss.backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()
    assert (scores.grad[-2:] == 0).all()


def test_dataset_roundtrip_and_rejection_of_wrong_sample(tmp_path: Path):
    rows = pd.DataFrame({"timestamp": [START], "symbol": ["A"]})
    data = Dataset(
        np.ones((24, 22), dtype=np.float32),
        np.arange(24)[None, :],
        np.array([0.0], dtype=np.float32),
        rows,
        np.array([-1.0, 1.0]),
    )
    path = tmp_path / "dataset.npz"
    save(data, path)
    restored = load(path)
    assert restored.rows.timestamp.tolist() == [START]
    np.testing.assert_array_equal(data.windows, restored.windows)
    with pytest.raises(FileExistsError):
        save(data, path)
    with pytest.raises(ValueError, match="contract mismatch"):
        recipe.verify(restored)


@pytest.fixture
def verified_sample(monkeypatch) -> Dataset:
    """One synthetic hour of 20 assets registered as the original training sample."""
    data = Dataset(
        values=np.ones((480, 22), dtype=np.float32),
        windows=np.arange(480).reshape(20, 24),
        targets=np.linspace(-0.002, 0.004, 20, dtype=np.float32),
        rows=pd.DataFrame({"timestamp": [START] * 20, "symbol": list("ABCDEFGHIJKLMNOPQRST")}),
        bounds=np.array([-0.002, 0.004]),
    )
    stamp = np.int64(START.value).tobytes()
    keys = hashlib.sha256(stamp * 20 + "\x1f".join(data.rows.symbol).encode()).hexdigest()
    plan = keys.encode()
    for epoch in range(recipe.EPOCHS):
        plan += b"E" + np.int64(epoch).tobytes() + b"B" + np.int64(1).tobytes()
        plan += stamp + np.arange(20, dtype="<i8").tobytes()
    expected = {
        "train_rows": 20,
        "winsor_bounds": [-0.002, 0.004],
        "train_row_key_sha256": keys,
        "plan_sha256": hashlib.sha256(plan).hexdigest(),
    }
    manifest = {**recipe.reference(), "provenance": expected}
    monkeypatch.setattr(recipe, "reference", lambda: manifest)
    for name, array in (("TARGET_HASH", data.targets), ("WINDOW_HASH", data.values)):
        monkeypatch.setattr(recipe, name, hashlib.sha256(array.tobytes()).hexdigest())
    return data


def test_changed_metrics_flag_relaxes_only_the_input_windows(verified_sample: Dataset):
    data = verified_sample
    assert recipe.verify(data)["original_inputs"] is True
    data.values[0, -2] = 2.0
    with pytest.raises(ValueError, match="windows_sha256 mismatch"):
        recipe.verify(data)
    assert recipe.verify(data, allow_changed_metrics=True)["original_inputs"] is False
    data.targets[0] = 0.0
    with pytest.raises(ValueError, match="target_sha256 mismatch"):
        recipe.verify(data, allow_changed_metrics=True)


def test_fit_on_changed_metrics_is_opt_in_and_recorded(
    tmp_path: Path, monkeypatch, verified_sample: Dataset
):
    model = TCNRankNet(sequence_length=24)
    monkeypatch.setattr("train.fit.optimize", lambda data, device: (model, [0.0]))
    verified_sample.values[0, -2] = 2.0
    output = tmp_path / "package"
    with pytest.raises(ValueError, match="windows_sha256 mismatch"):
        fit(verified_sample, output, "cpu")
    assert not output.exists()
    fit(verified_sample, output, "cpu", allow_changed_metrics=True)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["provenance"]["original_inputs"] is False
    assert json.loads((output / "reference_performance.json").read_text())["available"] is False


def test_different_weights_never_inherit_reference_returns(tmp_path: Path):
    model = TCNRankNet(sequence_length=24)
    export(model, tmp_path, {})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    checkpoint = tmp_path / "checkpoint.pt"
    assert manifest["checkpoint"]["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert manifest["model_version"] != recipe.reference()["model_version"]
    assert json.loads((tmp_path / "reference_performance.json").read_text())["available"] is False
    model.load_state_dict(torch.load(checkpoint, weights_only=True))


def metrics_zip(stamp: str) -> bytes:
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(ZipInfo("metrics.csv"), f"create_time,value\n{stamp},1\n")
    return data.getvalue()


ORIGINAL = metrics_zip("2022-01-01 00:00:00")
REPUBLISHED = metrics_zip("2022-01-01 00:05:00")


@pytest.fixture
def one_metrics_day(monkeypatch):
    digest = hashlib.sha256(ORIGINAL).hexdigest()
    monkeypatch.setattr(archives, "metric_days", lambda symbol: ["2022-01-01"])
    monkeypatch.setattr(archives, "METRICS_HASH", dict.fromkeys(archives.METRICS, digest))


@pytest.mark.usefixtures("one_metrics_day")
def test_changed_metrics_archives_are_rejected_by_default(tmp_path: Path, capsys):
    path = tmp_path / "BTCUSDT/BTCUSDT-metrics-2022-01-01.zip"
    path.parent.mkdir()
    path.write_bytes(ORIGINAL)
    assert archives.metrics([tmp_path], "BTCUSDT").value.tolist() == [1]
    path.write_bytes(REPUBLISHED)
    with pytest.raises(ValueError, match="BTCUSDT metrics differ from the original"):
        archives.metrics([tmp_path], "BTCUSDT")
    changed = archives.metrics([tmp_path], "BTCUSDT", allow_changed=True)
    assert changed.value.tolist() == [1]
    assert "BTCUSDT metrics differ from the original" in capsys.readouterr().out
    # The check precedes the spot reconstruction, whose inputs do not even exist here.
    with pytest.raises(ValueError, match="BTCUSDT metrics differ from the original"):
        prepare(tmp_path / "spot_1d", tmp_path / "spot_1h", [tmp_path])


@pytest.mark.usefixtures("one_metrics_day")
def test_download_rejects_republished_metrics_before_requesting_bars(tmp_path: Path, monkeypatch):
    calls = []

    def fetch(url):
        calls.append(url)
        if "/klines/" in url:
            raise ConnectionError(url)
        return REPUBLISHED

    monkeypatch.setattr(archives, "fetch", fetch)
    with pytest.raises(ValueError, match="BTCUSDT metrics differ from the original"):
        archives.download(tmp_path)
    assert calls
    assert all("/metrics/" in url for url in calls)
    # With the flag the download moves on to the bars and keeps the cached archives.
    monkeypatch.setattr(archives, "inventory", lambda: {"BTCUSDT": ["2022-01"]})
    kept = tmp_path / "metrics/BTCUSDT/BTCUSDT-metrics-2022-01-01.zip"
    kept.write_bytes(ORIGINAL)
    with pytest.raises(ConnectionError, match="/klines/"):
        archives.download(tmp_path, allow_changed_metrics=True)
    assert kept.read_bytes() == ORIGINAL


@pytest.mark.usefixtures("one_metrics_day")
def test_download_resumes_from_completed_symbols_and_days(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(archives, "inventory", lambda: {"BTCUSDT": ["2022-01"]})
    calls = []

    def fetch(url):
        calls.append(url)
        if "metrics" in url:
            return ORIGINAL
        data = io.BytesIO()
        with ZipFile(data, "w") as archive:
            start = 1640995200000
            archive.writestr(
                "bars.csv",
                "".join(
                    f"{start + i * 86400000},1,2,1,2,0,0,9000000,5,0,0,0\n" for i in range(100)
                ),
            )
        return data.getvalue()

    monkeypatch.setattr(archives, "fetch", fetch)
    archives.download(tmp_path)
    assert (tmp_path / "spot_1h/BTCUSDT.parquet").is_file()
    assert archives.metrics([tmp_path / "metrics"], "BTCUSDT").value.tolist() == [1]
    archives.download(tmp_path)
    assert len(calls) == 4


def test_repeated_fits_reset_rng_and_produce_identical_checkpoints(tmp_path: Path):
    rng = np.random.default_rng(42)
    data = Dataset(
        values=rng.standard_normal((480, 22), dtype=np.float32),
        windows=np.arange(480).reshape(20, 24),
        targets=np.linspace(-0.002, 0.004, 20, dtype=np.float32),
        rows=pd.DataFrame({"timestamp": [START] * 20}),
        bounds=np.array([-0.002, 0.004]),
    )
    threads = torch.get_num_threads()
    mode = torch.get_deterministic_debug_mode()
    try:
        with torch.random.fork_rng(devices=[]), torch.backends.cudnn.flags():
            first, losses = optimize(data, "cpu")
            assert torch.are_deterministic_algorithms_enabled()
            assert not torch.is_deterministic_algorithms_warn_only_enabled()
            assert torch.backends.cudnn.deterministic
            assert not torch.backends.cudnn.benchmark
            torch.rand(100)
            second, repeated = optimize(data, "cpu")
    finally:
        torch.set_deterministic_debug_mode(mode)
        torch.set_num_threads(threads)

    assert losses == repeated
    for name, model in (("first", first), ("second", second)):
        (tmp_path / name).mkdir()
        export(model, tmp_path / name, {})
    assert (tmp_path / "first/checkpoint.pt").read_bytes() == (
        tmp_path / "second/checkpoint.pt"
    ).read_bytes()
