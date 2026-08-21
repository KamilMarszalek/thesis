import numpy as np
import pandas as pd

from research.scripts.align_feature_sets import align_feature_sets


def test_aligns_baseline_and_vp_to_identical_index(tmp_path):
    baseline_dir = tmp_path / "features_baseline"
    vp_dir = tmp_path / "features_vp"
    baseline_dir.mkdir()
    vp_dir.mkdir()
    index = pd.date_range("2024-01-01", periods=4, freq="1h", tz="UTC")
    baseline = pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0], "rsi": [40, 50, 60, 70]}, index=index)
    vp = baseline.iloc[1:].copy()
    vp["vp_24h_position"] = np.array([0.2, 0.5, 0.8])
    baseline.to_parquet(baseline_dir / "BTCUSDT-1h.parquet")
    vp.to_parquet(vp_dir / "BTCUSDT-1h.parquet")

    output = tmp_path / "aligned"
    align_feature_sets(baseline_dir, vp_dir, output)

    baseline_result = pd.read_parquet(output / "baseline" / "BTCUSDT-1h.parquet")
    vp_result = pd.read_parquet(output / "volume_profile" / "BTCUSDT-1h.parquet")
    assert baseline_result.index.equals(vp_result.index)
    assert baseline_result.index.equals(index[1:])
