import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import research.features.volume_profile as volume_profile_module
from research.features.volume_profile import (
    LogPriceBinner,
    RollingVolumeProfile,
    add_volume_profile_features,
    build_hourly_histogram,
    build_profiles_for_archives,
    build_rolling_profiles,
    calculate_profile,
)
from research.tests.data.test_agg_trades import _archive, _row, _timestamp


def test_log_bins_have_constant_relative_width():
    binner = LogPriceBinner(bin_bps=10)
    index = int(binner.indices(np.array([10_000.0]))[0])

    assert binner.upper_edge(index) / binner.lower_edge(index) == pytest.approx(1.001)
    assert binner.lower_edge(index) <= 10_000.0 < binner.upper_edge(index)


def test_poc_and_value_area_match_hand_computed_histogram():
    binner = LogPriceBinner()

    levels = calculate_profile({99: 2.0, 100: 5.0, 101: 3.0}, binner)

    assert levels.poc == pytest.approx(binner.center(100))
    assert levels.val == pytest.approx(binner.lower_edge(100))
    assert levels.vah == pytest.approx(binner.upper_edge(101))


def test_poc_and_value_area_ties_choose_lower_bin():
    binner = LogPriceBinner()

    levels = calculate_profile({99: 5.0, 100: 5.0}, binner)

    assert levels.poc == pytest.approx(binner.center(99))
    assert levels.val == pytest.approx(binner.lower_edge(99))


def test_hourly_histogram_uses_base_volume_from_real_trades(tmp_path: Path):
    ts = _timestamp("2024-01-01 00:10:00", "ms")
    path = _archive(
        tmp_path,
        2024,
        1,
        [_row(1, ts, qty="2.0"), _row(2, ts + 1, qty="3.0")],
    )

    result = build_hourly_histogram(path, LogPriceBinner())

    assert len(result) == 1
    assert result.loc[0, "base_volume"] == pytest.approx(5.0)
    assert result.loc[0, "quote_volume"] == pytest.approx(500.0)
    assert result.loc[0, "trade_count"] == 2


def test_trade_at_right_boundary_does_not_affect_previous_feature_hour():
    binner = LogPriceBinner()
    low_bin, high_bin = map(int, binner.indices(np.array([100.0, 200.0])))
    hourly = pd.DataFrame(
        {
            "hour": pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 01:00"], tz="UTC"),
            "bin_index": [low_bin, high_bin],
            "base_volume": [10.0, 100.0],
        }
    )

    profiles = build_rolling_profiles(
        hourly,
        start=pd.Timestamp("2024-01-01 00:00", tz="UTC"),
        end=pd.Timestamp("2024-01-01 02:00", tz="UTC"),
        binner=binner,
        windows=(1,),
    )

    assert profiles.iloc[0]["vp_poc_1h"] == pytest.approx(binner.center(low_bin))
    assert profiles.iloc[1]["vp_poc_1h"] == pytest.approx(binner.center(high_bin))


def test_trade_timestamp_is_bucketed_into_half_open_candle_hour(tmp_path: Path):
    before_boundary = _timestamp("2024-01-01 00:59:59.999", "ms")
    at_boundary = _timestamp("2024-01-01 01:00:00.000", "ms")
    path = _archive(
        tmp_path,
        2024,
        1,
        [
            _row(1, before_boundary, price="100.0", qty="10.0"),
            _row(2, at_boundary, price="200.0", qty="100.0"),
        ],
    )
    binner = LogPriceBinner()
    low_bin, high_bin = map(int, binner.indices(np.array([100.0, 200.0])))

    hourly = build_hourly_histogram(path, binner)
    profiles = build_rolling_profiles(
        hourly,
        start=pd.Timestamp("2024-01-01 00:00", tz="UTC"),
        end=pd.Timestamp("2024-01-01 02:00", tz="UTC"),
        binner=binner,
        windows=(1,),
    )

    assert profiles.iloc[0]["vp_poc_1h"] == pytest.approx(binner.center(low_bin))
    assert profiles.iloc[1]["vp_poc_1h"] == pytest.approx(binner.center(high_bin))


def test_expired_hour_stops_affecting_rolling_profile():
    binner = LogPriceBinner()
    low_bin, high_bin = map(int, binner.indices(np.array([100.0, 200.0])))
    engine = RollingVolumeProfile(binner, windows=(2,))

    assert np.isnan(engine.update({low_bin: 100.0})["vp_poc_2h"])
    second = engine.update({high_bin: 10.0})
    third = engine.update({high_bin: 10.0})

    assert second["vp_poc_2h"] == pytest.approx(binner.center(low_bin))
    assert third["vp_poc_2h"] == pytest.approx(binner.center(high_bin))


def test_derived_features_are_finite_and_raw_levels_are_removed():
    index = pd.date_range("2024-01-01", periods=2, freq="1h", tz="UTC")
    frame = pd.DataFrame({"close": [100.0, 110.0]}, index=index)
    profiles = pd.DataFrame(
        {
            "vp_poc_1h": [100.0, 100.0],
            "vp_vah_1h": [105.0, 100.0],
            "vp_val_1h": [95.0, 100.0],
        },
        index=index,
    )

    result = add_volume_profile_features(frame, profiles, windows=(1,))

    assert "vp_poc_1h" not in result
    assert result.filter(like="vp_").columns.tolist() == [
        "vp_1h_dist_poc_pct",
        "vp_1h_va_width_pct",
        "vp_1h_position",
    ]
    assert result.iloc[0]["vp_1h_dist_poc_pct"] == pytest.approx(0.0)
    assert result.iloc[0]["vp_1h_va_width_pct"] == pytest.approx(0.1)
    assert result.iloc[0]["vp_1h_position"] == pytest.approx(0.5)
    assert result.iloc[1]["vp_1h_position"] == pytest.approx(1.5)
    assert np.isfinite(result.filter(like="vp_").to_numpy()).all()


def test_monthly_archive_build_writes_profiles_intermediate_and_metadata(tmp_path: Path):
    hours = pd.date_range("2024-01-01", "2024-02-01", freq="1h", inclusive="left", tz="UTC")
    rows = [
        _row(index + 1, hour.value // 1_000_000, price="100.0", qty="1.0")
        for index, hour in enumerate(hours)
    ]
    archive = _archive(tmp_path, 2024, 1, rows)
    output = tmp_path / "profiles" / "BTCUSDT-1h.parquet"

    result = build_profiles_for_archives(
        [archive],
        interim_dir=tmp_path / "interim",
        output_path=output,
        windows=(2,),
        chunksize=100,
    )

    assert len(result) == len(hours)
    assert np.isnan(result.iloc[0]["vp_poc_2h"])
    assert np.isfinite(result.iloc[1:]["vp_poc_2h"]).all()
    assert output.is_file()
    assert (tmp_path / "interim" / "BTCUSDT" / "2024-01-10bps.parquet").is_file()
    metadata = json.loads(output.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert metadata["windows_hours"] == [2]
    assert metadata["volume_weight"] == "base_quantity"
    assert metadata["hours_without_trades"] == {}


def test_monthly_archive_build_treats_hours_without_trades_as_empty(tmp_path: Path):
    hours = pd.date_range("2024-01-01", "2024-02-01", freq="1h", inclusive="left", tz="UTC")
    missing_hour = pd.Timestamp("2024-01-02 12:00", tz="UTC")
    traded_hours = hours[hours != missing_hour]
    rows = [
        _row(index + 1, hour.value // 1_000_000, price="100.0", qty="1.0")
        for index, hour in enumerate(traded_hours)
    ]
    archive = _archive(tmp_path, 2024, 1, rows)
    output = tmp_path / "profiles" / "BTCUSDT-1h.parquet"

    result = build_profiles_for_archives(
        [archive],
        interim_dir=tmp_path / "interim",
        output_path=output,
        windows=(1,),
        chunksize=100,
    )

    assert len(result) == len(hours)
    assert np.isnan(result.loc[missing_hour, "vp_poc_1h"])
    assert np.isfinite(result.loc[missing_hour + pd.Timedelta(hours=1), "vp_poc_1h"])
    metadata = json.loads(output.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert metadata["hours_without_trades"] == {"2024-01": 1}


def test_monthly_archive_build_reuses_validated_histogram_cache(tmp_path: Path, monkeypatch):
    hours = pd.date_range("2024-01-01", "2024-02-01", freq="1h", inclusive="left", tz="UTC")
    rows = [
        _row(index + 1, hour.value // 1_000_000, price="100.0", qty="1.0")
        for index, hour in enumerate(hours)
    ]
    archive = _archive(tmp_path, 2024, 1, rows)
    interim_dir = tmp_path / "interim"
    first_output = tmp_path / "profiles" / "first.parquet"
    second_output = tmp_path / "profiles" / "second.parquet"
    first = build_profiles_for_archives(
        [archive],
        interim_dir=interim_dir,
        output_path=first_output,
        windows=(2,),
        chunksize=100,
    )

    def fail_if_archive_is_read(*args, **kwargs):
        raise AssertionError("validated cache should avoid parsing the ZIP again")

    monkeypatch.setattr(
        volume_profile_module,
        "build_hourly_histogram",
        fail_if_archive_is_read,
    )
    second = build_profiles_for_archives(
        [archive],
        interim_dir=interim_dir,
        output_path=second_output,
        windows=(2,),
        chunksize=100,
    )

    pd.testing.assert_frame_equal(first, second)
    cache = interim_dir / "BTCUSDT" / "2024-01-10bps.parquet"
    cache_metadata = json.loads(cache.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert cache_metadata["archive_name"] == archive.name
    assert cache_metadata["cache_version"] == 1


def test_monthly_archive_build_adopts_validated_legacy_cache(tmp_path: Path, monkeypatch):
    hours = pd.date_range("2024-01-01", "2024-02-01", freq="1h", inclusive="left", tz="UTC")
    rows = [
        _row(index + 1, hour.value // 1_000_000, price="100.0", qty="1.0")
        for index, hour in enumerate(hours)
    ]
    archive = _archive(tmp_path, 2024, 1, rows)
    interim_dir = tmp_path / "interim"
    cache = interim_dir / "BTCUSDT" / "2024-01-10bps.parquet"
    cache.parent.mkdir(parents=True)
    build_hourly_histogram(archive, LogPriceBinner()).to_parquet(cache, index=False)

    def fail_if_archive_is_read(*args, **kwargs):
        raise AssertionError("validated legacy cache should avoid parsing the ZIP again")

    monkeypatch.setattr(
        volume_profile_module,
        "build_hourly_histogram",
        fail_if_archive_is_read,
    )
    result = build_profiles_for_archives(
        [archive],
        interim_dir=interim_dir,
        output_path=tmp_path / "profiles" / "result.parquet",
        windows=(2,),
        chunksize=100,
    )

    assert len(result) == len(hours)
    assert cache.with_suffix(".metadata.json").is_file()


def test_force_rebuild_ignores_monthly_histogram_cache(tmp_path: Path, monkeypatch):
    hours = pd.date_range("2024-01-01", "2024-02-01", freq="1h", inclusive="left", tz="UTC")
    rows = [
        _row(index + 1, hour.value // 1_000_000, price="100.0", qty="1.0")
        for index, hour in enumerate(hours)
    ]
    archive = _archive(tmp_path, 2024, 1, rows)
    interim_dir = tmp_path / "interim"
    build_profiles_for_archives(
        [archive],
        interim_dir=interim_dir,
        output_path=tmp_path / "profiles" / "first.parquet",
        windows=(2,),
        chunksize=100,
    )

    original = volume_profile_module.build_hourly_histogram
    calls = 0

    def counting_build(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(volume_profile_module, "build_hourly_histogram", counting_build)
    build_profiles_for_archives(
        [archive],
        interim_dir=interim_dir,
        output_path=tmp_path / "profiles" / "second.parquet",
        windows=(2,),
        chunksize=100,
        force_rebuild=True,
    )

    assert calls == 1


def test_monthly_histograms_can_be_materialized_in_parallel(tmp_path: Path):
    january = _archive(
        tmp_path,
        2024,
        1,
        [_row(1, _timestamp("2024-01-01 00:00:00", "ms"))],
    )
    february = _archive(
        tmp_path,
        2024,
        2,
        [_row(2, _timestamp("2024-02-01 00:00:00", "ms"))],
    )

    result = build_profiles_for_archives(
        [january, february],
        interim_dir=tmp_path / "interim",
        output_path=tmp_path / "profiles" / "result.parquet",
        windows=(1,),
        chunksize=100,
        workers=2,
    )

    expected_hours = 31 * 24 + 29 * 24
    assert len(result) == expected_hours
    assert np.isfinite(result.iloc[0]["vp_poc_1h"])
    assert np.isnan(result.iloc[1]["vp_poc_1h"])
    assert np.isfinite(result.loc[pd.Timestamp("2024-02-01 00:00", tz="UTC"), "vp_poc_1h"])
