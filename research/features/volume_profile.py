import json
import logging
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from research.data.agg_trades import iter_agg_trade_chunks, parse_archive_name

logger = logging.getLogger(__name__)

DEFAULT_BIN_BPS = 10.0
DEFAULT_VALUE_AREA_FRACTION = 0.70
DEFAULT_WINDOWS = (24, 72, 168)


@dataclass(frozen=True)
class VolumeProfileLevels:
    poc: float
    vah: float
    val: float


@dataclass(frozen=True)
class LogPriceBinner:
    bin_bps: float = DEFAULT_BIN_BPS
    anchor: float = 1.0
    _log_step: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.bin_bps) or self.bin_bps <= 0:
            raise ValueError(f"bin_bps must be positive and finite, got {self.bin_bps}")
        if not math.isfinite(self.anchor) or self.anchor <= 0:
            raise ValueError(f"anchor must be positive and finite, got {self.anchor}")
        object.__setattr__(self, "_log_step", math.log1p(self.bin_bps / 10_000.0))

    def indices(self, prices: np.ndarray) -> np.ndarray:
        prices = np.asarray(prices, dtype=np.float64)
        if np.any(~np.isfinite(prices)) or np.any(prices <= 0):
            raise ValueError("Prices must be positive and finite")
        return np.floor(np.log(prices / self.anchor) / self._log_step).astype(np.int64)

    def lower_edge(self, bin_index: int) -> float:
        return self.anchor * math.exp(bin_index * self._log_step)

    def upper_edge(self, bin_index: int) -> float:
        return self.anchor * math.exp((bin_index + 1) * self._log_step)

    def center(self, bin_index: int) -> float:
        return math.sqrt(self.lower_edge(bin_index) * self.upper_edge(bin_index))


def calculate_profile(
    histogram: dict[int, float],
    binner: LogPriceBinner,
    *,
    value_area_fraction: float = DEFAULT_VALUE_AREA_FRACTION,
) -> VolumeProfileLevels:
    if not 0 < value_area_fraction <= 1:
        raise ValueError("value_area_fraction must lie in (0, 1]")
    if any(not math.isfinite(volume) or volume < 0 for volume in histogram.values()):
        raise ValueError("Histogram volumes must be non-negative and finite")
    positive = {
        int(bin_index): float(volume) for bin_index, volume in histogram.items() if volume > 0
    }
    if not positive:
        raise ValueError("Cannot calculate a Volume Profile from an empty histogram")

    max_volume = max(positive.values())
    poc_bin = min(bin_index for bin_index, volume in positive.items() if volume == max_volume)
    target = value_area_fraction * sum(positive.values())
    accumulated = positive[poc_bin]
    low_bin = high_bin = poc_bin
    min_bin = min(positive)
    max_bin = max(positive)

    while accumulated < target and (low_bin > min_bin or high_bin < max_bin):
        left_volume = positive.get(low_bin - 1, 0.0) if low_bin > min_bin else -1.0
        right_volume = positive.get(high_bin + 1, 0.0) if high_bin < max_bin else -1.0
        if left_volume >= right_volume:
            low_bin -= 1
            accumulated += max(left_volume, 0.0)
        else:
            high_bin += 1
            accumulated += max(right_volume, 0.0)

    return VolumeProfileLevels(
        poc=binner.center(poc_bin),
        vah=binner.upper_edge(high_bin),
        val=binner.lower_edge(low_bin),
    )


def build_hourly_histogram(
    archive_path: Path,
    binner: LogPriceBinner,
    *,
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    accumulated: dict[tuple[pd.Timestamp, int], list[float]] = {}
    for chunk in iter_agg_trade_chunks(archive_path, chunksize=chunksize):
        hours = chunk["timestamp"].dt.floor("1h")
        bins = binner.indices(chunk["price"].to_numpy(dtype=np.float64))
        grouped = (
            pd.DataFrame(
                {
                    "hour": hours.to_numpy(),
                    "bin_index": bins,
                    "base_volume": chunk["quantity"].to_numpy(dtype=np.float64),
                    "quote_volume": chunk["quote_volume"].to_numpy(dtype=np.float64),
                    "trade_count": np.ones(len(chunk), dtype=np.int64),
                }
            )
            .groupby(["hour", "bin_index"], sort=False, as_index=False)
            .agg(
                base_volume=("base_volume", "sum"),
                quote_volume=("quote_volume", "sum"),
                trade_count=("trade_count", "sum"),
            )
        )
        for row in grouped.itertuples(index=False):
            key = (pd.Timestamp(row.hour), int(row.bin_index))
            totals = accumulated.setdefault(key, [0.0, 0.0, 0.0])
            totals[0] += float(row.base_volume)
            totals[1] += float(row.quote_volume)
            totals[2] += int(row.trade_count)

    rows = [
        {
            "hour": hour,
            "bin_index": bin_index,
            "base_volume": totals[0],
            "quote_volume": totals[1],
            "trade_count": int(totals[2]),
        }
        for (hour, bin_index), totals in accumulated.items()
    ]
    if not rows:
        return pd.DataFrame(
            columns=["hour", "bin_index", "base_volume", "quote_volume", "trade_count"]
        )
    return (
        pd.DataFrame(rows).sort_values(["hour", "bin_index"], kind="stable").reset_index(drop=True)
    )


class RollingVolumeProfile:
    def __init__(
        self,
        binner: LogPriceBinner,
        *,
        windows: tuple[int, ...] = DEFAULT_WINDOWS,
        value_area_fraction: float = DEFAULT_VALUE_AREA_FRACTION,
    ) -> None:
        if not windows or any(window <= 0 for window in windows):
            raise ValueError("All rolling windows must be positive")
        if len(set(windows)) != len(windows):
            raise ValueError("Rolling windows must be unique")
        self.binner = binner
        self.windows = tuple(sorted(windows))
        self.value_area_fraction = value_area_fraction
        self._queues: dict[int, deque[dict[int, float]]] = {
            window: deque() for window in self.windows
        }
        self._histograms: dict[int, dict[int, float]] = {
            window: defaultdict(float) for window in self.windows
        }

    def update(self, hourly_histogram: dict[int, float]) -> dict[str, float]:
        result: dict[str, float] = {}
        clean_hour = {
            int(bin_index): float(volume)
            for bin_index, volume in hourly_histogram.items()
            if volume > 0 and math.isfinite(volume)
        }
        for window in self.windows:
            queue = self._queues[window]
            running = self._histograms[window]
            queue.append(clean_hour)
            for bin_index, volume in clean_hour.items():
                running[bin_index] += volume

            if len(queue) > window:
                expired = queue.popleft()
                for bin_index, volume in expired.items():
                    remaining = running[bin_index] - volume
                    if remaining <= max(abs(running[bin_index]), abs(volume), 1.0) * 1e-12:
                        running.pop(bin_index, None)
                    else:
                        running[bin_index] = remaining

            if len(queue) < window or not running:
                result.update(
                    {
                        f"vp_poc_{window}h": math.nan,
                        f"vp_vah_{window}h": math.nan,
                        f"vp_val_{window}h": math.nan,
                    }
                )
                continue

            levels = calculate_profile(
                running,
                self.binner,
                value_area_fraction=self.value_area_fraction,
            )
            result.update(
                {
                    f"vp_poc_{window}h": levels.poc,
                    f"vp_vah_{window}h": levels.vah,
                    f"vp_val_{window}h": levels.val,
                }
            )
        return result


def build_rolling_profiles(
    hourly_histogram: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    binner: LogPriceBinner,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    value_area_fraction: float = DEFAULT_VALUE_AREA_FRACTION,
) -> pd.DataFrame:
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("Profile boundaries must be timezone-aware")
    if start >= end:
        raise ValueError("Profile start must precede end")

    by_hour: dict[pd.Timestamp, dict[int, float]] = defaultdict(dict)
    values = hourly_histogram[["hour", "bin_index", "base_volume"]]
    for hour, bin_index, base_volume in values.itertuples(index=False, name=None):
        hour_histogram = by_hour[pd.Timestamp(hour)]
        hour_histogram[int(bin_index)] = hour_histogram.get(int(bin_index), 0.0) + float(
            base_volume
        )

    engine = RollingVolumeProfile(
        binner,
        windows=windows,
        value_area_fraction=value_area_fraction,
    )
    rows: list[dict[str, float | pd.Timestamp]] = []
    for hour in pd.date_range(start, end, freq="1h", inclusive="left"):
        row: dict[str, float | pd.Timestamp] = {"open_time": hour}
        row.update(engine.update(by_hour.get(hour, {})))
        rows.append(row)
    return pd.DataFrame(rows).set_index("open_time")


def _validate_consecutive_archives(paths: list[Path]) -> tuple[str, list[tuple[Path, int, int]]]:
    parsed = [(path, *parse_archive_name(path)[1:]) for path in sorted(paths)]
    symbols = {parse_archive_name(path)[0] for path in paths}
    if len(symbols) != 1:
        raise ValueError(f"Expected archives for one symbol, got {sorted(symbols)}")
    periods = [pd.Period(year=year, month=month, freq="M") for _, year, month in parsed]
    if len(set(periods)) != len(periods):
        raise ValueError("Duplicate monthly aggTrades archives")
    for previous, current in zip(periods, periods[1:], strict=False):
        if current != previous + 1:
            raise ValueError(f"Missing aggTrades archive between {previous} and {current}")
    return symbols.pop(), parsed


def build_profiles_for_archives(
    archive_paths: list[Path],
    *,
    interim_dir: Path,
    output_path: Path,
    bin_bps: float = DEFAULT_BIN_BPS,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    value_area_fraction: float = DEFAULT_VALUE_AREA_FRACTION,
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    if not archive_paths:
        raise ValueError("No aggTrades archives provided")
    symbol, parsed = _validate_consecutive_archives(archive_paths)
    binner = LogPriceBinner(bin_bps=bin_bps)
    engine = RollingVolumeProfile(
        binner,
        windows=windows,
        value_area_fraction=value_area_fraction,
    )
    rows: list[dict[str, float | pd.Timestamp]] = []
    hours_without_trades: dict[str, int] = {}
    symbol_interim = interim_dir / symbol
    symbol_interim.mkdir(parents=True, exist_ok=True)

    for archive_path, year, month in parsed:
        logger.info("Building hourly aggTrades histogram: %s", archive_path.name)
        hourly = build_hourly_histogram(archive_path, binner, chunksize=chunksize)
        month_start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
        month_end = month_start + pd.offsets.MonthBegin(1)
        expected_hours = pd.date_range(month_start, month_end, freq="1h", inclusive="left")
        if hourly.empty:
            raise ValueError(f"Archive {archive_path.name} contains no aggTrades")
        observed_hours = pd.DatetimeIndex(hourly["hour"].drop_duplicates())
        missing_hours = expected_hours.difference(observed_hours)
        if len(missing_hours) > 0:
            month_key = f"{year}-{month:02d}"
            hours_without_trades[month_key] = len(missing_hours)
            logger.warning(
                "Archive %s has %d hour(s) without trades; first is %s. "
                "Processing them as empty hourly histograms.",
                archive_path.name,
                len(missing_hours),
                missing_hours[0],
            )
        interim_path = symbol_interim / f"{year}-{month:02d}-{bin_bps:g}bps.parquet"
        hourly.to_parquet(interim_path, index=False)
        grouped = {
            cast(pd.Timestamp, hour): dict(
                zip(group["bin_index"], group["base_volume"], strict=True)
            )
            for hour, group in hourly.groupby("hour", sort=False)
        }
        for hour in pd.date_range(month_start, month_end, freq="1h", inclusive="left"):
            row: dict[str, float | pd.Timestamp] = {"open_time": hour}
            row.update(engine.update(grouped.get(hour, {})))
            rows.append(row)

    result = pd.DataFrame(rows).set_index("open_time")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path)
    metadata = {
        "symbol": symbol,
        "binning": "log_price",
        "bin_bps": bin_bps,
        "anchor": binner.anchor,
        "value_area_fraction": value_area_fraction,
        "windows_hours": list(windows),
        "volume_weight": "base_quantity",
        "row_semantics": "open_time=t uses trades in [t+1h-window,t+1h)",
        "hours_without_trades": hours_without_trades,
    }
    with output_path.with_suffix(".metadata.json").open("w", encoding="utf-8") as file_handle:
        json.dump(metadata, file_handle, separators=(",", ":"), sort_keys=True)
    logger.info("Saved Volume Profile for %s: %s", symbol, output_path)
    return result


def add_volume_profile_features(
    df: pd.DataFrame,
    profiles: pd.DataFrame,
    *,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex) or not isinstance(
        profiles.index, pd.DatetimeIndex
    ):
        raise ValueError("Klines and Volume Profile must use DatetimeIndex")
    if df.index.tz is None or profiles.index.tz is None:
        raise ValueError("Klines and Volume Profile indexes must be timezone-aware")

    raw_columns = [f"vp_{level}_{window}h" for window in windows for level in ("poc", "vah", "val")]
    missing = [column for column in raw_columns if column not in profiles.columns]
    if missing:
        raise ValueError(f"Volume Profile is missing columns: {missing}")
    result = df.join(profiles[raw_columns], how="left", validate="one_to_one")

    for window in windows:
        poc = result[f"vp_poc_{window}h"]
        vah = result[f"vp_vah_{window}h"]
        val = result[f"vp_val_{window}h"]
        close = result["close"]
        width = vah - val
        prefix = f"vp_{window}h"
        result[f"{prefix}_dist_poc_pct"] = (close - poc) / close
        result[f"{prefix}_dist_vah_pct"] = (close - vah) / close
        result[f"{prefix}_dist_val_pct"] = (close - val) / close
        result[f"{prefix}_va_width_pct"] = width / close

        position = (close - val) / width.where(width != 0)
        degenerate = width == 0
        position = position.mask(degenerate & (close == val), 0.5)
        position = position.mask(degenerate & (close < val), -0.5)
        position = position.mask(degenerate & (close > vah), 1.5)
        result[f"{prefix}_position"] = position

    result = result.drop(columns=raw_columns)
    feature_columns = [column for column in result.columns if column.startswith("vp_")]
    finite = np.isfinite(result[feature_columns].to_numpy(dtype=np.float64))
    invalid_rows = ~finite.all(axis=1)
    return result.loc[~invalid_rows].copy()
