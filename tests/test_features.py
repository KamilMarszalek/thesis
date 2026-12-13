"""Tests for causal 22-channel TCN feature engineering and sequence packing."""

import numpy as np
import pandas as pd

from quant.features import (
    DAY,
    FEATURES,
    FIELDS,
    HOUR,
    MACRO_FIELDS,
    SEQUENCE_LENGTH,
    SPOT_CHANNELS,
    TCNFrames,
    compute_tcn_features,
    feature_span,
)
from quant.nat import not_nat


def _synthetic_frames(origins: tuple[pd.Timestamp, ...], n_symbols: int = 24) -> TCNFrames:
    rng = np.random.default_rng(11)
    span = feature_span(origins)
    symbols = tuple(f"S{i:02d}USDT" for i in range(n_symbols))
    rosters = dict.fromkeys(span.roster_days, symbols)
    spot = {}
    daily_volume = {}
    for symbol in symbols:
        close = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, len(span.hourly))))
        spot[symbol] = pd.DataFrame(
            {
                "open": close,
                "high": close * 1.003,
                "low": close * 0.997,
                "close": close,
                "quote_volume": rng.uniform(1e5, 5e6, len(span.hourly)),
                "trades_count": rng.uniform(50.0, 2000.0, len(span.hourly)),
            },
            index=span.hourly,
        )[FIELDS]
        daily_volume[symbol] = pd.Series(
            rng.uniform(5e6, 5e7, len(span.days)), index=span.days, dtype="float64"
        )

    btc = pd.DataFrame(
        {
            MACRO_FIELDS[0][0]: rng.uniform(1e9, 2e9, len(span.macro_hours)),
            MACRO_FIELDS[0][1]: rng.uniform(0.8, 1.4, len(span.macro_hours)),
            MACRO_FIELDS[0][2]: rng.uniform(0.9, 1.3, len(span.macro_hours)),
            MACRO_FIELDS[0][3]: rng.uniform(0.7, 1.3, len(span.macro_hours)),
        },
        index=span.macro_hours,
    )
    eth = pd.DataFrame(
        {
            MACRO_FIELDS[1][0]: rng.uniform(5e8, 1e9, len(span.macro_hours)),
            MACRO_FIELDS[1][1]: rng.uniform(0.8, 1.4, len(span.macro_hours)),
        },
        index=span.macro_hours,
    )
    return TCNFrames(rosters=rosters, spot=spot, daily_volume=daily_volume, btc=btc, eth=eth)


def test_compute_tcn_features_packs_float32_windows_and_is_causal():
    t0 = not_nat(pd.Timestamp("2026-03-10 00:00", tz="UTC"))
    origins = (t0, t0 + HOUR, t0 + 2 * HOUR)
    frames = _synthetic_frames(origins)
    result = compute_tcn_features(frames, origins)

    assert len(result.windows) == 3
    assert list(result.ranks.columns) == ["timestamp", "symbol", *SPOT_CHANNELS]
    for window, origin in zip(result.windows, origins, strict=True):
        assert window.origin == origin
        assert len(window.symbols) == len(window.members) == 24
        assert window.values.shape == (24, len(FEATURES), SEQUENCE_LENGTH)
        assert window.values.dtype == np.dtype("<f4")
        assert np.isfinite(window.values).all()
        assert not window.values.flags.writeable

    # Causality: modifying future bars after t0 must not change the window at t0.
    mutated_spot = {k: v.copy() for k, v in frames.spot.items()}
    for df in mutated_spot.values():
        df.loc[df.index > t0, "close"] *= 5.0
    mutated_frames = TCNFrames(
        rosters=frames.rosters,
        spot=mutated_spot,
        daily_volume=frames.daily_volume,
        btc=frames.btc,
        eth=frames.eth,
    )
    mutated = compute_tcn_features(mutated_frames, origins)
    assert np.array_equal(
        result.windows[0].values.view(np.uint32), mutated.windows[0].values.view(np.uint32)
    )


def test_incomplete_spot_window_excludes_only_affected_symbol():
    t0 = not_nat(pd.Timestamp("2026-03-10 00:00", tz="UTC"))
    frames = _synthetic_frames((t0,))
    broken = {k: v.copy() for k, v in frames.spot.items()}
    broken["S00USDT"].loc[t0 - 3 * HOUR, "close"] = np.nan
    reduced = TCNFrames(
        rosters=frames.rosters,
        spot=broken,
        daily_volume={
            k: v.loc[v.index < t0.floor("D") + DAY] for k, v in frames.daily_volume.items()
        },
        btc=frames.btc,
        eth=frames.eth,
    )
    out = compute_tcn_features(reduced, (t0,))
    assert "S00USDT" in out.windows[0].members
    assert "S00USDT" not in out.windows[0].symbols
    assert len(out.windows[0].symbols) == 23
