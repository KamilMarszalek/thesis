"""Tests for point-in-time USDT spot universe selection."""

import pandas as pd

from quant.nat import not_nat
from quant.universe import (
    DAY,
    EXCLUDED_BASES,
    TOKENIZED_EQUITY_BASES,
    mechanical_exclusion,
    membership,
)


def _daily(symbol: str, first_day: pd.Timestamp, days: int, volume: float) -> pd.DataFrame:
    dates = pd.date_range(first_day, periods=days, freq="D", tz="UTC")
    return pd.DataFrame({"date": dates, "symbol": symbol, "close": 1.0, "quote_volume": volume})


def test_membership_applies_liquidity_age_static_and_causal_leveraged_rules():
    start = not_nat(pd.Timestamp("2025-01-01", tz="UTC"))
    daily = pd.concat(
        [
            _daily("AAAUSDT", start, 200, 6e6),
            _daily("BBBUSDT", start, 200, 4e6),  # below 5M USDT floor
            _daily("USDCUSDT", start, 200, 9e9),  # stablecoin
            _daily("XUPUSDT", start, 200, 7e6),
            _daily("XDOWNUSDT", start + 150 * DAY, 50, 7e6),  # leveraged pair known later
            _daily("NEWUSDT", start + 150 * DAY, 50, 7e6),  # too young
        ],
        ignore_index=True,
    )
    members = membership(daily, start + 200 * DAY)
    grouped = {d: set(g.symbol) for d, g in members.groupby("date")}

    def on(day: int) -> set[str]:
        return grouped.get(start + day * DAY, set())

    assert on(90) == set()  # day D uses bars through D - 1 (89 days of age)
    assert on(91) == {"AAAUSDT", "XUPUSDT"}
    assert on(150) == {"AAAUSDT", "XUPUSDT"}
    assert on(151) == {"AAAUSDT"}  # both leveraged sides have closed bars
    assert members.date.max() == start + 200 * DAY
    assert (members.date <= start + 200 * DAY).all()

    with_future = pd.concat(
        [daily, _daily("AAAUSDT", start + 200 * DAY, 5, 1.0)], ignore_index=True
    )
    assert membership(with_future, start + 200 * DAY).equals(members)


def test_static_exclusions_cover_stables_fiat_and_wrapped():
    for symbol in ("USDCUSDT", "UUSDT", "RWUSDUSDT", "KGSTUSDT", "BKRWUSDT"):
        assert mechanical_exclusion(symbol) == "stablecoin"
    assert mechanical_exclusion("EURUSDT") == "fiat"
    for symbol in ("WBTCUSDT", "WBETHUSDT", "BNSOLUSDT"):
        assert mechanical_exclusion(symbol) == "wrapped_or_staked_duplicate"
    # Native and rebranded crypto tokens must remain eligible.
    for symbol in ("BTCUSDT", "SOLUSDT", "FRAXUSDT", "GRAMUSDT", "JUPUSDT", "SYRUPUSDT"):
        assert mechanical_exclusion(symbol) == ""
    assert {"USDC", "U", "RWUSD", "KGST", "BKRW", "EUR", "WBTC", "BNSOL"} <= EXCLUDED_BASES


def test_bare_leveraged_pair_and_trend_exclusions():
    from quant.signals.trend import _spot_roster

    start = not_nat(pd.Timestamp("2025-01-01", tz="UTC"))
    daily = pd.concat(
        [
            _daily("AAAUSDT", start, 200, 6e6),
            _daily("UUSDT", start, 200, 5e7),
            _daily("BNSOLUSDT", start, 200, 5e7),
            _daily("FRAXUSDT", start, 200, 6e6),
            _daily("BULLUSDT", start, 200, 7e6),
            _daily("BEARUSDT", start + 120 * DAY, 80, 7e6),
        ],
        ignore_index=True,
    )
    members = membership(daily, start + 200 * DAY)
    grouped = {d: set(g.symbol) for d, g in members.groupby("date")}
    assert grouped[start + 91 * DAY] == {"AAAUSDT", "FRAXUSDT", "BULLUSDT"}
    assert grouped[start + 120 * DAY] == {"AAAUSDT", "FRAXUSDT", "BULLUSDT"}
    assert grouped[start + 121 * DAY] == {"AAAUSDT", "FRAXUSDT"}
    # Prefix invariance: adding future bars after decision_through cannot alter past membership.
    extended = pd.concat([daily, _daily("AAAUSDT", start + 200 * DAY, 5, 1.0)], ignore_index=True)
    assert membership(extended, start + 120 * DAY).equals(membership(daily, start + 120 * DAY))

    trend_roster = _spot_roster(
        pd.Index(
            [
                "BTCUSDT",
                "FRAXUSDT",
                "JUPUSDT",
                "UUSDT",
                "RWUSDUSDT",
                "KGSTUSDT",
                "BNSOLUSDT",
                "BULLUSDT",
                "BEARUSDT",
            ]
        )
    )
    # The valuation roster retains the pair for exits. Only membership excludes it.
    assert trend_roster == ["BEARUSDT", "BTCUSDT", "BULLUSDT", "FRAXUSDT", "JUPUSDT"]


def test_tokenized_equity_and_etf_exclusions_preserve_crypto_and_gold():
    from quant.signals.trend import _spot_roster

    tokenized_samples = (
        "NVDABUSDT",
        "GOOGLBUSDT",
        "MSTRBUSDT",
        "CRCLBUSDT",
        "SPCXBUSDT",
        "TENCENTBUSDT",
        "SKHYBUSDT",
        "BBBUSDT",
        "QQQBUSDT",
        "SPYBUSDT",
        "SOXXBUSDT",
        "SOXLBUSDT",
        "SOXSBUSDT",
        "KORUBUSDT",
        "TQQQBUSDT",
        "SQQQBUSDT",
        "TMFBUSDT",
        "UVXYBUSDT",
        "IBITBUSDT",
    )
    for symbol in tokenized_samples:
        assert mechanical_exclusion(symbol) == "tokenized_equity"
        assert symbol[:-4] in TOKENIZED_EQUITY_BASES
        assert symbol[:-4] in EXCLUDED_BASES

    # Regular crypto (including *B and stripped-B neighbors) and gold tokens must stay eligible.
    preserved_samples = (
        "BNBUSDT",
        "SHIBUSDT",
        "ARBUSDT",
        "CKBUSDT",
        "TRBUSDT",
        "DGBUSDT",
        "BBUSDT",
        "QNTUSDT",
        "STXUSDT",
        "PAXGUSDT",
        "XAUTUSDT",
        "FRAXUSDT",
        "GRAMUSDT",
    )
    for symbol in preserved_samples:
        assert mechanical_exclusion(symbol) == ""
        assert symbol[:-4] not in EXCLUDED_BASES

    start = not_nat(pd.Timestamp("2026-06-01", tz="UTC"))
    daily = pd.concat(
        [
            _daily("BTCUSDT", start, 150, 5e8),
            _daily("BNBUSDT", start, 150, 1e8),
            _daily("PAXGUSDT", start, 150, 3e7),
            _daily("XAUTUSDT", start, 150, 2e7),
            _daily("NVDABUSDT", start, 150, 5e7),
            _daily("QQQBUSDT", start, 150, 4e7),
            _daily("SOXLBUSDT", start, 150, 4e7),
            _daily("SOXSBUSDT", start, 150, 4e7),
            _daily("IBITBUSDT", start, 150, 4e7),
        ],
        ignore_index=True,
    )
    cutoff = start + 120 * DAY
    members = membership(daily, cutoff)
    assert set(members.symbol) == {"BTCUSDT", "BNBUSDT", "PAXGUSDT", "XAUTUSDT"}
    # Prefix invariance with tokenized equities present.
    extended = pd.concat([daily, _daily("NVDABUSDT", start + 150 * DAY, 5, 9e8)], ignore_index=True)
    assert membership(extended, cutoff).equals(members)

    trend_roster = _spot_roster(pd.Index([*tokenized_samples, *preserved_samples]))
    assert trend_roster == sorted(preserved_samples)
