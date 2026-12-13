"""Tests for point-in-time USDT spot universe selection."""

import pandas as pd

from quant.nat import not_nat
from quant.universe import DAY, EXCLUDED_BASES, mechanical_exclusion, membership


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
    assert mechanical_exclusion("USDCUSDT") == "stablecoin"
    assert mechanical_exclusion("EURUSDT") == "fiat"
    assert mechanical_exclusion("WBTCUSDT") == "wrapped_or_staked_duplicate"
    assert mechanical_exclusion("BTCUSDT") == ""
    assert {"USDC", "EUR", "WBTC"} <= EXCLUDED_BASES
