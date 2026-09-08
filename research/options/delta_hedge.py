"""Delta-hedged straddle accounting for Deribit inverse options.

Every monetary field is USD and carries a `_usd` suffix; every quantity of the underlying is
BTC and carries a `_btc` suffix. Deltas are dimensionless.

One contract is written on one BTC, so with `r = 0` the USD value of a leg is Black-76 on the
forward and its USD delta is the forward delta `dV_usd/dF_usd` returned by
`deribit_pricing.greeks`. That derivative is dimensionless, and because one contract covers
one BTC it is numerically also the BTC quantity that neutralises the leg.

Which price does what - these are four different prices and the module keeps them apart:

    quote.index_usd       numeraire only. Deribit quotes option prices as a fraction of one
                          BTC, so turning a premium into USD needs the exchange's own index.
                          Defaults to `spot_usd`, which is an approximation worth a few basis
                          points; supply the real index when it is available.
    quote.spot_usd        the price at which the hedge is actually executed, and therefore the
                          only price the hedge marks against. Never used to value an option.
    forward_usd           recovered from put-call parity at each point, so it comes from the
                          option market itself rather than from the hedge venue. Used for
                          Black-76 pricing, implied volatility and the delta.
    settlement_usd        the exchange's official delivery price. Used for the terminal payoff
                          and the delivery fee, and for nothing else.

The hedge is held in spot BTC while the delta is taken with respect to the forward, so
`dF/dS ~= 1` is assumed. Each point records its realised `basis` so the size of that
approximation stays visible instead of being assumed away.

Prices that were never observed are never invented. A rebalance point whose legs cannot be
priced from a real trade within the allowed staleness is marked `missing`, and the hedge is
carried unchanged - the run reports how many such points occurred.

Scope of what this module has been shown to do. Run over the 27 free-data Deribit contracts
that met the density thresholds, the observed results are consistent with the expected
economic mechanics of a delta-hedged straddle. That is a statement about mechanics only: the
sample is illustrative rather than an inference sample, so nothing here supports a claim about
profitability, and no result from it is statistically established. See `docs/decisions.md`.
"""

from dataclasses import dataclass, field
from datetime import datetime

from research.options.deribit_pricing import forward_from_parity, greeks, implied_volatility

OBSERVED = "observed"
SYNTHETIC = "synthetic"
MISSING = "missing"

SECONDS_PER_YEAR = 365.0 * 24 * 3600


@dataclass(frozen=True)
class CostAssumptions:
    """Costs that free Deribit history does NOT contain and that are therefore assumed.

    `option_half_spread_pct_of_premium` is transferred from the Binance EOHSummary calibration
    (ATM, 8-14 days: 3.1 percent of premium round trip). Free chart data carries trades only -
    no bid/ask - so entering "at ask" is a modelled markup, not an observation.

    The fee model follows Deribit's published schedule: an option fee of 0.03 percent of the
    underlying capped at 12.5 percent of that leg's premium, and a delivery fee of 0.015
    percent of the underlying charged only on a leg that expires in the money, capped at 12.5
    percent of that leg's intrinsic value. Both are modelled from the schedule rather than
    measured from data, so they are assumptions like the spread.
    """

    option_half_spread_pct_of_premium: float = 0.0155
    option_fee_pct_of_underlying: float = 0.0003
    option_fee_cap_pct_of_premium: float = 0.125
    delivery_fee_pct_of_underlying: float = 0.00015
    hedge_cost_bps_per_side: float = 15.0


def option_fee_usd(
    leg_value_usd: float,
    underlying_usd: float,
    costs: CostAssumptions,
    *,
    delivery: bool = False,
) -> float:
    """Fee for one leg: a rate on the underlying, capped at a share of that leg's own value.

    `leg_value_usd` is the leg's premium on entry and its intrinsic value at delivery. A leg
    worth nothing costs nothing, which is what makes an out-of-the-money expiry free.
    """
    rate = costs.delivery_fee_pct_of_underlying if delivery else costs.option_fee_pct_of_underlying
    return min(rate * underlying_usd, costs.option_fee_cap_pct_of_premium * leg_value_usd)


@dataclass(frozen=True)
class Quote:
    """One rebalance observation.

    `call_price_btc` / `put_price_btc` are Deribit prices, quoted as a fraction of one BTC.
    `age_h` is how stale the underlying trade is; 0 means it happened in the same hour.
    """

    timestamp: datetime
    spot_usd: float
    call_price_btc: float | None
    put_price_btc: float | None
    call_age_h: int | None = None
    put_age_h: int | None = None
    source: str = OBSERVED
    index_usd: float | None = None

    @property
    def numeraire_usd(self) -> float:
        """USD price of one BTC used to value premiums. Falls back to the hedge venue."""
        return self.index_usd if self.index_usd is not None else self.spot_usd


@dataclass(frozen=True)
class HedgePoint:
    timestamp: datetime
    spot_usd: float
    source: str
    forward_usd: float | None = None
    basis: float | None = None
    call_iv: float | None = None
    put_iv: float | None = None
    option_delta: float | None = None
    hedge_before_btc: float = 0.0
    portfolio_delta_before: float | None = None
    hedge_after_btc: float = 0.0
    portfolio_delta_after: float | None = None
    hedge_trade_btc: float = 0.0
    hedge_cost_usd: float = 0.0
    hedge_pnl_usd: float = 0.0


@dataclass(frozen=True)
class StraddleRun:
    strike_usd: float
    expiry: datetime
    settlement_usd: float
    entry_premium_usd: float
    entry_spread_usd: float
    entry_fee_usd: float
    call_pnl_usd: float
    put_pnl_usd: float
    hedge_pnl_usd: float
    hedge_cost_usd: float
    hedge_unwind_cost_usd: float
    delivery_fee_usd: float
    total_pnl_usd: float
    points: list[HedgePoint] = field(default_factory=list)

    @property
    def missing_points(self) -> int:
        return sum(1 for point in self.points if point.source == MISSING)

    @property
    def synthetic_points(self) -> int:
        return sum(1 for point in self.points if point.source == SYNTHETIC)

    @property
    def max_abs_delta_after_hedge(self) -> float:
        residuals = [abs(point.portfolio_delta_after) for point in self.points
                     if point.portfolio_delta_after is not None]
        return max(residuals) if residuals else 0.0

    def accounting_residual(self) -> float:
        """Total minus the sum of its parts. Must be zero up to floating point."""
        parts = (self.call_pnl_usd + self.put_pnl_usd + self.hedge_pnl_usd
                 - self.entry_spread_usd - self.entry_fee_usd
                 - self.hedge_cost_usd - self.hedge_unwind_cost_usd - self.delivery_fee_usd)
        return self.total_pnl_usd - parts


def _price_legs(quote: Quote, strike_usd: float, tte_years: float):
    """Forward, IVs and the straddle's forward delta from one pair. None when unusable."""
    if quote.call_price_btc is None or quote.put_price_btc is None or tte_years <= 0:
        return None
    forward_usd = forward_from_parity(quote.call_price_btc, quote.put_price_btc, strike_usd)
    if forward_usd is None:
        return None
    call_iv = implied_volatility(quote.call_price_btc, forward_usd, strike_usd, tte_years, True)
    put_iv = implied_volatility(quote.put_price_btc, forward_usd, strike_usd, tte_years, False)
    if call_iv is None or put_iv is None:
        return None
    call_delta = greeks(forward_usd, strike_usd, tte_years, call_iv, True)["delta"]
    put_delta = greeks(forward_usd, strike_usd, tte_years, put_iv, False)["delta"]
    return forward_usd, call_iv, put_iv, call_delta + put_delta


def run_delta_hedged_straddle(
    quotes: list[Quote],
    strike_usd: float,
    expiry: datetime,
    settlement_usd: float,
    costs: CostAssumptions | None = None,
) -> StraddleRun:
    """Buy one ATM straddle at `quotes[0]`, delta hedge at each later quote, settle at expiry.

    The hedge is rebalanced only where both legs price. Where they do not, the previous hedge
    is carried and the point is flagged - no price is imputed.
    """
    costs = costs or CostAssumptions()
    if len(quotes) < 2:
        raise ValueError("Need an entry quote and at least one later quote")

    entry = quotes[0]
    tte_entry = (expiry - entry.timestamp).total_seconds() / SECONDS_PER_YEAR
    if _price_legs(entry, strike_usd, tte_entry) is None:
        raise ValueError("Entry quote must price both legs")

    # premiums are converted at the option venue's numeraire, not at the hedge venue's price
    call_entry_usd = entry.call_price_btc * entry.numeraire_usd
    put_entry_usd = entry.put_price_btc * entry.numeraire_usd
    entry_premium_usd = call_entry_usd + put_entry_usd
    entry_spread_usd = entry_premium_usd * costs.option_half_spread_pct_of_premium
    # each leg is charged on its own notional and capped against its own premium
    entry_fee_usd = (option_fee_usd(call_entry_usd, entry.numeraire_usd, costs)
                     + option_fee_usd(put_entry_usd, entry.numeraire_usd, costs))

    hedge_btc = 0.0
    hedge_pnl_usd = 0.0
    hedge_cost_usd = 0.0
    prev_spot_usd = entry.spot_usd
    points: list[HedgePoint] = []

    for index, quote in enumerate(quotes):
        tte = (expiry - quote.timestamp).total_seconds() / SECONDS_PER_YEAR
        interval_pnl_usd = hedge_btc * (quote.spot_usd - prev_spot_usd) if index > 0 else 0.0
        hedge_pnl_usd += interval_pnl_usd

        priced = None if quote.source == MISSING else _price_legs(quote, strike_usd, tte)
        if priced is None:
            points.append(HedgePoint(
                timestamp=quote.timestamp, spot_usd=quote.spot_usd, source=MISSING,
                hedge_before_btc=hedge_btc, hedge_after_btc=hedge_btc,
                hedge_pnl_usd=interval_pnl_usd,
            ))
            prev_spot_usd = quote.spot_usd
            continue

        forward_usd, call_iv, put_iv, option_delta = priced
        target_btc = -option_delta
        trade_btc = target_btc - hedge_btc
        cost_usd = abs(trade_btc) * quote.spot_usd * costs.hedge_cost_bps_per_side / 10_000.0
        hedge_cost_usd += cost_usd

        points.append(HedgePoint(
            timestamp=quote.timestamp, spot_usd=quote.spot_usd, source=quote.source,
            forward_usd=forward_usd, basis=forward_usd / quote.spot_usd - 1.0,
            call_iv=call_iv, put_iv=put_iv, option_delta=option_delta,
            hedge_before_btc=hedge_btc, portfolio_delta_before=option_delta + hedge_btc,
            hedge_after_btc=target_btc, portfolio_delta_after=option_delta + target_btc,
            hedge_trade_btc=trade_btc, hedge_cost_usd=cost_usd,
            hedge_pnl_usd=interval_pnl_usd,
        ))
        hedge_btc = target_btc
        prev_spot_usd = quote.spot_usd

    # The straddle turns into cash at expiry, so the hedge must be closed there too. Its
    # mark-to-market is already accrued interval by interval; what is left is the cost of
    # trading out of it.
    unwind_cost_usd = (abs(hedge_btc) * quotes[-1].spot_usd
                       * costs.hedge_cost_bps_per_side / 10_000.0)

    call_payoff_usd = max(settlement_usd - strike_usd, 0.0)
    put_payoff_usd = max(strike_usd - settlement_usd, 0.0)
    call_pnl_usd = call_payoff_usd - call_entry_usd
    put_pnl_usd = put_payoff_usd - put_entry_usd
    # only a leg that finishes in the money is delivered, and a straddle has exactly one
    delivery_fee_usd = (option_fee_usd(call_payoff_usd, settlement_usd, costs, delivery=True)
                        + option_fee_usd(put_payoff_usd, settlement_usd, costs, delivery=True))

    total_pnl_usd = (call_pnl_usd + put_pnl_usd + hedge_pnl_usd
                     - entry_spread_usd - entry_fee_usd
                     - hedge_cost_usd - unwind_cost_usd - delivery_fee_usd)

    return StraddleRun(
        strike_usd=strike_usd, expiry=expiry, settlement_usd=settlement_usd,
        entry_premium_usd=entry_premium_usd, entry_spread_usd=entry_spread_usd,
        entry_fee_usd=entry_fee_usd, call_pnl_usd=call_pnl_usd, put_pnl_usd=put_pnl_usd,
        hedge_pnl_usd=hedge_pnl_usd, hedge_cost_usd=hedge_cost_usd,
        hedge_unwind_cost_usd=unwind_cost_usd, delivery_fee_usd=delivery_fee_usd,
        total_pnl_usd=total_pnl_usd, points=points,
    )
