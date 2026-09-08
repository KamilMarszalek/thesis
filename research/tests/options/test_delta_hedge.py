import math
from datetime import UTC, datetime, timedelta
from statistics import NormalDist

import pytest

from research.options.delta_hedge import (
    MISSING,
    CostAssumptions,
    Quote,
    option_fee_usd,
    run_delta_hedged_straddle,
)
from research.options.deribit_pricing import black76_price_btc

EXPIRY = datetime(2025, 6, 27, 8, tzinfo=UTC)
STRIKE = 100_000.0
SIGMA = 0.55
NO_COSTS = CostAssumptions(
    option_half_spread_pct_of_premium=0.0,
    option_fee_pct_of_underlying=0.0,
    delivery_fee_pct_of_underlying=0.0,
    hedge_cost_bps_per_side=0.0,
)


def quote_at(days_before: float, spot_usd: float, sigma: float = SIGMA, **kwargs) -> Quote:
    """A quote whose prices are exactly Black-76, so IV inversion round-trips."""
    tte = days_before / 365.0
    # with r = 0 the forward equals the index for this synthetic market
    return Quote(
        timestamp=EXPIRY - timedelta(days=days_before),
        spot_usd=spot_usd,
        call_price_btc=black76_price_btc(spot_usd, STRIKE, tte, sigma, True),
        put_price_btc=black76_price_btc(spot_usd, STRIKE, tte, sigma, False),
        **kwargs,
    )


# --- accounting identity -------------------------------------------------------------


def test_accounting_identity_holds():
    quotes = [quote_at(7, 100_000), quote_at(4, 103_000), quote_at(1, 98_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=101_500.0)
    assert run.accounting_residual() == pytest.approx(0.0, abs=1e-9)


def test_unwind_cost_is_part_of_the_accounting_identity():
    quotes = [quote_at(7, 100_000), quote_at(4, 109_000), quote_at(1, 94_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=94_000.0)
    assert run.hedge_unwind_cost_usd > 0
    assert run.accounting_residual() == pytest.approx(0.0, abs=1e-9)


# --- opening the hedge ---------------------------------------------------------------


def test_hedge_starts_flat_and_is_opened_at_entry():
    quotes = [quote_at(7, 100_000), quote_at(1, 100_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 100_000.0)
    entry_point = run.points[0]
    assert entry_point.hedge_before_btc == 0.0
    assert entry_point.hedge_trade_btc == pytest.approx(entry_point.hedge_after_btc)
    assert entry_point.hedge_after_btc != 0.0
    assert entry_point.hedge_pnl_usd == 0.0        # nothing was held before entry


def test_hedge_opposes_the_option_delta():
    run = run_delta_hedged_straddle([quote_at(7, 108_000), quote_at(1, 108_000)],
                                    STRIKE, EXPIRY, 108_000.0)
    point = run.points[0]
    assert point.option_delta > 0                  # the in-the-money call dominates
    assert point.hedge_after_btc == pytest.approx(-point.option_delta)


# --- successive rebalances -----------------------------------------------------------


def test_every_quote_produces_a_rebalance():
    quotes = [quote_at(days, 100_000 + 2_000 * days) for days in (7, 5, 3, 1)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 106_000.0)
    assert len(run.points) == len(quotes)
    assert all(point.hedge_trade_btc != 0.0 for point in run.points)


def test_portfolio_delta_is_zero_after_every_rebalance():
    quotes = [quote_at(7, 100_000), quote_at(5, 108_000), quote_at(3, 92_000),
              quote_at(1, 104_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=104_000.0)
    assert run.max_abs_delta_after_hedge == pytest.approx(0.0, abs=1e-12)


def test_delta_drifts_away_between_rebalances():
    """Without drift there is nothing for the hedge to correct - the test would be empty."""
    quotes = [quote_at(7, 100_000), quote_at(5, 115_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=115_000.0)
    assert abs(run.points[1].portfolio_delta_before) > 0.3


def test_carried_hedge_is_the_previous_target():
    quotes = [quote_at(7, 100_000), quote_at(4, 106_000), quote_at(1, 97_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 97_000.0)
    for previous, current in zip(run.points, run.points[1:], strict=False):
        assert current.hedge_before_btc == pytest.approx(previous.hedge_after_btc)


def test_atm_straddle_delta_is_small_but_not_exactly_zero():
    """At F = K the straddle delta is 2*N(0.5*sigma*sqrt(T)) - 1, not 0.

    The log-normal drift term leaves a small positive delta, so an ATM straddle needs a hedge
    from the first minute. Pinning the exact value guards the sign convention.
    """
    run = run_delta_hedged_straddle(
        [quote_at(7, STRIKE), quote_at(1, STRIKE)], STRIKE, EXPIRY, settlement_usd=STRIKE
    )
    expected = 2 * NormalDist().cdf(0.5 * SIGMA * math.sqrt(7 / 365)) - 1
    assert run.points[0].option_delta == pytest.approx(expected, abs=1e-9)
    assert 0.0 < run.points[0].option_delta < 0.05


# --- hedge PnL and transaction cost --------------------------------------------------


def test_flat_spot_gives_zero_hedge_pnl():
    quotes = [quote_at(7, 100_000), quote_at(4, 100_000), quote_at(1, 100_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 100_000.0, costs=NO_COSTS)
    assert run.hedge_pnl_usd == pytest.approx(0.0, abs=1e-9)


def test_hedge_pnl_follows_the_carried_position():
    """One rebalance, then a move: PnL must equal the held quantity times the move."""
    quotes = [quote_at(7, 100_000), quote_at(4, 90_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 90_000.0, costs=NO_COSTS)
    held_btc = run.points[0].hedge_after_btc
    assert run.hedge_pnl_usd == pytest.approx(held_btc * (90_000 - 100_000), abs=1e-9)


def test_hedge_cost_is_traded_quantity_times_price_times_rate():
    costs = CostAssumptions(hedge_cost_bps_per_side=20.0)
    quotes = [quote_at(7, 100_000), quote_at(4, 111_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 111_000.0, costs=costs)
    for point in run.points:
        expected = abs(point.hedge_trade_btc) * point.spot_usd * 20.0 / 10_000.0
        assert point.hedge_cost_usd == pytest.approx(expected, abs=1e-9)
    assert run.hedge_cost_usd == pytest.approx(sum(p.hedge_cost_usd for p in run.points))


def test_hedge_cost_scales_with_the_rate():
    quotes = [quote_at(7, 100_000), quote_at(4, 107_000), quote_at(1, 95_000)]
    cheap = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 95_000.0,
                                      costs=CostAssumptions(hedge_cost_bps_per_side=10.0))
    dear = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 95_000.0,
                                     costs=CostAssumptions(hedge_cost_bps_per_side=20.0))
    assert dear.hedge_cost_usd == pytest.approx(2 * cheap.hedge_cost_usd, rel=1e-9)


# --- closing the hedge at expiry -----------------------------------------------------


def test_hedge_is_unwound_at_expiry_and_charged():
    """The straddle becomes cash at expiry, so the hedge has to be traded out of."""
    quotes = [quote_at(7, 100_000), quote_at(1, 112_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=112_000.0)
    held_btc = run.points[-1].hedge_after_btc
    expected = abs(held_btc) * 112_000.0 * CostAssumptions().hedge_cost_bps_per_side / 10_000.0
    assert run.hedge_unwind_cost_usd == pytest.approx(expected, abs=1e-9)
    assert run.hedge_unwind_cost_usd > 0


def test_zero_cost_model_charges_no_unwind():
    quotes = [quote_at(7, 100_000), quote_at(1, 112_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 112_000.0, costs=NO_COSTS)
    assert run.hedge_unwind_cost_usd == 0.0


# --- terminal payoff, both legs, PnL signs -------------------------------------------


def test_call_leg_pays_intrinsic_value_when_settlement_is_above_strike():
    quotes = [quote_at(7, 100_000), quote_at(1, 120_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=120_000.0,
                                    costs=NO_COSTS)
    entry = quotes[0]
    assert run.call_pnl_usd == pytest.approx(
        20_000.0 - entry.call_price_btc * entry.spot_usd, abs=1e-9
    )
    assert run.put_pnl_usd == pytest.approx(-entry.put_price_btc * entry.spot_usd, abs=1e-9)


def test_put_leg_pays_intrinsic_value_when_settlement_is_below_strike():
    quotes = [quote_at(7, 100_000), quote_at(1, 80_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=80_000.0,
                                    costs=NO_COSTS)
    entry = quotes[0]
    assert run.put_pnl_usd == pytest.approx(
        20_000.0 - entry.put_price_btc * entry.spot_usd, abs=1e-9
    )
    assert run.call_pnl_usd == pytest.approx(-entry.call_price_btc * entry.spot_usd, abs=1e-9)


def test_worthless_leg_loses_exactly_its_premium():
    quotes = [quote_at(7, 100_000), quote_at(1, 130_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 130_000.0, costs=NO_COSTS)
    entry = quotes[0]
    assert run.put_pnl_usd < 0
    assert run.put_pnl_usd == pytest.approx(-entry.put_price_btc * entry.spot_usd, abs=1e-9)


def test_option_legs_gain_on_a_large_move_and_lose_without_one():
    """Sign check on the option legs alone, holding the underlying path flat."""
    still = run_delta_hedged_straddle([quote_at(7, 100_000), quote_at(1, 100_000)],
                                      STRIKE, EXPIRY, STRIKE, costs=NO_COSTS)
    moved = run_delta_hedged_straddle([quote_at(7, 100_000), quote_at(1, 100_000)],
                                      STRIKE, EXPIRY, 140_000.0, costs=NO_COSTS)
    assert still.call_pnl_usd + still.put_pnl_usd < 0        # expires at the strike
    assert moved.call_pnl_usd + moved.put_pnl_usd > 0        # a 40 percent move pays


def test_costs_reduce_total_pnl():
    quotes = [quote_at(7, 100_000), quote_at(4, 108_000), quote_at(1, 96_000)]
    free = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 96_000.0, costs=NO_COSTS)
    charged = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 96_000.0)
    assert charged.total_pnl_usd < free.total_pnl_usd
    assert charged.hedge_cost_usd > 0
    assert charged.entry_spread_usd > 0


# --- fees ----------------------------------------------------------------------------


def test_option_fee_is_capped_at_a_share_of_the_leg_value():
    costs = CostAssumptions()
    # a cheap option on an expensive underlying is where the cap binds
    assert option_fee_usd(10.0, 100_000.0, costs) == pytest.approx(1.25)
    # a rich premium leaves the underlying rate binding instead
    assert option_fee_usd(10_000.0, 100_000.0, costs) == pytest.approx(30.0)


def test_entry_fee_is_charged_per_leg_on_its_own_premium():
    quotes = [quote_at(7, 108_000), quote_at(1, 108_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, 108_000.0)
    entry, costs = quotes[0], CostAssumptions()
    call_usd = entry.call_price_btc * entry.spot_usd
    put_usd = entry.put_price_btc * entry.spot_usd
    assert call_usd != pytest.approx(put_usd)     # away from the money the legs differ
    expected = (option_fee_usd(call_usd, entry.spot_usd, costs)
                + option_fee_usd(put_usd, entry.spot_usd, costs))
    assert run.entry_fee_usd == pytest.approx(expected, abs=1e-9)


def test_delivery_fee_is_charged_only_on_the_in_the_money_leg():
    quotes = [quote_at(7, 100_000), quote_at(1, 100_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=118_000.0)
    # only the call is delivered, and its intrinsic value is 18000
    expected = option_fee_usd(18_000.0, 118_000.0, CostAssumptions(), delivery=True)
    assert run.delivery_fee_usd == pytest.approx(expected, abs=1e-9)


def test_delivery_fee_vanishes_when_both_legs_expire_worthless():
    """Settlement exactly at the strike leaves nothing to deliver, so nothing to charge."""
    quotes = [quote_at(7, 100_000), quote_at(1, 100_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=STRIKE)
    assert run.delivery_fee_usd == 0.0


# --- gaps ----------------------------------------------------------------------------


def test_missing_point_carries_the_hedge_and_is_flagged():
    entry = quote_at(7, 100_000)
    gap = Quote(timestamp=EXPIRY - timedelta(days=4), spot_usd=105_000.0,
                call_price_btc=None, put_price_btc=None, source=MISSING)
    run = run_delta_hedged_straddle([entry, gap, quote_at(1, 105_000)], STRIKE, EXPIRY,
                                    settlement_usd=105_000.0)
    assert run.missing_points == 1
    assert run.points[1].hedge_after_btc == run.points[0].hedge_after_btc
    assert run.points[1].portfolio_delta_after is None
    assert run.points[1].hedge_cost_usd == 0.0    # a gap trades nothing, so it costs nothing


def test_missing_point_still_accrues_hedge_pnl():
    """A gap suspends rebalancing, not the position - the carried hedge still makes money."""
    entry = quote_at(7, 100_000)
    gap = Quote(timestamp=EXPIRY - timedelta(days=4), spot_usd=90_000.0,
                call_price_btc=None, put_price_btc=None, source=MISSING)
    run = run_delta_hedged_straddle([entry, gap], STRIKE, EXPIRY, 90_000.0, costs=NO_COSTS)
    assert run.hedge_pnl_usd == pytest.approx(
        run.points[0].hedge_after_btc * (90_000 - 100_000), abs=1e-9
    )


# --- keeping the four prices apart ---------------------------------------------------


def test_premium_is_valued_at_the_index_not_at_the_hedge_venue():
    """The numeraire converting a BTC premium is the option venue's index, not spot."""
    entry = quote_at(7, 100_000, index_usd=100_500.0)
    run = run_delta_hedged_straddle([entry, quote_at(1, 100_000)], STRIKE, EXPIRY,
                                    100_000.0, costs=NO_COSTS)
    expected = (entry.call_price_btc + entry.put_price_btc) * 100_500.0
    assert run.entry_premium_usd == pytest.approx(expected, abs=1e-9)


def test_hedge_marks_against_spot_and_ignores_the_index():
    """Moving the index must not move hedge PnL - the hedge trades on the spot venue."""
    plain = [quote_at(7, 100_000), quote_at(1, 94_000)]
    shifted = [quote_at(7, 100_000, index_usd=101_000.0),
               quote_at(1, 94_000, index_usd=95_000.0)]
    a = run_delta_hedged_straddle(plain, STRIKE, EXPIRY, 94_000.0, costs=NO_COSTS)
    b = run_delta_hedged_straddle(shifted, STRIKE, EXPIRY, 94_000.0, costs=NO_COSTS)
    assert a.hedge_pnl_usd == pytest.approx(b.hedge_pnl_usd, abs=1e-9)


def test_index_defaults_to_spot_when_absent():
    entry = quote_at(7, 100_000)
    assert entry.index_usd is None
    assert entry.numeraire_usd == entry.spot_usd


def test_payoff_uses_settlement_and_not_the_last_spot():
    """The terminal payoff comes from the exchange delivery price alone."""
    quotes = [quote_at(7, 100_000), quote_at(1, 100_000)]
    run = run_delta_hedged_straddle(quotes, STRIKE, EXPIRY, settlement_usd=115_000.0,
                                    costs=NO_COSTS)
    entry = quotes[0]
    assert run.call_pnl_usd == pytest.approx(
        15_000.0 - entry.call_price_btc * entry.spot_usd, abs=1e-9
    )


def test_recovered_forward_matches_the_synthetic_market():
    run = run_delta_hedged_straddle([quote_at(7, 100_000), quote_at(1, 100_000)],
                                    STRIKE, EXPIRY, 100_000.0)
    assert run.points[0].forward_usd == pytest.approx(100_000.0, rel=1e-6)
    assert run.points[0].basis == pytest.approx(0.0, abs=1e-6)


def test_implied_volatility_round_trips_from_observed_prices():
    run = run_delta_hedged_straddle([quote_at(7, 100_000), quote_at(1, 100_000)],
                                    STRIKE, EXPIRY, 100_000.0)
    assert run.points[0].call_iv == pytest.approx(SIGMA, abs=1e-4)
    assert run.points[0].put_iv == pytest.approx(SIGMA, abs=1e-4)


# --- guards --------------------------------------------------------------------------


def test_entry_that_cannot_be_priced_is_rejected():
    entry = Quote(timestamp=EXPIRY - timedelta(days=7), spot_usd=100_000.0,
                  call_price_btc=None, put_price_btc=None, source=MISSING)
    with pytest.raises(ValueError, match="Entry quote"):
        run_delta_hedged_straddle([entry, quote_at(1, 100_000)], STRIKE, EXPIRY, 100_000.0)


def test_a_single_quote_is_rejected():
    with pytest.raises(ValueError, match="at least one later quote"):
        run_delta_hedged_straddle([quote_at(7, 100_000)], STRIKE, EXPIRY, 100_000.0)
