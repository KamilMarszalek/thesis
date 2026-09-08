import math

import pytest

from research.options.deribit_pricing import (
    black76_price_btc,
    forward_from_parity,
    greeks,
    implied_volatility,
    no_arbitrage_bounds,
)

F, K, T = 30000.0, 30000.0, 14 / 365


class TestImpliedVolatilityRoundTrip:
    @pytest.mark.parametrize("sigma", [0.2, 0.5, 0.8, 1.5])
    @pytest.mark.parametrize("is_call", [True, False])
    def test_pricing_then_inverting_returns_the_same_volatility(self, sigma, is_call):
        price = black76_price_btc(F, K, T, sigma, is_call)

        assert implied_volatility(price, F, K, T, is_call) == pytest.approx(sigma, abs=1e-8)

    @pytest.mark.parametrize("strike", [20000.0, 30000.0, 45000.0])
    def test_the_round_trip_holds_away_from_the_money(self, strike):
        price = black76_price_btc(F, strike, T, 0.7, True)

        assert implied_volatility(price, F, strike, T, True) == pytest.approx(0.7, abs=1e-8)


class TestImpliedVolatilityRefusesTheImpossible:
    def test_a_price_below_intrinsic_value_has_no_volatility(self):
        intrinsic, _ = no_arbitrage_bounds(F, 20000.0, True)

        assert implied_volatility(intrinsic * 0.9, F, 20000.0, T, True) is None

    def test_a_call_worth_more_than_the_underlying_is_refused(self):
        assert implied_volatility(1.5, F, K, T, True) is None

    def test_expired_options_are_refused_rather_than_priced(self):
        assert implied_volatility(0.05, F, K, 0.0, True) is None
        assert implied_volatility(0.05, F, K, -1.0, True) is None

    def test_a_non_positive_price_is_refused(self):
        assert implied_volatility(0.0, F, K, T, True) is None


class TestGreeks:
    def test_an_at_the_money_call_has_delta_near_one_half(self):
        assert greeks(F, K, T, 0.6, True)["delta"] == pytest.approx(0.5, abs=0.06)

    def test_call_and_put_delta_differ_by_one(self):
        c = greeks(F, K, T, 0.6, True)["delta"]
        p = greeks(F, K, T, 0.6, False)["delta"]

        assert c - p == pytest.approx(1.0, abs=1e-12)

    def test_gamma_and_vega_are_shared_by_calls_and_puts(self):
        c, p = greeks(F, K, T, 0.6, True), greeks(F, K, T, 0.6, False)

        assert c["gamma"] == pytest.approx(p["gamma"])
        assert c["vega"] == pytest.approx(p["vega"])

    def test_theta_is_negative_for_a_long_option(self):
        assert greeks(F, K, T, 0.6, True)["theta"] < 0

    def test_expired_or_zero_vol_input_raises_instead_of_dividing_by_zero(self):
        with pytest.raises(ValueError, match="positive time"):
            greeks(F, K, 0.0, 0.6, True)


class TestForwardFromParity:
    def test_it_recovers_the_forward_used_to_price_the_pair(self):
        call = black76_price_btc(F, K, T, 0.7, True)
        put = black76_price_btc(F, K, T, 0.7, False)

        assert forward_from_parity(call, put, K) == pytest.approx(F, rel=1e-9)

    @pytest.mark.parametrize("strike", [22000.0, 30000.0, 41000.0])
    def test_any_strike_gives_the_same_forward(self, strike):
        call = black76_price_btc(F, strike, T, 0.7, True)
        put = black76_price_btc(F, strike, T, 0.7, False)

        assert forward_from_parity(call, put, strike) == pytest.approx(F, rel=1e-9)

    def test_a_degenerate_pair_returns_none_rather_than_infinity(self):
        assert forward_from_parity(1.0, 0.0, K) is None

    def test_non_finite_input_returns_none(self):
        assert forward_from_parity(math.nan, 0.1, K) is None
