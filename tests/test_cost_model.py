"""Tests for the Indian intraday cost model.

These check the arithmetic against hand-computed figures rather than against the
implementation's own output, so a wrong rate or a wrong side gets caught.
"""

from __future__ import annotations

import pytest

from backtesting.cost_model import (
    CRORE,
    DEAD,
    MARGINAL,
    VIABLE,
    CostConfig,
    CostModel,
    DeliveryCostConfig,
    DeliveryCostModel,
    calculate_trade_cost,
    cost_viability_check,
    format_cost_viability,
)


@pytest.fixture
def model() -> CostModel:
    """A cost model on the default rate card."""
    return CostModel()


@pytest.fixture
def no_slippage() -> CostModel:
    """A cost model with slippage disabled, to isolate statutory charges."""
    return CostModel(CostConfig(slippage_bps=0.0))


class TestBrokerage:
    """Brokerage is the lower of ₹20 flat and 0.03% of turnover."""

    def test_large_turnover_is_capped_at_flat_fee(self, model: CostModel) -> None:
        # 0.03% of ₹1,80,000 = ₹54, so the ₹20 cap wins.
        assert model.brokerage_for_leg(180_000) == 20.0

    def test_small_turnover_uses_percentage(self, model: CostModel) -> None:
        # 0.03% of ₹10,000 = ₹3, which is below the ₹20 cap.
        assert model.brokerage_for_leg(10_000) == pytest.approx(3.0)

    def test_breakeven_turnover(self, model: CostModel) -> None:
        # The cap binds above ₹66,666.67 (20 / 0.0003).
        assert model.brokerage_for_leg(66_666.67) == pytest.approx(20.0, abs=0.01)

    def test_zero_turnover_costs_nothing(self, model: CostModel) -> None:
        assert model.brokerage_for_leg(0) == 0.0


class TestSlippage:
    """Slippage always moves the fill against the trader."""

    def test_buy_fills_higher(self, model: CostModel) -> None:
        # 5 bps of 24,000 = 12 points.
        assert model.apply_slippage(24_000, "BUY") == pytest.approx(24_012.0)

    def test_sell_fills_lower(self, model: CostModel) -> None:
        assert model.apply_slippage(24_000, "SELL") == pytest.approx(23_988.0)

    def test_configurable_rate(self) -> None:
        model = CostModel(CostConfig(slippage_bps=10.0))
        assert model.apply_slippage(1_000, "BUY") == pytest.approx(1_001.0)

    def test_zero_slippage_is_a_noop(self, no_slippage: CostModel) -> None:
        assert no_slippage.apply_slippage(24_000, "BUY") == 24_000


class TestStatutoryCharges:
    """STT, exchange, SEBI, stamp duty, and GST, each on the correct base."""

    def test_stt_is_sell_side_only(self, no_slippage: CostModel) -> None:
        # LONG: buy 24,000, sell 24,100 x 75. STT = 0.025% of the SELL leg.
        result = no_slippage.breakdown(24_000, 24_100, 75, "LONG")
        assert result.stt == pytest.approx(24_100 * 75 * 0.00025)

    def test_stt_uses_the_entry_leg_when_short(self, no_slippage: CostModel) -> None:
        # SHORT sells at entry, so STT attaches to the 24,100 leg.
        result = no_slippage.breakdown(24_100, 24_000, 75, "SHORT")
        assert result.stt == pytest.approx(24_100 * 75 * 0.00025)

    def test_stamp_duty_is_buy_side_only(self, no_slippage: CostModel) -> None:
        result = no_slippage.breakdown(24_000, 24_100, 75, "LONG")
        assert result.stamp_duty == pytest.approx(24_000 * 75 * 0.00003)

    def test_stamp_duty_uses_the_exit_leg_when_short(self, no_slippage: CostModel) -> None:
        # SHORT buys to cover at exit, so stamp duty attaches to the 24,000 leg.
        result = no_slippage.breakdown(24_100, 24_000, 75, "SHORT")
        assert result.stamp_duty == pytest.approx(24_000 * 75 * 0.00003)

    def test_exchange_charges_apply_to_both_legs(self, no_slippage: CostModel) -> None:
        result = no_slippage.breakdown(24_000, 24_100, 75, "LONG")
        turnover = (24_000 + 24_100) * 75
        assert result.exchange_charges == pytest.approx(turnover * 0.0000325)

    def test_sebi_fee_is_ten_rupees_per_crore(self, no_slippage: CostModel) -> None:
        result = no_slippage.breakdown(24_000, 24_100, 75, "LONG")
        turnover = (24_000 + 24_100) * 75
        assert result.sebi_fee == pytest.approx(turnover / CRORE * 10)

    def test_gst_covers_brokerage_exchange_and_sebi(self, no_slippage: CostModel) -> None:
        result = no_slippage.breakdown(24_000, 24_100, 75, "LONG")
        expected = (result.brokerage + result.exchange_charges + result.sebi_fee) * 0.18
        assert result.gst == pytest.approx(expected)

    def test_gst_on_brokerage_only_is_opt_in(self) -> None:
        model = CostModel(CostConfig(slippage_bps=0.0, gst_on_brokerage_only=True))
        result = model.breakdown(24_000, 24_100, 75, "LONG")
        assert result.gst == pytest.approx(result.brokerage * 0.18)

    def test_stricter_gst_base_costs_more(self) -> None:
        strict = CostModel(CostConfig(slippage_bps=0.0))
        loose = CostModel(CostConfig(slippage_bps=0.0, gst_on_brokerage_only=True))
        assert strict.breakdown(24_000, 24_100, 75, "LONG").gst > loose.breakdown(
            24_000, 24_100, 75, "LONG"
        ).gst


class TestNetPnl:
    """Net P&L combines gross, slippage, and charges."""

    def test_winning_long_nets_less_than_gross(self, model: CostModel) -> None:
        net = model.calculate_trade_cost(24_000, 24_100, 75, "LONG")
        assert 0 < net < 100 * 75

    def test_winning_short_nets_less_than_gross(self, model: CostModel) -> None:
        net = model.calculate_trade_cost(24_100, 24_000, 75, "SHORT")
        assert 0 < net < 100 * 75

    def test_losing_long_loses_more_than_gross(self, model: CostModel) -> None:
        net = model.calculate_trade_cost(24_100, 24_000, 75, "LONG")
        assert net < -100 * 75  # costs deepen the loss

    def test_gross_pnl_ignores_slippage(self, model: CostModel) -> None:
        result = model.breakdown(24_000, 24_100, 75, "LONG")
        assert result.gross_pnl == pytest.approx(100 * 75)

    def test_flat_trade_loses_exactly_the_costs(self, model: CostModel) -> None:
        result = model.breakdown(24_000, 24_000, 75, "LONG")
        assert result.gross_pnl == 0
        assert result.net_pnl == pytest.approx(-result.total_cost)
        assert result.net_pnl < 0

    def test_slippage_costs_both_legs(self, model: CostModel) -> None:
        result = model.breakdown(24_000, 24_100, 75, "LONG")
        # 12 points of slip per leg on 75 units.
        assert result.slippage == pytest.approx((12 + 12.05) * 75, rel=1e-3)

    def test_symmetric_long_and_short_cost_similarly(self, model: CostModel) -> None:
        long_net = model.calculate_trade_cost(24_000, 24_100, 75, "LONG")
        short_net = model.calculate_trade_cost(24_100, 24_000, 75, "SHORT")
        # Not identical: STT and stamp duty attach to different price levels.
        assert long_net == pytest.approx(short_net, rel=0.02)

    def test_breakdown_sums_to_total_charges(self, model: CostModel) -> None:
        result = model.breakdown(24_000, 24_100, 75, "LONG")
        assert result.total_charges == pytest.approx(
            result.brokerage + result.stt + result.exchange_charges
            + result.sebi_fee + result.stamp_duty + result.gst
        )

    def test_total_cost_includes_slippage(self, model: CostModel) -> None:
        result = model.breakdown(24_000, 24_100, 75, "LONG")
        assert result.total_cost == pytest.approx(result.total_charges + result.slippage)

    def test_disabling_slippage_improves_net(self, model: CostModel) -> None:
        with_slip = model.calculate_trade_cost(24_000, 24_100, 75, "LONG", apply_slippage=True)
        without = model.calculate_trade_cost(24_000, 24_100, 75, "LONG", apply_slippage=False)
        assert without > with_slip


class TestCostsScale:
    """Costs must track turnover, not trade count alone."""

    def test_bigger_size_costs_more(self, model: CostModel) -> None:
        small = model.breakdown(24_000, 24_100, 75, "LONG").total_charges
        large = model.breakdown(24_000, 24_100, 750, "LONG").total_charges
        assert large > small

    def test_costs_eat_a_small_edge(self, model: CostModel) -> None:
        # A 2-point win on 75 units grosses ₹150 but cannot clear slippage.
        assert model.calculate_trade_cost(24_000, 24_002, 75, "LONG") < 0


class TestValidation:
    """Bad inputs raise rather than silently returning nonsense."""

    @pytest.mark.parametrize("direction", ["long", "BUY", "", "NEUTRAL"])
    def test_bad_direction_raises(self, model: CostModel, direction: str) -> None:
        with pytest.raises(ValueError, match="direction"):
            model.breakdown(24_000, 24_100, 75, direction)  # type: ignore[arg-type]

    @pytest.mark.parametrize("quantity", [0, -1, -75])
    def test_non_positive_quantity_raises(self, model: CostModel, quantity: int) -> None:
        with pytest.raises(ValueError, match="quantity"):
            model.breakdown(24_000, 24_100, quantity, "LONG")

    @pytest.mark.parametrize("entry,exit_", [(0, 100), (-1, 100), (100, 0), (100, -1)])
    def test_non_positive_prices_raise(self, model: CostModel, entry: float, exit_: float) -> None:
        with pytest.raises(ValueError, match="positive"):
            model.breakdown(entry, exit_, 75, "LONG")


class TestModuleLevelHelper:
    """The module-level convenience wrapper matches the class."""

    def test_matches_default_model(self) -> None:
        expected = CostModel().calculate_trade_cost(24_000, 24_100, 75, "LONG")
        assert calculate_trade_cost(24_000, 24_100, 75, "LONG") == pytest.approx(expected)

    def test_as_dict_is_rounded(self, model: CostModel) -> None:
        payload = model.breakdown(24_000, 24_100, 75, "LONG").as_dict()
        assert set(payload) >= {"gross_pnl", "net_pnl", "total_cost", "brokerage", "stt", "gst"}
        assert payload["net_pnl"] == round(payload["net_pnl"], 2)


class TestCostViabilityCheck:
    """VIABLE (>2x) / MARGINAL (1-2x) / DEAD (<1x) against the 0.18% round trip."""

    def test_edge_over_2x_cost_is_viable(self) -> None:
        result = cost_viability_check(gross_edge_per_trade=0.0040, cost_per_trade=0.0018)
        assert result["verdict"] == VIABLE
        assert result["ratio"] == pytest.approx(0.0040 / 0.0018)

    def test_edge_between_1x_and_2x_is_marginal(self) -> None:
        result = cost_viability_check(gross_edge_per_trade=0.0025, cost_per_trade=0.0018)
        assert result["verdict"] == MARGINAL

    def test_edge_under_1x_cost_is_dead(self) -> None:
        result = cost_viability_check(gross_edge_per_trade=0.0010, cost_per_trade=0.0018)
        assert result["verdict"] == DEAD

    def test_negative_edge_is_dead(self) -> None:
        result = cost_viability_check(gross_edge_per_trade=-0.0010, cost_per_trade=0.0018)
        assert result["verdict"] == DEAD
        assert result["ratio"] < 0

    def test_exactly_2x_is_not_viable(self) -> None:
        # Spec: "> 2x" is VIABLE, so exactly 2x falls to MARGINAL.
        result = cost_viability_check(gross_edge_per_trade=0.0036, cost_per_trade=0.0018)
        assert result["verdict"] == MARGINAL

    def test_exactly_1x_is_dead(self) -> None:
        # Spec: "> 1x but < 2x" is MARGINAL, so exactly 1x falls to DEAD.
        result = cost_viability_check(gross_edge_per_trade=0.0018, cost_per_trade=0.0018)
        assert result["verdict"] == DEAD

    def test_zero_cost_with_positive_edge_is_infinite_and_viable(self) -> None:
        result = cost_viability_check(gross_edge_per_trade=0.001, cost_per_trade=0.0)
        assert result["ratio"] == float("inf")
        assert result["verdict"] == VIABLE

    def test_result_carries_the_inputs(self) -> None:
        result = cost_viability_check(gross_edge_per_trade=0.0025, cost_per_trade=0.0018)
        assert result["gross_edge_per_trade"] == pytest.approx(0.0025)
        assert result["cost_per_trade"] == pytest.approx(0.0018)


class TestFormatCostViability:
    """The printable COST VIABILITY block."""

    def test_contains_all_required_fields(self) -> None:
        text = format_cost_viability(cost_viability_check(0.0025, 0.0018))
        assert "COST VIABILITY" in text
        assert "Gross edge per trade" in text
        assert "Cost per trade" in text
        assert "Edge/Cost ratio" in text
        assert "Verdict" in text
        assert "MARGINAL" in text

    def test_handles_infinite_ratio_without_crashing(self) -> None:
        text = format_cost_viability(cost_viability_check(0.001, 0.0))
        assert "COST VIABILITY" in text


class TestDeliveryCostModel:
    """Delivery ETF costs: zero brokerage, DP charge, lower STT, higher stamp duty."""

    @pytest.fixture
    def model(self) -> DeliveryCostModel:
        return DeliveryCostModel()

    def test_worked_example_round_trip_on_1_lakh(self, model: DeliveryCostModel) -> None:
        """Spec's own worked example: Rs 1,00,000 in/out costs ~Rs 97.99 all-in.

        Hand-computed on slippage-adjusted turnover (this project's existing
        convention, matching CostModel.breakdown): entry/exit turnover ~1,00,030
        / ~99,970 (3bps slippage each way on Rs 1,00,000 notional, 1000 units
        @ Rs 100), giving STT ~1.00, stamp duty ~15.00, exchange ~5.94, SEBI
        ~0.20, DP 14.75 flat, GST ~1.11 on (0 + 5.94 + 0.20), slippage 60.00 --
        total ~97.99 to 98.00, within a rupee of the spec figure either way the
        turnover base is read.
        """
        result = model.breakdown(
            entry_price=100.0, exit_price=100.0, quantity=1000, direction="LONG"
        )
        assert result.total_cost == pytest.approx(97.99, abs=0.5)

    def test_zero_brokerage(self, model: DeliveryCostModel) -> None:
        result = model.breakdown(100.0, 105.0, 100, "LONG", apply_slippage=False)
        assert result.brokerage == 0.0

    def test_dp_charge_is_flat_regardless_of_size(self, model: DeliveryCostModel) -> None:
        small = model.breakdown(100.0, 105.0, 10, "LONG", apply_slippage=False)
        large = model.breakdown(100.0, 105.0, 100_000, "LONG", apply_slippage=False)
        assert small.dp_charge == pytest.approx(14.75)
        assert large.dp_charge == pytest.approx(14.75)

    def test_stt_is_sell_side_only_at_delivery_rate(self, model: DeliveryCostModel) -> None:
        result = model.breakdown(100.0, 110.0, 100, "LONG", apply_slippage=False)
        assert result.stt == pytest.approx(110.0 * 100 * 0.00001)

    def test_stamp_duty_is_buy_side_only(self, model: DeliveryCostModel) -> None:
        result = model.breakdown(100.0, 110.0, 100, "LONG", apply_slippage=False)
        assert result.stamp_duty == pytest.approx(100.0 * 100 * 0.00015)

    def test_gst_base_excludes_stamp_duty_and_stt(self, model: DeliveryCostModel) -> None:
        result = model.breakdown(100.0, 110.0, 100, "LONG", apply_slippage=False)
        expected_gst = (result.brokerage + result.exchange_charges + result.sebi_fee) * 0.18
        assert result.gst == pytest.approx(expected_gst)

    def test_slippage_default_is_3bps_per_side(self) -> None:
        model = DeliveryCostModel(DeliveryCostConfig(slippage_bps=3.0))
        fill = model.apply_slippage(100.0, "BUY")
        assert fill == pytest.approx(100.0 * 1.0003)

    def test_net_pnl_subtracts_total_cost_from_gross(self, model: DeliveryCostModel) -> None:
        result = model.breakdown(100.0, 110.0, 100, "LONG", apply_slippage=False)
        assert result.net_pnl == pytest.approx(result.gross_pnl - result.total_cost)

    def test_as_dict_includes_dp_charge(self, model: DeliveryCostModel) -> None:
        result = model.breakdown(100.0, 110.0, 100, "LONG", apply_slippage=False)
        assert "dp_charge" in result.as_dict()

    def test_rejects_non_positive_quantity(self, model: DeliveryCostModel) -> None:
        with pytest.raises(ValueError):
            model.breakdown(100.0, 110.0, 0, "LONG")
