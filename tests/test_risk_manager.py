"""Tests for the risk manager.

Covers position sizing, the daily loss limit, position caps, correlation, and
the lot-size feasibility behaviour — including the case where the manager is
*supposed* to refuse every trade because the account can't fund one lot inside
its own risk budget.
"""

from __future__ import annotations

from datetime import date

import pytest

from execution.risk_manager import Position, RiskManager
from strategies.base_strategy import Signal


def long_signal(entry: float = 24_000, stop: float = 23_950, target: float = 24_100) -> Signal:
    """A plain LONG signal."""
    return Signal(
        signal="LONG", entry=entry, stop_loss=stop, take_profit=target,
        confidence=0.8, reason="test setup", regime="TRENDING",
    )


def short_signal(entry: float = 24_000, stop: float = 24_050, target: float = 23_900) -> Signal:
    """A plain SHORT signal."""
    return Signal(
        signal="SHORT", entry=entry, stop_loss=stop, take_profit=target,
        confidence=0.8, reason="test setup", regime="TRENDING",
    )


@pytest.fixture
def manager() -> RiskManager:
    """₹1,00,000 capital, 1% per trade, 2% daily, unit sizing."""
    return RiskManager(capital=100_000, risk_per_trade_pct=1.0, max_daily_loss_pct=2.0)


class TestPositionSizing:
    """Size is driven by stop distance, not by capital alone."""

    def test_sizes_to_the_risk_budget(self, manager: RiskManager) -> None:
        # ₹1,000 budget / 50-point stop = 20 units.
        assert manager.position_size(entry=24_000, stop_loss=23_950) == 20

    def test_wider_stop_buys_fewer_units(self, manager: RiskManager) -> None:
        tight = manager.position_size(24_000, 23_990)  # 10-point stop
        wide = manager.position_size(24_000, 23_900)  # 100-point stop
        assert tight > wide
        assert tight == 100
        assert wide == 10

    def test_risk_is_constant_across_stop_widths(self, manager: RiskManager) -> None:
        for stop in (23_990, 23_950, 23_900, 23_800):
            quantity = manager.position_size(24_000, stop)
            risk = quantity * abs(24_000 - stop)
            assert risk == pytest.approx(manager.risk_per_trade_amount, rel=0.01)

    def test_direction_does_not_matter(self, manager: RiskManager) -> None:
        assert manager.position_size(24_000, 23_950) == manager.position_size(24_000, 24_050)

    def test_bigger_capital_buys_more(self) -> None:
        small = RiskManager(capital=100_000).position_size(24_000, 23_950)
        large = RiskManager(capital=1_000_000).position_size(24_000, 23_950)
        assert large == small * 10

    def test_higher_risk_pct_buys_more(self) -> None:
        conservative = RiskManager(capital=100_000, risk_per_trade_pct=1.0)
        aggressive = RiskManager(capital=100_000, risk_per_trade_pct=2.0)
        assert aggressive.position_size(24_000, 23_950) == 2 * conservative.position_size(24_000, 23_950)

    def test_zero_stop_distance_raises(self, manager: RiskManager) -> None:
        with pytest.raises(ValueError, match="Stop distance"):
            manager.position_size(24_000, 24_000)

    def test_rounds_down(self, manager: RiskManager) -> None:
        # ₹1,000 / 30 = 33.33 -> 33 units, never 34.
        assert manager.position_size(24_000, 23_970) == 33

    def test_risk_budget_tracks_capital(self, manager: RiskManager) -> None:
        assert manager.risk_per_trade_amount == 1_000
        manager.capital = 200_000
        assert manager.risk_per_trade_amount == 2_000


class TestLotSizing:
    """Whole-lot sizing for real F&O, which small accounts cannot fund."""

    @pytest.fixture
    def lot_manager(self) -> RiskManager:
        return RiskManager(
            capital=100_000, risk_per_trade_pct=1.0, lot_sizes={"NIFTY": 75}, round_to_lots=True
        )

    def test_one_nifty_lot_exceeds_a_one_percent_budget(self, lot_manager: RiskManager) -> None:
        # 75 units x 50-point stop = ₹3,750, well over the ₹1,000 budget.
        assert lot_manager.position_size(24_000, 23_950, "NIFTY") == 0

    def test_a_tight_enough_stop_fits_one_lot(self, lot_manager: RiskManager) -> None:
        # 75 x 10 = ₹750, inside the ₹1,000 budget.
        assert lot_manager.position_size(24_000, 23_990, "NIFTY") == 75

    def test_sizes_in_whole_lots(self, lot_manager: RiskManager) -> None:
        # ₹1,000 budget, 5-point stop -> 200 units -> 2 lots of 75 = 150.
        assert lot_manager.position_size(24_000, 23_995, "NIFTY") == 150

    def test_adequate_capital_funds_a_lot(self) -> None:
        rich = RiskManager(capital=400_000, risk_per_trade_pct=1.0, lot_sizes={"NIFTY": 75}, round_to_lots=True)
        assert rich.position_size(24_000, 23_950, "NIFTY") == 75

    def test_unknown_symbol_falls_back_to_units(self, lot_manager: RiskManager) -> None:
        assert lot_manager.position_size(24_000, 23_950, "UNKNOWN") == 20

    def test_unit_sizing_ignores_lots(self, manager: RiskManager) -> None:
        assert manager.position_size(24_000, 23_950, "NIFTY") == 20


class TestDailyLossLimit:
    """Trading halts for the day once the loss budget is spent."""

    def test_limit_is_two_percent_of_capital(self, manager: RiskManager) -> None:
        assert manager.max_daily_loss_amount == 2_000

    def test_not_halted_initially(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        assert not manager.halted

    def test_small_loss_does_not_halt(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(-500)
        assert not manager.halted

    def test_breaching_the_limit_halts(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(-2_100)
        assert manager.halted

    def test_exactly_the_limit_halts(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(-2_000)
        assert manager.halted

    def test_losses_accumulate(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        for _ in range(3):
            manager.record_trade_result(-700)
        assert manager.daily_pnl == pytest.approx(-2_100)
        assert manager.halted

    def test_wins_offset_losses(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(-1_500)
        manager.record_trade_result(1_000)
        assert not manager.halted

    def test_halted_manager_rejects_signals(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(-2_500)
        decision = manager.evaluate(long_signal(), "NIFTY", [])
        assert not decision.approved
        assert "daily loss limit" in decision.reason.lower()

    def test_a_new_day_resets_the_halt(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(-2_500)
        assert manager.halted

        manager.start_day(date(2026, 7, 18))
        assert not manager.halted
        assert manager.daily_pnl == 0
        assert manager.evaluate(long_signal(), "NIFTY", []).approved

    def test_recording_with_a_date_rolls_the_day(self, manager: RiskManager) -> None:
        manager.record_trade_result(-2_500, date(2026, 7, 17))
        assert manager.halted
        manager.record_trade_result(-100, date(2026, 7, 18))
        assert not manager.halted

    def test_capital_tracks_realised_pnl(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(500)
        assert manager.capital == 100_500

    def test_remaining_budget_shrinks_with_losses(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        assert manager.daily_loss_remaining == 2_000
        manager.record_trade_result(-800)
        assert manager.daily_loss_remaining == pytest.approx(1_200)

    def test_wins_do_not_expand_the_budget(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(5_000)
        assert manager.daily_loss_remaining == 2_000

    def test_a_trade_risking_more_than_the_remaining_budget_is_refused(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(-1_800)  # ₹200 of budget left
        decision = manager.evaluate(long_signal(), "NIFTY", [])
        assert not decision.approved
        assert "budget" in decision.reason.lower()


class TestPositionLimits:
    """Caps on how many positions can be open."""

    def _positions(self, count: int) -> list[Position]:
        symbols = ["AAA", "BBB", "CCC", "DDD"]
        return [
            Position(symbol=symbols[i], direction="LONG", quantity=10, entry=100, stop_loss=95)
            for i in range(count)
        ]

    def test_under_the_cap_is_approved(self, manager: RiskManager) -> None:
        assert manager.evaluate(long_signal(), "NIFTY", self._positions(2)).approved

    def test_at_the_cap_is_rejected(self, manager: RiskManager) -> None:
        decision = manager.evaluate(long_signal(), "NIFTY", self._positions(3))
        assert not decision.approved
        assert "max 3" in decision.reason

    def test_cap_is_configurable(self) -> None:
        manager = RiskManager(capital=100_000, max_open_positions=1)
        assert not manager.evaluate(long_signal(), "NIFTY", self._positions(1)).approved

    def test_duplicate_symbol_is_rejected(self, manager: RiskManager) -> None:
        existing = [Position(symbol="NIFTY", direction="LONG", quantity=10, entry=24_000, stop_loss=23_950)]
        decision = manager.evaluate(long_signal(), "NIFTY", existing)
        assert not decision.approved
        assert "already holding a nifty" in decision.reason.lower()

    def test_duplicate_check_is_case_insensitive(self, manager: RiskManager) -> None:
        existing = [Position(symbol="nifty", direction="LONG", quantity=10, entry=24_000, stop_loss=23_950)]
        assert not manager.evaluate(long_signal(), "NIFTY", existing).approved


class TestCorrelation:
    """Correlated same-direction trades are one bet, not two."""

    def test_same_direction_correlated_is_rejected(self, manager: RiskManager) -> None:
        existing = [Position(symbol="BANKNIFTY", direction="LONG", quantity=10, entry=58_000, stop_loss=57_900)]
        decision = manager.evaluate(long_signal(), "NIFTY", existing)
        assert not decision.approved
        assert "correlated" in decision.reason.lower()

    def test_opposite_direction_correlated_is_allowed(self, manager: RiskManager) -> None:
        existing = [Position(symbol="BANKNIFTY", direction="SHORT", quantity=10, entry=58_000, stop_loss=58_100)]
        assert manager.evaluate(long_signal(), "NIFTY", existing).approved

    def test_uncorrelated_same_direction_is_allowed(self, manager: RiskManager) -> None:
        # GOLD sits in a different correlation group from the indices.
        existing = [Position(symbol="GOLD", direction="LONG", quantity=10, entry=3_900, stop_loss=3_890)]
        assert manager.evaluate(long_signal(), "NIFTY", existing).approved

    def test_short_side_correlation_is_caught(self, manager: RiskManager) -> None:
        existing = [Position(symbol="BANKNIFTY", direction="SHORT", quantity=10, entry=58_000, stop_loss=58_100)]
        assert not manager.evaluate(short_signal(), "NIFTY", existing).approved

    def test_conflict_lookup_returns_the_offender(self, manager: RiskManager) -> None:
        existing = [Position(symbol="BANKNIFTY", direction="LONG", quantity=10, entry=58_000, stop_loss=57_900)]
        conflict = manager.correlated_conflict("NIFTY", "LONG", existing)
        assert conflict is not None
        assert conflict.symbol == "BANKNIFTY"

    def test_no_conflict_returns_none(self, manager: RiskManager) -> None:
        assert manager.correlated_conflict("NIFTY", "LONG", []) is None

    def test_custom_groups(self) -> None:
        manager = RiskManager(capital=100_000, correlation_groups={"PAIR": ["AAA", "BBB"]})
        existing = [Position(symbol="BBB", direction="LONG", quantity=10, entry=100, stop_loss=95)]
        assert manager.correlated_conflict("AAA", "LONG", existing) is not None


class TestEvaluate:
    """The overall gate."""

    def test_approves_a_clean_signal(self, manager: RiskManager) -> None:
        decision = manager.evaluate(long_signal(), "NIFTY", [])
        assert decision.approved
        assert decision.quantity == 20
        assert decision.risk_amount == pytest.approx(1_000)
        assert decision.risk_pct == pytest.approx(1.0)

    def test_wait_signals_are_not_sized(self, manager: RiskManager) -> None:
        decision = manager.evaluate(Signal.wait("nothing doing"), "NIFTY", [])
        assert not decision.approved
        assert decision.quantity == 0

    def test_risk_never_exceeds_the_configured_pct(self, manager: RiskManager) -> None:
        for stop in (23_995, 23_950, 23_800, 23_500):
            decision = manager.evaluate(long_signal(stop=stop), "NIFTY", [])
            if decision.approved:
                assert decision.risk_pct <= manager.risk_per_trade_pct + 0.01

    def test_size_multiplier_reduces_quantity(self, manager: RiskManager) -> None:
        signal = long_signal()
        signal.metadata["size_multiplier"] = 0.5
        assert manager.evaluate(signal, "NIFTY", []).quantity == 10

    def test_checks_are_reported(self, manager: RiskManager) -> None:
        decision = manager.evaluate(long_signal(), "NIFTY", [])
        assert decision.checks["daily_loss_limit"]
        assert decision.checks["correlation"]
        assert decision.checks["sizing"]

    def test_rejections_carry_a_reason(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(-2_500)
        assert manager.evaluate(long_signal(), "NIFTY", []).reason

    def test_decision_serialises(self, manager: RiskManager) -> None:
        payload = manager.evaluate(long_signal(), "NIFTY", []).as_dict()
        assert payload["approved"] is True
        assert payload["quantity"] == 20


class TestSnapshot:
    """The status payload for the dashboard and Telegram."""

    def test_snapshot_shape(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        snapshot = manager.snapshot()
        assert snapshot["capital"] == 100_000
        assert snapshot["daily_loss_limit"] == 2_000
        assert snapshot["halted"] is False
        assert snapshot["trading_day"] == "2026-07-17"

    def test_snapshot_reflects_a_halt(self, manager: RiskManager) -> None:
        manager.start_day(date(2026, 7, 17))
        manager.record_trade_result(-2_500)
        assert manager.snapshot()["halted"] is True


class TestPositionObject:
    """The risk manager's view of a position."""

    def test_risk_amount(self) -> None:
        position = Position(symbol="NIFTY", direction="LONG", quantity=20, entry=24_000, stop_loss=23_950)
        assert position.risk_amount == pytest.approx(1_000)

    def test_short_risk_amount(self) -> None:
        position = Position(symbol="NIFTY", direction="SHORT", quantity=20, entry=24_000, stop_loss=24_050)
        assert position.risk_amount == pytest.approx(1_000)
