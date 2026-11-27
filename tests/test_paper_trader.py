"""Tests for the paper trader.

Covers fills and slippage, the ratchet stop, exit detection (including the
pessimistic stop-before-target rule), cost application, journalling, and the
daily summary.
"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from analysis.trade_journal import TradeJournal
from backtesting.cost_model import CostConfig, CostModel
from execution.paper_trader import (
    EXIT_SESSION,
    EXIT_STOP,
    EXIT_TARGET,
    EXIT_TRAIL,
    OpenPosition,
    PaperTrader,
)
from execution.risk_manager import RiskManager
from strategies.base_strategy import Signal

ENTRY_TIME = datetime(2026, 7, 17, 10, 0)


def long_signal(entry: float = 24_000, stop: float = 23_950, target: float = 24_100) -> Signal:
    """A plain LONG signal."""
    return Signal(
        signal="LONG", entry=entry, stop_loss=stop, take_profit=target,
        confidence=0.8, reason="4 green candles + confirmed breakout", regime="TRENDING",
    )


def short_signal(entry: float = 24_000, stop: float = 24_050, target: float = 23_900) -> Signal:
    """A plain SHORT signal."""
    return Signal(
        signal="SHORT", entry=entry, stop_loss=stop, take_profit=target,
        confidence=0.8, reason="4 red candles + confirmed breakdown", regime="TRENDING",
    )


def bar(high: float, low: float, close: float, when: datetime | None = None) -> pd.Series:
    """Build a single candle."""
    return pd.Series(
        {"timestamp": when or datetime(2026, 7, 17, 10, 5), "open": close, "high": high, "low": low,
         "close": close, "volume": 1000}
    )


@pytest.fixture
def trader() -> PaperTrader:
    """A paper trader with no slippage, so prices are easy to reason about."""
    return PaperTrader(capital=100_000, cost_model=CostModel(CostConfig(slippage_bps=0.0)))


@pytest.fixture
def slipping_trader() -> PaperTrader:
    """A paper trader on the default 5bps slippage."""
    return PaperTrader(capital=100_000)


class TestOpeningPositions:
    """Entries route through risk and fill at slipped prices."""

    def test_opens_an_approved_signal(self, trader: PaperTrader) -> None:
        position = trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert position is not None
        assert position.symbol == "NIFTY"
        assert position.direction == "LONG"
        assert position.quantity == 20
        assert "NIFTY" in trader.positions

    def test_buy_fills_above_the_asked_price(self, slipping_trader: PaperTrader) -> None:
        position = slipping_trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert position.entry == pytest.approx(24_012.0)  # 5bps of 24,000
        assert position.requested_entry == 24_000

    def test_sell_fills_below_the_asked_price(self, slipping_trader: PaperTrader) -> None:
        position = slipping_trader.open_position(short_signal(), "NIFTY", ENTRY_TIME)
        assert position.entry == pytest.approx(23_988.0)

    def test_wait_signal_opens_nothing(self, trader: PaperTrader) -> None:
        assert trader.open_position(Signal.wait("no setup"), "NIFTY", ENTRY_TIME) is None
        assert not trader.positions

    def test_rejected_signal_is_counted(self, trader: PaperTrader) -> None:
        trader.open_position(Signal.wait("no setup"), "NIFTY", ENTRY_TIME)
        assert trader.rejected_signals == 1

    def test_duplicate_symbol_is_refused(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert trader.open_position(long_signal(), "NIFTY", ENTRY_TIME) is None
        assert len(trader.positions) == 1

    def test_position_cap_is_enforced(self, trader: PaperTrader) -> None:
        for symbol in ("NIFTY", "GOLD"):
            trader.open_position(long_signal(), symbol, ENTRY_TIME)
        # BANKNIFTY correlates with NIFTY and is the same direction.
        assert trader.open_position(long_signal(), "BANKNIFTY", ENTRY_TIME) is None

    def test_initial_stop_is_recorded(self, trader: PaperTrader) -> None:
        position = trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert position.initial_stop == 23_950
        assert position.stop_loss == 23_950

    def test_metadata_is_carried_over(self, trader: PaperTrader) -> None:
        position = trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert position.regime == "TRENDING"
        assert position.confidence == 0.8
        assert "green candles" in position.reason


class TestOpenPositionMaths:
    """The position value object."""

    def test_long_unrealised_pnl(self) -> None:
        position = OpenPosition(
            symbol="NIFTY", direction="LONG", quantity=20, entry=24_000, requested_entry=24_000,
            stop_loss=23_950, initial_stop=23_950, take_profit=24_100, entry_time=ENTRY_TIME,
        )
        assert position.unrealised_pnl(24_050) == pytest.approx(1_000)
        assert position.unrealised_pnl(23_950) == pytest.approx(-1_000)

    def test_short_unrealised_pnl(self) -> None:
        position = OpenPosition(
            symbol="NIFTY", direction="SHORT", quantity=20, entry=24_000, requested_entry=24_000,
            stop_loss=24_050, initial_stop=24_050, take_profit=23_900, entry_time=ENTRY_TIME,
        )
        assert position.unrealised_pnl(23_950) == pytest.approx(1_000)
        assert position.unrealised_pnl(24_050) == pytest.approx(-1_000)

    def test_r_multiple(self) -> None:
        position = OpenPosition(
            symbol="NIFTY", direction="LONG", quantity=20, entry=24_000, requested_entry=24_000,
            stop_loss=23_950, initial_stop=23_950, take_profit=24_100, entry_time=ENTRY_TIME,
        )
        assert position.risk_per_unit == 50
        assert position.r_multiple(24_050) == pytest.approx(1.0)
        assert position.r_multiple(24_100) == pytest.approx(2.0)
        assert position.r_multiple(23_950) == pytest.approx(-1.0)


class TestTrailingStop:
    """The ratchet locks one R at a time and never loosens."""

    def _position(self, trader: PaperTrader) -> OpenPosition:
        return trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)

    def test_below_one_r_does_not_move(self, trader: PaperTrader) -> None:
        position = self._position(trader)
        assert not trader.update_trailing_stop(position, 24_020)
        assert position.stop_loss == 23_950

    def test_one_r_locks_breakeven(self, trader: PaperTrader) -> None:
        position = self._position(trader)
        assert trader.update_trailing_stop(position, 24_050)
        assert position.stop_loss == pytest.approx(24_000)  # entry
        assert position.r_multiple_locked == 1

    def test_two_r_locks_one_r(self, trader: PaperTrader) -> None:
        position = self._position(trader)
        trader.update_trailing_stop(position, 24_050)
        assert trader.update_trailing_stop(position, 24_100)
        assert position.stop_loss == pytest.approx(24_050)  # +1R
        assert position.r_multiple_locked == 2

    def test_never_moves_backwards(self, trader: PaperTrader) -> None:
        position = self._position(trader)
        trader.update_trailing_stop(position, 24_100)  # +2R -> stop 24,050
        assert not trader.update_trailing_stop(position, 24_050)  # back to +1R
        assert position.stop_loss == pytest.approx(24_050)

    def test_short_ratchets_downward(self, trader: PaperTrader) -> None:
        position = trader.open_position(short_signal(), "NIFTY", ENTRY_TIME)
        assert trader.update_trailing_stop(position, 23_950)  # +1R
        assert position.stop_loss == pytest.approx(24_000)  # breakeven

    def test_losing_position_does_not_trail(self, trader: PaperTrader) -> None:
        position = self._position(trader)
        assert not trader.update_trailing_stop(position, 23_970)
        assert position.stop_loss == 23_950


class TestExitDetection:
    """Which bars close a position, and why."""

    def test_stop_hit_closes(self, trader: PaperTrader) -> None:
        position = trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        result = trader.check_exit(position, bar(high=24_010, low=23_940, close=23_945))
        assert result == (23_950, EXIT_STOP)

    def test_target_hit_closes(self, trader: PaperTrader) -> None:
        position = trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        result = trader.check_exit(position, bar(high=24_110, low=24_050, close=24_105))
        assert result == (24_100, EXIT_TARGET)

    def test_neither_stays_open(self, trader: PaperTrader) -> None:
        position = trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert trader.check_exit(position, bar(high=24_050, low=23_980, close=24_020)) is None

    def test_a_bar_spanning_both_assumes_the_stop(self, trader: PaperTrader) -> None:
        # We can't know the intra-bar path, so assume the worst.
        position = trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        result = trader.check_exit(position, bar(high=24_110, low=23_940, close=24_000))
        assert result == (23_950, EXIT_STOP)

    def test_trailed_stop_is_labelled_as_such(self, trader: PaperTrader) -> None:
        position = trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trader.update_trailing_stop(position, 24_050)  # locks breakeven
        result = trader.check_exit(position, bar(high=24_010, low=23_990, close=23_995))
        assert result == (24_000, EXIT_TRAIL)

    def test_short_stop_hit(self, trader: PaperTrader) -> None:
        position = trader.open_position(short_signal(), "NIFTY", ENTRY_TIME)
        result = trader.check_exit(position, bar(high=24_060, low=24_000, close=24_055))
        assert result == (24_050, EXIT_STOP)

    def test_short_target_hit(self, trader: PaperTrader) -> None:
        position = trader.open_position(short_signal(), "NIFTY", ENTRY_TIME)
        result = trader.check_exit(position, bar(high=23_990, low=23_890, close=23_895))
        assert result == (23_900, EXIT_TARGET)


class TestClosingPositions:
    """Exits apply costs and book P&L."""

    def test_closing_removes_the_position(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0))
        assert not trader.positions

    def test_winning_trade_is_recorded(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trade = trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0), EXIT_TARGET)
        assert trade.gross_pnl == pytest.approx(2_000)  # 100 points x 20
        assert trade.is_winner
        assert trade.exit_reason == EXIT_TARGET

    def test_costs_reduce_net_pnl(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trade = trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0))
        assert trade.net_pnl < trade.gross_pnl
        assert trade.costs > 0

    def test_losing_trade(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trade = trader.close_position("NIFTY", 23_950, datetime(2026, 7, 17, 11, 0), EXIT_STOP)
        assert not trade.is_winner
        assert trade.net_pnl < 0

    def test_capital_updates(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trade = trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0))
        assert trader.capital == pytest.approx(100_000 + trade.net_pnl)

    def test_hold_time(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trade = trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 30))
        assert trade.hold_time_minutes == pytest.approx(90)

    def test_r_multiple_at_target(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trade = trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0))
        assert trade.r_multiple == pytest.approx(2.0)

    def test_closing_a_missing_position_returns_none(self, trader: PaperTrader) -> None:
        assert trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0)) is None

    def test_exit_slippage_is_applied_once(self, slipping_trader: PaperTrader) -> None:
        slipping_trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trade = slipping_trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0))
        # Sell fills below the asked price: 24,100 - 5bps.
        assert trade.exit == pytest.approx(24_087.95)

    def test_short_trade_pnl(self, trader: PaperTrader) -> None:
        trader.open_position(short_signal(), "NIFTY", ENTRY_TIME)
        trade = trader.close_position("NIFTY", 23_900, datetime(2026, 7, 17, 11, 0), EXIT_TARGET)
        assert trade.gross_pnl == pytest.approx(2_000)
        assert trade.is_winner


class TestOnBar:
    """Driving the trader bar by bar."""

    def test_bar_with_no_position_is_a_noop(self, trader: PaperTrader) -> None:
        assert trader.on_bar("NIFTY", bar(24_100, 24_000, 24_050)) is None

    def test_stop_bar_closes_the_position(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trade = trader.on_bar("NIFTY", bar(24_010, 23_940, 23_945))
        assert trade is not None
        assert trade.exit_reason == EXIT_STOP

    def test_target_bar_closes_the_position(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trade = trader.on_bar("NIFTY", bar(24_110, 24_050, 24_105))
        assert trade.exit_reason == EXIT_TARGET

    def test_quiet_bar_trails_without_closing(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert trader.on_bar("NIFTY", bar(24_060, 24_010, 24_055)) is None
        assert trader.positions["NIFTY"].stop_loss == pytest.approx(24_000)


class TestCloseAll:
    """Flattening at the session close."""

    def test_closes_every_position(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trader.open_position(long_signal(entry=3_900, stop=3_890, target=3_920), "GOLD", ENTRY_TIME)

        closed = trader.close_all(
            {"NIFTY": 24_050, "GOLD": 3_910}, datetime(2026, 7, 17, 15, 25), EXIT_SESSION
        )
        assert len(closed) == 2
        assert not trader.positions
        assert all(t.exit_reason == EXIT_SESSION for t in closed)

    def test_missing_price_leaves_the_position_open(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert trader.close_all({}, datetime(2026, 7, 17, 15, 25)) == []
        assert "NIFTY" in trader.positions


class TestEquity:
    """Marking to market."""

    def test_equity_with_no_positions_is_capital(self, trader: PaperTrader) -> None:
        assert trader.equity() == 100_000

    def test_equity_includes_unrealised(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert trader.equity({"NIFTY": 24_050}) == pytest.approx(101_000)

    def test_position_without_a_price_counts_at_cost(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert trader.equity({}) == 100_000


class TestDailySummary:
    """The end-of-day report."""

    def test_no_trades(self, trader: PaperTrader) -> None:
        summary = trader.daily_summary(date(2026, 7, 17))
        assert summary["trades"] == 0
        assert summary["net_pnl"] == 0.0

    def test_counts_wins_and_losses(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0), EXIT_TARGET)
        trader.open_position(long_signal(), "GOLD", ENTRY_TIME)
        trader.close_position("GOLD", 23_950, datetime(2026, 7, 17, 12, 0), EXIT_STOP)

        summary = trader.daily_summary(date(2026, 7, 17))
        assert summary["trades"] == 2
        assert summary["wins"] == 1
        assert summary["losses"] == 1
        assert summary["win_rate"] == 50.0

    def test_filters_by_day(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0))
        assert trader.daily_summary(date(2026, 7, 18))["trades"] == 0

    def test_reports_costs(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0))
        assert trader.daily_summary(date(2026, 7, 17))["costs"] > 0


class TestJournalIntegration:
    """Closed trades reach the journal."""

    def test_trade_is_journalled(self) -> None:
        journal = TradeJournal(":memory:")
        trader = PaperTrader(capital=100_000, journal=journal)

        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0), EXIT_TARGET)

        trades = journal.fetch_trades()
        assert len(trades) == 1
        assert trades.iloc[0]["symbol"] == "NIFTY"
        assert trades.iloc[0]["mode"] == "paper"
        assert trades.iloc[0]["exit_reason"] == EXIT_TARGET

    def test_no_journal_is_fine(self, trader: PaperTrader) -> None:
        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        assert trader.close_position("NIFTY", 24_100, datetime(2026, 7, 17, 11, 0)) is not None


class TestDailyLossHalt:
    """The trader honours the risk manager's halt."""

    def test_halt_blocks_new_entries(self) -> None:
        manager = RiskManager(capital=100_000, max_daily_loss_pct=2.0)
        trader = PaperTrader(capital=100_000, risk_manager=manager,
                             cost_model=CostModel(CostConfig(slippage_bps=0.0)))

        trader.open_position(long_signal(), "NIFTY", ENTRY_TIME)
        # A 150-point adverse move on 20 units is a ₹3,000 loss, past the ₹2,000 limit.
        trader.close_position("NIFTY", 23_850, datetime(2026, 7, 17, 11, 0), EXIT_STOP)
        assert manager.halted

        assert trader.open_position(long_signal(), "GOLD", datetime(2026, 7, 17, 12, 0)) is None
