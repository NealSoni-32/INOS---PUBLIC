"""Paper trading: simulated execution with realistic fills and costs.

:class:`PaperTrader` is the reference implementation of the execution interface.
It holds positions in memory, fills at slipped prices, ratchets stops as trades
move in favour, applies the full Indian cost model on exit, and writes every
fill, stop move, and exit to the journal.

``execution.live_trader.LiveTrader`` implements the same interface against the
real Dhan API, so anything driving this class can drive that one.

Bar-level simulation makes one assumption worth stating: when a bar's range spans
both the stop and the target, we assume the **stop** filled first. We cannot know
the intra-bar path, and assuming the winner is how backtests lie to you.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from datetime import time as dt_time
from typing import Any, Final, Literal

import pandas as pd

from analysis.trade_journal import TradeJournal, TradeRecord
from backtesting.cost_model import CostModel
from config.settings import CAPITAL
from execution.risk_manager import Position, RiskManager
from strategies.base_strategy import Signal

logger = logging.getLogger(__name__)

Direction = Literal["LONG", "SHORT"]

#: Why a position closed.
EXIT_STOP: Final[str] = "STOP_LOSS"
EXIT_TARGET: Final[str] = "TAKE_PROFIT"
EXIT_TRAIL: Final[str] = "TRAILING_STOP"
EXIT_SESSION: Final[str] = "SESSION_END"
EXIT_TIME: Final[str] = "TIME_EXIT"  # mandatory intraday square-off (e.g. ORB's 15:10)
EXIT_MANUAL: Final[str] = "MANUAL"


@dataclass
class OpenPosition:
    """A simulated open position and everything needed to manage it.

    Attributes:
        symbol: Instrument.
        direction: ``"LONG"`` or ``"SHORT"``.
        quantity: Units held.
        entry: Actual fill price, after slippage.
        requested_entry: Price the signal asked for.
        stop_loss: Current stop (moves as the ratchet advances).
        initial_stop: Stop set at entry; defines 1R.
        take_profit: Target price.
        entry_time: Fill timestamp.
        regime: Market regime at entry.
        reason: Why the trade was taken.
        confidence: Strategy confidence at entry.
        r_multiple_locked: R milestones the ratchet has locked in.
        hard_exit_time: Optional intraday square-off time (IST). Once a bar at or
            after this time arrives, the position is closed regardless of stop or
            target. Strategies request it via ``signal.metadata["hard_exit_time"]``
            (e.g. ORB's mandatory 15:10 exit). None means no time-based exit.
    """

    symbol: str
    direction: Direction
    quantity: int
    entry: float
    requested_entry: float
    stop_loss: float
    initial_stop: float
    take_profit: float
    entry_time: datetime
    regime: str | None = None
    reason: str = ""
    confidence: float = 0.0
    r_multiple_locked: int = 0
    hard_exit_time: dt_time | None = None

    @property
    def risk_per_unit(self) -> float:
        """Distance from entry to the original stop: 1R."""
        return abs(self.entry - self.initial_stop)

    def unrealised_pnl(self, price: float) -> float:
        """Gross P&L at ``price``, before costs.

        Args:
            price: Current market price.

        Returns:
            Unrealised P&L in rupees.
        """
        move = (price - self.entry) if self.direction == "LONG" else (self.entry - price)
        return move * self.quantity

    def r_multiple(self, price: float) -> float:
        """How many R the trade is currently up (negative if offside)."""
        risk = self.risk_per_unit
        if risk <= 0:
            return 0.0
        move = (price - self.entry) if self.direction == "LONG" else (self.entry - price)
        return move / risk

    def to_risk_position(self) -> Position:
        """Project onto the risk manager's view of a position."""
        return Position(
            symbol=self.symbol,
            direction=self.direction,
            quantity=self.quantity,
            entry=self.entry,
            stop_loss=self.stop_loss,
        )


@dataclass
class ClosedTrade:
    """A completed round trip with its cost breakdown.

    Attributes:
        symbol: Instrument.
        direction: ``"LONG"`` or ``"SHORT"``.
        quantity: Units traded.
        entry: Entry fill price.
        exit: Exit fill price.
        entry_time: When the position opened.
        exit_time: When it closed.
        exit_reason: One of the ``EXIT_*`` constants.
        gross_pnl: P&L before costs.
        net_pnl: P&L after costs.
        costs: Total costs charged.
        regime: Regime at entry.
        reason: Why the trade was taken.
        r_multiple: Result in R.
    """

    symbol: str
    direction: Direction
    quantity: int
    entry: float
    exit: float
    entry_time: datetime
    exit_time: datetime
    exit_reason: str
    gross_pnl: float
    net_pnl: float
    costs: float
    regime: str | None
    reason: str
    r_multiple: float

    @property
    def hold_time_minutes(self) -> float:
        """Minutes the position was held."""
        return (self.exit_time - self.entry_time).total_seconds() / 60

    @property
    def is_winner(self) -> bool:
        """True if the trade netted a profit after costs."""
        return self.net_pnl > 0


class PaperTrader:
    """Simulates order execution, position management, and P&L.

    Args:
        capital: Starting capital.
        risk_manager: Gate for every entry. Built from ``capital`` if omitted.
        cost_model: Cost and slippage model.
        journal: Trade journal. Pass None to run without persistence.
        strategy_name: Recorded on journal entries.
        manage_exits_externally: When True, ``on_bar`` skips the built-in R-ratchet
            so a strategy that trails its own stop (via ``manage_position``) is not
            fought by it. The hard stop/target and time-exit still apply.
    """

    def __init__(
        self,
        capital: float = CAPITAL,
        risk_manager: RiskManager | None = None,
        cost_model: CostModel | None = None,
        journal: TradeJournal | None = None,
        strategy_name: str = "CandleMomentum",
        manage_exits_externally: bool = False,
    ) -> None:
        self.starting_capital = capital
        self.cost_model = cost_model or CostModel()
        self.risk_manager = risk_manager or RiskManager(capital=capital)
        self.journal = journal
        self.strategy_name = strategy_name
        self.manage_exits_externally = manage_exits_externally

        self.positions: dict[str, OpenPosition] = {}
        self.closed_trades: list[ClosedTrade] = []
        self.rejected_signals: int = 0

    # --- State ---------------------------------------------------------------

    @property
    def capital(self) -> float:
        """Realised capital (open positions not marked to market)."""
        return self.risk_manager.capital

    @property
    def open_positions(self) -> list[OpenPosition]:
        """Every currently open position."""
        return list(self.positions.values())

    def equity(self, prices: dict[str, float] | None = None) -> float:
        """Capital marked to market.

        Args:
            prices: Latest price per symbol. Positions without a price are
                counted at cost.

        Returns:
            Realised capital plus unrealised P&L.
        """
        prices = prices or {}
        unrealised = sum(
            position.unrealised_pnl(prices[symbol])
            for symbol, position in self.positions.items()
            if symbol in prices
        )
        return self.capital + unrealised

    # --- Entry ---------------------------------------------------------------

    def open_position(
        self, signal: Signal, symbol: str, timestamp: datetime
    ) -> OpenPosition | None:
        """Route a signal through risk and, if approved, fill it.

        Args:
            signal: The strategy's proposed trade.
            symbol: Instrument.
            timestamp: Bar time of the fill.

        Returns:
            The opened position, or None if risk rejected it.
        """
        symbol = symbol.upper()
        self.risk_manager.start_day(timestamp.date())

        decision = self.risk_manager.evaluate(
            signal, symbol, [p.to_risk_position() for p in self.open_positions]
        )
        if not decision.approved:
            self.rejected_signals += 1
            return None

        side = "BUY" if signal.signal == "LONG" else "SELL"
        fill = self.cost_model.apply_slippage(signal.entry, side)

        position = OpenPosition(
            symbol=symbol,
            direction=signal.signal,  # type: ignore[arg-type]
            quantity=decision.quantity,
            entry=fill,
            requested_entry=signal.entry,
            stop_loss=signal.stop_loss,
            initial_stop=signal.stop_loss,
            take_profit=signal.take_profit,
            entry_time=timestamp,
            regime=signal.regime,
            reason=signal.reason,
            confidence=signal.confidence,
            hard_exit_time=_hard_exit_time(signal),
        )
        self.positions[symbol] = position

        logger.info(
            "FILL | %s %s %s @ %.2f (asked %.2f, slip %.2f) | SL %.2f | TP %.2f | %s",
            signal.signal,
            decision.quantity,
            symbol,
            fill,
            signal.entry,
            fill - signal.entry,
            signal.stop_loss,
            signal.take_profit,
            signal.reason,
        )
        return position

    # --- Management ----------------------------------------------------------

    def update_trailing_stop(self, position: OpenPosition, price: float) -> bool:
        """Ratchet a position's stop forward if it has earned a new R milestone.

        At +1R the stop moves to breakeven, at +2R to +1R, and so on. It never
        loosens.

        Args:
            position: The position to manage.
            price: Current market price.

        Returns:
            True if the stop moved.
        """
        risk = position.risk_per_unit
        if risk <= 0:
            return False

        r_now = int(position.r_multiple(price) // 1)
        if r_now < 1 or r_now <= position.r_multiple_locked:
            return False

        locked_r = r_now - 1  # +1R locks breakeven, +2R locks +1R, ...
        target = (
            position.entry + locked_r * risk
            if position.direction == "LONG"
            else position.entry - locked_r * risk
        )
        new_stop = (
            max(position.stop_loss, target)
            if position.direction == "LONG"
            else min(position.stop_loss, target)
        )

        if new_stop == position.stop_loss:
            return False

        logger.info(
            "STOP MOVED | %s %s | price %.2f (+%dR) | %.2f -> %.2f | locked +%dR",
            position.symbol,
            position.direction,
            price,
            r_now,
            position.stop_loss,
            new_stop,
            locked_r,
        )
        position.stop_loss = new_stop
        position.r_multiple_locked = r_now
        return True

    def check_exit(self, position: OpenPosition, bar: pd.Series) -> tuple[float, str] | None:
        """Decide whether a bar takes a position out.

        When a bar's range covers both stop and target we assume the stop filled
        first: the intra-bar path is unknowable and the pessimistic read is the
        honest one.

        Args:
            position: The open position.
            bar: A candle with ``high`` and ``low``.

        Returns:
            ``(exit_price, exit_reason)``, or None to stay in.
        """
        high, low = float(bar["high"]), float(bar["low"])
        trailing = position.r_multiple_locked >= 1
        stop_reason = EXIT_TRAIL if trailing else EXIT_STOP

        if position.direction == "LONG":
            if low <= position.stop_loss:
                return position.stop_loss, stop_reason
            if high >= position.take_profit:
                return position.take_profit, EXIT_TARGET
        else:
            if high >= position.stop_loss:
                return position.stop_loss, stop_reason
            if low <= position.take_profit:
                return position.take_profit, EXIT_TARGET
        return None

    # --- Exit ----------------------------------------------------------------

    def close_position(
        self, symbol: str, price: float, timestamp: datetime, reason: str = EXIT_MANUAL
    ) -> ClosedTrade | None:
        """Close a position, apply costs, book P&L, and journal it.

        Args:
            symbol: Instrument to close.
            price: Exit price (pre-slippage).
            timestamp: Exit time.
            reason: One of the ``EXIT_*`` constants.

        Returns:
            The completed trade, or None if no such position is open.
        """
        symbol = symbol.upper()
        position = self.positions.pop(symbol, None)
        if position is None:
            logger.warning("Close requested for %s but no position is open.", symbol)
            return None

        # Slippage on entry is already in position.entry, so only the exit leg
        # gets slipped here; passing apply_slippage=False would double-count it.
        exit_side = "SELL" if position.direction == "LONG" else "BUY"
        fill = self.cost_model.apply_slippage(price, exit_side)

        breakdown = self.cost_model.breakdown(
            entry_price=position.entry,
            exit_price=fill,
            quantity=position.quantity,
            direction=position.direction,
            apply_slippage=False,
        )

        trade = ClosedTrade(
            symbol=symbol,
            direction=position.direction,
            quantity=position.quantity,
            entry=position.entry,
            exit=fill,
            entry_time=position.entry_time,
            exit_time=timestamp,
            exit_reason=reason,
            gross_pnl=breakdown.gross_pnl,
            net_pnl=breakdown.net_pnl,
            costs=breakdown.total_charges,
            regime=position.regime,
            reason=position.reason,
            r_multiple=position.r_multiple(fill),
        )

        self.closed_trades.append(trade)
        self.risk_manager.record_trade_result(trade.net_pnl, timestamp.date())

        logger.info(
            "EXIT | %s %s %s @ %.2f | %s | gross %.2f - costs %.2f = net %.2f (%.2fR) | held %.0fm",
            position.direction,
            position.quantity,
            symbol,
            fill,
            reason,
            trade.gross_pnl,
            trade.costs,
            trade.net_pnl,
            trade.r_multiple,
            trade.hold_time_minutes,
        )

        if self.journal is not None:
            self.journal.record(self._to_record(trade))
        return trade

    def _to_record(self, trade: ClosedTrade) -> TradeRecord:
        """Project a closed trade onto a journal row."""
        return TradeRecord(
            timestamp=trade.exit_time,
            symbol=trade.symbol,
            direction=trade.direction,
            entry=trade.entry,
            exit=trade.exit,
            quantity=trade.quantity,
            gross_pnl=trade.gross_pnl,
            pnl=trade.net_pnl,
            costs=trade.costs,
            reason=trade.reason,
            exit_reason=trade.exit_reason,
            regime=trade.regime or "UNKNOWN",
            hold_time_minutes=trade.hold_time_minutes,
            r_multiple=trade.r_multiple,
            entry_time=trade.entry_time,
            strategy=self.strategy_name,
            mode="paper",
        )

    # --- Driving -------------------------------------------------------------

    def on_bar(self, symbol: str, bar: pd.Series) -> ClosedTrade | None:
        """Manage an open position against a new bar.

        Order: test stop/target against the bar's range, then honour any
        mandatory time-based square-off, then trail the stop on the close.

        Args:
            symbol: Instrument the bar belongs to.
            bar: A candle with ``timestamp``, ``high``, ``low``, ``close``.

        Returns:
            The trade if this bar closed it, else None.
        """
        symbol = symbol.upper()
        position = self.positions.get(symbol)
        if position is None:
            return None

        timestamp = pd.Timestamp(bar["timestamp"]).to_pydatetime()

        # Exit checks run against the bar's extremes before the close, so trail
        # on the close only after confirming the bar didn't take us out.
        exit_signal = self.check_exit(position, bar)
        if exit_signal is not None:
            price, reason = exit_signal
            return self.close_position(symbol, price, timestamp, reason)

        # Mandatory intraday square-off (e.g. ORB's 15:10 exit): if we reach the
        # cutoff still open, close at this bar's price rather than holding on.
        if position.hard_exit_time is not None and timestamp.time() >= position.hard_exit_time:
            return self.close_position(symbol, float(bar["close"]), timestamp, EXIT_TIME)

        # A strategy that manages its own trailing (manage_position) handles the
        # stop itself; the built-in R-ratchet would only fight it.
        if not self.manage_exits_externally:
            self.update_trailing_stop(position, float(bar["close"]))
        return None

    def close_all(self, prices: dict[str, float], timestamp: datetime, reason: str = EXIT_SESSION) -> list[ClosedTrade]:
        """Flatten every open position (e.g. at the session close).

        Args:
            prices: Latest price per symbol.
            timestamp: Exit time.
            reason: Exit reason to record.

        Returns:
            The trades that were closed.
        """
        closed = []
        for symbol in list(self.positions):
            price = prices.get(symbol)
            if price is None:
                logger.warning("No price for %s; cannot flatten it.", symbol)
                continue
            trade = self.close_position(symbol, price, timestamp, reason)
            if trade:
                closed.append(trade)
        return closed

    # --- Reporting -----------------------------------------------------------

    def daily_summary(self, day: date | None = None) -> dict[str, Any]:
        """Summarise a day's trading.

        Args:
            day: The date to summarise. Defaults to every closed trade.

        Returns:
            Counts, win rate, gross/net P&L, costs, and the best/worst trades.
        """
        trades = self.closed_trades
        if day is not None:
            trades = [t for t in trades if t.exit_time.date() == day]

        if not trades:
            return {
                "date": day.isoformat() if day else "all",
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "gross_pnl": 0.0,
                "net_pnl": 0.0,
                "costs": 0.0,
                "capital": round(self.capital, 2),
                "open_positions": len(self.positions),
                "rejected_signals": self.rejected_signals,
            }

        wins = [t for t in trades if t.is_winner]
        losses = [t for t in trades if not t.is_winner]
        net = sum(t.net_pnl for t in trades)

        summary = {
            "date": day.isoformat() if day else "all",
            "trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / len(trades) * 100, 2),
            "gross_pnl": round(sum(t.gross_pnl for t in trades), 2),
            "net_pnl": round(net, 2),
            "costs": round(sum(t.costs for t in trades), 2),
            "best_trade": round(max(t.net_pnl for t in trades), 2),
            "worst_trade": round(min(t.net_pnl for t in trades), 2),
            "avg_hold_minutes": round(sum(t.hold_time_minutes for t in trades) / len(trades), 1),
            "capital": round(self.capital, 2),
            "open_positions": len(self.positions),
            "rejected_signals": self.rejected_signals,
        }

        logger.info(
            "DAILY SUMMARY | %s | %s trades | %s W / %s L (%.1f%%) | net %.2f (costs %.2f) | capital %.2f",
            summary["date"],
            summary["trades"],
            summary["wins"],
            summary["losses"],
            summary["win_rate"],
            summary["net_pnl"],
            summary["costs"],
            summary["capital"],
        )
        return summary


def _hard_exit_time(signal: Signal) -> dt_time | None:
    """Read an optional intraday square-off time from a signal's metadata.

    Strategies request a mandatory exit by putting a ``datetime.time`` (or an
    ``"HH:MM"`` string) under ``signal.metadata["hard_exit_time"]``.

    Args:
        signal: The signal being filled.

    Returns:
        The parsed time, or None if the strategy didn't request one.
    """
    value = signal.metadata.get("hard_exit_time")
    if value is None:
        return None
    if isinstance(value, dt_time):
        return value
    if isinstance(value, str):
        hour, minute = (int(part) for part in value.split(":")[:2])
        return dt_time(hour, minute)
    logger.warning("Ignoring unrecognised hard_exit_time %r on %s signal.", value, signal.signal)
    return None
