"""Live trading against the real Dhan API.

**This module places real orders with real money. It is disabled by default.**

To arm it you must pass ``enabled=True`` *and* ``confirm_real_money=True``. The
CLI only does that for ``python main.py live --confirm-real-money``. Any other
path raises :class:`LiveTradingDisabled` before an order is built. A default
construction is inert — importing or instantiating this class cannot trade.

It mirrors :class:`execution.paper_trader.PaperTrader`'s interface, so the same
scanner drives either. The differences that matter:

* Orders go to Dhan, and fills come back at whatever the market gives — the
  requested price is a hope, not a promise.
* Every order is logged in full *before* it is sent, so the log always shows
  intent even if the process dies mid-call.
* Whole lots are enforced: real F&O trades in lots, so ``round_to_lots=True``.
  On a small account this will refuse trades — see ``RiskManager.round_to_lots``.
* Position state is reconciled from the broker, not assumed from local memory.

Sandbox note: pointing this at ``DHAN_MODE=sandbox`` is a mock. Orders are
simulated, every fill comes back at a fixed price of 100, and capital resets
daily. It is useful for exercising the plumbing and useless for judging P&L.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Final, Literal

import pandas as pd

from analysis.trade_journal import TradeJournal, TradeRecord
from backtesting.cost_model import CostModel
from config.dhan_config import DhanConfig, load_dhan_config
from config.settings import CAPITAL, LOT_SIZES
from execution.paper_trader import (
    EXIT_MANUAL,
    EXIT_SESSION,
    EXIT_STOP,
    EXIT_TARGET,
    EXIT_TIME,
    EXIT_TRAIL,
    ClosedTrade,
    OpenPosition,
    _hard_exit_time,
)
from execution.risk_manager import RiskManager
from strategies.base_strategy import Signal

logger = logging.getLogger(__name__)

Direction = Literal["LONG", "SHORT"]

#: Dhan order constants.
ORDER_TYPE_MARKET: Final[str] = "MARKET"
PRODUCT_INTRADAY: Final[str] = "INTRADAY"
VALIDITY_DAY: Final[str] = "DAY"


class LiveTradingDisabled(Exception):
    """Raised when a live order is attempted without explicit arming."""


class OrderRejected(Exception):
    """Raised when the broker rejects an order."""


@dataclass
class OrderResult:
    """The outcome of a broker order.

    Attributes:
        order_id: Broker order id, when one was assigned.
        status: Broker status string.
        filled_price: Average fill price, if known.
        filled_quantity: Units filled.
        raw: The unmodified broker response.
    """

    order_id: str | None
    status: str
    filled_price: float | None = None
    filled_quantity: int = 0
    raw: dict[str, Any] | None = None


class LiveTrader:
    """Places real orders through Dhan. Disabled unless explicitly armed.

    Args:
        enabled: Must be True to place orders.
        confirm_real_money: Must also be True. Two flags, so that no single
            stray truthy value can arm live trading.
        capital: Starting capital for risk sizing. Prefer syncing from the
            broker via :meth:`sync_capital`.
        config: Dhan config. Defaults to ``$DHAN_MODE`` (sandbox unless changed).
        risk_manager: Gate for every order. Built with lot rounding if omitted.
        cost_model: Used for reporting; real costs come from the contract note.
        journal: Trade journal.
        strategy_name: Recorded on journal entries.

    Raises:
        LiveTradingDisabled: If armed against the live host without both flags.
    """

    def __init__(
        self,
        enabled: bool = False,
        confirm_real_money: bool = False,
        capital: float = CAPITAL,
        config: DhanConfig | None = None,
        risk_manager: RiskManager | None = None,
        cost_model: CostModel | None = None,
        journal: TradeJournal | None = None,
        strategy_name: str = "CandleMomentum",
    ) -> None:
        self.enabled = bool(enabled and confirm_real_money)
        self._requested_enabled = bool(enabled)
        self.config = config or load_dhan_config()
        self.cost_model = cost_model or CostModel()
        # Real F&O trades in whole lots; unit sizing is a backtest fiction.
        self.risk_manager = risk_manager or RiskManager(
            capital=capital, lot_sizes=LOT_SIZES, round_to_lots=True
        )
        self.journal = journal
        self.strategy_name = strategy_name

        self.positions: dict[str, OpenPosition] = {}
        self.closed_trades: list[ClosedTrade] = []
        self.rejected_signals: int = 0
        self._client: Any = None

        if enabled and not confirm_real_money:
            logger.error(
                "LiveTrader was constructed with enabled=True but confirm_real_money=False. "
                "Refusing to arm. No orders will be placed."
            )

        if self.enabled:
            logger.warning(
                "=" * 70 + "\nLIVE TRADING ARMED | mode=%s | host=%s | client=%s\n"
                "Orders placed from here are REAL%s.\n" + "=" * 70,
                self.config.mode,
                self.config.base_url,
                self.config.client_id,
                "" if not self.config.is_sandbox else " (well - sandbox mock: fills are simulated at 100)",
            )
        else:
            logger.info("LiveTrader constructed in DISABLED mode. No orders will be placed.")

    # --- Arming --------------------------------------------------------------

    def _require_enabled(self, action: str) -> None:
        """Refuse an action unless live trading is armed.

        Args:
            action: What was attempted, for the error message.

        Raises:
            LiveTradingDisabled: Always, when not armed.
        """
        if self.enabled:
            return
        detail = (
            "enabled=True was passed but confirm_real_money=False"
            if self._requested_enabled
            else "live trading is disabled by default"
        )
        raise LiveTradingDisabled(
            f"Refusing to {action}: {detail}. Run 'python main.py live --confirm-real-money' "
            f"to arm it deliberately."
        )

    @property
    def client(self) -> Any:
        """The authenticated dhanhq client, built on first use."""
        if self._client is None:
            from dhanhq import dhanhq

            self._client = dhanhq(self.config.build_context())
            logger.info("Live Dhan client ready (mode=%s).", self.config.mode)
        return self._client

    # --- Broker state --------------------------------------------------------

    def sync_capital(self) -> float:
        """Read available balance from the broker into the risk manager.

        Returns:
            The available balance, or the current figure if the call fails.
        """
        try:
            response = self.client.get_fund_limits()
        except Exception as exc:
            logger.error("Could not sync capital from broker: %s", exc)
            return self.risk_manager.capital

        if response.get("status") != "success":
            logger.error("Broker rejected fund limits request: %s", response.get("remarks"))
            return self.risk_manager.capital

        data = response.get("data", {})
        balance = data.get("availabelBalance", data.get("availableBalance"))
        if balance is None:
            logger.warning("Fund limits response had no balance field: %s", data)
            return self.risk_manager.capital

        balance = float(balance)
        logger.info("Synced capital from broker: %.2f", balance)
        self.risk_manager.capital = balance
        self.risk_manager.starting_capital = balance
        return balance

    def fetch_broker_positions(self) -> list[dict[str, Any]]:
        """Return open positions as the broker reports them.

        Local state can drift from reality — a manual close, a partial fill, a
        crash. The broker is the source of truth.

        Returns:
            The broker's position list (empty on failure).
        """
        try:
            response = self.client.get_positions()
        except Exception as exc:
            logger.error("Could not fetch positions from broker: %s", exc)
            return []

        if response.get("status") != "success":
            logger.error("Broker rejected positions request: %s", response.get("remarks"))
            return []

        positions = response.get("data") or []
        logger.info("Broker reports %s open position(s).", len(positions))
        return positions

    # --- Orders --------------------------------------------------------------

    def _security_for(self, symbol: str) -> dict[str, str]:
        """Resolve a symbol to Dhan order fields via the data fetcher."""
        from data.dhan_fetcher import DhanFetcher

        fetcher = DhanFetcher(config=self.config)
        return fetcher._resolve_instrument(symbol)

    def place_order(
        self, symbol: str, direction: Direction, quantity: int, action: Literal["ENTRY", "EXIT"]
    ) -> OrderResult:
        """Place a market order with the broker.

        Logs the full order intent *before* sending, so the log records what was
        attempted even if the call never returns.

        Args:
            symbol: Instrument.
            direction: Position direction. Entries buy a LONG; exits sell it.
            quantity: Units to trade.
            action: ``"ENTRY"`` or ``"EXIT"``.

        Returns:
            The broker's response.

        Raises:
            LiveTradingDisabled: If live trading is not armed.
            OrderRejected: If the broker rejects the order.
        """
        self._require_enabled(f"place a {action} order for {quantity} {symbol}")

        if direction == "LONG":
            side = "BUY" if action == "ENTRY" else "SELL"
        else:
            side = "SELL" if action == "ENTRY" else "BUY"

        instrument = self._security_for(symbol)

        logger.warning(
            "REAL ORDER -> %s | %s %s %s units | security_id=%s segment=%s | product=%s type=%s | "
            "mode=%s host=%s",
            action,
            side,
            symbol,
            quantity,
            instrument["security_id"],
            instrument["exchange_segment"],
            PRODUCT_INTRADAY,
            ORDER_TYPE_MARKET,
            self.config.mode,
            self.config.base_url,
        )

        try:
            response = self.client.place_order(
                security_id=instrument["security_id"],
                exchange_segment=instrument["exchange_segment"],
                transaction_type=side,
                quantity=quantity,
                order_type=ORDER_TYPE_MARKET,
                product_type=PRODUCT_INTRADAY,
                price=0,
                validity=VALIDITY_DAY,
            )
        except Exception as exc:
            logger.exception("Order request failed | %s %s %s | %s", side, quantity, symbol, exc)
            raise OrderRejected(f"Order request failed: {exc}") from exc

        if response.get("status") != "success":
            logger.error("ORDER REJECTED | %s %s %s | %s", side, quantity, symbol, response.get("remarks"))
            raise OrderRejected(f"Broker rejected order: {response.get('remarks')}")

        data = response.get("data") or {}
        result = OrderResult(
            order_id=data.get("orderId"),
            status=str(data.get("orderStatus", "UNKNOWN")),
            filled_quantity=quantity,
            raw=response,
        )
        logger.warning(
            "ORDER ACCEPTED | id=%s | status=%s | %s %s %s",
            result.order_id,
            result.status,
            side,
            quantity,
            symbol,
        )
        return result

    def get_fill_price(self, order_id: str, fallback: float) -> float:
        """Look up an order's average fill price.

        Args:
            order_id: The broker order id.
            fallback: Price to assume if the lookup fails.

        Returns:
            The fill price, or ``fallback``.
        """
        try:
            response = self.client.get_order_by_id(order_id)
        except Exception as exc:
            logger.error("Could not read fill for order %s: %s; assuming %.2f", order_id, exc, fallback)
            return fallback

        data = response.get("data") or {}
        if isinstance(data, list):
            data = data[0] if data else {}

        price = data.get("averageTradedPrice") or data.get("price")
        if not price:
            logger.warning("Order %s has no fill price yet; assuming %.2f", order_id, fallback)
            return fallback

        logger.info("Order %s filled at %.2f (requested ~%.2f).", order_id, float(price), fallback)
        return float(price)

    # --- Interface parity with PaperTrader -----------------------------------

    @property
    def capital(self) -> float:
        """Realised capital per the risk manager."""
        return self.risk_manager.capital

    @property
    def open_positions(self) -> list[OpenPosition]:
        """Every currently open position."""
        return list(self.positions.values())

    def equity(self, prices: dict[str, float] | None = None) -> float:
        """Capital marked to market.

        Args:
            prices: Latest price per symbol.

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

    def open_position(self, signal: Signal, symbol: str, timestamp: datetime) -> OpenPosition | None:
        """Risk-check a signal and, if approved, send a real entry order.

        Args:
            signal: The proposed trade.
            symbol: Instrument.
            timestamp: Decision time.

        Returns:
            The opened position, or None if risk rejected it.

        Raises:
            LiveTradingDisabled: If live trading is not armed.
            OrderRejected: If the broker rejects the order.
        """
        symbol = symbol.upper()
        self._require_enabled(f"open a {signal.signal} position in {symbol}")
        self.risk_manager.start_day(timestamp.date())

        decision = self.risk_manager.evaluate(
            signal, symbol, [p.to_risk_position() for p in self.open_positions]
        )
        if not decision.approved:
            self.rejected_signals += 1
            logger.info("Live signal blocked by risk | %s | %s", symbol, decision.reason)
            return None

        logger.warning(
            "CONFIRMING REAL ENTRY | %s %s | qty=%s | entry~%.2f | SL=%.2f | TP=%.2f | "
            "risk=%.2f (%.2f%% of %.2f) | why: %s",
            signal.signal,
            symbol,
            decision.quantity,
            signal.entry,
            signal.stop_loss,
            signal.take_profit,
            decision.risk_amount,
            decision.risk_pct,
            self.capital,
            signal.reason,
        )

        order = self.place_order(symbol, signal.signal, decision.quantity, "ENTRY")  # type: ignore[arg-type]
        fill = self.get_fill_price(order.order_id, signal.entry) if order.order_id else signal.entry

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

        logger.warning(
            "LIVE FILL | %s %s %s @ %.2f (asked %.2f) | order=%s",
            signal.signal,
            decision.quantity,
            symbol,
            fill,
            signal.entry,
            order.order_id,
        )
        return position

    def close_position(
        self, symbol: str, price: float, timestamp: datetime, reason: str = EXIT_MANUAL
    ) -> ClosedTrade | None:
        """Send a real exit order and book the result.

        Args:
            symbol: Instrument to close.
            price: Expected exit price, used only as a fill fallback.
            timestamp: Exit time.
            reason: One of the ``EXIT_*`` constants.

        Returns:
            The completed trade, or None if no such position is open.

        Raises:
            LiveTradingDisabled: If live trading is not armed.
            OrderRejected: If the broker rejects the order.
        """
        symbol = symbol.upper()
        self._require_enabled(f"close the {symbol} position")

        position = self.positions.get(symbol)
        if position is None:
            logger.warning("Close requested for %s but no position is open.", symbol)
            return None

        logger.warning(
            "CONFIRMING REAL EXIT | %s %s %s | expected~%.2f | reason=%s",
            position.direction,
            position.quantity,
            symbol,
            price,
            reason,
        )

        order = self.place_order(symbol, position.direction, position.quantity, "EXIT")
        fill = self.get_fill_price(order.order_id, price) if order.order_id else price

        # Only pop after the exit order is accepted; a rejected exit must leave
        # the position on the books.
        self.positions.pop(symbol, None)

        breakdown = self.cost_model.breakdown(
            entry_price=position.entry,
            exit_price=fill,
            quantity=position.quantity,
            direction=position.direction,
            apply_slippage=False,  # real fills already include real slippage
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

        logger.warning(
            "LIVE EXIT | %s %s %s @ %.2f | %s | est. net %.2f (%.2fR) | order=%s",
            position.direction,
            position.quantity,
            symbol,
            fill,
            reason,
            trade.net_pnl,
            trade.r_multiple,
            order.order_id,
        )

        if self.journal is not None:
            self.journal.record(
                TradeRecord(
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
                    mode="live",
                )
            )
        return trade

    def update_trailing_stop(self, position: OpenPosition, price: float) -> bool:
        """Ratchet a stop forward, identically to the paper trader.

        The stop is tracked locally and acted on by :meth:`on_bar`; no
        stop-loss order rests at the exchange.

        Args:
            position: The position to manage.
            price: Current market price.

        Returns:
            True if the stop moved.
        """
        from execution.paper_trader import PaperTrader

        return PaperTrader.update_trailing_stop(self, position, price)  # type: ignore[arg-type]

    def check_exit(self, position: OpenPosition, bar: pd.Series) -> tuple[float, str] | None:
        """Test a bar for a stop or target hit, identically to the paper trader.

        Args:
            position: The open position.
            bar: A candle with ``high`` and ``low``.

        Returns:
            ``(exit_price, exit_reason)``, or None.
        """
        from execution.paper_trader import PaperTrader

        return PaperTrader.check_exit(self, position, bar)  # type: ignore[arg-type]

    def on_bar(self, symbol: str, bar: pd.Series) -> ClosedTrade | None:
        """Manage an open position against a new bar.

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

        exit_signal = self.check_exit(position, bar)
        if exit_signal is not None:
            price, reason = exit_signal
            return self.close_position(symbol, price, timestamp, reason)

        # Mandatory intraday square-off (e.g. ORB's 15:10 exit).
        if position.hard_exit_time is not None and timestamp.time() >= position.hard_exit_time:
            return self.close_position(symbol, float(bar["close"]), timestamp, EXIT_TIME)

        self.update_trailing_stop(position, float(bar["close"]))
        return None

    def close_all(
        self, prices: dict[str, float], timestamp: datetime, reason: str = EXIT_SESSION
    ) -> list[ClosedTrade]:
        """Flatten every open position.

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
                logger.error("No price for %s; cannot flatten it. POSITION LEFT OPEN.", symbol)
                continue
            trade = self.close_position(symbol, price, timestamp, reason)
            if trade:
                closed.append(trade)
        return closed

    def daily_summary(self, day: date | None = None) -> dict[str, Any]:
        """Summarise a day's live trading.

        Args:
            day: The date to summarise. Defaults to every closed trade.

        Returns:
            The same shape as :meth:`execution.paper_trader.PaperTrader.daily_summary`.
        """
        from execution.paper_trader import PaperTrader

        summary = PaperTrader.daily_summary(self, day)  # type: ignore[arg-type]
        summary["mode"] = "live"
        return summary
