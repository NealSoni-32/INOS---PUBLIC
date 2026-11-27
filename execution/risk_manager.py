"""Pre-trade risk control.

Every order — paper or live — passes through :meth:`RiskManager.evaluate` before
it reaches a broker. The manager is the single place that can say no, and it says
no for five reasons:

* the daily loss limit is spent,
* too many positions are already open,
* this instrument already has a position,
* a correlated instrument is already positioned the same way, or
* the position sizes to zero units at the allowed risk.

Sizing is driven by stop distance, not by capital: risk 1% of capital, divide by
the per-unit stop distance, and that's the quantity. A wider stop therefore buys
fewer units for the same rupee risk.

Every decision is logged, approved or not.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final, Literal

from config.settings import (
    CAPITAL,
    CORRELATION_GROUPS,
    LOT_SIZES,
    MAX_DAILY_LOSS_PCT,
    MAX_OPEN_POSITIONS,
    RISK_PER_TRADE_PCT,
)
from strategies.base_strategy import Signal

logger = logging.getLogger(__name__)

Direction = Literal["LONG", "SHORT"]


@dataclass
class Position:
    """An open position, as the risk manager sees it.

    Attributes:
        symbol: Instrument.
        direction: ``"LONG"`` or ``"SHORT"``.
        quantity: Units held.
        entry: Fill price.
        stop_loss: Current stop.
    """

    symbol: str
    direction: Direction
    quantity: int
    entry: float
    stop_loss: float

    @property
    def risk_amount(self) -> float:
        """Rupees still at risk if the stop fills."""
        return abs(self.entry - self.stop_loss) * self.quantity


@dataclass
class RiskDecision:
    """The verdict on a proposed trade.

    Attributes:
        approved: Whether the trade may proceed.
        quantity: Units to trade (0 when rejected).
        reason: Plain-English justification.
        risk_amount: Rupees at risk if the stop fills.
        risk_pct: That risk as a percentage of capital.
        checks: Each named check mapped to whether it passed.
    """

    approved: bool
    quantity: int
    reason: str
    risk_amount: float = 0.0
    risk_pct: float = 0.0
    checks: dict[str, bool] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return the decision as a plain dict."""
        return {
            "approved": self.approved,
            "quantity": self.quantity,
            "reason": self.reason,
            "risk_amount": round(self.risk_amount, 2),
            "risk_pct": round(self.risk_pct, 3),
            "checks": self.checks,
        }


class RiskManager:
    """Enforces per-trade and per-day risk limits, and sizes positions.

    Args:
        capital: Starting capital in rupees.
        risk_per_trade_pct: Percent of capital to risk per trade.
        max_daily_loss_pct: Percent of capital that stops trading for the day.
        max_open_positions: Hard cap on concurrent positions.
        correlation_groups: Named groups of instruments that move together.
        lot_sizes: Units per lot. When a symbol is listed, quantities are
            rounded down to whole lots.
        round_to_lots: Enforce whole-lot quantities for symbols in ``lot_sizes``.

            Defaults to **False**, which is deliberate and worth understanding.

            Backtests and paper trading run on index series (``^NSEI``,
            ``^NSEBANK``) — the index itself, which cannot be bought in lots or
            at all. Sizing there is naturally in index units, so lot rounding
            would be modelling a contract we aren't trading.

            Live F&O is the opposite: NIFTY trades in lots of 75, so
            ``LiveTrader`` forces this to True. Be aware that flipping it on
            makes small accounts untradeable *and this is correct*: at ₹1,00,000
            with 1% risk the budget is ₹1,000, while one NIFTY lot with a
            50-point stop risks ₹3,750. Taking that trade is a 3.75% risk, not a
            1% one. To trade one lot inside a 1% budget you need roughly
            ₹3,75,000 (NIFTY), ₹1,75,000 (BANKNIFTY), or ₹5,00,000 (MCX Gold) —
            or a wider risk budget, or tighter stops. The manager will refuse
            rather than quietly exceed the limit you set.
    """

    def __init__(
        self,
        capital: float = CAPITAL,
        risk_per_trade_pct: float = RISK_PER_TRADE_PCT,
        max_daily_loss_pct: float = MAX_DAILY_LOSS_PCT,
        max_open_positions: int = MAX_OPEN_POSITIONS,
        correlation_groups: dict[str, list[str]] | None = None,
        lot_sizes: dict[str, int] | None = None,
        round_to_lots: bool = False,
    ) -> None:
        self.capital = capital
        self.starting_capital = capital
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_open_positions = max_open_positions
        self.correlation_groups = correlation_groups or CORRELATION_GROUPS
        self.lot_sizes = lot_sizes if lot_sizes is not None else LOT_SIZES
        self.round_to_lots = round_to_lots

        self.daily_pnl: float = 0.0
        self.trading_day: date | None = None
        self.halted: bool = False

    # --- Daily bookkeeping ---------------------------------------------------

    def start_day(self, day: date) -> None:
        """Reset daily counters for a new trading day.

        Args:
            day: The trading date.
        """
        if self.trading_day == day:
            return
        self.trading_day = day
        self.daily_pnl = 0.0
        self.halted = False
        logger.info(
            "Risk day opened | %s | capital=%.2f | daily loss limit=%.2f",
            day,
            self.capital,
            self.max_daily_loss_amount,
        )

    def record_trade_result(self, pnl: float, day: date | None = None) -> None:
        """Book a closed trade's P&L against the day's loss budget.

        Args:
            pnl: Net P&L of the closed trade.
            day: The trading date, used to roll the counter over automatically.
        """
        if day is not None:
            self.start_day(day)

        self.daily_pnl += pnl
        self.capital += pnl

        logger.info(
            "Risk booked trade | pnl=%.2f | daily_pnl=%.2f | capital=%.2f", pnl, self.daily_pnl, self.capital
        )

        if self.daily_pnl <= -self.max_daily_loss_amount and not self.halted:
            self.halted = True
            logger.warning(
                "DAILY LOSS LIMIT HIT | daily_pnl=%.2f breached -%.2f (%.1f%% of capital). "
                "Trading halted for %s.",
                self.daily_pnl,
                self.max_daily_loss_amount,
                self.max_daily_loss_pct,
                self.trading_day,
            )

    @property
    def max_daily_loss_amount(self) -> float:
        """Rupee loss that halts trading for the day."""
        return self.starting_capital * self.max_daily_loss_pct / 100

    @property
    def risk_per_trade_amount(self) -> float:
        """Rupees to risk on a single trade."""
        return self.capital * self.risk_per_trade_pct / 100

    @property
    def daily_loss_remaining(self) -> float:
        """Rupees of loss budget left today (0 once halted)."""
        return max(0.0, self.max_daily_loss_amount + min(self.daily_pnl, 0.0))

    # --- Sizing --------------------------------------------------------------

    def position_size(self, entry: float, stop_loss: float, symbol: str = "") -> int:
        """Size a position so a stop-out costs exactly the per-trade risk budget.

        Args:
            entry: Intended entry price.
            stop_loss: Protective stop price.
            symbol: Used to round to whole lots when a lot size is known.

        Returns:
            Quantity in units (0 if even one lot would exceed the risk budget).

        Raises:
            ValueError: If the stop distance is zero.
        """
        stop_distance = abs(entry - stop_loss)
        if stop_distance <= 0:
            raise ValueError("Stop distance is zero; cannot size a position.")

        raw_quantity = self.risk_per_trade_amount / stop_distance
        lot_size = self.lot_sizes.get(symbol.upper()) if self.round_to_lots else None

        if not lot_size:
            return int(math.floor(raw_quantity))

        lots = int(math.floor(raw_quantity / lot_size))
        if lots < 1:
            one_lot_risk = lot_size * stop_distance
            logger.warning(
                "Sizing | %s | one lot (%s units) risks %.2f = %.1f%% of capital, over the "
                "%.2f (%.1f%%) budget - no trade. Need ~%.0f capital to take one lot at this "
                "risk and stop distance.",
                symbol,
                lot_size,
                one_lot_risk,
                one_lot_risk / self.capital * 100 if self.capital else 0,
                self.risk_per_trade_amount,
                self.risk_per_trade_pct,
                one_lot_risk / (self.risk_per_trade_pct / 100),
            )
            return 0
        return lots * lot_size

    # --- Correlation ---------------------------------------------------------

    def _group_for(self, symbol: str) -> str | None:
        """The correlation group containing ``symbol``, if any."""
        symbol = symbol.upper()
        for group, members in self.correlation_groups.items():
            if symbol in members:
                return group
        return None

    def correlated_conflict(
        self, symbol: str, direction: Direction, open_positions: list[Position]
    ) -> Position | None:
        """Find an open position that is correlated and pointing the same way.

        Two same-direction longs on NIFTY and BANKNIFTY are one bet with two
        tickets: the risk is concentrated, not diversified.

        Args:
            symbol: The instrument being considered.
            direction: The proposed direction.
            open_positions: Currently open positions.

        Returns:
            The conflicting position, or None.
        """
        group = self._group_for(symbol)
        if group is None:
            return None

        for position in open_positions:
            if position.symbol.upper() == symbol.upper():
                continue
            if position.direction != direction:
                continue
            if self._group_for(position.symbol) == group:
                return position
        return None

    # --- The gate ------------------------------------------------------------

    def evaluate(
        self, signal: Signal, symbol: str, open_positions: list[Position] | None = None
    ) -> RiskDecision:
        """Decide whether a signal may become an order, and at what size.

        Args:
            signal: The strategy's proposed trade.
            symbol: The instrument.
            open_positions: Currently open positions.

        Returns:
            The decision, always with a reason. Rejections carry ``quantity=0``.
        """
        open_positions = open_positions or []
        symbol = symbol.upper()
        checks: dict[str, bool] = {}

        def reject(reason: str) -> RiskDecision:
            decision = RiskDecision(approved=False, quantity=0, reason=reason, checks=checks)
            logger.info("Risk REJECTED | %s | %s", symbol, reason)
            return decision

        if not signal.is_actionable:
            checks["actionable"] = False
            return reject(f"Signal is {signal.signal}, nothing to size.")
        checks["actionable"] = True

        # 1. Daily loss limit.
        limit_ok = not self.halted
        checks["daily_loss_limit"] = limit_ok
        if not limit_ok:
            return reject(
                f"Daily loss limit reached (P&L {self.daily_pnl:.2f} vs limit "
                f"-{self.max_daily_loss_amount:.2f}). No more trades today."
            )

        # 2. Position count.
        count_ok = len(open_positions) < self.max_open_positions
        checks["max_open_positions"] = count_ok
        if not count_ok:
            return reject(
                f"Already holding {len(open_positions)} positions (max {self.max_open_positions})."
            )

        # 3. No doubling up on the same instrument.
        already_open = any(position.symbol.upper() == symbol for position in open_positions)
        checks["no_duplicate"] = not already_open
        if already_open:
            return reject(f"Already holding a {symbol} position.")

        # 4. Correlation.
        conflict = self.correlated_conflict(symbol, signal.signal, open_positions)  # type: ignore[arg-type]
        checks["correlation"] = conflict is None
        if conflict is not None:
            group = self._group_for(symbol)
            return reject(
                f"Already {conflict.direction} {conflict.symbol}, which is correlated with "
                f"{symbol} (group '{group}'). Taking both is one bet at double size."
            )

        # 5. Sizing.
        try:
            quantity = self.position_size(signal.entry, signal.stop_loss, symbol)
        except ValueError as exc:
            checks["sizing"] = False
            return reject(str(exc))

        # A strategy may ask for a smaller size (the adaptive engine uses this).
        multiplier = float(signal.metadata.get("size_multiplier", 1.0))
        if multiplier != 1.0:
            lot_size = self.lot_sizes.get(symbol) if self.round_to_lots else None
            scaled = quantity * multiplier
            if lot_size:
                scaled = max(0, int(scaled // lot_size) * lot_size)
            quantity = int(scaled)
            logger.info("Sizing | %s | size multiplier %.2f applied -> %s units.", symbol, multiplier, quantity)

        checks["sizing"] = quantity > 0
        if quantity <= 0:
            return reject(
                f"Position sizes to 0 units: stop is {abs(signal.entry - signal.stop_loss):.2f} away "
                f"and the risk budget is only {self.risk_per_trade_amount:.2f}."
            )

        risk_amount = abs(signal.entry - signal.stop_loss) * quantity
        risk_pct = risk_amount / self.capital * 100 if self.capital else 0.0

        # 6. The sized position must still fit the remaining daily budget.
        fits_day = risk_amount <= self.daily_loss_remaining
        checks["fits_daily_budget"] = fits_day
        if not fits_day:
            return reject(
                f"Trade risks {risk_amount:.2f} but only {self.daily_loss_remaining:.2f} of the "
                f"daily loss budget is left."
            )

        decision = RiskDecision(
            approved=True,
            quantity=quantity,
            reason=(
                f"Approved {quantity} units: {risk_amount:.2f} at risk "
                f"({risk_pct:.2f}% of capital), stop {abs(signal.entry - signal.stop_loss):.2f} away."
            ),
            risk_amount=risk_amount,
            risk_pct=risk_pct,
            checks=checks,
        )
        logger.info(
            "Risk APPROVED | %s %s | qty=%s | risk=%.2f (%.2f%%) | open=%s/%s",
            symbol,
            signal.signal,
            quantity,
            risk_amount,
            risk_pct,
            len(open_positions),
            self.max_open_positions,
        )
        return decision

    def snapshot(self) -> dict[str, Any]:
        """Current risk state, for the dashboard and Telegram ``/status``."""
        return {
            "capital": round(self.capital, 2),
            "starting_capital": round(self.starting_capital, 2),
            "daily_pnl": round(self.daily_pnl, 2),
            "daily_loss_limit": round(self.max_daily_loss_amount, 2),
            "daily_loss_remaining": round(self.daily_loss_remaining, 2),
            "risk_per_trade": round(self.risk_per_trade_amount, 2),
            "max_open_positions": self.max_open_positions,
            "halted": self.halted,
            "trading_day": self.trading_day.isoformat() if self.trading_day else None,
        }
