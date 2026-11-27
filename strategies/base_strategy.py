"""Abstract base class every strategy implements.

The point of this module is the contract: whatever a strategy does internally, it
returns a :class:`Signal` from :meth:`BaseStrategy.generate_signal`, so the
backtester, paper trader, and live trader can drive any strategy identically.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import pandas as pd

logger = logging.getLogger(__name__)

SignalType = Literal["LONG", "SHORT", "WAIT"]

REQUIRED_COLUMNS: Final[list[str]] = ["timestamp", "open", "high", "low", "close", "volume"]


@dataclass
class Signal:
    """A strategy's decision for the current bar.

    ``WAIT`` means no trade; ``entry``, ``stop_loss``, and ``take_profit`` are
    meaningless in that case and conventionally left at 0.

    Attributes:
        signal: ``"LONG"``, ``"SHORT"``, or ``"WAIT"``.
        entry: Intended entry price.
        stop_loss: Protective stop price.
        take_profit: Profit target price.
        confidence: 0.0-1.0 conviction in this setup.
        reason: Plain-English explanation, surfaced to Telegram and the journal.
        regime: Market regime at signal time, when known.
        metadata: Strategy-specific extras (ATR, body ratio, etc.).
    """

    signal: SignalType
    entry: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    confidence: float = 0.0
    reason: str = ""
    regime: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_actionable(self) -> bool:
        """True when this signal asks for a trade (i.e. is not WAIT)."""
        return self.signal in ("LONG", "SHORT")

    @property
    def risk_per_unit(self) -> float:
        """Distance from entry to stop, in price terms. Zero for WAIT."""
        if not self.is_actionable:
            return 0.0
        return abs(self.entry - self.stop_loss)

    @property
    def reward_risk_ratio(self) -> float:
        """Target distance divided by stop distance. Zero when undefined."""
        risk = self.risk_per_unit
        if risk <= 0:
            return 0.0
        return abs(self.take_profit - self.entry) / risk

    def as_dict(self) -> dict[str, Any]:
        """Return the signal as a plain dict (the interface the spec names)."""
        return {
            "signal": self.signal,
            "entry": self.entry,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "confidence": self.confidence,
            "reason": self.reason,
            "regime": self.regime,
            "metadata": self.metadata,
        }

    @classmethod
    def wait(cls, reason: str, regime: str | None = None, **metadata: Any) -> "Signal":
        """Build a WAIT signal with an explanation.

        Args:
            reason: Why no trade is being taken.
            regime: Market regime, if known.
            **metadata: Extra context to record.

        Returns:
            A non-actionable signal.
        """
        return cls(signal="WAIT", reason=reason, regime=regime, metadata=dict(metadata))


@dataclass
class PositionView:
    """A read-only snapshot of an open position, passed to :meth:`manage_position`.

    Kept free of any execution-layer type so strategies never import from
    ``execution`` (the dependency only ever points the other way).

    Attributes:
        direction: ``"LONG"`` or ``"SHORT"``.
        entry: Fill price.
        initial_stop: Stop set at entry; defines 1R.
        stop_loss: Current stop (may already have been trailed).
        take_profit: Target price.
        bars_held: Completed bars since entry.
    """

    direction: str
    entry: float
    initial_stop: float
    stop_loss: float
    take_profit: float
    bars_held: int

    @property
    def risk_per_unit(self) -> float:
        """Distance from entry to the original stop: 1R."""
        return abs(self.entry - self.initial_stop)

    def r_multiple(self, price: float) -> float:
        """How many R the trade is up at ``price`` (negative if offside)."""
        risk = self.risk_per_unit
        if risk <= 0:
            return 0.0
        move = (price - self.entry) if self.direction == "LONG" else (self.entry - price)
        return move / risk


@dataclass
class ExitAction:
    """An instruction returned by :meth:`manage_position`.

    Either close the position now (``kind="EXIT"``, with ``price`` and ``reason``)
    or move the protective stop (``kind="SET_STOP"``, with ``stop``).

    Attributes:
        kind: ``"EXIT"`` or ``"SET_STOP"``.
        price: Exit price, for an EXIT.
        reason: Exit reason recorded in the journal, for an EXIT.
        stop: New stop price, for a SET_STOP.
    """

    kind: Literal["EXIT", "SET_STOP"]
    price: float | None = None
    reason: str | None = None
    stop: float | None = None

    @classmethod
    def exit(cls, price: float, reason: str) -> "ExitAction":
        """Build an EXIT action."""
        return cls(kind="EXIT", price=price, reason=reason)

    @classmethod
    def set_stop(cls, stop: float) -> "ExitAction":
        """Build a SET_STOP action."""
        return cls(kind="SET_STOP", stop=stop)


class BaseStrategy(ABC):
    """Base class for all strategies.

    Subclasses must implement :meth:`generate_signal`. Everything else here is
    shared plumbing: validation, parameter tracking, and the adaptive-engine hook.

    Args:
        name: Human-readable strategy name, used in logs and the journal.
        params: Tunable parameters. The adaptive engine adjusts these — and only
            these — never the strategy's logic.
    """

    #: Bars required before the strategy can produce a signal. Subclasses override.
    min_bars: int = 50

    #: Whether this is an intraday strategy. Intraday strategies are flattened at
    #: the end of each session in a backtest; swing strategies (False) hold across
    #: days. Drives the backtester's session-close behaviour.
    intraday: bool = True

    #: Whether the strategy manages its own exits via :meth:`manage_position`.
    #: When True, the execution layer's built-in R-ratchet is disabled so it does
    #: not fight the strategy's trailing logic.
    manages_exits: bool = False

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        self.name = name
        self.params: dict[str, Any] = dict(params or {})
        self.logger = logging.getLogger(f"{__name__}.{name}")

    def precompute(self, full_df: pd.DataFrame) -> None:
        """Optional performance hook: precompute anything cacheable over the
        whole backtest range, once, instead of recomputing it from scratch
        on every bar's growing slice.

        Called at most once, by :meth:`backtesting.backtest_engine.BacktestEngine.run`,
        with the complete candle range that backtest will walk — BEFORE the
        per-bar loop starts. The default here is a no-op: a strategy that
        doesn't override it is completely unaffected (same code path, same
        computation, same output as before this method existed). A strategy
        that does override it caches its own indicators keyed to the exact
        input it was given; every one of its own per-bar helpers must then
        prove — not assume — that (a) the cached value at row i equals what
        it would have computed calling itself fresh with ``df.iloc[:i+1]``
        alone (only true for strictly causal/backward-looking computations —
        no ``.shift(-1)``, no forward-looking window), and (b) it falls back
        to its original, unchanged computation whenever the cache can't be
        trusted (wrong length, mismatched boundary timestamps) rather than
        ever returning a value it hasn't verified. See
        Brain/06 Decisions/Decision - Epoch C Performance Optimization.md.

        Args:
            full_df: The complete OHLCV range :meth:`BacktestEngine.run` is
                about to walk, ascending by timestamp, already sorted and
                index-reset.
        """
        return None

    @abstractmethod
    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Evaluate the latest bar and decide what to do.

        Args:
            df: OHLCV candles, ascending by timestamp. The last row is the bar
                being evaluated.

        Returns:
            A :class:`Signal`. Always return one — use :meth:`Signal.wait` rather
            than returning None.
        """
        raise NotImplementedError

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        """Optionally manage an open position each bar (custom exits/trailing).

        Called by the backtester and live scanner once per bar while a position is
        open, but only when :attr:`manages_exits` is True. The default is a no-op;
        strategies that need trailing stops beyond the built-in R-ratchet, signal
        reversals, or time-based exits override it.

        Args:
            position: A snapshot of the open position.
            df: OHLCV candles up to and including the current bar.

        Returns:
            An :class:`ExitAction` to close or re-stop the position, or None to
            leave it as-is.
        """
        return None

    def validate_data(self, df: pd.DataFrame) -> str | None:
        """Check that ``df`` is usable by this strategy.

        Args:
            df: Candles to check.

        Returns:
            An error message, or None if the data is fine.
        """
        if df is None or df.empty:
            return "No data supplied."

        missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
        if missing:
            return f"Missing required column(s): {', '.join(missing)}."

        if len(df) < self.min_bars:
            return f"Need at least {self.min_bars} bars, got {len(df)}."

        return None

    def update_params(self, changes: dict[str, Any], reason: str = "") -> None:
        """Apply parameter changes, logging each one.

        Called by the adaptive engine. Only tunes filters and sizing — a strategy
        should never expose its core logic through this door.

        Args:
            changes: Parameter names mapped to their new values.
            reason: Plain-English justification, recorded in the log.
        """
        for key, value in changes.items():
            previous = self.params.get(key)
            self.params[key] = value
            self.logger.info(
                "Param adapted | %s: %s -> %s | %s", key, previous, value, reason or "no reason given"
            )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, params={self.params!r})"
