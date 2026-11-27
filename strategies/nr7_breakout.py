"""NR7 range-compression trend-day capture.

**Structural hypothesis being tested, not assumed true:** volatility clusters.
A multi-day compression — NR7, yesterday's high-low range being the narrowest
of the last 7 trading days — statistically precedes expansion. On a genuine
trend day the entire day's move is the payoff: one trade, trailed to the
close, maximizes captured move per unit of cost, which the brief for this
strategy calls "the most cost-efficient intraday structure possible." Built to
find out whether that claim survives contact with the actual cost model, not
to assume it does — see ``TUNING_LOG.md``.

Rules:

* **Setup (from yesterday):** yesterday's range was the narrowest of the last
  7 trading days (NR7), its close sat within 25% of its high (bullish coil) or
  within 25% of its low (bearish coil), **and** yesterday's own range was no
  more than 1.5% of its close — real compression, not a wide day that
  happens to be the narrowest of a wide bunch.
* **Entry is a resting stop order, both sides live (OCO), active 09:20-12:00:**
  a buy-stop at yesterday's high + 1 tick, a sell-stop at yesterday's low - 1
  tick. Whichever triggers first is the trade; the other is cancelled.
  Unfilled by 12:00, both cancel for the day.

  **A flagged interpretive choice.** The brief separately labels the coil
  "bullish" or "bearish" but also says "one direction only per day — first fill
  cancels the *other side's* order" — language that only makes sense if both a
  buy-stop and a sell-stop are resting simultaneously (a classic NR7 straddle
  breakout: compression tells you a move is coming, not which way, so you
  bracket both and let the market pick). That is the reading implemented here.
  A stricter reading — trade only in the coil's own bias — is a one-line change
  (gate the trigger check on ``bias``) if that turns out to be the intended rule.
* **Initial stop: yesterday's midpoint**, for whichever side fills — deliberately
  a single fixed reference rather than volatility-scaled, exactly as specified.
* **No fixed target.** Trailed via a chandelier stop on 5-min ATR(14): highest
  high since entry minus 2.5xATR (longs), lowest low since entry plus 2.5xATR
  (shorts) — only ever tightens, via :meth:`manage_position`.
* **Mandatory 15:15 square-off** if the trail hasn't already closed it.

Needs a **separate daily history** (``daily_df``) to detect NR7 and the coil —
the 59-day intraday window doesn't reach back far enough on its own once you
need "narrowest of the last 7 *trading* days" computed correctly around
holidays and weekends.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date as date_type
from datetime import datetime, timedelta
from datetime import time as dt_time
from typing import Any, Final

import numpy as np
import pandas as pd

from config.settings import SESSION_WINDOWS
from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal
from strategies.regime_detector import RegimeDetector, wilder_atr

logger = logging.getLogger(__name__)

EXIT_CHANDELIER: Final[str] = "CHANDELIER_TRAIL"


def _parse_time(text: str) -> dt_time:
    """Parse an ``"HH:MM"`` string into a time."""
    hour, minute = (int(part) for part in text.split(":"))
    return dt_time(hour, minute)


@dataclass
class NR7Setup:
    """Yesterday's setup values, once NR7 + coil + range filter all pass."""

    prev_high: float
    prev_low: float
    prev_close: float
    bias: str  # "LONG" (bullish coil) or "SHORT" (bearish coil), informational

    @property
    def midpoint(self) -> float:
        """Yesterday's midpoint — the shared initial stop reference."""
        return (self.prev_high + self.prev_low) / 2


class NR7BreakoutStrategy(BaseStrategy):
    """Straddle breakout of an NR7 compression, trailed with a chandelier stop.

    Args:
        symbol: Instrument; sets the session window.
        params: Overrides. Recognised keys: ``lookback_days`` (NR7 window,
            default 7), ``coil_fraction`` (default 0.25), ``max_setup_range_pct``
            (default 0.015), ``tick_size`` (default 0.05), ``entry_start``,
            ``entry_cutoff``, ``chandelier_mult`` (default 2.5), ``atr_period``
            (default 14, on 5-min bars), ``hard_exit_time``, ``size_multiplier``.
        daily_df: Longer daily-bar history used to detect the NR7 setup — the
            59-day intraday window alone can't reliably supply a 7-trading-day
            lookback around holiday-shortened weeks.
    """

    manages_exits: bool = True

    def __init__(
        self,
        symbol: str = "NIFTY",
        params: dict[str, Any] | None = None,
        daily_df: pd.DataFrame | None = None,
        regime_detector: RegimeDetector | None = None,
    ) -> None:
        session_open, session_close = SESSION_WINDOWS.get(symbol.upper(), ("09:15", "15:30"))

        defaults: dict[str, Any] = {
            "lookback_days": 7,
            "coil_fraction": 0.25,
            "max_setup_range_pct": 0.015,  # 1.5%
            "tick_size": 0.05,
            "entry_start": dt_time(9, 20),
            "entry_cutoff": dt_time(12, 0),
            "chandelier_mult": 2.5,
            "atr_period": 14,
            "hard_exit_time": dt_time(15, 15),
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})

        super().__init__(name=f"NR7[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        self.session_open = _parse_time(session_open)
        self.daily_df = daily_df

        self._armed_date: date_type | None = None
        #: Tags the entry signal with the market regime, for evidence only —
        #: never read by any decision branch here. Injectable for testing.
        self.regime_detector = regime_detector or RegimeDetector()

    @property
    def min_bars(self) -> int:
        """Bars needed: enough 5-min history to warm ATR(14) plus a day's buffer."""
        return max(80, int(self.params["atr_period"]) * 3 + 20)

    def set_daily_df(self, daily_df: pd.DataFrame) -> None:
        """Attach or replace the longer daily history used for NR7 detection."""
        self.daily_df = daily_df

    # --- Setup: NR7 + coil + range filter --------------------------------------

    def _setup(self, day: date_type) -> tuple[NR7Setup | None, str]:
        """Evaluate yesterday's NR7/coil setup, using only days before ``day``.

        Returns:
            ``(setup_or_None, reason)``.
        """
        if self.daily_df is None or self.daily_df.empty:
            return None, "No daily history attached; cannot evaluate the NR7 setup."

        prior = self.daily_df[self.daily_df["timestamp"].dt.date < day]
        lookback = int(self.params["lookback_days"])
        if len(prior) < lookback:
            return None, "Not enough daily history before today for an NR7 lookback."

        window = prior.iloc[-lookback:]
        ranges = (window["high"] - window["low"]).to_numpy()
        yesterday = window.iloc[-1]
        yesterday_range = float(ranges[-1])

        if yesterday_range <= 0:
            return None, "Yesterday's range is zero; cannot evaluate compression."

        # yesterday_range is itself ranges[-1], so it's always >= ranges.min();
        # it IS the narrowest (NR7) only when it equals that minimum.
        if not np.isclose(yesterday_range, float(ranges.min())):
            return None, (
                f"Yesterday's range ({yesterday_range:.2f}) wasn't the narrowest of the last "
                f"{lookback} days ({ranges.min():.2f}); no NR7 setup."
            )

        prev_close = float(yesterday["close"])
        max_setup_pct = float(self.params["max_setup_range_pct"])
        if prev_close > 0 and (yesterday_range / prev_close) > max_setup_pct:
            return None, (
                f"Yesterday's range is {yesterday_range / prev_close:.2%} of its close "
                f"(> {max_setup_pct:.1%}) — narrowest-of-7 but still not real compression, skipping."
            )

        prev_high, prev_low = float(yesterday["high"]), float(yesterday["low"])
        coil_fraction = float(self.params["coil_fraction"])
        near_high = (prev_high - prev_close) <= coil_fraction * yesterday_range
        near_low = (prev_close - prev_low) <= coil_fraction * yesterday_range

        if not (near_high or near_low):
            return None, "NR7 confirmed but yesterday's close wasn't near either extreme; no coil."

        bias = "LONG" if near_high else "SHORT"
        return NR7Setup(prev_high=prev_high, prev_low=prev_low, prev_close=prev_close, bias=bias), (
            f"NR7 setup: yesterday's range {yesterday_range:.2f} ({yesterday_range / prev_close:.2%} of "
            f"close) was the narrowest of {lookback} days, closing near its "
            f"{'high' if bias == 'LONG' else 'low'} ({bias.lower()} coil)."
        )

    # --- Signal: straddle stop-order entry -------------------------------------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Check whether today's bar has triggered either resting stop order.

        The stop-order fill uses the CURRENT bar's own high/low (a resting order
        fills the instant price reaches it) rather than the next bar's open —
        unlike every other strategy here, this is deliberate: a stop order is not
        a decision made on a completed bar's close, it is a standing order that
        the market itself triggers, and using the triggering bar's own extremes
        (never its close or anything later) introduces no lookahead.

        Args:
            df: 5-min OHLCV candles ascending by timestamp; the last row is the
                current bar.

        Returns:
            A LONG/SHORT signal at the triggered stop level, or WAIT.
        """
        error = self.validate_data(df)
        if error:
            return Signal.wait(error)

        current = df.iloc[-1]
        current_ts = pd.Timestamp(current["timestamp"])
        day = current_ts.date()
        now = current_ts.time()

        if self._armed_date == day:
            return Signal.wait("Already acted on today's NR7 setup.")

        start = self.params["entry_start"]
        cutoff = self.params["entry_cutoff"]
        if now < start:
            return Signal.wait(f"Before the {start:%H:%M} entry window.")
        if now > cutoff:
            self._armed_date = day
            return Signal.wait(f"Past the {cutoff:%H:%M} cancellation time; both stop orders expire unfilled.")

        setup, reason = self._setup(day)
        if setup is None:
            self._armed_date = day
            return Signal.wait(reason)

        tick = float(self.params["tick_size"])
        long_trigger = setup.prev_high + tick
        short_trigger = setup.prev_low - tick

        bar_open = float(current["open"])
        bar_high = float(current["high"])
        bar_low = float(current["low"])

        long_hit = bar_high >= long_trigger
        short_hit = bar_low <= short_trigger

        if not long_hit and not short_hit:
            return Signal.wait(f"Neither stop order triggered yet ({reason})")

        if long_hit and short_hit:
            # Both touched within one bar (a wide whipsaw candle) — take whichever
            # trigger the bar's own open sits closer to, as the more likely first
            # touch. This is a documented approximation, not a certainty: the true
            # intrabar order is unknowable from OHLC alone.
            direction = "LONG" if abs(bar_open - long_trigger) <= abs(bar_open - short_trigger) else "SHORT"
            self.logger.warning(
                "%s: both stop orders triggered in one bar (%.2f-%.2f); took %s as the likely first touch.",
                self.symbol, bar_low, bar_high, direction,
            )
        else:
            direction = "LONG" if long_hit else "SHORT"

        self._armed_date = day
        trigger = long_trigger if direction == "LONG" else short_trigger
        fill = max(trigger, bar_open) if direction == "LONG" else min(trigger, bar_open)
        # Metadata only — doesn't feed any decision above. Consistent with
        # this strategy's own convention of using the triggering bar's own
        # extremes (see the docstring above), not a lookahead risk.
        regime = self.regime_detector.detect(df).regime
        return self._build_signal(direction, fill, setup, reason, regime)

    def _build_signal(
        self, direction: str, entry: float, setup: NR7Setup, reason: str, regime: str | None = None,
    ) -> Signal:
        """Assemble the straddle entry: midpoint stop, no fixed target."""
        stop_loss = setup.midpoint
        risk = abs(entry - stop_loss)
        if risk <= 0:
            return Signal.wait("Entry resolved to the stop price; skipping.")

        # No fixed target — the chandelier trail (manage_position) is the real
        # exit. Set take_profit absurdly far away (100R) purely so it never
        # binds; it exists only because Signal requires a value.
        take_profit = entry + 100 * risk if direction == "LONG" else entry - 100 * risk

        signal = Signal(
            signal=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=0.6,
            regime=regime,
            reason=(
                f"{reason} Stop order triggered {direction} at {entry:.2f}, initial stop at "
                f"yesterday's midpoint ({stop_loss:.2f}); no fixed target, trailed by a "
                f"{float(self.params['chandelier_mult']):.1f}xATR(14) chandelier stop."
            ),
            metadata={
                "prev_high": setup.prev_high,
                "prev_low": setup.prev_low,
                "coil_bias": setup.bias,
                "risk_per_unit": risk,
                "hard_exit_time": self.params["hard_exit_time"],
                "size_multiplier": float(self.params["size_multiplier"]),
            },
        )
        self.logger.info(
            "Signal | %s %s @ %.2f | SL %.2f | coil=%s",
            self.symbol, direction, entry, stop_loss, setup.bias,
        )
        return signal

    # --- Management: chandelier trail -------------------------------------------

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        """Trail a chandelier stop off the 5-min ATR; no other exit condition.

        Args:
            position: Snapshot of the open position.
            df: 5-min OHLCV candles up to and including the current bar.

        Returns:
            A ``SET_STOP`` action (only ever tightens; the engine enforces
            that), or None if ATR isn't warmed up yet.
        """
        atr = wilder_atr(df, int(self.params["atr_period"]))
        atr_now = float(atr.iloc[-1])
        if np.isnan(atr_now) or atr_now <= 0:
            return None

        since_entry = df.iloc[-(position.bars_held + 1):]
        mult = float(self.params["chandelier_mult"])

        if position.direction == "LONG":
            highest_high = float(since_entry["high"].max())
            candidate = highest_high - mult * atr_now
            if candidate > position.stop_loss:
                return ExitAction.set_stop(candidate)
        else:
            lowest_low = float(since_entry["low"].min())
            candidate = lowest_low + mult * atr_now
            if candidate < position.stop_loss:
                return ExitAction.set_stop(candidate)

        return None

    def reset(self) -> None:
        """Clear the one-trade-per-day state (mainly for tests)."""
        self._armed_date = None
