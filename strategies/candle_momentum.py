"""Candle momentum breakout strategy.

The setup: N consecutive same-colour candles build a directional impulse, then
price *closes* beyond the impulse's extreme. That close is the trigger.

The improvements over a naive version, and why each one exists:

* **Close-confirmed breakout.** A wick through the level is noise — a stop hunt
  reverses the moment it fills. Requiring a close beyond the level costs a few
  ticks of entry and removes most false triggers.
* **ATR-adaptive stop buffer.** A fixed buffer is too tight in a fast market and
  too loose in a quiet one. The buffer is ``0.35 * avg 20-candle range``, so it
  breathes with the instrument.
* **Body ratio filter.** Four doji candles are indecision, not momentum. Each
  candle in the run must be at least 35% body.
* **Ratchet trailing stop.** At +1R the stop moves to breakeven, at +2R to +1R,
  and so on: profit is locked in one R at a time and never given back.
* **Session filter.** Only trade the instrument's liquid hours.
* **Regime gate.** Sit out chop and violent volatility (see regime_detector).

Every filter is a parameter in ``self.params`` so the adaptive engine can tighten
them without touching the logic above.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import time as dt_time
from typing import Any, Final

import pandas as pd

from config.settings import (
    ATR_LOOKBACK,
    ATR_STOP_MULTIPLIER,
    CONSECUTIVE_CANDLES,
    MIN_BODY_RATIO,
    RISK_REWARD_TARGET,
    SESSION_WINDOWS,
)
from strategies.base_strategy import BaseStrategy, Signal
from strategies.regime_detector import RANGING, TRENDING, VOLATILE, RegimeDetector

logger = logging.getLogger(__name__)

#: Confidence assigned before regime and quality adjustments.
BASE_CONFIDENCE: Final[float] = 0.5


def parse_session(window: tuple[str, str]) -> tuple[dt_time, dt_time]:
    """Parse an ``("HH:MM", "HH:MM")`` window into time objects.

    Args:
        window: Start and end of the session, in IST.

    Returns:
        The parsed start and end times.
    """
    start, end = window
    start_h, start_m = (int(part) for part in start.split(":"))
    end_h, end_m = (int(part) for part in end.split(":"))
    return dt_time(start_h, start_m), dt_time(end_h, end_m)


@dataclass
class Candle:
    """One OHLC candle with the derived measures this strategy cares about."""

    open: float
    high: float
    low: float
    close: float

    @property
    def range(self) -> float:
        """High minus low."""
        return self.high - self.low

    @property
    def body(self) -> float:
        """Absolute distance between open and close."""
        return abs(self.close - self.open)

    @property
    def body_ratio(self) -> float:
        """Body as a fraction of range. Zero-range candles score 0."""
        return self.body / self.range if self.range > 0 else 0.0

    @property
    def is_green(self) -> bool:
        """True if the candle closed above its open."""
        return self.close > self.open

    @property
    def is_red(self) -> bool:
        """True if the candle closed below its open."""
        return self.close < self.open


class CandleMomentumStrategy(BaseStrategy):
    """Consecutive-candle momentum breakout, close-confirmed and regime-gated.

    Args:
        symbol: Instrument being traded; picks the session window.
        params: Overrides for any tunable parameter. Recognised keys:
            ``consecutive_candles``, ``min_body_ratio``, ``atr_multiplier``,
            ``atr_lookback``, ``risk_reward``, ``trade_ranging``,
            ``trade_volatile``, ``enforce_session``, ``session_start``,
            ``session_end``.
        regime_detector: Injected detector, mainly for testing.
    """

    def __init__(
        self,
        symbol: str = "NIFTY",
        params: dict[str, Any] | None = None,
        regime_detector: RegimeDetector | None = None,
    ) -> None:
        session_start, session_end = parse_session(
            SESSION_WINDOWS.get(symbol.upper(), ("09:15", "15:30"))
        )

        defaults: dict[str, Any] = {
            "consecutive_candles": CONSECUTIVE_CANDLES,
            "min_body_ratio": MIN_BODY_RATIO,
            "atr_multiplier": ATR_STOP_MULTIPLIER,
            "atr_lookback": ATR_LOOKBACK,
            "risk_reward": RISK_REWARD_TARGET,
            "trade_ranging": False,  # sit out chop
            "trade_volatile": False,  # sit out violent conditions
            "enforce_session": True,
            "session_start": session_start,
            "session_end": session_end,
            "size_multiplier": 1.0,  # the adaptive engine scales this
            # Per-regime size scaling, e.g. {"RANGING": 0.5}. The adaptive engine
            # writes here when losses concentrate in one regime.
            "regime_size_multipliers": {},
        }
        defaults.update(params or {})

        super().__init__(name=f"CandleMomentum[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        self.regime_detector = regime_detector or RegimeDetector()

    def precompute(self, full_df: pd.DataFrame) -> None:
        """Delegate to the regime detector's own cache — profiling found
        ``regime_detector.detect()`` (called once per bar, unconditionally,
        at the top of generate_signal) accounts for ~88% of this strategy's
        per-backtest cost. See RegimeDetector.precompute()'s own docstring
        for the causality proof; nothing else in this strategy's per-bar
        work (``_average_range``/``_candle_run``) scans more than a small
        trailing window, so nothing else needs caching here."""
        self.regime_detector.precompute(full_df)

    @property
    def min_bars(self) -> int:
        """Bars needed: enough for the regime detector plus the candle run."""
        return max(
            self.regime_detector.min_bars,
            int(self.params["atr_lookback"]) + int(self.params["consecutive_candles"]) + 2,
        )

    # --- Filters -------------------------------------------------------------

    def _in_session(self, timestamp: pd.Timestamp) -> bool:
        """True if ``timestamp`` falls inside the configured trading window."""
        if not self.params["enforce_session"]:
            return True

        current = timestamp.time()
        start: dt_time = self.params["session_start"]
        end: dt_time = self.params["session_end"]

        # Windows never cross midnight for the instruments we support.
        return start <= current <= end

    def _average_range(self, df: pd.DataFrame) -> float:
        """Mean high-low range over the ATR lookback, used for the stop buffer."""
        lookback = int(self.params["atr_lookback"])
        recent = df.iloc[-lookback:]
        return float((recent["high"] - recent["low"]).mean())

    def _candle_run(self, df: pd.DataFrame) -> tuple[list[Candle], str | None]:
        """Inspect the candles immediately before the breakout bar.

        Args:
            df: Full candle history; the last row is the breakout bar.

        Returns:
            The run of candles and its direction (``"LONG"``, ``"SHORT"``, or
            None if the candles aren't all one colour).
        """
        count = int(self.params["consecutive_candles"])
        rows = df.iloc[-(count + 1) : -1]  # exclude the breakout bar itself
        run = [
            Candle(open=row.open, high=row.high, low=row.low, close=row.close)
            for row in rows.itertuples()
        ]

        if len(run) < count:
            return run, None
        if all(candle.is_green for candle in run):
            return run, "LONG"
        if all(candle.is_red for candle in run):
            return run, "SHORT"
        return run, None

    # --- Signal generation ---------------------------------------------------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Evaluate the latest bar for a close-confirmed momentum breakout.

        Args:
            df: OHLCV candles ascending by timestamp; the last row is the bar
                being evaluated (must be a completed candle).

        Returns:
            A LONG/SHORT signal with entry, stop, and target, or WAIT with the
            reason it was rejected.
        """
        error = self.validate_data(df)
        if error:
            return Signal.wait(error)

        bar = df.iloc[-1]
        timestamp = pd.Timestamp(bar["timestamp"])

        if not self._in_session(timestamp):
            return Signal.wait(
                f"Outside the {self.symbol} session "
                f"({self.params['session_start']:%H:%M}-{self.params['session_end']:%H:%M} IST); "
                f"bar is {timestamp:%H:%M}."
            )

        regime = self.regime_detector.detect(df)

        if regime.regime == VOLATILE and not self.params["trade_volatile"]:
            return Signal.wait(f"Sitting out — {regime.reason}", regime=regime.regime)
        if regime.regime == RANGING and not self.params["trade_ranging"]:
            return Signal.wait(f"Sitting out — {regime.reason}", regime=regime.regime)

        run, direction = self._candle_run(df)
        count = int(self.params["consecutive_candles"])
        if direction is None:
            return Signal.wait(
                f"No run of {count} same-colour candles before this bar.", regime=regime.regime
            )

        min_body = float(self.params["min_body_ratio"])
        weak = [candle for candle in run if candle.body_ratio < min_body]
        if weak:
            worst = min(candle.body_ratio for candle in run)
            return Signal.wait(
                f"{len(weak)} of the {count} candles are mostly wick "
                f"(weakest body ratio {worst:.0%}, need {min_body:.0%}) — indecision, not momentum.",
                regime=regime.regime,
            )

        # The level to break is the extreme of the impulse run.
        breakout_level = (
            max(candle.high for candle in run)
            if direction == "LONG"
            else min(candle.low for candle in run)
        )

        close = float(bar["close"])
        # Close-confirmed: a wick through the level doesn't count.
        broke_out = close > breakout_level if direction == "LONG" else close < breakout_level
        if not broke_out:
            touched = (
                float(bar["high"]) > breakout_level
                if direction == "LONG"
                else float(bar["low"]) < breakout_level
            )
            detail = (
                "wick pierced the level but the close didn't confirm"
                if touched
                else "price never reached the level"
            )
            return Signal.wait(
                f"{count} {'green' if direction == 'LONG' else 'red'} candles, but no breakout "
                f"close beyond {breakout_level:.2f} ({detail}).",
                regime=regime.regime,
            )

        average_range = self._average_range(df)
        if average_range <= 0:
            return Signal.wait("Average candle range is zero — data looks bad.", regime=regime.regime)

        buffer = float(self.params["atr_multiplier"]) * average_range
        entry = close

        if direction == "LONG":
            stop_loss = min(candle.low for candle in run) - buffer
        else:
            stop_loss = max(candle.high for candle in run) + buffer

        risk = abs(entry - stop_loss)
        if risk <= 0:
            return Signal.wait("Stop resolved to the entry price; skipping.", regime=regime.regime)

        reward = float(self.params["risk_reward"]) * risk
        take_profit = entry + reward if direction == "LONG" else entry - reward

        confidence = self._score(run, regime.confidence, regime.regime)
        colour = "green" if direction == "LONG" else "red"
        avg_body = sum(candle.body_ratio for candle in run) / len(run)

        # Global sizing scalar, further scaled if this regime has been costly.
        regime_scalars: dict[str, float] = self.params.get("regime_size_multipliers") or {}
        size_multiplier = float(self.params["size_multiplier"]) * float(
            regime_scalars.get(regime.regime, 1.0)
        )

        signal = Signal(
            signal=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=confidence,
            regime=regime.regime,
            reason=(
                f"{count} {colour} candles (avg body {avg_body:.0%}) then a confirmed close "
                f"{'above' if direction == 'LONG' else 'below'} {breakout_level:.2f} "
                f"in a {regime.regime.lower()} market."
            ),
            metadata={
                "breakout_level": breakout_level,
                "average_range": average_range,
                "stop_buffer": buffer,
                "risk_per_unit": risk,
                "avg_body_ratio": avg_body,
                "regime_confidence": regime.confidence,
                "adx": regime.adx,
                "size_multiplier": size_multiplier,
            },
        )

        self.logger.info(
            "Signal | %s %s @ %.2f | SL %.2f | TP %.2f | conf %.0f%% | %s",
            self.symbol,
            direction,
            entry,
            stop_loss,
            take_profit,
            confidence * 100,
            signal.reason,
        )
        return signal

    def _score(self, run: list[Candle], regime_confidence: float, regime: str) -> float:
        """Blend candle quality and regime conviction into a 0-1 confidence."""
        avg_body = sum(candle.body_ratio for candle in run) / len(run)

        # Body quality above the minimum earns up to +0.25.
        min_body = float(self.params["min_body_ratio"])
        headroom = max(0.0, (avg_body - min_body) / max(1 - min_body, 0.01))
        quality = 0.25 * min(headroom, 1.0)

        # A high-conviction trend earns up to +0.25; anything else earns nothing.
        trend_bonus = 0.25 * regime_confidence if regime == TRENDING else 0.0

        return round(min(BASE_CONFIDENCE + quality + trend_bonus, 1.0), 3)

    # --- Trailing stop -------------------------------------------------------

    def ratchet_stop(
        self,
        direction: str,
        entry: float,
        initial_stop: float,
        current_price: float,
        current_stop: float,
    ) -> tuple[float, int]:
        """Advance a trailing stop one R at a time, never backwards.

        At +1R the stop goes to breakeven, at +2R to +1R, at +3R to +2R, and so
        on. The stop only ever moves in the trade's favour.

        Args:
            direction: ``"LONG"`` or ``"SHORT"``.
            entry: Original entry price.
            initial_stop: The stop set at entry, which defines 1R.
            current_price: Latest price.
            current_stop: Where the stop sits now.

        Returns:
            The new stop and the R-multiple currently locked in (0 = nothing
            locked, 1 = breakeven, 2 = +1R, ...).

        Raises:
            ValueError: If direction is unknown.
        """
        if direction not in ("LONG", "SHORT"):
            raise ValueError(f"direction must be 'LONG' or 'SHORT', got {direction!r}.")

        risk = abs(entry - initial_stop)
        if risk <= 0:
            return current_stop, 0

        gain = (current_price - entry) if direction == "LONG" else (entry - current_price)
        r_multiple = int(gain // risk)  # completed R milestones

        if r_multiple < 1:
            return current_stop, 0

        # At +1R lock breakeven; each further R locks one more R of profit.
        locked_r = r_multiple - 1
        target = (
            entry + locked_r * risk if direction == "LONG" else entry - locked_r * risk
        )

        # Ratchet: only ever tighten.
        new_stop = max(current_stop, target) if direction == "LONG" else min(current_stop, target)

        if new_stop != current_stop:
            self.logger.info(
                "Ratchet | %s | price %.2f = +%dR | stop %.2f -> %.2f (locked +%dR)",
                direction,
                current_price,
                r_multiple,
                current_stop,
                new_stop,
                locked_r,
            )
        return new_stop, r_multiple
