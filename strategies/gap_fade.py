"""Failed-gap fade.

**Structural hypothesis being tested, not assumed true:** a large overnight gap
on an Indian index is mostly imported from global markets (SGX/GIFT Nifty
futures, the US close) rather than domestic conviction. If domestic flow
doesn't extend the gap in the first 15 minutes, the argument is that breakout
traders who bought/sold the gap are now trapped, and their stop-outs fuel a
reversion back toward the prior close. Built to find out if that shows up in
the data at retail costs, not to assume it does — see ``TUNING_LOG.md``.

Rules:

* **Gap >= 0.4%** from the prior close (either direction) is the precondition.
* **Wait for the first 15 minutes** (09:15-09:30, aggregated from two 5-min
  bars — Yahoo's finest granularity here is 5-min, so this strategy builds the
  15-min candle the spec describes rather than needing genuinely 15-min data).
* **Entry only if that candle closes back inside the prior day's range** — the
  gap has failed to extend. Enter at 09:30 in the fill direction: gapped up and
  failed -> short; gapped down and failed -> long.
* **Stop beyond the 09:15-09:30 candle's extreme.** **Target is whichever is
  nearer**, the full gap-fill (prior close) or 2R — i.e. the *more conservative*
  of the two, not the more optimistic. **Time exit at 13:00** regardless.
* **Regime filter: skip if India VIX is above its trailing 1-year 85th
  percentile.** A reversion strategy on an event/crash day is exactly backwards
  — those days trend, they don't fill the gap.

Needs a **separate daily VIX history** (``vix_df``, ideally 1+ year) to compute
the percentile — the 59-day intraday window is far too short for that lookback.
Everything else (prior close, prior day's range) comes directly from the
primary 5-min series' previous day, since only one day of lookback is needed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date as date_type
from datetime import datetime, timedelta
from datetime import time as dt_time
from typing import Any, Final

import pandas as pd

from config.settings import SESSION_WINDOWS
from strategies.base_strategy import BaseStrategy, Signal
from strategies.regime_detector import percentile_rank

logger = logging.getLogger(__name__)

EXIT_TIME: Final[str] = "TIME_EXIT_13H"


def _parse_time(text: str) -> dt_time:
    """Parse an ``"HH:MM"`` string into a time."""
    hour, minute = (int(part) for part in text.split(":"))
    return dt_time(hour, minute)


@dataclass
class PriorDay:
    """Yesterday's OHLC, read straight off the primary intraday series."""

    high: float
    low: float
    close: float


@dataclass
class GapCandle:
    """The aggregated 09:15-09:30 candle."""

    open: float
    high: float
    low: float
    close: float


class GapFadeStrategy(BaseStrategy):
    """Fades a failed opening gap back toward the prior close.

    Args:
        symbol: Instrument; sets the session window.
        params: Overrides. Recognised keys: ``gap_threshold_pct``,
            ``first_candle_minutes`` (default 15), ``risk_reward_cap``,
            ``time_exit``, ``vix_percentile_threshold``, ``vix_window_days``,
            ``size_multiplier``.
        vix_df: Daily India VIX close history (ideally 1+ year), used only for
            the regime filter — the 59-day intraday window can't supply this
            lookback itself.
    """

    def __init__(
        self,
        symbol: str = "NIFTY",
        params: dict[str, Any] | None = None,
        vix_df: pd.DataFrame | None = None,
    ) -> None:
        session_open, session_close = SESSION_WINDOWS.get(symbol.upper(), ("09:15", "15:30"))

        defaults: dict[str, Any] = {
            "gap_threshold_pct": 0.004,  # 0.4%
            "first_candle_minutes": 15,
            "risk_reward_cap": 2.0,  # target is min(gap-fill, this many R)
            "time_exit": dt_time(13, 0),
            "vix_percentile_threshold": 85.0,
            "vix_window_days": 252,  # ~1 trading year
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})

        super().__init__(name=f"GapFade[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        self.session_open = _parse_time(session_open)
        self.vix_df = vix_df

        self._armed_date: date_type | None = None

    @property
    def min_bars(self) -> int:
        """Bars needed: a full prior day plus the first-candle window."""
        return 80

    @property
    def first_candle_end(self) -> dt_time:
        """Clock time the aggregated first candle completes."""
        end = datetime.combine(date_type(2000, 1, 1), self.session_open) + timedelta(
            minutes=int(self.params["first_candle_minutes"])
        )
        return end.time()

    def set_vix_df(self, vix_df: pd.DataFrame) -> None:
        """Attach or replace the daily VIX history used for the regime filter."""
        self.vix_df = vix_df

    # --- Context: prior day, gap, first candle -------------------------------

    def _prior_day(self, df: pd.DataFrame, day: date_type) -> PriorDay | None:
        """Yesterday's high/low/close from the primary series itself."""
        prior = df[df["timestamp"].dt.date < day]
        if prior.empty:
            return None
        prev_day = prior["timestamp"].dt.date.max()
        bars = prior[prior["timestamp"].dt.date == prev_day]
        return PriorDay(high=float(bars["high"].max()), low=float(bars["low"].min()), close=float(bars.iloc[-1]["close"]))

    def _first_candle(self, df: pd.DataFrame, day: date_type, now: dt_time) -> GapCandle | None:
        """The aggregated 09:15-09:30 candle, or None if not yet complete."""
        end = self.first_candle_end
        if now < end:
            return None
        today = df[df["timestamp"].dt.date == day]
        window = today[(today["timestamp"].dt.time >= self.session_open) & (today["timestamp"].dt.time < end)]
        if window.empty:
            return None
        return GapCandle(
            open=float(window.iloc[0]["open"]), high=float(window["high"].max()),
            low=float(window["low"].min()), close=float(window.iloc[-1]["close"]),
        )

    def _vix_regime_ok(self, day: date_type) -> tuple[bool, str]:
        """True if VIX is at or below its trailing 1-year 85th percentile."""
        if self.vix_df is None or self.vix_df.empty:
            return False, "No VIX history attached; cannot evaluate the regime filter."

        prior = self.vix_df[self.vix_df["timestamp"].dt.date <= day]
        if len(prior) < 20:
            return False, "Not enough VIX history yet to judge the regime."

        pct = percentile_rank(prior["close"], int(self.params["vix_window_days"]))
        if pd.isna(pct):
            return False, "VIX percentile not yet computable."

        threshold = float(self.params["vix_percentile_threshold"])
        if pct > threshold:
            return False, (
                f"VIX at the {pct:.0f}th percentile of the trailing "
                f"{int(self.params['vix_window_days'])}-day range (> {threshold:.0f}th) — "
                f"event/crash regime, gaps trend rather than fill, skipping."
            )
        return True, f"VIX at the {pct:.0f}th percentile — regime OK for a reversion trade."

    # --- Signal ---------------------------------------------------------------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Fade a failed gap at 09:30, in the direction of the fill.

        Args:
            df: 5-min OHLCV candles ascending by timestamp; the last row is the
                current bar.

        Returns:
            A LONG/SHORT signal entering at 09:30's open, or WAIT.
        """
        error = self.validate_data(df)
        if error:
            return Signal.wait(error)

        current = df.iloc[-1]
        current_ts = pd.Timestamp(current["timestamp"])
        day = current_ts.date()
        now = current_ts.time()

        if self._armed_date == day:
            return Signal.wait("Already acted on today's gap.")

        entry_time = self.first_candle_end
        if now != entry_time:
            # Entry is at exactly 09:30's open (the bar right after the window);
            # every other bar this day is either too early or (after arming, or
            # after a WAIT verdict on this day) not worth re-evaluating.
            if now < entry_time:
                return Signal.wait(f"Waiting for the first {int(self.params['first_candle_minutes'])}-min candle.")
            return Signal.wait("Past today's single entry window (09:30); no re-entry intraday.")

        prior = self._prior_day(df, day)
        if prior is None:
            return Signal.wait("No previous-day data available yet.")

        candle = self._first_candle(df, day, now)
        if candle is None:
            return Signal.wait("First candle not complete yet.")

        gap_pct = (candle.open - prior.close) / prior.close
        threshold = float(self.params["gap_threshold_pct"])
        if abs(gap_pct) < threshold:
            self._armed_date = day
            return Signal.wait(f"Gap of {gap_pct:+.2%} is below the {threshold:.1%} threshold; no trade today.")

        gapped_up = gap_pct > 0
        failed = prior.low <= candle.close <= prior.high
        if not failed:
            self._armed_date = day
            direction_word = "up" if gapped_up else "down"
            return Signal.wait(
                f"Gapped {direction_word} {gap_pct:+.2%} and the first candle closed at {candle.close:.2f}, "
                f"still outside yesterday's range [{prior.low:.2f}, {prior.high:.2f}] — the gap is holding, "
                f"not fading it."
            )

        regime_ok, regime_reason = self._vix_regime_ok(day)
        self._armed_date = day  # one shot per day either way, filters only veto
        if not regime_ok:
            return Signal.wait(regime_reason)

        direction = "SHORT" if gapped_up else "LONG"
        return self._build_signal(direction, current, candle, prior, gap_pct, regime_reason)

    def _build_signal(
        self, direction: str, entry_bar: pd.Series, candle: GapCandle, prior: PriorDay, gap_pct: float, regime_reason: str
    ) -> Signal:
        """Assemble the fade entry: stop beyond the candle's extreme, nearer target."""
        entry = float(entry_bar["open"])
        stop_loss = candle.high if direction == "SHORT" else candle.low
        risk = abs(stop_loss - entry)
        if risk <= 0:
            return Signal.wait("Entry resolved to the stop price; skipping.")

        cap = float(self.params["risk_reward_cap"])
        target_2r = entry - cap * risk if direction == "SHORT" else entry + cap * risk
        target_gap_fill = prior.close

        # The nearer target, i.e. the more conservative one — never the farther.
        if direction == "SHORT":
            take_profit = max(target_2r, target_gap_fill)  # higher = nearer for a short
        else:
            take_profit = min(target_2r, target_gap_fill)  # lower = nearer for a long

        which = "gap-fill" if take_profit == target_gap_fill else f"{cap:.0f}R"
        gap_word = "up" if gap_pct > 0 else "down"

        signal = Signal(
            signal=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=round(min(abs(gap_pct) / (2 * float(self.params["gap_threshold_pct"])), 1.0), 3),
            reason=(
                f"Gapped {gap_word} {gap_pct:+.2%}, first candle closed back inside yesterday's range "
                f"[{prior.low:.2f}, {prior.high:.2f}] — gap failed. {regime_reason} "
                f"{direction} at {entry:.2f}, stop {stop_loss:.2f}, target {take_profit:.2f} ({which}, nearer)."
            ),
            metadata={
                "gap_pct": gap_pct,
                "prior_close": prior.close,
                "risk_per_unit": risk,
                "hard_exit_time": self.params["time_exit"],
                "size_multiplier": float(self.params["size_multiplier"]),
            },
        )
        self.logger.info(
            "Signal | %s %s @ %.2f | SL %.2f | TP %.2f (%s) | gap %+.2f%%",
            self.symbol, direction, entry, stop_loss, take_profit, which, gap_pct * 100,
        )
        return signal

    def reset(self) -> None:
        """Clear the one-trade-per-day state (mainly for tests)."""
        self._armed_date = None
