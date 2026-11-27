"""Opening Range Breakout (ORB) strategy for Indian equity markets.

The "opening range" is the high and low of the first N minutes after the open
(09:15 IST). Once that range is set, the first candle to *close* beyond it arms
a trade; we enter on the **next** candle's open, stop partway back into the range,
and target 1.5R.

Why each rule exists:

* **Close-confirmed, next-open entry.** A wick through the range is a stop hunt.
  Requiring a close beyond it — and entering on the following open — is how a
  bar-close backtest avoids pretending it filled at a price it never saw.
* **Half-range stop (``stop_range_fraction``, default 0.5).** The stop sits at the
  range midpoint rather than the opposite extreme, halving 1R. That roughly
  doubles the position for the same 1% risk and makes the 1.5R target more
  reachable. Set the fraction to 1.0 to recover the original full-range stop.
* **Trend filter (``use_trend_filter``, default on).** Only take breakouts in
  yesterday's direction — longs after a green day, shorts after a red one.
  Counter-trend breakouts are the classic ORB fakeout.
* **Volume confirmation (``volume_multiplier``, default 1.2).** The breakout
  candle must trade at >=1.2x the opening range's average volume, filtering
  low-conviction drift. Inactive when the data has no volume (Yahoo index series
  report 0) — we don't block on what we can't measure.
* **Range-size filters.** Too tight a range (<0.5%) is a coiled, choppy day that
  whipsaws and whose targets costs eat alive; too wide (>1.5%) is a gap/news day
  where the stop is punishingly large. Both are skipped.
* **Gap filter.** If yesterday's close is more than 1% from the range midpoint,
  the open gapped — the range no longer reflects continuous price and the
  breakout means something different. Skipped.
* **One trade per day, no entry after 14:00, mandatory 15:10 exit.** ORB is a
  morning-momentum idea. The first breakout is the trade; late-day entries are
  chop, and holding into the close gives back the move.

State: this strategy is stateful across a session — it remembers the date it last
armed a trade so it won't re-enter the same day. That is a deliberate departure
from the stateless candle strategy, and the reason ``generate_signal`` records
the day when it emits a signal.

Implements the :class:`~strategies.base_strategy.BaseStrategy` interface, so the
backtester, paper trader, and live trader drive it unchanged. The mandatory 15:10
exit rides on the execution layer's ``hard_exit_time`` hook (see
``execution.paper_trader``).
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
from strategies.regime_detector import RegimeDetector

logger = logging.getLogger(__name__)

#: Opening-range windows we support, in minutes.
ALLOWED_RANGE_MINUTES: Final[tuple[int, ...]] = (15, 30, 45)


def _parse_time(text: str) -> dt_time:
    """Parse an ``"HH:MM"`` string into a time."""
    hour, minute = (int(part) for part in text.split(":"))
    return dt_time(hour, minute)


def _filter_day(df: pd.DataFrame, day: date_type) -> pd.DataFrame:
    """The bars for one calendar day out of a (possibly growing) frame.

    This is the expensive part of ``_opening_range``: on a growing per-bar
    slice it rescans the *entire* history every call. Pulled out to a plain
    function so precompute()'s cache can be proven, and measured, to skip it.
    """
    return df[df["timestamp"].dt.date == day]


@dataclass
class OpeningRange:
    """The first-N-minutes range for one trading day.

    Attributes:
        high: Highest high in the opening window.
        low: Lowest low in the opening window.
        bars: How many candles formed the range.
        complete: Whether the full window has elapsed as of the current bar.
        avg_volume: Mean volume of the opening-window candles (0 if the data
            source carries no volume, e.g. Yahoo index series).
    """

    high: float
    low: float
    bars: int
    complete: bool
    avg_volume: float = 0.0

    @property
    def size(self) -> float:
        """Range height in price terms."""
        return self.high - self.low

    @property
    def midpoint(self) -> float:
        """Midpoint of the range."""
        return (self.high + self.low) / 2

    @property
    def size_pct(self) -> float:
        """Range height as a fraction of the midpoint."""
        return self.size / self.midpoint if self.midpoint else 0.0


class OpeningRangeBreakoutStrategy(BaseStrategy):
    """Opening Range Breakout for NIFTY / BANKNIFTY (and other intraday equities).

    Args:
        symbol: Instrument; sets the session-open anchor from
            :data:`config.settings.SESSION_WINDOWS`.
        params: Overrides for any tunable parameter. Recognised keys:
            ``range_minutes`` (15/30/45), ``risk_reward``, ``stop_range_fraction``,
            ``use_trend_filter``, ``volume_multiplier``, ``min_range_pct``,
            ``max_range_pct``, ``max_gap_pct``, ``no_entry_after``,
            ``hard_exit_time``, ``trail_after_target``, ``size_multiplier``.
    """

    def __init__(
        self,
        symbol: str = "NIFTY",
        params: dict[str, Any] | None = None,
        regime_detector: RegimeDetector | None = None,
    ) -> None:
        session_open, session_close = SESSION_WINDOWS.get(symbol.upper(), ("09:15", "15:30"))

        defaults: dict[str, Any] = {
            "range_minutes": 15,
            "risk_reward": 1.5,
            # How far into the range the stop sits, measured from the breakout end.
            # 1.0 = opposite end (the full range is 1R); 0.5 = the midpoint (half
            # the risk, so ~2x the position size for the same 1% budget).
            "stop_range_fraction": 0.5,
            # Only take breakouts in yesterday's direction (green day -> longs,
            # red day -> shorts). Filters counter-trend fakeouts.
            "use_trend_filter": True,
            # The breakout candle's volume must be >= this * the average volume of
            # the opening-range candles. No-op on volume-less data (see below).
            "volume_multiplier": 1.2,
            "min_range_pct": 0.005,  # 0.5% — skip choppy tiny-range days
            "max_range_pct": 0.015,  # 1.5% — skip wide gap/news days
            "max_gap_pct": 0.01,  # prev close must be within 1% of the midpoint
            "session_open": _parse_time(session_open),
            "no_entry_after": dt_time(14, 0),  # no fresh breakouts after 14:00 IST
            "hard_exit_time": dt_time(15, 10),  # mandatory square-off, 20 min before close
            "trail_after_target": False,  # if True, trail instead of taking 1.5R
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})

        range_minutes = int(defaults["range_minutes"])
        if range_minutes not in ALLOWED_RANGE_MINUTES:
            raise ValueError(
                f"range_minutes must be one of {ALLOWED_RANGE_MINUTES}, got {range_minutes}."
            )

        super().__init__(name=f"ORB[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        self.session_close = _parse_time(session_close)

        # Session state: the last date on which we armed a trade. One per day.
        self._armed_date: date_type | None = None
        # Warn only once if the data carries no volume for the volume filter.
        self._volume_warned: bool = False
        #: Tags the entry signal with the market regime, for evidence only —
        #: never read by any decision branch here. Injectable for testing.
        self.regime_detector = regime_detector or RegimeDetector()
        #: Set by precompute() — each day's completed opening range, keyed by
        #: date. See _opening_range()'s cache-hit guard for the equivalence
        #: argument.
        self._range_cache: dict[date_type, OpeningRange] = {}
        #: The exact frame precompute() was given — used only to verify a
        #: later growing-slice really is a prefix of it before trusting
        #: _range_cache (same principle as swing_ema's _indicators() guard).
        self._precompute_source: pd.DataFrame | None = None

    @property
    def min_bars(self) -> int:
        """Bars needed: roughly a full prior day plus the opening range.

        The gap filter needs the previous day's close, so we require enough
        history that a previous trading day is present before trading begins.
        """
        # ~75 five-minute bars in an NSE equity session; one day of warmup.
        return 80

    @property
    def range_end(self) -> dt_time:
        """Clock time at which the opening range is complete."""
        open_time: dt_time = self.params["session_open"]
        end = datetime.combine(date_type(2000, 1, 1), open_time) + timedelta(
            minutes=int(self.params["range_minutes"])
        )
        return end.time()

    # --- Range and gap -------------------------------------------------------

    def precompute(self, full_df: pd.DataFrame) -> None:
        """Compute every day's opening range once over the whole backtest range.

        Safe because the range for day D depends only on bars where
        ``date == D`` and ``open_time <= time < range_end`` — a fixed,
        time-bounded window that always lies entirely before ``range_end``.
        Bars are ascending by timestamp, so by the time a bar's own clock
        time reaches ``range_end`` (the only point ``_opening_range`` is
        ever asked for a *complete* range — see its cache-hit guard), every
        bar in that window is already present in the growing per-bar slice,
        identical to the window computed here from the full frame. Proven in
        tests/test_backtest_engine.py::TestOpeningRangeBreakoutPrecomputeEquivalence.
        """
        open_time: dt_time = self.params["session_open"]
        end = self.range_end
        self._range_cache = {}
        for day, day_df in full_df.groupby(full_df["timestamp"].dt.date):
            window = day_df[(day_df["timestamp"].dt.time >= open_time) & (day_df["timestamp"].dt.time < end)]
            if window.empty:
                continue
            self._range_cache[day] = OpeningRange(
                high=float(window["high"].max()),
                low=float(window["low"].min()),
                bars=len(window),
                complete=True,
                avg_volume=float(window["volume"].mean()),
            )
        self._precompute_source = full_df

    def _cache_trustworthy(self, df: pd.DataFrame) -> bool:
        """Cheap boundary check: is ``df`` really a prefix of what precompute()
        cached? Checked at the first/mid/last row, matching swing_ema's
        _indicators() cache guard — two points could coincidentally match on
        a different series, three practically can't.
        """
        base = self._precompute_source
        if base is None or not (0 < len(df) <= len(base)):
            return False
        mid = (len(df) - 1) // 2
        return (
            df["timestamp"].iloc[0] == base["timestamp"].iloc[0]
            and df["timestamp"].iloc[mid] == base["timestamp"].iloc[mid]
            and df["timestamp"].iloc[-1] == base["timestamp"].iloc[len(df) - 1]
            and df["close"].iloc[0] == base["close"].iloc[0]
            and df["close"].iloc[mid] == base["close"].iloc[mid]
            and df["close"].iloc[-1] == base["close"].iloc[len(df) - 1]
        )

    def _opening_range(self, df: pd.DataFrame, day: date_type, now: dt_time) -> OpeningRange | None:
        """Compute the opening range for ``day`` as known at time ``now``.

        Args:
            df: Candles up to and including the current bar.
            day: The trading date.
            now: The current bar's clock time.

        Returns:
            The range, or None if no opening-window bars exist yet.
        """
        end = self.range_end

        # Trusts that `now` really is df.iloc[-1]'s own clock time - true for
        # every real caller (generate_signal always derives both from the
        # same current bar). A caller that decouples them (as some direct
        # unit tests deliberately do, to probe `complete` in isolation) never
        # exercises the cache because those tests don't call precompute()
        # first, so _cache_trustworthy() is always False there.
        #
        # Only once the window has actually elapsed in real time is the
        # range immutable for the rest of the day — exactly when precompute()
        # can stand in for the growing-history filter below. Before that
        # (or on any cache miss), fall through to the original computation
        # unchanged, so an incomplete range is always freshly computed.
        if now >= end and self._cache_trustworthy(df):
            cached = self._range_cache.get(day)
            if cached is not None:
                return cached

        open_time: dt_time = self.params["session_open"]
        today = _filter_day(df, day)
        window = today[
            (today["timestamp"].dt.time >= open_time) & (today["timestamp"].dt.time < end)
        ]
        if window.empty:
            return None

        return OpeningRange(
            high=float(window["high"].max()),
            low=float(window["low"].min()),
            bars=len(window),
            # The range is only usable once the whole window has elapsed.
            complete=now >= end,
            avg_volume=float(window["volume"].mean()),
        )

    def _previous_close(self, df: pd.DataFrame, day: date_type) -> float | None:
        """Return the last close of the most recent trading day before ``day``."""
        prior = df[df["timestamp"].dt.date < day]
        if prior.empty:
            return None
        return float(prior.iloc[-1]["close"])

    def _previous_day_bias(self, df: pd.DataFrame, day: date_type) -> str | None:
        """Classify the previous trading day as bullish, bearish, or neither.

        Compares the previous day's first open to its last close.

        Args:
            df: Candles up to the current bar.
            day: The current trading date.

        Returns:
            ``"LONG"`` if yesterday closed green, ``"SHORT"`` if red, ``None`` if
            it was flat or there is no previous day.
        """
        prior = df[df["timestamp"].dt.date < day]
        if prior.empty:
            return None
        prev_day = prior["timestamp"].dt.date.max()
        prev_bars = prior[prior["timestamp"].dt.date == prev_day]
        if prev_bars.empty:
            return None

        day_open = float(prev_bars.iloc[0]["open"])
        day_close = float(prev_bars.iloc[-1]["close"])
        if day_close > day_open:
            return "LONG"
        if day_close < day_open:
            return "SHORT"
        return None  # a flat day gives no directional bias

    # --- Signal --------------------------------------------------------------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Evaluate the current bar for an opening-range breakout entry.

        Entry is on the current bar's open, triggered by the *previous* bar
        having been the day's first close beyond the opening range.

        Args:
            df: OHLCV candles ascending by timestamp; the last row is the current
                bar (its open is the prospective entry).

        Returns:
            A LONG/SHORT signal entering at the current bar's open, or WAIT.
        """
        error = self.validate_data(df)
        if error:
            return Signal.wait(error)

        current = df.iloc[-1]
        prev = df.iloc[-2]
        current_ts = pd.Timestamp(current["timestamp"])
        prev_ts = pd.Timestamp(prev["timestamp"])
        day = current_ts.date()
        now = current_ts.time()

        # First breakout only: once the day's opening-range break has been acted
        # on — taken, or vetoed by a filter — wait out the rest of the session.
        if self._armed_date == day:
            return Signal.wait("Already acted on today's opening-range breakout.")

        # The trigger bar (previous) and the entry bar (current) must be the same
        # session — never enter on a gap across the overnight boundary.
        if prev_ts.date() != day:
            return Signal.wait("Previous bar is from another day; no cross-session entry.")

        if now > self.params["no_entry_after"]:
            return Signal.wait(
                f"Past the {self.params['no_entry_after']:%H:%M} entry cutoff; skipping late chop."
            )

        opening_range = self._opening_range(df, day, now)
        if opening_range is None or not opening_range.complete:
            return Signal.wait(
                f"Opening range not set yet (forms by {self.range_end:%H:%M})."
            )

        # The trigger bar must itself be after the range window closed.
        if prev_ts.time() < self.range_end:
            return Signal.wait("No breakout close yet after the opening range.")

        # Range-size filter.
        size_pct = opening_range.size_pct
        if size_pct < self.params["min_range_pct"]:
            return Signal.wait(
                f"Opening range too tight ({size_pct:.2%} < {self.params['min_range_pct']:.2%}) — "
                f"choppy day, skipping."
            )
        if size_pct > self.params["max_range_pct"]:
            return Signal.wait(
                f"Opening range too wide ({size_pct:.2%} > {self.params['max_range_pct']:.2%}) — "
                f"gap/news day, stop would be too wide."
            )

        # Gap filter: yesterday's close must sit near the range midpoint.
        prev_close = self._previous_close(df, day)
        if prev_close is None:
            return Signal.wait("No previous-day close available to check for a gap.")
        gap_pct = abs(prev_close - opening_range.midpoint) / opening_range.midpoint
        if gap_pct > self.params["max_gap_pct"]:
            return Signal.wait(
                f"Overnight gap of {gap_pct:.2%} (> {self.params['max_gap_pct']:.2%}) from the "
                f"range midpoint; skipping gap trade."
            )

        # Breakout: did the previous bar close beyond the range?
        prev_close_price = float(prev["close"])
        direction: str | None = None
        if prev_close_price > opening_range.high:
            direction = "LONG"
        elif prev_close_price < opening_range.low:
            direction = "SHORT"

        if direction is None:
            return Signal.wait(
                f"No breakout close beyond the opening range "
                f"[{opening_range.low:.2f}, {opening_range.high:.2f}]."
            )

        # This is the day's first breakout — the one trade the day gets. From here
        # a filter can only veto it (and skip the day), never defer to a later
        # breakout, so arm the day now regardless of the outcome below.
        self._armed_date = day

        # Trend filter: only trade in yesterday's direction. Counter-trend
        # breakouts are the classic ORB fakeout.
        if self.params["use_trend_filter"]:
            bias = self._previous_day_bias(df, day)
            if bias is None:
                return Signal.wait("No previous-day bias available for the trend filter.")
            if bias != direction:
                yesterday = "green" if bias == "LONG" else "red"
                return Signal.wait(
                    f"{direction} breakout against the trend — yesterday closed {yesterday}, "
                    f"so only {bias} breakouts are taken. Skipping the counter-trend fake."
                )

        # Volume confirmation: the breakout candle must trade with conviction.
        # Skipped when the data has no volume (Yahoo index series report 0), since
        # we can't confirm what we can't measure.
        avg_vol = opening_range.avg_volume
        breakout_vol = float(prev["volume"])
        if avg_vol > 0:
            required = float(self.params["volume_multiplier"]) * avg_vol
            if breakout_vol < required:
                return Signal.wait(
                    f"Breakout volume {breakout_vol:,.0f} below {self.params['volume_multiplier']:.1f}x "
                    f"the opening-range average ({required:,.0f}); low-conviction drift, skipping."
                )
        elif not self._volume_warned:
            self.logger.warning(
                "Volume confirmation is inactive: the data source reports no volume "
                "(e.g. Yahoo index series). Breakouts are taken without volume checks."
            )
            self._volume_warned = True

        # Regime as of the last completed bar (never the entry bar itself,
        # whose high/low/close aren't known yet) — metadata only, doesn't
        # feed any decision above.
        regime = self.regime_detector.detect(df.iloc[:-1]).regime
        return self._build_signal(direction, current, opening_range, size_pct, day, regime)

    def _build_signal(
        self,
        direction: str,
        entry_bar: pd.Series,
        opening_range: OpeningRange,
        size_pct: float,
        day: date_type,
        regime: str | None = None,
    ) -> Signal:
        """Assemble the entry signal and arm the day.

        Args:
            direction: ``"LONG"`` or ``"SHORT"``.
            entry_bar: The current bar; its open is the entry.
            opening_range: The day's opening range.
            size_pct: Range size as a fraction of price, for the confidence score.
            day: The trading date (recorded so we don't re-enter).

        Returns:
            The actionable signal.
        """
        entry = float(entry_bar["open"])

        # Stop sits a fraction of the range in from the breakout end: fraction 1.0
        # is the opposite extreme (full range = 1R), 0.5 is the midpoint (half the
        # risk, so the position sizes up and the 1.5R target is more reachable).
        fraction = float(self.params["stop_range_fraction"])
        if direction == "LONG":
            stop_loss = opening_range.high - fraction * opening_range.size
        else:
            stop_loss = opening_range.low + fraction * opening_range.size

        risk = abs(entry - stop_loss)
        if risk <= 0:
            return Signal.wait("Entry resolved to the stop price; skipping.")

        reward = float(self.params["risk_reward"]) * risk
        take_profit = entry + reward if direction == "LONG" else entry - reward

        # The day was already armed when the breakout was detected (see
        # generate_signal); `day` is unused here but kept for a clear signature.
        confidence = self._score(size_pct)
        beyond = "above" if direction == "LONG" else "below"

        signal = Signal(
            signal=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=confidence,
            regime=regime,
            reason=(
                f"Price closed {beyond} the {self.params['range_minutes']}-min opening range "
                f"[{opening_range.low:.2f}-{opening_range.high:.2f}]; entering the breakout at "
                f"{entry:.2f}, stop at {stop_loss:.2f} "
                f"({fraction:.0%} of the range), target {float(self.params['risk_reward']):.1f}R."
            ),
            metadata={
                "range_high": opening_range.high,
                "range_low": opening_range.low,
                "range_size_pct": size_pct,
                "range_minutes": int(self.params["range_minutes"]),
                "stop_range_fraction": fraction,
                "risk_per_unit": risk,
                "hard_exit_time": self.params["hard_exit_time"],
                "size_multiplier": float(self.params["size_multiplier"]),
            },
        )

        self.logger.info(
            "Signal | %s %s @ %.2f | SL %.2f | TP %.2f | range %.2f-%.2f (%.2f%%) | conf %.0f%%",
            self.symbol,
            direction,
            entry,
            stop_loss,
            take_profit,
            opening_range.low,
            opening_range.high,
            size_pct * 100,
            confidence * 100,
        )
        return signal

    def _score(self, size_pct: float) -> float:
        """Confidence from where the range size sits in the accepted band.

        Mid-band ranges (neither cramped nor stretched) score highest; ranges
        near either filter edge score lower.

        Args:
            size_pct: Range size as a fraction of price.

        Returns:
            A confidence in [0.5, 0.9].
        """
        low = float(self.params["min_range_pct"])
        high = float(self.params["max_range_pct"])
        span = high - low
        if span <= 0:
            return 0.6
        # Distance from the nearest edge, normalised to [0, 0.5].
        position = (size_pct - low) / span
        edge_distance = min(position, 1 - position)  # 0 at an edge, 0.5 at centre
        return round(0.5 + 0.8 * edge_distance, 3)

    def reset(self) -> None:
        """Clear the one-trade-per-day state and the range cache (mainly for tests)."""
        self._armed_date = None
        self._range_cache = {}
        self._precompute_source = None
