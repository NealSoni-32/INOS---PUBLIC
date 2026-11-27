"""Expiry-day short-only wide-range ORB.

**Structural hypothesis being tested, not assumed true:** on the weekly index
options expiry day, option writers' hedging flows amplify moves once price
escapes its pinned range — and the argument is specifically that downside moves
are sharper, because dealers hedging short puts sell futures into a falling
market (delta-hedging flow that compounds a decline). This strategy is built to
find out whether that shows up in the price data at retail cost levels, not to
assume it does. See ``TUNING_LOG.md`` for the result.

Mechanically this is the existing opening-range-breakout idea
(``strategies/opening_range_breakout.py``) narrowed three ways: **short only**,
**expiry days only**, and gated by a **volatility floor** (skip low-vol chop)
rather than ORB's own ceiling.

**Expiry-day detection — parameterized, not hardcoded, and its real limit.**
NSE has repeatedly changed which weekday weekly index options expire on:
NIFTY moved Thursday -> Tuesday on 2025-09-01; BANKNIFTY's weekly contract was
discontinued outright on 2024-11-20 (monthly/quarterly only since). Hardcoding
"Thursday" would have been silently wrong for a large fraction of any real
backtest window. Instead, ``expiry_weekday`` (0=Mon..4=Fri, or ``None`` for "no
weekly expiry to trade") is a per-symbol config value
(:data:`config.settings.EXPIRY_WEEKDAY`), and a day counts as an expiry day
when **its own weekday equals that number** — nothing more. The honest limit of
this: NSE shifts expiry to the previous trading day when the scheduled weekday
is itself an exchange holiday, and this simple rule does not detect that shift
(it would just show no expiry day that week). Detecting the shift correctly
would require knowing, from data alone, that a *later* day in the same week
exists purely as a calendar fact — which starts sliding into using information
a real-time process wouldn't have yet. Given holidays landing exactly on the
expiry weekday are a handful of times a year at most, this is a small, flagged
simplification, not a silent one.

Rules:

* **Regime filter first.** Skip the day entirely if yesterday's true range sits
  below the 40th percentile of its own trailing 60-day true range — a
  volatility floor, the opposite of ORB's ceiling: expiry-day amplification
  needs *something* to amplify, and a quiet trailing regime means chop, not a
  coiled setup.
* **Opening range = 09:15-09:45** (30 minutes), min size 0.35% of the open —
  too tight a range on an expiry day usually means the pin held all morning.
* **Short only.** Entry on the first 5-min candle to *close* below the range
  low (wick-through doesn't count), filled at the next candle's open.
* **Half-range stop** (the range midpoint) and a **2:1** target — a much
  tighter risk than ORB's own default, matching the sharper-move hypothesis:
  if the edge is real, it shouldn't need a wide stop to prove it.
* **One trade per day, mandatory 15:15 square-off** (rides the execution
  layer's ``hard_exit_time`` hook, same as ORB).

Needs a **separate, longer daily history** (``daily_df``, not the 59-day 5-min
window) to compute the 60-day true-range percentile — Yahoo's 5-min data is too
short to build that lookback itself. See ``main.py``'s dual-timeframe backtest
command for how the two series are fetched and threaded together.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date as date_type
from datetime import datetime, timedelta
from datetime import time as dt_time
from typing import Any, Final

import pandas as pd

from config.settings import EXPIRY_WEEKDAY, SESSION_WINDOWS
from strategies.base_strategy import BaseStrategy, Signal
from strategies.regime_detector import RegimeDetector, percentile_rank

logger = logging.getLogger(__name__)


def daily_true_range(df: pd.DataFrame) -> pd.Series:
    """Plain (unsmoothed) daily true range: max(H-L, |H-prevC|, |L-prevC|).

    Deliberately not Wilder-smoothed ATR — the regime filter ranks *one day's*
    true range against its own trailing history, not a moving average of it.

    Args:
        df: Daily OHLC candles.

    Returns:
        True range series aligned to ``df``.
    """
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


@dataclass
class OpeningRange30:
    """The 09:15-09:45 range for one trading day."""

    high: float
    low: float
    complete: bool

    @property
    def size(self) -> float:
        """Range height in price terms."""
        return self.high - self.low

    @property
    def midpoint(self) -> float:
        """Range midpoint — this strategy's stop level."""
        return (self.high + self.low) / 2

    @property
    def size_pct(self) -> float:
        """Range height as a fraction of its midpoint."""
        return self.size / self.midpoint if self.midpoint else 0.0


class ExpiryDayOrbStrategy(BaseStrategy):
    """Short-only ORB restricted to the weekly index-options expiry day.

    Args:
        symbol: Instrument; sets the session window and default expiry weekday.
        params: Overrides. Recognised keys: ``expiry_weekday`` (0=Mon..4=Fri, or
            ``None`` to disable — default from :data:`config.settings.EXPIRY_WEEKDAY`),
            ``range_minutes`` (fixed conceptually at 30 by the spec, but
            adjustable), ``min_range_pct``, ``risk_reward``, ``regime_percentile``,
            ``regime_window``, ``hard_exit_time``, ``size_multiplier``.
        daily_df: Longer daily-bar history (ideally 5 years) used only to rank
            yesterday's true range against its trailing window — the 59-day
            intraday window alone is too short for a 60-day lookback.
    """

    def __init__(
        self,
        symbol: str = "NIFTY",
        params: dict[str, Any] | None = None,
        daily_df: pd.DataFrame | None = None,
        regime_detector: RegimeDetector | None = None,
    ) -> None:
        session_open, session_close = SESSION_WINDOWS.get(symbol.upper(), ("09:15", "15:30"))

        defaults: dict[str, Any] = {
            "expiry_weekday": EXPIRY_WEEKDAY.get(symbol.upper()),
            "range_minutes": 30,
            "min_range_pct": 0.0035,  # 0.35%
            "risk_reward": 2.0,
            "regime_window": 60,  # trailing days for the true-range percentile
            "regime_percentile": 40.0,  # skip below this percentile
            "no_entry_after": dt_time(15, 0),
            "hard_exit_time": dt_time(15, 15),
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})

        super().__init__(name=f"ExpiryORB[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        self.session_open = _parse_time(session_open)
        self.daily_df = daily_df

        self._armed_date: date_type | None = None
        #: Tags the entry signal with the market regime, for evidence only —
        #: never read by any decision branch here (distinct from
        #: `_regime_ok`'s own true-range-percentile filter above, which does
        #: gate entry). Injectable for testing.
        self.regime_detector = regime_detector or RegimeDetector()
        #: Set by precompute() — each day's completed opening range, keyed by
        #: date. See _opening_range()'s cache-hit guard for the equivalence
        #: argument.
        self._range_cache: dict[date_type, OpeningRange30] = {}
        #: The exact frame precompute() was given — used only to verify a
        #: later growing-slice really is a prefix of it before trusting
        #: _range_cache (same principle as swing_ema's _indicators() guard).
        self._precompute_source: pd.DataFrame | None = None

    @property
    def min_bars(self) -> int:
        """Bars needed: roughly a full prior day plus the opening range."""
        return 80

    @property
    def range_end(self) -> dt_time:
        """Clock time the opening range completes."""
        end = datetime.combine(date_type(2000, 1, 1), self.session_open) + timedelta(
            minutes=int(self.params["range_minutes"])
        )
        return end.time()

    def set_daily_df(self, daily_df: pd.DataFrame) -> None:
        """Attach or replace the longer daily history used for the regime filter."""
        self.daily_df = daily_df

    # --- Expiry day + regime ---------------------------------------------------

    def is_expiry_day(self, day: date_type) -> bool:
        """Whether ``day`` is this symbol's weekly expiry day.

        See the module docstring for exactly what this does and doesn't detect
        (a plain weekday match; doesn't shift for a holiday landing on the
        scheduled weekday).
        """
        weekday = self.params["expiry_weekday"]
        return weekday is not None and day.weekday() == weekday

    def _regime_ok(self, day: date_type) -> tuple[bool, str]:
        """True if yesterday's true range clears the volatility floor.

        Args:
            day: The trading day being evaluated.

        Returns:
            ``(passes, reason)``.
        """
        if self.daily_df is None or self.daily_df.empty:
            return False, "No daily history attached; cannot evaluate the volatility regime filter."

        prior = self.daily_df[self.daily_df["timestamp"].dt.date < day]
        window = int(self.params["regime_window"])
        if len(prior) < 5:
            return False, "Not enough daily history before today to judge the regime."

        tr = daily_true_range(prior)
        pct = percentile_rank(tr, window)
        if pd.isna(pct):
            return False, "True-range percentile not yet computable."

        threshold = float(self.params["regime_percentile"])
        if pct < threshold:
            return False, (
                f"Yesterday's true range sits at the {pct:.0f}th percentile of the trailing "
                f"{window}-day range (< {threshold:.0f}th) — too quiet, skipping chop."
            )
        return True, f"Yesterday's true range at the {pct:.0f}th percentile — regime OK."

    # --- Range ------------------------------------------------------------------

    def precompute(self, full_df: pd.DataFrame) -> None:
        """Compute every day's opening range once over the whole backtest range.

        Same equivalence argument as opening_range_breakout.py's precompute():
        the range for day D depends only on a fixed, time-bounded window that
        lies entirely before ``range_end``, so by the time a bar's own clock
        time reaches it, the growing per-bar slice already contains every bar
        this method sees from the full frame. Proven in
        tests/test_backtest_engine.py::TestExpiryDayOrbPrecomputeEquivalence.
        """
        end = self.range_end
        self._range_cache = {}
        for day, day_df in full_df.groupby(full_df["timestamp"].dt.date):
            window = day_df[(day_df["timestamp"].dt.time >= self.session_open) & (day_df["timestamp"].dt.time < end)]
            if window.empty:
                continue
            self._range_cache[day] = OpeningRange30(
                high=float(window["high"].max()), low=float(window["low"].min()), complete=True
            )
        self._precompute_source = full_df

    def _cache_trustworthy(self, df: pd.DataFrame) -> bool:
        """Cheap boundary check: is ``df`` really a prefix of what precompute()
        cached? Checked at the first/mid/last row (see opening_range_breakout's
        identical guard for the rationale)."""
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

    def _opening_range(self, df: pd.DataFrame, day: date_type, now: dt_time) -> OpeningRange30 | None:
        """Compute the 09:15-09:45 range for ``day`` as known at time ``now``."""
        end = self.range_end

        # Trusts that `now` really is df.iloc[-1]'s own clock time - see
        # opening_range_breakout.py's identical guard for why that's safe.
        if now >= end and self._cache_trustworthy(df):
            cached = self._range_cache.get(day)
            if cached is not None:
                return cached

        today = _filter_day(df, day)
        window = today[(today["timestamp"].dt.time >= self.session_open) & (today["timestamp"].dt.time < end)]
        if window.empty:
            return None
        return OpeningRange30(high=float(window["high"].max()), low=float(window["low"].min()), complete=now >= end)

    # --- Signal -------------------------------------------------------------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Short-only breakout of the opening range, expiry days only.

        Args:
            df: 5-min OHLCV candles ascending by timestamp; the last row is the
                current bar (its open is the prospective entry).

        Returns:
            A SHORT signal, or WAIT.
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

        if self._armed_date == day:
            return Signal.wait("Already acted on today's expiry-day breakout.")

        if not self.is_expiry_day(day):
            return Signal.wait(f"{day} is not the weekly expiry day for {self.symbol}; sitting out.")

        if prev_ts.date() != day:
            return Signal.wait("Previous bar is from another day; no cross-session entry.")

        if now > self.params["no_entry_after"]:
            return Signal.wait(f"Past the {self.params['no_entry_after']:%H:%M} cutoff.")

        regime_ok, regime_reason = self._regime_ok(day)
        if not regime_ok:
            return Signal.wait(regime_reason)

        opening_range = self._opening_range(df, day, now)
        if opening_range is None or not opening_range.complete:
            return Signal.wait(f"Opening range not set yet (forms by {self.range_end:%H:%M}).")
        if prev_ts.time() < self.range_end:
            return Signal.wait("No breakout close yet after the opening range.")

        size_pct = opening_range.size_pct
        if size_pct < self.params["min_range_pct"]:
            return Signal.wait(
                f"Opening range too tight ({size_pct:.2%} < {self.params['min_range_pct']:.2%}); "
                f"the pin held all morning, skipping."
            )

        prev_close_price = float(prev["close"])
        if prev_close_price >= opening_range.low:
            return Signal.wait(
                f"No close below the opening range low ({opening_range.low:.2f}); short-only, "
                f"no upside signal is taken."
            )

        self._armed_date = day
        # Regime as of the last completed bar (never the entry bar itself,
        # whose high/low/close aren't known yet) — metadata only, doesn't
        # feed any decision above. Distinct from `regime_reason`, this
        # strategy's own true-range volatility-floor filter.
        regime = self.regime_detector.detect(df.iloc[:-1]).regime
        return self._build_signal(current, opening_range, size_pct, regime_reason, regime)

    def _build_signal(
        self,
        entry_bar: pd.Series,
        opening_range: OpeningRange30,
        size_pct: float,
        regime_reason: str,
        regime: str | None = None,
    ) -> Signal:
        """Assemble the short entry: half-range stop, 2:1 target."""
        entry = float(entry_bar["open"])
        stop_loss = opening_range.midpoint  # half-range stop, above entry for a short
        risk = abs(stop_loss - entry)
        if risk <= 0:
            return Signal.wait("Entry resolved to the stop price; skipping.")

        reward = float(self.params["risk_reward"]) * risk
        take_profit = entry - reward

        signal = Signal(
            signal="SHORT",
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=round(min(size_pct / (2 * float(self.params["min_range_pct"])), 1.0), 3),
            regime=regime,
            reason=(
                f"Expiry-day close below the 30-min opening range low ({opening_range.low:.2f}, "
                f"range {size_pct:.2%}); {regime_reason} Short at {entry:.2f}, stop at the range "
                f"midpoint ({stop_loss:.2f}), target {float(self.params['risk_reward']):.0f}:1."
            ),
            metadata={
                "range_high": opening_range.high,
                "range_low": opening_range.low,
                "range_size_pct": size_pct,
                "risk_per_unit": risk,
                "hard_exit_time": self.params["hard_exit_time"],
                "size_multiplier": float(self.params["size_multiplier"]),
            },
        )
        self.logger.info(
            "Signal | %s SHORT @ %.2f | SL %.2f | TP %.2f | range %.2f-%.2f (%.2f%%)",
            self.symbol, entry, stop_loss, take_profit, opening_range.low, opening_range.high, size_pct * 100,
        )
        return signal

    def reset(self) -> None:
        """Clear the one-trade-per-day state and the range cache (mainly for tests)."""
        self._armed_date = None
        self._range_cache = {}
        self._precompute_source = None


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
