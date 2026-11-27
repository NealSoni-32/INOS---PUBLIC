"""Tests for the Opening Range Breakout strategy (v2).

Candles are hand-built one day at a time so each rule can be exercised in
isolation: range detection, the close-confirmed next-open entry, the half-range
stop, the previous-day trend filter, volume confirmation, the size and gap
filters, the time-of-day filters, and one-trade-per-day state.

Fixtures reflect v2 defaults: min range 0.5%, stop at the range midpoint, trend
filter on. A "previous day" is built explicitly green or red so the trend filter
has a bias to act on.
"""

from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta

import pandas as pd
import pytest

from strategies.base_strategy import Signal
from strategies.opening_range_breakout import (
    ALLOWED_RANGE_MINUTES,
    OpeningRange,
    OpeningRangeBreakoutStrategy,
)
from strategies.regime_detector import TRENDING
from tests.test_candle_momentum import StubDetector

# A comfortable range: 200 wide on ~24,050 = 0.83%, inside the [0.5%, 1.5%] band.
OR_HIGH = 24_150.0
OR_LOW = 23_950.0
MID = (OR_HIGH + OR_LOW) / 2  # 24,050


def candle(ts: datetime, open_: float, high: float, low: float, close: float, volume: float = 1000) -> dict:
    """Build one candle row."""
    return {"timestamp": ts, "open": open_, "high": high, "low": low, "close": close, "volume": volume}


def prior_day(day: date, close_at: float = MID, bias: str = "LONG", n: int = 75) -> list[dict]:
    """A full previous day that closes clearly green or red.

    Args:
        day: The date.
        close_at: The last bar's close (used by the gap filter as prev close).
        bias: "LONG" for a green day (close > open), "SHORT" for a red day.
        n: Bars in the day.

    Returns:
        A day of candles whose first open and last close encode the bias.
    """
    first_open = close_at - 100 if bias == "LONG" else close_at + 100
    rows = []
    ts = datetime.combine(day, dt_time(9, 15))
    for i in range(n):
        o = first_open if i == 0 else close_at
        c = close_at if i == n - 1 else (first_open if i == 0 else close_at)
        rows.append(candle(ts, o, max(o, c) + 3, min(o, c) - 3, c))
        ts += timedelta(minutes=5)
    return rows


def flat_prior_day(day: date, close_at: float = MID, n: int = 75) -> list[dict]:
    """A previous day that opens and closes at the same price (no bias)."""
    rows = []
    ts = datetime.combine(day, dt_time(9, 15))
    for i in range(n):
        rows.append(candle(ts, close_at, close_at + 3, close_at - 3, close_at))
        ts += timedelta(minutes=5)
    return rows


def build_day(
    day: date,
    or_high: float = OR_HIGH,
    or_low: float = OR_LOW,
    breakout: str | None = "LONG",
    breakout_bar_index: int = 3,
    or_volume: float = 1000,
    breakout_volume: float = 3000,
) -> list[dict]:
    """Build a trading day with a defined opening range and optional breakout.

    The bar *after* the breakout close opens at the breakout level, so the
    strategy's next-open entry lands beyond the range (as it would in real data).

    Args:
        day: The trading date.
        or_high / or_low: Opening-range extremes (bars 09:15-09:30).
        breakout: "LONG", "SHORT", or None.
        breakout_bar_index: Which post-range bar (0-based from 09:30) closes beyond.
        or_volume: Volume on each opening-range candle.
        breakout_volume: Volume on the breakout candle.

    Returns:
        A full session: 3 opening-range bars then 72 post-range bars.
    """
    rows = []
    ts = datetime.combine(day, dt_time(9, 15))
    mid = (or_high + or_low) / 2

    # Three opening-range bars that set exactly [or_low, or_high].
    or_specs = [(mid, or_high, or_low, mid), (mid, or_high - 1, or_low + 1, mid), (mid, or_high - 1, or_low + 1, mid)]
    for o, h, l, c in or_specs:
        rows.append(candle(ts, o, h, l, c, volume=or_volume))
        ts += timedelta(minutes=5)

    long_level = or_high + 40
    short_level = or_low - 40

    for i in range(72):
        if breakout == "LONG" and i == breakout_bar_index:
            rows.append(candle(ts, mid, long_level + 5, mid - 5, long_level, volume=breakout_volume))
        elif breakout == "SHORT" and i == breakout_bar_index:
            rows.append(candle(ts, mid, mid + 5, short_level - 5, short_level, volume=breakout_volume))
        elif breakout == "LONG" and i > breakout_bar_index:
            # Entry bar and after: hold the breakout level, so the day trends up
            # and closes green (also makes it a valid green 'previous day').
            rows.append(candle(ts, long_level, long_level + 5, long_level - 5, long_level, volume=or_volume))
        elif breakout == "SHORT" and i > breakout_bar_index:
            rows.append(candle(ts, short_level, short_level + 5, short_level - 5, short_level, volume=or_volume))
        else:
            rows.append(candle(ts, mid, mid + 5, mid - 5, mid, volume=or_volume))
        ts += timedelta(minutes=5)
    return rows


def frame(*days: list[dict]) -> pd.DataFrame:
    """Combine day-lists into a sorted OHLCV frame."""
    rows = [row for day in days for row in day]
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def signal_at(strategy: OpeningRangeBreakoutStrategy, df: pd.DataFrame) -> Signal:
    """Walk the frame bar by bar and return the first actionable signal (or last WAIT)."""
    last = Signal.wait("no bars evaluated")
    for i in range(strategy.min_bars, len(df)):
        last = strategy.generate_signal(df.iloc[: i + 1])
        if last.is_actionable:
            return last
    return last


def wait_reasons(strategy: OpeningRangeBreakoutStrategy, df: pd.DataFrame) -> tuple[list[str], Signal | None]:
    """Return every WAIT reason across the frame, and the actionable signal if one fires."""
    reasons: list[str] = []
    for i in range(strategy.min_bars, len(df)):
        s = strategy.generate_signal(df.iloc[: i + 1])
        if s.is_actionable:
            return reasons, s
        reasons.append(s.reason)
    return reasons, None


def long_day() -> pd.DataFrame:
    """A green previous day followed by a valid LONG breakout day."""
    return frame(prior_day(date(2026, 7, 16), bias="LONG"), build_day(date(2026, 7, 17), breakout="LONG"))


def short_day() -> pd.DataFrame:
    """A red previous day followed by a valid SHORT breakout day."""
    return frame(prior_day(date(2026, 7, 16), bias="SHORT"), build_day(date(2026, 7, 17), breakout="SHORT"))


@pytest.fixture
def strategy() -> OpeningRangeBreakoutStrategy:
    """A default NIFTY ORB strategy (15-min range, v2 defaults)."""
    return OpeningRangeBreakoutStrategy("NIFTY")


class TestConstruction:
    """Setup and parameters."""

    def test_v2_defaults(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        assert strategy.params["stop_range_fraction"] == 0.5
        assert strategy.params["use_trend_filter"] is True
        assert strategy.params["volume_multiplier"] == 1.2
        assert strategy.params["min_range_pct"] == 0.005

    def test_range_minutes_options(self) -> None:
        assert OpeningRangeBreakoutStrategy("NIFTY", {"range_minutes": 30}).range_end == dt_time(9, 45)
        assert OpeningRangeBreakoutStrategy("NIFTY", {"range_minutes": 45}).range_end == dt_time(10, 0)

    def test_invalid_range_minutes_rejected(self) -> None:
        with pytest.raises(ValueError, match="range_minutes"):
            OpeningRangeBreakoutStrategy("NIFTY", {"range_minutes": 20})

    def test_allowed_options(self) -> None:
        assert ALLOWED_RANGE_MINUTES == (15, 30, 45)

    def test_name(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        assert strategy.name == "ORB[NIFTY]"


class TestOpeningRangeObject:
    """The OpeningRange value object."""

    def test_size_and_midpoint(self) -> None:
        rng = OpeningRange(high=24_100, low=24_000, bars=3, complete=True)
        assert rng.size == 100
        assert rng.midpoint == 24_050

    def test_avg_volume_default(self) -> None:
        assert OpeningRange(high=24_100, low=24_000, bars=3, complete=True).avg_volume == 0.0


class TestRangeDetection:
    """The opening range is the first N minutes' high/low."""

    def test_detects_the_range(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        df = frame(build_day(date(2026, 7, 17), breakout=None))
        rng = strategy._opening_range(df, date(2026, 7, 17), dt_time(9, 40))
        assert rng.high == OR_HIGH
        assert rng.low == OR_LOW
        assert rng.bars == 3
        assert rng.complete

    def test_captures_average_volume(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        df = frame(build_day(date(2026, 7, 17), breakout=None, or_volume=1500))
        rng = strategy._opening_range(df, date(2026, 7, 17), dt_time(9, 40))
        assert rng.avg_volume == pytest.approx(1500)

    def test_range_incomplete_before_end(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        df = frame(build_day(date(2026, 7, 17), breakout=None))
        assert not strategy._opening_range(df, date(2026, 7, 17), dt_time(9, 25)).complete


class TestBreakoutEntry:
    """Close-confirmed breakout, entry on the next candle's open."""

    def test_long_breakout(self) -> None:
        signal = signal_at(OpeningRangeBreakoutStrategy("NIFTY"), long_day())
        assert signal.signal == "LONG"
        assert signal.entry == pytest.approx(OR_HIGH + 40)          # entry bar opens at breakout level
        assert signal.take_profit > signal.entry
        assert signal.reward_risk_ratio == pytest.approx(1.5, rel=1e-3)

    def test_short_breakout(self) -> None:
        signal = signal_at(OpeningRangeBreakoutStrategy("NIFTY"), short_day())
        assert signal.signal == "SHORT"
        assert signal.entry == pytest.approx(OR_LOW - 40)
        assert signal.take_profit < signal.entry

    def test_no_breakout_waits(self) -> None:
        df = frame(prior_day(date(2026, 7, 16), bias="LONG"), build_day(date(2026, 7, 17), breakout=None))
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY"), df).signal == "WAIT"

    def test_hard_exit_time_in_metadata(self) -> None:
        signal = signal_at(OpeningRangeBreakoutStrategy("NIFTY"), long_day())
        assert signal.metadata["hard_exit_time"] == dt_time(15, 10)


class TestHalfRangeStop:
    """v2 stop sits at the range midpoint by default."""

    def test_default_stop_is_midpoint(self) -> None:
        signal = signal_at(OpeningRangeBreakoutStrategy("NIFTY"), long_day())
        # fraction 0.5: stop = high - 0.5*range = 24,150 - 100 = 24,050 (midpoint).
        assert signal.stop_loss == pytest.approx(MID)
        assert signal.metadata["stop_range_fraction"] == 0.5

    def test_short_stop_is_midpoint(self) -> None:
        signal = signal_at(OpeningRangeBreakoutStrategy("NIFTY"), short_day())
        # fraction 0.5: stop = low + 0.5*range = 23,950 + 100 = 24,050 (midpoint).
        assert signal.stop_loss == pytest.approx(MID)

    def test_full_range_stop_recovers_original(self) -> None:
        df = frame(prior_day(date(2026, 7, 16), bias="LONG"),
                   build_day(date(2026, 7, 17), breakout="LONG"))
        signal = signal_at(OpeningRangeBreakoutStrategy("NIFTY", {"stop_range_fraction": 1.0}), df)
        assert signal.stop_loss == pytest.approx(OR_LOW)           # opposite end

    def test_half_range_halves_risk_vs_full(self) -> None:
        half = signal_at(OpeningRangeBreakoutStrategy("NIFTY", {"stop_range_fraction": 0.5}), long_day())
        full = signal_at(OpeningRangeBreakoutStrategy("NIFTY", {"stop_range_fraction": 1.0}), long_day())
        # Half-range risk is smaller; the difference is exactly half the range.
        assert half.risk_per_unit < full.risk_per_unit
        assert full.risk_per_unit - half.risk_per_unit == pytest.approx((OR_HIGH - OR_LOW) / 2)


class TestTrendFilter:
    """Only take breakouts aligned with the previous day's direction."""

    def test_long_allowed_after_green_day(self) -> None:
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY"), long_day()).signal == "LONG"

    def test_long_blocked_after_red_day(self) -> None:
        df = frame(prior_day(date(2026, 7, 16), bias="SHORT"), build_day(date(2026, 7, 17), breakout="LONG"))
        reasons, actionable = wait_reasons(OpeningRangeBreakoutStrategy("NIFTY"), df)
        assert actionable is None
        assert any("against the trend" in r.lower() for r in reasons)

    def test_short_allowed_after_red_day(self) -> None:
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY"), short_day()).signal == "SHORT"

    def test_short_blocked_after_green_day(self) -> None:
        df = frame(prior_day(date(2026, 7, 16), bias="LONG"), build_day(date(2026, 7, 17), breakout="SHORT"))
        _, actionable = wait_reasons(OpeningRangeBreakoutStrategy("NIFTY"), df)
        assert actionable is None

    def test_disabling_filter_allows_counter_trend(self) -> None:
        # LONG breakout after a red day: blocked by default, allowed without the filter.
        df = frame(prior_day(date(2026, 7, 16), bias="SHORT"), build_day(date(2026, 7, 17), breakout="LONG"))
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY", {"use_trend_filter": False}), df).signal == "LONG"

    def test_flat_previous_day_blocks_when_filter_on(self) -> None:
        df = frame(flat_prior_day(date(2026, 7, 16)), build_day(date(2026, 7, 17), breakout="LONG"))
        _, actionable = wait_reasons(OpeningRangeBreakoutStrategy("NIFTY"), df)
        assert actionable is None

    def test_previous_day_bias_helper(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        green = frame(prior_day(date(2026, 7, 16), bias="LONG"), build_day(date(2026, 7, 17)))
        red = frame(prior_day(date(2026, 7, 16), bias="SHORT"), build_day(date(2026, 7, 17)))
        assert strategy._previous_day_bias(green, date(2026, 7, 17)) == "LONG"
        assert strategy._previous_day_bias(red, date(2026, 7, 17)) == "SHORT"
        assert strategy._previous_day_bias(green, date(2026, 7, 16)) is None  # no prior day


class TestVolumeConfirmation:
    """The breakout candle must trade with conviction — when volume exists."""

    def test_low_volume_breakout_is_skipped(self) -> None:
        # Breakout volume 1000 == the OR average, below the 1.2x threshold.
        df = frame(
            prior_day(date(2026, 7, 16), bias="LONG"),
            build_day(date(2026, 7, 17), breakout="LONG", or_volume=1000, breakout_volume=1000),
        )
        reasons, actionable = wait_reasons(OpeningRangeBreakoutStrategy("NIFTY"), df)
        assert actionable is None
        assert any("volume" in r.lower() for r in reasons)

    def test_high_volume_breakout_passes(self) -> None:
        df = frame(
            prior_day(date(2026, 7, 16), bias="LONG"),
            build_day(date(2026, 7, 17), breakout="LONG", or_volume=1000, breakout_volume=2000),
        )
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY"), df).signal == "LONG"

    def test_multiplier_is_tunable(self) -> None:
        # Breakout at 1.1x: passes at multiplier 1.0, fails at 1.5.
        loose = frame(
            prior_day(date(2026, 7, 16), bias="LONG"),
            build_day(date(2026, 7, 17), breakout="LONG", or_volume=1000, breakout_volume=1100),
        )
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY", {"volume_multiplier": 1.0}), loose).signal == "LONG"
        strict = frame(
            prior_day(date(2026, 7, 16), bias="LONG"),
            build_day(date(2026, 7, 17), breakout="LONG", or_volume=1000, breakout_volume=1100),
        )
        _, actionable = wait_reasons(OpeningRangeBreakoutStrategy("NIFTY", {"volume_multiplier": 1.5}), strict)
        assert actionable is None

    def test_zero_volume_data_skips_the_check(self) -> None:
        # Yahoo index case: all volumes 0 -> the filter can't apply, so it passes.
        df = frame(
            prior_day(date(2026, 7, 16), bias="LONG"),
            build_day(date(2026, 7, 17), breakout="LONG", or_volume=0, breakout_volume=0),
        )
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY"), df).signal == "LONG"


class TestOneTradePerDay:
    """The first breakout is the day's only trade — filters veto, never defer."""

    def test_only_one_signal_per_day(self) -> None:
        df = long_day()
        strategy = OpeningRangeBreakoutStrategy("NIFTY")
        count = sum(
            strategy.generate_signal(df.iloc[: i + 1]).is_actionable
            for i in range(strategy.min_bars, len(df))
        )
        assert count == 1

    def test_a_vetoed_first_breakout_does_not_defer_to_a_later_one(self) -> None:
        # First breakout is counter-trend (blocked); the day must produce no trade,
        # not fall through to a later breakout.
        df = frame(prior_day(date(2026, 7, 16), bias="SHORT"), build_day(date(2026, 7, 17), breakout="LONG"))
        _, actionable = wait_reasons(OpeningRangeBreakoutStrategy("NIFTY"), df)
        assert actionable is None

    def test_new_day_can_trade_again(self) -> None:
        strategy = OpeningRangeBreakoutStrategy("NIFTY")
        df = frame(
            prior_day(date(2026, 7, 15), bias="LONG"),
            build_day(date(2026, 7, 16), breakout="LONG"),
            build_day(date(2026, 7, 17), breakout="LONG"),
        )
        days = set()
        for i in range(strategy.min_bars, len(df)):
            s = strategy.generate_signal(df.iloc[: i + 1])
            if s.is_actionable:
                days.add(pd.Timestamp(df.iloc[i]["timestamp"]).date())
        assert days == {date(2026, 7, 16), date(2026, 7, 17)}

    def test_reset_clears_day_state(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        strategy._armed_date = date(2026, 7, 17)
        strategy.reset()
        assert strategy._armed_date is None


class TestRangeSizeFilters:
    """Skip tiny (choppy) and huge (gap) opening ranges. v2 floor is 0.5%."""

    def test_range_below_half_percent_is_skipped(self) -> None:
        # 100 wide on 24,050 = 0.42%, below the 0.5% floor (was allowed in v1).
        df = frame(
            prior_day(date(2026, 7, 16), bias="LONG", close_at=24_050),
            build_day(date(2026, 7, 17), or_high=24_100, or_low=24_000, breakout="LONG"),
        )
        reasons, actionable = wait_reasons(OpeningRangeBreakoutStrategy("NIFTY"), df)
        assert actionable is None
        assert any("tight" in r.lower() for r in reasons)

    def test_huge_range_is_skipped(self) -> None:
        # 700 wide on ~24,050 = 2.9%, above the 1.5% ceiling.
        df = frame(
            prior_day(date(2026, 7, 16), bias="LONG", close_at=24_050),
            build_day(date(2026, 7, 17), or_high=24_400, or_low=23_700, breakout="LONG"),
        )
        reasons, actionable = wait_reasons(OpeningRangeBreakoutStrategy("NIFTY"), df)
        assert actionable is None
        assert any("wide" in r.lower() for r in reasons)

    def test_normal_range_passes(self) -> None:
        # 200 wide on 24,050 = 0.83%, inside the band.
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY"), long_day()).signal == "LONG"


class TestGapFilter:
    """Skip days that gapped away from the prior close."""

    def test_gap_is_skipped(self) -> None:
        # Prev close 23,000 but range midpoint ~24,050: a ~4.5% gap.
        df = frame(
            prior_day(date(2026, 7, 16), bias="LONG", close_at=23_000),
            build_day(date(2026, 7, 17), breakout="LONG"),
        )
        reasons, actionable = wait_reasons(OpeningRangeBreakoutStrategy("NIFTY"), df)
        assert actionable is None
        assert any("gap" in r.lower() for r in reasons)

    def test_no_gap_passes(self) -> None:
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY"), long_day()).signal == "LONG"


class TestTimeFilters:
    """No entry after 14:00; the range must be complete first."""

    def test_no_entry_after_cutoff(self) -> None:
        # Breakout close at bar 56 (14:10) -> entry 14:15, past the 14:00 cutoff.
        df = frame(
            prior_day(date(2026, 7, 16), bias="LONG"),
            build_day(date(2026, 7, 17), breakout="LONG", breakout_bar_index=56),
        )
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY"), df).signal == "WAIT"

    def test_cutoff_is_tunable(self) -> None:
        df = frame(
            prior_day(date(2026, 7, 16), bias="LONG"),
            build_day(date(2026, 7, 17), breakout="LONG", breakout_bar_index=56),
        )
        assert signal_at(OpeningRangeBreakoutStrategy("NIFTY", {"no_entry_after": dt_time(15, 0)}), df).signal == "LONG"


class TestRegimeTagging:
    """Regime metadata on the entry signal — observability only, per
    Decision - Epoch C Research Design.md's Phase 2 scope."""

    def test_regime_is_recorded_on_the_entry_signal(self) -> None:
        strategy = OpeningRangeBreakoutStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        signal = signal_at(strategy, long_day())
        assert signal.is_actionable
        assert signal.regime == TRENDING

    def test_regime_stays_unknown_without_enough_history(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        df = long_day()
        signal = strategy.generate_signal(df.iloc[: strategy.min_bars])
        assert signal.regime in (None, "UNKNOWN")

    def test_regime_does_not_change_the_signal(self) -> None:
        df = long_day()
        stubbed = signal_at(OpeningRangeBreakoutStrategy("NIFTY", regime_detector=StubDetector(TRENDING)), df)
        default = signal_at(OpeningRangeBreakoutStrategy("NIFTY"), df)
        assert stubbed.signal == default.signal
        assert stubbed.entry == default.entry
        assert stubbed.stop_loss == default.stop_loss
        assert stubbed.take_profit == default.take_profit


class TestConfidence:
    """Mid-band ranges score in the expected window."""

    def test_confidence_in_range(self) -> None:
        signal = signal_at(OpeningRangeBreakoutStrategy("NIFTY"), long_day())
        assert 0.5 <= signal.confidence <= 0.9


class TestInterface:
    """ORB honours the BaseStrategy contract."""

    def test_empty_frame_waits(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        assert strategy.generate_signal(pd.DataFrame()).signal == "WAIT"

    def test_missing_columns_wait(self, strategy: OpeningRangeBreakoutStrategy) -> None:
        df = frame(build_day(date(2026, 7, 17), breakout=None)).drop(columns=["volume"])
        assert strategy.generate_signal(df).signal == "WAIT"

    def test_signal_dict_has_spec_keys(self) -> None:
        payload = signal_at(OpeningRangeBreakoutStrategy("NIFTY"), long_day()).as_dict()
        assert {"signal", "entry", "stop_loss", "take_profit", "confidence", "reason"} <= set(payload)
