"""Tests for the failed-gap fade.

Candles are hand-built so each rule is isolated: gap detection, the "gap
failed" condition, entry timing, the nearer-of-two-targets rule, and the VIX
regime filter.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from strategies.gap_fade import GapFadeStrategy

DAY = date(2026, 6, 3)
PRIOR_CLOSE = 24000.0
PRIOR_HIGH = 24050.0
PRIOR_LOW = 23950.0


def _prior_day(day: date, high: float, low: float, close: float) -> pd.DataFrame:
    """One full day of 5-min bars whose overall H/L/C match the given values."""
    rows = []
    ts = datetime.combine(day, datetime.min.time()).replace(hour=9, minute=15)
    for i in range(75):
        c = close
        h = high if i == 10 else close + 2
        l = low if i == 20 else close - 2
        rows.append({"timestamp": ts, "open": c, "high": h, "low": l, "close": c, "volume": 1000})
        ts += timedelta(minutes=5)
    return pd.DataFrame(rows)


def _gap_day(day: date, gap_open: float, first_candle_close: float, tail_close: float) -> pd.DataFrame:
    """A day that opens with a gap, then the 09:15/09:20/09:25 bars forming the
    first 15-min candle (09:15-09:30), then a 09:30 entry bar and a tail.
    """
    rows = []
    ts = datetime.combine(day, datetime.min.time()).replace(hour=9, minute=15)
    extreme_hi = max(gap_open, first_candle_close) + 2
    extreme_lo = min(gap_open, first_candle_close) - 2
    # 09:15, 09:20 bars: hold at the gap.
    for _ in range(2):
        rows.append({"timestamp": ts, "open": gap_open, "high": extreme_hi, "low": extreme_lo, "close": gap_open, "volume": 1000})
        ts += timedelta(minutes=5)
    # 09:25 bar: closes the first-15-min candle (09:15-09:30) at first_candle_close.
    rows.append({"timestamp": ts, "open": gap_open, "high": extreme_hi, "low": extreme_lo, "close": first_candle_close, "volume": 1000})
    ts += timedelta(minutes=5)
    # 09:30 entry bar and onward.
    for _ in range(72):
        rows.append({
            "timestamp": ts, "open": first_candle_close, "high": first_candle_close + 5,
            "low": tail_close - 5, "close": tail_close, "volume": 1000,
        })
        ts += timedelta(minutes=5)
    return pd.DataFrame(rows)


def _build(gap_open: float, first_candle_close: float, tail_close: float = PRIOR_CLOSE) -> pd.DataFrame:
    """3 padding days + prior day + gap day."""
    days = [
        _prior_day(DAY - timedelta(days=d), PRIOR_HIGH + 5, PRIOR_LOW - 5, PRIOR_CLOSE)
        for d in range(3, 1, -1)
    ]
    days.append(_prior_day(DAY - timedelta(days=1), PRIOR_HIGH, PRIOR_LOW, PRIOR_CLOSE))
    days.append(_gap_day(DAY, gap_open, first_candle_close, tail_close))
    return pd.concat(days, ignore_index=True)


def _run_all(strategy: GapFadeStrategy, df: pd.DataFrame) -> list:
    return [strategy.generate_signal(df.iloc[: i + 1]) for i in range(strategy.min_bars, len(df))]


def _passing_vix(days: int = 300) -> pd.DataFrame:
    """A year of VIX oscillating 12-18, ending low, so today's percentile rank
    sits comfortably under the 85th (constant values would tie for the 100th
    percentile against themselves, which isn't what "passes the filter" means).
    """
    values = [12.0 + 6.0 * ((i % 10) / 10) for i in range(days)]
    values[-1] = 12.0
    return pd.DataFrame(
        {
            "timestamp": [pd.Timestamp(DAY - timedelta(days=days - i)) for i in range(days)],
            "close": values,
        }
    )


@pytest.fixture
def strategy() -> GapFadeStrategy:
    s = GapFadeStrategy("NIFTY")
    s.set_vix_df(_passing_vix())
    return s


class TestGapDetection:
    """The 0.4% gap threshold."""

    def test_gap_up_beyond_threshold_is_a_short_candidate(self, strategy: GapFadeStrategy) -> None:
        # Gap up 0.6%, then fails back inside yesterday's range.
        gap_open = PRIOR_CLOSE * 1.006
        df = _build(gap_open, first_candle_close=PRIOR_HIGH - 5)
        results = _run_all(strategy, df)
        actionable = [r for r in results if r.is_actionable]
        assert len(actionable) == 1
        assert actionable[0].signal == "SHORT"

    def test_gap_down_beyond_threshold_is_a_long_candidate(self, strategy: GapFadeStrategy) -> None:
        gap_open = PRIOR_CLOSE * 0.994
        df = _build(gap_open, first_candle_close=PRIOR_LOW + 5)
        results = _run_all(strategy, df)
        actionable = [r for r in results if r.is_actionable]
        assert len(actionable) == 1
        assert actionable[0].signal == "LONG"

    def test_gap_below_threshold_is_ignored(self, strategy: GapFadeStrategy) -> None:
        gap_open = PRIOR_CLOSE * 1.001  # 0.1%, below the 0.4% threshold
        df = _build(gap_open, first_candle_close=gap_open)
        results = _run_all(strategy, df)
        assert not any(r.is_actionable for r in results)


class TestFailedGapCondition:
    """Entry only if the gap fails to extend."""

    def test_gap_holds_outside_range_no_entry(self, strategy: GapFadeStrategy) -> None:
        gap_open = PRIOR_CLOSE * 1.006
        # First candle stays well above yesterday's high -> gap holding, not failing.
        df = _build(gap_open, first_candle_close=gap_open + 10)
        results = _run_all(strategy, df)
        assert not any(r.is_actionable for r in results)
        waits = [r.reason for r in results if "gap is holding" in r.reason.lower()]
        assert waits

    def test_gap_fails_back_inside_range_enters(self, strategy: GapFadeStrategy) -> None:
        gap_open = PRIOR_CLOSE * 1.006
        df = _build(gap_open, first_candle_close=PRIOR_HIGH - 5)  # back inside [low, high]
        results = _run_all(strategy, df)
        assert any(r.is_actionable for r in results)


class TestTargetSelection:
    """Target is whichever of gap-fill or 2R is nearer (more conservative)."""

    def test_short_target_is_nearer_of_gap_fill_or_2r(self, strategy: GapFadeStrategy) -> None:
        gap_open = PRIOR_CLOSE * 1.006
        df = _build(gap_open, first_candle_close=PRIOR_HIGH - 5)
        signal = next(r for r in _run_all(strategy, df) if r.is_actionable)
        entry = signal.entry
        risk = signal.metadata["risk_per_unit"]
        target_2r = entry - 2 * risk
        target_gap_fill = PRIOR_CLOSE
        expected = max(target_2r, target_gap_fill)  # nearer (higher) for a short
        assert signal.take_profit == pytest.approx(expected)

    def test_stop_beyond_first_candle_extreme(self, strategy: GapFadeStrategy) -> None:
        gap_open = PRIOR_CLOSE * 1.006
        first_close = PRIOR_HIGH - 5
        df = _build(gap_open, first_candle_close=first_close)
        signal = next(r for r in _run_all(strategy, df) if r.is_actionable)
        # Stop = the aggregated 09:15-09:30 candle's high (short side).
        assert signal.stop_loss >= max(gap_open, first_close)


class TestVixRegimeFilter:
    """Skip reversion trades in an event/crash VIX regime."""

    def test_high_vix_blocks_entry(self) -> None:
        s = GapFadeStrategy("NIFTY")
        # A year of low VIX, then a spike far above the 85th percentile today.
        vix = _passing_vix(300)
        vix.loc[vix.index[-1], "close"] = 45.0
        s.set_vix_df(vix)

        gap_open = PRIOR_CLOSE * 1.006
        df = _build(gap_open, first_candle_close=PRIOR_HIGH - 5)
        results = _run_all(s, df)
        assert not any(r.is_actionable for r in results)

    def test_no_vix_data_blocks_entry(self) -> None:
        s = GapFadeStrategy("NIFTY")  # no vix_df attached
        gap_open = PRIOR_CLOSE * 1.006
        df = _build(gap_open, first_candle_close=PRIOR_HIGH - 5)
        results = _run_all(s, df)
        assert not any(r.is_actionable for r in results)


class TestOneTradePerDay:
    def test_only_one_signal_per_day(self, strategy: GapFadeStrategy) -> None:
        gap_open = PRIOR_CLOSE * 1.006
        df = _build(gap_open, first_candle_close=PRIOR_HIGH - 5)
        results = _run_all(strategy, df)
        assert sum(r.is_actionable for r in results) == 1

    def test_reset_clears_state(self, strategy: GapFadeStrategy) -> None:
        strategy._armed_date = DAY
        strategy.reset()
        assert strategy._armed_date is None


class TestInterface:
    def test_empty_frame_waits(self, strategy: GapFadeStrategy) -> None:
        assert strategy.generate_signal(pd.DataFrame()).signal == "WAIT"

    def test_time_exit_set(self, strategy: GapFadeStrategy) -> None:
        gap_open = PRIOR_CLOSE * 1.006
        df = _build(gap_open, first_candle_close=PRIOR_HIGH - 5)
        signal = next(r for r in _run_all(strategy, df) if r.is_actionable)
        from datetime import time as dt_time
        assert signal.metadata["hard_exit_time"] == dt_time(13, 0)
