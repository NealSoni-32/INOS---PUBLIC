"""Tests for the expiry-day short-only ORB.

Candles are hand-built so each rule is isolated: expiry-day detection, the
volatility regime filter, the opening-range breakout itself, and one-trade-
per-day state.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from strategies.expiry_day_orb import ExpiryDayOrbStrategy, daily_true_range
from strategies.regime_detector import TRENDING
from tests.test_candle_momentum import StubDetector


def _intraday(day: date, or_high: float, or_low: float, breakout: bool, base: float = 24000.0) -> pd.DataFrame:
    """One day of 5-min bars: a 6-bar opening range (09:15-09:45), then either a
    confirmed close below the range low (breakout) or a flat rest of session.
    """
    rows = []
    ts = datetime.combine(day, datetime.min.time()).replace(hour=9, minute=15)
    mid = (or_high + or_low) / 2

    # 6 bars set exactly [or_low, or_high], closing at the midpoint each time.
    for _ in range(6):
        rows.append({"timestamp": ts, "open": mid, "high": or_high, "low": or_low, "close": mid, "volume": 1000})
        ts += timedelta(minutes=5)

    # Trigger bar: closes below the range low (or stays inside, if not breakout).
    if breakout:
        trigger_close = or_low - 20
        rows.append({"timestamp": ts, "open": mid, "high": mid + 2, "low": trigger_close - 2, "close": trigger_close, "volume": 1000})
    else:
        rows.append({"timestamp": ts, "open": mid, "high": mid + 2, "low": mid - 2, "close": mid, "volume": 1000})
    ts += timedelta(minutes=5)

    # Rest of the session: flat, giving the entry bar an open and somewhere to end.
    for _ in range(60):
        rows.append({"timestamp": ts, "open": mid - 30, "high": mid - 25, "low": mid - 35, "close": mid - 30, "volume": 1000})
        ts += timedelta(minutes=5)

    return pd.DataFrame(rows)


def _flat_day(day: date, high: float, low: float, close: float) -> pd.DataFrame:
    """A full flat-ish day of 5-min bars for warm-up/padding (values unused by regime)."""
    rows = []
    ts = datetime.combine(day, datetime.min.time()).replace(hour=9, minute=15)
    for _ in range(75):
        rows.append({"timestamp": ts, "open": close, "high": high, "low": low, "close": close, "volume": 1000})
        ts += timedelta(minutes=5)
    return pd.DataFrame(rows)


def _daily_frame(start: date, n: int, ranges: list[float], base: float = 24000.0) -> pd.DataFrame:
    """n daily bars with the given high-low ranges, each day's close = base."""
    rows = []
    for i in range(n):
        r = ranges[i % len(ranges)]
        rows.append({
            "timestamp": pd.Timestamp(start) + pd.Timedelta(days=i),
            "open": base, "high": base + r / 2, "low": base - r / 2, "close": base, "volume": 0,
        })
    return pd.DataFrame(rows)


TUESDAY = date(2026, 6, 2)  # a real Tuesday
MONDAY = date(2026, 6, 1)


@pytest.fixture
def wide_regime_daily() -> pd.DataFrame:
    """60+ days of daily bars with a wide (high-percentile) trailing range, so
    yesterday's range clears the 40th-percentile volatility floor.
    """
    # Mostly narrow ranges, but the most recent (=yesterday relative to Tuesday) is wide.
    ranges = [50.0] * 65 + [300.0]
    return _daily_frame(TUESDAY - timedelta(days=66), 66, ranges)


@pytest.fixture
def strategy(wide_regime_daily: pd.DataFrame) -> ExpiryDayOrbStrategy:
    """A NIFTY strategy (Tuesday expiry) with a regime-passing daily history."""
    s = ExpiryDayOrbStrategy("NIFTY")
    s.set_daily_df(wide_regime_daily)
    return s


def _padded(day: date, or_high: float, or_low: float, breakout: bool) -> pd.DataFrame:
    """A few padding days plus the target day, for validate_data's min_bars."""
    days = [_flat_day(day - timedelta(days=d), 24010, 23990, 24000) for d in range(3, 0, -1)]
    days.append(_intraday(day, or_high, or_low, breakout))
    return pd.concat(days, ignore_index=True)


class TestExpiryDayDetection:
    """A plain weekday match — no holiday-shift logic."""

    def test_nifty_defaults_to_tuesday(self) -> None:
        s = ExpiryDayOrbStrategy("NIFTY")
        assert s.is_expiry_day(TUESDAY)
        assert not s.is_expiry_day(MONDAY)

    def test_banknifty_has_no_weekly_expiry(self) -> None:
        s = ExpiryDayOrbStrategy("BANKNIFTY")
        assert s.params["expiry_weekday"] is None
        assert not s.is_expiry_day(TUESDAY)

    def test_expiry_weekday_is_overridable(self) -> None:
        s = ExpiryDayOrbStrategy("NIFTY", params={"expiry_weekday": 3})  # Thursday
        assert not s.is_expiry_day(TUESDAY)
        assert s.is_expiry_day(date(2026, 6, 4))  # a Thursday


class TestDailyTrueRange:
    """The plain (unsmoothed) true range helper."""

    def test_matches_high_low_when_no_gap(self) -> None:
        df = pd.DataFrame({"high": [110.0, 108.0], "low": [100.0, 98.0], "close": [105.0, 103.0]})
        tr = daily_true_range(df)
        assert tr.iloc[1] == pytest.approx(108.0 - 98.0)

    def test_captures_a_gap(self) -> None:
        # Yesterday closed 100; today's range is 101-102, but the gap from
        # yesterday's close makes the true range 102-100=2, wider than 101-102's own 1.
        df = pd.DataFrame({"high": [100.0, 102.0], "low": [95.0, 101.0], "close": [100.0, 101.5]})
        tr = daily_true_range(df)
        assert tr.iloc[1] == pytest.approx(2.0)


class TestRegimeFilter:
    """Skip when yesterday's true range is too quiet."""

    def test_quiet_regime_is_skipped(self) -> None:
        # All-uniform ranges: yesterday sits at a low percentile among equals... use
        # a clearly low value relative to a wide trailing history instead.
        ranges = [300.0] * 65 + [10.0]  # yesterday is the tightest by far
        daily = _daily_frame(TUESDAY - timedelta(days=66), 66, ranges)
        s = ExpiryDayOrbStrategy("NIFTY")
        s.set_daily_df(daily)
        df = _padded(TUESDAY, 24100, 24000, breakout=True)
        signal = s.generate_signal(df.iloc[:9])  # just through the range + trigger bar
        # Walk bar by bar to find the eventual verdict on the trigger bar.
        result = None
        for i in range(s.min_bars, len(df)):
            result = s.generate_signal(df.iloc[: i + 1])
            if result.is_actionable or "quiet" in result.reason.lower() or "percentile" in result.reason.lower():
                break
        assert result is not None
        assert not result.is_actionable

    def test_no_daily_history_blocks_trading(self) -> None:
        s = ExpiryDayOrbStrategy("NIFTY")  # no daily_df attached
        df = _padded(TUESDAY, 24100, 24000, breakout=True)
        ok, reason = s._regime_ok(TUESDAY)
        assert not ok
        assert "no daily history" in reason.lower()


class TestBreakoutEntry:
    """Short-only, close-confirmed, expiry days only."""

    def test_short_entry_on_expiry_day(self, strategy: ExpiryDayOrbStrategy) -> None:
        df = _padded(TUESDAY, 24100, 24000, breakout=True)
        signal = None
        for i in range(strategy.min_bars, len(df)):
            signal = strategy.generate_signal(df.iloc[: i + 1])
            if signal.is_actionable:
                break
        assert signal is not None and signal.signal == "SHORT"
        assert signal.stop_loss == pytest.approx(24050.0)  # range midpoint
        assert signal.take_profit < signal.entry

    def test_two_to_one_reward_risk(self, strategy: ExpiryDayOrbStrategy) -> None:
        df = _padded(TUESDAY, 24100, 24000, breakout=True)
        signal = next(
            (s for i in range(strategy.min_bars, len(df)) if (s := strategy.generate_signal(df.iloc[: i + 1])).is_actionable),
            None,
        )
        assert signal is not None
        assert signal.reward_risk_ratio == pytest.approx(2.0, rel=1e-3)

    def test_no_breakout_no_trade(self, strategy: ExpiryDayOrbStrategy) -> None:
        df = _padded(TUESDAY, 24100, 24000, breakout=False)
        results = [strategy.generate_signal(df.iloc[: i + 1]) for i in range(strategy.min_bars, len(df))]
        assert not any(r.is_actionable for r in results)

    def test_not_expiry_day_no_trade(self, strategy: ExpiryDayOrbStrategy) -> None:
        df = _padded(MONDAY, 24100, 24000, breakout=True)
        results = [strategy.generate_signal(df.iloc[: i + 1]) for i in range(strategy.min_bars, len(df))]
        assert not any(r.is_actionable for r in results)

    def test_narrow_range_is_skipped(self, strategy: ExpiryDayOrbStrategy) -> None:
        # 24000 +- 10 => 20-point range on a ~24000 base is 0.08%, below 0.35%.
        df = _padded(TUESDAY, 24010, 23990, breakout=True)
        results = [strategy.generate_signal(df.iloc[: i + 1]) for i in range(strategy.min_bars, len(df))]
        assert not any(r.is_actionable for r in results)

    def test_one_trade_per_day(self, strategy: ExpiryDayOrbStrategy) -> None:
        df = _padded(TUESDAY, 24100, 24000, breakout=True)
        actionable = sum(
            strategy.generate_signal(df.iloc[: i + 1]).is_actionable for i in range(strategy.min_bars, len(df))
        )
        assert actionable == 1

    def test_hard_exit_time_set(self, strategy: ExpiryDayOrbStrategy) -> None:
        df = _padded(TUESDAY, 24100, 24000, breakout=True)
        signal = next(
            (s for i in range(strategy.min_bars, len(df)) if (s := strategy.generate_signal(df.iloc[: i + 1])).is_actionable),
            None,
        )
        assert signal is not None
        from datetime import time as dt_time
        assert signal.metadata["hard_exit_time"] == dt_time(15, 15)


class TestRegimeDetectorTagging:
    """Regime metadata on the entry signal — observability only, per
    Decision - Epoch C Research Design.md's Phase 2 scope. Distinct from
    TestRegimeFilter above, which is this strategy's own true-range-percentile
    volatility floor, not RegimeDetector."""

    def _first_signal(self, strategy: ExpiryDayOrbStrategy, df: pd.DataFrame):
        for i in range(strategy.min_bars, len(df)):
            candidate = strategy.generate_signal(df.iloc[: i + 1])
            if candidate.is_actionable:
                return candidate
        return None

    def test_regime_is_recorded_on_the_entry_signal(self, wide_regime_daily: pd.DataFrame) -> None:
        strategy = ExpiryDayOrbStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        strategy.set_daily_df(wide_regime_daily)
        df = _padded(TUESDAY, 24100, 24000, breakout=True)
        signal = self._first_signal(strategy, df)
        assert signal is not None
        assert signal.regime == TRENDING

    def test_regime_does_not_change_the_signal(self, wide_regime_daily: pd.DataFrame) -> None:
        df = _padded(TUESDAY, 24100, 24000, breakout=True)
        stubbed_strategy = ExpiryDayOrbStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        stubbed_strategy.set_daily_df(wide_regime_daily)
        default_strategy = ExpiryDayOrbStrategy("NIFTY")
        default_strategy.set_daily_df(wide_regime_daily)
        stubbed = self._first_signal(stubbed_strategy, df)
        default = self._first_signal(default_strategy, df)
        assert stubbed is not None and default is not None
        assert stubbed.signal == default.signal
        assert stubbed.entry == default.entry
        assert stubbed.stop_loss == default.stop_loss
        assert stubbed.take_profit == default.take_profit


class TestInterface:
    """BaseStrategy contract basics."""

    def test_empty_frame_waits(self, strategy: ExpiryDayOrbStrategy) -> None:
        assert strategy.generate_signal(pd.DataFrame()).signal == "WAIT"

    def test_reset_clears_state(self, strategy: ExpiryDayOrbStrategy) -> None:
        strategy._armed_date = TUESDAY
        strategy.reset()
        assert strategy._armed_date is None
