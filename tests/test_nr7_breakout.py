"""Tests for the NR7 compression breakout.

Candles are hand-built so each rule is isolated: NR7/coil detection, the
setup-range filter, the straddle stop-order entry (both directions, tie-break,
cutoff), and the chandelier trail via ``manage_position``.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import PositionView
from strategies.nr7_breakout import NR7BreakoutStrategy
from strategies.regime_detector import TRENDING
from tests.test_candle_momentum import StubDetector

DAY = date(2026, 6, 3)


def _daily(ranges: list[float], closes_near: list[str], base: float = 24000.0) -> pd.DataFrame:
    """Build daily bars with the given ranges; ``closes_near`` is 'high'/'low'/'mid'
    per day, controlling where within the range that day's close sits.
    """
    rows = []
    start = DAY - timedelta(days=len(ranges))
    for i, (r, near) in enumerate(zip(ranges, closes_near)):
        high, low = base + r / 2, base - r / 2
        if near == "high":
            close = high - 0.1 * r  # within 10% of high
        elif near == "low":
            close = low + 0.1 * r
        else:
            close = base
        rows.append({
            "timestamp": pd.Timestamp(start) + pd.Timedelta(days=i),
            "open": base, "high": high, "low": low, "close": close, "volume": 0,
        })
    return pd.DataFrame(rows)


def _make_daily_nr7(bias: str = "LONG", setup_range: float = 100.0, base: float = 24000.0) -> pd.DataFrame:
    """7 daily bars where the last is the narrowest (NR7) and coils per ``bias``."""
    ranges = [300.0, 280.0, 260.0, 240.0, 220.0, 200.0, setup_range]
    near = ["mid"] * 6 + ["high" if bias == "LONG" else "low"]
    return _daily(ranges, near, base)


def _intraday(day: date, prices: list[dict]) -> pd.DataFrame:
    """5-min bars for one day from a list of partial dicts (defaults filled in)."""
    rows = []
    ts = datetime.combine(day, datetime.min.time()).replace(hour=9, minute=15)
    for p in prices:
        row = {"timestamp": ts, "open": p.get("open", 24000), "high": p.get("high", 24005),
               "low": p.get("low", 23995), "close": p.get("close", 24000), "volume": 1000}
        rows.append(row)
        ts += timedelta(minutes=5)
    return pd.DataFrame(rows)


def _flat_day(day: date, price: float = 24000.0, n: int = 75) -> pd.DataFrame:
    return _intraday(day, [{"open": price, "high": price + 5, "low": price - 5, "close": price}] * n)


def _padded_intraday(day: date, day_bars: pd.DataFrame) -> pd.DataFrame:
    """A few flat padding days plus the target day's bars."""
    days = [_flat_day(day - timedelta(days=d)) for d in range(3, 0, -1)]
    days.append(day_bars)
    return pd.concat(days, ignore_index=True)


def _session_bars(start_hm: tuple[int, int], n: int, **kw) -> list[dict]:
    """n bars from 09:15 up to (not including) the given start, then n more from there."""
    pre_count = ((start_hm[0] - 9) * 60 + (start_hm[1] - 15)) // 5
    bars = [{"open": 24000, "high": 24005, "low": 23995, "close": 24000} for _ in range(pre_count)]
    bars += [dict(**kw)] if n == 1 else [dict(**kw) for _ in range(n)]
    return bars


@pytest.fixture
def strategy() -> NR7BreakoutStrategy:
    s = NR7BreakoutStrategy("NIFTY")
    s.set_daily_df(_make_daily_nr7(bias="LONG", setup_range=100.0))
    return s


class TestNR7Detection:
    """Narrowest-of-7 plus the coil-closeness and setup-range checks."""

    def test_setup_found_for_bullish_coil(self, strategy: NR7BreakoutStrategy) -> None:
        setup, reason = strategy._setup(DAY)
        assert setup is not None
        assert setup.bias == "LONG"
        assert "narrowest" in reason.lower()

    def test_not_narrowest_no_setup(self) -> None:
        s = NR7BreakoutStrategy("NIFTY")
        ranges = [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 200.0]  # last is NOT narrowest
        s.set_daily_df(_daily(ranges, ["mid"] * 7))
        setup, reason = s._setup(DAY)
        assert setup is None
        assert "wasn't the narrowest" in reason

    def test_no_coil_no_setup(self) -> None:
        s = NR7BreakoutStrategy("NIFTY")
        ranges = [300.0, 280.0, 260.0, 240.0, 220.0, 200.0, 100.0]
        s.set_daily_df(_daily(ranges, ["mid"] * 7))  # narrowest, but closes mid-range
        setup, reason = s._setup(DAY)
        assert setup is None
        assert "no coil" in reason.lower()

    def test_wide_setup_day_is_rejected(self) -> None:
        s = NR7BreakoutStrategy("NIFTY")
        # 380 points on a 24000 base is 1.58% (> 1.5%) — genuinely the narrowest
        # of the 7 (the other days are wider still), but not real compression.
        ranges = [800.0, 700.0, 600.0, 500.0, 450.0, 400.0, 380.0]
        s.set_daily_df(_daily(ranges, ["mid"] * 6 + ["high"]))
        setup, reason = s._setup(DAY)
        assert setup is None
        assert "compression" in reason.lower()

    def test_bearish_coil_detected(self) -> None:
        s = NR7BreakoutStrategy("NIFTY")
        s.set_daily_df(_make_daily_nr7(bias="SHORT", setup_range=100.0))
        setup, _ = s._setup(DAY)
        assert setup is not None
        assert setup.bias == "SHORT"

    def test_no_daily_history_blocks(self) -> None:
        s = NR7BreakoutStrategy("NIFTY")
        setup, reason = s._setup(DAY)
        assert setup is None
        assert "no daily history" in reason.lower()


class TestStraddleEntry:
    """Stop-order entry, both sides live, active 09:20-12:00."""

    def test_long_trigger_fires_on_high_breach(self, strategy: NR7BreakoutStrategy) -> None:
        setup, _ = strategy._setup(DAY)
        long_trigger = setup.prev_high + strategy.params["tick_size"]

        bars = _session_bars((9, 20), 1, open=24000, high=long_trigger + 5, low=23998, close=long_trigger + 2)
        df = _padded_intraday(DAY, _intraday(DAY, bars))
        signal = next(
            (s for i in range(strategy.min_bars, len(df)) if (s := strategy.generate_signal(df.iloc[: i + 1])).is_actionable),
            None,
        )
        assert signal is not None
        assert signal.signal == "LONG"
        assert signal.stop_loss == pytest.approx(setup.midpoint)

    def test_short_trigger_fires_on_low_breach(self) -> None:
        s = NR7BreakoutStrategy("NIFTY")
        s.set_daily_df(_make_daily_nr7(bias="SHORT", setup_range=100.0))
        setup, _ = s._setup(DAY)
        short_trigger = setup.prev_low - s.params["tick_size"]

        bars = _session_bars((9, 20), 1, open=24000, high=24002, low=short_trigger - 5, close=short_trigger - 2)
        df = _padded_intraday(DAY, _intraday(DAY, bars))
        signal = next(
            (sig for i in range(s.min_bars, len(df)) if (sig := s.generate_signal(df.iloc[: i + 1])).is_actionable),
            None,
        )
        assert signal is not None
        assert signal.signal == "SHORT"

    def test_no_trigger_before_entry_start(self, strategy: NR7BreakoutStrategy) -> None:
        setup, _ = strategy._setup(DAY)
        long_trigger = setup.prev_high + strategy.params["tick_size"]
        # A breach at 09:15 (before the 09:20 window opens) must not fire.
        bars = [{"open": 24000, "high": long_trigger + 5, "low": 23998, "close": long_trigger + 2}]
        bars += [{"open": 24000, "high": 24005, "low": 23995, "close": 24000} for _ in range(74)]
        df = _padded_intraday(DAY, _intraday(DAY, bars))
        results = [strategy.generate_signal(df.iloc[: i + 1]) for i in range(strategy.min_bars, len(df))]
        assert not any(r.is_actionable for r in results)

    def test_no_fill_by_cutoff_cancels(self, strategy: NR7BreakoutStrategy) -> None:
        # Neither trigger ever touched all day.
        df = _padded_intraday(DAY, _flat_day(DAY))
        results = [strategy.generate_signal(df.iloc[: i + 1]) for i in range(strategy.min_bars, len(df))]
        assert not any(r.is_actionable for r in results)
        assert any("cancellation" in r.reason.lower() for r in results)

    def test_fill_price_reflects_a_gap_through_the_trigger(self, strategy: NR7BreakoutStrategy) -> None:
        setup, _ = strategy._setup(DAY)
        long_trigger = setup.prev_high + strategy.params["tick_size"]
        gapped_open = long_trigger + 20  # bar opens already past the trigger
        bars = _session_bars((9, 20), 1, open=gapped_open, high=gapped_open + 5, low=gapped_open - 2, close=gapped_open + 1)
        df = _padded_intraday(DAY, _intraday(DAY, bars))
        signal = next(
            (s for i in range(strategy.min_bars, len(df)) if (s := strategy.generate_signal(df.iloc[: i + 1])).is_actionable),
            None,
        )
        assert signal is not None
        assert signal.entry == pytest.approx(gapped_open)  # worse than the trigger, not the trigger itself

    def test_one_trade_per_day(self, strategy: NR7BreakoutStrategy) -> None:
        setup, _ = strategy._setup(DAY)
        long_trigger = setup.prev_high + strategy.params["tick_size"]
        bars = _session_bars((9, 20), 3, open=long_trigger + 1, high=long_trigger + 5, low=long_trigger - 1, close=long_trigger + 2)
        df = _padded_intraday(DAY, _intraday(DAY, bars))
        actionable = sum(
            strategy.generate_signal(df.iloc[: i + 1]).is_actionable for i in range(strategy.min_bars, len(df))
        )
        assert actionable == 1


class TestRegimeTagging:
    """Regime metadata on the entry signal — observability only, per
    Decision - Epoch C Research Design.md's Phase 2 scope."""

    def _entry_df(self) -> pd.DataFrame:
        bars = _session_bars((9, 20), 1, open=24000, high=24200, low=23998, close=24150)
        return _padded_intraday(DAY, _intraday(DAY, bars))

    def _first_signal(self, strategy: NR7BreakoutStrategy, df: pd.DataFrame):
        for i in range(strategy.min_bars, len(df)):
            candidate = strategy.generate_signal(df.iloc[: i + 1])
            if candidate.is_actionable:
                return candidate
        return None

    def test_regime_is_recorded_on_the_entry_signal(self) -> None:
        strategy = NR7BreakoutStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        strategy.set_daily_df(_make_daily_nr7(bias="LONG", setup_range=100.0))
        signal = self._first_signal(strategy, self._entry_df())
        assert signal is not None
        assert signal.regime == TRENDING

    def test_regime_does_not_change_the_signal(self) -> None:
        df = self._entry_df()
        stubbed_strategy = NR7BreakoutStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        stubbed_strategy.set_daily_df(_make_daily_nr7(bias="LONG", setup_range=100.0))
        default_strategy = NR7BreakoutStrategy("NIFTY")
        default_strategy.set_daily_df(_make_daily_nr7(bias="LONG", setup_range=100.0))
        stubbed = self._first_signal(stubbed_strategy, df)
        default = self._first_signal(default_strategy, df)
        assert stubbed is not None and default is not None
        assert stubbed.signal == default.signal
        assert stubbed.entry == default.entry
        assert stubbed.stop_loss == default.stop_loss
        assert stubbed.take_profit == default.take_profit


class TestChandelierTrail:
    """manage_position: only ever tightens, off 5-min ATR."""

    def test_long_trail_uses_highest_high_since_entry(self, strategy: NR7BreakoutStrategy) -> None:
        # Build a rising 5-min series so ATR is well-defined and high-since-entry grows.
        base = 24000.0
        rows = []
        ts = datetime(2026, 6, 3, 9, 15)
        for i in range(30):
            price = base + i * 5
            rows.append({"timestamp": ts, "open": price, "high": price + 3, "low": price - 3, "close": price, "volume": 1000})
            ts += timedelta(minutes=5)
        df = pd.DataFrame(rows)

        position = PositionView(direction="LONG", entry=base, initial_stop=base - 50, stop_loss=base - 50, take_profit=base + 5000, bars_held=29)
        action = strategy.manage_position(position, df)
        assert action is not None
        assert action.kind == "SET_STOP"
        # New stop should be below the highest high but above the old (far) stop.
        assert action.stop > position.stop_loss

    def test_no_trail_when_atr_not_warmed_up(self, strategy: NR7BreakoutStrategy) -> None:
        rows = [{"timestamp": datetime(2026, 6, 3, 9, 15) + timedelta(minutes=5 * i),
                 "open": 24000, "high": 24005, "low": 23995, "close": 24000, "volume": 1000} for i in range(3)]
        df = pd.DataFrame(rows)
        position = PositionView(direction="LONG", entry=24000, initial_stop=23950, stop_loss=23950, take_profit=30000, bars_held=2)
        assert strategy.manage_position(position, df) is None

    def test_short_trail_only_tightens(self, strategy: NR7BreakoutStrategy) -> None:
        base = 24000.0
        rows = []
        ts = datetime(2026, 6, 3, 9, 15)
        for i in range(30):
            price = base - i * 5  # falling
            rows.append({"timestamp": ts, "open": price, "high": price + 3, "low": price - 3, "close": price, "volume": 1000})
            ts += timedelta(minutes=5)
        df = pd.DataFrame(rows)

        position = PositionView(direction="SHORT", entry=base, initial_stop=base + 50, stop_loss=base + 5, bars_held=29, take_profit=0)
        action = strategy.manage_position(position, df)
        assert action is not None
        assert action.stop < position.stop_loss  # tightens downward for a short


class TestInterface:
    def test_empty_frame_waits(self, strategy: NR7BreakoutStrategy) -> None:
        assert strategy.generate_signal(pd.DataFrame()).signal == "WAIT"

    def test_manages_exits_flag(self, strategy: NR7BreakoutStrategy) -> None:
        assert strategy.manages_exits is True

    def test_reset_clears_state(self, strategy: NR7BreakoutStrategy) -> None:
        strategy._armed_date = DAY
        strategy.reset()
        assert strategy._armed_date is None
