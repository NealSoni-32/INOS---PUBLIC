"""Tests for the EMA crossover swing strategy.

Daily bars are synthesised as trending price paths so the EMAs actually cross:
a decline into a rally makes a golden cross, a rally into a decline makes a death
cross. Filters (ADX/RSI/doji) are exercised by tightening their parameters on a
known-good setup, which is more reliable than hand-tuning a series to a precise
indicator value. The exit logic is tested through :meth:`manage_position` with
constructed position snapshots.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import ExitAction, PositionView, Signal
from strategies.regime_detector import TRENDING
from strategies.swing_ema_crossover import (
    EXIT_MAX_HOLD,
    EXIT_REVERSAL,
    SwingEmaCrossoverStrategy,
    ema,
    wilder_rsi,
)
from tests.test_candle_momentum import StubDetector


def make_daily(closes: list[float], start: date = date(2020, 1, 1)) -> pd.DataFrame:
    """Build a daily OHLCV frame from a list of closes.

    Each bar opens at the prior close and has a clear body (so it is never a
    doji), with modest wicks.
    """
    rows = []
    ts = datetime.combine(start, datetime.min.time())
    prev = closes[0]
    for close in closes:
        body = abs(close - prev)
        pad = body * 0.15 + 0.5
        rows.append(
            {
                "timestamp": ts,
                "open": prev,
                "high": max(prev, close) + pad,
                "low": min(prev, close) - pad,
                "close": close,
                "volume": 1000,
            }
        )
        prev = close
        ts += timedelta(days=1)
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def golden_cross_closes() -> list[float]:
    """A decline into a rally — produces a golden cross in the rally."""
    closes = [25_000 - 12 * i for i in range(45)]
    base = closes[-1]
    return closes + [base + 22 * i for i in range(1, 31)]


def death_cross_closes() -> list[float]:
    """A rally into a decline — produces a death cross in the decline."""
    closes = [24_000 + 12 * i for i in range(45)]
    base = closes[-1]
    return closes + [base - 22 * i for i in range(1, 31)]


def first_signal(strategy: SwingEmaCrossoverStrategy, df: pd.DataFrame) -> Signal:
    """Walk the frame and return the first actionable signal (or last WAIT)."""
    last = Signal.wait("no bars")
    for i in range(strategy.min_bars, len(df)):
        last = strategy.generate_signal(df.iloc[: i + 1])
        if last.is_actionable:
            return last
    return last


def count_signals(strategy: SwingEmaCrossoverStrategy, df: pd.DataFrame) -> int:
    """Count actionable signals across the frame (positions are never held here)."""
    return sum(
        strategy.generate_signal(df.iloc[: i + 1]).is_actionable
        for i in range(strategy.min_bars, len(df))
    )


@pytest.fixture
def strategy() -> SwingEmaCrossoverStrategy:
    """A default NIFTY swing strategy."""
    return SwingEmaCrossoverStrategy("NIFTY")


class TestConstruction:
    """Setup, flags, and parameters."""

    def test_is_a_swing_strategy(self, strategy: SwingEmaCrossoverStrategy) -> None:
        assert strategy.intraday is False
        assert strategy.manages_exits is True

    def test_defaults(self, strategy: SwingEmaCrossoverStrategy) -> None:
        assert strategy.params["fast_ema"] == 9
        assert strategy.params["slow_ema"] == 21
        assert strategy.params["adx_threshold"] == 20.0
        assert strategy.params["confirm_window"] == 5
        assert strategy.params["max_hold_bars"] == 10

    def test_name(self, strategy: SwingEmaCrossoverStrategy) -> None:
        assert strategy.name == "SwingEMA[NIFTY]"

    def test_min_bars_covers_warmup(self, strategy: SwingEmaCrossoverStrategy) -> None:
        assert strategy.min_bars >= 21 + 14


class TestIndicators:
    """The indicator helpers."""

    def test_ema_tracks_a_rising_series(self) -> None:
        series = pd.Series(range(1, 51), dtype=float)
        result = ema(series, 9)
        assert result.iloc[-1] < series.iloc[-1]  # EMA lags a rising series
        assert result.iloc[-1] > result.iloc[-10]  # but rises with it

    def test_rsi_bounds(self) -> None:
        rising = pd.Series([100 + i for i in range(40)], dtype=float)
        falling = pd.Series([100 - i for i in range(40)], dtype=float)
        assert wilder_rsi(rising).iloc[-1] > 90  # relentless up -> high RSI
        assert wilder_rsi(falling).iloc[-1] < 10  # relentless down -> low RSI

    def test_doji_detection(self) -> None:
        doji = pd.Series({"open": 100, "high": 110, "low": 90, "close": 100.5})
        strong = pd.Series({"open": 100, "high": 110, "low": 99, "close": 109})
        assert SwingEmaCrossoverStrategy._is_doji(doji, 0.20)
        assert not SwingEmaCrossoverStrategy._is_doji(strong, 0.20)


class TestRecentCross:
    """The cross-finding helper."""

    def test_finds_a_golden_cross(self, strategy: SwingEmaCrossoverStrategy) -> None:
        data = strategy._indicators(make_daily(golden_cross_closes()))
        result = strategy._recent_cross(data, window=60)
        assert result is not None
        bars_since, direction, _ = result
        assert direction == "LONG"

    def test_finds_a_death_cross(self, strategy: SwingEmaCrossoverStrategy) -> None:
        data = strategy._indicators(make_daily(death_cross_closes()))
        _, direction, _ = strategy._recent_cross(data, window=60)
        assert direction == "SHORT"

    def test_respects_the_window(self, strategy: SwingEmaCrossoverStrategy) -> None:
        # The cross is early in the rally; a tiny window at the end won't see it.
        data = strategy._indicators(make_daily(golden_cross_closes()))
        assert strategy._recent_cross(data, window=1) is None

    def test_no_cross_in_a_flat_series(self, strategy: SwingEmaCrossoverStrategy) -> None:
        data = strategy._indicators(make_daily([24_000.0] * 60))
        assert strategy._recent_cross(data, window=10) is None


class TestEntry:
    """Golden/death cross entries with ATR-based risk."""

    def test_golden_cross_goes_long(self, strategy: SwingEmaCrossoverStrategy) -> None:
        signal = first_signal(strategy, make_daily(golden_cross_closes()))
        assert signal.signal == "LONG"
        assert signal.stop_loss < signal.entry < signal.take_profit
        # target 2*ATR, stop 1.5*ATR -> RR 1.333.
        assert signal.reward_risk_ratio == pytest.approx(2 / 1.5, rel=1e-3)

    def test_death_cross_goes_short(self, strategy: SwingEmaCrossoverStrategy) -> None:
        signal = first_signal(strategy, make_daily(death_cross_closes()))
        assert signal.signal == "SHORT"
        assert signal.take_profit < signal.entry < signal.stop_loss

    def test_entry_is_next_bar_open(self, strategy: SwingEmaCrossoverStrategy) -> None:
        df = make_daily(golden_cross_closes())
        for i in range(strategy.min_bars, len(df)):
            signal = strategy.generate_signal(df.iloc[: i + 1])
            if signal.is_actionable:
                assert signal.entry == pytest.approx(float(df.iloc[i]["open"]))
                break

    def test_flat_series_never_trades(self, strategy: SwingEmaCrossoverStrategy) -> None:
        assert first_signal(strategy, make_daily([24_000.0] * 75)).signal == "WAIT"

    def test_stop_and_target_scale_with_atr(self) -> None:
        # Bigger ATR multipliers widen both.
        df = make_daily(golden_cross_closes())
        tight = first_signal(SwingEmaCrossoverStrategy("NIFTY", {"atr_stop_mult": 1.0}), df)
        wide = first_signal(SwingEmaCrossoverStrategy("NIFTY", {"atr_stop_mult": 3.0}), df)
        assert wide.risk_per_unit > tight.risk_per_unit


class TestFilters:
    """ADX, RSI, and doji filters, exercised via their parameters."""

    def test_adx_threshold_blocks_entry(self) -> None:
        # An impossibly high ADX requirement rejects every crossover.
        df = make_daily(golden_cross_closes())
        strategy = SwingEmaCrossoverStrategy("NIFTY", {"adx_threshold": 100.0})
        signal = first_signal(strategy, df)
        assert signal.signal == "WAIT"

    def test_low_adx_threshold_allows_entry(self) -> None:
        df = make_daily(golden_cross_closes())
        assert first_signal(SwingEmaCrossoverStrategy("NIFTY", {"adx_threshold": 0.0}), df).signal == "LONG"

    def test_rsi_filter_blocks_entry(self) -> None:
        # Require RSI in an unreachable band.
        df = make_daily(golden_cross_closes())
        strategy = SwingEmaCrossoverStrategy("NIFTY", {"rsi_low": 99.0, "rsi_high": 100.0})
        assert first_signal(strategy, df).signal == "WAIT"

    def test_doji_filter_blocks_entry(self) -> None:
        # Requiring a near-full body rejects ordinary candles as "dojis".
        df = make_daily(golden_cross_closes())
        strategy = SwingEmaCrossoverStrategy("NIFTY", {"doji_body_ratio": 0.999})
        assert first_signal(strategy, df).signal == "WAIT"


class TestOneTradePerCross:
    """A cross arms at most one entry."""

    def test_single_signal_per_cross(self, strategy: SwingEmaCrossoverStrategy) -> None:
        # The golden path has exactly one golden cross.
        assert count_signals(strategy, make_daily(golden_cross_closes())) == 1

    def test_reset_clears_state(self, strategy: SwingEmaCrossoverStrategy) -> None:
        strategy._last_traded_cross = "something"
        strategy.reset()
        assert strategy._last_traded_cross is None


class TestRegimeTagging:
    """Regime metadata on the entry signal — observability only, per
    Decision - Epoch C Research Design.md's Phase 2 scope: the detector's
    output must never change which trade fires."""

    def test_regime_is_recorded_on_the_entry_signal(self) -> None:
        strategy = SwingEmaCrossoverStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        signal = first_signal(strategy, make_daily(golden_cross_closes()))
        assert signal.is_actionable
        assert signal.regime == TRENDING

    def test_regime_stays_unknown_without_enough_history(self, strategy: SwingEmaCrossoverStrategy) -> None:
        # A real (non-stubbed) detector on a too-short frame reports UNKNOWN,
        # not a fabricated regime.
        df = make_daily(golden_cross_closes())
        short_df = df.iloc[: strategy.min_bars]
        signal = strategy.generate_signal(short_df)
        assert signal.regime in (None, "UNKNOWN")

    def test_regime_does_not_change_the_signal(self) -> None:
        """Injecting a different regime must not alter the entry itself."""
        df = make_daily(golden_cross_closes())
        stubbed = first_signal(SwingEmaCrossoverStrategy("NIFTY", regime_detector=StubDetector(TRENDING)), df)
        default = first_signal(SwingEmaCrossoverStrategy("NIFTY"), df)
        assert stubbed.signal == default.signal
        assert stubbed.entry == default.entry
        assert stubbed.stop_loss == default.stop_loss
        assert stubbed.take_profit == default.take_profit


class TestManagePosition:
    """Custom exits: reversal, max-hold, and the 21-EMA trail."""

    def _uptrend(self) -> pd.DataFrame:
        return make_daily([24_000 + 15 * i for i in range(40)])

    def _downtrend(self) -> pd.DataFrame:
        return make_daily([25_000 - 15 * i for i in range(40)])

    def _view(self, direction: str, entry: float, initial_stop: float, stop_loss: float, bars_held: int) -> PositionView:
        return PositionView(
            direction=direction, entry=entry, initial_stop=initial_stop,
            stop_loss=stop_loss, take_profit=entry + 100, bars_held=bars_held,
        )

    def test_long_reversal_exit(self, strategy: SwingEmaCrossoverStrategy) -> None:
        # A downtrend has fast < slow -> reversal for a LONG.
        df = self._downtrend()
        view = self._view("LONG", entry=24_000, initial_stop=23_900, stop_loss=23_900, bars_held=3)
        action = strategy.manage_position(view, df)
        assert action is not None and action.kind == "EXIT"
        assert action.reason == EXIT_REVERSAL

    def test_short_reversal_exit(self, strategy: SwingEmaCrossoverStrategy) -> None:
        df = self._uptrend()  # fast > slow -> reversal for a SHORT
        view = self._view("SHORT", entry=24_000, initial_stop=24_100, stop_loss=24_100, bars_held=3)
        action = strategy.manage_position(view, df)
        assert action.kind == "EXIT" and action.reason == EXIT_REVERSAL

    def test_max_hold_exit(self, strategy: SwingEmaCrossoverStrategy) -> None:
        # Uptrend keeps a LONG onside (no reversal); max hold forces the exit.
        df = self._uptrend()
        view = self._view("LONG", entry=24_000, initial_stop=23_900, stop_loss=23_900, bars_held=10)
        action = strategy.manage_position(view, df)
        assert action.kind == "EXIT" and action.reason == EXIT_MAX_HOLD

    def test_trails_to_the_21_ema_past_one_r(self, strategy: SwingEmaCrossoverStrategy) -> None:
        df = self._uptrend()
        data = strategy._indicators(df)
        close = float(data.iloc[-1]["close"])
        slow = float(data.iloc[-1]["ema_slow"])
        # +2R (gain 20 on risk 10), and a current stop below the 21-EMA.
        view = self._view("LONG", entry=close - 20, initial_stop=close - 30, stop_loss=slow - 100, bars_held=3)
        action = strategy.manage_position(view, df)
        assert action is not None and action.kind == "SET_STOP"
        assert action.stop == pytest.approx(slow)

    def test_no_action_when_onside_and_below_one_r(self, strategy: SwingEmaCrossoverStrategy) -> None:
        df = self._uptrend()
        close = float(strategy._indicators(df).iloc[-1]["close"])
        # Only +0.5R, stop already above the EMA -> nothing to do.
        view = self._view("LONG", entry=close - 5, initial_stop=close - 15, stop_loss=close + 1_000, bars_held=2)
        assert strategy.manage_position(view, df) is None


class TestInterface:
    """BaseStrategy contract."""

    def test_empty_frame_waits(self, strategy: SwingEmaCrossoverStrategy) -> None:
        assert strategy.generate_signal(pd.DataFrame()).signal == "WAIT"

    def test_missing_columns_wait(self, strategy: SwingEmaCrossoverStrategy) -> None:
        df = make_daily(golden_cross_closes()).drop(columns=["volume"])
        assert strategy.generate_signal(df).signal == "WAIT"

    def test_too_few_bars_waits(self, strategy: SwingEmaCrossoverStrategy) -> None:
        assert strategy.generate_signal(make_daily([24_000.0] * 10)).signal == "WAIT"

    def test_signal_dict_has_spec_keys(self, strategy: SwingEmaCrossoverStrategy) -> None:
        payload = first_signal(strategy, make_daily(golden_cross_closes())).as_dict()
        assert {"signal", "entry", "stop_loss", "take_profit", "confidence", "reason"} <= set(payload)
