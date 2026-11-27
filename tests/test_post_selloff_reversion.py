"""Tests for the post-selloff mean reversion strategy.

A calm, strongly-uptrending 260-day series (small oscillating daily returns,
positive drift) establishes a tight return baseline and a 200-DMA well below
the current close; a single extreme selloff day is appended on top. This
mirrors a real "flow-floor bounce" setup: an otherwise healthy uptrend, hit by
one statistically extreme down day that hasn't yet broken the longer trend.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import ExitAction, PositionView, Signal
from strategies.post_selloff_reversion import (
    EXIT_REVERSION,
    EXIT_TIME_STOP,
    PostSelloffReversionStrategy,
    _equity_fraction_multiplier,
)
from strategies.regime_detector import TRENDING
from tests.test_candle_momentum import StubDetector


def _daily_frame(closes: list[float], start: date = date(2020, 1, 1)) -> pd.DataFrame:
    """Build a daily OHLCV frame from a list of closes (open = prior close)."""
    rows = []
    ts = datetime.combine(start, datetime.min.time())
    prev = closes[0]
    for close in closes:
        pad = abs(close - prev) * 0.1 + 0.5
        rows.append(
            {
                "timestamp": ts,
                "open": prev,
                "high": max(prev, close) + pad,
                "low": min(prev, close) - pad,
                "close": close,
                "volume": 100_000,
            }
        )
        prev = close
        ts += timedelta(days=1)
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _uptrend_then_selloff_closes(selloff_return: float = -0.05, n_calm: int = 260) -> list[float]:
    """~260 calm, drifting-up days, then one extreme selloff day."""
    pattern = [0.001, -0.0004, 0.0008, -0.0003, 0.0005, -0.0002]
    returns = [pattern[i % len(pattern)] + 0.0012 for i in range(n_calm)]
    closes = [24_000.0]
    for r in returns:
        closes.append(closes[-1] * (1 + r))
    closes.append(closes[-1] * (1 + selloff_return))
    return closes


def _flat_closes(n: int = 260, level: float = 20_000.0) -> list[float]:
    """A perfectly flat series: zero-variance baseline, degenerate z-score."""
    return [level] * n


@pytest.fixture
def strategy() -> PostSelloffReversionStrategy:
    return PostSelloffReversionStrategy("NIFTY")


class TestConstruction:
    def test_defaults(self, strategy: PostSelloffReversionStrategy) -> None:
        assert strategy.params["z_lookback"] == 100
        assert strategy.params["z_threshold"] == -2.0
        assert strategy.params["sma_period"] == 200
        assert strategy.params["hard_stop_pct"] == 0.03
        assert strategy.params["max_hold_days"] == 4

    def test_min_bars_is_max_sma_z_lookback_plus_one(self, strategy: PostSelloffReversionStrategy) -> None:
        assert strategy.min_bars == 201

    def test_min_bars_follows_larger_lookback(self) -> None:
        strategy = PostSelloffReversionStrategy("NIFTY", params={"z_lookback": 300})
        assert strategy.min_bars == 301

    def test_params_overridable(self) -> None:
        strategy = PostSelloffReversionStrategy("NIFTY", params={"z_threshold": -2.5})
        assert strategy.params["z_threshold"] == -2.5


class TestEntry:
    def test_extreme_selloff_above_200dma_triggers_long(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame(_uptrend_then_selloff_closes())
        signal = strategy.generate_signal(df)
        assert signal.signal == "LONG"
        assert signal.entry == pytest.approx(float(df["close"].iloc[-1]))

    def test_stop_is_hard_stop_pct_below_entry(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame(_uptrend_then_selloff_closes())
        signal = strategy.generate_signal(df)
        assert signal.stop_loss == pytest.approx(signal.entry * 0.97)

    def test_take_profit_is_a_never_binding_placeholder(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame(_uptrend_then_selloff_closes())
        signal = strategy.generate_signal(df)
        # Far enough away that no plausible next-bar high touches it.
        assert signal.take_profit > signal.entry * 2

    def test_below_average_but_unremarkable_day_does_not_trigger(
        self, strategy: PostSelloffReversionStrategy
    ) -> None:
        # This fixture's baseline drift is +0.12%/day with a tiny (~0.06%) std,
        # so with such a strong positive drift even a flat day is already a
        # below-average outlier; +0.05% is below the drift but nowhere near
        # z <= -2 (verified at z ~= -1.67 for this fixture).
        df = _daily_frame(_uptrend_then_selloff_closes(selloff_return=0.0005))
        signal = strategy.generate_signal(df)
        assert signal.signal == "WAIT"

    def test_selloff_below_200dma_is_blocked_by_regime_gate(self, strategy: PostSelloffReversionStrategy) -> None:
        # A crash deep enough to also break the 200-DMA, not just bounce off it.
        df = _daily_frame(_uptrend_then_selloff_closes(selloff_return=-0.35))
        signal = strategy.generate_signal(df)
        assert signal.signal == "WAIT"
        assert "200-DMA" in signal.reason

    def test_zero_variance_baseline_is_a_wait_not_a_crash(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame(_flat_closes())
        signal = strategy.generate_signal(df)
        assert signal.signal == "WAIT"
        assert "variance" in signal.reason.lower()

    def test_not_enough_bars_is_a_wait(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame(_uptrend_then_selloff_closes()[:50])
        signal = strategy.generate_signal(df)
        assert signal.signal == "WAIT"


class TestRegimeTagging:
    """Regime metadata on the entry signal — observability only, per
    Decision - Epoch C Research Design.md's Phase 2 scope."""

    def test_regime_is_recorded_on_the_entry_signal(self) -> None:
        strategy = PostSelloffReversionStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        df = _daily_frame(_uptrend_then_selloff_closes())
        signal = strategy.generate_signal(df)
        assert signal.is_actionable
        assert signal.regime == TRENDING

    def test_regime_stays_unknown_without_enough_history(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame(_uptrend_then_selloff_closes())
        signal = strategy.generate_signal(df.iloc[: strategy.min_bars])
        assert signal.regime in (None, "UNKNOWN")

    def test_regime_does_not_change_the_signal(self) -> None:
        df = _daily_frame(_uptrend_then_selloff_closes())
        stubbed = PostSelloffReversionStrategy("NIFTY", regime_detector=StubDetector(TRENDING)).generate_signal(df)
        default = PostSelloffReversionStrategy("NIFTY").generate_signal(df)
        assert stubbed.signal == default.signal
        assert stubbed.entry == default.entry
        assert stubbed.stop_loss == default.stop_loss
        assert stubbed.take_profit == default.take_profit


class TestNoLookahead:
    """Proves the z-score baseline excludes today's own return."""

    def test_mutating_todays_return_does_not_move_todays_baseline(
        self, strategy: PostSelloffReversionStrategy
    ) -> None:
        closes = _uptrend_then_selloff_closes()
        df = _daily_frame(closes)
        baseline_before = strategy._indicators(df)[["baseline_mean", "baseline_std"]].iloc[-1].copy()

        # Change ONLY today's own close (and hence today's own return) --
        # nothing before it.
        mutated = closes.copy()
        mutated[-1] = mutated[-2] * 0.50  # a wildly different "today"
        df_mutated = _daily_frame(mutated)
        baseline_after = strategy._indicators(df_mutated)[["baseline_mean", "baseline_std"]].iloc[-1]

        assert baseline_after["baseline_mean"] == pytest.approx(baseline_before["baseline_mean"])
        assert baseline_after["baseline_std"] == pytest.approx(baseline_before["baseline_std"])

    def test_baseline_window_is_shifted(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame(_uptrend_then_selloff_closes())
        data = strategy._indicators(df)
        naive_mean = data["daily_return"].rolling(100).mean()
        # The (correct) shifted baseline must differ from the naive (wrong,
        # lookahead) rolling mean that would include today's own return.
        assert not np.isclose(data["baseline_mean"].iloc[-1], naive_mean.iloc[-1])


class TestEquityFractionMultiplier:
    def test_default_strategy_a_multiplier_is_point_nine(self) -> None:
        # 0.30 tranche * 0.03 stop * (100 / 1.0 risk_pct) = 0.9
        assert _equity_fraction_multiplier(0.30, 0.03) == pytest.approx(0.9)

    def test_signal_metadata_carries_the_multiplier(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame(_uptrend_then_selloff_closes())
        signal = strategy.generate_signal(df)
        assert signal.metadata["size_multiplier"] == pytest.approx(0.9)


class TestManagePosition:
    def _view(self, entry: float, bars_held: int) -> PositionView:
        return PositionView(
            direction="LONG", entry=entry, initial_stop=entry * 0.97,
            stop_loss=entry * 0.97, take_profit=entry * 10, bars_held=bars_held,
        )

    def test_reversion_exit_when_close_recovers_to_entry(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame([100.0, 95.0, 100.5])
        action = strategy.manage_position(self._view(entry=100.0, bars_held=1), df)
        assert action is not None
        assert action.kind == "EXIT"
        assert action.reason == EXIT_REVERSION

    def test_time_stop_at_max_hold_days(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame([100.0, 95.0, 96.0])  # still below entry
        action = strategy.manage_position(self._view(entry=100.0, bars_held=4), df)
        assert action is not None
        assert action.reason == EXIT_TIME_STOP

    def test_reversion_takes_precedence_over_time_stop_same_bar(
        self, strategy: PostSelloffReversionStrategy
    ) -> None:
        # Both conditions true on the same bar: reversion must win (checked first).
        df = _daily_frame([100.0, 95.0, 101.0])
        action = strategy.manage_position(self._view(entry=100.0, bars_held=4), df)
        assert action is not None
        assert action.reason == EXIT_REVERSION

    def test_holds_when_neither_condition_met(self, strategy: PostSelloffReversionStrategy) -> None:
        df = _daily_frame([100.0, 95.0, 96.0])
        action = strategy.manage_position(self._view(entry=100.0, bars_held=1), df)
        assert action is None


class TestInterface:
    def test_is_not_intraday(self, strategy: PostSelloffReversionStrategy) -> None:
        assert strategy.intraday is False

    def test_manages_own_exits(self, strategy: PostSelloffReversionStrategy) -> None:
        assert strategy.manages_exits is True

    def test_wait_signal_is_not_actionable(self, strategy: PostSelloffReversionStrategy) -> None:
        assert not Signal.wait("nothing").is_actionable
