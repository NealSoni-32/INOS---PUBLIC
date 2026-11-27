"""Tests for the turn-of-month seasonality strategy.

Built on ``pandas.bdate_range`` (Mon-Fri business days) so the synthetic
calendar has real weekends in exactly the same places a live NSE calendar
would (holidays aside) -- the strategy's own weekend-only month-end detection
should therefore land on the correct dates without any special-casing in the
fixture.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import PositionView
from strategies.regime_detector import TRENDING
from strategies.turn_of_month import (
    EXIT_TD3,
    TurnOfMonthStrategy,
    _is_last_trading_day_of_month,
    _trading_day_of_month,
)
from tests.test_candle_momentum import StubDetector


def _bdate_frame(
    start: str, periods: int, drift: float = 0.0005, start_price: float = 20_000.0
) -> pd.DataFrame:
    """A steadily rising daily OHLCV frame over business days only."""
    dates = pd.bdate_range(start=start, periods=periods)
    closes = [start_price]
    for _ in range(1, periods):
        closes.append(closes[-1] * (1 + drift))
    rows = []
    prev = closes[0]
    for ts, close in zip(dates, closes):
        pad = abs(close - prev) * 0.1 + 0.5
        rows.append(
            {
                "timestamp": ts, "open": prev,
                "high": max(prev, close) + pad, "low": min(prev, close) - pad,
                "close": close, "volume": 100_000,
            }
        )
        prev = close
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@pytest.fixture
def strategy() -> TurnOfMonthStrategy:
    return TurnOfMonthStrategy("NIFTY")


class TestConstruction:
    def test_defaults(self, strategy: TurnOfMonthStrategy) -> None:
        assert strategy.params["sma_period"] == 200
        assert strategy.params["use_regime_gate"] is True
        assert strategy.params["catastrophe_stop_pct"] == 0.20

    def test_min_bars(self, strategy: TurnOfMonthStrategy) -> None:
        assert strategy.min_bars == 205


class TestMonthEndCalendarLogic:
    def test_friday_before_weekend_month_end_is_month_end(self) -> None:
        # Jan 2021: 31st is a Sunday, so Fri the 29th is the last trading day.
        assert _is_last_trading_day_of_month(pd.Timestamp(2021, 1, 29)) is True

    def test_saturday_itself_would_also_read_as_month_end(self) -> None:
        # Never actually seen in real bar data (no weekend bars exist), but
        # the calendar arithmetic is still internally consistent.
        assert _is_last_trading_day_of_month(pd.Timestamp(2021, 1, 30)) is True

    def test_mid_month_weekday_is_not_month_end(self) -> None:
        assert _is_last_trading_day_of_month(pd.Timestamp(2021, 1, 15)) is False

    def test_last_calendar_day_on_a_weekday_is_month_end(self) -> None:
        # April 2021 has 30 days; the 30th (Friday) is a weekday, so it must
        # be flagged as month-end regardless of the weekend-only shortcut.
        assert pd.Timestamp(2021, 4, 30).day_name() == "Friday"
        assert _is_last_trading_day_of_month(pd.Timestamp(2021, 4, 30)) is True

    def test_trading_day_of_month_counts_forward_from_visible_data(self) -> None:
        df = _bdate_frame("2021-02-01", periods=5)  # Mon 1 .. Fri 5 Feb 2021
        assert _trading_day_of_month(df.iloc[:1]) == 1
        assert _trading_day_of_month(df.iloc[:2]) == 2
        assert _trading_day_of_month(df.iloc[:3]) == 3
        assert _trading_day_of_month(df.iloc[:5]) == 5


class TestEntry:
    def test_enters_long_on_last_trading_day_of_month(self, strategy: TurnOfMonthStrategy) -> None:
        # ~11 months of business days: enough to warm the 200-DMA and land on
        # at least one real month boundary.
        df = _bdate_frame("2020-01-01", periods=230)
        signal = None
        for i in range(strategy.min_bars, len(df)):
            candidate = strategy.generate_signal(df.iloc[: i + 1])
            if candidate.is_actionable:
                signal = candidate
                entry_ts = pd.Timestamp(df["timestamp"].iloc[i])
                break
        assert signal is not None
        assert signal.signal == "LONG"
        assert _is_last_trading_day_of_month(entry_ts)

    def test_non_month_end_day_waits(self, strategy: TurnOfMonthStrategy) -> None:
        df = _bdate_frame("2020-01-01", periods=210)
        # Pick a bar in the dead middle of a month.
        mid_month = df[pd.to_datetime(df["timestamp"]).dt.day.between(10, 15)]
        idx = df.index.get_loc(mid_month.index[-1])
        if idx < strategy.min_bars:
            pytest.skip("fixture didn't land a mid-month bar past warm-up")
        signal = strategy.generate_signal(df.iloc[: idx + 1])
        assert signal.signal == "WAIT"

    def test_regime_gate_blocks_entry_below_200dma(self) -> None:
        strategy = TurnOfMonthStrategy("NIFTY", params={"use_regime_gate": True})
        # A steady downtrend keeps close persistently below its 200-DMA.
        df = _bdate_frame("2020-01-01", periods=230, drift=-0.0006)
        blocked_at_month_end = False
        for i in range(strategy.min_bars, len(df)):
            ts = pd.Timestamp(df["timestamp"].iloc[i])
            if _is_last_trading_day_of_month(ts):
                signal = strategy.generate_signal(df.iloc[: i + 1])
                if signal.signal == "WAIT" and "200-DMA" in signal.reason:
                    blocked_at_month_end = True
        assert blocked_at_month_end

    def test_regime_gate_off_allows_entry_below_200dma(self) -> None:
        strategy = TurnOfMonthStrategy("NIFTY", params={"use_regime_gate": False})
        df = _bdate_frame("2020-01-01", periods=230, drift=-0.0006)
        took_a_trade = False
        for i in range(strategy.min_bars, len(df)):
            ts = pd.Timestamp(df["timestamp"].iloc[i])
            if _is_last_trading_day_of_month(ts):
                signal = strategy.generate_signal(df.iloc[: i + 1])
                if signal.is_actionable:
                    took_a_trade = True
                    break
        assert took_a_trade

    def test_catastrophe_stop_is_wide_by_default(self, strategy: TurnOfMonthStrategy) -> None:
        df = _bdate_frame("2020-01-01", periods=230)
        for i in range(strategy.min_bars, len(df)):
            signal = strategy.generate_signal(df.iloc[: i + 1])
            if signal.is_actionable:
                assert signal.stop_loss == pytest.approx(signal.entry * 0.80)
                return
        pytest.fail("no trade found in fixture")

    def test_sweep_variant_uses_4pct_stop(self) -> None:
        strategy = TurnOfMonthStrategy("NIFTY", params={"catastrophe_stop_pct": 0.04})
        df = _bdate_frame("2020-01-01", periods=230)
        for i in range(strategy.min_bars, len(df)):
            signal = strategy.generate_signal(df.iloc[: i + 1])
            if signal.is_actionable:
                assert signal.stop_loss == pytest.approx(signal.entry * 0.96)
                return
        pytest.fail("no trade found in fixture")


class TestRegimeTagging:
    """Regime metadata on the entry signal — observability only, per
    Decision - Epoch C Research Design.md's Phase 2 scope."""

    def _first_signal(self, strategy: TurnOfMonthStrategy, df: pd.DataFrame):
        for i in range(strategy.min_bars, len(df)):
            candidate = strategy.generate_signal(df.iloc[: i + 1])
            if candidate.is_actionable:
                return candidate
        return None

    def test_regime_is_recorded_on_the_entry_signal(self) -> None:
        strategy = TurnOfMonthStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        df = _bdate_frame("2020-01-01", periods=230)
        signal = self._first_signal(strategy, df)
        assert signal is not None
        assert signal.regime == TRENDING

    def test_regime_stays_unknown_without_enough_history(self, strategy: TurnOfMonthStrategy) -> None:
        df = _bdate_frame("2020-01-01", periods=230)
        signal = strategy.generate_signal(df.iloc[: strategy.min_bars])
        assert signal.regime in (None, "UNKNOWN")

    def test_regime_does_not_change_the_signal(self) -> None:
        df = _bdate_frame("2020-01-01", periods=230)
        stubbed = self._first_signal(TurnOfMonthStrategy("NIFTY", regime_detector=StubDetector(TRENDING)), df)
        default = self._first_signal(TurnOfMonthStrategy("NIFTY"), df)
        assert stubbed is not None and default is not None
        assert stubbed.signal == default.signal
        assert stubbed.entry == default.entry
        assert stubbed.stop_loss == default.stop_loss
        assert stubbed.take_profit == default.take_profit


class TestSizeMultiplier:
    """The 60% equity target is not reachable under this project's daily-loss
    risk gate (see the module docstring) -- confirms the plain 1.0 multiplier
    every other strategy uses, rather than a value that would silently starve
    every signal via RiskManager's ``fits_daily_budget`` check."""

    def test_default_multiplier_is_plain_one(self, strategy: TurnOfMonthStrategy) -> None:
        df = _bdate_frame("2020-01-01", periods=230)
        for i in range(strategy.min_bars, len(df)):
            signal = strategy.generate_signal(df.iloc[: i + 1])
            if signal.is_actionable:
                assert signal.metadata["size_multiplier"] == pytest.approx(1.0)
                return
        pytest.fail("no trade found in fixture")

    def test_sweep_variant_multiplier_is_also_plain_one(self) -> None:
        strategy = TurnOfMonthStrategy("NIFTY", params={"catastrophe_stop_pct": 0.04})
        df = _bdate_frame("2020-01-01", periods=230)
        for i in range(strategy.min_bars, len(df)):
            signal = strategy.generate_signal(df.iloc[: i + 1])
            if signal.is_actionable:
                assert signal.metadata["size_multiplier"] == pytest.approx(1.0)
                return
        pytest.fail("no trade found in fixture")

    def test_multiplier_never_breaches_the_daily_loss_gate(self, strategy: TurnOfMonthStrategy) -> None:
        """A regression guard for the exact bug this fix addresses: a signal
        whose risk_amount (stop_distance * quantity, post-multiplier) exceeds
        MAX_DAILY_LOSS_PCT of capital gets silently rejected -- zero trades,
        no exception -- so this is worth a direct assertion, not just an
        end-to-end trade count."""
        from execution.risk_manager import RiskManager

        # ETF-realistic price level (~NIFTY/100, matching the real backtest
        # driver's rescale) -- at the raw index level (~20,000) even a
        # multiplier of 1.0 floors to 0 whole units before the daily-loss gate
        # is even reached, which would falsely "pass" this regression guard
        # for the wrong reason.
        df = _bdate_frame("2020-01-01", periods=230, start_price=200.0)
        for i in range(strategy.min_bars, len(df)):
            signal = strategy.generate_signal(df.iloc[: i + 1])
            if signal.is_actionable:
                decision = RiskManager(capital=100_000.0).evaluate(signal, "NIFTY", [])
                assert decision.approved
                return
        pytest.fail("no trade found in fixture")


class TestManagePosition:
    def _view(self, entry: float) -> PositionView:
        return PositionView(
            direction="LONG", entry=entry, initial_stop=entry * 0.80,
            stop_loss=entry * 0.80, take_profit=entry * 10, bars_held=0,
        )

    def test_holds_before_td3(self) -> None:
        strategy = TurnOfMonthStrategy("NIFTY")
        df = _bdate_frame("2021-02-01", periods=2)  # Mon 1, Tue 2 Feb = TD1, TD2
        action = strategy.manage_position(self._view(entry=100.0), df)
        assert action is None

    def test_exits_on_td3(self) -> None:
        strategy = TurnOfMonthStrategy("NIFTY")
        df = _bdate_frame("2021-02-01", periods=3)  # Mon 1, Tue 2, Wed 3 = TD3
        action = strategy.manage_position(self._view(entry=100.0), df)
        assert action is not None
        assert action.kind == "EXIT"
        assert action.reason == EXIT_TD3


class TestInterface:
    def test_is_not_intraday(self, strategy: TurnOfMonthStrategy) -> None:
        assert strategy.intraday is False

    def test_manages_own_exits(self, strategy: TurnOfMonthStrategy) -> None:
        assert strategy.manages_exits is True
