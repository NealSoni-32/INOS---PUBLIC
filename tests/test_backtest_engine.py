"""Tests for BacktestEngine's precompute() hook (Decision - Epoch C
Performance Optimization).

BaseStrategy.precompute() is a no-op default: a strategy that doesn't
override it must be completely unaffected. A strategy that does override it
(swing_ema, post_selloff_reversion) must produce IDENTICAL trades to the
unoptimized path - proven here by running the same data through the real
engine twice, once with the cache active and once with it forced off.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from datetime import time as dt_time

import numpy as np
import pandas as pd
import pytest

from backtesting.backtest_engine import BacktestEngine
from strategies.base_strategy import BaseStrategy, Signal
from strategies.candle_momentum import CandleMomentumStrategy
from strategies.expiry_day_orb import ExpiryDayOrbStrategy
from strategies.opening_range_breakout import OpeningRangeBreakoutStrategy
from strategies.post_selloff_reversion import PostSelloffReversionStrategy
from strategies.swing_ema_crossover import SwingEmaCrossoverStrategy
from strategies.turn_of_month import TurnOfMonthStrategy
from tests.test_expiry_day_orb import _daily_frame as _expiry_daily_frame
from tests.test_expiry_day_orb import _flat_day as _expiry_flat_day
from tests.test_expiry_day_orb import _intraday as _expiry_intraday
from tests.test_opening_range_breakout import build_day as _orb_day
from tests.test_opening_range_breakout import frame as _orb_frame
from tests.test_opening_range_breakout import prior_day as _orb_prior_day
from tests.test_turn_of_month import _bdate_frame


class _NoOpPrecomputeStrategy(BaseStrategy):
    """Minimal strategy relying entirely on BaseStrategy's default precompute()."""

    min_bars = 5
    intraday = False

    def __init__(self) -> None:
        super().__init__(name="NoOpTest")

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        return Signal.wait("never trades")


def _daily_frame(closes: list[float], start: date = date(2020, 1, 1)) -> pd.DataFrame:
    rows = []
    ts = datetime.combine(start, datetime.min.time())
    prev = closes[0]
    for close in closes:
        pad = abs(close - prev) * 0.1 + 0.5
        rows.append({
            "timestamp": ts, "open": prev, "high": max(prev, close) + pad,
            "low": min(prev, close) - pad, "close": close, "volume": 1000,
        })
        prev = close
        ts += timedelta(days=1)
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _trending_then_reverting_closes(n: int = 300) -> list[float]:
    rng = np.random.default_rng(7)
    closes = [24_000.0]
    for i in range(1, n):
        drift = 8.0 if (i // 20) % 2 == 0 else -8.0  # alternating swings -> crosses
        closes.append(closes[-1] + drift + rng.normal(0, 3))
    return closes


class TestPrecomputeDefaultIsNoOp:
    """BaseStrategy's default precompute() must not change anything."""

    def test_base_strategy_precompute_returns_none(self) -> None:
        strategy = _NoOpPrecomputeStrategy()
        assert strategy.precompute(pd.DataFrame()) is None

    def test_engine_calls_precompute_without_error_for_a_strategy_that_does_not_override_it(self) -> None:
        strategy = _NoOpPrecomputeStrategy()
        df = _daily_frame([100.0 + i for i in range(20)])
        engine = BacktestEngine(strategy, capital=100_000)
        result = engine.run(df, "NIFTY", "1d")  # must not raise
        assert result.trades == []


class TestSwingEmaPrecomputeEquivalence:
    """The cached path must produce byte-identical trades to the uncached path."""

    def _run(self, df: pd.DataFrame, disable_cache: bool) -> list:
        strategy = SwingEmaCrossoverStrategy("NIFTY")
        if disable_cache:
            strategy.precompute = lambda full_df: None  # force the original, uncached path
        engine = BacktestEngine(strategy, capital=100_000)
        return engine.run(df, "NIFTY", "1d").trades_dataframe()

    def test_trades_identical_with_and_without_cache(self) -> None:
        df = _daily_frame(_trending_then_reverting_closes())
        cached = self._run(df, disable_cache=False)
        uncached = self._run(df, disable_cache=True)
        pd.testing.assert_frame_equal(cached, uncached)

    def test_trades_identical_on_a_walk_forward_out_of_sample_window(self) -> None:
        """trade_from exercises the same code path walk_forward.py's evaluator uses."""
        df = _daily_frame(_trending_then_reverting_closes())
        trade_from = df["timestamp"].iloc[150]

        def run(disable_cache: bool):
            strategy = SwingEmaCrossoverStrategy("NIFTY")
            if disable_cache:
                strategy.precompute = lambda full_df: None
            engine = BacktestEngine(strategy, capital=100_000)
            return engine.run(df, "NIFTY", "1d", trade_from=trade_from).trades_dataframe()

        pd.testing.assert_frame_equal(run(False), run(True))

    def test_trades_identical_across_perturbed_parameters(self) -> None:
        """Mirrors parameter_sensitivity.py's OAT grid: different params, same equivalence."""
        df = _daily_frame(_trending_then_reverting_closes())
        for params in (
            {"rsi_low": 24.0}, {"adx_threshold": 16.0}, {"fast_ema": 7}, {"slow_ema": 25},
        ):
            def run(disable_cache: bool, params=params):
                strategy = SwingEmaCrossoverStrategy("NIFTY", params=params)
                if disable_cache:
                    strategy.precompute = lambda full_df: None
                engine = BacktestEngine(strategy, capital=100_000)
                return engine.run(df, "NIFTY", "1d").trades_dataframe()
            pd.testing.assert_frame_equal(run(False), run(True))

    def test_indicators_cache_falls_back_correctly_below_min_bars(self) -> None:
        """Insufficient warmup must behave identically (raise the same way)."""
        strategy = SwingEmaCrossoverStrategy("NIFTY")
        df = _daily_frame([100.0 + i for i in range(20)])  # far short of min_bars
        engine = BacktestEngine(strategy, capital=100_000)
        with pytest.raises(ValueError):
            engine.run(df, "NIFTY", "1d")

    def test_cache_self_defends_against_a_mismatched_frame(self) -> None:
        """If _indicators() is ever called with data that isn't a prefix of what
        was precomputed, it must fall back to full recomputation, not return
        wrong cached rows silently."""
        strategy = SwingEmaCrossoverStrategy("NIFTY")
        df_a = _daily_frame(_trending_then_reverting_closes(200))
        df_b = _daily_frame([200.0 + i * 3 for i in range(200)])  # different series, same length

        strategy.precompute(df_a)
        direct = strategy._indicators(df_b)  # should NOT return df_a's cached indicators

        fresh_strategy = SwingEmaCrossoverStrategy("NIFTY")
        expected = fresh_strategy._indicators(df_b)
        pd.testing.assert_frame_equal(direct, expected)

    def test_first_valid_indicator_bar_matches(self) -> None:
        """The exact bar where indicators first stop being NaN must match too,
        not just later, well-warmed-up bars."""
        strategy_cached = SwingEmaCrossoverStrategy("NIFTY")
        strategy_fresh = SwingEmaCrossoverStrategy("NIFTY")
        df = _daily_frame(_trending_then_reverting_closes(120))
        strategy_cached.precompute(df)

        slow_ema_period = int(strategy_cached.params["slow_ema"])
        for cut in (slow_ema_period, slow_ema_period + 1, slow_ema_period + 5, len(df)):
            cached_row = strategy_cached._indicators(df.iloc[:cut]).iloc[-1]
            fresh_row = strategy_fresh._indicators(df.iloc[:cut]).iloc[-1]
            pd.testing.assert_series_equal(cached_row, fresh_row, check_names=False)


class TestPrecomputeActuallyReducesWork:
    """Proves the optimization does something, not just that it's harmless.
    RED before implementation: swing_ema doesn't yet override precompute(),
    so the real ema()/wilder_adx() functions get called once per bar either
    way and this assertion fails. GREEN once precompute() computes them once
    over the full range and per-bar _indicators() calls become cache hits
    that never reach these functions again."""

    def test_swing_ema_ema_function_computed_far_fewer_times_with_precompute(self) -> None:
        import strategies.swing_ema_crossover as mod

        df = _daily_frame(_trending_then_reverting_closes(150))
        calls = {"n": 0}
        original_ema = mod.ema

        def counting_ema(series, period):
            calls["n"] += 1
            return original_ema(series, period)

        mod.ema = counting_ema
        try:
            strategy = SwingEmaCrossoverStrategy("NIFTY")
            engine = BacktestEngine(strategy, capital=100_000)
            engine.run(df, "NIFTY", "1d")
        finally:
            mod.ema = original_ema

        bars_walked = len(df) - strategy.min_bars
        # Uncached: ema() called twice (fast+slow) per generate_signal/
        # manage_position invocation -> on the order of bars_walked calls.
        # Cached: ema() called exactly twice, ever (once inside precompute()).
        assert calls["n"] <= 4, (
            f"ema() was called {calls['n']} times over ~{bars_walked} bars - "
            "precompute() does not appear to be short-circuiting per-bar recomputation."
        )


def _post_selloff_closes(n: int = 320, seed: int = 3) -> list[float]:
    closes = [24_000.0]
    rng = np.random.default_rng(seed)
    for i in range(1, n):
        drift = 0.0006
        closes.append(closes[-1] * (1 + rng.normal(drift, 0.012)))
        if i % 47 == 0:  # periodic sharp selloffs, so signals actually fire
            closes[-1] *= 0.93
    return closes


def _intraday_frame(n: int, seed: int = 17, base: float = 24_000.0) -> pd.DataFrame:
    """5-minute-spaced candles with alternating directional runs, across
    multiple sessions, so candle_momentum's consecutive-same-colour-candle
    setup has real opportunities to fire."""
    rng = np.random.default_rng(seed)
    closes = [base]
    for i in range(1, n):
        run_len = 6
        direction = 1.0 if (i // run_len) % 2 == 0 else -1.0
        closes.append(closes[-1] + direction * 4.0 + rng.normal(0, 1.5))
    rows = []
    day = datetime(2023, 1, 2, 9, 15)
    bars_today = 0
    for c in closes:
        if bars_today >= 75:
            day = day + timedelta(days=1)
            day = day.replace(hour=9, minute=15)
            bars_today = 0
        rows.append({"timestamp": day, "open": c, "high": c + 3, "low": c - 3, "close": c, "volume": 2000})
        day += timedelta(minutes=5)
        bars_today += 1
    return pd.DataFrame(rows)


def _intraday_frame_with_real_setups(n_setups: int = 6, pad: int = 45) -> pd.DataFrame:
    """Flat padding interleaved with clean 4-candle same-colour runs plus a
    confirmed breakout bar, alternating long/short - guarantees candle_momentum
    actually opens and closes real trades, unlike a noisy random walk where
    individual bars can accidentally break a run's same-colour requirement."""
    rows = []
    day = datetime(2023, 1, 2, 9, 15)
    price = 24_000.0

    def add(open_, high, low, close):
        nonlocal day, price
        rows.append({"timestamp": day, "open": open_, "high": high, "low": low, "close": close, "volume": 2000})
        day += timedelta(minutes=5)
        price = close

    for setup_i in range(n_setups):
        for _ in range(pad):
            drift = 0.1 if len(rows) % 2 == 0 else -0.1
            add(price, price + 0.5, price - 0.5, price + drift)
        long_side = setup_i % 2 == 0
        run_candles = []
        for k in range(4):
            o = price + (k if long_side else -k)
            c = o + (1.0 if long_side else -1.0)
            run_candles.append((o, max(o, c) + 0.3, min(o, c) - 0.3, c))
        for o, h, l, c in run_candles:
            add(o, h, l, c)
        run_extreme = max(c[1] for c in run_candles) if long_side else min(c[2] for c in run_candles)
        if long_side:
            add(run_extreme, run_extreme + 2.0, run_extreme - 0.1, run_extreme + 1.5)
        else:
            add(run_extreme, run_extreme + 0.1, run_extreme - 2.0, run_extreme - 1.5)
        for _ in range(15):  # let the trade play out / hit stop/target
            drift = 0.3 if long_side else -0.3
            add(price, price + abs(drift) + 0.5, price - abs(drift) - 0.5, price + drift)
    return pd.DataFrame(rows)


class TestCandleMomentumPrecomputeEquivalence:
    def _run(self, df: pd.DataFrame, disable_cache: bool, params: dict | None = None):
        strategy = CandleMomentumStrategy("NIFTY", params=params)
        if disable_cache:
            strategy.precompute = lambda full_df: None
        engine = BacktestEngine(strategy, capital=100_000)
        return engine.run(df, "NIFTY", "5m").trades_dataframe()

    def test_trades_identical_with_and_without_cache(self) -> None:
        df = _intraday_frame_with_real_setups()
        cached = self._run(df, disable_cache=False)
        uncached = self._run(df, disable_cache=True)
        assert len(cached) > 0, "fixture produced zero trades - test isn't proving anything"
        pd.testing.assert_frame_equal(cached, uncached)

    def test_trades_identical_across_perturbed_parameters(self) -> None:
        df = _intraday_frame_with_real_setups()
        for params in ({"min_body_ratio": 0.4}, {"atr_multiplier": 1.2}, {"consecutive_candles": 4}):
            pd.testing.assert_frame_equal(
                self._run(df, disable_cache=False, params=params),
                self._run(df, disable_cache=True, params=params),
            )

    def test_indicators_cache_falls_back_correctly_below_min_bars(self) -> None:
        strategy = CandleMomentumStrategy("NIFTY")
        df = _intraday_frame(10)
        engine = BacktestEngine(strategy, capital=100_000)
        with pytest.raises(ValueError):
            engine.run(df, "NIFTY", "5m")

    def test_regime_detector_cache_self_defends_against_a_mismatched_frame(self) -> None:
        """The regime_detector this strategy owns must fall back correctly
        even if handed data that isn't a prefix of what was precomputed."""
        strategy = CandleMomentumStrategy("NIFTY")
        df_a = _intraday_frame(300, seed=17)
        df_b = _intraday_frame(300, seed=41)

        strategy.precompute(df_a)
        direct = strategy.regime_detector.detect(df_b)

        fresh = CandleMomentumStrategy("NIFTY")
        expected = fresh.regime_detector.detect(df_b)
        assert direct.regime == expected.regime
        assert direct.metrics == expected.metrics


class TestTurnOfMonthPrecomputeEquivalence:
    def _run(self, df: pd.DataFrame, disable_cache: bool, params: dict | None = None, trade_from=None):
        strategy = TurnOfMonthStrategy("NIFTY", params=params)
        if disable_cache:
            strategy.precompute = lambda full_df: None
        # 1,000,000, not the other strategies' 100,000: at these synthetic
        # NIFTY-scale prices and this strategy's wide catastrophe stop,
        # 100,000 rounds position size to 0 (a pre-existing sizing artifact
        # of this test's capital choice, confirmed unrelated to precompute -
        # both cached and uncached paths produced the same zero trades at
        # 100,000). A bigger capital produces real, non-vacuous fills.
        engine = BacktestEngine(strategy, capital=1_000_000)
        return engine.run(df, "NIFTY", "1d", trade_from=trade_from).trades_dataframe()

    def test_trades_identical_with_and_without_cache(self) -> None:
        df = _bdate_frame("2020-01-01", periods=700)
        cached = self._run(df, disable_cache=False)
        uncached = self._run(df, disable_cache=True)
        assert len(cached) > 0, "fixture produced zero trades - test isn't proving anything"
        pd.testing.assert_frame_equal(cached, uncached)

    def test_trades_identical_on_a_walk_forward_out_of_sample_window(self) -> None:
        df = _bdate_frame("2020-01-01", periods=700)
        trade_from = df["timestamp"].iloc[400]
        pd.testing.assert_frame_equal(
            self._run(df, disable_cache=False, trade_from=trade_from),
            self._run(df, disable_cache=True, trade_from=trade_from),
        )

    def test_trades_identical_across_perturbed_parameters(self) -> None:
        df = _bdate_frame("2020-01-01", periods=700)
        for params in ({"sma_period": 150}, {"catastrophe_stop_pct": 0.10}, {"use_regime_gate": False}):
            pd.testing.assert_frame_equal(
                self._run(df, disable_cache=False, params=params),
                self._run(df, disable_cache=True, params=params),
            )

    def test_indicators_cache_falls_back_correctly_below_min_bars(self) -> None:
        strategy = TurnOfMonthStrategy("NIFTY")
        df = _bdate_frame("2018-01-01", periods=50)  # far short of min_bars (205)
        engine = BacktestEngine(strategy, capital=100_000)
        with pytest.raises(ValueError):
            engine.run(df, "NIFTY", "1d")

    def test_cache_self_defends_against_a_mismatched_frame(self) -> None:
        strategy = TurnOfMonthStrategy("NIFTY")
        df_a = _bdate_frame("2018-01-01", periods=300)
        df_b = _bdate_frame("2018-01-01", periods=300, start_price=90_000.0)  # different series, same length

        strategy.precompute(df_a)
        direct_sma = strategy._sma_at(df_b)

        fresh_strategy = TurnOfMonthStrategy("NIFTY")
        expected_sma = fresh_strategy._sma_at(df_b)
        assert direct_sma == expected_sma

    def test_first_valid_indicator_bar_matches(self) -> None:
        strategy_cached = TurnOfMonthStrategy("NIFTY")
        strategy_fresh = TurnOfMonthStrategy("NIFTY")
        df = _bdate_frame("2018-01-01", periods=250)
        strategy_cached.precompute(df)

        min_bars = strategy_cached.min_bars
        for cut in (min_bars, min_bars + 1, min_bars + 5, len(df)):
            assert strategy_cached._sma_at(df.iloc[:cut]) == strategy_fresh._sma_at(df.iloc[:cut])


class TestPrecomputeReducesWorkTurnOfMonth:
    def test_sma_rolling_computed_far_fewer_times_with_precompute(self) -> None:
        df = _bdate_frame("2020-01-01", periods=700)
        calls = {"n": 0}
        original_rolling = pd.Series.rolling

        def counting_rolling(self, *a, **kw):
            calls["n"] += 1
            return original_rolling(self, *a, **kw)

        pd.Series.rolling = counting_rolling
        try:
            strategy = TurnOfMonthStrategy("NIFTY")
            engine = BacktestEngine(strategy, capital=100_000)
            engine.run(df, "NIFTY", "1d")
        finally:
            pd.Series.rolling = original_rolling

        # 1 real .rolling(200) call from inside precompute(); every per-bar
        # _sma_at() call after that is a cache hit that never reaches
        # .rolling() again for the 200-DMA. (Some other .rolling() calls may
        # occur elsewhere, e.g. inside RegimeDetector - bounded, not O(bars).)
        assert calls["n"] < 20, (
            f"Series.rolling() was called {calls['n']} times - the 200-DMA cache "
            "does not appear to be short-circuiting per-bar recomputation."
        )


class TestPostSelloffReversionPrecomputeEquivalence:
    def _run(self, df: pd.DataFrame, disable_cache: bool, params: dict | None = None, trade_from=None):
        strategy = PostSelloffReversionStrategy("NIFTY", params=params)
        if disable_cache:
            strategy.precompute = lambda full_df: None
        engine = BacktestEngine(strategy, capital=100_000)
        return engine.run(df, "NIFTY", "1d", trade_from=trade_from).trades_dataframe()

    def test_trades_identical_with_and_without_cache(self) -> None:
        df = _daily_frame(_post_selloff_closes())
        pd.testing.assert_frame_equal(
            self._run(df, disable_cache=False), self._run(df, disable_cache=True),
        )

    def test_trades_identical_on_a_walk_forward_out_of_sample_window(self) -> None:
        """trade_from exercises the same code path walk_forward.py's evaluator uses."""
        df = _daily_frame(_post_selloff_closes())
        trade_from = df["timestamp"].iloc[250]
        pd.testing.assert_frame_equal(
            self._run(df, disable_cache=False, trade_from=trade_from),
            self._run(df, disable_cache=True, trade_from=trade_from),
        )

    def test_trades_identical_across_perturbed_parameters(self) -> None:
        """Mirrors parameter_sensitivity.py's OAT grid: different params, same equivalence."""
        df = _daily_frame(_post_selloff_closes())
        for params in (
            {"z_threshold": -1.6}, {"z_lookback": 80}, {"sma_period": 150}, {"hard_stop_pct": 0.04},
        ):
            pd.testing.assert_frame_equal(
                self._run(df, disable_cache=False, params=params),
                self._run(df, disable_cache=True, params=params),
            )

    def test_indicators_cache_falls_back_correctly_below_min_bars(self) -> None:
        strategy = PostSelloffReversionStrategy("NIFTY")
        df = _daily_frame([100.0 + i for i in range(50)])  # far short of min_bars (201)
        engine = BacktestEngine(strategy, capital=100_000)
        with pytest.raises(ValueError):
            engine.run(df, "NIFTY", "1d")

    def test_cache_self_defends_against_a_mismatched_frame(self) -> None:
        strategy = PostSelloffReversionStrategy("NIFTY")
        df_a = _daily_frame(_post_selloff_closes(250, seed=3))
        df_b = _daily_frame([200.0 + i * 3 for i in range(250)])  # different series, same length

        strategy.precompute(df_a)
        direct = strategy._indicators(df_b)

        fresh_strategy = PostSelloffReversionStrategy("NIFTY")
        expected = fresh_strategy._indicators(df_b)
        pd.testing.assert_frame_equal(direct, expected)

    def test_first_valid_indicator_bar_matches(self) -> None:
        """The exact bar where indicators first stop being NaN must match too."""
        strategy_cached = PostSelloffReversionStrategy("NIFTY")
        strategy_fresh = PostSelloffReversionStrategy("NIFTY")
        df = _daily_frame(_post_selloff_closes(230))
        strategy_cached.precompute(df)

        min_bars = strategy_cached.min_bars
        for cut in (min_bars, min_bars + 1, min_bars + 5, len(df)):
            cached_row = strategy_cached._indicators(df.iloc[:cut]).iloc[-1]
            fresh_row = strategy_fresh._indicators(df.iloc[:cut]).iloc[-1]
            pd.testing.assert_series_equal(cached_row, fresh_row, check_names=False)


class TestPrecomputeReducesWorkPostSelloffReversion:
    """Proves the optimization does something, not just that it's harmless -
    mirrors the swing_ema call-count proof, at the _compute_indicators()
    level (the expensive path _indicators() falls through to on a cache
    miss) rather than patching a pandas builtin."""

    def test_compute_indicators_called_far_fewer_times_with_precompute(self) -> None:
        import strategies.post_selloff_reversion as mod

        df = _daily_frame(_post_selloff_closes(230))
        calls = {"n": 0}
        original = mod.PostSelloffReversionStrategy._compute_indicators

        def counting(self, frame):
            calls["n"] += 1
            return original(self, frame)

        strategy = PostSelloffReversionStrategy("NIFTY")
        strategy._compute_indicators = counting.__get__(strategy, mod.PostSelloffReversionStrategy)
        engine = BacktestEngine(strategy, capital=100_000)
        engine.run(df, "NIFTY", "1d")

        bars_walked = len(df) - strategy.min_bars
        # Exactly one real computation, from inside precompute(). Every
        # per-bar _indicators() call after that is a cache hit that returns
        # before ever reaching _compute_indicators().
        assert calls["n"] == 1, (
            f"_compute_indicators() was called {calls['n']} times over ~{bars_walked} bars "
            "(expected exactly 1, from precompute()) - the cache does not appear to be "
            "short-circuiting per-bar recomputation."
        )


def _orb_multiday_frame() -> pd.DataFrame:
    """Warmup + a real LONG breakout day + two chop (no-signal) days.

    The chop days are the point: with no breakout, `_armed_date` never gets
    set, so `generate_signal` calls `_opening_range` on every single bar of
    the session (~75x) - exactly the growing-history-filter hot path the
    profiler found, and exactly what a cache miss on every one of those
    calls would look like if precompute() weren't short-circuiting it.
    """
    return _orb_frame(
        _orb_prior_day(date(2026, 7, 13), n=80, bias="LONG"),
        _orb_day(date(2026, 7, 14), breakout="LONG"),
        _orb_day(date(2026, 7, 15), breakout=None),
        _orb_day(date(2026, 7, 16), breakout=None),
    )


class TestOpeningRangeBreakoutPrecomputeEquivalence:
    """The cached path must produce byte-identical trades to the uncached path."""

    def _run(self, df: pd.DataFrame, disable_cache: bool, params: dict | None = None):
        strategy = OpeningRangeBreakoutStrategy("NIFTY", params=params)
        if disable_cache:
            strategy.precompute = lambda full_df: None  # force the original, uncached path
        engine = BacktestEngine(strategy, capital=100_000)
        return engine.run(df, "NIFTY", "5m").trades_dataframe()

    def test_trades_identical_with_and_without_cache(self) -> None:
        df = _orb_multiday_frame()
        cached = self._run(df, disable_cache=False)
        uncached = self._run(df, disable_cache=True)
        assert len(cached) > 0, "fixture produced zero trades - test isn't proving anything"
        pd.testing.assert_frame_equal(cached, uncached)

    def test_trades_identical_across_perturbed_parameters(self) -> None:
        df = _orb_multiday_frame()
        for params in (
            {"stop_range_fraction": 1.0},
            {"use_trend_filter": False},
            {"volume_multiplier": 1.5},
            {"min_range_pct": 0.001},
        ):
            pd.testing.assert_frame_equal(
                self._run(df, disable_cache=False, params=params),
                self._run(df, disable_cache=True, params=params),
            )

    def test_falls_back_correctly_below_min_bars(self) -> None:
        strategy = OpeningRangeBreakoutStrategy("NIFTY")
        df = _orb_frame(_orb_day(date(2026, 7, 17), breakout=None))  # 75 bars, short of min_bars (80)
        engine = BacktestEngine(strategy, capital=100_000)
        with pytest.raises(ValueError):
            engine.run(df, "NIFTY", "5m")

    def test_cache_self_defends_against_a_mismatched_frame(self) -> None:
        """A day cached from one frame must never leak into a lookup against
        a different frame for the same calendar day (see swing_ema's
        _indicators() cache guard for the same principle)."""
        strategy = OpeningRangeBreakoutStrategy("NIFTY")
        day = date(2026, 7, 17)
        df_a = _orb_frame(_orb_day(day, or_high=24_150.0, or_low=23_950.0, breakout=None))
        df_b = _orb_frame(_orb_day(day, or_high=24_400.0, or_low=24_200.0, breakout=None))

        strategy.precompute(df_a)
        direct = strategy._opening_range(df_b, day, dt_time(9, 40))

        fresh = OpeningRangeBreakoutStrategy("NIFTY")
        expected = fresh._opening_range(df_b, day, dt_time(9, 40))
        assert direct == expected
        assert direct.high == pytest.approx(24_400.0), "used df_a's stale cached range instead of df_b's"


class TestPrecomputeReducesWorkOpeningRangeBreakout:
    """Proves the optimization does something, not just that it's harmless -
    mirrors the swing_ema call-count proof, at the growing-history day-filter
    level (the expensive path _opening_range() falls through to on a cache
    miss) rather than patching a pandas builtin."""

    def test_day_filter_short_circuits_after_the_range_completes(self) -> None:
        import strategies.opening_range_breakout as mod

        df = _orb_multiday_frame()
        calls = {"n": 0}
        original = mod._filter_day

        def counting(frame_, day):
            calls["n"] += 1
            return original(frame_, day)

        mod._filter_day = counting
        try:
            strategy = OpeningRangeBreakoutStrategy("NIFTY")
            engine = BacktestEngine(strategy, capital=100_000)
            engine.run(df, "NIFTY", "5m")
        finally:
            mod._filter_day = original

        # Only the 3 range-forming bars (09:15/09:20/09:25) of each of the 3
        # trading days ever need the real growing-history filter; every bar
        # from 09:30 onward should hit the precomputed cache instead of
        # re-filtering the (by then large) growing frame.
        assert calls["n"] <= 3 * 3, (
            f"_filter_day() was called {calls['n']} times - the range cache does not "
            "appear to be short-circuiting per-bar recomputation."
        )


def _expiry_multiday_frame() -> pd.DataFrame:
    """Warmup + a chop expiry Tuesday + a real SHORT breakout Tuesday + a
    second chop Tuesday - same rationale as _orb_multiday_frame: the chop
    days are what exercise the growing-history filter on every bar."""
    pad_start = date(2026, 5, 20)
    days = [_expiry_flat_day(pad_start + timedelta(days=d), 24_010.0, 23_990.0, 24_000.0) for d in range(2)]
    days.append(_expiry_intraday(date(2026, 5, 26), 24_100.0, 24_000.0, breakout=False))  # Tue, chop
    days.append(_expiry_intraday(date(2026, 6, 2), 24_100.0, 24_000.0, breakout=True))  # Tue, real trade
    days.append(_expiry_intraday(date(2026, 6, 9), 24_100.0, 24_000.0, breakout=False))  # Tue, chop
    return pd.concat(days, ignore_index=True).sort_values("timestamp").reset_index(drop=True)


def _expiry_regime_daily() -> pd.DataFrame:
    """A constant 300-point daily true range sits at the 100th percentile of
    its own trailing window no matter which date it's measured from - clears
    the 40th-percentile volatility floor for every target Tuesday above
    without having to hand-align a spike to a specific date."""
    return _expiry_daily_frame(date(2026, 3, 1), 120, [300.0])


class TestExpiryDayOrbPrecomputeEquivalence:
    """The cached path must produce byte-identical trades to the uncached path."""

    def _run(self, df: pd.DataFrame, daily_df: pd.DataFrame, disable_cache: bool, params: dict | None = None):
        strategy = ExpiryDayOrbStrategy("NIFTY", params=params)
        strategy.set_daily_df(daily_df)
        if disable_cache:
            strategy.precompute = lambda full_df: None  # force the original, uncached path
        engine = BacktestEngine(strategy, capital=100_000)
        return engine.run(df, "NIFTY", "5m").trades_dataframe()

    def test_trades_identical_with_and_without_cache(self) -> None:
        df = _expiry_multiday_frame()
        daily_df = _expiry_regime_daily()
        cached = self._run(df, daily_df, disable_cache=False)
        uncached = self._run(df, daily_df, disable_cache=True)
        assert len(cached) > 0, "fixture produced zero trades - test isn't proving anything"
        pd.testing.assert_frame_equal(cached, uncached)

    def test_trades_identical_across_perturbed_parameters(self) -> None:
        df = _expiry_multiday_frame()
        daily_df = _expiry_regime_daily()
        for params in (
            {"risk_reward": 3.0},
            {"regime_percentile": 20.0},
            {"min_range_pct": 0.001},
        ):
            pd.testing.assert_frame_equal(
                self._run(df, daily_df, disable_cache=False, params=params),
                self._run(df, daily_df, disable_cache=True, params=params),
            )

    def test_falls_back_correctly_below_min_bars(self) -> None:
        strategy = ExpiryDayOrbStrategy("NIFTY")
        strategy.set_daily_df(_expiry_regime_daily())
        df = _expiry_flat_day(date(2026, 6, 2), 24_010.0, 23_990.0, 24_000.0).iloc[:30]  # short of min_bars (80)
        engine = BacktestEngine(strategy, capital=100_000)
        with pytest.raises(ValueError):
            engine.run(df, "NIFTY", "5m")

    def test_cache_self_defends_against_a_mismatched_frame(self) -> None:
        strategy = ExpiryDayOrbStrategy("NIFTY")
        day = date(2026, 6, 2)
        df_a = _expiry_intraday(day, 24_100.0, 24_000.0, breakout=False)
        df_b = _expiry_intraday(day, 24_300.0, 24_100.0, breakout=False)  # different range levels, same shape

        strategy.precompute(df_a)
        direct = strategy._opening_range(df_b, day, dt_time(9, 50))

        fresh = ExpiryDayOrbStrategy("NIFTY")
        expected = fresh._opening_range(df_b, day, dt_time(9, 50))
        assert direct == expected
        assert direct.high == pytest.approx(24_300.0), "used df_a's stale cached range instead of df_b's"


class TestPrecomputeReducesWorkExpiryDayOrb:
    """Same call-count proof as TestPrecomputeReducesWorkOpeningRangeBreakout,
    for the structurally identical _opening_range() in expiry_day_orb.py."""

    def test_day_filter_short_circuits_after_the_range_completes(self) -> None:
        import strategies.expiry_day_orb as mod

        df = _expiry_multiday_frame()
        daily_df = _expiry_regime_daily()
        calls = {"n": 0}
        original = mod._filter_day

        def counting(frame_, day):
            calls["n"] += 1
            return original(frame_, day)

        mod._filter_day = counting
        try:
            strategy = ExpiryDayOrbStrategy("NIFTY")
            strategy.set_daily_df(daily_df)
            engine = BacktestEngine(strategy, capital=100_000)
            engine.run(df, "NIFTY", "5m")
        finally:
            mod._filter_day = original

        # Only the 6 range-forming bars (09:15-09:45) of each of the 3
        # expiry Tuesdays ever need the real growing-history filter; every
        # bar after the range completes should hit the precomputed cache.
        assert calls["n"] <= 6 * 3, (
            f"_filter_day() was called {calls['n']} times - the range cache does not "
            "appear to be short-circuiting per-bar recomputation."
        )
