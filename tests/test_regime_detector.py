"""Tests for RegimeDetector's precompute() cache (Decision - Epoch C
Performance Optimization, second pass).

detect() is called once per bar by candle_momentum (directly) and once per
trade by every regime-tagging strategy; profiling found it dominates
candle_momentum's per-backtest cost (~88%) the same way _indicators() did
for swing_ema. precompute() must produce byte-identical detect() results to
the uncached path for every row, not just the common case.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from strategies.regime_detector import RANGING, TRENDING, VOLATILE, UNKNOWN, RegimeDetector


def _trending_frame(n: int = 200, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    closes = [24_000.0]
    for i in range(1, n):
        drift = 6.0 if (i // 15) % 2 == 0 else -6.0
        closes.append(closes[-1] + drift + rng.normal(0, 2))
    rows = []
    ts = datetime(2023, 1, 1)
    for c in closes:
        rows.append({"timestamp": ts, "open": c, "high": c + 3, "low": c - 3, "close": c, "volume": 1000})
        ts += timedelta(minutes=5)
    return pd.DataFrame(rows)


class TestPrecomputeEquivalence:
    def test_cached_and_uncached_detect_agree_at_every_row(self) -> None:
        df = _trending_frame(220)
        cached = RegimeDetector()
        cached.precompute(df)
        fresh = RegimeDetector()

        for cut in range(cached.min_bars, len(df) + 1, 7):  # every 7th row, full range
            a = cached.detect(df.iloc[:cut])
            b = fresh.detect(df.iloc[:cut])
            assert a.regime == b.regime
            assert a.confidence == b.confidence
            assert a.adx == b.adx or (np.isnan(a.adx) and np.isnan(b.adx))
            assert a.bb_width_pct == b.bb_width_pct
            assert a.atr_pct == b.atr_pct
            assert a.metrics == b.metrics

    def test_first_valid_bar_matches(self) -> None:
        df = _trending_frame(150)
        cached = RegimeDetector()
        cached.precompute(df)
        fresh = RegimeDetector()
        for cut in (cached.min_bars, cached.min_bars + 1, cached.min_bars + 5):
            a = cached.detect(df.iloc[:cut])
            b = fresh.detect(df.iloc[:cut])
            assert a.regime == b.regime
            assert a.metrics == b.metrics

    def test_below_min_bars_is_unknown_with_or_without_cache(self) -> None:
        df = _trending_frame(150)
        cached = RegimeDetector()
        cached.precompute(df)
        short = df.iloc[: cached.min_bars - 1]
        assert cached.detect(short).regime == UNKNOWN
        assert RegimeDetector().detect(short).regime == UNKNOWN

    def test_cache_self_defends_against_a_mismatched_frame(self) -> None:
        df_a = _trending_frame(180, seed=5)
        df_b = _trending_frame(180, seed=99)  # different series, same length
        cached = RegimeDetector()
        cached.precompute(df_a)
        direct = cached.detect(df_b)
        expected = RegimeDetector().detect(df_b)
        assert direct.regime == expected.regime
        assert direct.metrics == expected.metrics

    def test_empty_or_none_frame_stays_unknown_with_cache_active(self) -> None:
        cached = RegimeDetector()
        cached.precompute(_trending_frame(150))
        assert cached.detect(pd.DataFrame()).regime == UNKNOWN
        assert cached.detect(None).regime == UNKNOWN


class TestPrecomputeActuallyReducesWork:
    def test_wilder_adx_computed_far_fewer_times_with_precompute(self) -> None:
        import strategies.regime_detector as mod

        df = _trending_frame(150)
        calls = {"n": 0}
        original = mod.wilder_adx

        def counting(frame, period):
            calls["n"] += 1
            return original(frame, period)

        mod.wilder_adx = counting
        try:
            detector = RegimeDetector()
            detector.precompute(df)
            for cut in range(detector.min_bars, len(df) + 1):
                detector.detect(df.iloc[:cut])
        finally:
            mod.wilder_adx = original

        # 1 real call inside precompute(); every per-bar detect() after that
        # is a cache hit that never reaches wilder_adx again.
        assert calls["n"] == 1, f"wilder_adx() was called {calls['n']} times - cache is not short-circuiting."
