"""Tests for the cointegration pairs trading strategy.

Cointegration is tested with synthetic series of known relationship (one
genuinely cointegrated pair, one pair of independent random walks) so the test
doesn't depend on live market data or network access.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import PositionView
from strategies.pairs_trading import (
    EXIT_DIVERGED,
    EXIT_MAX_HOLD,
    EXIT_MEAN_REVERT,
    PairsTradingStrategy,
    build_spread_df,
    find_cointegrated_pairs,
)


def _ohlcv(closes: np.ndarray, opens: np.ndarray | None = None, volume: float = 1000) -> pd.DataFrame:
    """Build a minimal daily OHLCV frame from a close series."""
    start = datetime(2020, 1, 1)
    opens = closes if opens is None else opens
    return pd.DataFrame(
        {
            "timestamp": [start + timedelta(days=i) for i in range(len(closes))],
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
            "volume": volume,
        }
    )


class TestCointegrationDetection:
    """Engle-Granger screening on known-shape synthetic series."""

    def test_detects_a_genuinely_cointegrated_pair(self) -> None:
        rng = np.random.default_rng(0)
        common = np.cumsum(rng.standard_normal(600)) + 100
        close_a = common + rng.standard_normal(600) * 0.2
        close_b = 0.5 * common + rng.standard_normal(600) * 0.2 + 50
        price_data = {"A": _ohlcv(close_a), "B": _ohlcv(close_b)}

        results = find_cointegrated_pairs(price_data, [("A", "B", "Synthetic")], screening_days=500)
        assert len(results) == 1
        assert results[0].cointegrated
        assert results[0].pvalue < 0.05

    def test_rejects_independent_random_walks(self) -> None:
        rng = np.random.default_rng(1)
        close_a = np.cumsum(rng.standard_normal(600)) + 100
        close_b = np.cumsum(rng.standard_normal(600)) + 200
        price_data = {"A": _ohlcv(close_a), "B": _ohlcv(close_b)}

        results = find_cointegrated_pairs(price_data, [("A", "B", "Independent")], screening_days=500)
        assert len(results) == 1
        assert not results[0].cointegrated
        assert results[0].pvalue >= 0.05

    def test_missing_symbol_is_skipped_not_raised(self) -> None:
        price_data = {"A": _ohlcv(np.arange(600.0) + 100)}
        results = find_cointegrated_pairs(price_data, [("A", "MISSING", "Incomplete")], screening_days=500)
        assert results == []

    def test_beta_matches_the_known_hedge_ratio(self) -> None:
        # close_a = 2 * close_b + noise -> beta should recover ~2.
        rng = np.random.default_rng(2)
        common = np.cumsum(rng.standard_normal(600)) + 100
        close_b = common
        close_a = 2 * common + rng.standard_normal(600) * 0.1
        price_data = {"A": _ohlcv(close_a), "B": _ohlcv(close_b)}

        results = find_cointegrated_pairs(price_data, [("A", "B", "Scaled")], screening_days=500)
        assert results[0].beta == pytest.approx(2.0, abs=0.1)

    def test_pair_symbol_property(self) -> None:
        rng = np.random.default_rng(3)
        common = np.cumsum(rng.standard_normal(600)) + 100
        price_data = {"X": _ohlcv(common), "Y": _ohlcv(common * 0.5 + 10)}
        results = find_cointegrated_pairs(price_data, [("X", "Y", "Pair")], screening_days=500)
        assert results[0].pair_symbol == "X_Y"


class TestBuildSpreadDf:
    """The synthetic spread-as-instrument OHLCV frame."""

    def test_spread_is_close_a_minus_beta_close_b(self) -> None:
        close_a = np.array([100.0, 102.0, 101.0])
        close_b = np.array([50.0, 51.0, 50.5])
        df_a = _ohlcv(close_a)
        df_b = _ohlcv(close_b)
        spread = build_spread_df(df_a, df_b, beta=2.0)
        expected = close_a - 2.0 * close_b
        assert spread["close"].to_numpy() == pytest.approx(expected)

    def test_inner_joins_on_date(self) -> None:
        df_a = _ohlcv(np.array([100.0, 101.0, 102.0]))
        df_b = _ohlcv(np.array([50.0, 51.0]))  # one day short
        spread = build_spread_df(df_a, df_b, beta=1.0)
        assert len(spread) == 2

    def test_volume_is_min_of_both_legs(self) -> None:
        df_a = _ohlcv(np.array([100.0, 101.0]), volume=500)
        df_b = _ohlcv(np.array([50.0, 51.0]), volume=800)
        spread = build_spread_df(df_a, df_b, beta=1.0)
        assert (spread["volume"] == 500).all()


def _rolling_zscore(closes: list[float], window: int) -> float:
    """The same rolling z-score _zscore() computes, for the series' last point."""
    tail = np.array(closes[-window:])
    std = tail.std(ddof=1)
    if std == 0:
        return 0.0
    return float((tail[-1] - tail.mean()) / std)


def _solve_close_for_zscore(closes: list[float], target_z: float, window: int) -> float:
    """Find the next close that makes the rolling z-score hit ``target_z``.

    pandas' rolling window at row *i* includes row *i* itself, so the target
    close affects its own mean/std — not solvable in closed form by hand. This
    just Newton-steps against ``_rolling_zscore`` (the same function the
    strategy uses), which converges in a couple of iterations since one new
    point out of ``window`` only nudges the window's stats a little.
    """
    mean_prev = np.mean(closes[-window:])
    std_prev = np.std(closes[-window:], ddof=1)
    guess = mean_prev + target_z * std_prev
    for _ in range(6):
        actual_z = _rolling_zscore(closes + [guess], window)
        error = target_z - actual_z
        if abs(error) < 1e-9:
            break
        guess += error * std_prev  # std barely moves per step; good enough as a step size
    return guess


def _z_setup(z_path: list[float], window: int = 60, beta: float = 1.0) -> pd.DataFrame:
    """Build a spread df whose rolling z-score follows a chosen path after warmup.

    The first ``window`` bars are flat (mean 100, std ~1) to warm the rolling
    window up cleanly; subsequent bars are solved (see
    :func:`_solve_close_for_zscore`) to hit the requested z exactly, matching
    what :meth:`PairsTradingStrategy._zscore` will actually compute.
    """
    warmup = 100 + np.tile([0.0, 1.0], window // 2)[:window]
    closes = list(warmup)
    # min_bars = window + 5, so validate_data needs that many rows total; pad
    # with flat (z=0) steps before the caller's real path so the requested
    # z_path's *last* two entries still land on the signal/entry bars.
    min_len = window + 5
    padding = [0.0] * max(0, min_len - window - len(z_path))
    for z in padding + z_path:
        closes.append(_solve_close_for_zscore(closes, z, window))
    closes = np.array(closes)
    df = _ohlcv(closes, opens=closes)
    # build_spread_df always adds these columns in production; match that shape
    # so generate_signal's volume check doesn't KeyError on a bare test frame.
    df["volume_a"] = 1000
    df["volume_b"] = 1000
    return df


@pytest.fixture
def strategy() -> PairsTradingStrategy:
    """A default pairs strategy with params matching the spec's thresholds."""
    return PairsTradingStrategy("A_B", params={"symbol_a": "A", "symbol_b": "B", "beta": 1.0})


class TestZScoreEntry:
    """Entry rules: LONG below -2, SHORT above +2, WAIT inside the band."""

    def test_long_entry_below_negative_two(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([-2.5, -2.5])  # signal bar z=-2.5, then a bar to enter on
        signal = strategy.generate_signal(df)
        assert signal.signal == "LONG"
        assert signal.entry == pytest.approx(df["open"].iloc[-1])

    def test_short_entry_above_positive_two(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([2.5, 2.5])
        signal = strategy.generate_signal(df)
        assert signal.signal == "SHORT"

    def test_no_entry_inside_the_band(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([0.5, 0.5])
        assert strategy.generate_signal(df).signal == "WAIT"

    def test_entry_at_or_beyond_threshold(self, strategy: PairsTradingStrategy) -> None:
        # z_signal <= -entry_z is inclusive; test just past it rather than bit-exact
        # equality at the boundary, which a numerically-solved target can't guarantee.
        df = _z_setup([-2.001, -2.001])
        assert strategy.generate_signal(df).signal == "LONG"

    def test_stop_loss_beyond_entry_in_adverse_direction(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([-2.5, -2.5])
        signal = strategy.generate_signal(df)
        assert signal.stop_loss < signal.entry  # LONG: stop is further down (more negative z)

    def test_entry_threshold_is_tunable(self) -> None:
        loose = PairsTradingStrategy("A_B", params={"symbol_a": "A", "symbol_b": "B", "beta": 1.0, "entry_z": 1.0})
        df = _z_setup([-1.5, -1.5])
        assert loose.generate_signal(df).signal == "LONG"

    def test_not_enough_history_waits(self, strategy: PairsTradingStrategy) -> None:
        df = _ohlcv(np.arange(10.0) + 100)
        assert strategy.generate_signal(df).signal == "WAIT"


class TestVolumeFilter:
    """Skip illiquid legs; don't block when volume data is unavailable."""

    def test_zero_volume_on_one_leg_skips(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([-2.5, -2.5])
        df["volume_a"] = 1000
        df["volume_b"] = 1000
        df.loc[df.index[-2], "volume_b"] = 0  # signal bar illiquid
        assert strategy.generate_signal(df).signal == "WAIT"

    def test_all_zero_volume_treated_as_unavailable_and_skips_check(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([-2.5, -2.5])
        df["volume_a"] = 0
        df["volume_b"] = 0
        assert strategy.generate_signal(df).signal == "LONG"

    def test_volume_check_can_be_disabled(self) -> None:
        s = PairsTradingStrategy(
            "A_B", params={"symbol_a": "A", "symbol_b": "B", "beta": 1.0, "check_volume": False}
        )
        df = _z_setup([-2.5, -2.5])
        df["volume_a"] = 1000
        df["volume_b"] = 0
        assert s.generate_signal(df).signal == "LONG"


class TestManagePosition:
    """Mean-revert exit, divergence stop, and the time stop."""

    def test_mean_revert_exit_long(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([-2.5, -2.5, -1.0, 0.1])  # LONG entered, z crosses back to ~0
        position = PositionView(direction="LONG", entry=100, initial_stop=90, stop_loss=90, take_profit=100, bars_held=3)
        action = strategy.manage_position(position, df)
        assert action is not None
        assert action.kind == "EXIT"
        assert action.reason == EXIT_MEAN_REVERT

    def test_mean_revert_exit_short(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([2.5, 2.5, 1.0, -0.1])
        position = PositionView(direction="SHORT", entry=100, initial_stop=110, stop_loss=110, take_profit=100, bars_held=3)
        action = strategy.manage_position(position, df)
        assert action is not None and action.reason == EXIT_MEAN_REVERT

    def test_holds_while_still_diverged(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([-2.5, -2.5, -2.4])
        position = PositionView(direction="LONG", entry=100, initial_stop=90, stop_loss=90, take_profit=100, bars_held=2)
        assert strategy.manage_position(position, df) is None

    def test_divergence_stop(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([-2.5, -3.5, -4.2])  # spread keeps getting worse past |z|=4
        position = PositionView(direction="LONG", entry=100, initial_stop=90, stop_loss=90, take_profit=100, bars_held=2)
        action = strategy.manage_position(position, df)
        assert action is not None and action.reason == EXIT_DIVERGED

    def test_max_hold_exit(self, strategy: PairsTradingStrategy) -> None:
        df = _z_setup([-2.5] + [-2.3] * 20)  # never reverts, never diverges past stop
        position = PositionView(
            direction="LONG", entry=100, initial_stop=90, stop_loss=90, take_profit=100,
            bars_held=int(strategy.params["max_hold_bars"]),
        )
        action = strategy.manage_position(position, df)
        assert action is not None and action.reason == EXIT_MAX_HOLD

    def test_max_hold_checked_before_zscore_nan(self, strategy: PairsTradingStrategy) -> None:
        # Even with too little history for a fresh z-score, max-hold still fires.
        df = _ohlcv(np.arange(5.0) + 100, opens=np.arange(5.0) + 100)
        position = PositionView(
            direction="LONG", entry=100, initial_stop=90, stop_loss=90, take_profit=100,
            bars_held=int(strategy.params["max_hold_bars"]),
        )
        action = strategy.manage_position(position, df)
        assert action is not None and action.reason == EXIT_MAX_HOLD


class TestConstruction:
    """Defaults and derived state."""

    def test_defaults_match_spec(self, strategy: PairsTradingStrategy) -> None:
        assert strategy.params["entry_z"] == 2.0
        assert strategy.params["exit_z"] == 0.0
        assert strategy.params["stop_z"] == 4.0
        assert strategy.params["zscore_window"] == 60
        assert strategy.params["max_hold_bars"] == 20

    def test_intraday_false_manages_exits_true(self, strategy: PairsTradingStrategy) -> None:
        assert strategy.intraday is False
        assert strategy.manages_exits is True

    def test_symbol_a_b_derived_from_pair_symbol_when_omitted(self) -> None:
        s = PairsTradingStrategy("SBIN_BANKBARODA")
        assert s.params["symbol_a"] == "SBIN"
        assert s.params["symbol_b"] == "BANKBARODA"
        assert s.params["beta"] == 1.0  # no OLS beta given -> safe default

    def test_min_bars_covers_zscore_window(self, strategy: PairsTradingStrategy) -> None:
        assert strategy.min_bars > strategy.params["zscore_window"]
