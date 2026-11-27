"""Positioning Flow (Epoch C, participant-positioning Family H3) — unit spec.

DESIGN-phase coverage only (CEO directive 2026-09-18): construction, causal
entry trigger off the 10-day FII OI-share change, normalisation / time-stop
exits, and a direct no-look-ahead check. No holdout, no select, no campaign,
no backtest.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import ExitAction, PositionView
from strategies.positioning_flow import PositioningFlowStrategy

WINDOW = 756
CHANGE_WINDOW = 10


def _price_frame(n, start=date(2018, 1, 2)):
    ts = pd.bdate_range(start, periods=n)
    close = np.full(n, 100.0)
    return pd.DataFrame({"timestamp": ts, "open": close, "high": close * 1.001,
                         "low": close * 0.999, "close": close, "volume": np.full(n, 1000.0)})


def _daily_ctx(n, ramp_end=None, ramp_direction=1, start=date(2018, 1, 2)):
    """A mildly oscillating FII OI-share series (so its 10-day change has a
    well-defined, non-degenerate trailing distribution) with an optional
    deliberate LEVEL SHIFT starting exactly at ``ramp_end`` - before
    ``ramp_end`` every diff(10) sees only baseline-vs-baseline (~0); AT and
    for the following CHANGE_WINDOW-1 days it sees the full shift, so
    excluding just the single row at ``ramp_end`` removes the entire signal
    (used to test the same-day PIT exclusion precisely)."""
    base = 0.30 + 0.005 * np.sin(np.arange(n) * 0.3)
    vals = base.copy()
    if ramp_end is not None:
        vals[ramp_end:] = base[ramp_end:] + ramp_direction * 0.15
    ts = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"timestamp": ts, "fii_share": vals})


@pytest.fixture
def strat():
    return PositioningFlowStrategy("NIFTYBEES")


class TestConstruction:
    def test_defaults(self, strat):
        assert strat.params == {
            "change_window": 10, "window": 756, "zscore_threshold": 1.0,
            "hard_stop_pct": 0.06, "max_hold_days": 15, "size_multiplier": 1.0,
        }
        assert strat.intraday is False and strat.manages_exits is True

    def test_min_bars(self, strat):
        assert strat.min_bars == 5


class TestEntry:
    def test_rising_flow_triggers_long(self, strat):
        n = WINDOW + 40
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, ramp_end=n - 2, ramp_direction=1))
        sig = strat.generate_signal(df)
        assert sig.signal == "LONG"
        assert sig.metadata["fii_oi_share_flow_zscore"] > 1.0

    def test_falling_flow_triggers_short(self, strat):
        n = WINDOW + 40
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, ramp_end=n - 2, ramp_direction=-1))
        sig = strat.generate_signal(df)
        assert sig.signal == "SHORT"
        assert sig.metadata["fii_oi_share_flow_zscore"] < -1.0

    def test_flat_flow_is_a_wait(self, strat):
        n = WINDOW + 40
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n))
        assert strat.generate_signal(df).signal == "WAIT"

    def test_warming_up_is_a_wait(self, strat):
        df = _price_frame(50)
        strat.set_daily_df(_daily_ctx(50))
        assert strat.generate_signal(df).signal == "WAIT"

    def test_entry_does_not_read_same_day_flow(self, strat):
        n = WINDOW + 40
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, ramp_end=n - 1, ramp_direction=1))  # same-day, not prior
        assert strat.generate_signal(df).signal == "WAIT"

    def test_entry_is_causal_wrt_price_too(self, strat):
        n = WINDOW + 40
        df = _price_frame(n).reset_index(drop=True)
        strat.set_daily_df(_daily_ctx(n, ramp_end=n - 2, ramp_direction=1))
        base = strat.generate_signal(df.copy())
        m = df.copy()
        m.loc[m.index[-1], "close"] *= 1.5
        m.loc[m.index[-1], ["high", "low"]] *= 1.5
        s2 = PositioningFlowStrategy("NIFTYBEES", daily_df=strat.daily_df).generate_signal(m)
        assert (base.signal, base.entry, base.stop_loss) == (s2.signal, s2.entry, s2.stop_loss)


class TestManagePosition:
    def _open(self, direction="LONG", entry=100.0, bars_held=2):
        stop = entry * (0.94 if direction == "LONG" else 1.06)
        return PositionView(direction=direction, entry=entry, initial_stop=stop,
                            stop_loss=stop, take_profit=entry, bars_held=bars_held)

    def test_normalisation_exits(self, strat):
        n = WINDOW + 40
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n))
        action = strat.manage_position(self._open(), df)
        assert isinstance(action, ExitAction) and action.reason == "FLOW_NORMALIZED"

    def test_time_stop_when_flow_persists(self, strat):
        n = WINDOW + 40
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, ramp_end=n - 2, ramp_direction=1))
        action = strat.manage_position(self._open(bars_held=15), df)
        assert isinstance(action, ExitAction) and action.reason == "TIME_STOP"

    def test_hold_when_neither_condition_met(self, strat):
        n = WINDOW + 40
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, ramp_end=n - 2, ramp_direction=1))
        assert strat.manage_position(self._open(bars_held=3), df) is None
