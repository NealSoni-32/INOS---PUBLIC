"""Crowded OI Reversal (Epoch C, participant-positioning Family H1) — unit spec.

DESIGN-phase coverage only (CEO directive 2026-09-18): construction, causal
entry trigger off participant_positioning (not price), normalisation / time-
stop exits, and a direct no-look-ahead check. No holdout, no select, no
campaign, no backtest.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import ExitAction, PositionView
from strategies.crowded_oi_reversal import CrowdedOiReversalStrategy

WINDOW = 756


def _price_frame(n, start=date(2018, 1, 2)):
    ts = pd.bdate_range(start, periods=n)
    close = np.full(n, 100.0)
    return pd.DataFrame({"timestamp": ts, "open": close, "high": close * 1.001,
                         "low": close * 0.999, "close": close, "volume": np.full(n, 1000.0)})


def _daily_ctx(n, extreme_at=None, extreme_value=0.9, start=date(2018, 1, 2)):
    """A mild oscillating FII OI-share series with an optional deliberate
    outlier at ``extreme_at`` - everything else stays inside a narrow band so
    the injected point is unambiguously the extreme."""
    ts = pd.bdate_range(start, periods=n)
    vals = 0.30 + 0.02 * np.sin(np.arange(n) * 0.3)
    if extreme_at is not None:
        vals[extreme_at] = extreme_value
    return pd.DataFrame({"timestamp": ts, "fii_share": vals})


@pytest.fixture
def strat():
    return CrowdedOiReversalStrategy("NIFTYBEES")


class TestConstruction:
    def test_defaults(self, strat):
        assert strat.params == {
            "window": 756, "extreme_pctile": 10.0, "hard_stop_pct": 0.06,
            "max_hold_days": 15, "size_multiplier": 1.0,
        }
        assert strat.intraday is False and strat.manages_exits is True

    def test_min_bars(self, strat):
        # NOT window-derived - see the property's own docstring/comment: the
        # participant series' 756-day warmup is checked independently and is
        # already satisfied from day one of any real backtest window.
        assert strat.min_bars == 5

    def test_params_overridable(self):
        s = CrowdedOiReversalStrategy("NIFTYBEES", params={"extreme_pctile": 5.0})
        assert s.params["extreme_pctile"] == 5.0


class TestEntry:
    def test_crowded_long_triggers_contrarian_short(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        # the extreme sits at the SECOND-TO-LAST daily_df row, so it is the
        # most recent row strictly before df's last (current) day.
        strat.set_daily_df(_daily_ctx(n, extreme_at=n - 2, extreme_value=0.9))
        sig = strat.generate_signal(df)
        assert sig.signal == "SHORT"
        assert sig.entry == pytest.approx(float(df.iloc[-1]["open"]))
        assert sig.stop_loss == pytest.approx(sig.entry * 1.06)          # 6% catastrophe stop, short side
        assert sig.metadata["fii_oi_share_percentile"] >= 90.0

    def test_crowded_short_triggers_contrarian_long(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, extreme_at=n - 2, extreme_value=-0.9))
        sig = strat.generate_signal(df)
        assert sig.signal == "LONG"
        assert sig.stop_loss == pytest.approx(sig.entry * 0.94)
        assert sig.metadata["fii_oi_share_percentile"] <= 10.0

    def test_mid_range_percentile_is_a_wait(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n))          # no extreme injected
        assert strat.generate_signal(df).signal == "WAIT"

    def test_warming_up_is_a_wait(self, strat):
        n = 50
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n))
        assert strat.generate_signal(df).signal == "WAIT"

    def test_no_daily_df_is_a_wait_not_an_error(self, strat):
        df = _price_frame(WINDOW + 5)
        assert strat.generate_signal(df).signal == "WAIT"

    def test_entry_does_not_read_same_day_or_future_participant_data(self, strat):
        """The core PIT check: injecting the extreme at day-of (the LAST
        daily_df row, same date as df's current bar) must NOT trigger -
        only a row strictly before the current day may."""
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, extreme_at=n - 1, extreme_value=0.9))  # same-day, not prior
        assert strat.generate_signal(df).signal == "WAIT"

    def test_entry_is_causal_wrt_price_too(self, strat):
        n = WINDOW + 25
        df = _price_frame(n).reset_index(drop=True)
        strat.set_daily_df(_daily_ctx(n, extreme_at=n - 2, extreme_value=0.9))
        base = strat.generate_signal(df.copy())
        m = df.copy()
        m.loc[m.index[-1], "close"] *= 1.5
        m.loc[m.index[-1], ["high", "low"]] *= 1.5
        s2 = CrowdedOiReversalStrategy("NIFTYBEES", daily_df=strat.daily_df).generate_signal(m)
        assert (base.signal, base.entry, base.stop_loss) == (s2.signal, s2.entry, s2.stop_loss)


class TestManagePosition:
    def _open(self, direction="SHORT", entry=100.0, bars_held=2):
        stop = entry * (1.06 if direction == "SHORT" else 0.94)
        return PositionView(direction=direction, entry=entry, initial_stop=stop,
                            stop_loss=stop, take_profit=entry, bars_held=bars_held)

    def test_normalisation_exits(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n))              # mid-range -> "normalised"
        action = strat.manage_position(self._open(), df)
        assert isinstance(action, ExitAction) and action.reason == "OI_SHARE_NORMALIZED"

    def test_time_stop_when_still_extreme(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, extreme_at=n - 2, extreme_value=0.9))
        action = strat.manage_position(self._open(bars_held=15), df)
        assert isinstance(action, ExitAction) and action.reason == "TIME_STOP"

    def test_hold_when_neither_condition_met(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, extreme_at=n - 2, extreme_value=0.9))
        assert strat.manage_position(self._open(bars_held=3), df) is None
