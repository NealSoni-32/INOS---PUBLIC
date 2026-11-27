"""FII/Client Divergence (Epoch C, participant-positioning Family H2) — unit spec.

DESIGN-phase coverage only (CEO directive 2026-09-18): construction, causal
entry trigger off the FII-Client spread, normalisation / time-stop exits,
and a direct no-look-ahead check. No holdout, no select, no campaign, no
backtest.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import ExitAction, PositionView
from strategies.fii_client_divergence import FiiClientDivergenceStrategy

WINDOW = 756


def _price_frame(n, start=date(2018, 1, 2)):
    ts = pd.bdate_range(start, periods=n)
    close = np.full(n, 100.0)
    return pd.DataFrame({"timestamp": ts, "open": close, "high": close * 1.001,
                         "low": close * 0.999, "close": close, "volume": np.full(n, 1000.0)})


def _daily_ctx(n, wide_at=None, wide_direction=1, start=date(2018, 1, 2)):
    """FII and Client OI-share series that mildly oscillate near each other,
    with an optional deliberately wide gap at ``wide_at`` (+ direction ->
    FII far above Client, - direction -> FII far below Client)."""
    ts = pd.bdate_range(start, periods=n)
    fii = 0.30 + 0.01 * np.sin(np.arange(n) * 0.3)
    client = 0.28 + 0.01 * np.cos(np.arange(n) * 0.3)
    if wide_at is not None:
        if wide_direction > 0:
            fii[wide_at], client[wide_at] = 0.60, 0.10
        else:
            fii[wide_at], client[wide_at] = 0.10, 0.60
    return pd.DataFrame({"timestamp": ts, "fii_share": fii, "client_share": client})


@pytest.fixture
def strat():
    return FiiClientDivergenceStrategy("NIFTYBEES")


class TestConstruction:
    def test_defaults(self, strat):
        assert strat.params == {
            "window": 756, "zscore_threshold": 1.5, "hard_stop_pct": 0.06,
            "max_hold_days": 15, "size_multiplier": 1.0,
        }
        assert strat.intraday is False and strat.manages_exits is True

    def test_min_bars(self, strat):
        assert strat.min_bars == 5


class TestEntry:
    def test_fii_far_above_client_triggers_long(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, wide_at=n - 2, wide_direction=1))
        sig = strat.generate_signal(df)
        assert sig.signal == "LONG"
        assert sig.metadata["fii_client_spread_zscore"] > 1.5

    def test_fii_far_below_client_triggers_short(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, wide_at=n - 2, wide_direction=-1))
        sig = strat.generate_signal(df)
        assert sig.signal == "SHORT"
        assert sig.metadata["fii_client_spread_zscore"] < -1.5

    def test_narrow_spread_is_a_wait(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n))
        assert strat.generate_signal(df).signal == "WAIT"

    def test_missing_client_column_is_a_wait_not_an_error(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        ctx = _daily_ctx(n).drop(columns=["client_share"])
        strat.set_daily_df(ctx)
        assert strat.generate_signal(df).signal == "WAIT"

    def test_entry_does_not_read_same_day_spread(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, wide_at=n - 1, wide_direction=1))  # same-day, not prior
        assert strat.generate_signal(df).signal == "WAIT"

    def test_entry_is_causal_wrt_price_too(self, strat):
        n = WINDOW + 25
        df = _price_frame(n).reset_index(drop=True)
        strat.set_daily_df(_daily_ctx(n, wide_at=n - 2, wide_direction=1))
        base = strat.generate_signal(df.copy())
        m = df.copy()
        m.loc[m.index[-1], "close"] *= 1.5
        m.loc[m.index[-1], ["high", "low"]] *= 1.5
        s2 = FiiClientDivergenceStrategy("NIFTYBEES", daily_df=strat.daily_df).generate_signal(m)
        assert (base.signal, base.entry, base.stop_loss) == (s2.signal, s2.entry, s2.stop_loss)


class TestManagePosition:
    def _open(self, direction="LONG", entry=100.0, bars_held=2):
        stop = entry * (0.94 if direction == "LONG" else 1.06)
        return PositionView(direction=direction, entry=entry, initial_stop=stop,
                            stop_loss=stop, take_profit=entry, bars_held=bars_held)

    def test_normalisation_exits(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n))
        action = strat.manage_position(self._open(), df)
        assert isinstance(action, ExitAction) and action.reason == "SPREAD_NORMALIZED"

    def test_time_stop_when_still_diverged(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, wide_at=n - 2, wide_direction=1))
        action = strat.manage_position(self._open(bars_held=15), df)
        assert isinstance(action, ExitAction) and action.reason == "TIME_STOP"

    def test_hold_when_neither_condition_met(self, strat):
        n = WINDOW + 25
        df = _price_frame(n)
        strat.set_daily_df(_daily_ctx(n, wide_at=n - 2, wide_direction=1))
        assert strat.manage_position(self._open(bars_held=3), df) is None
