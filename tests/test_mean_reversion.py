"""Short-Term Mean Reversion (Epoch C, Family A) — unit spec.

BUILD-phase coverage only (CEO directive 2026-08-31): construction,
causal entry trigger, RSI-recovery / time-stop exits, and a direct
no-look-ahead check. No holdout, no select, no campaign.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import ExitAction, PositionView
from strategies.mean_reversion import MeanReversionStrategy, wilder_rsi


def _frame(closes, start=date(2021, 1, 4)):
    n = len(closes)
    ts = pd.bdate_range(start, periods=n)
    close = np.asarray(closes, dtype=float)
    # a small, deterministic intrabar range; open = prior close (gap-free)
    op = np.concatenate([[close[0]], close[:-1]])
    hi = np.maximum(op, close) * 1.002
    lo = np.minimum(op, close) * 0.998
    return pd.DataFrame({"timestamp": ts, "open": op, "high": hi, "low": lo,
                         "close": close, "volume": np.full(n, 1000.0)})


def _drop_then_flat(n=80, drop_at=60, drop=0.06):
    """A gentle uptrend, then a sharp 2-bar drop at ``drop_at`` (drives
    RSI(2) well under 10), then flat."""
    c = [100.0]
    for i in range(1, n):
        if i in (drop_at, drop_at + 1):
            c.append(c[-1] * (1.0 - drop))
        else:
            c.append(c[-1] * 1.0008)
    return c


@pytest.fixture
def strat():
    return MeanReversionStrategy("NIFTY")


class TestConstruction:
    def test_defaults(self, strat):
        assert strat.params == {
            "rsi_period": 2, "rsi_entry": 10.0, "rsi_exit": 60.0,
            "hard_stop_pct": 0.06, "max_hold_days": 5, "size_multiplier": 1.0,
        }
        assert strat.intraday is False and strat.manages_exits is True

    def test_min_bars(self, strat):
        assert strat.min_bars == 22

    def test_params_overridable(self):
        s = MeanReversionStrategy("NIFTY", params={"rsi_entry": 5.0, "max_hold_days": 3})
        assert s.params["rsi_entry"] == 5.0 and s.params["max_hold_days"] == 3


class TestWilderRsi:
    def test_all_gains_is_100_all_losses_is_0(self):
        up = pd.Series(np.arange(1, 30, dtype=float))
        dn = pd.Series(np.arange(30, 1, -1, dtype=float))
        assert wilder_rsi(up, 2).iloc[-1] == pytest.approx(100.0)
        assert wilder_rsi(dn, 2).iloc[-1] == pytest.approx(0.0)

    def test_flat_series_is_50(self):
        assert wilder_rsi(pd.Series([100.0] * 20), 2).iloc[-1] == pytest.approx(50.0)


class TestEntry:
    def test_sharp_drop_triggers_long_next_bar_open(self, strat):
        closes = _drop_then_flat()
        # bar index 61 is the 2nd down bar; the trigger is read on the
        # COMPLETED bar (index -2) and filled at the CURRENT bar's open.
        df = _frame(closes).iloc[: 63]
        sig = strat.generate_signal(df)
        assert sig.signal == "LONG"
        assert sig.entry == pytest.approx(float(df.iloc[-1]["open"]))
        assert sig.stop_loss == pytest.approx(sig.entry * 0.94)          # 6% catastrophe stop
        assert sig.metadata["rsi2"] < 10.0
        assert sig.metadata["risk_per_unit"] == pytest.approx(sig.entry * 0.06)

    def test_no_trigger_when_rsi_not_oversold(self, strat):
        df = _frame(_drop_then_flat()).iloc[: 55]   # before the drop
        assert strat.generate_signal(df).signal == "WAIT"

    def test_warming_up_is_a_wait(self, strat):
        df = _frame(_drop_then_flat()).iloc[: 15]
        assert strat.generate_signal(df).signal == "WAIT"

    def test_entry_does_not_read_the_current_bar_close_or_beyond(self, strat):
        """Causality: the trigger is the COMPLETED bar's RSI; mutating the
        current bar's close (and every bar after) must not change the
        decision at t."""
        closes = _drop_then_flat()
        df = _frame(closes).iloc[: 63].reset_index(drop=True)
        base = strat.generate_signal(df.copy())
        m = df.copy()
        m.loc[m.index[-1], "close"] *= 1.20            # current bar close
        m.loc[m.index[-1], ["high", "low"]] *= 1.20
        s2 = MeanReversionStrategy("NIFTY").generate_signal(m)
        assert (base.signal, base.entry, base.stop_loss) == (s2.signal, s2.entry, s2.stop_loss)


class TestManagePosition:
    def _open(self, entry=94.0, bars_held=1):
        return PositionView(direction="LONG", entry=entry, initial_stop=entry * 0.94,
                            stop_loss=entry * 0.94, take_profit=entry * 7.0, bars_held=bars_held)

    def test_rsi_recovery_exits(self, strat):
        # long uptrend after a drop -> RSI(2) climbs above 60
        closes = _drop_then_flat(n=90, drop_at=60)
        closes = closes[:63] + [closes[62] * (1.03 ** k) for k in range(1, 10)]
        df = _frame(closes)
        action = strat.manage_position(self._open(bars_held=2), df)
        assert isinstance(action, ExitAction) and action.reason == "RSI_RECOVERY"

    def test_time_stop_after_max_hold(self, strat):
        df = _frame(_drop_then_flat())
        action = strat.manage_position(self._open(bars_held=5), df.iloc[:66])
        assert isinstance(action, ExitAction) and action.reason == "TIME_STOP"

    def test_hold_when_neither_condition_met(self, strat):
        df = _frame(_drop_then_flat()).iloc[:64]
        assert strat.manage_position(self._open(bars_held=2), df) is None

    def test_manage_position_is_causal(self, strat):
        df = _frame(_drop_then_flat()).iloc[:64].reset_index(drop=True)
        pos = self._open(bars_held=2)
        base = strat.manage_position(pos, df.copy())
        m = df.copy()
        m.loc[m.index[-1], "close"] *= 0.5             # tank the current close
        m.loc[m.index[-1], ["high", "low"]] *= 0.5
        s2 = MeanReversionStrategy("NIFTY").manage_position(pos, m)
        assert (base is None) == (s2 is None)
        if base is not None:
            assert base.reason == s2.reason


def test_precompute_cache_matches_fresh_computation():
    s = MeanReversionStrategy("NIFTY")
    df = _frame(_drop_then_flat(n=120))
    s.precompute(df)
    fresh = MeanReversionStrategy("NIFTY")
    for cut in (30, 63, 90, 119):
        cached = s._rsi_frame(df.iloc[:cut])["rsi"].to_numpy()
        recomputed = fresh._compute_rsi(df.iloc[:cut])["rsi"].to_numpy()
        np.testing.assert_allclose(cached, recomputed, rtol=0, atol=0, equal_nan=True)


# ---------------------------------------------------------------------------
# Exit execution timing (CEO "adversarial-review remediation" P1 #8)
# ---------------------------------------------------------------------------

def _rising_to_recovery(n=90, drop_at=60):
    """drop, then a strong recovery leg so RSI(2) climbs back above 60."""
    c = [100.0]
    for i in range(1, n):
        if i in (drop_at, drop_at + 1):
            c.append(c[-1] * 0.94)
        elif i > drop_at + 1:
            c.append(c[-1] * 1.03)      # sharp bounce -> RSI(2) recovers fast
        else:
            c.append(c[-1] * 1.0008)
    return c


def test_rsi_recovery_exit_is_evaluated_on_the_current_completed_bar_and_fills_at_its_close(strat):
    df = _frame(_rising_to_recovery())
    strat.precompute(df)
    pos = PositionView(direction="LONG", entry=float(df["close"].iloc[62]),
                       initial_stop=float(df["close"].iloc[62]) * 0.94,
                       stop_loss=float(df["close"].iloc[62]) * 0.94,
                       take_profit=float(df["close"].iloc[62]) * 7.0, bars_held=2)
    # walk forward until the RSI-recovery exit fires
    fired_at = None
    for i in range(63, len(df)):
        act = strat.manage_position(pos, df.iloc[: i + 1])
        if act is not None and act.reason == "RSI_RECOVERY":
            fired_at = i
            # (a) fill price == THIS bar's close (market-on-close), not next-bar-open
            assert act.price == pytest.approx(float(df["close"].iloc[i]))
            # (b) the RSI it used is the CURRENT completed bar's, and is causal:
            rsi_from_slice = wilder_rsi(df["close"].iloc[: i + 1], 2).to_numpy()[-1]
            rsi_from_full = wilder_rsi(df["close"], 2).to_numpy()[i]
            assert rsi_from_slice == pytest.approx(rsi_from_full)
            assert rsi_from_slice > 60.0
            break
    assert fired_at is not None, "RSI-recovery exit never fired in the fixture"


def test_time_stop_exit_fills_at_the_current_bar_close_gated_on_bars_held(strat):
    # drop, then EXACTLY flat -> RSI(2) sits at 50 (never > 60), so the time
    # stop is the exit that fires.
    c = [100.0]
    for i in range(1, 90):
        c.append(c[-1] * (0.94 if i in (60, 61) else 1.0))
    df = _frame(c)
    strat.precompute(df)
    entry_px = float(df["close"].iloc[62])
    for bh in range(0, 6):
        pos = PositionView(direction="LONG", entry=entry_px, initial_stop=entry_px * 0.94,
                           stop_loss=entry_px * 0.94, take_profit=entry_px * 7.0, bars_held=bh)
        act = strat.manage_position(pos, df.iloc[:70])
        if bh < 5:
            assert act is None or act.reason != "TIME_STOP"
        else:
            assert act is not None and act.reason == "TIME_STOP"
            assert act.price == pytest.approx(float(df["close"].iloc[69]))


def test_entry_is_next_bar_open_but_exits_are_market_on_close_a_documented_asymmetry(strat):
    """Entry: trigger on the last COMPLETED bar, fill at THIS bar's open.
    RSI-recovery / time-stop exits: trigger on THIS bar's close, fill at it.
    A known MOO-entry / MOC-exit asymmetry, shared with post_selloff_reversion
    and turn_of_month; NOT a look-ahead (probe v1.2.0 PASSes manage_position)."""
    df = _frame(_drop_then_flat())
    strat.precompute(df)
    sig = None
    for i in range(strat.min_bars + 2, len(df)):
        s = strat.generate_signal(df.iloc[: i + 1])
        if s.is_actionable:
            sig = (i, s)
            break
    assert sig is not None
    i, s = sig
    assert s.entry == pytest.approx(float(df["open"].iloc[i]))          # MOO entry
    # exit fill convention is the current bar close (asserted in the two tests above)
