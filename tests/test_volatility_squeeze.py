"""Tests for the Volatility Squeeze / Expansion strategy (Epoch C candidate 1).

Pre-registered hypothesis: a multi-day Bollinger-width COMPRESSION (width
percentile <= squeeze_percentile for >= min_squeeze_days consecutive bars)
resolves into an EXPANSION; enter on the close-confirmed break of the
compressed band, at the NEXT bar's open, and ride the initial expansion.

All fixtures are synthetic and deterministic. No test touches a holdout.
Most tests use reduced percentile_window / periods to keep fixtures small;
the shipped defaults are exercised in the cheap-validation stage on real
training data.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from strategies.base_strategy import ExitAction, PositionView, Signal
from tests.test_candle_momentum import StubDetector


SMALL = dict(
    bb_period=10, bb_std=2.0, percentile_window=30, squeeze_percentile=25.0,
    min_squeeze_days=5, atr_period=10, atr_stop_mult=1.5, atr_target_mult=2.0,
    max_hold_days=10,
)


def _frame(closes, *, start=date(2021, 1, 4), highs=None, lows=None, opens=None):
    """Daily OHLCV from a close list. open = prior close unless given; high/low
    padded around open/close unless given explicitly."""
    rows = []
    ts = datetime.combine(start, datetime.min.time())
    prev = closes[0]
    for i, close in enumerate(closes):
        o = opens[i] if opens is not None else prev
        pad = abs(close - o) * 0.1 + max(abs(close), 1.0) * 0.001
        hi = highs[i] if highs is not None else max(o, close) + pad
        lo = lows[i] if lows is not None else min(o, close) - pad
        rows.append({"timestamp": ts, "open": o, "high": hi, "low": lo,
                     "close": close, "volume": 100_000})
        prev = close
        ts += timedelta(days=1)
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _squeeze_then_break(direction="up", *, base=100.0, wide=60, tight=22, params=SMALL):
    """`wide` noisy bars (amplitude ~2%), then `tight` calm bars (~0.1%) -
    enough for the trailing-window width percentile to fall into the squeeze
    for well over `min_squeeze_days` consecutive bars - then ONE breakout bar
    closing well beyond the band, then one more bar (the entry bar). Returns
    the close list."""
    rng = np.random.default_rng(0)
    closes = [base]
    for _ in range(wide):
        closes.append(closes[-1] * (1 + rng.choice([-0.02, 0.02])))
    for _ in range(tight):
        closes.append(closes[-1] * (1 + rng.choice([-0.0008, 0.0008])))
    mid = closes[-1]
    closes.append(mid * (1.05 if direction == "up" else 0.95))   # breakout bar
    closes.append(closes[-1])                                     # entry bar
    return closes


def _make(params=None, detector=None):
    from strategies.volatility_squeeze import VolatilitySqueezeStrategy

    return VolatilitySqueezeStrategy(
        symbol="NIFTY", params={**SMALL, **(params or {})},
        regime_detector=detector or StubDetector("VOLATILE"),
    )


# --------------------------------------------------------------------------
# 1. construction
# --------------------------------------------------------------------------

def test_construction():
    from strategies.volatility_squeeze import VolatilitySqueezeStrategy

    s = VolatilitySqueezeStrategy(symbol="niftybees")
    assert "VolatilitySqueeze" in s.name and "NIFTYBEES" in s.name
    assert s.intraday is False
    assert s.manages_exits is True
    assert s.params["bb_period"] == 20
    assert s.params["squeeze_percentile"] == 25.0
    assert s.params["min_squeeze_days"] == 5
    # override merges, doesn't replace
    s2 = VolatilitySqueezeStrategy(symbol="NIFTY", params={"min_squeeze_days": 7})
    assert s2.params["min_squeeze_days"] == 7 and s2.params["bb_period"] == 20


# --------------------------------------------------------------------------
# 2 / 13. warmup + insufficient history
# --------------------------------------------------------------------------

def test_min_bars_scales_with_params():
    a = _make()
    b = _make({"percentile_window": 50})
    assert b.min_bars > a.min_bars


def test_too_short_frame_waits():
    s = _make()
    df = _frame([100.0 + i * 0.01 for i in range(s.min_bars - 1)])
    sig = s.generate_signal(df)
    assert sig.signal == "WAIT"


def test_indicators_nan_early_are_handled_as_wait():
    s = _make()
    df = _frame([100.0, 100.1, 99.9] * 5)  # 15 bars, < min_bars
    assert s.generate_signal(df).signal == "WAIT"


# --------------------------------------------------------------------------
# 3 / 4. squeeze detection + consecutive-day requirement
# --------------------------------------------------------------------------

def test_full_squeeze_then_break_produces_a_signal():
    s = _make()
    sig = s.generate_signal(_frame(_squeeze_then_break("up")))
    assert sig.signal == "LONG"


def test_streak_one_day_short_waits():
    s = _make({"min_squeeze_days": 5})
    # only 3 tight bars before the breakout -> streak too short
    sig = s.generate_signal(_frame(_squeeze_then_break("up", tight=3)))
    assert sig.signal == "WAIT"
    assert "squeeze" in sig.reason.lower() or "compress" in sig.reason.lower()


def test_no_squeeze_at_all_waits():
    s = _make()
    rng = np.random.default_rng(1)
    closes = [100.0]
    for _ in range(90):
        closes.append(closes[-1] * (1 + rng.choice([-0.02, 0.02])))
    closes.append(closes[-1] * 1.05)
    closes.append(closes[-1])
    assert s.generate_signal(_frame(closes)).signal == "WAIT"


# --------------------------------------------------------------------------
# 5. close-confirmed expansion (not an intrabar wick)
# --------------------------------------------------------------------------

def test_wick_through_band_without_a_close_beyond_it_waits():
    s = _make()
    closes = _squeeze_then_break("up")
    df = _frame(closes)
    # breakout bar is at index -2; pull its close back inside, keep a huge high
    b = len(df) - 2
    inside_close = df.loc[b, "open"]  # ~ mid of the tight range
    df.loc[b, "close"] = inside_close
    df.loc[b, "high"] = inside_close * 1.10
    df.loc[b, "low"] = inside_close * 0.999
    df.loc[b + 1, "open"] = inside_close
    assert s.generate_signal(df).signal == "WAIT"


def test_break_requires_close_strictly_beyond_the_band():
    df = _frame(_squeeze_then_break("up"))
    b = len(df) - 2
    inside = df.loc[b, "open"]

    # close back at the tight-range mid (inside the band) -> no break -> WAIT
    di = df.copy()
    di.loc[b, "close"] = inside
    di.loc[b, "high"] = inside * 1.001
    di.loc[b + 1, "open"] = inside
    assert _make().generate_signal(di).signal == "WAIT"

    # close well outside the band -> break -> LONG (brackets the boundary and
    # confirms the inequality direction)
    do = df.copy()
    do.loc[b, "close"] = inside * 1.10
    do.loc[b + 1, "open"] = inside * 1.10
    assert _make().generate_signal(do).signal == "LONG"


def test_downside_break_is_short():
    s = _make()
    assert s.generate_signal(_frame(_squeeze_then_break("down"))).signal == "SHORT"


# --------------------------------------------------------------------------
# 6 / 7 / 8. entry price, stop, target
# --------------------------------------------------------------------------

def test_entry_is_next_bar_open_not_the_breakout_close():
    s = _make()
    df = _frame(_squeeze_then_break("up"))
    df.loc[len(df) - 1, "open"] = 123.456  # the entry bar's open
    sig = s.generate_signal(df)
    assert sig.signal == "LONG"
    assert sig.entry == pytest.approx(123.456)
    assert sig.entry != df["close"].iloc[-2]


def test_stop_and_target_are_atr_multiples_from_entry():
    s = _make()
    df = _frame(_squeeze_then_break("up"))
    sig = s.generate_signal(df)
    atr = sig.metadata["atr"]
    assert sig.stop_loss == pytest.approx(sig.entry - SMALL["atr_stop_mult"] * atr)
    assert sig.take_profit == pytest.approx(sig.entry + SMALL["atr_target_mult"] * atr)

    d = _make()
    dfd = _frame(_squeeze_then_break("down"))
    sd = d.generate_signal(dfd)
    atrd = sd.metadata["atr"]
    assert sd.stop_loss == pytest.approx(sd.entry + SMALL["atr_stop_mult"] * atrd)
    assert sd.take_profit == pytest.approx(sd.entry - SMALL["atr_target_mult"] * atrd)


def test_zero_atr_waits():
    s = _make()
    flat = [100.0] * (s.min_bars + 3)
    assert s.generate_signal(_frame(flat)).signal == "WAIT"


# --------------------------------------------------------------------------
# 9 / 10. time-stop + volatility-recompression exit
# --------------------------------------------------------------------------

def _pos(direction="LONG", entry=100.0):
    return PositionView(direction=direction, entry=entry, initial_stop=entry * 0.98,
                        stop_loss=entry * 0.98, take_profit=entry * 1.04, bars_held=0)


def test_time_stop_exits_after_max_hold_days():
    from strategies.volatility_squeeze import EXIT_TIME_STOP

    s = _make({"max_hold_days": 4})
    df = _frame(_squeeze_then_break("up"))
    pos = _pos()
    pos.bars_held = 4
    action = s.manage_position(pos, df)
    assert isinstance(action, ExitAction) and action.kind == "EXIT"
    assert action.reason == EXIT_TIME_STOP


def test_recompression_exits_when_width_percentile_drops_back_into_the_squeeze():
    from strategies.volatility_squeeze import EXIT_RECOMPRESSION

    s = _make()
    # expansion, then ~10 tight bars: width drops back into the bottom
    # quartile of the (still expansion-containing) trailing window.
    closes = _squeeze_then_break("up")
    for i in range(10):
        closes.append(closes[-1] * (1 + 0.0005 * (-1) ** i))
    df = _frame(closes)
    pos = _pos()
    pos.bars_held = 2
    action = s.manage_position(pos, df)
    assert isinstance(action, ExitAction) and action.reason == EXIT_RECOMPRESSION


def test_manage_position_holds_during_a_live_expansion():
    s = _make()
    closes = _squeeze_then_break("up")
    for _ in range(3):
        closes.append(closes[-1] * 1.02)  # still expanding
    df = _frame(closes)
    pos = _pos()
    pos.bars_held = 2
    assert s.manage_position(pos, df) is None


# --------------------------------------------------------------------------
# 11 / 12 / 19. no lookahead / no future data / incomplete current bar
# --------------------------------------------------------------------------

def test_current_bar_ohlc_does_not_change_the_decision_or_stop_target():
    df = _frame(_squeeze_then_break("up"))
    base = _make().generate_signal(df.copy())

    tampered = df.copy()
    last = len(tampered) - 1
    tampered.loc[last, "high"] = tampered.loc[last, "high"] * 3
    tampered.loc[last, "low"] = tampered.loc[last, "low"] * 0.3
    tampered.loc[last, "close"] = tampered.loc[last, "close"] * 2
    after = _make().generate_signal(tampered)

    assert (after.signal, after.stop_loss, after.take_profit) == (
        base.signal, base.stop_loss, base.take_profit
    )
    # entry legitimately tracks the current bar's OPEN only
    assert after.entry == pytest.approx(base.entry)


def test_breakout_decision_reads_the_completed_bar_not_the_forming_one():
    s = _make()
    df = _frame(_squeeze_then_break("up"))
    # neutralise the completed breakout bar (index -2): no break -> WAIT,
    # even though the forming bar (-1) still looks explosive
    b = len(df) - 2
    df.loc[b, "close"] = df.loc[b, "open"]
    assert s.generate_signal(df).signal == "WAIT"


def test_precompute_matches_fresh_compute_at_every_row():
    from strategies.volatility_squeeze import VolatilitySqueezeStrategy

    df = _frame(_squeeze_then_break("up", wide=80, tight=10))
    warm = VolatilitySqueezeStrategy(symbol="NIFTY", params=SMALL)
    warm.precompute(df)
    fresh = VolatilitySqueezeStrategy(symbol="NIFTY", params=SMALL)

    for i in range(SMALL["percentile_window"] + 2, len(df)):
        a = warm._indicators(df.iloc[:i]).iloc[-1]
        b = fresh._indicators(df.iloc[:i]).iloc[-1]
        for col in ("bb_upper", "bb_lower", "bb_width", "bb_width_pct", "atr"):
            assert a[col] == pytest.approx(b[col], nan_ok=True), (col, i)


def test_adversarial_future_bars_do_not_shift_an_earlier_rows_indicators():
    from strategies.volatility_squeeze import VolatilitySqueezeStrategy

    df = _frame(_squeeze_then_break("up", wide=80, tight=10))
    cut = len(df) - 3
    s = VolatilitySqueezeStrategy(symbol="NIFTY", params=SMALL)
    at_cut = s._indicators(df.iloc[:cut]).iloc[-1]

    mutated = df.copy()
    mutated.loc[cut:, "close"] = mutated.loc[cut:, "close"] * 5
    mutated.loc[cut:, "high"] = mutated.loc[cut:, "high"] * 5
    at_cut_again = s._indicators(mutated.iloc[:cut]).iloc[-1]

    for col in ("bb_upper", "bb_lower", "bb_width", "bb_width_pct", "atr"):
        assert at_cut[col] == pytest.approx(at_cut_again[col], nan_ok=True)


# --------------------------------------------------------------------------
# 14 / 20. determinism + reproducibility
# --------------------------------------------------------------------------

def test_deterministic_across_full_bar_by_bar_runs():
    """Walk the same series bar-by-bar through two fresh instances; the full
    sequence of signals must be byte-identical (stateful evolution and all)."""
    closes = _squeeze_then_break("up", wide=90, tight=25)
    df = _frame(closes)

    def _walk():
        s = _make()
        out = []
        for i in range(s.min_bars, len(df) + 1):
            out.append(s.generate_signal(df.iloc[:i].copy()).as_dict())
        return out

    assert _walk() == _walk()


def test_two_instances_same_input_same_output():
    df = _frame(_squeeze_then_break("down"))
    a = _make().generate_signal(df.copy())
    b = _make().generate_signal(df.copy())
    assert a.as_dict() == b.as_dict()


# --------------------------------------------------------------------------
# 15. reset / state
# --------------------------------------------------------------------------

def test_one_entry_per_squeeze_episode():
    s = _make()
    df = _frame(_squeeze_then_break("up"))
    first = s.generate_signal(df)
    assert first.signal == "LONG"
    # same breakout bar, asked again (engine wouldn't, but the guard must hold)
    second = s.generate_signal(df)
    assert second.signal == "WAIT"


def test_fresh_instance_has_no_carried_state():
    df = _frame(_squeeze_then_break("up"))
    _make().generate_signal(df)          # first instance enters
    assert _make().generate_signal(df).signal == "LONG"  # a new instance is unaffected


# --------------------------------------------------------------------------
# 16. regime metadata is recorded, never decides
# --------------------------------------------------------------------------

@pytest.mark.parametrize("regime", ["VOLATILE", "TRENDING", "RANGING", "UNKNOWN"])
def test_regime_tag_is_metadata_only(regime):
    df = _frame(_squeeze_then_break("up"))
    s = _make(detector=StubDetector(regime))
    sig = s.generate_signal(df)
    assert sig.signal == "LONG"
    assert sig.regime == regime
    # decision identical regardless of regime
    ref = _make(detector=StubDetector("VOLATILE")).generate_signal(_frame(_squeeze_then_break("up")))
    assert (sig.entry, sig.stop_loss, sig.take_profit) == (ref.entry, ref.stop_loss, ref.take_profit)


# --------------------------------------------------------------------------
# 17. multiple symbols
# --------------------------------------------------------------------------

def test_independent_per_symbol():
    from strategies.volatility_squeeze import VolatilitySqueezeStrategy

    n = VolatilitySqueezeStrategy(symbol="NIFTY", params=SMALL, regime_detector=StubDetector("VOLATILE"))
    b = VolatilitySqueezeStrategy(symbol="BANKNIFTY", params=SMALL, regime_detector=StubDetector("VOLATILE"))
    assert n.generate_signal(_frame(_squeeze_then_break("up"))).signal == "LONG"
    assert b.generate_signal(_frame(_squeeze_then_break("down"))).signal == "SHORT"
    assert "BANKNIFTY" in b.name and "NIFTY" in n.name


# --------------------------------------------------------------------------
# 18. edge / boundary
# --------------------------------------------------------------------------

def test_frame_exactly_at_min_bars():
    s = _make()
    closes = _squeeze_then_break("up")
    closes = closes[-s.min_bars:] if len(closes) > s.min_bars else closes
    df = _frame(closes)
    # must not raise; returns a valid Signal either way
    sig = s.generate_signal(df)
    assert sig.signal in ("LONG", "SHORT", "WAIT")


def test_backtest_engine_runs_the_strategy_end_to_end():
    from backtesting.backtest_engine import BacktestEngine
    from strategies.volatility_squeeze import VolatilitySqueezeStrategy

    df = _frame(_squeeze_then_break("up", wide=120, tight=10))
    eng = BacktestEngine(
        VolatilitySqueezeStrategy(symbol="NIFTY", params=SMALL, regime_detector=StubDetector("VOLATILE")),
        capital=100_000.0,
    )
    result = eng.run(df, "NIFTY", "1d")
    trades = result.trades_dataframe()
    # at least one round trip, and every trade has the expected columns
    assert not trades.empty
    for col in ("entry_time", "exit_time", "r_multiple"):
        assert col in trades.columns
