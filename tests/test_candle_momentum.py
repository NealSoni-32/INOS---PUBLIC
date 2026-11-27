"""Tests for the candle momentum strategy.

Candles are hand-built so each filter can be isolated: the run, the body ratio,
the close-confirmed breakout, the session window, the regime gate, and the
ratchet. A stub regime detector keeps ADX out of tests that aren't about ADX.
"""

from __future__ import annotations

from datetime import datetime, time as dt_time

import pandas as pd
import pytest

from strategies.base_strategy import Signal
from strategies.candle_momentum import CandleMomentumStrategy, Candle, parse_session
from strategies.regime_detector import RANGING, TRENDING, VOLATILE, RegimeDetector, RegimeResult


class StubDetector(RegimeDetector):
    """A detector that always reports the regime it was handed."""

    def __init__(self, regime: str = TRENDING, confidence: float = 0.8) -> None:
        super().__init__()
        self._regime = regime
        self._confidence = confidence

    @property
    def min_bars(self) -> int:
        return 5

    def detect(self, df: pd.DataFrame) -> RegimeResult:
        return RegimeResult(
            regime=self._regime,  # type: ignore[arg-type]
            confidence=self._confidence,
            reason=f"stubbed {self._regime}",
            adx=30.0,
        )


def make_candles(
    specs: list[tuple[float, float, float, float]], start: datetime | None = None, minutes: int = 5
) -> pd.DataFrame:
    """Build an OHLCV frame from ``(open, high, low, close)`` tuples.

    Args:
        specs: One tuple per candle.
        start: Timestamp of the first candle. Defaults to a mid-session time.
        minutes: Bar spacing.

    Returns:
        A DataFrame the strategy can consume.
    """
    start = start or datetime(2026, 7, 17, 10, 0)
    rows = []
    for index, (open_, high, low, close) in enumerate(specs):
        rows.append(
            {
                "timestamp": start + pd.Timedelta(minutes=minutes * index),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": 1000,
            }
        )
    return pd.DataFrame(rows)


def flat_padding(count: int, price: float = 100.0) -> list[tuple[float, float, float, float]]:
    """Neutral candles to warm the strategy's lookbacks up.

    Alternating direction keeps them from accidentally forming a run.
    """
    candles = []
    for index in range(count):
        drift = 0.1 if index % 2 == 0 else -0.1
        candles.append((price, price + 0.5, price - 0.5, price + drift))
    return candles


def long_setup(body_ratio: float = 1.0, breakout: bool = True) -> pd.DataFrame:
    """Build a valid 4-green-candle long setup.

    Args:
        body_ratio: Roughly the body-to-range ratio of the run's candles.
        breakout: Whether the final bar closes above the run's high.
    """
    candles = flat_padding(40)

    # Four rising green candles from 100 to 104.
    for index in range(4):
        open_ = 100.0 + index
        close = open_ + 1.0
        # Pad the range with wick to dilute the body ratio.
        extra = (1.0 / body_ratio - 1.0) / 2 if body_ratio > 0 else 0
        candles.append((open_, close + extra, open_ - extra, close))

    # Wicky candles push the run's high above the bodies, so derive the level to
    # clear from the candles actually built rather than assuming 104.
    run_high = max(candle[1] for candle in candles[-4:])
    if breakout:
        candles.append((run_high, run_high + 2.0, run_high - 0.1, run_high + 1.5))
    else:
        # Wick pierces the level, close comes back under it.
        candles.append((run_high - 0.5, run_high + 1.0, run_high - 1.0, run_high - 0.2))
    return make_candles(candles)


@pytest.fixture
def strategy() -> CandleMomentumStrategy:
    """A NIFTY strategy whose regime is stubbed to TRENDING."""
    return CandleMomentumStrategy("NIFTY", regime_detector=StubDetector(TRENDING))


class TestCandle:
    """The candle value object."""

    def test_green_and_red(self) -> None:
        assert Candle(100, 105, 99, 104).is_green
        assert Candle(104, 105, 99, 100).is_red

    def test_doji_is_neither(self) -> None:
        candle = Candle(100, 105, 95, 100)
        assert not candle.is_green and not candle.is_red

    def test_body_ratio(self) -> None:
        # Body 4, range 10.
        assert Candle(100, 105, 95, 104).body_ratio == pytest.approx(0.4)

    def test_zero_range_scores_zero(self) -> None:
        assert Candle(100, 100, 100, 100).body_ratio == 0.0

    def test_full_body_candle(self) -> None:
        assert Candle(100, 104, 100, 104).body_ratio == pytest.approx(1.0)


class TestSessionParsing:
    """Session windows come from config as strings."""

    def test_parses_window(self) -> None:
        start, end = parse_session(("09:15", "15:30"))
        assert start == dt_time(9, 15)
        assert end == dt_time(15, 30)

    def test_gold_uses_the_evening_session(self) -> None:
        gold = CandleMomentumStrategy("GOLD")
        assert gold.params["session_start"] == dt_time(12, 0)
        assert gold.params["session_end"] == dt_time(22, 0)

    def test_nifty_uses_the_equity_session(self) -> None:
        nifty = CandleMomentumStrategy("NIFTY")
        assert nifty.params["session_start"] == dt_time(9, 15)
        assert nifty.params["session_end"] == dt_time(15, 30)


class TestSignalGeneration:
    """The core entry logic."""

    def test_valid_setup_goes_long(self, strategy: CandleMomentumStrategy) -> None:
        signal = strategy.generate_signal(long_setup())
        assert signal.signal == "LONG"
        assert signal.entry == pytest.approx(105.5)
        assert signal.stop_loss < signal.entry
        assert signal.take_profit > signal.entry

    def test_wick_through_without_close_waits(self, strategy: CandleMomentumStrategy) -> None:
        signal = strategy.generate_signal(long_setup(breakout=False))
        assert signal.signal == "WAIT"
        assert "close" in signal.reason.lower()

    def test_mixed_candles_wait(self, strategy: CandleMomentumStrategy) -> None:
        candles = flat_padding(40)
        candles += [(100, 101, 99.5, 100.8), (100.8, 101, 100, 100.2)]  # green then red
        candles += [(100.2, 101.5, 100, 101.2), (101.2, 102, 101, 101.8)]
        candles.append((101.8, 104, 101.5, 103.5))
        signal = strategy.generate_signal(make_candles(candles))
        assert signal.signal == "WAIT"
        assert "same-colour" in signal.reason

    def test_short_setup(self, strategy: CandleMomentumStrategy) -> None:
        candles = flat_padding(40)
        for index in range(4):  # four falling red candles
            open_ = 100.0 - index
            candles.append((open_, open_ + 0.05, open_ - 1.05, open_ - 1.0))
        candles.append((96.0, 96.1, 94.0, 94.5))  # closes below the run low of 96
        signal = strategy.generate_signal(make_candles(candles))
        assert signal.signal == "SHORT"
        assert signal.stop_loss > signal.entry
        assert signal.take_profit < signal.entry

    def test_wicky_candles_fail_the_body_filter(self, strategy: CandleMomentumStrategy) -> None:
        signal = strategy.generate_signal(long_setup(body_ratio=0.15))
        assert signal.signal == "WAIT"
        assert "wick" in signal.reason.lower()

    def test_body_filter_is_tunable(self) -> None:
        lenient = CandleMomentumStrategy(
            "NIFTY", params={"min_body_ratio": 0.05}, regime_detector=StubDetector(TRENDING)
        )
        assert lenient.generate_signal(long_setup(body_ratio=0.15)).signal == "LONG"

    def test_five_candle_requirement_rejects_a_four_candle_run(self) -> None:
        strict = CandleMomentumStrategy(
            "NIFTY", params={"consecutive_candles": 5}, regime_detector=StubDetector(TRENDING)
        )
        assert strict.generate_signal(long_setup()).signal == "WAIT"

    def test_insufficient_data_waits(self, strategy: CandleMomentumStrategy) -> None:
        signal = strategy.generate_signal(make_candles(flat_padding(3)))
        assert signal.signal == "WAIT"
        assert "bars" in signal.reason.lower()

    def test_empty_frame_waits(self, strategy: CandleMomentumStrategy) -> None:
        assert strategy.generate_signal(pd.DataFrame()).signal == "WAIT"

    def test_missing_columns_wait(self, strategy: CandleMomentumStrategy) -> None:
        df = make_candles(flat_padding(60)).drop(columns=["volume"])
        signal = strategy.generate_signal(df)
        assert signal.signal == "WAIT"
        assert "volume" in signal.reason


class TestRiskReward:
    """Stops and targets."""

    def test_target_sits_at_the_configured_multiple(self, strategy: CandleMomentumStrategy) -> None:
        signal = strategy.generate_signal(long_setup())
        assert signal.reward_risk_ratio == pytest.approx(2.0, rel=1e-3)

    def test_risk_reward_is_tunable(self) -> None:
        strategy = CandleMomentumStrategy(
            "NIFTY", params={"risk_reward": 3.0}, regime_detector=StubDetector(TRENDING)
        )
        assert strategy.generate_signal(long_setup()).reward_risk_ratio == pytest.approx(3.0, rel=1e-3)

    def test_stop_sits_below_the_run_low(self, strategy: CandleMomentumStrategy) -> None:
        signal = strategy.generate_signal(long_setup())
        assert signal.stop_loss < 100.0  # run low, minus the ATR buffer

    def test_atr_multiplier_widens_the_stop(self) -> None:
        tight = CandleMomentumStrategy(
            "NIFTY", params={"atr_multiplier": 0.1}, regime_detector=StubDetector(TRENDING)
        ).generate_signal(long_setup())
        wide = CandleMomentumStrategy(
            "NIFTY", params={"atr_multiplier": 1.0}, regime_detector=StubDetector(TRENDING)
        ).generate_signal(long_setup())
        assert wide.stop_loss < tight.stop_loss
        assert wide.risk_per_unit > tight.risk_per_unit


class TestRegimeGate:
    """The strategy sits out chop and violent volatility by default."""

    def test_ranging_is_skipped(self) -> None:
        strategy = CandleMomentumStrategy("NIFTY", regime_detector=StubDetector(RANGING))
        signal = strategy.generate_signal(long_setup())
        assert signal.signal == "WAIT"
        assert signal.regime == RANGING

    def test_volatile_is_skipped(self) -> None:
        strategy = CandleMomentumStrategy("NIFTY", regime_detector=StubDetector(VOLATILE))
        assert strategy.generate_signal(long_setup()).signal == "WAIT"

    def test_ranging_can_be_enabled(self) -> None:
        strategy = CandleMomentumStrategy(
            "NIFTY", params={"trade_ranging": True}, regime_detector=StubDetector(RANGING)
        )
        assert strategy.generate_signal(long_setup()).signal == "LONG"

    def test_trending_is_traded(self) -> None:
        strategy = CandleMomentumStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        assert strategy.generate_signal(long_setup()).signal == "LONG"

    def test_regime_is_recorded_on_the_signal(self) -> None:
        strategy = CandleMomentumStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        assert strategy.generate_signal(long_setup()).regime == TRENDING


class TestSessionFilter:
    """Only trade the instrument's liquid hours."""

    def test_outside_session_waits(self, strategy: CandleMomentumStrategy) -> None:
        # 04:00 is well outside 09:15-15:30.
        df = long_setup()
        offset = datetime(2026, 7, 17, 4, 0) - df["timestamp"].iloc[0]
        df["timestamp"] = df["timestamp"] + offset
        signal = strategy.generate_signal(df)
        assert signal.signal == "WAIT"
        assert "session" in signal.reason.lower()

    def test_session_filter_can_be_disabled(self) -> None:
        strategy = CandleMomentumStrategy(
            "NIFTY", params={"enforce_session": False}, regime_detector=StubDetector(TRENDING)
        )
        df = long_setup()
        offset = datetime(2026, 7, 17, 4, 0) - df["timestamp"].iloc[0]
        df["timestamp"] = df["timestamp"] + offset
        assert strategy.generate_signal(df).signal == "LONG"


class TestSizeMultiplier:
    """The adaptive engine's sizing hook."""

    def test_default_multiplier_is_one(self, strategy: CandleMomentumStrategy) -> None:
        signal = strategy.generate_signal(long_setup())
        assert signal.metadata["size_multiplier"] == pytest.approx(1.0)

    def test_regime_multiplier_scales_size(self) -> None:
        strategy = CandleMomentumStrategy(
            "NIFTY",
            params={"regime_size_multipliers": {TRENDING: 0.5}},
            regime_detector=StubDetector(TRENDING),
        )
        assert strategy.generate_signal(long_setup()).metadata["size_multiplier"] == pytest.approx(0.5)

    def test_multipliers_compound(self) -> None:
        strategy = CandleMomentumStrategy(
            "NIFTY",
            params={"size_multiplier": 0.5, "regime_size_multipliers": {TRENDING: 0.5}},
            regime_detector=StubDetector(TRENDING),
        )
        assert strategy.generate_signal(long_setup()).metadata["size_multiplier"] == pytest.approx(0.25)


class TestRatchetStop:
    """The trailing stop locks in one R at a time and never loosens."""

    def test_below_one_r_does_not_move(self, strategy: CandleMomentumStrategy) -> None:
        stop, r = strategy.ratchet_stop("LONG", entry=100, initial_stop=90, current_price=105, current_stop=90)
        assert stop == 90
        assert r == 0

    def test_one_r_locks_breakeven(self, strategy: CandleMomentumStrategy) -> None:
        stop, r = strategy.ratchet_stop("LONG", entry=100, initial_stop=90, current_price=110, current_stop=90)
        assert stop == 100  # breakeven
        assert r == 1

    def test_two_r_locks_one_r(self, strategy: CandleMomentumStrategy) -> None:
        stop, r = strategy.ratchet_stop("LONG", entry=100, initial_stop=90, current_price=120, current_stop=100)
        assert stop == 110  # +1R locked
        assert r == 2

    def test_three_r_locks_two_r(self, strategy: CandleMomentumStrategy) -> None:
        stop, _ = strategy.ratchet_stop("LONG", entry=100, initial_stop=90, current_price=130, current_stop=110)
        assert stop == 120

    def test_never_moves_backwards(self, strategy: CandleMomentumStrategy) -> None:
        # Price falls back to +1R but the stop already sits at +1R.
        stop, _ = strategy.ratchet_stop("LONG", entry=100, initial_stop=90, current_price=110, current_stop=110)
        assert stop == 110

    def test_short_ratchets_downward(self, strategy: CandleMomentumStrategy) -> None:
        stop, r = strategy.ratchet_stop("SHORT", entry=100, initial_stop=110, current_price=90, current_stop=110)
        assert stop == 100  # breakeven
        assert r == 1

    def test_short_two_r(self, strategy: CandleMomentumStrategy) -> None:
        stop, _ = strategy.ratchet_stop("SHORT", entry=100, initial_stop=110, current_price=80, current_stop=100)
        assert stop == 90

    def test_short_never_loosens(self, strategy: CandleMomentumStrategy) -> None:
        stop, _ = strategy.ratchet_stop("SHORT", entry=100, initial_stop=110, current_price=90, current_stop=90)
        assert stop == 90

    def test_zero_risk_is_a_noop(self, strategy: CandleMomentumStrategy) -> None:
        stop, r = strategy.ratchet_stop("LONG", entry=100, initial_stop=100, current_price=120, current_stop=100)
        assert stop == 100
        assert r == 0

    def test_bad_direction_raises(self, strategy: CandleMomentumStrategy) -> None:
        with pytest.raises(ValueError, match="direction"):
            strategy.ratchet_stop("SIDEWAYS", 100, 90, 110, 90)


class TestSignalObject:
    """The Signal contract every strategy returns."""

    def test_wait_is_not_actionable(self) -> None:
        assert not Signal.wait("nothing doing").is_actionable

    def test_long_is_actionable(self) -> None:
        assert Signal(signal="LONG", entry=100, stop_loss=95, take_profit=110).is_actionable

    def test_wait_has_no_risk(self) -> None:
        assert Signal.wait("nope").risk_per_unit == 0.0

    def test_risk_per_unit(self) -> None:
        assert Signal(signal="LONG", entry=100, stop_loss=95, take_profit=110).risk_per_unit == 5

    def test_reward_risk_ratio(self) -> None:
        assert Signal(signal="LONG", entry=100, stop_loss=95, take_profit=110).reward_risk_ratio == 2.0

    def test_as_dict_has_the_spec_keys(self) -> None:
        payload = Signal(signal="LONG", entry=100, stop_loss=95, take_profit=110, reason="x").as_dict()
        assert {"signal", "entry", "stop_loss", "take_profit", "confidence", "reason"} <= set(payload)


class TestParamAdaptation:
    """The base class's adaptation hook."""

    def test_update_params_changes_values(self, strategy: CandleMomentumStrategy) -> None:
        strategy.update_params({"min_body_ratio": 0.5}, "test")
        assert strategy.params["min_body_ratio"] == 0.5

    def test_tightening_filters_suppresses_a_marginal_setup(self) -> None:
        strategy = CandleMomentumStrategy("NIFTY", regime_detector=StubDetector(TRENDING))
        df = long_setup(body_ratio=0.4)
        assert strategy.generate_signal(df).signal == "LONG"

        strategy.update_params({"min_body_ratio": 0.6}, "tightened after a bad week")
        assert strategy.generate_signal(df).signal == "WAIT"
