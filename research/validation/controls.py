"""Validator-assurance control strategies (pre-registration v4 §4, hash 367429e6...).

Not imported by ``strategies/factory.py`` - registered only in-process by
``research.validation.registry.register_controls`` for the duration of a
control run. These exist solely to route synthetic data through the real
research pipeline; they are never real research strategies.

  ctrl_sched  (C0/C1/C2/C3)  long-only, enter on a schedule trigger
                             ((row index) mod 20 == 0), fill next-bar-open,
                             time stop at H=5 bars, 10 % fixed-percent
                             catastrophe stop (stop = entry * (1 - 0.10) ->
                             risk_per_unit / entry == 0.10 for every trade).
  ctrl_rand   (C4)           identical, but entry bars are drawn from a
                             per-path RNG at the same 1/20 expected rate
                             (random-entry null).
  ctrl_leak   (C5)           deliberate next-bar-close look-ahead leak.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal
from strategies.regime_detector import RegimeDetector

TRIGGER_PERIOD = 20
HOLD_BARS = 5
PCT_STOP = 0.10

EXIT_TIME_STOP = "TIME_STOP"


class _CtrlBase(BaseStrategy):
    """Shared long-only, time-stopped, fixed-percent-catastrophe-stopped shell."""

    intraday: bool = False
    manages_exits: bool = True

    def __init__(self, symbol: str = "SYNTH", params: dict[str, Any] | None = None,
                 regime_detector: RegimeDetector | None = None) -> None:
        defaults: dict[str, Any] = {
            "trigger_period": TRIGGER_PERIOD,
            "hold_bars": HOLD_BARS,
            "pct_stop": PCT_STOP,
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})
        super().__init__(name=f"{type(self).__name__}[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        self.regime_detector = regime_detector or RegimeDetector()

    @property
    def min_bars(self) -> int:
        return max(int(self.params["trigger_period"]), 33) + 5

    def precompute(self, full_df: pd.DataFrame) -> None:
        self.regime_detector.precompute(full_df)

    # --- entry decision (subclasses say WHEN) ------------------------
    def _armed(self, df: pd.DataFrame) -> bool:  # pragma: no cover - overridden
        raise NotImplementedError

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        err = self.validate_data(df)
        if err:
            return Signal.wait(err)
        if len(df) < self.min_bars + 2:
            return Signal.wait("warming up")
        if not self._armed(df):
            return Signal.wait("not armed this bar")
        entry = float(df.iloc[-1]["open"])  # next-bar-open relative to the arming bar
        if not np.isfinite(entry) or entry <= 0:
            return Signal.wait("bad entry price")
        pct = float(self.params["pct_stop"])
        stop = entry * (1.0 - pct)          # risk_per_unit / entry == pct, exactly
        take_profit = entry * 100.0         # far placeholder; real exit is the time stop
        regime = self.regime_detector.detect(df.iloc[:-1]).regime
        return Signal(
            signal="LONG", entry=entry, stop_loss=stop, take_profit=take_profit,
            confidence=0.5, regime=regime,
            reason=f"control entry @ {entry:.2f}, {pct:.0%} fixed-percent stop, "
                   f"{self.params['hold_bars']}-bar time stop.",
            metadata={"risk_per_unit": entry - stop,
                      "size_multiplier": float(self.params["size_multiplier"])},
        )

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        if position.bars_held >= int(self.params["hold_bars"]):
            return ExitAction.exit(float(df.iloc[-1]["close"]), EXIT_TIME_STOP)
        return None


class CtrlSchedStrategy(_CtrlBase):
    """C0/C1/C2/C3: arm iff the prior completed bar's row index is a multiple
    of ``trigger_period`` - a fixed function of the bar count, no price read,
    no injected label."""

    def _armed(self, df: pd.DataFrame) -> bool:
        prior_row_index = len(df) - 2  # the completed arming bar
        return prior_row_index >= 0 and prior_row_index % int(self.params["trigger_period"]) == 0


class CtrlRandStrategy(_CtrlBase):
    """C4: arm on random bars from a per-path RNG at the same 1/period expected
    rate (random-entry null). ``entry_seed`` is passed via params by the harness."""

    def precompute(self, full_df: pd.DataFrame) -> None:
        super().precompute(full_df)
        seed = int(self.params.get("entry_seed", 0))
        rate = 1.0 / float(self.params["trigger_period"])
        self._entry_mask = np.random.default_rng(seed).random(len(full_df)) < rate

    def _armed(self, df: pd.DataFrame) -> bool:
        i = len(df) - 2
        mask = getattr(self, "_entry_mask", None)
        return mask is not None and 0 <= i < len(mask) and bool(mask[i])


class CtrlLeakStrategy(_CtrlBase):
    """C5 (diagnostic only): peek one bar ahead of the fill. Arms on completed
    bar ``i`` iff ``close[i+2] > open[i+1]``; the base class fills at
    ``open[i+1]`` and (hold_bars=1) exits at ``close[i+2]`` - a guaranteed
    gross win. A deliberate next-bar-close look-ahead leak through the real
    strategy interface."""

    def __init__(self, symbol="SYNTH", params=None, regime_detector=None) -> None:
        super().__init__(symbol, {**(params or {}), "hold_bars": 1}, regime_detector)
        self._future: pd.DataFrame | None = None

    def precompute(self, full_df: pd.DataFrame) -> None:
        super().precompute(full_df)
        self._future = full_df.reset_index(drop=True)

    def _armed(self, df: pd.DataFrame) -> bool:
        fut = self._future
        i = len(df) - 2
        if fut is None or i < 0 or i + 2 >= len(fut):
            return False
        return float(fut["close"].iloc[i + 2]) > float(fut["open"].iloc[i + 1])


#: name -> class, for research.validation.registry.register_controls
CONTROL_REGISTRY: dict[str, type[BaseStrategy]] = {
    "ctrl_sched": CtrlSchedStrategy,
    "ctrl_rand": CtrlRandStrategy,
    "ctrl_leak": CtrlLeakStrategy,
}
