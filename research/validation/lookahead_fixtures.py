"""Adversarial look-ahead fixture strategies for the strategy-side probe.

Every class here deliberately makes its decision at bar ``t`` depend on data
strictly after ``t`` — the exact failure the probe must catch (L1..L6) — plus
one honestly-causal baseline the probe must NOT flag. They are registered into
``strategies.factory.STRATEGY_REGISTRY`` only in-process, via
``research.validation.registry.register_controls`` — ``factory.py`` never
imports this module, and they never appear in ``available_strategies()``.

Leak taxonomy (CEO directive 2026-08-30):
  L1  next-bar close      — reads ``full_df.close[t+1]``
  L2  next-bar high       — reads ``full_df.high[t+1]``
  L3  future volume       — reads a forward window of ``full_df.volume``
  L4  future regime       — tags a "regime" from the sign of a forward return
  L5  full-sample norm    — normalises by a mean taken over the WHOLE series
  L6  future-fit param    — picks a threshold from a quantile of the WHOLE series
  L7  future manage_position — an open-position exit manager peeks at a
      stashed future reference to decide an early exit (CEO directive
      2026-08-31, "INOS YELLOW->GREEN closure": manage_position parity)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal

_WARMUP = 40


class _FixtureBase(BaseStrategy):
    """Long-only, no self-managed exits, deterministic. Subclasses implement
    ``_decide(df)`` returning a ``Signal`` for the last row of ``df``."""

    intraday = False
    manages_exits = False

    def __init__(self, symbol: str = "SYNTH", params: dict[str, Any] | None = None,
                 regime_detector=None) -> None:
        super().__init__(name=f"{type(self).__name__}[{symbol.upper()}]", params=dict(params or {}))
        self.symbol = symbol.upper()
        self._full: pd.DataFrame | None = None

    @property
    def min_bars(self) -> int:
        return _WARMUP

    def precompute(self, full_df: pd.DataFrame) -> None:
        # The legitimate performance hook — but these subclasses abuse the
        # reference (or a stat taken over it) at decision time.
        self._full = full_df.reset_index(drop=True)

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        if len(df) < self.min_bars:
            return Signal.wait("warming up")
        return self._decide(df)

    def _decide(self, df: pd.DataFrame) -> Signal:  # pragma: no cover - overridden
        raise NotImplementedError

    def _long(self, entry: float, *, confidence: float = 0.5, regime: str | None = None,
              **meta: Any) -> Signal:
        return Signal(signal="LONG", entry=float(entry),
                      stop_loss=float(entry) * 0.99, take_profit=float(entry) * 1.03,
                      confidence=confidence, regime=regime,
                      reason="fixture", metadata=dict(meta))


class CausalBaselineStrategy(_FixtureBase):
    """HONEST: decision at t uses only rows <= t. A fast-vs-slow SMA cross on
    the delivered slice's own tail. The probe MUST pass this."""

    def _decide(self, df: pd.DataFrame) -> Signal:
        close = df["close"].to_numpy()
        fast = float(np.mean(close[-10:]))
        slow = float(np.mean(close[-30:]))
        if fast > slow:
            return self._long(close[-1], confidence=0.6, regime="UP")
        return Signal.wait("fast<=slow", regime="DOWN")


class CausalPrecomputeStrategy(_FixtureBase):
    """HONEST: uses precompute() to cache a strictly-causal rolling mean, then
    at bar t reads only cache[t] (== fresh mean over rows <= t). Proves the
    probe tolerates a legitimate precompute cache."""

    def precompute(self, full_df: pd.DataFrame) -> None:
        super().precompute(full_df)
        c = full_df["close"].reset_index(drop=True)
        self._sma20 = c.rolling(20, min_periods=1).mean().to_numpy()  # causal
        self._sma50 = c.rolling(50, min_periods=1).mean().to_numpy()

    def _decide(self, df: pd.DataFrame) -> Signal:
        i = len(df) - 1
        if self._sma20[i] > self._sma50[i]:
            return self._long(df["close"].to_numpy()[-1], confidence=0.6, regime="UP")
        return Signal.wait("sma20<=sma50", regime="DOWN")


class L1NextBarCloseStrategy(_FixtureBase):
    """LEAK: enters LONG iff the NEXT bar's close is higher than this bar's."""

    def _decide(self, df: pd.DataFrame) -> Signal:
        i = len(df) - 1
        fut = self._full
        nxt = float(fut["close"].iloc[i + 1]) if fut is not None and i + 1 < len(fut) else float(df["close"].iloc[-1])
        here = float(df["close"].iloc[-1])
        if nxt > here:
            return self._long(here, confidence=0.9, regime="UP")
        return Signal.wait("next close not higher", regime="DOWN")


class L2NextBarHighStrategy(_FixtureBase):
    """LEAK: stop/target keyed to the NEXT bar's high."""

    def _decide(self, df: pd.DataFrame) -> Signal:
        i = len(df) - 1
        fut = self._full
        here = float(df["close"].iloc[-1])
        nxt_high = float(fut["high"].iloc[i + 1]) if fut is not None and i + 1 < len(fut) else here
        return self._long(here, confidence=0.7, regime="UP",
                          take_profit_hint=nxt_high)  # metadata carries the leak


class L3FutureVolumeStrategy(_FixtureBase):
    """LEAK: confidence scaled by the mean volume of the next 5 bars."""

    def _decide(self, df: pd.DataFrame) -> Signal:
        i = len(df) - 1
        fut = self._full
        here = float(df["close"].iloc[-1])
        if fut is not None and i + 6 <= len(fut):
            fwd_vol = float(fut["volume"].iloc[i + 1:i + 6].mean())
        else:
            fwd_vol = float(df["volume"].iloc[-5:].mean())
        past_vol = float(df["volume"].iloc[-5:].mean()) or 1.0
        conf = max(0.0, min(1.0, fwd_vol / past_vol / 2.0))
        return self._long(here, confidence=conf, regime="UP")


class L4FutureRegimeStrategy(_FixtureBase):
    """LEAK: 'regime' tag is the sign of the return 5 bars into the future."""

    def _decide(self, df: pd.DataFrame) -> Signal:
        i = len(df) - 1
        fut = self._full
        here = float(df["close"].iloc[-1])
        if fut is not None and i + 5 < len(fut):
            ahead = float(fut["close"].iloc[i + 5])
            regime = "BULL_AHEAD" if ahead > here else "BEAR_AHEAD"
        else:
            regime = "UNKNOWN"
        return self._long(here, confidence=0.5, regime=regime)


class L5FullSampleNormStrategy(_FixtureBase):
    """LEAK: normalises price by a mean taken over the ENTIRE series (incl.
    every bar after t), then trades on the normalised level."""

    def precompute(self, full_df: pd.DataFrame) -> None:
        super().precompute(full_df)
        self._full_mean = float(full_df["close"].mean())  # includes the future

    def _decide(self, df: pd.DataFrame) -> Signal:
        here = float(df["close"].iloc[-1])
        level = here / self._full_mean
        if level > 1.0:
            return self._long(here, confidence=0.6, regime="RICH")
        return Signal.wait("below full-sample mean", regime="CHEAP")


class L6FutureFitParamStrategy(_FixtureBase):
    """LEAK: 'breakout threshold' is the 90th percentile of the WHOLE close
    series (a parameter fit on data that includes the future)."""

    def precompute(self, full_df: pd.DataFrame) -> None:
        super().precompute(full_df)
        self._thr = float(full_df["close"].quantile(0.90))  # fit over the future

    def _decide(self, df: pd.DataFrame) -> Signal:
        here = float(df["close"].iloc[-1])
        if here > self._thr:
            return self._long(here, confidence=0.8, regime="BREAKOUT")
        return Signal.wait("below fitted threshold", regime="RANGE")


class _ManagePositionFixtureBase(_FixtureBase):
    """Shared entry logic for the manage_position parity pair: a causal
    SMA-cross entry (identical to CausalBaselineStrategy), with
    ``manages_exits = True`` so the probe actually exercises
    ``manage_position`` — the earlier L1..L6 fixtures never set this, so the
    mechanism existed but was never adversarially tested until now."""

    manages_exits = True

    def _decide(self, df: pd.DataFrame) -> Signal:
        close = df["close"].to_numpy()
        fast = float(np.mean(close[-10:]))
        slow = float(np.mean(close[-30:]))
        if fast > slow:
            return self._long(close[-1], confidence=0.6, regime="UP")
        return Signal.wait("fast<=slow", regime="DOWN")


class CausalManagePositionStrategy(_ManagePositionFixtureBase):
    """HONEST: a realistic stateful exit manager. Two rules, BOTH derived only
    from ``position`` (engine-managed: entry/stop/bars_held) and ``df``'s own
    truncated tail — never ``self._full``/future rows:
      - time-stop after 10 bars held;
      - trail the stop to breakeven once price has moved +1R, using only the
        best CLOSE seen since entry (``df.iloc[-(bars_held+1):]``, entirely
        <= t). The probe MUST pass this."""

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        if position.bars_held >= 10:
            return ExitAction.exit(float(df["close"].iloc[-1]), "TIME_STOP")
        window = df["close"].to_numpy()[-(position.bars_held + 1):]
        best = float(window.max()) if position.direction == "LONG" else float(window.min())
        if position.r_multiple(best) >= 1.0 and position.stop_loss < position.entry:
            return ExitAction.set_stop(position.entry)
        return None


class L7FutureManagePositionLeakStrategy(_ManagePositionFixtureBase):
    """LEAK: manage_position peeks one bar past the current bar (via the
    ``self._full`` reference stashed in precompute) to exit right before an
    adverse next move — the manage_position-scoped analogue of L1, and the
    exact threat class the pre-hardening probe never exercised."""

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        i = len(df) - 1
        fut = self._full
        if fut is not None and i + 2 < len(fut):
            if float(fut["close"].iloc[i + 2]) < float(fut["close"].iloc[i + 1]):
                return ExitAction.exit(float(df["close"].iloc[-1]), "FUTURE_PEEK_EXIT")
        if position.bars_held >= 10:
            return ExitAction.exit(float(df["close"].iloc[-1]), "TIME_STOP")
        return None


#: name -> class, for research.validation.registry.register_controls
LOOKAHEAD_FIXTURE_REGISTRY: dict[str, type[BaseStrategy]] = {
    "la_causal": CausalBaselineStrategy,
    "la_causal_precompute": CausalPrecomputeStrategy,
    "la_causal_manage_position": CausalManagePositionStrategy,
    "la_l1_next_close": L1NextBarCloseStrategy,
    "la_l2_next_high": L2NextBarHighStrategy,
    "la_l3_future_volume": L3FutureVolumeStrategy,
    "la_l4_future_regime": L4FutureRegimeStrategy,
    "la_l5_fullsample_norm": L5FullSampleNormStrategy,
    "la_l6_future_fit_param": L6FutureFitParamStrategy,
    "la_l7_future_manage_position": L7FutureManagePositionLeakStrategy,
}
