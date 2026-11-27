"""Positioning Flow — daily, NIFTYBEES, delivery cost model (Epoch C,
participant-positioning Family H3).

MECHANISM. Institutional accumulation/distribution is gradual and
persistent, not instantaneous - a real shift in FII conviction shows up as a
sustained multi-day change in positioning, and that change predicts further
movement in the same direction over the following days to weeks (the flow
continues before it exhausts). This is a RATE-OF-CHANGE continuation signal,
distinct from H1's single-cohort level-extreme reversal and H2's
cross-sectional divergence.

SIGNAL. The 10-trading-day change in FII's ``net_fut_idx_oi_share`` (ratio
form, from ``participant_positioning``): ``fii_share[T] - fii_share[T-10]``,
z-scored against that CHANGE series' own trailing 756-trading-day (~3 year)
distribution. |z| > 1.0 triggers, WITH the flow: z > +1.0 (FII share rising
faster than usual) -> LONG; z < -1.0 (FII share falling faster than usual)
-> SHORT.

WHY 756 DAYS FOR THE Z-SCORE BASELINE, WHY A 10-DAY CHANGE WINDOW, WHY 1.0 SD
(CEO directive 2026-09-18 - set from reasoning, BEFORE any data was
examined, never fitted, never grid-searched):
  change_window = 10 trading days (~2 weeks) - matches the "institutions
    accumulate over weeks, not days" mechanism directly; the shortest window
    that plausibly captures a sustained shift rather than one day's noise.
  window = 756 trading days (~3 years) - the same baseline window as H1 and
    H2, for the same reason (spans more than one market cycle, ~1385 usable
    trading days from a 2018-01-01 start after this warmup).
  zscore_threshold = 1.0 - a lower bar than H2's 1.5 because a rate-of-change
    signal is inherently noisier than a level or a cross-sectional spread;
    1.0 SD is the conventional "one standard deviation" threshold, not tuned
    against any observed trigger frequency.

PIT CONSTRAINT (CRITICAL - read before using this strategy for anything).
Identical assumption and identical gap to H1 and H2: ``participant_oi``'s own
publication lag is NOT documented in the F&O Research Warehouse
Specification - only ``fo_bhav``'s "~4h after the 15:30 IST close" is.
T+1-open execution is an ASSUMPTION with an estimated ~12h margin (that
fo_bhav lag as the nearest documented comparable), not a verified NSE
posting time for this report. Verify before any holdout use. See STATE.md
Known Problems.

STRUCTURAL ENFORCEMENT, not convention: the FII OI-share series is read via
``strategies.participant_signals.prior_series``, filtered to rows strictly
before "the day about to be filled" - the same ``.dt.date < day`` idiom
nr7_breakout / expiry_day_orb already use. The 10-day change is computed with
``pandas.Series.diff`` (a pure backward-looking recursion - a value at
position i depends only on positions i and i-10, never a later one) over
that already-filtered prior series, so there is no path here that can see a
same-day-or-later participant_positioning row. Must pass the look-ahead
probe before its card is written.

NO GLOBAL STATE. All state is instance-scoped (``self.daily_df``).

Entry convention: next-bar-open. Exit convention: market-on-close (signal
normalisation or time stop) - same MOO-entry / MOC-exit asymmetry as every
other daily strategy in this codebase.
"""
from __future__ import annotations

import logging
from typing import Any, Final

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal
from strategies.participant_signals import FII_SHARE_COL, prior_series, rolling_zscore

logger = logging.getLogger(__name__)

EXIT_NORMALIZED: Final[str] = "FLOW_NORMALIZED"
EXIT_TIME_STOP: Final[str] = "TIME_STOP"


class PositioningFlowStrategy(BaseStrategy):
    """Daily, NIFTYBEES, WITH the flow when FII's index-futures OI-share
    change over the last 10 trading days is an outlier against its own
    trailing distribution.

    Args:
        symbol: Instrument (NIFTYBEES by design; symbol-agnostic in logic).
        params: Overrides. Recognised keys: ``change_window`` (10),
            ``window`` (756), ``zscore_threshold`` (1.0),
            ``hard_stop_pct`` (0.06), ``max_hold_days`` (15),
            ``size_multiplier`` (1.0).
        daily_df: The participant_positioning-derived wide daily series
            (column ``fii_share`` - see strategies.participant_signals).
            Settable via :meth:`set_daily_df`.
    """

    intraday: bool = False
    manages_exits: bool = True

    def __init__(
        self,
        symbol: str = "NIFTYBEES",
        params: dict[str, Any] | None = None,
        daily_df: pd.DataFrame | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "change_window": 10,
            "window": 756,
            "zscore_threshold": 1.0,
            "hard_stop_pct": 0.06,
            "max_hold_days": 15,
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})
        super().__init__(name=f"PositioningFlow[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        self.daily_df = daily_df

    @property
    def min_bars(self) -> int:
        # See crowded_oi_reversal.min_bars: `window`/`change_window` gate the
        # participant series' own warmup independently (already satisfied
        # from day one of any real backtest window - history back to 2018),
        # not the price-bar count. Fixed before the training-window run.
        return 5

    def set_daily_df(self, daily_df: pd.DataFrame) -> None:
        self.daily_df = daily_df

    # --- shared: today's flow z-score, or None if not ready --------------

    def _flow_zscore(self, day) -> float | None:
        fii = prior_series(self.daily_df, day, FII_SHARE_COL)
        change_window = int(self.params["change_window"])
        window = int(self.params["window"])
        if len(fii) < change_window + 1:
            return None
        flow = fii.diff(change_window).dropna()   # causal: i depends only on i and i-change_window
        if len(flow) < window:
            return None
        z = rolling_zscore(flow, window)
        return z if np.isfinite(z) else None

    # --- entry (next-bar-open) -------------------------------------------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        err = self.validate_data(df)
        if err:
            return Signal.wait(err)
        if len(df) < self.min_bars + 1:
            return Signal.wait("warming up")

        day = df.iloc[-1]["timestamp"].date()
        z = self._flow_zscore(day)
        if z is None:
            return Signal.wait("FII OI-share flow z-score not computable (no/insufficient prior data)")

        threshold = float(self.params["zscore_threshold"])
        if z > threshold:
            direction = "LONG"      # FII share rising faster than usual -> with the flow
        elif z < -threshold:
            direction = "SHORT"     # FII share falling faster than usual -> with the flow
        else:
            return Signal.wait(f"FII OI-share flow z-score {z:.2f} within +/-{threshold:.1f}")

        entry = float(df.iloc[-1]["open"])
        if not np.isfinite(entry) or entry <= 0:
            return Signal.wait("bad entry price")
        pct = float(self.params["hard_stop_pct"])
        if direction == "LONG":
            stop = entry * (1.0 - pct)
            take_profit = entry * (1.0 + 100.0 * pct)
        else:
            stop = entry * (1.0 + pct)
            take_profit = entry * (1.0 - 100.0 * pct)

        return Signal(
            signal=direction, entry=entry, stop_loss=stop, take_profit=take_profit,
            confidence=min(abs(z) / (2.0 * threshold), 1.0),
            reason=(f"{self.params['change_window']}-day FII OI-share flow z={z:.2f} (|z|>{threshold:.1f}); "
                    f"with-the-flow {direction} at next-bar-open {entry:.2f}, {pct:.0%} catastrophe stop, "
                    f"exit on flow normalisation or {self.params['max_hold_days']}-day hold."),
            metadata={
                "fii_oi_share_flow_zscore": z,
                "risk_per_unit": abs(entry - stop),
                "size_multiplier": float(self.params["size_multiplier"]),
            },
        )

    # --- management: flow normalisation, else time stop ------------------

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        close = float(df.iloc[-1]["close"])
        day = df.iloc[-1]["timestamp"].date()
        z = self._flow_zscore(day)
        if z is not None:
            threshold = float(self.params["zscore_threshold"])
            if -threshold < z < threshold:
                return ExitAction.exit(close, EXIT_NORMALIZED)
        if position.bars_held >= int(self.params["max_hold_days"]):
            return ExitAction.exit(close, EXIT_TIME_STOP)
        return None
