"""Crowded OI Reversal — daily, NIFTYBEES, delivery cost model (Epoch C,
participant-positioning Family H1).

MECHANISM. Crowded institutional positioning must eventually unwind: when
FII net-long share of index-futures open interest sits at a multi-year
extreme, the marginal buyer (if crowded long) or seller (if crowded short)
is largely exhausted, and the position is more likely to be pared back than
extended further. This is a POSITIONING-extreme reversal, not a price
reversal - it never reads price for its signal, only participant_positioning.

SIGNAL. FII's ``net_fut_idx_oi_share`` (ratio form: FII's net index-futures
OI as a share of that day's market-wide gross index-futures OI, from
``participant_positioning``) ranked against its own trailing 756-trading-day
(~3 years) distribution. Top decile (>=90th percentile) = FII crowded long ->
contrarian SHORT. Bottom decile (<=10th percentile) = FII crowded short ->
contrarian LONG.

WHY 756 DAYS, WHY THE DECILE (CEO directive 2026-09-18 - set from reasoning,
BEFORE any data was examined, never fitted, never grid-searched):
  window = 756 trading days (~3 years) - chosen to span more than one market
    cycle while leaving several years of usable post-warmup history from a
    2018-01-01 start (confirmed by row count, not by looking at any OI
    value: warmup ends ~2021-01-22, leaving ~1385 trading days / ~5.5 years
    usable through 2026-09-17).
  extreme_pctile = 10.0 (top/bottom 10%) - the conventional "decile extreme"
    threshold; a round, standard choice, not tuned against any observed
    signal frequency.

PIT CONSTRAINT (CRITICAL - read before using this strategy for anything).
NSE's participant-wise OI file is dated for trading day T, but
``participant_oi``'s own publication lag is NOT documented anywhere in the
F&O Research Warehouse Specification (Brain/06 Decisions/Decision - F&O
Research Warehouse Specification.md) - only ``fo_bhav``'s "~4h publication
lag after the 15:30 IST close" (i.e. ~19:30 IST, same day) is. T+1-open
execution here is therefore an ASSUMPTION - built on that ~4h fo_bhav lag as
the nearest documented comparable, giving an estimated ~12 hours of margin
before T+1's 09:15 IST open - NOT a verified NSE posting time for this
specific report. If this strategy ever reaches a holdout, that assumption
must be verified against NSE's actual historical posting times first. See
STATE.md Known Problems.

STRUCTURAL ENFORCEMENT, not convention: every read of the FII OI-share series
filters to rows strictly before "the day about to be filled"
(``strategies.participant_signals.prior_series``, the same ``.dt.date < day``
idiom nr7_breakout / expiry_day_orb already use for their own daily_df).
There is no path in this file that can see a same-day-or-later
participant_positioning row. This strategy must pass the look-ahead probe
(``research/validation/lookahead_probe.py``, policy v1.2.0) before its
hypothesis card is written - a probe failure means the card does not get
authored, not a caveat added to it.

NO GLOBAL STATE. All state is instance-scoped (``self.daily_df``, set once
via ``set_daily_df`` before a run). No module-level mutable state, no
class-level cache, no singleton.

Entry convention: next-bar-open, same as every other daily strategy in this
codebase. Exit convention: market-on-close (signal normalisation or time
stop), same documented MOO-entry / MOC-exit asymmetry as mean_reversion /
post_selloff_reversion.
"""
from __future__ import annotations

import logging
from typing import Any, Final

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal
from strategies.participant_signals import FII_SHARE_COL, prior_series
from strategies.regime_detector import percentile_rank

logger = logging.getLogger(__name__)

EXIT_NORMALIZED: Final[str] = "OI_SHARE_NORMALIZED"
EXIT_TIME_STOP: Final[str] = "TIME_STOP"


class CrowdedOiReversalStrategy(BaseStrategy):
    """Daily, NIFTYBEES, contrarian to a crowded FII index-futures OI share.

    Args:
        symbol: Instrument (NIFTYBEES by design; symbol-agnostic in logic).
        params: Overrides. Recognised keys: ``window`` (756),
            ``extreme_pctile`` (10.0), ``hard_stop_pct`` (0.06),
            ``max_hold_days`` (15), ``size_multiplier`` (1.0).
        daily_df: The participant_positioning-derived wide daily series (see
            strategies.participant_signals module docstring). Settable later
            via :meth:`set_daily_df`.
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
            "window": 756,
            "extreme_pctile": 10.0,
            "hard_stop_pct": 0.06,
            "max_hold_days": 15,
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})
        super().__init__(name=f"CrowdedOiReversal[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        self.daily_df = daily_df

    @property
    def min_bars(self) -> int:
        # NOT window+20: `window` gates the PARTICIPANT-positioning series'
        # own warmup (checked independently in _percentile via len(fii) <
        # window), which participant_positioning already satisfies from the
        # first day of any real backtest window (history back to 2018).
        # min_bars only needs to cover this strategy's own PRICE-side
        # requirements (df.iloc[-1] for the fill) - tying it to `window` was
        # a bug that would have wasted the first ~3 years of any backtest
        # waiting on price bars the signal never needed. Found and fixed
        # before the CEO-authorized training-window run, not after.
        return 5

    def set_daily_df(self, daily_df: pd.DataFrame) -> None:
        """Inject the participant_positioning-derived daily series."""
        self.daily_df = daily_df

    # --- shared: today's FII OI-share percentile, or None if not ready ---

    def _percentile(self, day) -> float | None:
        fii = prior_series(self.daily_df, day, FII_SHARE_COL)
        window = int(self.params["window"])
        if len(fii) < window:
            return None
        pctile = percentile_rank(fii, window)
        return pctile if np.isfinite(pctile) else None

    # --- entry (next-bar-open; trigger on the last available prior day) --

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        err = self.validate_data(df)
        if err:
            return Signal.wait(err)
        if len(df) < self.min_bars + 1:
            return Signal.wait("warming up")

        day = df.iloc[-1]["timestamp"].date()
        pctile = self._percentile(day)
        if pctile is None:
            return Signal.wait("FII OI-share percentile not computable (no/insufficient prior data)")

        extreme = float(self.params["extreme_pctile"])
        if pctile >= 100.0 - extreme:
            direction = "SHORT"          # FII crowded long -> contrarian short
        elif pctile <= extreme:
            direction = "LONG"           # FII crowded short -> contrarian long
        else:
            return Signal.wait(f"FII OI-share percentile {pctile:.0f} not in the top/bottom {extreme:.0f}%")

        entry = float(df.iloc[-1]["open"])
        if not np.isfinite(entry) or entry <= 0:
            return Signal.wait("bad entry price")
        pct = float(self.params["hard_stop_pct"])
        if direction == "LONG":
            stop = entry * (1.0 - pct)
            take_profit = entry * (1.0 + 100.0 * pct)   # far placeholder; real exit is manage_position
        else:
            stop = entry * (1.0 + pct)
            take_profit = entry * (1.0 - 100.0 * pct)

        return Signal(
            signal=direction, entry=entry, stop_loss=stop, take_profit=take_profit,
            confidence=min(abs(pctile - 50.0) / 50.0, 1.0),
            reason=(f"FII index-futures OI-share percentile {pctile:.0f} "
                    f"({'crowded long' if direction == 'SHORT' else 'crowded short'}); "
                    f"contrarian {direction} at next-bar-open {entry:.2f}, {pct:.0%} catastrophe stop, "
                    f"exit on OI-share normalisation or {self.params['max_hold_days']}-day hold."),
            metadata={
                "fii_oi_share_percentile": pctile,
                "risk_per_unit": abs(entry - stop),
                "size_multiplier": float(self.params["size_multiplier"]),
            },
        )

    # --- management: OI-share normalisation, else time stop -------------

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        close = float(df.iloc[-1]["close"])
        day = df.iloc[-1]["timestamp"].date()
        pctile = self._percentile(day)
        if pctile is not None:
            extreme = float(self.params["extreme_pctile"])
            if extreme < pctile < (100.0 - extreme):
                return ExitAction.exit(close, EXIT_NORMALIZED)
        if position.bars_held >= int(self.params["max_hold_days"]):
            return ExitAction.exit(close, EXIT_TIME_STOP)
        return None
