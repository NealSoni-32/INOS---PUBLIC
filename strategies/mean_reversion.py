"""Short-Term Mean Reversion — daily, long-only (Epoch C, Family A).

CEO directive 2026-08-31 ("INOS YELLOW->GREEN closure + Mean Reversion
preparation"): Mean Reversion may be BUILT (not SELECTED / FINALISED /
holdout-tested / paper / live) once the validator's look-ahead defense is
in place.

MECHANISM. A sharp 2-day drop in a liquid equity index is, more often than
not, a short-lived liquidity/overreaction dislocation rather than the start
of a trend: forced and momentum sellers push price below where slower
value-driven participants will re-accumulate. The dislocation clears over
roughly 1-5 trading days. It should PERSIST at a small size because
providing liquidity into that selling carries genuine short-term inventory
risk (the drop can keep going) - the premium is compensation for that risk,
not a free lunch, so it is not fully arbitraged away.

WHY IT IS NOT ``post_selloff_reversion``:
  * no 200-DMA / trend regime gate - this strategy takes the reversion in
    ANY regime, because the liquidity-premium claim is regime-agnostic;
  * a SHORT-lookback oscillator trigger (Wilder RSI(2) < 10) rather than a
    long-baseline daily-return z-score;
  * a signal-based exit on RSI RECOVERY (RSI(2) > 60) rather than a
    "first close back above entry" target;
  * a single fixed-size entry, not scaled tranches.
  Reference-construction entry-day overlap with ``post_selloff_reversion``
  was measured at 11-19% (+/-1 trading day) during Epoch C candidate triage.

PARAMETER PROVENANCE. Every parameter is a fixed default taken from standard
short-term-reversion practice and first principles BEFORE any training-data
read - none is fitted on data, and nothing here has ever touched the spent
Epoch B holdout:
  rsi_period = 2       - Connors-style ultra-short RSI; the canonical
                         short-reversion oscillator length.
  rsi_entry  = 10.0    - "deeply oversold" on RSI(2); a standard threshold.
  rsi_exit   = 60.0    - "reversion essentially complete"; a standard
                         RSI(2) mean-reversion exit band.
  hard_stop_pct = 0.06 - a wide catastrophe stop: the intended exits are the
                         RSI recovery and the time stop, not this. Wider than
                         post_selloff's 3% because a 2-day-RSI trigger is
                         noisier and we do not want the catastrophe stop
                         doing the work.
  max_hold_days = 5    - the outer edge of the "1-5 day" reversion window;
                         past it the thesis is stale.

NO GLOBAL STATE. All state is instance-scoped (``self._cached_rsi``, set
once per backtest by ``precompute`` and guarded by a 3-point boundary check
before any cache hit). No module-level mutable state, no class-level cache,
no singleton, no external state that could influence a historical decision.

Entry convention: next-bar-open. The trigger is evaluated on the last
COMPLETED bar and the fill is the CURRENT bar's open - never same-bar-close,
never a forward read.
"""
from __future__ import annotations

import logging
from typing import Any, Final

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal
from strategies.regime_detector import RegimeDetector

logger = logging.getLogger(__name__)

EXIT_REVERSION: Final[str] = "RSI_RECOVERY"
EXIT_TIME_STOP: Final[str] = "TIME_STOP"


def wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder's RSI. ``ewm(alpha=1/period, adjust=False)`` is a pure forward
    recursion from row 0 - strictly causal, no future row ever contributes to
    an earlier value."""
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 (only gains so far) -> RSI 100; both zero (flat) -> 50.
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


class MeanReversionStrategy(BaseStrategy):
    """Daily short-term mean reversion, LONG only. See the module docstring.

    Args:
        symbol: Instrument (naming only; the logic is symbol-agnostic).
        params: Overrides for any tunable parameter. Recognised keys:
            ``rsi_period`` (2), ``rsi_entry`` (10.0), ``rsi_exit`` (60.0),
            ``hard_stop_pct`` (0.06), ``max_hold_days`` (5),
            ``size_multiplier`` (1.0).
        regime_detector: Injectable; tags the entry signal with a regime for
            evidence only - never read by any decision branch here.
    """

    intraday: bool = False
    manages_exits: bool = True

    def __init__(
        self,
        symbol: str = "NIFTY",
        params: dict[str, Any] | None = None,
        regime_detector: RegimeDetector | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "rsi_period": 2,
            "rsi_entry": 10.0,
            "rsi_exit": 60.0,
            "hard_stop_pct": 0.06,
            "max_hold_days": 5,
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})
        super().__init__(name=f"MeanReversion[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        self.regime_detector = regime_detector or RegimeDetector()
        self._cached_rsi: pd.DataFrame | None = None

    @property
    def min_bars(self) -> int:
        # RSI(2) via ewm settles in a handful of bars; +20 is generous margin
        # and also gives the injected RegimeDetector room to warm up.
        return int(self.params["rsi_period"]) + 20

    # --- indicators (strictly causal; cached once) ----------------------

    def precompute(self, full_df: pd.DataFrame) -> None:
        self._cached_rsi = self._compute_rsi(full_df)

    def _compute_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["timestamp", "close"]].copy().reset_index(drop=True)
        out["rsi"] = wilder_rsi(out["close"], int(self.params["rsi_period"]))
        return out

    def _rsi_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the cached full-range RSI's matching prefix when its
        first / midpoint / last timestamps AND closes all match ``df``
        exactly (a true prefix, not a same-length coincidence) - otherwise
        recompute fresh, exactly as if precompute() had never run. Never
        trusts the cache without checking. Byte-for-byte the
        post_selloff_reversion._indicators() guard."""
        cache = self._cached_rsi
        if cache is not None and 0 < len(df) <= len(cache):
            mid = (len(df) - 1) // 2
            if (
                df["timestamp"].iloc[0] == cache["timestamp"].iloc[0]
                and df["timestamp"].iloc[mid] == cache["timestamp"].iloc[mid]
                and df["timestamp"].iloc[-1] == cache["timestamp"].iloc[len(df) - 1]
                and df["close"].iloc[0] == cache["close"].iloc[0]
                and df["close"].iloc[mid] == cache["close"].iloc[mid]
                and df["close"].iloc[-1] == cache["close"].iloc[len(df) - 1]
            ):
                return cache.iloc[: len(df)]
        return self._compute_rsi(df)

    # --- entry (next-bar-open; trigger on the last COMPLETED bar) -------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        err = self.validate_data(df)
        if err:
            return Signal.wait(err)
        if len(df) < self.min_bars + 1:
            return Signal.wait("warming up")

        rsi = self._rsi_frame(df)["rsi"].to_numpy()
        prev_rsi = float(rsi[-2])          # last COMPLETED bar's RSI
        if not np.isfinite(prev_rsi):
            return Signal.wait("RSI not warmed up")
        if prev_rsi >= float(self.params["rsi_entry"]):
            return Signal.wait(f"RSI(2) {prev_rsi:.1f} not below {self.params['rsi_entry']:.0f}")

        entry = float(df.iloc[-1]["open"])   # this bar's open = next-bar-open fill
        if not np.isfinite(entry) or entry <= 0:
            return Signal.wait("bad entry price")
        pct = float(self.params["hard_stop_pct"])
        stop = entry * (1.0 - pct)
        take_profit = entry * (1.0 + 100.0 * pct)   # far placeholder; real exit is manage_position

        regime = self.regime_detector.detect(df.iloc[:-1]).regime  # metadata only
        return Signal(
            signal="LONG", entry=entry, stop_loss=stop, take_profit=take_profit,
            confidence=min((float(self.params["rsi_entry"]) - prev_rsi) / float(self.params["rsi_entry"]), 1.0),
            regime=regime,
            reason=(f"RSI(2) {prev_rsi:.1f} < {self.params['rsi_entry']:.0f} on the completed bar; "
                    f"enter next-bar-open {entry:.2f}, {pct:.0%} catastrophe stop, "
                    f"exit on RSI(2) > {self.params['rsi_exit']:.0f} or {self.params['max_hold_days']}-day hold."),
            metadata={
                "rsi2": prev_rsi,
                "risk_per_unit": entry - stop,
                "size_multiplier": float(self.params["size_multiplier"]),
            },
        )

    # --- management: RSI recovery, else time stop ---------------------

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        close = float(df.iloc[-1]["close"])
        rsi_now = float(self._rsi_frame(df)["rsi"].to_numpy()[-1])
        if np.isfinite(rsi_now) and rsi_now > float(self.params["rsi_exit"]):
            return ExitAction.exit(close, EXIT_REVERSION)
        if position.bars_held >= int(self.params["max_hold_days"]):
            return ExitAction.exit(close, EXIT_TIME_STOP)
        return None
