"""Volatility Squeeze / Expansion — daily. Epoch C candidate 1.

**Pre-registered hypothesis** (research/hypotheses/volatility_squeeze_epoch_c.yaml,
CEO-authorized 2026-08-28). Volatility clustering — the autocorrelation of
squared returns — is a structural property of markets, not an arbitrage a
single trader competes away. A multi-day *compression* of realized
volatility (normalized Bollinger-band width sitting at or below a low
percentile of the instrument's own trailing width distribution for
``min_squeeze_days`` consecutive daily bars) does not persist; it resolves
into an *expansion*. This strategy enters on the **close-confirmed break**
of the compressed band, at the **next bar's open**, and rides the initial
expansion. The strong claim is the regime transition (compression begets
expansion); the weaker, explicitly falsifiable add-on is that the first
break's direction persists for a few days.

**Two separable parts, per the CEO directive:**
1. *Volatility-compression/expansion detection* — the ``bb_width_pct`` (rolling
   percentile of normalized Bollinger width) sitting ``<= squeeze_percentile``
   for ``min_squeeze_days`` bars, then widening. This half carries no
   direction.
2. *Directional trigger* — the sign of the close-confirmed break: a completed
   daily close **above** the upper band is LONG, **below** the lower band is
   SHORT. Direction is taken from which side the pent-up move actually broke,
   not predicted from a chart shape.

**Why this is not ORB v2.** ORB is a *time-of-day* opening-range momentum
claim on 5-minute bars — one trade per day, entry keyed to a fixed clock
window, mandatory 15:10 same-day exit, volume/gap/prior-day filters. This is
a *volatility-regime-transition* claim on **daily** bars — entry keyed to a
statistical state (a percentile of the instrument's own recent width),
holding **multiple days**, exits on an ATR stop/target, a time stop, or the
width percentile falling back into the squeeze. Different mechanism,
information set, timeframe, holding period, and trigger structure. The only
overlap is the generic notion "a range breaks" and the shared false-breakout
failure mode — managed here by the multi-day compression precondition and
the close-confirmation, not by copying ORB's filters.

**No lookahead.** Every entry condition is read from *completed* bars
(``df.iloc[:-1]``); the last row of ``df`` is the currently-forming bar and
its only use is its ``open``, which is the prospective fill price (known at
bar open). Indicators are strictly causal — ``.rolling(window)`` and Wilder's
``.ewm(adjust=False)`` only ever look backward — so ``precompute()`` over the
whole range is provably equal to recomputing per growing slice (proven in
tests/test_volatility_squeeze.py::test_precompute_matches_fresh_compute_at_every_row).

**Exit-price convention.** ``manage_position`` decides the time stop and the
volatility-recompression exit from ``df.iloc[-1]`` and exits at that bar's
close — the same (flagged, mildly optimistic) convention
``post_selloff_reversion`` already uses; the ATR stop/target ride the
execution layer's built-in intrabar check via ``Signal.stop_loss`` /
``Signal.take_profit`` and are evaluated before this method runs.
"""
from __future__ import annotations

import logging
from typing import Any, Final

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal
from strategies.regime_detector import RegimeDetector, bollinger_width, wilder_atr

logger = logging.getLogger(__name__)

#: Exit reasons this strategy records (beyond the execution layer's stop/target labels).
EXIT_TIME_STOP: Final[str] = "TIME_STOP"
EXIT_RECOMPRESSION: Final[str] = "RECOMPRESSION"

#: Pre-registered defaults - see research/hypotheses/volatility_squeeze_epoch_c.yaml.
#: Every value defers to an existing repo default/constant except
#: min_squeeze_days (one trading week). None is derived from historical P&L.
_DEFAULTS: Final[dict[str, Any]] = {
    "bb_period": 20,            # Bollinger's textbook default; bollinger_width() default
    "bb_std": 2.0,             # Bollinger's textbook default; bollinger_width() default
    "percentile_window": 100,   # = regime_detector.DEFAULT_PERCENTILE_WINDOW
    "squeeze_percentile": 25.0, # = config.settings.BB_SQUEEZE_PERCENTILE (bottom quartile)
    "min_squeeze_days": 5,      # one trading week - the only genuinely new number
    "atr_period": 14,           # Wilder's default, used repo-wide
    "atr_stop_mult": 1.5,       # = swing_ema's atr_stop_mult default
    "atr_target_mult": 2.0,     # = swing_ema's atr_target_mult default
    "max_hold_days": 10,        # = swing_ema's max_hold_bars default
}


def _rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    """Percentile rank (0-100) of each value against the trailing ``window``
    values ending at that bar - a causal, per-bar version of
    ``regime_detector.percentile_rank``. Window ``[t-window+1, t]``; the rank
    is ``(w <= w[-1]).mean() * 100``. Never looks forward."""
    def _rank(w: np.ndarray) -> float:
        return float((w <= w[-1]).mean() * 100.0)

    return series.rolling(window, min_periods=window).apply(_rank, raw=True)


class VolatilitySqueezeStrategy(BaseStrategy):
    """Daily Bollinger-width squeeze, close-confirmed band break, next-open entry.

    Args:
        symbol: Instrument (naming only; the logic is symbol-agnostic).
        params: Overrides for any tunable parameter. Recognised keys:
            ``bb_period``, ``bb_std``, ``percentile_window``,
            ``squeeze_percentile``, ``min_squeeze_days``, ``atr_period``,
            ``atr_stop_mult``, ``atr_target_mult``, ``max_hold_days``.
        regime_detector: Injectable; tags the entry Signal with the market
            regime for evidence only - never read by any decision here.
    """

    #: Held across days; manages its own time-stop / recompression exit.
    intraday: bool = False
    manages_exits: bool = True

    def __init__(
        self,
        symbol: str = "NIFTY",
        params: dict[str, Any] | None = None,
        regime_detector: RegimeDetector | None = None,
    ) -> None:
        merged: dict[str, Any] = {**_DEFAULTS, **(params or {})}
        super().__init__(name=f"VolatilitySqueeze[{symbol.upper()}]", params=merged)
        self.symbol = symbol.upper()
        self.regime_detector = regime_detector or RegimeDetector()
        #: Timestamp of the completed breakout bar we last entered on - so a
        #: single squeeze episode arms at most one entry (defence-in-depth;
        #: the engine already won't call generate_signal while in a position).
        self._last_entry_breakout_ts: Any = None
        #: Set by precompute() - full-range indicators, computed once.
        self._cached_indicators: pd.DataFrame | None = None

    def reset(self) -> None:
        """Clear per-run state so one instance can be reused across backtests
        (matches swing_ema_crossover's reset())."""
        self._last_entry_breakout_ts = None
        self._cached_indicators = None

    @property
    def min_bars(self) -> int:
        """Warm-up: ``bb_width_pct`` is the slowest column - it needs
        ``bb_period`` bars to form a width, then ``percentile_window`` widths
        to rank - plus the squeeze streak, the breakout bar, and the forming
        entry bar. (The NaN guard in generate_signal still WAITs until every
        column is actually warm, so this is a floor, not the whole story.)"""
        return (
            int(self.params["bb_period"])
            + int(self.params["percentile_window"])
            + int(self.params["min_squeeze_days"])
            + 2
        )

    # --- Indicators ---------------------------------------------------------

    def precompute(self, full_df: pd.DataFrame) -> None:
        """Compute the Bollinger band/width, its rolling percentile, and ATR
        once over the whole backtest range. Safe: every input is strictly
        causal (``.rolling(window)`` looks back ``window`` rows; Wilder's ATR
        is a pure forward ``.ewm(adjust=False)`` recursion from row 0), so a
        value read here at row i equals ``_indicators`` called fresh on
        ``df.iloc[:i+1]`` - proven in
        tests/test_volatility_squeeze.py, not just asserted."""
        self._cached_indicators = self._compute_indicators(full_df)

    def _indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach indicator columns to a copy of ``df``. Returns the cached
        full-range computation's matching prefix when one exists and its
        first / midpoint / last timestamps and close prices all match ``df``
        exactly (three points, not two - two different series can share both
        endpoints); otherwise computes fresh, exactly as before precompute()
        existed. Never trusts the cache unchecked."""
        cache = self._cached_indicators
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
        return self._compute_indicators(df)

    def _compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """The original, always-correct computation. ``_indicators`` is the
        only caller that decides whether to use this or the cache."""
        out = df.copy()
        period = int(self.params["bb_period"])
        std_devs = float(self.params["bb_std"])

        middle = out["close"].rolling(period).mean()
        deviation = out["close"].rolling(period).std(ddof=0)
        out["bb_upper"] = middle + std_devs * deviation
        out["bb_lower"] = middle - std_devs * deviation
        out["bb_width"] = bollinger_width(out, period=period, std_devs=std_devs)
        out["bb_width_pct"] = _rolling_percentile(
            out["bb_width"], int(self.params["percentile_window"])
        )
        out["atr"] = wilder_atr(out, int(self.params["atr_period"]))
        return out

    # --- Entry -----------------------------------------------------------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Enter on a close-confirmed break of a multi-day compressed band.

        The squeeze streak and the breakout close are read from completed
        bars (``df.iloc[:-1]``); ``df.iloc[-1]``'s only use is its ``open``,
        the prospective fill. No lookahead.

        Args:
            df: OHLCV candles ascending by timestamp; the last row is the
                currently-forming bar.

        Returns:
            A LONG/SHORT signal entering at the current bar's open, or WAIT.
        """
        error = self.validate_data(df)
        if error:
            return Signal.wait(error)

        data = self._indicators(df)
        signal_data = data.iloc[:-1]              # completed bars only
        breakout = signal_data.iloc[-1]           # the bar whose close must confirm the break
        entry_open = float(df.iloc[-1]["open"])   # the forming bar's open = the fill price

        squeeze_pct = float(self.params["squeeze_percentile"])
        min_days = int(self.params["min_squeeze_days"])

        width_pct = float(breakout["bb_width_pct"])
        upper = float(breakout["bb_upper"])
        lower = float(breakout["bb_lower"])
        atr = float(breakout["atr"])
        close = float(breakout["close"])

        if any(np.isnan(v) for v in (width_pct, upper, lower, atr)):
            return Signal.wait("Indicators not warmed up yet.")

        # (1) multi-day COMPRESSION: the `min_days` completed bars immediately
        #     BEFORE the breakout bar were all in the squeeze.
        prior = signal_data["bb_width_pct"].iloc[-(min_days + 1):-1]
        if len(prior) < min_days or prior.isna().any():
            return Signal.wait("Not enough completed bars to measure a squeeze streak.")
        if not (prior <= squeeze_pct).all():
            return Signal.wait(
                f"No multi-day squeeze: Bollinger-width percentile was not <= {squeeze_pct:.0f} "
                f"for {min_days} consecutive bars before the break "
                f"(worst in the streak: {prior.max():.0f})."
            )

        # (2) close-confirmed EXPANSION and its direction.
        if close > upper:
            direction = "LONG"
        elif close < lower:
            direction = "SHORT"
        else:
            return Signal.wait(
                f"Breakout bar close {close:.2f} did not close beyond the band "
                f"[{lower:.2f}, {upper:.2f}]."
            )

        if atr <= 0:
            return Signal.wait("ATR is zero; cannot size risk.")

        breakout_ts = breakout["timestamp"]
        if self._last_entry_breakout_ts is not None and breakout_ts <= self._last_entry_breakout_ts:
            return Signal.wait("Already entered on this squeeze episode.")

        self._last_entry_breakout_ts = breakout_ts
        # Regime as of the last completed bar - metadata only, feeds no branch above.
        regime = self.regime_detector.detect(signal_data).regime
        return self._build_signal(direction, entry_open, atr, width_pct, lower, upper, regime)

    def _build_signal(
        self, direction: str, entry: float, atr: float, width_pct: float,
        lower: float, upper: float, regime: str | None,
    ) -> Signal:
        stop_mult = float(self.params["atr_stop_mult"])
        target_mult = float(self.params["atr_target_mult"])
        if direction == "LONG":
            stop_loss = entry - stop_mult * atr
            take_profit = entry + target_mult * atr
        else:
            stop_loss = entry + stop_mult * atr
            take_profit = entry - target_mult * atr

        signal = Signal(
            signal=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=min((float(self.params["squeeze_percentile"]) - width_pct)
                           / max(float(self.params["squeeze_percentile"]), 1.0), 1.0)
            if width_pct <= float(self.params["squeeze_percentile"]) else 0.3,
            regime=regime,
            reason=(
                f"{direction} squeeze-expansion: width percentile back to {width_pct:.0f} on the "
                f"break of band [{lower:.2f}, {upper:.2f}]; entering at {entry:.2f}, "
                f"stop {stop_loss:.2f} ({stop_mult:g}xATR), target {take_profit:.2f} "
                f"({target_mult:g}xATR)."
            ),
            metadata={
                "atr": atr,
                "bb_width_pct": width_pct,
                "bb_upper": upper,
                "bb_lower": lower,
                "risk_per_unit": abs(entry - stop_loss),
            },
        )
        self.logger.info(
            "Signal | %s %s @ %.2f | SL %.2f | TP %.2f | widthpct %.0f",
            self.symbol, direction, entry, stop_loss, take_profit, width_pct,
        )
        return signal

    # --- Management -------------------------------------------------------

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        """Time stop at ``max_hold_days``, else exit if the Bollinger-width
        percentile has fallen back into the squeeze (the expansion is spent).
        The ATR stop/target are handled by the execution layer's intrabar
        check before this runs.

        Args:
            position: Snapshot of the open position.
            df: Candles up to and including the current bar.

        Returns:
            An :class:`ExitAction`, or None to hold.
        """
        if position.bars_held >= int(self.params["max_hold_days"]):
            return ExitAction.exit(float(df.iloc[-1]["close"]), EXIT_TIME_STOP)

        data = self._indicators(df)
        width_pct = float(data["bb_width_pct"].iloc[-1])
        if not np.isnan(width_pct) and width_pct <= float(self.params["squeeze_percentile"]):
            return ExitAction.exit(float(df.iloc[-1]["close"]), EXIT_RECOMPRESSION)
        return None
