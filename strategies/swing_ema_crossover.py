"""EMA crossover swing strategy for Indian markets (daily timeframe).

Built to be *validated*, not just run. Intraday strategies on this project are
starved of data — Yahoo gives only ~59 days of 5-minute candles, a few dozen
trades at most. Daily candles go back years, so a daily swing strategy can
actually accumulate enough trades to say something.

The idea is a classic trend-following crossover:

* **Entry.** The fast EMA (9) crosses the slow EMA (21). We take the trade when
  the close is on the right side of *both* EMAs and ADX(14) confirms a real trend
  (>20), not chop. Entry is the **next** day's open — the setup is confirmed on a
  prior close, so a bar-close backtest never fills on a price it couldn't have
  seen.

  **A deliberate, flagged deviation from a literal reading of the spec:** ADX
  *lags* the cross. On NIFTY's daily data the median ADX *at* a golden/death cross
  is ~15 — so requiring ADX>20 on the exact cross bar admits almost no trades (1
  in a year), which is useless for the validation this strategy exists to enable.
  Instead we look for the cross, then enter on the first bar within
  ``confirm_window`` days (default 5) where ADX has risen above the threshold and
  the other filters hold. This honours the rule's *intent* — "confirm the trend
  before entering" — rather than its most literal timing. Set ``confirm_window=1``
  to recover the strict cross-bar-only behaviour.
* **Stop.** 1.5 x ATR(14) from entry. Volatility-scaled, so a quiet instrument
  gets a tight stop and a wild one gets room.
* **Target.** 2 x ATR(14), i.e. ~1.33R.
* **Management** (via :meth:`manage_position`, which the backtester and scanner
  call each bar):
  - once the trade is +1R, trail the stop to the 21-EMA;
  - if the fast EMA crosses back through the slow EMA, exit immediately;
  - exit after 10 trading days regardless.
* **Filters.** RSI(14) must sit between 30 and 70 (don't chase the exhausted end
  of a move), and the signal day must not be a doji (body < 20% of range —
  indecision, not a trend turn).

This strategy holds across days (``intraday = False``) and manages its own stop
(``manages_exits = True``, which disables the execution layer's R-ratchet so it
doesn't fight the EMA trail). It extends :class:`BaseStrategy` and runs on the
existing backtester, cost model, and risk manager unchanged.
"""

from __future__ import annotations

import logging
from typing import Any, Final

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal
from strategies.regime_detector import RegimeDetector, wilder_adx, wilder_atr

logger = logging.getLogger(__name__)

#: Exit reasons this strategy records (beyond the trader's stop/target labels).
EXIT_REVERSAL: Final[str] = "EMA_REVERSAL"
EXIT_MAX_HOLD: Final[str] = "MAX_HOLD"


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average.

    Args:
        series: Price series (typically close).
        period: EMA span.

    Returns:
        The EMA, aligned to ``series``.
    """
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing.

    Args:
        series: Price series (typically close).
        period: Lookback.

    Returns:
        RSI in 0-100, aligned to ``series``.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + rs)
    # When there are no losses at all, RSI is 100 by definition.
    rsi = rsi.where(avg_loss != 0, 100.0)
    return rsi


class SwingEmaCrossoverStrategy(BaseStrategy):
    """Daily EMA(9/21) crossover with ADX/RSI filters and ATR-based risk.

    Args:
        symbol: Instrument (used only for naming; the logic is symbol-agnostic).
        params: Overrides for any tunable parameter. Recognised keys:
            ``fast_ema``, ``slow_ema``, ``adx_period``, ``adx_threshold``,
            ``atr_period``, ``atr_stop_mult``, ``atr_target_mult``, ``rsi_period``,
            ``rsi_low``, ``rsi_high``, ``doji_body_ratio``, ``max_hold_bars``,
            ``trail_after_r``, ``size_multiplier``.
    """

    #: Swing trades are held across days and self-manage their exits.
    intraday: bool = False
    manages_exits: bool = True

    def __init__(
        self,
        symbol: str = "NIFTY",
        params: dict[str, Any] | None = None,
        regime_detector: RegimeDetector | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "fast_ema": 9,
            "slow_ema": 21,
            "adx_period": 14,
            "adx_threshold": 20.0,
            "atr_period": 14,
            "atr_stop_mult": 1.5,
            "atr_target_mult": 2.0,
            "rsi_period": 14,
            "rsi_low": 30.0,
            "rsi_high": 70.0,
            "doji_body_ratio": 0.20,  # body < 20% of range = doji, skip
            "max_hold_bars": 10,      # trading days
            "trail_after_r": 1.0,     # start trailing the 21-EMA at +1R
            # Days after a cross within which ADX may confirm the trend and we
            # still enter. 1 = strict "ADX>20 on the cross bar" (admits ~1
            # trade/year because ADX lags the cross); the default gives ADX a few
            # days to ramp. See the module docstring.
            "confirm_window": 5,
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})

        super().__init__(name=f"SwingEMA[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        # One trade per cross: the timestamp of the cross we last entered on.
        self._last_traded_cross: Any = None
        #: Tags the entry signal with the market regime, for evidence only —
        #: never read by any decision branch here. Injectable for testing.
        self.regime_detector = regime_detector or RegimeDetector()
        #: Set by precompute() — the full range's indicators, computed once.
        #: See _indicators()'s cache-hit guard for the equivalence argument.
        self._cached_indicators: pd.DataFrame | None = None

    @property
    def min_bars(self) -> int:
        """Bars needed to warm up the slowest indicator plus a cross lookback."""
        return int(self.params["slow_ema"]) + int(self.params["adx_period"]) * 2 + 5

    # --- Indicators ----------------------------------------------------------

    def precompute(self, full_df: pd.DataFrame) -> None:
        """Compute EMA/ADX/ATR/RSI once over the whole backtest range.

        Safe because every one of these is strictly causal: ``ema``/Wilder's
        ADX/ATR/RSI use ``.ewm(adjust=False)`` (a pure forward recursion from
        row 0 — the value at row i depends only on rows 0..i, never a
        row j>i). A value read from this full-range computation at row i is
        therefore mathematically identical to calling ``_indicators`` fresh
        on ``df.iloc[:i+1]`` alone — proven in
        tests/test_backtest_engine.py::TestSwingEmaPrecomputeEquivalence,
        not just asserted here.
        """
        self._cached_indicators = self._compute_indicators(full_df)

    def _indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach EMA/ADX/ATR/RSI columns to a copy of ``df``.

        Returns the cached full-range computation's matching prefix when one
        exists and its boundary AND midpoint timestamps and close prices all
        match ``df`` exactly (proof this really is a prefix of what was
        cached, not just a same-length or same-boundary coincidence — checked
        at three points, not two, since two different price series could in
        principle share both endpoints) — otherwise computes fresh, exactly
        as before precompute() existed. Never trusts the cache without
        checking.
        """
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
        """The original, unchanged computation — always correct, if slower
        when called repeatedly on a growing slice. _indicators() is the only
        caller that should ever decide whether to use this or the cache."""
        out = df.copy()
        out["ema_fast"] = ema(out["close"], int(self.params["fast_ema"]))
        out["ema_slow"] = ema(out["close"], int(self.params["slow_ema"]))
        out["adx"] = wilder_adx(out, int(self.params["adx_period"]))
        out["atr"] = wilder_atr(out, int(self.params["atr_period"]))
        out["rsi"] = wilder_rsi(out["close"], int(self.params["rsi_period"]))
        return out

    @staticmethod
    def _is_doji(bar: pd.Series, max_body_ratio: float) -> bool:
        """True if the candle's body is a small fraction of its range."""
        rng = float(bar["high"]) - float(bar["low"])
        if rng <= 0:
            return True
        body = abs(float(bar["close"]) - float(bar["open"]))
        return (body / rng) < max_body_ratio

    # --- Entry ---------------------------------------------------------------

    def _recent_cross(self, data: pd.DataFrame, window: int) -> tuple[int, str, Any] | None:
        """Find the most recent EMA cross within ``window`` bars of the last row.

        Args:
            data: Candles with ``ema_fast``/``ema_slow`` columns; the last row is
                the signal bar (the most recent completed bar).
            window: How many bars back to look for the cross.

        Returns:
            ``(bars_since_cross, direction, cross_timestamp)`` for the most recent
            cross, or None if there was none in the window.
        """
        diff = (data["ema_fast"] - data["ema_slow"]).to_numpy()
        ts = data["timestamp"].to_numpy()
        last = len(data) - 1
        for back in range(window):
            i = last - back  # candidate bar where the sign became current
            if i - 1 < 0:
                break
            now, prev = diff[i], diff[i - 1]
            if np.isnan(now) or np.isnan(prev):
                continue
            if prev <= 0 < now:
                return back, "LONG", ts[i]
            if prev >= 0 > now:
                return back, "SHORT", ts[i]
        return None

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Enter when a recent EMA cross has been confirmed by ADX and filters.

        The cross and every confirmation are read from completed bars up to the
        signal bar (``df.iloc[-2]``); entry is the current bar's open. Indicators
        never use the current bar's OHLC, so there is no lookahead.

        A cross arms a trade for up to ``confirm_window`` days; we enter on the
        first of those days on which ADX has confirmed the trend and the other
        filters hold. Only one entry per cross.

        Args:
            df: OHLCV candles ascending by timestamp; the last row is the current
                bar (its open is the prospective entry).

        Returns:
            A LONG/SHORT signal entering at the current bar's open, or WAIT.
        """
        error = self.validate_data(df)
        if error:
            return Signal.wait(error)

        data = self._indicators(df)
        signal_data = data.iloc[:-1]  # completed bars only; last row = signal bar
        signal_bar = signal_data.iloc[-1]
        entry_bar = df.iloc[-1]        # current bar; its open is the entry

        window = int(self.params["confirm_window"])
        cross = self._recent_cross(signal_data, window)
        if cross is None:
            return Signal.wait(f"No EMA cross within the last {window} day(s).")
        bars_since, direction, cross_ts = cross

        # One trade per cross.
        if self._last_traded_cross is not None and cross_ts == self._last_traded_cross:
            return Signal.wait("Already entered on this cross.")

        fast, slow = float(signal_bar["ema_fast"]), float(signal_bar["ema_slow"])
        close = float(signal_bar["close"])
        adx = float(signal_bar["adx"])
        rsi = float(signal_bar["rsi"])
        atr = float(signal_bar["atr"])
        if any(np.isnan(v) for v in (fast, slow, adx, rsi, atr)):
            return Signal.wait("Indicators not warmed up yet.")

        # The trend must still be intact (EMAs not already re-crossed) and price on
        # the right side of both.
        if direction == "LONG" and not (fast > slow and close > fast and close > slow):
            return Signal.wait("Golden cross faded before confirmation; skipping.")
        if direction == "SHORT" and not (fast < slow and close < fast and close < slow):
            return Signal.wait("Death cross faded before confirmation; skipping.")

        # Trend strength — ADX confirms the cross (may take a few days to ramp).
        if adx < float(self.params["adx_threshold"]):
            return Signal.wait(
                f"ADX {adx:.1f} below {self.params['adx_threshold']:.0f} {bars_since} day(s) after the "
                f"cross — trend unconfirmed."
            )

        # Don't chase the exhausted end of a move.
        if not (float(self.params["rsi_low"]) <= rsi <= float(self.params["rsi_high"])):
            return Signal.wait(
                f"RSI {rsi:.0f} outside [{self.params['rsi_low']:.0f}, {self.params['rsi_high']:.0f}]; "
                f"skipping an overbought/oversold entry."
            )

        # A doji signal bar is indecision, not a trend turn.
        if self._is_doji(signal_bar, float(self.params["doji_body_ratio"])):
            return Signal.wait("Signal bar was a doji (body < 20% of range); skipping.")

        if atr <= 0:
            return Signal.wait("ATR is zero; cannot size risk.")

        self._last_traded_cross = cross_ts
        # Regime as of the last completed bar (never the entry bar itself,
        # whose high/low/close aren't known yet) — metadata only, doesn't
        # feed any decision above.
        regime = self.regime_detector.detect(signal_data).regime
        return self._build_signal(direction, float(entry_bar["open"]), atr, adx, rsi, regime)

    def _build_signal(
        self, direction: str, entry: float, atr: float, adx: float, rsi: float, regime: str | None = None,
    ) -> Signal:
        """Assemble the entry signal with ATR-based stop and target."""
        stop_dist = float(self.params["atr_stop_mult"]) * atr
        target_dist = float(self.params["atr_target_mult"]) * atr

        if direction == "LONG":
            stop_loss = entry - stop_dist
            take_profit = entry + target_dist
        else:
            stop_loss = entry + stop_dist
            take_profit = entry - target_dist

        confidence = self._score(adx, rsi)
        crossed = "9-EMA crossed above 21-EMA" if direction == "LONG" else "9-EMA crossed below 21-EMA"

        signal = Signal(
            signal=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=confidence,
            regime=regime,
            reason=(
                f"{crossed} with price beyond both and ADX {adx:.0f}; entering at {entry:.2f}, "
                f"stop {float(self.params['atr_stop_mult'])}xATR ({stop_loss:.2f}), "
                f"target {float(self.params['atr_target_mult'])}xATR ({take_profit:.2f})."
            ),
            metadata={
                "atr": atr,
                "adx": adx,
                "rsi": rsi,
                "risk_per_unit": abs(entry - stop_loss),
                "size_multiplier": float(self.params["size_multiplier"]),
            },
        )
        self.logger.info(
            "Signal | %s %s @ %.2f | SL %.2f | TP %.2f | ATR %.2f ADX %.0f RSI %.0f | conf %.0f%%",
            self.symbol, direction, entry, stop_loss, take_profit, atr, adx, rsi, confidence * 100,
        )
        return signal

    def _score(self, adx: float, rsi: float) -> float:
        """Confidence from trend strength and how centred RSI is."""
        # ADX 20 -> baseline, 40+ -> strong.
        adx_component = min((adx - float(self.params["adx_threshold"])) / 20, 1.0)
        # RSI closest to 50 is the healthiest trend entry.
        rsi_centre = 1 - abs(rsi - 50) / 20
        return round(0.5 + 0.25 * max(adx_component, 0) + 0.25 * max(rsi_centre, 0), 3)

    # --- Management ----------------------------------------------------------

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        """Trail the 21-EMA past +1R, exit on reversal, and cap the hold.

        Called each bar while a position is open. Decisions use the current bar's
        close (a realistic end-of-day decision point) and act at that close for
        exits, or set a stop to be tested on the following bar.

        Args:
            position: Snapshot of the open position.
            df: Candles up to and including the current bar.

        Returns:
            An :class:`ExitAction`, or None to hold.
        """
        data = self._indicators(df)
        current = data.iloc[-1]
        close = float(current["close"])
        fast, slow = float(current["ema_fast"]), float(current["ema_slow"])

        if np.isnan(fast) or np.isnan(slow):
            return None

        # 1. Signal reversal: the fast EMA crossed back through the slow.
        if position.direction == "LONG" and fast < slow:
            return ExitAction.exit(close, EXIT_REVERSAL)
        if position.direction == "SHORT" and fast > slow:
            return ExitAction.exit(close, EXIT_REVERSAL)

        # 2. Max hold.
        if position.bars_held >= int(self.params["max_hold_bars"]):
            return ExitAction.exit(close, EXIT_MAX_HOLD)

        # 3. Once at +trail_after_r, trail the stop to the 21-EMA.
        if position.r_multiple(close) >= float(self.params["trail_after_r"]):
            if position.direction == "LONG" and slow > position.stop_loss:
                return ExitAction.set_stop(slow)
            if position.direction == "SHORT" and slow < position.stop_loss:
                return ExitAction.set_stop(slow)

        return None

    def reset(self) -> None:
        """Clear the one-trade-per-cross state (mainly for tests)."""
        self._last_traded_cross = None
        self._cached_indicators = None
