"""Post-selloff mean reversion ("buy the flow-floor bounce") — daily, delivery.

A positional, not intraday, strategy: buy NIFTY (as a proxy for NIFTYBEES —
see below) after a statistically extreme one-day selloff, on the bet that
forced/flow-driven selling exhausts itself faster than the underlying trend
reverses. Runs on daily bars, holds a handful of days, and is meant to be
tested against **delivery** costs (``backtesting.cost_model.DeliveryCostModel``)
rather than the intraday round-trip — a completely different cost regime this
project's other daily strategy (``swing_ema``) was never evaluated against.

**Signal.** Each day's return gets a z-score against the trailing 100-day
return distribution — but that baseline is built from ``returns.shift(1)``,
i.e. computed over ``[t-100, t-1]``, *before* today's own return enters the
window. This is the one property this strategy cannot get wrong: if today's
own return could shift its own baseline, an extreme day would partially
normalise itself away, understating how extreme it really was. Enter LONG
when that z-score is <= ``z_threshold`` (default -2.0) AND today's close is
still above its 200-day SMA (bull-regime gate — the reversion bet is "flow,
not trend break").

**Exit**, checked in this exact precedence every bar the position is open —
stop beats reversion beats time:
1. Hard stop at ``hard_stop_pct`` (default 3%) below entry. Modeled via the
   ordinary ``Signal.stop_loss`` field, checked by the execution layer's
   built-in intrabar stop check (pessimistic, against the day's low) *before*
   this strategy's own ``manage_position`` ever runs for that bar — so the
   precedence is enforced by the engine's own step order, not by extra code
   here.
2. Reversion: first close >= entry price.
3. Time stop: ``max_hold_days`` (default 4) trading days.

**Entry/exit price convention.** Unlike ``swing_ema`` (which confirms on a
prior close and enters at the *next* bar's open, to avoid a same-bar-close
fill it can't realistically get), this strategy's signal and its entry are
both anchored to the SAME bar's close — the spec frames the whole strategy in
terms of ``close[t]`` ("z-score <= -2.0 AND close >= 200-DMA", exit on "first
close >= entry price"). A same-bar close fill is not lookahead here: at the
moment this bar is evaluated the backtester has already seen this bar's own
OHLC (``df.iloc[:index+1]`` includes it), and the strategy never looks at any
*later* bar to decide. It IS optimistic in the sense that no real order fills
at the exact final tick before close — in practice this is what a
Market-on-Close order approximates, and NIFTYBEES is liquid enough for that to
be a reasonable (if not perfect) assumption. Flagged rather than hidden.

**Index-as-ETF-proxy.** The spec names NIFTYBEES as the traded instrument but
NIFTY (``^NSEI``) as the signal source. This backtest trades ``^NSEI``
directly for both signal and fills — Yahoo's own NIFTYBEES series has far
less history, and this project already treats the index as the tradeable
proxy for backtesting purposes elsewhere (see ``RiskManager.round_to_lots``'s
docstring). NIFTYBEES tracks NIFTY closely (expense ratio ~0.10%/year,
small tracking error) so this is a standard, explicitly-flagged
simplification — not a hidden one.

**Tranches and sizing — a genuine architecture mismatch, flagged rather than
faked.** The spec wants up to 2 concurrent tranches (30% of equity each, 60%
aggregate cap), i.e. the ability to average in on further weakness while a
position from an earlier -2 z-score day is still open. This project's shared
backtest engine (``BacktestEngine``/``PaperTrader``) is single-position-per-
symbol: it does not call ``generate_signal`` again for a symbol while a
position is open (see the engine's main loop), so a genuine second concurrent
tranche cannot be modeled without a bespoke multi-position loop (the kind
``pairs_trading.py`` needed for a similar reason). Building that loop for one
strategy's sizing detail was judged not worth it here. Instead: this strategy
trades **one tranche at a time**, sized via ``Signal.metadata["size_multiplier"]``
computed so the *single* tranche lands at exactly the spec's per-tranche size
(30% of equity notional) despite this engine sizing positions by RISK (stop
distance), not by notional fraction — see ``_equity_fraction_multiplier``
below for the derivation. What is NOT modeled: adding a second 30% tranche if
the selloff deepens further while the first is still open. Reported metrics
below reflect single-tranche behaviour only.
"""

from __future__ import annotations

import logging
from typing import Any, Final

import numpy as np
import pandas as pd

from config.settings import RISK_PER_TRADE_PCT
from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal
from strategies.regime_detector import RegimeDetector

logger = logging.getLogger(__name__)

#: Exit reasons this strategy records (beyond the trader's stop label).
EXIT_REVERSION: Final[str] = "REVERSION"
EXIT_TIME_STOP: Final[str] = "TIME_STOP"


def _equity_fraction_multiplier(equity_fraction: float, hard_stop_pct: float) -> float:
    """The ``size_multiplier`` that turns this project's risk-based sizing into
    an exact notional-equity-fraction position.

    ``RiskManager.position_size`` sizes so a stop-out costs exactly
    ``RISK_PER_TRADE_PCT`` of capital: ``quantity = (capital * risk_pct/100) /
    stop_distance``, where ``stop_distance = hard_stop_pct * entry``. Solving
    for the multiplier that turns that into ``quantity = equity_fraction *
    capital / entry`` (a fixed % of equity, sizing-independent of capital and
    entry, since both cancel):

        multiplier = equity_fraction * hard_stop_pct * (100 / RISK_PER_TRADE_PCT)

    At the defaults (1% risk per trade, 3% stop, 30% target fraction) this is
    exactly 0.9 — the risk-based baseline naturally sizes to ~33.3% of equity
    at a 3% stop, and 0.9x brings that to exactly 30%.

    Args:
        equity_fraction: Target fraction of equity for this one tranche.
        hard_stop_pct: The stop distance as a fraction of entry.

    Returns:
        The multiplier to place in ``Signal.metadata["size_multiplier"]``.
    """
    return equity_fraction * hard_stop_pct * (100.0 / RISK_PER_TRADE_PCT)


class PostSelloffReversionStrategy(BaseStrategy):
    """Daily z-score mean reversion after a statistically extreme selloff, LONG only.

    Args:
        symbol: Instrument (used only for naming; the logic is symbol-agnostic).
        params: Overrides for any tunable parameter. Recognised keys:
            ``z_lookback`` (default 100), ``z_threshold`` (default -2.0),
            ``sma_period`` (default 200), ``hard_stop_pct`` (default 0.03),
            ``max_hold_days`` (default 4), ``tranche_equity_fraction``
            (default 0.30, see the module docstring on tranches).
    """

    #: Held across days; manages its own stop-precedence/reversion/time-stop exit.
    intraday: bool = False
    manages_exits: bool = True

    def __init__(
        self,
        symbol: str = "NIFTY",
        params: dict[str, Any] | None = None,
        regime_detector: RegimeDetector | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "z_lookback": 100,
            "z_threshold": -2.0,
            "sma_period": 200,
            "hard_stop_pct": 0.03,
            "max_hold_days": 4,
            "tranche_equity_fraction": 0.30,
        }
        defaults.update(params or {})
        super().__init__(name=f"PostSelloffReversion[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        #: Tags the entry signal with the market regime, for evidence only —
        #: never read by any decision branch here. Injectable for testing.
        self.regime_detector = regime_detector or RegimeDetector()
        #: Set by precompute() — the full range's indicators, computed once.
        #: See _indicators()'s cache-hit guard for the equivalence argument.
        self._cached_indicators: pd.DataFrame | None = None

    @property
    def min_bars(self) -> int:
        """Warm-up: ``max(sma_period, z_lookback) + 1``, per the spec."""
        return max(int(self.params["sma_period"]), int(self.params["z_lookback"])) + 1

    # --- Indicators ------------------------------------------------------------

    def precompute(self, full_df: pd.DataFrame) -> None:
        """Compute the z-score/200-DMA columns once over the whole backtest
        range.

        Safe because every input here is strictly causal: ``pct_change()``
        and ``shift(1)`` only ever look one row back, and ``.rolling(window)``
        only looks back ``window`` rows — never a future row. A value read
        from this full-range computation at row i is therefore mathematically
        identical to calling ``_indicators`` fresh on ``df.iloc[:i+1]`` alone
        — proven in
        tests/test_backtest_engine.py::TestPostSelloffReversionPrecomputeEquivalence,
        not just asserted here.
        """
        self._cached_indicators = self._compute_indicators(full_df)

    def _indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attach the z-score and 200-DMA columns to a copy of ``df``.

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
        caller that should ever decide whether to use this or the cache.

        The baseline mean/std for the z-score are computed on
        ``daily_return.shift(1)`` — i.e. over ``[t-lookback, t-1]`` — so
        today's own return never contributes to its own baseline. This is
        proven (not just asserted) by
        ``tests/test_post_selloff_reversion.py::TestNoLookahead``, which shows
        that mutating today's own return leaves the baseline mean/std at row
        t unchanged.
        """
        out = df.copy()
        lookback = int(self.params["z_lookback"])
        out["daily_return"] = out["close"].pct_change()

        baseline = out["daily_return"].shift(1)  # excludes today's own return
        out["baseline_mean"] = baseline.rolling(lookback).mean()
        out["baseline_std"] = baseline.rolling(lookback).std()
        with np.errstate(divide="ignore", invalid="ignore"):
            out["z_score"] = (out["daily_return"] - out["baseline_mean"]) / out["baseline_std"]

        out["sma"] = out["close"].rolling(int(self.params["sma_period"])).mean()
        return out

    # --- Entry -------------------------------------------------------------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Enter LONG on an extreme selloff day that's still above its 200-DMA.

        Args:
            df: OHLCV candles ascending by timestamp; the last row is today —
                today's own close is both the signal input and the entry price
                (see the module docstring on the same-bar-close convention).

        Returns:
            A LONG signal entering at today's close, or WAIT.
        """
        error = self.validate_data(df)
        if error:
            return Signal.wait(error)

        data = self._indicators(df)
        today = data.iloc[-1]

        z = float(today["z_score"])
        std = float(today["baseline_std"])
        sma = float(today["sma"])
        close = float(today["close"])

        if np.isnan(sma):
            return Signal.wait("Indicators not warmed up yet.")
        if not np.isfinite(std) or std == 0 or np.isnan(std):
            return Signal.wait("Return baseline has zero or degenerate variance; cannot z-score.")
        if np.isnan(z):
            return Signal.wait("Indicators not warmed up yet.")

        if z > float(self.params["z_threshold"]):
            return Signal.wait(f"z-score {z:.2f} above threshold {self.params['z_threshold']:.2f}.")
        if close < sma:
            return Signal.wait(f"Close {close:.2f} below 200-DMA {sma:.2f}; regime gate blocks entry.")

        # Metadata only — doesn't feed any decision above.
        regime = self.regime_detector.detect(df).regime
        return self._build_signal(close, z, sma, regime)

    def _build_signal(self, entry: float, z: float, sma: float, regime: str | None = None) -> Signal:
        """Assemble the entry signal: 3% hard stop, no real fixed target."""
        hard_stop_pct = float(self.params["hard_stop_pct"])
        stop_loss = entry * (1.0 - hard_stop_pct)
        # No fixed target -- the real target is "first close >= entry", a
        # close-based check `manage_position` implements. This placeholder is
        # far enough away it can never bind against the built-in intrabar
        # high check (see PaperTrader.check_exit).
        take_profit = entry * (1.0 + 100 * hard_stop_pct)

        multiplier = _equity_fraction_multiplier(
            float(self.params["tranche_equity_fraction"]), hard_stop_pct
        )

        signal = Signal(
            signal="LONG",
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=min(abs(z) / 4.0, 1.0),
            regime=regime,
            reason=(
                f"z-score {z:.2f} <= {self.params['z_threshold']:.2f} with close {entry:.2f} "
                f"above 200-DMA {sma:.2f}; entering at {entry:.2f}, stop {stop_loss:.2f} "
                f"({hard_stop_pct:.0%}), first close >= entry exits."
            ),
            metadata={
                "z_score": z,
                "sma": sma,
                "risk_per_unit": entry - stop_loss,
                "size_multiplier": multiplier,
            },
        )
        self.logger.info(
            "Signal | %s LONG @ %.2f | SL %.2f | z %.2f | multiplier %.2f",
            self.symbol, entry, stop_loss, z, multiplier,
        )
        return signal

    # --- Management ----------------------------------------------------------

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        """Reversion exit (close >= entry), else time-stop at ``max_hold_days``.

        Only called when the built-in intrabar stop check has NOT already
        closed the position this bar — that engine step order is what gives
        "stop beats reversion beats time-stop" for free, without this method
        needing to re-check the stop itself.

        Args:
            position: Snapshot of the open position.
            df: Candles up to and including the current bar.

        Returns:
            An :class:`ExitAction`, or None to hold.
        """
        close = float(df.iloc[-1]["close"])

        if close >= position.entry:
            return ExitAction.exit(close, EXIT_REVERSION)
        if position.bars_held >= int(self.params["max_hold_days"]):
            return ExitAction.exit(close, EXIT_TIME_STOP)
        return None
