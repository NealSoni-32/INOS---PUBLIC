"""Turn-of-month flow seasonality — daily, delivery.

The "turn-of-month effect" is one of the better-replicated calendar anomalies
in equity indices: returns cluster around month-end/month-start, plausibly
from pension/SIP/payroll flows landing on a fixed calendar schedule rather
than any technical signal. This strategy buys NIFTY (as a proxy for
NIFTYBEES — see ``post_selloff_reversion.py``'s docstring for why) at the
close of the last trading day of the month and exits at the close of the 3rd
trading day of the next month. Runs on daily bars, evaluated against
**delivery** costs.

**No lookahead, without a one-day fill delay.** "Last trading day of the
month" is, by construction, only confirmable in hindsight (you only know
today was the last one once tomorrow turns out to belong to a new month) —
UNLESS the trading calendar itself is treated as advance public knowledge,
which it is: NSE publishes its holiday calendar for the year well before it
starts. That is categorically different from using a future *price* bar —
knowing which dates the market is open on is not "future data" a trader
lacks, it's a known schedule. This strategy uses only weekday/calendar
arithmetic (``calendar.monthrange``) on a bar's own date — never another
bar's OHLC — to decide "today is month-end." Like ``expiry_day_orb.py``'s
plain-weekday expiry detection, this does NOT model NSE's specific holiday
list, only weekends: a month that ends on a run of weekday holidays (e.g. the
real last trading day is a Friday because Mon-Wed of the following week are
market holidays spanning into the next month) is not handled, and will
occasionally fire a day early or late. Flagged, not hidden.

"3rd trading day of the next month" has no such ambiguity: it's counted
forward, live, purely by comparing each new bar's (year, month) against the
running count of bars already seen in that same month — a bar only ever
looks at itself and earlier bars, so this is unambiguously lookahead-free.

**No hard stop, by construction of the sizing math.** The spec's default has
no stop at all; ``RiskManager.position_size`` divides the risk budget by the
stop distance and raises on a zero distance, so *some* nonzero stop is
structurally required to size a position at all. ``catastrophe_stop_pct``
defaults to 20% — wide enough that a 3-4 day hold essentially never touches
it in practice, which is what "no hard stop" means operationally here — and
the sweep variant tightens it to 4% (``catastrophe_stop_pct=0.04``), which
DOES bind.

**Sizing — the 60% target turns out to be structurally impossible here, not
just a rounding artifact.** Strategy A's equity-fraction-multiplier trick
(``post_selloff_reversion._equity_fraction_multiplier``) inflates the
risk-based baseline up to a target notional fraction by scaling
``size_multiplier`` past 1.0. Applying that same formula here
(``0.60 * 0.20 * 100 = 12.0``) turns out to be a dead end: ``RiskManager``
has a SECOND, independent gate this project's other strategies never stress —
"fits_daily_budget" — which computes ``risk_amount = stop_distance *
quantity`` from the FINAL, multiplier-scaled quantity and rejects any trade
whose risk_amount exceeds ``MAX_DAILY_LOSS_PCT`` (2%) of capital. A 12x
multiplier makes risk_amount ~12% of capital -- every single signal gets
silently rejected by that gate (0 trades, no exception, no strategy-side
symptom at all). Since ``risk_amount`` scales with the SAME multiplier used
to hit a notional target, the two goals fight each other directly: at 1% risk
per trade and a 2% daily cap, the largest safe multiplier is ~2.0x baseline —
which for a 20%-wide stop tops out around 10% of equity, nowhere near 60%.
Reaching 60% would require either a much tighter stop (defeating "no hard
stop") or raising the account-level daily-loss cap (a global change out of
scope for two strategies). This is a genuine, structural ceiling in this
project's risk-gated engine, not a rounding artifact -- so this strategy uses
the plain ``size_multiplier=1.0`` every other strategy in this project uses,
and reports the resulting (much smaller than 60%) position size honestly
rather than silently producing zero trades.
"""

from __future__ import annotations

import calendar
import logging
from typing import Any, Final

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal
from strategies.regime_detector import RegimeDetector

logger = logging.getLogger(__name__)

EXIT_TD3: Final[str] = "TD3_EXIT"


def _is_last_trading_day_of_month(ts: pd.Timestamp) -> bool:
    """True if every remaining calendar day this month is a weekend.

    Pure calendar/weekday arithmetic on ``ts`` alone -- no other bar, past or
    future, is consulted. Does not model NSE holidays (see module docstring).

    Args:
        ts: The bar's own date.

    Returns:
        Whether today is the last trading day of its calendar month, under a
        weekends-only trading calendar.
    """
    days_in_month = calendar.monthrange(ts.year, ts.month)[1]
    for day in range(ts.day + 1, days_in_month + 1):
        if pd.Timestamp(year=ts.year, month=ts.month, day=day).weekday() < 5:
            return False
    return True


def _trading_day_of_month(df: pd.DataFrame) -> int:
    """1-based ordinal of the last row's date within its own calendar month.

    Counts forward from the data's own date sequence up to and including the
    last row -- never a future bar -- so this is exactly as lookahead-free as
    a running counter a live trader could keep themselves.

    Args:
        df: OHLCV candles ascending by timestamp.

    Returns:
        1 if the last row is the first trading day of its month, 2 for the
        second, and so on.
    """
    ts = pd.to_datetime(df["timestamp"])
    period = ts.dt.year * 100 + ts.dt.month
    return int((period == period.iloc[-1]).sum())


class TurnOfMonthStrategy(BaseStrategy):
    """Buys the last trading day of the month, sells the 3rd of the next, LONG only.

    Args:
        symbol: Instrument (used only for naming; the logic is symbol-agnostic).
        params: Overrides for any tunable parameter. Recognised keys:
            ``sma_period`` (default 200), ``use_regime_gate`` (default True --
            require close >= 200-DMA at entry), ``catastrophe_stop_pct``
            (default 0.20, non-binding; set 0.04 for the sweep variant). No
            ``equity_fraction`` param -- the spec's 60% target isn't reachable
            under this project's risk gate (see module docstring); sizing is
            the plain 1.0 multiplier every other strategy here uses.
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
            "sma_period": 200,
            "use_regime_gate": True,
            "catastrophe_stop_pct": 0.20,
        }
        defaults.update(params or {})
        super().__init__(name=f"TurnOfMonth[{symbol.upper()}]", params=defaults)
        self.symbol = symbol.upper()
        #: Tags the entry signal with the market regime, for evidence only —
        #: never read by any decision branch here (distinct from the
        #: 200-DMA `use_regime_gate` param above, which does gate entry).
        #: Injectable for testing.
        self.regime_detector = regime_detector or RegimeDetector()
        #: Set by precompute() — the full range's 200-DMA series (and the df
        #: it was computed from, for the cache-validity check), computed
        #: once. See _sma_at()'s cache-hit guard for the equivalence argument.
        self._cached_sma: pd.Series | None = None
        self._cached_sma_df: pd.DataFrame | None = None

    @property
    def min_bars(self) -> int:
        """Enough bars to warm the 200-DMA (used even when the gate is off, for
        simplicity and so toggling the gate doesn't change the warm-up window
        a walk-forward split is measured from)."""
        return int(self.params["sma_period"]) + 5

    def precompute(self, full_df: pd.DataFrame) -> None:
        """Compute the 200-DMA once over the whole backtest range, and let
        the regime detector cache its own indicators the same way.

        Only the 200-DMA is real per-bar-recomputation waste here — it's a
        plain ``.rolling(window).mean()``, strictly backward-looking (only
        looks back ``window`` rows, never forward), so a value read from
        this full-range computation at row i is mathematically identical to
        calling ``.rolling(...).mean()`` fresh on ``df.iloc[:i+1]`` alone —
        proven in
        tests/test_backtest_engine.py::TestTurnOfMonthPrecomputeEquivalence,
        not just asserted here. ``_is_last_trading_day_of_month`` is O(1)
        (a small fixed loop over the days left in the month) and doesn't
        grow with history, so nothing else here needs caching.
        """
        self._cached_sma = full_df["close"].rolling(int(self.params["sma_period"])).mean()
        self._cached_sma_df = full_df
        self.regime_detector.precompute(full_df)

    def _sma_at(self, df: pd.DataFrame) -> float:
        """The 200-DMA as of ``df``'s last row — the cached full-range
        value when the cache is valid for ``df`` (boundary AND midpoint
        timestamps and close prices all match — proof this really is a
        prefix of what was cached), otherwise computed fresh exactly as
        before precompute() existed. Never trusts the cache without
        checking."""
        cache = self._cached_sma
        if cache is not None and 0 < len(df) <= len(cache):
            mid = (len(df) - 1) // 2
            cached_df = self._cached_sma_df
            if (
                df["timestamp"].iloc[0] == cached_df["timestamp"].iloc[0]
                and df["timestamp"].iloc[mid] == cached_df["timestamp"].iloc[mid]
                and df["timestamp"].iloc[-1] == cached_df["timestamp"].iloc[len(df) - 1]
                and df["close"].iloc[0] == cached_df["close"].iloc[0]
                and df["close"].iloc[mid] == cached_df["close"].iloc[mid]
                and df["close"].iloc[-1] == cached_df["close"].iloc[len(df) - 1]
            ):
                return float(cache.iloc[len(df) - 1])
        return float(df["close"].rolling(int(self.params["sma_period"])).mean().iloc[-1])

    # --- Entry -----------------------------------------------------------------

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Enter LONG at the close of the last trading day of the month.

        Args:
            df: OHLCV candles ascending by timestamp; the last row is today.

        Returns:
            A LONG signal entering at today's close, or WAIT.
        """
        error = self.validate_data(df)
        if error:
            return Signal.wait(error)

        today = df.iloc[-1]
        ts = pd.Timestamp(today["timestamp"])
        if not _is_last_trading_day_of_month(ts):
            return Signal.wait("Not the last trading day of the month.")

        close = float(today["close"])
        sma = self._sma_at(df)

        if bool(self.params["use_regime_gate"]):
            if np.isnan(sma):
                return Signal.wait("200-DMA not warmed up yet.")
            if close < sma:
                return Signal.wait(f"Close {close:.2f} below 200-DMA {sma:.2f}; regime gate blocks entry.")

        # Metadata only — doesn't feed any decision above (the 200-DMA
        # gate above is a separate, already-decided condition).
        regime = self.regime_detector.detect(df).regime
        return self._build_signal(close, sma if not np.isnan(sma) else None, regime)

    def _build_signal(self, entry: float, sma: float | None, regime: str | None = None) -> Signal:
        """Assemble the entry signal: wide catastrophe stop, no real target."""
        stop_pct = float(self.params["catastrophe_stop_pct"])
        stop_loss = entry * (1.0 - stop_pct)
        take_profit = entry * (1.0 + 100 * stop_pct)  # never binds; exit is date-driven

        # Plain 1.0 -- see the module docstring on why the spec's 60% equity
        # target can't be reached under this project's daily-loss risk gate.
        multiplier = 1.0

        signal = Signal(
            signal="LONG",
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=0.5,
            regime=regime,
            reason=(
                f"Last trading day of the month at close {entry:.2f}"
                + (f", 200-DMA {sma:.2f}" if sma is not None else "")
                + f"; exits at TD3 of next month. Catastrophe stop {stop_loss:.2f} ({stop_pct:.0%})."
            ),
            metadata={
                "sma": sma,
                "risk_per_unit": entry - stop_loss,
                "size_multiplier": multiplier,
            },
        )
        self.logger.info(
            "Signal | %s LONG @ %.2f | catastrophe stop %.2f | multiplier %.2f",
            self.symbol, entry, stop_loss, multiplier,
        )
        return signal

    # --- Management --------------------------------------------------------

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        """Exit at the close of the 3rd trading day of the (new) month.

        Args:
            position: Snapshot of the open position.
            df: Candles up to and including the current bar.

        Returns:
            An :class:`ExitAction`, or None to hold.
        """
        if _trading_day_of_month(df) >= 3:
            return ExitAction.exit(float(df.iloc[-1]["close"]), EXIT_TD3)
        return None
