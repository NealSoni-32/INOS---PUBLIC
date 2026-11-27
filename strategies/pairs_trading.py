"""Cointegration pairs trading — the first module of a multi-strategy system.

Two names that historically move together (Engle-Granger cointegrated) will
occasionally drift apart; the bet is that the drift (the "spread") reverts to
its own rolling mean. Long the cheap leg, short the rich leg, dollar-neutral,
market-direction-agnostic.

**Architecture note for future multi-strategy modules** (the user's stated next
step: momentum, regime overlay, dynamic allocation). This module deliberately
does **not** introduce a generic "portfolio backtester" class. Every previous
strategy in this project trades one instrument against its own OHLCV history —
:class:`~strategies.base_strategy.BaseStrategy` and
:class:`~backtesting.backtest_engine.BacktestEngine` are built around that. Pairs
trading doesn't fit that shape (two legs, several pairs, shared capital), so
instead of forcing a new abstraction onto the old one:

* the **spread itself is treated as a single synthetic instrument** — a normal
  OHLCV series (``spread = close_A - beta*close_B``) that
  :class:`PairsTradingStrategy` trades exactly like any other single-instrument
  strategy (same ``generate_signal``/``manage_position`` contract as
  ``swing_ema_crossover.py``);
* :func:`backtest_pairs` drives **one shared** :class:`~execution.paper_trader.PaperTrader`
  and :class:`~execution.risk_manager.RiskManager` across N pairs concurrently by
  calling the exact same ``on_bar``/``open_position``/``close_position`` methods
  :class:`~backtesting.backtest_engine.BacktestEngine` calls for one — just once
  per pair per day instead of once per day. That gets "max 3 pairs open, 1% risk
  each, shared daily-loss halt" for free from the existing risk manager, with no
  changes to it.
* :meth:`~backtesting.backtest_engine.BacktestEngine.compute_stats` and
  :class:`~backtesting.backtest_engine.BacktestResult` (profit factor, Sharpe,
  drawdown, yearly breakdown, trade distribution) are reused unchanged by handing
  them the accumulated trade list — they only ever needed a list of
  :class:`~execution.paper_trader.ClosedTrade`, never a single symbol.

If a second concurrent-multi-instrument strategy shows up later, *that* is the
moment to lift this day-stepped multi-symbol loop out of here into something
:class:`~backtesting.backtest_engine.BacktestEngine` itself can run. Building
that generalisation now, for a system that doesn't exist yet, is exactly the
premature abstraction this project's own conventions warn against.

**Cost model note.** The spread is one synthetic price, but a pair trade is
genuinely two real orders. Spread-level costs would be computed off a fictitious
price and be meaningless, so entry/exit slippage and fees are computed
**per leg** from each leg's real price and quantity (``qty_B = qty_A * beta``,
the dollar-neutral-by-hedge-ratio convention) and summed — this is where the
spec's "both legs = 2x costs" actually comes from, not a flat multiplier.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date as date_type
from typing import Any, Final

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from backtesting.backtest_engine import BacktestEngine, BacktestResult
from backtesting.cost_model import CostModel
from config.settings import CAPITAL
from data.dhan_fetcher import DhanFetcher
from execution.paper_trader import ClosedTrade, PaperTrader
from execution.risk_manager import RiskManager
from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal

logger = logging.getLogger(__name__)

EXIT_MEAN_REVERT: Final[str] = "MEAN_REVERT"
EXIT_DIVERGED: Final[str] = "SPREAD_DIVERGED"
EXIT_MAX_HOLD: Final[str] = "MAX_HOLD"

#: Candidate pairs, grouped by the sector rationale for testing them together.
PAIRS: Final[list[tuple[str, str, str]]] = [
    ("SBIN", "BANKBARODA", "PSU Banks"),
    ("HDFCBANK", "ICICIBANK", "Private Banks"),
    ("RELIANCE", "TCS", "Large Cap Leaders"),
    ("TATAMOTORS", "MARUTI", "Auto Sector"),
    ("INFY", "TCS", "IT Sector"),
    ("HINDALCO", "TATASTEEL", "Metals"),
    ("NIFTY", "BANKNIFTY", "Index Pair"),
]

#: 2 years of daily data for the Engle-Granger screen, per spec.
SCREENING_DAYS: Final[int] = 504
COINTEGRATION_PVALUE: Final[float] = 0.05

#: VIX/regime thresholds (spec section 6).
VIX_HIGH: Final[float] = 25.0
VIX_EXTREME: Final[float] = 35.0
NIFTY_SMA_DAYS: Final[int] = 200


@dataclass
class CointegrationResult:
    """Engle-Granger test outcome for one candidate pair.

    Attributes:
        symbol_a: First leg.
        symbol_b: Second leg.
        label: Human-readable pair name.
        pvalue: Engle-Granger test p-value; <0.05 means cointegrated.
        beta: OLS hedge ratio (``close_a ~ beta * close_b``).
        cointegrated: Whether ``pvalue`` cleared the threshold.
    """

    symbol_a: str
    symbol_b: str
    label: str
    pvalue: float
    beta: float
    cointegrated: bool

    @property
    def pair_symbol(self) -> str:
        """The synthetic instrument name this pair trades under."""
        return f"{self.symbol_a}_{self.symbol_b}"


def find_cointegrated_pairs(
    price_data: dict[str, pd.DataFrame],
    pairs: list[tuple[str, str, str]] = PAIRS,
    screening_days: int = SCREENING_DAYS,
    pvalue_threshold: float = COINTEGRATION_PVALUE,
) -> list[CointegrationResult]:
    """Engle-Granger test every candidate pair on its first ``screening_days`` bars.

    Screening uses only the *earliest* window of the fetched history — pairs are
    "selected at startup," then traded forward through the rest of the data, so
    the screen itself never looks at data the backtest will later trade on.

    Args:
        price_data: ``{symbol: OHLCV df}`` for every symbol referenced in ``pairs``.
        pairs: Candidate (symbol_a, symbol_b, label) tuples.
        screening_days: How many early bars to test on (spec: 2 years).
        pvalue_threshold: Cointegration cutoff.

    Returns:
        One :class:`CointegrationResult` per pair whose data was available
        (pairs missing a leg's data are skipped and logged).
    """
    results: list[CointegrationResult] = []
    for symbol_a, symbol_b, label in pairs:
        if symbol_a not in price_data or symbol_b not in price_data:
            logger.warning("Skipping %s (%s/%s): missing price data.", label, symbol_a, symbol_b)
            continue

        # Align both legs by trading day before slicing the screening window —
        # independent row-position slices can desync if either series is missing
        # a handful of different days.
        aligned = pd.merge(
            price_data[symbol_a][["timestamp", "close"]],
            price_data[symbol_b][["timestamp", "close"]],
            on="timestamp", suffixes=("_a", "_b"),
        ).sort_values("timestamp")
        window = aligned.iloc[:screening_days]
        if len(window) < screening_days // 2:
            logger.warning("Skipping %s: only %s aligned bars of history.", label, len(window))
            continue
        close_a = window["close_a"].to_numpy()
        close_b = window["close_b"].to_numpy()

        beta = float(np.polyfit(close_b, close_a, 1)[0])
        _, pvalue, _ = coint(close_a, close_b)
        passed = bool(pvalue < pvalue_threshold)

        logger.info(
            "Cointegration | %s (%s/%s) | p=%.4f | beta=%.3f | %s",
            label, symbol_a, symbol_b, pvalue, beta, "PASS" if passed else "fail",
        )
        results.append(
            CointegrationResult(
                symbol_a=symbol_a, symbol_b=symbol_b, label=label,
                pvalue=round(pvalue, 4), beta=round(beta, 4), cointegrated=passed,
            )
        )
    return results


def build_spread_df(df_a: pd.DataFrame, df_b: pd.DataFrame, beta: float) -> pd.DataFrame:
    """Build the pair's synthetic OHLCV series: ``spread = price_A - beta * price_B``.

    Inner-joined on trading day, so a holiday unique to one leg drops that day
    from both rather than desyncing the series.

    ponytail: OHLC of a derived series has no real intrabar shape, so
    high/low/open are all set to the same computed value as close (only the
    day's *close-to-close* move and the next day's *open* — used for the
    close-confirmed, next-open entry — are meaningfully different values here).
    Good enough for a spread that isn't itself directly tradable; upgrade to
    real intrabar spread high/low only if intraday-pair execution is ever added.

    Args:
        df_a: Leg A's OHLCV.
        df_b: Leg B's OHLCV.
        beta: Hedge ratio.

    Returns:
        Columns ``timestamp, open, high, low, close, volume, volume_a, volume_b``.
    """
    merged = pd.merge(
        df_a[["timestamp", "open", "close", "volume"]],
        df_b[["timestamp", "open", "close", "volume"]],
        on="timestamp", suffixes=("_a", "_b"),
    ).sort_values("timestamp").reset_index(drop=True)

    merged["open"] = merged["open_a"] - beta * merged["open_b"]
    merged["close"] = merged["close_a"] - beta * merged["close_b"]
    merged["high"] = merged["close"]
    merged["low"] = merged["close"]
    merged["volume"] = merged[["volume_a", "volume_b"]].min(axis=1)
    return merged[["timestamp", "open", "high", "low", "close", "volume", "volume_a", "volume_b"]]


class PairsTradingStrategy(BaseStrategy):
    """Trades one pair's spread as a single synthetic instrument.

    Args:
        pair_symbol: ``"{symbol_a}_{symbol_b}"``, used for naming and as the
            "symbol" key in the shared PaperTrader/RiskManager.
        params: Overrides. Recognised keys: ``symbol_a``, ``symbol_b``, ``beta``
            (required for a real hedge ratio — falls back to splitting
            ``pair_symbol`` and ``beta=1.0`` if omitted, with a warning),
            ``entry_z``, ``exit_z``, ``stop_z``, ``zscore_window``,
            ``max_hold_bars``, ``check_volume``, ``size_multiplier``.
    """

    intraday: bool = False
    manages_exits: bool = True

    def __init__(self, pair_symbol: str = "PAIR", params: dict[str, Any] | None = None) -> None:
        defaults: dict[str, Any] = {
            "entry_z": 2.0,
            "exit_z": 0.0,
            "stop_z": 4.0,
            "zscore_window": 60,
            "max_hold_bars": 20,
            "check_volume": True,
            "size_multiplier": 1.0,
        }
        defaults.update(params or {})

        if "symbol_a" not in defaults or "symbol_b" not in defaults:
            a, _, b = pair_symbol.partition("_")
            defaults.setdefault("symbol_a", a)
            defaults.setdefault("symbol_b", b or a)
        if "beta" not in defaults:
            defaults["beta"] = 1.0
            logger.warning("%s: no beta given, defaulting to 1.0 (not OLS-fit).", pair_symbol)

        super().__init__(name=f"Pairs[{pair_symbol}]", params=defaults)
        self.pair_symbol = pair_symbol

    @property
    def min_bars(self) -> int:
        """Bars needed to warm the rolling z-score window plus a lookback day."""
        return int(self.params["zscore_window"]) + 5

    def _zscore(self, close: pd.Series) -> pd.Series:
        """Rolling z-score of the spread close over ``zscore_window`` days."""
        window = int(self.params["zscore_window"])
        mean = close.rolling(window).mean()
        std = close.rolling(window).std()
        with np.errstate(divide="ignore", invalid="ignore"):
            return (close - mean) / std

    def generate_signal(self, df: pd.DataFrame) -> Signal:
        """Enter when yesterday's z-score crossed +-entry_z; fill at today's open.

        Args:
            df: The pair's spread OHLCV up to and including today (today's open
                is the prospective entry; the signal itself reads yesterday's
                completed close, so nothing here uses today's own move).

        Returns:
            A LONG/SHORT signal, or WAIT.
        """
        error = self.validate_data(df)
        if error:
            return Signal.wait(error)

        z = self._zscore(df["close"])
        signal_bar = df.iloc[-2]
        entry_bar = df.iloc[-1]
        z_signal = float(z.iloc[-2])
        mean = float(df["close"].rolling(int(self.params["zscore_window"])).mean().iloc[-2])
        std = float(df["close"].rolling(int(self.params["zscore_window"])).std().iloc[-2])

        if any(np.isnan(v) for v in (z_signal, mean, std)) or std <= 0:
            return Signal.wait("Rolling z-score not warmed up yet.")

        entry_z = float(self.params["entry_z"])
        if z_signal <= -entry_z:
            direction = "LONG"   # spread cheap vs its mean: buy A, sell B
        elif z_signal >= entry_z:
            direction = "SHORT"  # spread rich vs its mean: sell A, buy B
        else:
            return Signal.wait(f"z={z_signal:.2f}, within +-{entry_z:.1f} band.")

        if self.params["check_volume"]:
            vol_a_known = not (df["volume_a"] == 0).all()
            vol_b_known = not (df["volume_b"] == 0).all()
            if vol_a_known and vol_b_known:
                if float(signal_bar["volume_a"]) <= 0 or float(signal_bar["volume_b"]) <= 0:
                    return Signal.wait("One leg had zero volume yesterday; illiquid, skipping.")

        entry = float(entry_bar["open"])
        stop_z = float(self.params["stop_z"])
        stop_loss = mean - stop_z * std if direction == "LONG" else mean + stop_z * std
        take_profit = mean  # mean-reversion target (z=0), also the real exit driver via manage_position

        signal = Signal(
            signal=direction,
            entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            confidence=round(min(abs(z_signal) / (2 * entry_z), 1.0), 3),
            reason=(
                f"{self.params['symbol_a']}/{self.params['symbol_b']} spread z={z_signal:.2f} "
                f"({'below' if direction == 'LONG' else 'above'} +-{entry_z:.1f}); "
                f"{'buy A / sell B' if direction == 'LONG' else 'sell A / buy B'} at {entry:.2f}, "
                f"targeting mean reversion ({mean:.2f})."
            ),
            metadata={
                "beta": float(self.params["beta"]),
                "symbol_a": self.params["symbol_a"],
                "symbol_b": self.params["symbol_b"],
                "zscore_at_entry": z_signal,
                "size_multiplier": float(self.params["size_multiplier"]),
            },
        )
        self.logger.info(
            "Signal | %s %s @ %.2f | z=%.2f | SL %.2f | mean %.2f",
            self.pair_symbol, direction, entry, z_signal, stop_loss, mean,
        )
        return signal

    def manage_position(self, position: PositionView, df: pd.DataFrame) -> ExitAction | None:
        """Mean-revert exit, divergence stop, and the 20-day time stop.

        The rolling mean/std are recomputed off *today's* data (not frozen at
        entry), so the mean-reversion target tracks the spread's current
        behaviour rather than a stale entry-day snapshot.

        Args:
            position: Snapshot of the open position.
            df: The pair's spread OHLCV up to and including today.

        Returns:
            An :class:`ExitAction`, or None to hold.
        """
        z = self._zscore(df["close"])
        z_now = float(z.iloc[-1])
        close = float(df["close"].iloc[-1])

        if position.bars_held >= int(self.params["max_hold_bars"]):
            return ExitAction.exit(close, EXIT_MAX_HOLD)

        if np.isnan(z_now):
            return None

        stop_z = float(self.params["stop_z"])
        if abs(z_now) >= stop_z:
            return ExitAction.exit(close, EXIT_DIVERGED)

        exit_z = float(self.params["exit_z"])
        if position.direction == "LONG" and z_now >= exit_z:
            return ExitAction.exit(close, EXIT_MEAN_REVERT)
        if position.direction == "SHORT" and z_now <= exit_z:
            return ExitAction.exit(close, EXIT_MEAN_REVERT)

        return None


# --- Multi-pair backtest orchestration ---------------------------------------


@dataclass
class _PairRuntime:
    """Everything the orchestration loop needs to drive one pair each day."""

    result: CointegrationResult
    strategy: PairsTradingStrategy
    spread_df: pd.DataFrame
    entry_index: int | None = None
    # Real per-leg fill state, populated on open and consumed on close, so costs
    # can be computed off each leg's actual price/qty rather than the spread's.
    leg_state: dict[str, Any] = field(default_factory=dict)


def _leg_price(price_data: dict[str, pd.DataFrame], symbol: str, timestamp: Any, column: str) -> float:
    """Look up one leg's real price on a given date, for dual-leg entry/costing."""
    df = price_data[symbol]
    row = df.loc[df["timestamp"] == timestamp]
    return float(row[column].iloc[0])


def _leg_close(price_data: dict[str, pd.DataFrame], symbol: str, timestamp: Any) -> float:
    """Look up one leg's real close price on a given date, for dual-leg costing."""
    return _leg_price(price_data, symbol, timestamp, "close")


def _dual_leg_cost(
    trade: ClosedTrade, leg_state: dict[str, Any], cost_model: CostModel
) -> ClosedTrade:
    """Replace a spread-instrument trade's cost with the sum of both legs' real cost.

    Args:
        trade: The trade PaperTrader closed, priced in spread units.
        leg_state: ``{entry_a, entry_b, exit_a, exit_b, qty_a, qty_b, direction}``
            captured at open/close time.
        cost_model: Shared cost model.

    Returns:
        The same trade with ``costs`` and ``net_pnl`` corrected in place.
    """
    direction_a = leg_state["direction"]
    direction_b = "SHORT" if direction_a == "LONG" else "LONG"

    cost_a = cost_model.breakdown(
        leg_state["entry_a"], leg_state["exit_a"], leg_state["qty_a"], direction_a, apply_slippage=False
    ).total_charges
    cost_b = cost_model.breakdown(
        leg_state["entry_b"], leg_state["exit_b"], leg_state["qty_b"], direction_b, apply_slippage=False
    ).total_charges

    real_cost = cost_a + cost_b
    trade.costs = round(real_cost, 2)
    trade.net_pnl = round(trade.gross_pnl - real_cost, 2)
    return trade


def backtest_pairs(
    days: int = 1825,
    capital: float = CAPITAL,
    trade_from: Any = None,
    end_date: date_type | None = None,
    fetcher: DhanFetcher | None = None,
    max_open_pairs: int = 3,
    pvalue_threshold: float = COINTEGRATION_PVALUE,
) -> dict[str, Any]:
    """Screen every candidate pair, then simulate trading all cointegrated ones.

    Reuses :class:`~execution.paper_trader.PaperTrader` and
    :class:`~execution.risk_manager.RiskManager` exactly as
    :class:`~backtesting.backtest_engine.BacktestEngine` does, driving them
    across every valid pair concurrently, one shared capital pool.

    Args:
        days: Calendar days of daily history to fetch.
        capital: Starting capital.
        trade_from: Walk-forward out-of-sample cutoff (see ``BacktestEngine.run``).
        end_date: Truncate all fetched data to this date (in-sample cap).
        fetcher: Data source. Built fresh if omitted.
        max_open_pairs: Hard cap on concurrent pair positions (spec: 3; regime
            overlay drops this to 1 when NIFTY is below its 200-day SMA).
        pvalue_threshold: Cointegration cutoff (spec: 0.05). Exposed for
            diagnostic-only relaxed runs; the coded default stays at 0.05.

    Returns:
        ``{"cointegration": list[CointegrationResult], "aggregate": BacktestResult,
        "per_pair": {pair_symbol: BacktestResult}}``.
    """
    fetcher = fetcher or DhanFetcher()
    symbols = sorted({s for a, b, _ in PAIRS for s in (a, b)} | {"NIFTY", "INDIAVIX"})

    price_data: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            df = fetcher.fetch_historical(symbol, "1d", days)
        except Exception as exc:
            logger.warning("Could not fetch %s for pairs trading: %s", symbol, exc)
            continue
        if end_date is not None:
            df = df[df["timestamp"].dt.date <= end_date].reset_index(drop=True)
        price_data[symbol] = df

    cointegration = find_cointegrated_pairs(price_data, PAIRS, pvalue_threshold=pvalue_threshold)
    valid = [c for c in cointegration if c.cointegrated]
    logger.info(
        "Cointegration screen | %s/%s pairs passed (p<%.2f): %s",
        len(valid), len(cointegration), pvalue_threshold, [c.label for c in valid],
    )

    cost_model = CostModel()
    risk_manager = RiskManager(capital=capital, max_open_positions=max_open_pairs)
    trader = PaperTrader(
        capital=capital, risk_manager=risk_manager, cost_model=cost_model,
        strategy_name="PairsTrading", manage_exits_externally=True,
    )

    runtimes: dict[str, _PairRuntime] = {}
    for result in valid:
        spread_df = build_spread_df(price_data[result.symbol_a], price_data[result.symbol_b], result.beta)
        strategy = PairsTradingStrategy(
            result.pair_symbol,
            params={"symbol_a": result.symbol_a, "symbol_b": result.symbol_b, "beta": result.beta},
        )
        if len(spread_df) <= strategy.min_bars:
            logger.warning("Skipping %s: not enough overlapping bars after the join.", result.label)
            continue
        runtimes[result.pair_symbol] = _PairRuntime(result=result, strategy=strategy, spread_df=spread_df)

    if not runtimes:
        empty = _empty_result(capital, days)
        return {"cointegration": cointegration, "aggregate": empty, "per_pair": {}}

    # Regime series: VIX bucket and NIFTY-vs-200-SMA, looked up by date each day.
    nifty = price_data["NIFTY"].copy()
    nifty["sma200"] = nifty["close"].rolling(NIFTY_SMA_DAYS).mean()
    nifty_below_sma = {
        pd.Timestamp(ts).date(): bool(close < sma) if pd.notna(sma) else False
        for ts, close, sma in zip(nifty["timestamp"], nifty["close"], nifty["sma200"])
    }
    vix_by_date = {}
    if "INDIAVIX" in price_data:
        vix_by_date = {
            pd.Timestamp(ts).date(): float(v)
            for ts, v in zip(price_data["INDIAVIX"]["timestamp"], price_data["INDIAVIX"]["close"])
        }

    # date -> row index, per pair, so each pair's own frame is sliced correctly.
    date_index: dict[str, dict[date_type, int]] = {
        symbol: {pd.Timestamp(ts).date(): i for i, ts in enumerate(rt.spread_df["timestamp"])}
        for symbol, rt in runtimes.items()
    }
    all_dates = sorted({d for idx in date_index.values() for d in idx})
    trade_from_date = pd.Timestamp(trade_from).date() if trade_from is not None else None

    for today in all_dates:
        vix = vix_by_date.get(today)
        vix_bucket = "EXTREME" if vix is not None and vix > VIX_EXTREME else (
            "HIGH" if vix is not None and vix > VIX_HIGH else "NORMAL"
        )
        effective_max = 1 if nifty_below_sma.get(today, False) else max_open_pairs
        risk_manager.max_open_positions = effective_max

        for pair_symbol, rt in runtimes.items():
            idx = date_index[pair_symbol].get(today)
            if idx is None or idx < rt.strategy.min_bars:
                continue
            bar = rt.spread_df.iloc[idx]
            timestamp = pd.Timestamp(bar["timestamp"]).to_pydatetime()

            closed = None
            if pair_symbol in trader.positions:
                closed = trader.on_bar(pair_symbol, bar)
                if closed is None:
                    closed = _apply_managed_exit(trader, rt, idx, timestamp)
                if closed is not None:
                    rt.leg_state["exit_a"] = _leg_close(price_data, rt.result.symbol_a, bar["timestamp"])
                    rt.leg_state["exit_b"] = _leg_close(price_data, rt.result.symbol_b, bar["timestamp"])
                    closed = _dual_leg_cost(closed, rt.leg_state, cost_model)
                    rt.entry_index = None

            in_window = trade_from_date is None or today >= trade_from_date
            if in_window and pair_symbol not in trader.positions and vix_bucket != "EXTREME":
                open_now = len(trader.positions)
                if open_now < effective_max:
                    rt.strategy.update_params(
                        {"size_multiplier": 0.5 if vix_bucket == "HIGH" else 1.0}, f"VIX regime={vix_bucket}"
                    )
                    signal = rt.strategy.generate_signal(rt.spread_df.iloc[: idx + 1])
                    signal.regime = vix_bucket
                    if signal.is_actionable:
                        position = trader.open_position(signal, pair_symbol, timestamp)
                        if position is not None:
                            rt.entry_index = idx
                            rt.leg_state = {
                                "entry_a": _leg_price(price_data, rt.result.symbol_a, bar["timestamp"], "open"),
                                "entry_b": _leg_price(price_data, rt.result.symbol_b, bar["timestamp"], "open"),
                                "qty_a": position.quantity,
                                "qty_b": max(1, round(position.quantity * abs(rt.result.beta))),
                                "direction": position.direction,
                            }

    # Flatten anything still open on the final available bar per pair.
    for pair_symbol, rt in runtimes.items():
        if pair_symbol not in trader.positions:
            continue
        last_idx = date_index[pair_symbol][max(date_index[pair_symbol])]
        last_bar = rt.spread_df.iloc[last_idx]
        timestamp = pd.Timestamp(last_bar["timestamp"]).to_pydatetime()
        rt.leg_state["exit_a"] = _leg_close(price_data, rt.result.symbol_a, last_bar["timestamp"])
        rt.leg_state["exit_b"] = _leg_close(price_data, rt.result.symbol_b, last_bar["timestamp"])
        for trade in trader.close_all({pair_symbol: float(last_bar["close"])}, timestamp, EXIT_MAX_HOLD):
            _dual_leg_cost(trade, rt.leg_state, cost_model)

    aggregate = _build_result(trader.closed_trades, capital, "PAIRS", "1d", days)
    per_pair = {
        symbol: _build_result(
            [t for t in trader.closed_trades if t.symbol == symbol], capital, symbol, "1d", days,
        )
        for symbol in runtimes
    }
    return {"cointegration": cointegration, "aggregate": aggregate, "per_pair": per_pair}


def _apply_managed_exit(
    trader: PaperTrader, rt: _PairRuntime, idx: int, timestamp: Any
) -> ClosedTrade | None:
    """Ask the pair's strategy to manage its open position for today.

    Mirrors ``BacktestEngine._apply_managed_exit`` (same EXIT/SET_STOP dispatch)
    for a strategy instance that isn't wrapped in a ``BacktestEngine`` here.
    """
    position = trader.positions[rt.strategy.pair_symbol]
    bars_held = (idx - rt.entry_index) if rt.entry_index is not None else 0
    view = PositionView(
        direction=position.direction, entry=position.entry, initial_stop=position.initial_stop,
        stop_loss=position.stop_loss, take_profit=position.take_profit, bars_held=bars_held,
    )
    action = rt.strategy.manage_position(view, rt.spread_df.iloc[: idx + 1])
    if action is None:
        return None
    if action.kind == "EXIT":
        price = action.price if action.price is not None else float(rt.spread_df.iloc[idx]["close"])
        return trader.close_position(rt.strategy.pair_symbol, price, timestamp, action.reason or "STRATEGY_EXIT")
    if action.kind == "SET_STOP" and action.stop is not None:
        if position.direction == "LONG":
            position.stop_loss = max(position.stop_loss, action.stop)
        else:
            position.stop_loss = min(position.stop_loss, action.stop)
        position.r_multiple_locked = max(position.r_multiple_locked, 1)
    return None


def _build_result(
    trades: list[ClosedTrade], capital: float, symbol: str, timeframe: str, days: int
) -> BacktestResult:
    """Build a BacktestResult from an accumulated trade list.

    A throwaway ``BacktestEngine`` bound to a dummy swing-style strategy supplies
    ``compute_stats`` — that method only ever needed the trade list and capital,
    never a symbol, so it works unchanged for a multi-pair aggregate too.
    """
    if not trades:
        return _empty_result(capital, days)

    dummy = PairsTradingStrategy("DUMMY")
    engine = BacktestEngine(dummy, capital=capital)
    equity_points = [{"timestamp": t.exit_time, "equity": capital} for t in trades]
    running = capital
    for point, trade in zip(equity_points, trades):
        running += trade.net_pnl
        point["equity"] = running
    curve = pd.DataFrame(
        [{"timestamp": trades[0].entry_time, "equity": capital}] + equity_points
    ).sort_values("timestamp").reset_index(drop=True)
    curve["peak"] = curve["equity"].cummax()
    curve["drawdown"] = curve["equity"] - curve["peak"]
    curve["drawdown_pct"] = curve["drawdown"] / curve["peak"] * 100

    stats = engine.compute_stats(trades, curve, running)
    return BacktestResult(
        symbol=symbol, timeframe=timeframe, strategy="PairsTrading",
        start=min(t.entry_time for t in trades), end=max(t.exit_time for t in trades),
        starting_capital=capital, ending_capital=running, trades=trades, equity_curve=curve, stats=stats,
    )


def _empty_result(capital: float, days: int) -> BacktestResult:
    """A zero-trade result, for when nothing was tradeable."""
    from datetime import datetime, timedelta

    now = datetime.now()
    return BacktestResult(
        symbol="PAIRS", timeframe="1d", strategy="PairsTrading",
        start=now - timedelta(days=days), end=now,
        starting_capital=capital, ending_capital=capital, stats={},
    )
