"""Event-driven backtester.

Walks a candle series bar by bar, driving any :class:`BaseStrategy` through the
same :class:`PaperTrader` used for live paper trading. Reusing the trader means
the backtest and the paper session share one execution model — if the backtest
lies, paper trading lies the same way, and you find out before real money does.

Guarantees:

* **No lookahead.** At bar *i* the strategy sees ``df.iloc[:i+1]`` and nothing
  more. Entries fill at bar *i*'s close, not its open.
* **Costs always apply.** Every trade goes through the full Indian cost model.
* **Pessimistic intra-bar fills.** If a bar spans both stop and target, the stop
  wins (see ``PaperTrader.check_exit``).

Reported both gross and net, because the gap between them is the whole story on
a high-frequency intraday strategy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from analysis.trade_journal import TradeJournal
from backtesting.cost_model import CostModel
from config.settings import CAPITAL, RESULTS_DIR
from execution.paper_trader import EXIT_SESSION, ClosedTrade, PaperTrader
from execution.risk_manager import RiskManager
from strategies.base_strategy import BaseStrategy, PositionView

logger = logging.getLogger(__name__)

#: Trading periods per year, used to annualise Sharpe from per-trade returns.
TRADING_DAYS_PER_YEAR: Final[int] = 252


@dataclass
class BacktestResult:
    """Everything a backtest produced.

    Attributes:
        symbol: Instrument tested.
        timeframe: Candle timeframe.
        strategy: Strategy name.
        start: First bar's timestamp.
        end: Last bar's timestamp.
        starting_capital: Capital at the start.
        ending_capital: Capital at the end.
        trades: Every closed trade.
        equity_curve: Equity after each trade, indexed by exit time.
        stats: Computed performance statistics.
    """

    symbol: str
    timeframe: str
    strategy: str
    start: datetime | None
    end: datetime | None
    starting_capital: float
    ending_capital: float
    trades: list[ClosedTrade] = field(default_factory=list)
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    stats: dict[str, Any] = field(default_factory=dict)

    def trades_dataframe(self) -> pd.DataFrame:
        """Return the trades as a DataFrame, one row each."""
        if not self.trades:
            return pd.DataFrame(
                columns=[
                    "symbol", "direction", "quantity", "entry", "exit", "entry_time",
                    "exit_time", "exit_reason", "gross_pnl", "net_pnl", "costs",
                    "regime", "r_multiple", "hold_time_minutes", "reason",
                ]
            )
        return pd.DataFrame(
            [
                {
                    "symbol": t.symbol,
                    "direction": t.direction,
                    "quantity": t.quantity,
                    "entry": round(t.entry, 2),
                    "exit": round(t.exit, 2),
                    "entry_time": t.entry_time,
                    "exit_time": t.exit_time,
                    "exit_reason": t.exit_reason,
                    "gross_pnl": round(t.gross_pnl, 2),
                    "net_pnl": round(t.net_pnl, 2),
                    "costs": round(t.costs, 2),
                    "regime": t.regime,
                    "r_multiple": round(t.r_multiple, 3),
                    "hold_time_minutes": round(t.hold_time_minutes, 1),
                    "reason": t.reason,
                }
                for t in self.trades
            ]
        )

    def yearly_breakdown(self) -> dict[int, dict[str, Any]]:
        """Per-calendar-year performance, keyed by year.

        A strategy that made its money in one year and bled the rest is not an
        edge; this is how you see that. Return % is that year's net P&L over the
        starting capital, so years are directly comparable.

        Returns:
            ``{year: {trades, wins, win_rate, net_pnl, return_pct, profit_factor}}``.
        """
        if not self.trades:
            return {}

        df = self.trades_dataframe()
        df["year"] = df["exit_time"].dt.year
        out: dict[int, dict[str, Any]] = {}
        for year, group in df.groupby("year"):
            gross_profit = float(group.loc[group["net_pnl"] > 0, "net_pnl"].sum())
            gross_loss = abs(float(group.loc[group["net_pnl"] <= 0, "net_pnl"].sum()))
            out[int(year)] = {
                "trades": int(len(group)),
                "wins": int((group["net_pnl"] > 0).sum()),
                "win_rate": round(float((group["net_pnl"] > 0).mean() * 100), 1),
                "net_pnl": round(float(group["net_pnl"].sum()), 2),
                "return_pct": round(float(group["net_pnl"].sum()) / self.starting_capital * 100, 2),
                "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss > 0 else float("inf"),
            }
        return out

    def cost_viability(self, min_trades: int = 15) -> dict[str, Any]:
        """The cost-viability verdict for this backtest's actual trades.

        Gross edge and cost are computed *per trade*, as a fraction of entry
        notional (``price * quantity``), then averaged — this reads costs off
        the real trades taken rather than assuming a fixed round-trip figure,
        since actual cost % varies a little with price and size (the brokerage
        cap binds differently at different notionals).

        Args:
            min_trades: Below this many trades, the sample is flagged as too
                small to trust regardless of what the ratio says.

        Returns:
            :func:`~backtesting.cost_model.cost_viability_check`'s dict, plus
            ``"trade_count"`` and ``"insufficient_sample"``.
        """
        from backtesting.cost_model import cost_viability_check

        if not self.trades:
            result = cost_viability_check(0.0, 0.0)
            result.update(trade_count=0, insufficient_sample=True)
            return result

        gross_pct = [t.gross_pnl / (t.entry * t.quantity) for t in self.trades if t.entry * t.quantity]
        cost_pct = [t.costs / (t.entry * t.quantity) for t in self.trades if t.entry * t.quantity]

        result = cost_viability_check(
            gross_edge_per_trade=float(np.mean(gross_pct)) if gross_pct else 0.0,
            cost_per_trade=float(np.mean(cost_pct)) if cost_pct else 0.0,
        )
        result["trade_count"] = len(self.trades)
        result["insufficient_sample"] = len(self.trades) < min_trades
        return result

    def trade_distribution(self) -> dict[str, dict[int, int]]:
        """How trades are spread across time.

        Returns:
            ``{"by_year": {year: count}, "by_month": {1..12: count}}`` — the first
            answers "does it trade every year?", the second "does it cluster in
            certain months?".
        """
        if not self.trades:
            return {"by_year": {}, "by_month": {}}

        df = self.trades_dataframe()
        by_year = {int(y): int(c) for y, c in df["exit_time"].dt.year.value_counts().sort_index().items()}
        by_month = {int(m): int(c) for m, c in df["exit_time"].dt.month.value_counts().sort_index().items()}
        return {"by_year": by_year, "by_month": by_month}

    def summary_text(self, include_breakdown: bool = True) -> str:
        """Render the result as a human-readable report.

        Args:
            include_breakdown: Append the per-year table and trade distribution.
        """
        from backtesting.cost_model import format_cost_viability

        s = self.stats
        if not s or not s.get("total_trades"):
            return (
                f"{self.strategy} on {self.symbol} {self.timeframe}: no trades taken.\n"
                f"The filters never lined up over this window.\n\n"
                f"{format_cost_viability(self.cost_viability())}"
            )

        pf_gross = s["profit_factor_gross"]
        pf_net = s["profit_factor_net"]
        lines = [
            f"{self.strategy} | {self.symbol} {self.timeframe}",
            f"{self.start:%Y-%m-%d} to {self.end:%Y-%m-%d}",
            "=" * 52,
            f"Trades:            {s['total_trades']}  ({s['wins']}W / {s['losses']}L)",
            f"Win rate:          {s['win_rate']:.1f}%",
            "",
            f"Gross P&L:         ₹{s['gross_pnl']:>12,.2f}",
            f"Costs:             ₹{s['total_costs']:>12,.2f}",
            f"Net P&L:           ₹{s['net_pnl']:>12,.2f}   ({s['return_pct']:+.2f}%)",
            "",
            f"Profit factor:     {_fmt_pf(pf_gross)} gross / {_fmt_pf(pf_net)} net",
            f"Max drawdown:      ₹{s['max_drawdown']:,.2f}  ({s['max_drawdown_pct']:.2f}%)",
            f"Sharpe:            {s['sharpe']:.2f}",
            f"Expectancy:        ₹{s['expectancy']:,.2f} per trade  ({s['expectancy_r']:+.2f}R)",
            f"Avg winner:        ₹{s['avg_winner']:,.2f}",
            f"Avg loser:         ₹{s['avg_loser']:,.2f}",
            f"Avg hold:          {s['avg_hold_minutes']:.0f} min",
            f"Capital:           ₹{self.starting_capital:,.2f} -> ₹{self.ending_capital:,.2f}",
        ]

        if s.get("by_exit_reason"):
            lines += ["", "Exit reasons:"]
            for reason, stats in s["by_exit_reason"].items():
                lines.append(
                    f"  {reason:<15} {stats['count']:>3}  net ₹{stats['net_pnl']:>11,.2f}"
                )

        if s.get("by_regime"):
            lines += ["", "By regime:"]
            for regime, stats in s["by_regime"].items():
                lines.append(
                    f"  {regime:<10} {stats['count']:>3} trades  {stats['win_rate']:>5.1f}% win  "
                    f"net ₹{stats['net_pnl']:>11,.2f}"
                )

        if include_breakdown:
            yearly = self.yearly_breakdown()
            if len(yearly) > 1:  # a single-year window has nothing to break down
                lines += ["", "By year:", f"  {'Year':<6}{'Trades':>8}{'Win%':>7}{'PF':>7}{'Return':>10}"]
                for year, y in yearly.items():
                    lines.append(
                        f"  {year:<6}{y['trades']:>8}{y['win_rate']:>7.0f}{_fmt_pf(y['profit_factor']):>7}"
                        f"{y['return_pct']:>9.2f}%"
                    )

            distribution = self.trade_distribution()
            months = distribution["by_month"]
            if months:
                names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                cells = [f"{names[m - 1]} {months.get(m, 0)}" for m in range(1, 13)]
                lines += ["", "Trades by month (all years):"]
                lines += ["  " + "  ".join(cells[0:6]), "  " + "  ".join(cells[6:12])]

        viability = self.cost_viability()
        lines += ["", format_cost_viability(viability)]
        if viability["insufficient_sample"]:
            lines.append(
                f"  ** Only {viability['trade_count']} trade(s) — below the 15-trade floor. "
                f"This result is statistically meaningless; do not act on it. **"
            )

        return "\n".join(lines)


class BacktestEngine:
    """Runs a strategy against historical candles.

    Args:
        strategy: The strategy to test.
        capital: Starting capital.
        cost_model: Cost and slippage model.
        risk_manager: Risk gate. Built from ``capital`` if omitted.
        journal: If given, trades are journalled under mode ``"backtest"``.
        close_at_session_end: Flatten open positions on the last bar of each day.
            Defaults to the strategy's ``intraday`` flag — intraday strategies
            flatten daily; swing strategies (``intraday=False``) hold across days.
            Forcing this True on daily data would close every position after one
            bar, so leave it as the default for swing strategies.
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        capital: float = CAPITAL,
        cost_model: CostModel | None = None,
        risk_manager: RiskManager | None = None,
        journal: TradeJournal | None = None,
        close_at_session_end: bool | None = None,
    ) -> None:
        self.strategy = strategy
        self.capital = capital
        self.cost_model = cost_model or CostModel()
        self.risk_manager = risk_manager
        self.journal = journal
        self.close_at_session_end = (
            strategy.intraday if close_at_session_end is None else close_at_session_end
        )

    def run(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str = "5m",
        trade_from: Any = None,
    ) -> BacktestResult:
        """Walk the candles and simulate the strategy.

        Args:
            df: OHLCV candles ascending by timestamp.
            symbol: Instrument being tested.
            timeframe: Candle timeframe, for reporting.
            trade_from: If set, indicators warm up on all bars but no position is
                *opened* before this timestamp. This is how a walk-forward
                out-of-sample run works: the strategy is "deployed" at
                ``trade_from`` with indicators already warm from prior history,
                and only trades the unseen window — without losing the first
                weeks to indicator warm-up.

        Returns:
            Trades, equity curve, and statistics.

        Raises:
            ValueError: If there aren't enough bars to warm the strategy up.
        """
        if df is None or df.empty:
            raise ValueError("No data supplied to backtest.")
        if len(df) <= self.strategy.min_bars:
            raise ValueError(
                f"Need more than {self.strategy.min_bars} bars to warm up "
                f"{self.strategy.name}; got {len(df)}."
            )

        df = df.sort_values("timestamp").reset_index(drop=True)
        # Performance hook (Decision - Epoch C Performance Optimization): a
        # no-op for any strategy that doesn't override it — same behavior as
        # before this call existed. A strategy that does override it caches
        # whatever it can compute once, up front, over the full range it's
        # about to be walked through bar by bar.
        self.strategy.precompute(df)
        risk_manager = self.risk_manager or RiskManager(capital=self.capital)
        trader = PaperTrader(
            capital=self.capital,
            risk_manager=risk_manager,
            cost_model=self.cost_model,
            journal=self.journal,
            strategy_name=self.strategy.name,
            manage_exits_externally=self.strategy.manages_exits,
        )
        symbol = symbol.upper()
        equity_points: list[dict[str, Any]] = []
        entry_index: int | None = None  # bar index where the open position was entered
        trade_from_ts = pd.Timestamp(trade_from) if trade_from is not None else None

        logger.info(
            "Backtest start | %s | %s %s | %s bars | %s to %s | capital %.2f%s",
            self.strategy.name,
            symbol,
            timeframe,
            len(df),
            df["timestamp"].iloc[0],
            df["timestamp"].iloc[-1],
            self.capital,
            f" | trading from {trade_from_ts.date()}" if trade_from_ts is not None else "",
        )

        for index in range(self.strategy.min_bars, len(df)):
            bar = df.iloc[index]
            timestamp = pd.Timestamp(bar["timestamp"]).to_pydatetime()

            # 1. Manage what's already open, against this bar's range (hard
            #    stop/target, and the built-in ratchet unless the strategy manages
            #    its own exits).
            closed = trader.on_bar(symbol, bar)
            if closed is not None:
                entry_index = None
                equity_points.append({"timestamp": closed.exit_time, "equity": trader.capital})

            # 2. Strategy-managed exits (custom trailing, reversal, max-hold).
            elif self.strategy.manages_exits and symbol in trader.positions:
                closed = self._apply_managed_exit(trader, symbol, df, index, entry_index, timestamp)
                if closed is not None:
                    entry_index = None
                    equity_points.append({"timestamp": closed.exit_time, "equity": trader.capital})

            # 3. Flatten at the session's last bar (intraday strategies only).
            if self.close_at_session_end and self._is_last_bar_of_day(df, index):
                for trade in trader.close_all({symbol: float(bar["close"])}, timestamp, EXIT_SESSION):
                    entry_index = None
                    equity_points.append({"timestamp": trade.exit_time, "equity": trader.capital})
                continue

            # 4. Look for a new entry, using only data up to and including now.
            #    Before trade_from we still warm indicators but never open a
            #    position (walk-forward out-of-sample: deployed with warm state).
            in_trading_window = trade_from_ts is None or pd.Timestamp(bar["timestamp"]) >= trade_from_ts
            if in_trading_window and symbol not in trader.positions:
                signal = self.strategy.generate_signal(df.iloc[: index + 1])
                if signal.is_actionable:
                    if trader.open_position(signal, symbol, timestamp) is not None:
                        entry_index = index

        # Flatten anything still open on the final bar.
        last = df.iloc[-1]
        for trade in trader.close_all(
            {symbol: float(last["close"])},
            pd.Timestamp(last["timestamp"]).to_pydatetime(),
            EXIT_SESSION,
        ):
            equity_points.append({"timestamp": trade.exit_time, "equity": trader.capital})

        equity_curve = self._build_equity_curve(equity_points, df)
        stats = self.compute_stats(trader.closed_trades, equity_curve, trader.capital)
        stats["rejected_signals"] = trader.rejected_signals

        report_start = trade_from_ts if trade_from_ts is not None else pd.Timestamp(df["timestamp"].iloc[0])
        result = BacktestResult(
            symbol=symbol,
            timeframe=timeframe,
            strategy=self.strategy.name,
            start=report_start.to_pydatetime(),
            end=pd.Timestamp(df["timestamp"].iloc[-1]).to_pydatetime(),
            starting_capital=self.capital,
            ending_capital=trader.capital,
            trades=trader.closed_trades,
            equity_curve=equity_curve,
            stats=stats,
        )

        logger.info(
            "Backtest done | %s trades | win rate %.1f%% | net %.2f | max DD %.2f%% | %s signals blocked by risk",
            stats.get("total_trades", 0),
            stats.get("win_rate", 0.0),
            stats.get("net_pnl", 0.0),
            stats.get("max_drawdown_pct", 0.0),
            trader.rejected_signals,
        )
        return result

    def _apply_managed_exit(
        self,
        trader: PaperTrader,
        symbol: str,
        df: pd.DataFrame,
        index: int,
        entry_index: int | None,
        timestamp: Any,
    ) -> ClosedTrade | None:
        """Let the strategy manage the open position for this bar.

        Builds a :class:`PositionView`, asks the strategy for an action, and
        applies it: an EXIT closes the position; a SET_STOP trails the stop (and
        marks the position as trailing so a later stop-out is labelled as such).

        Args:
            trader: The paper trader holding the position.
            symbol: The instrument.
            df: Candles up to and including the current bar.
            index: Current bar index.
            entry_index: Bar index where the position was opened.
            timestamp: Current bar timestamp (for the exit record).

        Returns:
            The closed trade if the strategy exited, else None.
        """
        position = trader.positions[symbol]
        bars_held = (index - entry_index) if entry_index is not None else 0
        view = PositionView(
            direction=position.direction,
            entry=position.entry,
            initial_stop=position.initial_stop,
            stop_loss=position.stop_loss,
            take_profit=position.take_profit,
            bars_held=bars_held,
        )

        action = self.strategy.manage_position(view, df.iloc[: index + 1])
        if action is None:
            return None

        if action.kind == "EXIT":
            price = action.price if action.price is not None else float(df.iloc[index]["close"])
            return trader.close_position(symbol, price, timestamp, action.reason or "STRATEGY_EXIT")

        if action.kind == "SET_STOP" and action.stop is not None:
            # Only ever tighten, and flag the position as trailing so a subsequent
            # stop-out is recorded as a trailing stop rather than the initial one.
            if position.direction == "LONG":
                position.stop_loss = max(position.stop_loss, action.stop)
            else:
                position.stop_loss = min(position.stop_loss, action.stop)
            position.r_multiple_locked = max(position.r_multiple_locked, 1)
        return None

    @staticmethod
    def _is_last_bar_of_day(df: pd.DataFrame, index: int) -> bool:
        """True if the next bar belongs to a different calendar day."""
        if index >= len(df) - 1:
            return False
        return (
            pd.Timestamp(df["timestamp"].iloc[index]).date()
            != pd.Timestamp(df["timestamp"].iloc[index + 1]).date()
        )

    def _build_equity_curve(
        self, points: list[dict[str, Any]], df: pd.DataFrame
    ) -> pd.DataFrame:
        """Build an equity series anchored at the first bar."""
        anchor = {
            "timestamp": pd.Timestamp(df["timestamp"].iloc[0]).to_pydatetime(),
            "equity": self.capital,
        }
        curve = pd.DataFrame([anchor] + points)
        curve["timestamp"] = pd.to_datetime(curve["timestamp"])
        curve = curve.sort_values("timestamp").reset_index(drop=True)

        curve["peak"] = curve["equity"].cummax()
        curve["drawdown"] = curve["equity"] - curve["peak"]
        curve["drawdown_pct"] = curve["drawdown"] / curve["peak"] * 100
        return curve

    def compute_stats(
        self, trades: list[ClosedTrade], equity_curve: pd.DataFrame, ending_capital: float
    ) -> dict[str, Any]:
        """Compute performance statistics for a set of trades.

        Args:
            trades: The closed trades.
            equity_curve: Equity over time, with drawdown columns.
            ending_capital: Capital at the end.

        Returns:
            Trade counts, win rate, gross and net profit factor, drawdown,
            Sharpe, expectancy, hold time, and breakdowns by exit reason and
            regime.
        """
        if not trades:
            return {
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": 0.0,
                "net_pnl": 0.0,
                "gross_pnl": 0.0,
                "total_costs": 0.0,
                "max_drawdown": 0.0,
                "max_drawdown_pct": 0.0,
                "sharpe": 0.0,
                "profit_factor_gross": 0.0,
                "profit_factor_net": 0.0,
                "return_pct": 0.0,
            }

        net = np.array([t.net_pnl for t in trades])
        gross = np.array([t.gross_pnl for t in trades])
        wins = net[net > 0]
        losses = net[net <= 0]

        gross_profit_net = float(wins.sum())
        gross_loss_net = float(abs(losses.sum()))
        gross_profit_g = float(gross[gross > 0].sum())
        gross_loss_g = float(abs(gross[gross <= 0].sum()))

        # Sharpe from per-trade returns on starting capital. Annualising
        # per-trade returns assumes a trade a day, so treat this as comparative
        # rather than a literal annual figure.
        returns = net / self.capital
        sharpe = 0.0
        if len(returns) > 1 and returns.std(ddof=1) > 0:
            sharpe = float(returns.mean() / returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))

        max_dd = float(equity_curve["drawdown"].min()) if not equity_curve.empty else 0.0
        max_dd_pct = float(equity_curve["drawdown_pct"].min()) if not equity_curve.empty else 0.0

        by_exit: dict[str, dict[str, Any]] = {}
        for trade in trades:
            bucket = by_exit.setdefault(trade.exit_reason, {"count": 0, "net_pnl": 0.0})
            bucket["count"] += 1
            bucket["net_pnl"] = round(bucket["net_pnl"] + trade.net_pnl, 2)

        by_regime: dict[str, dict[str, Any]] = {}
        for trade in trades:
            key = trade.regime or "UNKNOWN"
            bucket = by_regime.setdefault(key, {"count": 0, "wins": 0, "net_pnl": 0.0})
            bucket["count"] += 1
            bucket["wins"] += 1 if trade.is_winner else 0
            bucket["net_pnl"] = round(bucket["net_pnl"] + trade.net_pnl, 2)
        for bucket in by_regime.values():
            bucket["win_rate"] = round(bucket["wins"] / bucket["count"] * 100, 2)

        r_multiples = [t.r_multiple for t in trades]

        return {
            "total_trades": len(trades),
            "wins": int(len(wins)),
            "losses": int(len(losses)),
            "win_rate": round(float(len(wins) / len(trades) * 100), 2),
            "gross_pnl": round(float(gross.sum()), 2),
            "net_pnl": round(float(net.sum()), 2),
            "total_costs": round(float(sum(t.costs for t in trades)), 2),
            "return_pct": round((ending_capital - self.capital) / self.capital * 100, 2),
            "profit_factor_gross": round(gross_profit_g / gross_loss_g, 2) if gross_loss_g else float("inf"),
            "profit_factor_net": round(gross_profit_net / gross_loss_net, 2) if gross_loss_net else float("inf"),
            "max_drawdown": round(abs(max_dd), 2),
            "max_drawdown_pct": round(abs(max_dd_pct), 2),
            "sharpe": round(sharpe, 2),
            "expectancy": round(float(net.mean()), 2),
            "expectancy_r": round(float(np.mean(r_multiples)), 3),
            "avg_winner": round(float(wins.mean()), 2) if len(wins) else 0.0,
            "avg_loser": round(float(losses.mean()), 2) if len(losses) else 0.0,
            "avg_hold_minutes": round(float(np.mean([t.hold_time_minutes for t in trades])), 1),
            "by_exit_reason": by_exit,
            "by_regime": by_regime,
        }

    # --- Output --------------------------------------------------------------

    def save_results(
        self, result: BacktestResult, output_dir: Path = RESULTS_DIR, tag: str = ""
    ) -> dict[str, Path]:
        """Write trades to CSV and the equity curve to PNG.

        Args:
            result: The backtest to save.
            output_dir: Directory to write into (created if absent).
            tag: Extra filename suffix.

        Returns:
            The paths written, keyed ``"trades"``, ``"equity"``, ``"chart"``.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{result.symbol}_{result.timeframe}_{result.start:%Y%m%d}_{result.end:%Y%m%d}"
        if tag:
            stem = f"{stem}_{tag}"

        paths: dict[str, Path] = {}

        trades_path = output_dir / f"{stem}_trades.csv"
        result.trades_dataframe().to_csv(trades_path, index=False)
        paths["trades"] = trades_path

        equity_path = output_dir / f"{stem}_equity.csv"
        result.equity_curve.to_csv(equity_path, index=False)
        paths["equity"] = equity_path

        chart_path = self.plot_equity_curve(result, output_dir / f"{stem}_equity.png")
        if chart_path:
            paths["chart"] = chart_path

        logger.info("Saved backtest results to %s", output_dir)
        return paths

    def plot_equity_curve(self, result: BacktestResult, path: Path) -> Path | None:
        """Plot equity and drawdown on a dark theme.

        Args:
            result: The backtest to chart.
            path: Where to write the PNG.

        Returns:
            The path written, or None if there was nothing to plot.
        """
        if result.equity_curve.empty or len(result.equity_curve) < 2:
            logger.warning("Not enough equity points to plot a curve.")
            return None

        import matplotlib

        matplotlib.use("Agg")  # headless: no display on a server
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt

        background = "#0e1117"
        panel = "#161a25"
        green = "#26a69a"
        red = "#ef5350"
        text = "#d1d4dc"
        grid = "#2a2e39"

        curve = result.equity_curve
        stats = result.stats
        profitable = result.ending_capital >= result.starting_capital
        line_colour = green if profitable else red

        figure, (top, bottom) = plt.subplots(
            2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
        figure.patch.set_facecolor(background)

        for axis in (top, bottom):
            axis.set_facecolor(panel)
            axis.grid(True, color=grid, linestyle="-", linewidth=0.5, alpha=0.6)
            axis.tick_params(colors=text, labelsize=9)
            for spine in axis.spines.values():
                spine.set_color(grid)

        top.plot(curve["timestamp"], curve["equity"], color=line_colour, linewidth=1.8, zorder=3)
        top.fill_between(
            curve["timestamp"], result.starting_capital, curve["equity"],
            where=curve["equity"] >= result.starting_capital,
            color=green, alpha=0.15, interpolate=True, zorder=2,
        )
        top.fill_between(
            curve["timestamp"], result.starting_capital, curve["equity"],
            where=curve["equity"] < result.starting_capital,
            color=red, alpha=0.15, interpolate=True, zorder=2,
        )
        top.axhline(result.starting_capital, color=text, linestyle="--", linewidth=0.8, alpha=0.5, zorder=1)

        top.set_title(
            f"{result.strategy}  |  {result.symbol} {result.timeframe}  |  "
            f"{result.start:%d %b %Y} - {result.end:%d %b %Y}",
            color=text, fontsize=13, fontweight="bold", pad=14,
        )
        top.set_ylabel("Equity (₹)", color=text, fontsize=10)

        caption = (
            f"Net ₹{stats['net_pnl']:,.0f} ({stats['return_pct']:+.2f}%)   |   "
            f"{stats['total_trades']} trades   |   {stats['win_rate']:.1f}% win   |   "
            f"PF {_fmt_pf(stats['profit_factor_net'])} net   |   "
            f"Max DD {stats['max_drawdown_pct']:.2f}%   |   Sharpe {stats['sharpe']:.2f}"
        )
        top.text(
            0.5, 0.97, caption, transform=top.transAxes, color=text, fontsize=9,
            ha="center", va="top",
            bbox={"facecolor": background, "edgecolor": grid, "boxstyle": "round,pad=0.5", "alpha": 0.9},
        )

        bottom.fill_between(curve["timestamp"], curve["drawdown_pct"], 0, color=red, alpha=0.4)
        bottom.plot(curve["timestamp"], curve["drawdown_pct"], color=red, linewidth=1.0)
        bottom.set_ylabel("Drawdown (%)", color=text, fontsize=10)
        bottom.set_xlabel("")

        bottom.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        figure.autofmt_xdate(rotation=0, ha="center")
        figure.tight_layout()
        figure.savefig(path, dpi=140, facecolor=background)
        plt.close(figure)

        logger.info("Equity curve written to %s", path)
        return path


def _fmt_pf(value: float) -> str:
    """Format a profit factor, keeping infinity readable."""
    return "inf" if value == float("inf") else f"{value:.2f}"
