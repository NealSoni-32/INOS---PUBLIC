"""Trade journal: durable trade history, weekly review, and mistake detection.

Every closed trade lands in a SQLite table. On top of that sit two things:

* :meth:`TradeJournal.weekly_summary` — the numbers you'd want in a review:
  win rate, average winner and loser, profit factor, best and worst, and a
  breakdown by market regime.
* :meth:`TradeJournal.detect_mistakes` — pattern flags, in plain English, e.g.
  "70% of losses this week were in RANGING markets". These are *observations*,
  not instructions; ``analysis.adaptive_engine`` decides what to do about them.

Adaptations are journalled too, so the reasoning behind every parameter change
stays auditable.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Iterator

import pandas as pd

from config.settings import JOURNAL_DB_PATH

logger = logging.getLogger(__name__)

#: Minimum losses in a week before a pattern claim is worth making.
MIN_LOSSES_FOR_PATTERN: Final[int] = 3
#: Share of losses concentrated in one bucket before we flag it.
PATTERN_THRESHOLD: Final[float] = 0.6

_TRADES_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    entry_time TEXT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry REAL NOT NULL,
    exit REAL NOT NULL,
    quantity INTEGER NOT NULL,
    gross_pnl REAL NOT NULL,
    pnl REAL NOT NULL,
    costs REAL NOT NULL,
    reason TEXT,
    exit_reason TEXT,
    regime TEXT,
    hold_time_minutes REAL,
    r_multiple REAL,
    strategy TEXT,
    mode TEXT NOT NULL DEFAULT 'paper'
);
"""

_ADAPTATIONS_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS adaptations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    trigger TEXT NOT NULL,
    change TEXT NOT NULL,
    explanation TEXT NOT NULL,
    params_json TEXT
);
"""

_INDEXES: Final[tuple[str, ...]] = (
    "CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol);",
    "CREATE INDEX IF NOT EXISTS idx_trades_regime ON trades(regime);",
)


@dataclass
class TradeRecord:
    """One completed trade, as journalled.

    Attributes:
        timestamp: Exit time — the trade's canonical time.
        symbol: Instrument.
        direction: ``"LONG"`` or ``"SHORT"``.
        entry: Entry fill price.
        exit: Exit fill price.
        quantity: Units traded.
        gross_pnl: P&L before costs.
        pnl: Net P&L after costs.
        costs: Total costs charged.
        reason: Why the trade was taken.
        exit_reason: Why it closed.
        regime: Market regime at entry.
        hold_time_minutes: Minutes held.
        r_multiple: Result in R.
        entry_time: When the position opened.
        strategy: Strategy name.
        mode: ``"paper"``, ``"live"``, or ``"backtest"``.
    """

    timestamp: datetime
    symbol: str
    direction: str
    entry: float
    exit: float
    quantity: int
    gross_pnl: float
    pnl: float
    costs: float
    reason: str = ""
    exit_reason: str = ""
    regime: str = "UNKNOWN"
    hold_time_minutes: float = 0.0
    r_multiple: float = 0.0
    entry_time: datetime | None = None
    strategy: str = ""
    mode: str = "paper"


@dataclass
class Mistake:
    """A detected pattern in recent losses.

    Attributes:
        pattern: Short machine-readable tag, e.g. ``"regime_concentration"``.
        message: Plain-English description.
        severity: ``"info"``, ``"warning"``, or ``"critical"``.
        evidence: The numbers behind the claim.
    """

    pattern: str
    message: str
    severity: str = "warning"
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return the mistake as a plain dict."""
        return {
            "pattern": self.pattern,
            "message": self.message,
            "severity": self.severity,
            "evidence": self.evidence,
        }


class TradeJournal:
    """SQLite-backed trade history with review and pattern detection.

    Args:
        db_path: Where journal.db lives. ``":memory:"`` works for tests.
    """

    def __init__(self, db_path: Path | str = JOURNAL_DB_PATH) -> None:
        self.db_path = str(db_path)
        # An in-memory DB dies with its connection, so hold one open for the
        # journal's lifetime instead of connecting per call.
        self._shared: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._shared = sqlite3.connect(self.db_path)
            self._shared.row_factory = sqlite3.Row
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection, committing on success."""
        if self._shared is not None:
            yield self._shared
            self._shared.commit()
            return

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(_TRADES_SCHEMA)
            connection.execute(_ADAPTATIONS_SCHEMA)
            for index in _INDEXES:
                connection.execute(index)
        logger.debug("Journal schema ready at %s.", self.db_path)

    # --- Writing -------------------------------------------------------------

    def record(self, trade: TradeRecord) -> int:
        """Persist a completed trade.

        Args:
            trade: The trade to store.

        Returns:
            The new row's id.
        """
        payload = asdict(trade)
        payload["timestamp"] = trade.timestamp.isoformat()
        payload["entry_time"] = trade.entry_time.isoformat() if trade.entry_time else None

        columns = ", ".join(payload)
        placeholders = ", ".join(f":{key}" for key in payload)

        with self._connect() as connection:
            cursor = connection.execute(
                f"INSERT INTO trades ({columns}) VALUES ({placeholders})", payload
            )
            trade_id = int(cursor.lastrowid or 0)

        logger.info(
            "JOURNAL | #%s | %s %s %s @ %.2f -> %.2f | net %.2f | %s | %s",
            trade_id,
            trade.direction,
            trade.quantity,
            trade.symbol,
            trade.entry,
            trade.exit,
            trade.pnl,
            trade.exit_reason,
            trade.regime,
        )
        return trade_id

    def record_adaptation(
        self, trigger: str, change: str, explanation: str, params: dict[str, Any] | None = None
    ) -> int:
        """Log a strategy adaptation and the reasoning behind it.

        Args:
            trigger: What prompted it, e.g. ``"win_rate_below_floor"``.
            change: What changed, e.g. ``"min_body_ratio 0.35 -> 0.45"``.
            explanation: Plain-English reasoning shown to the user.
            params: The resulting parameter set.

        Returns:
            The new row's id.
        """
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO adaptations (timestamp, trigger, change, explanation, params_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (datetime.now().isoformat(), trigger, change, explanation, json.dumps(params or {})),
            )
            adaptation_id = int(cursor.lastrowid or 0)

        logger.info("ADAPTATION | %s | %s | %s", trigger, change, explanation)
        return adaptation_id

    # --- Reading -------------------------------------------------------------

    def fetch_trades(
        self,
        since: datetime | date | None = None,
        until: datetime | date | None = None,
        symbol: str | None = None,
        mode: str | None = None,
    ) -> pd.DataFrame:
        """Query trades as a DataFrame.

        Args:
            since: Only trades at or after this time.
            until: Only trades at or before this time.
            symbol: Restrict to one instrument.
            mode: Restrict to ``"paper"``, ``"live"``, or ``"backtest"``.

        Returns:
            Matching trades, oldest first. Empty (with the right columns) if none.
        """
        query = "SELECT * FROM trades WHERE 1=1"
        params: list[Any] = []

        if since is not None:
            query += " AND timestamp >= ?"
            params.append(_as_iso(since))
        if until is not None:
            query += " AND timestamp <= ?"
            params.append(_as_iso(until, end_of_day=True))
        if symbol:
            query += " AND symbol = ?"
            params.append(symbol.upper())
        if mode:
            query += " AND mode = ?"
            params.append(mode)

        query += " ORDER BY timestamp ASC"

        with self._connect() as connection:
            df = pd.read_sql_query(query, connection, params=params)

        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            if "entry_time" in df.columns:
                df["entry_time"] = pd.to_datetime(df["entry_time"])
        return df

    def fetch_adaptations(self, limit: int = 50) -> pd.DataFrame:
        """Return the most recent adaptations, newest first.

        Args:
            limit: Maximum rows to return.

        Returns:
            The adaptation log.
        """
        with self._connect() as connection:
            df = pd.read_sql_query(
                "SELECT * FROM adaptations ORDER BY timestamp DESC LIMIT ?", connection, params=[limit]
            )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    # --- Review --------------------------------------------------------------

    def summarise(self, trades: pd.DataFrame) -> dict[str, Any]:
        """Compute performance statistics over a set of trades.

        Args:
            trades: Rows from :meth:`fetch_trades`.

        Returns:
            Win rate, average winner/loser, profit factor, expectancy, best and
            worst trades, hold time, and a per-regime breakdown.
        """
        if trades.empty:
            return {"trades": 0, "win_rate": 0.0, "net_pnl": 0.0, "by_regime": {}}

        wins = trades[trades["pnl"] > 0]
        losses = trades[trades["pnl"] <= 0]

        gross_profit = float(wins["pnl"].sum())
        gross_loss = abs(float(losses["pnl"].sum()))

        summary: dict[str, Any] = {
            "trades": int(len(trades)),
            "wins": int(len(wins)),
            "losses": int(len(losses)),
            "win_rate": round(len(wins) / len(trades) * 100, 2),
            "net_pnl": round(float(trades["pnl"].sum()), 2),
            "gross_pnl": round(float(trades["gross_pnl"].sum()), 2),
            "total_costs": round(float(trades["costs"].sum()), 2),
            "avg_winner": round(float(wins["pnl"].mean()), 2) if len(wins) else 0.0,
            "avg_loser": round(float(losses["pnl"].mean()), 2) if len(losses) else 0.0,
            "best_trade": round(float(trades["pnl"].max()), 2),
            "worst_trade": round(float(trades["pnl"].min()), 2),
            "avg_hold_minutes": round(float(trades["hold_time_minutes"].mean()), 1),
            "expectancy": round(float(trades["pnl"].mean()), 2),
            # An infinite profit factor (no losers) is a small sample, not an edge.
            "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss > 0 else float("inf"),
        }

        summary["by_regime"] = {
            str(regime): {
                "trades": int(len(group)),
                "wins": int((group["pnl"] > 0).sum()),
                "win_rate": round(float((group["pnl"] > 0).mean() * 100), 2),
                "net_pnl": round(float(group["pnl"].sum()), 2),
            }
            for regime, group in trades.groupby("regime")
        }

        summary["by_exit_reason"] = {
            str(reason): {
                "trades": int(len(group)),
                "net_pnl": round(float(group["pnl"].sum()), 2),
            }
            for reason, group in trades.groupby("exit_reason")
        }
        return summary

    def weekly_summary(self, week_ending: date | None = None) -> dict[str, Any]:
        """Review the trailing 7 days.

        Args:
            week_ending: Last day of the window. Defaults to today.

        Returns:
            The summary from :meth:`summarise`, plus the window and any detected
            mistakes.
        """
        week_ending = week_ending or date.today()
        week_start = week_ending - timedelta(days=6)

        trades = self.fetch_trades(since=week_start, until=week_ending)
        summary = self.summarise(trades)
        summary["week_start"] = week_start.isoformat()
        summary["week_end"] = week_ending.isoformat()
        summary["mistakes"] = [m.as_dict() for m in self.detect_mistakes(trades)]

        logger.info(
            "WEEKLY | %s to %s | %s trades | win rate %.1f%% | net %.2f",
            week_start,
            week_ending,
            summary["trades"],
            summary.get("win_rate", 0.0),
            summary.get("net_pnl", 0.0),
        )
        return summary

    # --- Mistake detection ---------------------------------------------------

    def detect_mistakes(self, trades: pd.DataFrame) -> list[Mistake]:
        """Flag patterns worth a human's attention.

        Only claims a pattern once there are enough losses for the share to mean
        anything — 2 of 2 losses in one regime is noise, not a pattern.

        Args:
            trades: Rows from :meth:`fetch_trades`.

        Returns:
            The detected patterns, possibly empty.
        """
        if trades.empty:
            return []

        mistakes: list[Mistake] = []
        losses = trades[trades["pnl"] <= 0]

        if len(losses) >= MIN_LOSSES_FOR_PATTERN:
            mistakes.extend(self._concentration(losses, "regime", "regime_concentration"))
            mistakes.extend(self._concentration(losses, "symbol", "symbol_concentration"))
            mistakes.extend(self._concentration(losses, "direction", "direction_concentration"))

        # Costs eating the edge.
        gross = float(trades["gross_pnl"].sum())
        costs = float(trades["costs"].sum())
        if gross > 0 and costs > gross * 0.5:
            mistakes.append(
                Mistake(
                    pattern="costs_eating_edge",
                    message=(
                        f"Costs (₹{costs:,.0f}) ate {costs / gross:.0%} of gross profit "
                        f"(₹{gross:,.0f}). The edge is real but the trade size or frequency "
                        f"isn't clearing the fee floor."
                    ),
                    severity="warning",
                    evidence={"gross_pnl": gross, "costs": costs},
                )
            )

        # Winners smaller than losers.
        wins = trades[trades["pnl"] > 0]
        if len(wins) >= 2 and len(losses) >= 2:
            avg_win = float(wins["pnl"].mean())
            avg_loss = abs(float(losses["pnl"].mean()))
            if avg_loss > avg_win:
                mistakes.append(
                    Mistake(
                        pattern="losers_bigger_than_winners",
                        message=(
                            f"Average loser (₹{avg_loss:,.0f}) is bigger than average winner "
                            f"(₹{avg_win:,.0f}). Winners are being cut early or stops are too wide."
                        ),
                        severity="warning",
                        evidence={"avg_winner": avg_win, "avg_loser": -avg_loss},
                    )
                )

        win_rate = float((trades["pnl"] > 0).mean() * 100)
        if len(trades) >= 10 and win_rate < 40:
            mistakes.append(
                Mistake(
                    pattern="low_win_rate",
                    message=(
                        f"Win rate is {win_rate:.0f}% across {len(trades)} trades. "
                        f"Entry filters are letting through setups that don't work."
                    ),
                    severity="critical",
                    evidence={"win_rate": win_rate, "trades": int(len(trades))},
                )
            )

        for mistake in mistakes:
            logger.warning("MISTAKE FLAGGED | %s | %s", mistake.pattern, mistake.message)
        return mistakes

    @staticmethod
    def _concentration(losses: pd.DataFrame, column: str, pattern: str) -> list[Mistake]:
        """Flag a bucket of ``column`` holding most of the losses."""
        if column not in losses.columns:
            return []

        counts = losses[column].value_counts()
        if counts.empty:
            return []

        top, count = str(counts.index[0]), int(counts.iloc[0])
        share = count / len(losses)
        if share < PATTERN_THRESHOLD:
            return []

        noun = {"regime": "markets", "symbol": "trades", "direction": "trades"}[column]
        return [
            Mistake(
                pattern=pattern,
                message=(
                    f"{share:.0%} of losses ({count}/{len(losses)}) were in {top} {noun}. "
                    f"That's where the money is going."
                ),
                severity="warning",
                evidence={column: top, "losses": count, "total_losses": int(len(losses)), "share": share},
            )
        ]

    def format_weekly_report(self, summary: dict[str, Any]) -> str:
        """Render a weekly summary as human-readable text for the CLI or Telegram.

        Args:
            summary: The dict from :meth:`weekly_summary`.

        Returns:
            A formatted multi-line report.
        """
        if not summary.get("trades"):
            return (
                f"Week {summary.get('week_start')} to {summary.get('week_end')}: no trades recorded."
            )

        profit_factor = summary["profit_factor"]
        pf_text = "inf (no losers)" if profit_factor == float("inf") else f"{profit_factor:.2f}"

        lines = [
            f"Week {summary['week_start']} to {summary['week_end']}",
            "=" * 46,
            f"Trades:        {summary['trades']}  ({summary['wins']}W / {summary['losses']}L)",
            f"Win rate:      {summary['win_rate']:.1f}%",
            f"Net P&L:       ₹{summary['net_pnl']:,.2f}",
            f"Gross P&L:     ₹{summary['gross_pnl']:,.2f}   (costs ₹{summary['total_costs']:,.2f})",
            f"Profit factor: {pf_text}",
            f"Avg winner:    ₹{summary['avg_winner']:,.2f}",
            f"Avg loser:     ₹{summary['avg_loser']:,.2f}",
            f"Best / worst:  ₹{summary['best_trade']:,.2f} / ₹{summary['worst_trade']:,.2f}",
            f"Avg hold:      {summary['avg_hold_minutes']:.0f} min",
        ]

        if summary.get("by_regime"):
            lines += ["", "By regime:"]
            for regime, stats in summary["by_regime"].items():
                lines.append(
                    f"  {regime:<10} {stats['trades']:>3} trades  "
                    f"{stats['win_rate']:>5.1f}% win  ₹{stats['net_pnl']:>10,.2f}"
                )

        if summary.get("mistakes"):
            lines += ["", "Flagged patterns:"]
            lines += [f"  [{m['severity']}] {m['message']}" for m in summary["mistakes"]]

        return "\n".join(lines)


def _as_iso(value: datetime | date, end_of_day: bool = False) -> str:
    """Render a date or datetime as an ISO string for SQLite comparison."""
    if isinstance(value, datetime):
        return value.isoformat()
    time_part = "23:59:59.999999" if end_of_day else "00:00:00"
    return f"{value.isoformat()}T{time_part}"
