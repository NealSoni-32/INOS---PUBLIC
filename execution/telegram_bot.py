"""Telegram control surface and alerting.

Talks to the Telegram Bot API over plain HTTPS via ``requests``. There is no
python-telegram-bot dependency on purpose: the bot needs long-polling,
``sendMessage``, and a scheduler, and that is a small enough surface that a
library would be more weight than help.

What it does:

* **Commands** — ``/status``, ``/pnl``, ``/trades``, ``/regime``, ``/stop``,
  ``/start``.
* **Signal alerts** — pushed on LONG/SHORT only. WAIT is the normal state and
  alerting on it would train you to ignore the bot.
* **Daily summary** at 16:00 IST and **weekly review** on Saturday.

Messages are written in plain language, not trader shorthand:

    🟢 BUYING Nifty @ 24,350 | SL: 24,280 | Target: 24,490
    Why: 4 green candles + breakout confirmed in trending market

Only ``ADMIN_CHAT_ID`` is obeyed. Anything else that finds the bot is logged and
ignored — the token is a bearer credential, and ``/stop`` is not something a
stranger gets to call.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable, Final

import pytz
import requests
from dotenv import load_dotenv

from analysis.trade_journal import TradeJournal
from config.settings import TIMEZONE
from strategies.base_strategy import Signal

logger = logging.getLogger(__name__)

load_dotenv()

API_BASE: Final[str] = "https://api.telegram.org"
POLL_TIMEOUT: Final[int] = 30
IST = pytz.timezone(TIMEZONE)

#: Friendly names, so alerts read like English rather than tickers.
DISPLAY_NAMES: Final[dict[str, str]] = {
    "NIFTY": "Nifty",
    "BANKNIFTY": "Bank Nifty",
    "GOLD": "Gold",
}


class TelegramError(Exception):
    """Raised when the Telegram API rejects a request."""


@dataclass
class BotContext:
    """The live objects the bot reports on.

    Attributes:
        trader: The active paper or live trader.
        journal: Trade journal.
        regime_provider: Returns ``{symbol: regime_name}`` for ``/regime``.
        price_provider: Returns ``{symbol: last_price}`` for marking positions.
        on_stop: Called when the user sends ``/stop``.
        on_start: Called when the user sends ``/start``.
        mode: ``"paper"`` or ``"live"``, shown in ``/status``.
    """

    trader: Any = None
    journal: TradeJournal | None = None
    regime_provider: Callable[[], dict[str, str]] | None = None
    price_provider: Callable[[], dict[str, float]] | None = None
    on_stop: Callable[[], None] | None = None
    on_start: Callable[[], None] | None = None
    mode: str = "paper"


class TelegramBot:
    """Telegram bot for control and alerts.

    Args:
        token: Bot token from @BotFather. Defaults to ``$TELEGRAM_BOT_TOKEN``.
        chat_id: The only chat allowed to command the bot. Defaults to
            ``$ADMIN_CHAT_ID``.
        context: The objects to report on.

    Raises:
        TelegramError: If the token or chat id is missing.
    """

    def __init__(
        self,
        token: str | None = None,
        chat_id: str | None = None,
        context: BotContext | None = None,
    ) -> None:
        self.token = token or os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = str(chat_id or os.getenv("ADMIN_CHAT_ID") or "")
        self.context = context or BotContext()

        if not self.token:
            raise TelegramError("Missing TELEGRAM_BOT_TOKEN in .env.")
        if not self.chat_id:
            raise TelegramError("Missing ADMIN_CHAT_ID in .env.")

        self.running = False
        self.paused = False
        self._offset: int | None = None
        self._session = requests.Session()

    # --- Transport -----------------------------------------------------------

    @property
    def _url(self) -> str:
        return f"{API_BASE}/bot{self.token}"

    def _call(self, method: str, http_timeout: int = 15, **params: Any) -> dict[str, Any]:
        """Call a Bot API method.

        Args:
            method: API method name, e.g. ``"sendMessage"``.
            http_timeout: Socket timeout for the HTTP request. Named distinctly
                from Telegram's own ``timeout`` parameter (long-poll seconds),
                which callers pass through ``**params``.
            **params: Method parameters, sent verbatim to Telegram.

        Returns:
            The ``result`` payload.

        Raises:
            TelegramError: If the request fails or Telegram returns not-ok.
        """
        try:
            response = self._session.post(f"{self._url}/{method}", data=params, timeout=http_timeout)
        except requests.RequestException as exc:
            raise TelegramError(f"Telegram {method} failed: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise TelegramError(f"Telegram {method} returned non-JSON: {response.text[:200]}") from exc

        if not payload.get("ok"):
            raise TelegramError(f"Telegram {method} rejected: {payload.get('description')}")
        return payload.get("result", {})

    def send_message(self, text: str, chat_id: str | None = None) -> bool:
        """Send a message, never raising.

        A failed alert must not take the trading loop down with it.

        Args:
            text: Message body (HTML formatting enabled).
            chat_id: Destination. Defaults to the admin chat.

        Returns:
            True if Telegram accepted it.
        """
        try:
            self._call(
                "sendMessage",
                chat_id=chat_id or self.chat_id,
                text=text,
                parse_mode="HTML",
                disable_web_page_preview=True,
            )
            logger.info("Telegram sent | %s", text.split("\n")[0][:80])
            return True
        except TelegramError as exc:
            logger.error("Telegram send failed: %s", exc)
            return False

    def verify(self) -> str:
        """Confirm the token works.

        Returns:
            The bot's username.

        Raises:
            TelegramError: If the token is rejected.
        """
        me = self._call("getMe")
        username = me.get("username", "unknown")
        logger.info("Telegram bot authenticated as @%s", username)
        return username

    # --- Alerts --------------------------------------------------------------

    def alert_signal(self, symbol: str, signal: Signal, quantity: int | None = None) -> bool:
        """Announce an actionable signal in plain language.

        WAIT signals are deliberately silent.

        Args:
            symbol: Instrument.
            signal: The strategy's signal.
            quantity: Size, when the risk manager has approved one.

        Returns:
            True if a message was sent.
        """
        if not signal.is_actionable:
            logger.debug("No alert for WAIT on %s.", symbol)
            return False

        name = DISPLAY_NAMES.get(symbol.upper(), symbol.title())
        buying = signal.signal == "LONG"
        emoji = "🟢" if buying else "🔴"
        verb = "BUYING" if buying else "SELLING"

        lines = [
            f"{emoji} <b>{verb} {name}</b> @ {signal.entry:,.2f}",
            f"SL: {signal.stop_loss:,.2f} | Target: {signal.take_profit:,.2f}",
        ]
        if quantity:
            lines.append(f"Size: {quantity:,} units")
        lines.append(f"Why: {signal.reason}")
        if signal.confidence:
            lines.append(f"Confidence: {signal.confidence:.0%}")

        return self.send_message("\n".join(lines))

    def alert_exit(self, trade: Any) -> bool:
        """Announce a closed trade.

        Args:
            trade: A ``ClosedTrade``.

        Returns:
            True if a message was sent.
        """
        name = DISPLAY_NAMES.get(trade.symbol.upper(), trade.symbol.title())
        won = trade.net_pnl > 0
        emoji = "✅" if won else "❌"
        verdict = "PROFIT" if won else "LOSS"

        return self.send_message(
            f"{emoji} <b>CLOSED {name}</b> — {verdict} ₹{trade.net_pnl:,.2f}\n"
            f"{trade.direction} {trade.quantity:,} @ {trade.entry:,.2f} → {trade.exit:,.2f}\n"
            f"Reason: {_humanise_exit(trade.exit_reason)} | Held: {trade.hold_time_minutes:.0f} min"
        )

    # --- Commands ------------------------------------------------------------

    def cmd_status(self) -> str:
        """Render the ``/status`` reply."""
        trader = self.context.trader
        if trader is None:
            return "No trader is attached. The bot is running in alert-only mode."

        prices = self.context.price_provider() if self.context.price_provider else {}
        risk = trader.risk_manager.snapshot()
        state = "PAUSED" if self.paused else ("HALTED (daily loss limit)" if risk["halted"] else "RUNNING")

        lines = [
            f"<b>Status: {state}</b> ({self.context.mode})",
            f"Capital: ₹{trader.capital:,.2f}",
            f"Equity: ₹{trader.equity(prices):,.2f}",
            f"Today's P&L: ₹{risk['daily_pnl']:,.2f}",
            f"Loss budget left: ₹{risk['daily_loss_remaining']:,.2f}",
            f"Open positions: {len(trader.open_positions)}/{risk['max_open_positions']}",
        ]

        for position in trader.open_positions:
            price = prices.get(position.symbol)
            name = DISPLAY_NAMES.get(position.symbol, position.symbol)
            if price:
                pnl = position.unrealised_pnl(price)
                marker = "🟢" if pnl >= 0 else "🔴"
                lines.append(
                    f"  {marker} {position.direction} {name} @ {position.entry:,.2f} "
                    f"→ {price:,.2f} ({pnl:+,.2f}, {position.r_multiple(price):+.1f}R)"
                )
            else:
                lines.append(f"  ⚪ {position.direction} {name} @ {position.entry:,.2f}")
        return "\n".join(lines)

    def cmd_pnl(self) -> str:
        """Render the ``/pnl`` reply."""
        trader = self.context.trader
        if trader is None:
            return "No trader is attached."

        summary = trader.daily_summary(date.today())
        if not summary["trades"]:
            return (
                f"No trades closed today.\n"
                f"Capital: ₹{trader.capital:,.2f} | Open: {summary['open_positions']}"
            )

        emoji = "🟢" if summary["net_pnl"] >= 0 else "🔴"
        return "\n".join(
            [
                f"{emoji} <b>Today: ₹{summary['net_pnl']:,.2f}</b>",
                f"Trades: {summary['trades']} ({summary['wins']}W / {summary['losses']}L) "
                f"— {summary['win_rate']:.0f}% win",
                f"Gross: ₹{summary['gross_pnl']:,.2f} | Costs: ₹{summary['costs']:,.2f}",
                f"Best: ₹{summary['best_trade']:,.2f} | Worst: ₹{summary['worst_trade']:,.2f}",
                f"Capital: ₹{summary['capital']:,.2f}",
            ]
        )

    def cmd_trades(self, limit: int = 10) -> str:
        """Render the ``/trades`` reply.

        Args:
            limit: How many recent trades to list.
        """
        if self.context.journal is None:
            return "No journal is attached."

        trades = self.context.journal.fetch_trades()
        if trades.empty:
            return "No trades recorded yet."

        lines = [f"<b>Last {min(limit, len(trades))} trades</b>"]
        for row in trades.tail(limit).itertuples():
            marker = "🟢" if row.pnl > 0 else "🔴"
            name = DISPLAY_NAMES.get(row.symbol, row.symbol)
            lines.append(
                f"{marker} {row.timestamp:%d %b %H:%M} {row.direction} {name} "
                f"{row.entry:,.1f}→{row.exit:,.1f} ₹{row.pnl:+,.0f} ({_humanise_exit(row.exit_reason)})"
            )
        return "\n".join(lines)

    def cmd_regime(self) -> str:
        """Render the ``/regime`` reply."""
        if self.context.regime_provider is None:
            return "No regime provider is attached."

        try:
            regimes = self.context.regime_provider()
        except Exception as exc:
            logger.exception("Regime lookup failed: %s", exc)
            return f"Could not read the market regime: {exc}"

        if not regimes:
            return "No regime data available."

        icons = {"TRENDING": "📈", "RANGING": "↔️", "VOLATILE": "⚡", "UNKNOWN": "❓"}
        explain = {
            "TRENDING": "trading normally",
            "RANGING": "sitting out — chop",
            "VOLATILE": "sitting out — too wild",
            "UNKNOWN": "not enough data",
        }
        lines = ["<b>Market regime</b>"]
        for symbol, regime in regimes.items():
            name = DISPLAY_NAMES.get(symbol, symbol)
            lines.append(f"{icons.get(regime, '❓')} {name}: {regime.title()} — {explain.get(regime, '')}")
        return "\n".join(lines)

    def cmd_stop(self) -> str:
        """Pause new entries. Open positions keep their stops."""
        self.paused = True
        if self.context.on_stop:
            self.context.on_stop()
        logger.warning("Telegram /stop — new entries paused by user.")
        return (
            "⏸ <b>Paused.</b> No new positions will be opened.\n"
            "Open positions keep running with their stops. Send /start to resume."
        )

    def cmd_start(self) -> str:
        """Resume trading, or greet on first contact."""
        was_paused = self.paused
        self.paused = False
        if self.context.on_start:
            self.context.on_start()

        if was_paused:
            logger.info("Telegram /start — trading resumed by user.")
            return "▶️ <b>Resumed.</b> Scanning for setups again."
        return (
            "👋 <b>Trading bot online.</b>\n\n"
            "/status — capital, positions, P&L\n"
            "/pnl — today's numbers\n"
            "/trades — recent trades\n"
            "/regime — what the market is doing\n"
            "/stop — pause new entries\n"
            "/start — resume"
        )

    def handle_command(self, text: str) -> str:
        """Route a command to its handler.

        Args:
            text: The raw message text.

        Returns:
            The reply to send.
        """
        command = text.strip().split()[0].lower().split("@")[0]
        handlers: dict[str, Callable[[], str]] = {
            "/status": self.cmd_status,
            "/pnl": self.cmd_pnl,
            "/trades": self.cmd_trades,
            "/regime": self.cmd_regime,
            "/stop": self.cmd_stop,
            "/start": self.cmd_start,
            "/help": self.cmd_start,
        }

        handler = handlers.get(command)
        if handler is None:
            return f"Unknown command {command}. Try /status, /pnl, /trades, /regime, /stop, /start."

        try:
            return handler()
        except Exception as exc:
            logger.exception("Command %s failed: %s", command, exc)
            return f"Something broke handling {command}: {exc}"

    # --- Summaries -----------------------------------------------------------

    def send_daily_summary(self) -> bool:
        """Send the 16:00 IST daily summary.

        Returns:
            True if a message was sent.
        """
        trader = self.context.trader
        if trader is None:
            return False

        summary = trader.daily_summary(date.today())
        today = datetime.now(IST).strftime("%d %b %Y")

        if not summary["trades"]:
            return self.send_message(
                f"📊 <b>Daily summary — {today}</b>\n"
                f"No trades today. {summary['rejected_signals']} signal(s) were filtered out.\n"
                f"Capital: ₹{trader.capital:,.2f}"
            )

        emoji = "🟢" if summary["net_pnl"] >= 0 else "🔴"
        return self.send_message(
            "\n".join(
                [
                    f"📊 <b>Daily summary — {today}</b>",
                    f"{emoji} Net: ₹{summary['net_pnl']:,.2f}",
                    f"Trades: {summary['trades']} ({summary['wins']}W / {summary['losses']}L) "
                    f"— {summary['win_rate']:.0f}% win",
                    f"Costs: ₹{summary['costs']:,.2f}",
                    f"Best: ₹{summary['best_trade']:,.2f} | Worst: ₹{summary['worst_trade']:,.2f}",
                    f"Avg hold: {summary['avg_hold_minutes']:.0f} min",
                    f"Capital: ₹{summary['capital']:,.2f}",
                ]
            )
        )

    def send_weekly_summary(self) -> bool:
        """Send the Saturday weekly review, including regime and adaptations.

        Returns:
            True if a message was sent.
        """
        if self.context.journal is None:
            return False

        summary = self.context.journal.weekly_summary()
        if not summary.get("trades"):
            return self.send_message("📅 <b>Weekly review</b>\nNo trades this week.")

        emoji = "🟢" if summary["net_pnl"] >= 0 else "🔴"
        pf = summary["profit_factor"]
        lines = [
            f"📅 <b>Weekly review — {summary['week_start']} to {summary['week_end']}</b>",
            f"{emoji} Net: ₹{summary['net_pnl']:,.2f} (costs ₹{summary['total_costs']:,.2f})",
            f"Trades: {summary['trades']} ({summary['wins']}W / {summary['losses']}L) "
            f"— {summary['win_rate']:.0f}% win",
            f"Profit factor: {'inf' if pf == float('inf') else f'{pf:.2f}'}",
            f"Avg winner: ₹{summary['avg_winner']:,.2f} | Avg loser: ₹{summary['avg_loser']:,.2f}",
        ]

        if summary.get("by_regime"):
            lines.append("\n<b>By regime</b>")
            for regime, stats in summary["by_regime"].items():
                lines.append(
                    f"  {regime.title()}: {stats['trades']} trades, "
                    f"{stats['win_rate']:.0f}% win, ₹{stats['net_pnl']:,.0f}"
                )

        if summary.get("mistakes"):
            lines.append("\n<b>Patterns spotted</b>")
            lines += [f"  ⚠️ {m['message']}" for m in summary["mistakes"]]

        adaptations = self.context.journal.fetch_adaptations(limit=5)
        if not adaptations.empty:
            lines.append("\n<b>Adaptations</b>")
            lines += [f"  🔧 {row.explanation}" for row in adaptations.itertuples()]

        return self.send_message("\n".join(lines))

    # --- Polling -------------------------------------------------------------

    def poll_once(self) -> int:
        """Fetch and handle any pending updates.

        Returns:
            How many updates were handled.
        """
        try:
            # timeout= is Telegram's long-poll duration; the socket must outlive it.
            updates = self._call(
                "getUpdates",
                http_timeout=POLL_TIMEOUT + 10,
                offset=self._offset,
                timeout=POLL_TIMEOUT,
                allowed_updates='["message"]',
            )
        except TelegramError as exc:
            logger.error("Poll failed: %s", exc)
            return 0

        handled = 0
        for update in updates:
            self._offset = update["update_id"] + 1
            message = update.get("message") or {}
            text = message.get("text", "")
            sender = str(message.get("chat", {}).get("id", ""))

            if not text.startswith("/"):
                continue

            # The token is a bearer credential; anyone who finds it must not be
            # able to halt trading or read the account.
            if sender != self.chat_id:
                logger.warning("Ignoring command %r from unauthorised chat %s.", text, sender)
                self.send_message("Not authorised.", chat_id=sender)
                continue

            logger.info("Telegram command | %s", text)
            self.send_message(self.handle_command(text))
            handled += 1
        return handled

    def build_scheduler(self) -> Any:
        """Build a scheduler for the daily and weekly summaries.

        Returns:
            A started ``BackgroundScheduler`` (16:00 IST daily, Saturday 17:00 IST weekly).
        """
        from apscheduler.schedulers.background import BackgroundScheduler

        scheduler = BackgroundScheduler(timezone=IST)
        scheduler.add_job(
            self.send_daily_summary, "cron", hour=16, minute=0, id="daily_summary", replace_existing=True
        )
        scheduler.add_job(
            self.send_weekly_summary,
            "cron",
            day_of_week="sat",
            hour=17,
            minute=0,
            id="weekly_summary",
            replace_existing=True,
        )
        scheduler.start()
        logger.info("Scheduler started: daily summary 16:00 IST, weekly review Saturday 17:00 IST.")
        return scheduler

    def run(self, with_scheduler: bool = True) -> None:
        """Poll for commands until stopped.

        Args:
            with_scheduler: Also run the daily/weekly summary jobs.
        """
        self.running = True
        username = self.verify()
        scheduler = self.build_scheduler() if with_scheduler else None

        self.send_message(f"🤖 Bot connected as @{username}. Send /start for commands.")
        logger.info("Telegram polling loop started.")

        try:
            while self.running:
                self.poll_once()
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Telegram bot interrupted; shutting down.")
        finally:
            self.running = False
            if scheduler is not None:
                scheduler.shutdown(wait=False)

    def stop(self) -> None:
        """Stop the polling loop."""
        self.running = False


def _humanise_exit(reason: str) -> str:
    """Turn an EXIT_* constant into plain English."""
    return {
        "STOP_LOSS": "stopped out",
        "TAKE_PROFIT": "target hit",
        "TRAILING_STOP": "trailing stop",
        "SESSION_END": "session close",
        "TIME_EXIT": "time square-off",
        "MANUAL": "closed manually",
    }.get(reason, reason.replace("_", " ").lower())
