"""TradingBot command-line entry point.

    python main.py bot                          # Telegram bot + scanner
    python main.py paper                        # paper trading
    python main.py live --confirm-real-money    # live trading (real money)
    python main.py backtest --symbol NIFTY --days 59
    python main.py dashboard                    # Streamlit dashboard
    python main.py journal                      # weekly journal summary

``live`` refuses to run without ``--confirm-real-money``. That flag is the only
thing that arms real orders; everything else in this file treats live trading as
off.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

import pandas as pd

from analysis.adaptive_engine import AdaptiveEngine
from analysis.trade_journal import TradeJournal
from config.logging_setup import setup_logging
from config.settings import CAPITAL, DEFAULT_STRATEGY, JOURNAL_DB_PATH, MARKETS, TIMEFRAMES
from data.dhan_fetcher import DhanFetcher, ResearchDataUnavailableError, normalise_symbol
from strategies.factory import available_strategies, create_strategy
from strategies.regime_detector import RegimeDetector

from research.core.config import DEFAULT_CONFIG_PATH, load_config
from research.core.models import GateStatus
from research.core.registry import discover_checks
from research.core.reporter import write_report
from research.core.reporter import DEFAULT_REPORTS_BASE_DIR as REPORTS_BASE_DIR_OVERRIDE
from research.core.runner import run_gate

from research.audit._version import AUDIT_FRAMEWORK_VERSION, CLASSIFIER_VERSION
from research.audit.aggregator import compute_evidence_hash
from research.audit.classifier import classify
from research.audit.engine import audit_strategy, audit_window
from research.audit.policy import latest_policy_path, load_policy
from research.audit.reporter import DEFAULT_REPORTS_BASE_DIR as AUDIT_REPORTS_BASE_DIR_OVERRIDE
from research.audit.reporter import render_summary_table, write_report as write_audit_report
from research.audit.rules import evaluate_rules, evaluate_rules_for_alternate
from research.audit.serialization import evidence_from_dict
from research.distinctness_policy import latest_distinctness_policy_path, load_distinctness_policy
from research.power_screen_policy import latest_power_screen_policy_path, load_power_screen_policy
import research.evidence_db as evidence_db_module
from research.evidence_db import EvidenceDatabase, campaign_id_for_run_id
import research.trial_registry as trial_registry_module
from research.trial_registry import TrialRegistry, TrialType
from research.campaign import (
    DEFAULT_HEARTBEAT_PATH,
    DEFAULT_SELECTION_RESULT_PATH,
    finalize_campaign,
    load_selection_result,
    read_heartbeat,
    run_selection,
    save_selection_result,
)

logger = logging.getLogger(__name__)

#: How long the scanner sleeps between passes.
SCAN_INTERVAL_SECONDS: Final[int] = 60
#: Bars of history each scan pass pulls.
SCAN_LOOKBACK_DAYS: Final[int] = 10


class Scanner:
    """Polls the market, generates signals, and drives a trader.

    Args:
        trader: A paper or live trader.
        symbols: Instruments to scan.
        timeframe: Candle timeframe to scan on.
        strategy_name: Which strategy to run (defaults to config's default).
        fetcher: Data source.
        telegram: Optional bot for alerts.
    """

    def __init__(
        self,
        trader: Any,
        symbols: list[str],
        timeframe: str = "5m",
        strategy_name: str | None = None,
        fetcher: DhanFetcher | None = None,
        telegram: Any = None,
    ) -> None:
        self.trader = trader
        self.symbols = [normalise_symbol(s) for s in symbols]
        self.timeframe = timeframe
        self.strategy_name = strategy_name or DEFAULT_STRATEGY
        self.fetcher = fetcher or DhanFetcher()
        self.telegram = telegram
        self.strategies = {s: create_strategy(self.strategy_name, s) for s in self.symbols}
        self.detector = RegimeDetector()
        self.running = False
        self._last_bar: dict[str, Any] = {}

        # A strategy that manages its own exits (e.g. swing) needs the trader's
        # built-in R-ratchet disabled, and enough history to warm its indicators.
        sample = next(iter(self.strategies.values()))
        self.manages_exits = sample.manages_exits
        if self.manages_exits:
            self.trader.manage_exits_externally = True
        # Enough calendar days to yield min_bars candles (daily bars skip weekends).
        if timeframe == "1d":
            self.lookback_days = int(sample.min_bars * 1.7) + 30
        else:
            self.lookback_days = SCAN_LOOKBACK_DAYS

    def current_regimes(self) -> dict[str, str]:
        """Return the live regime per symbol, for Telegram ``/regime``."""
        regimes: dict[str, str] = {}
        for symbol in self.symbols:
            try:
                df = self.fetcher.fetch_historical(symbol, self.timeframe, SCAN_LOOKBACK_DAYS)
                regimes[symbol] = self.detector.detect(df).regime
            except Exception as exc:
                logger.error("Regime lookup failed for %s: %s", symbol, exc)
                regimes[symbol] = "UNKNOWN"
        return regimes

    def latest_prices(self) -> dict[str, float]:
        """Return the last close per symbol, for marking positions."""
        prices: dict[str, float] = {}
        for symbol in self.symbols:
            try:
                df = self.fetcher.fetch_historical(symbol, self.timeframe, 2)
                if not df.empty:
                    prices[symbol] = float(df["close"].iloc[-1])
            except Exception as exc:
                logger.error("Price lookup failed for %s: %s", symbol, exc)
        return prices

    def scan_once(self) -> None:
        """Run one pass: manage open positions, then look for entries."""
        paused = bool(self.telegram and getattr(self.telegram, "paused", False))

        for symbol in self.symbols:
            try:
                df = self.fetcher.fetch_historical(symbol, self.timeframe, self.lookback_days)
            except Exception as exc:
                logger.error("Scan fetch failed for %s: %s", symbol, exc)
                continue

            if df.empty:
                continue

            bar = df.iloc[-1]
            # Only act once per completed bar.
            if self._last_bar.get(symbol) == bar["timestamp"]:
                continue
            self._last_bar[symbol] = bar["timestamp"]

            closed = self.trader.on_bar(symbol, bar)

            # Strategy-managed exits (swing: EMA trail, reversal, max-hold).
            if closed is None and self.manages_exits and symbol in self.trader.positions:
                closed = self._manage_position(symbol, df)

            if closed and self.telegram:
                self.telegram.alert_exit(closed)

            if paused:
                continue
            if symbol in self.trader.positions:
                continue

            signal = self.strategies[symbol].generate_signal(df)
            if not signal.is_actionable:
                logger.debug("%s: %s", symbol, signal.reason)
                continue

            timestamp = pd.Timestamp(bar["timestamp"]).to_pydatetime()
            position = self.trader.open_position(signal, symbol, timestamp)
            if position and self.telegram:
                self.telegram.alert_signal(symbol, signal, position.quantity)

    def _manage_position(self, symbol: str, df: pd.DataFrame) -> Any:
        """Apply a managed strategy's exit/trailing decision to an open position.

        Mirrors the backtester's managed-exit handling so live and paper trading
        honour the same custom exits (swing's EMA trail, reversal, max-hold).

        Args:
            symbol: The instrument.
            df: Recent candles up to the current bar.

        Returns:
            The closed trade if the strategy exited, else None.
        """
        from strategies.base_strategy import PositionView

        position = self.trader.positions[symbol]
        bars_held = int((df["timestamp"] > pd.Timestamp(position.entry_time)).sum())
        view = PositionView(
            direction=position.direction,
            entry=position.entry,
            initial_stop=position.initial_stop,
            stop_loss=position.stop_loss,
            take_profit=position.take_profit,
            bars_held=bars_held,
        )
        action = self.strategies[symbol].manage_position(view, df)
        if action is None:
            return None

        timestamp = pd.Timestamp(df.iloc[-1]["timestamp"]).to_pydatetime()
        if action.kind == "EXIT":
            price = action.price if action.price is not None else float(df.iloc[-1]["close"])
            return self.trader.close_position(symbol, price, timestamp, action.reason or "STRATEGY_EXIT")

        if action.kind == "SET_STOP" and action.stop is not None:
            if position.direction == "LONG":
                position.stop_loss = max(position.stop_loss, action.stop)
            else:
                position.stop_loss = min(position.stop_loss, action.stop)
            position.r_multiple_locked = max(position.r_multiple_locked, 1)
        return None

    def run(self) -> None:
        """Scan on a loop until interrupted."""
        self.running = True
        logger.info(
            "Scanner started | %s | %s | every %ss",
            ", ".join(self.symbols),
            self.timeframe,
            SCAN_INTERVAL_SECONDS,
        )
        try:
            while self.running:
                self.scan_once()
                time.sleep(SCAN_INTERVAL_SECONDS)
        except KeyboardInterrupt:
            logger.info("Scanner interrupted.")
        finally:
            self.running = False


def _build_paper_trader(capital: float, journal: TradeJournal, strategy_name: str) -> Any:
    """Build a paper trader wired to the journal.

    Args:
        capital: Starting capital.
        journal: Journal to record trades in.
        strategy_name: Name recorded on journal entries.
    """
    from execution.paper_trader import PaperTrader

    return PaperTrader(capital=capital, journal=journal, strategy_name=strategy_name)


# --- Commands ----------------------------------------------------------------


def cmd_backtest_pairs(args: argparse.Namespace) -> int:
    """Run the cointegration pairs backtest and print per-pair + aggregate reports.

    Pairs trading drives several instruments concurrently under one shared
    capital pool, so it doesn't fit the single-symbol ``BacktestEngine.run``
    path the other strategies use — ``--symbol`` is a sentinel here, not a
    real instrument. See ``strategies/pairs_trading.backtest_pairs``.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    from strategies.pairs_trading import backtest_pairs

    start_date = getattr(args, "start_date", None)
    end_date = getattr(args, "end_date", None)
    logger.info(
        "Backtesting pairs trading | days=%s%s%s",
        args.days,
        f" | from {start_date}" if start_date else "",
        f" | to {end_date}" if end_date else "",
    )

    result = backtest_pairs(
        days=args.days, capital=args.capital, trade_from=start_date, end_date=end_date,
    )

    print()
    print("=== Cointegration screen ===")
    for c in result["cointegration"]:
        verdict = "PASS" if c.cointegrated else "fail"
        print(f"  {c.label:20} ({c.symbol_a}/{c.symbol_b})  p={c.pvalue:.4f}  beta={c.beta:.3f}  {verdict}")

    print()
    print("=== Aggregate portfolio ===")
    print(result["aggregate"].summary_text())

    for symbol, per_pair in result["per_pair"].items():
        print()
        print(f"=== {symbol} ===")
        print(per_pair.summary_text(include_breakdown=False))
    print()
    return 0


def cmd_backtest_dual_timeframe(args: argparse.Namespace) -> int:
    """Backtest a strategy that needs a second, longer daily series alongside
    the primary 5-min window (expiry_orb, gap_fade, nr7 — see
    ``strategies.factory.DAILY_CONTEXT_KWARG``).

    Yahoo caps 5-min history at ~59 days, far too short to rank "yesterday's
    true range against its trailing 60-day history" or similar regime/setup
    checks — so those are computed from a *separate*, much longer daily fetch,
    threaded into the strategy via its ``set_daily_df``/``set_vix_df`` method.
    Both series are capped at ``--end-date`` together so neither can leak
    information the other doesn't have yet.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    from backtesting.backtest_engine import BacktestEngine
    from strategies.factory import DAILY_CONTEXT_KWARG, create_strategy

    symbol = normalise_symbol(args.symbol)
    end_date = getattr(args, "end_date", None)
    fetcher = DhanFetcher()

    try:
        intraday = fetcher.fetch_historical(symbol, "5m", args.days, force_refresh=args.no_cache)
    except Exception as exc:
        logger.error("Could not fetch 5-min data: %s", exc)
        return 1
    if intraday.empty:
        logger.error("No 5-min data returned for %s.", symbol)
        return 1

    kwarg_name = DAILY_CONTEXT_KWARG[args.strategy]
    context_symbol = "INDIAVIX" if kwarg_name == "vix_df" else symbol
    try:
        daily = fetcher.fetch_historical(context_symbol, "1d", args.daily_days, force_refresh=args.no_cache)
    except Exception as exc:
        logger.error("Could not fetch daily context data (%s): %s", context_symbol, exc)
        return 1

    if end_date is not None:
        intraday = intraday[intraday["timestamp"].dt.date <= end_date].reset_index(drop=True)
        daily = daily[daily["timestamp"].dt.date <= end_date].reset_index(drop=True)
    if intraday.empty:
        logger.error("No 5-min data in the requested date range for %s.", symbol)
        return 1

    logger.info(
        "Backtesting %s on %s | %s 5-min bars | %s daily bars (%s) for context%s",
        args.strategy, symbol, len(intraday), len(daily), context_symbol,
        f" | to {end_date}" if end_date else "",
    )

    def run_window(trade_from: Any, window_end: Any) -> Any:
        """Build a fresh strategy instance and run one window."""
        window_daily = daily if window_end is None else daily[daily["timestamp"].dt.date <= window_end]
        window_intraday = intraday if window_end is None else intraday[
            intraday["timestamp"].dt.date <= window_end
        ].reset_index(drop=True)

        strategy = create_strategy(args.strategy, symbol)
        getattr(strategy, f"set_{kwarg_name}")(window_daily)
        journal = TradeJournal(JOURNAL_DB_PATH) if args.journal else None
        engine = BacktestEngine(strategy, capital=args.capital, journal=journal)
        return engine.run(window_intraday, symbol, "5m", trade_from=trade_from), engine

    if args.walk_forward:
        dates = sorted(intraday["timestamp"].dt.date.unique())
        if len(dates) < 5:
            logger.error("Not enough trading days (%s) to split 60/40.", len(dates))
            return 1
        split_date = dates[int(len(dates) * 0.6)]

        print()
        print(f"=== IN-SAMPLE (first 60%, through {split_date}) ===")
        in_result, _ = run_window(trade_from=None, window_end=split_date)
        print(in_result.summary_text(include_breakdown=False))

        print()
        print(f"=== OUT-OF-SAMPLE (last 40%, from {split_date}) ===")
        out_result, _ = run_window(trade_from=split_date, window_end=None)
        print(out_result.summary_text(include_breakdown=False))
        print()
        return 0

    result, engine = run_window(trade_from=None, window_end=None)
    print()
    print(result.summary_text())
    print()

    if not args.no_save:
        paths = engine.save_results(result)
        print("Saved:")
        for label, path in paths.items():
            print(f"  {label:<7} {path}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    """Run a backtest and print the report.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    if args.strategy in ("pairs", "pairs_trading"):
        return cmd_backtest_pairs(args)

    from strategies.factory import DAILY_CONTEXT_KWARG

    if args.strategy in DAILY_CONTEXT_KWARG:
        return cmd_backtest_dual_timeframe(args)

    from backtesting.backtest_engine import BacktestEngine

    symbol = normalise_symbol(args.symbol)
    start_date = getattr(args, "start_date", None)
    end_date = getattr(args, "end_date", None)

    # When a start date is given, fetch enough history to both reach it and warm
    # the indicators up beforehand (so a walk-forward window isn't penalised).
    fetch_days = args.days
    if start_date is not None:
        fetch_days = max(fetch_days, (date.today() - start_date).days + 120)

    logger.info(
        "Backtesting %s on %s %s | days=%s%s%s",
        args.strategy, symbol, args.timeframe, fetch_days,
        f" | from {start_date}" if start_date else "",
        f" | to {end_date}" if end_date else "",
    )

    fetcher = DhanFetcher()
    try:
        df = fetcher.fetch_historical(symbol, args.timeframe, fetch_days, force_refresh=args.no_cache)
    except Exception as exc:
        logger.error("Could not fetch data: %s", exc)
        return 1

    if df.empty:
        logger.error("No data returned for %s %s.", symbol, args.timeframe)
        return 1

    # Cap the window at end_date (no bars, hence no warm-up or trades, beyond it).
    # start_date becomes trade_from: indicators still warm on earlier bars.
    if end_date is not None:
        df = df[df["timestamp"].dt.date <= end_date].reset_index(drop=True)
    if df.empty:
        logger.error("No data in the requested date range for %s %s.", symbol, args.timeframe)
        return 1

    # Strategy-specific overrides. Unknown params are stored but ignored by a
    # strategy that doesn't use them, so these are harmless across strategies.
    params: dict[str, Any] = {}
    if getattr(args, "no_trend_filter", False):
        params["use_trend_filter"] = False  # ORB
    if getattr(args, "relaxed", False):
        # Swing: drop the ADX filter and widen the RSI band to admit more trades.
        params.update({"adx_threshold": 0.0, "rsi_low": 20.0, "rsi_high": 80.0})
    try:
        strategy = create_strategy(args.strategy, symbol, params=params or None)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    journal = TradeJournal(JOURNAL_DB_PATH) if args.journal else None

    cost_model = None
    if getattr(args, "cost_model", "intraday") == "delivery":
        from backtesting.cost_model import DeliveryCostModel

        cost_model = DeliveryCostModel()

    engine = BacktestEngine(strategy, capital=args.capital, cost_model=cost_model, journal=journal)

    try:
        result = engine.run(df, symbol, args.timeframe, trade_from=start_date)
    except ValueError as exc:
        logger.error("Backtest failed: %s", exc)
        return 1

    print()
    print(result.summary_text())
    print()

    if not args.no_save:
        paths = engine.save_results(result)
        print("Saved:")
        for label, path in paths.items():
            print(f"  {label:<7} {path}")
    return 0


def cmd_paper(args: argparse.Namespace) -> int:
    """Run paper trading with a live scanner.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    journal = TradeJournal(JOURNAL_DB_PATH)
    trader = _build_paper_trader(args.capital, journal, args.strategy)
    scanner = Scanner(trader, args.symbols, args.timeframe, strategy_name=args.strategy)

    logger.info(
        "PAPER TRADING | strategy %s | capital %.2f | %s | %s | no real orders will be placed.",
        args.strategy,
        args.capital,
        ", ".join(scanner.symbols),
        args.timeframe,
    )

    try:
        scanner.run()
    finally:
        summary = trader.daily_summary(date.today())
        print()
        print(f"Session over. {summary['trades']} trade(s), net ₹{summary['net_pnl']:,.2f}.")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    """Run live trading. Requires ``--confirm-real-money``.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    from execution.live_trader import LiveTrader

    if not args.confirm_real_money:
        print(
            "Refusing to start live trading.\n\n"
            "This mode places REAL orders with REAL money. To proceed you must pass the flag\n"
            "explicitly:\n\n"
            "    python main.py live --confirm-real-money\n\n"
            "Consider running 'python main.py paper' first.",
            file=sys.stderr,
        )
        return 2

    from config.dhan_config import load_dhan_config

    config = load_dhan_config(args.mode)

    print("=" * 72)
    print("  LIVE TRADING")
    print("=" * 72)
    print(f"  Mode:      {config.mode}")
    print(f"  Host:      {config.base_url}")
    print(f"  Client:    {config.client_id}")
    print(f"  Capital:   ₹{args.capital:,.2f}")
    print(f"  Symbols:   {', '.join(args.symbols)}")
    if config.is_sandbox:
        print("\n  NOTE: sandbox mode. Orders are simulated (Dhan fills everything at 100)")
        print("        and capital resets daily. Useful for plumbing, not for P&L.")
    else:
        print("\n  *** REAL MONEY. Orders go to the live exchange. ***")
    print("=" * 72)

    journal = TradeJournal(JOURNAL_DB_PATH)
    trader = LiveTrader(
        enabled=True,
        confirm_real_money=True,
        capital=args.capital,
        config=config,
        journal=journal,
        strategy_name=args.strategy,
    )

    if args.sync_capital:
        trader.sync_capital()

    scanner = Scanner(trader, args.symbols, args.timeframe, strategy_name=args.strategy)
    try:
        scanner.run()
    finally:
        summary = trader.daily_summary(date.today())
        print()
        print(f"Session over. {summary['trades']} trade(s), net ₹{summary['net_pnl']:,.2f}.")
    return 0


def cmd_bot(args: argparse.Namespace) -> int:
    """Run the Telegram bot alongside the scanner.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    import threading

    from execution.telegram_bot import BotContext, TelegramBot, TelegramError

    journal = TradeJournal(JOURNAL_DB_PATH)
    trader = _build_paper_trader(args.capital, journal, args.strategy)
    scanner = Scanner(trader, args.symbols, args.timeframe, strategy_name=args.strategy)

    try:
        bot = TelegramBot(
            context=BotContext(
                trader=trader,
                journal=journal,
                regime_provider=scanner.current_regimes,
                price_provider=scanner.latest_prices,
                mode="paper",
            )
        )
    except TelegramError as exc:
        logger.error("Telegram bot could not start: %s", exc)
        return 1

    scanner.telegram = bot

    # The scanner blocks on sleep; run it beside the polling loop so commands
    # stay responsive. Daemon so Ctrl-C kills both.
    thread = threading.Thread(target=scanner.run, name="scanner", daemon=True)
    thread.start()
    logger.info("Scanner thread started; handing over to Telegram polling.")

    try:
        bot.run()
    finally:
        scanner.running = False
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    """Launch the Streamlit dashboard.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    import subprocess
    from pathlib import Path

    app = Path(__file__).parent / "dashboard" / "app.py"
    command = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.port", str(args.port),
        "--theme.base", "dark",
        "--theme.backgroundColor", "#0e1117",
        "--theme.secondaryBackgroundColor", "#161a25",
        "--theme.primaryColor", "#26a69a",
    ]
    logger.info("Launching dashboard on http://localhost:%s", args.port)
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 0


def cmd_journal(args: argparse.Namespace) -> int:
    """Print the weekly journal summary, and optionally adapt.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Process exit code.
    """
    journal = TradeJournal(JOURNAL_DB_PATH)
    summary = journal.weekly_summary(args.week_ending)

    print()
    print(journal.format_weekly_report(summary))
    print()

    if not args.adapt:
        return 0

    try:
        strategy = create_strategy(args.strategy, args.symbol)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    engine = AdaptiveEngine(journal)
    adaptations = engine.run_weekly(strategy, dry_run=args.dry_run)

    print(engine.format_report(adaptations))
    if adaptations and args.dry_run:
        print("\n(dry run - nothing was applied)")
    print()
    return 0


def cmd_research_gate0(args: argparse.Namespace) -> int:
    """Run Gate 0 (research data-integrity checks) and print/write the report.

    Args:
        args: Parsed CLI arguments.

    Returns:
        0 unless the gate FAILs (or WARNs are escalated via --strict), then 1.
    """
    config = load_config(args.config)
    config["strict"] = bool(args.strict)
    if args.check:
        requested_ids = [c.strip() for c in args.check.split(",")]
        valid_ids = set(discover_checks().keys())
        unknown_ids = [c for c in requested_ids if c not in valid_ids]
        if unknown_ids:
            print(f"Unknown check ID(s): {', '.join(unknown_ids)}")
            print(f"Valid check IDs: {', '.join(sorted(valid_ids))}")
            return 1
        config["enabled_checks"] = requested_ids

    gate_result = run_gate("gate0", config["symbols"], config["timeframes"], config)
    paths = write_report(gate_result, base_dir=REPORTS_BASE_DIR_OVERRIDE)

    if args.json:
        print(paths["json"].read_text())
    else:
        print(f"Gate 0: {gate_result.status.value}")
        print(f"Report: {paths['md']}")
        for result in gate_result.check_results:
            print(f"  [{result.status.value:8s} {result.severity.value:8s}] {result.id} {result.summary}")

    return 0 if gate_result.status != GateStatus.FAIL else 1


def cmd_research_audit(args: argparse.Namespace) -> int:
    """Run the Phase 1 strategy audit for one or every registered strategy.

    Args:
        args: Parsed CLI arguments.

    Returns:
        0 if every strategy audited cleanly, 1 if any raised (e.g. Gate 0
        hasn't passed) or --strategy named an unregistered strategy.
    """
    if args.strategy and args.strategy not in available_strategies():
        logger.error("Unknown strategy %r. Available: %s", args.strategy, ", ".join(available_strategies()))
        return 1

    policy_path = Path(args.policy) if args.policy else latest_policy_path()
    policy = load_policy(policy_path)

    strategy_names = [args.strategy] if args.strategy else available_strategies()
    symbols = [s.strip() for s in args.symbols.split(",")] if args.symbols else list(MARKETS)

    classifications = []
    any_failed = False
    # Read the module attributes (not frozen default args) so tests that
    # monkeypatch research.evidence_db.DEFAULT_EVIDENCE_DB_PATH /
    # research.trial_registry.DEFAULT_TRIAL_DB_PATH redirect these - a bare
    # EvidenceDatabase()/TrialRegistry() call would keep resolving to the
    # real path bound at those classes' definition time instead.
    evidence_db = EvidenceDatabase(db_path=evidence_db_module.DEFAULT_EVIDENCE_DB_PATH)
    trial_registry = TrialRegistry(db_path=trial_registry_module.DEFAULT_TRIAL_DB_PATH)
    for strategy_name in strategy_names:
        timeframe, days = audit_window(strategy_name)
        # ponytail: same-minute rerun of the same strategy can collide with
        # write_audit_report's directory disambiguation (_2 suffix), leaving
        # this trial's run_key mismatched against the evidence_db row's -
        # narrow, accepted, not fixed here.
        run_id = datetime.now().strftime("%Y-%m-%d_%H%M")
        try:
            evidence, classification = audit_strategy(
                strategy_name, symbols, timeframe, days, policy,
                run_id=run_id, trial_registry=trial_registry,
            )
        except (RuntimeError, ResearchDataUnavailableError) as exc:
            # One strategy's failure must not discard every later strategy's
            # audit - each one costs many real backtests.
            # ResearchDataUnavailableError is not a RuntimeError (a symbol
            # with no warehouse cache raises it), so it needs naming here or
            # it escapes this guard entirely.
            logger.error("Audit failed for %s: %s", strategy_name, exc)
            any_failed = True
            continue
        paths = write_audit_report(
            evidence, classification, base_dir=AUDIT_REPORTS_BASE_DIR_OVERRIDE, run_id=run_id,
        )
        actual_run_id = paths["evidence"].parent.name
        recorded_run_key = evidence_db.record_run(
            evidence, classification, run_id=actual_run_id,
            source_path=str(paths["evidence"]), campaign_id=campaign_id_for_run_id(actual_run_id),
        )
        if recorded_run_key is None:
            # record_run() only warns and returns None on a hash mismatch, so
            # this trial's run_key would point at a row that was never
            # written - fetch_dsr_inputs() would then silently find no
            # metrics for it. Ledger the failure instead of proceeding as if
            # the run was recorded.
            logger.error(
                "Evidence for %s was refused by the Evidence Database (hash mismatch); "
                "its trial's run_key links to nothing.", strategy_name,
            )
            trial_registry.record_trial(
                TrialType.FAILED_CAMPAIGN,
                strategy_name=strategy_name,
                outcome="EVIDENCE_REFUSED",
                notes=f"record_run() refused {paths['evidence']} - evidence hash mismatch.",
            )
            any_failed = True
        classifications.append(classification)

    if args.json:
        print(json.dumps([dataclasses.asdict(c) for c in classifications], indent=2, default=str))
    else:
        print(render_summary_table(classifications))
    return 1 if any_failed else 0


def cmd_research_epoch_b_select(args: argparse.Namespace) -> int:
    """Run Research Epoch B's selection phase: register a holdout per
    (symbol, timeframe), audit every strategy against training-only data.

    Args:
        args: Parsed CLI arguments.

    Returns:
        0 if no strategy's audit failed, 1 if any did. Failures are reported
        separately from the NOT_AUDITABLE skips: run_selection ledgers both,
        but only one of them is an error, and an operator must be able to
        tell which they got - same any_failed contract as cmd_research_audit.
        Before run_selection() is ever called, any sidecar already present
        at sidecar_path is unconditionally renamed to "<name>.superseded"
        (Fix E) - not only on failure (Task 4's original, narrower
        behavior). This closes the gap where a real crash (OSError,
        sqlite3.Error, an uncaught exception from
        write_report()/evidence_db.record_run(), or a KeyboardInterrupt
        during a genuine multi-strategy backtest run) propagates straight
        past this function, never reaching a post-hoc invalidation. The
        invariant this establishes: a sidecar present at a given path means
        the most recent `select` run targeting that path completed
        successfully - any `select` attempt (successful, failed, or
        crashed/interrupted) clears out whatever was there first. The new
        sidecar is only written when result.failed is empty - a real audit
        blow-up must not leave behind a sidecar `finalize` could act on
        next; result.skipped (NOT_AUDITABLE strategies) is a normal,
        expected outcome and does not block the write.
    """
    policy_path = Path(args.policy) if args.policy else latest_policy_path()
    policy = load_policy(policy_path)
    symbols = [s.strip() for s in args.symbols.split(",")]
    timeframes = [t.strip() for t in args.timeframes.split(",")]

    sidecar_path = Path(args.selection_result)
    if sidecar_path.exists():
        superseded_path = sidecar_path.with_name(sidecar_path.name + ".superseded")
        sidecar_path.replace(superseded_path)
        print(
            f"An existing sidecar at {sidecar_path} was from an earlier `select` run - renamed "
            f"to {superseded_path} so `finalize` can't load it while this run is in progress."
        )

    if args.resume:
        print(f"Resuming campaign {args.resume} - strategies it already completed will not be re-audited.")
    power_screen_policy = (
        load_power_screen_policy(latest_power_screen_policy_path()) if args.power_screen else None
    )
    if power_screen_policy is not None:
        print(
            f"Power/MDE pre-audit screen ON ({power_screen_policy.policy_name} "
            f"v{power_screen_policy.policy_version}): a candidate is dropped before its "
            "expensive audit only if every approved symbol screens UNDERPOWERED or UNAVAILABLE."
        )
    distinctness_policy = (
        load_distinctness_policy(latest_distinctness_policy_path()) if args.distinctness_screen else None
    )
    if distinctness_policy is not None:
        print(
            f"Distinctness gate ON ({distinctness_policy.policy_name} "
            f"v{distinctness_policy.policy_version}): every candidate needs a hash-guarded "
            "hypothesis card; a non-distinct card verdict, an extreme signal-overlap result, or "
            "CANNOT_DETERMINE blocks the candidate before its expensive audit."
        )
    result = run_selection(
        symbols, timeframes, policy, campaign_id=args.resume,
        power_screen_policy=power_screen_policy,
        distinctness_policy=distinctness_policy,
    )
    print(
        f"Campaign ID: {result.campaign_id}  "
        f"(if this run is interrupted, resume it with --resume {result.campaign_id})"
    )

    if result.failed:
        print(
            f"{len(result.failed)} strategy audit(s) failed; not writing a selection result "
            "sidecar - fix the failures and re-run `select` before `finalize` can proceed."
        )
    else:
        save_selection_result(result, sidecar_path, policy_path=policy_path)
        print(f"Wrote selection result to {sidecar_path}")

    print(f"Registered {len(result.holdout_ids)} holdout(s): {list(result.holdout_ids)}")
    print(f"Classified {len(result.classifications)} strategies; skipped {sorted(result.skipped)} (not auditable).")
    if result.power_screened_out:
        print(
            f"Power/MDE screen stopped {len(result.power_screened_out)} candidate(s) before the "
            "expensive audit (recorded as POWER_SCREENED_OUT trials):"
        )
        for name, why in sorted(result.power_screened_out.items()):
            print(f"  {name}: {why}")
    if result.distinctness_rejected:
        print(
            f"Distinctness gate blocked {len(result.distinctness_rejected)} candidate(s) before the "
            "expensive audit (recorded as DISTINCTNESS_REJECTED trials):"
        )
        for name, why in sorted(result.distinctness_rejected.items()):
            print(f"  {name}: {why}")
    diagnostic_proceeds = sorted(
        (r.strategy_name, r.reason)
        for r in result.distinctness_results
        if r.decision == "PROCEED" and r.verdict == "CANNOT_DETERMINE"
    )
    if diagnostic_proceeds:
        print(
            f"Distinctness gate: {len(diagnostic_proceeds)} candidate(s) PROCEEDED under a "
            "CANNOT_DETERMINE DIAGNOSTIC (empirical overlap untestable - predecessor evidence too "
            "sparse; deferring to the reviewer-signed card):"
        )
        for name, why in diagnostic_proceeds:
            print(f"  {name}: {why}")
    if result.power_signoffs:
        print(
            f"Power/MDE screen: {len(result.power_signoffs)} candidate(s) proceeded to the expensive "
            "audit UNDER A RECORDED UNDERPOWERED SIGN-OFF (not a force flag - a hash-guarded reviewer "
            "artifact; see research/power_signoffs/):"
        )
        for rec in sorted(result.power_signoffs, key=lambda r: r.strategy_name):
            print(
                f"  {rec.strategy_name}: reviewer={rec.reviewer}, category={rec.limitation_category}, "
                f"MDE gap [{rec.screen_mde_summary}] - {rec.reason}"
            )
    if result.failed:
        print(f"FAILED {len(result.failed)} strategy audit(s) - recorded as FAILED_CAMPAIGN trials:")
        for strategy_name, why in sorted(result.failed.items()):
            print(f"  {strategy_name}: {why}")
    return 1 if result.failed else 0


def cmd_research_epoch_b_status(args: argparse.Namespace) -> int:
    """Report a `select` run's status from its durable heartbeat file -
    answers "is it still running, what strategy is it on, how much is
    done, is resume safe" without needing the original process or terminal.

    Args:
        args: Parsed CLI arguments.

    Returns:
        0 if a heartbeat was found and printed (regardless of the campaign's
        own status - RUNNING/COMPLETED/stale are all a successful status
        check), 1 if no heartbeat file exists yet at the given path.
    """
    heartbeat = read_heartbeat(args.heartbeat_path)
    if heartbeat is None:
        print(f"No heartbeat file at {args.heartbeat_path} - no `research-epoch-b select` run has recorded one here yet.")
        return 1

    print(f"Campaign ID: {heartbeat['campaign_id']}")
    print(f"Status: {heartbeat['status']}" + (" (STALE - last update is older than the liveness window; the process most likely died)" if heartbeat["is_stale"] else ""))
    print(f"Last updated: {heartbeat['last_updated']}")
    print(f"Current strategy: {heartbeat['current_strategy'] or '(none - between strategies, or run finished)'}")
    print(f"Completed ({len(heartbeat['completed'])}): {heartbeat['completed']}")
    print(f"Remaining ({len(heartbeat['remaining'])}): {heartbeat['remaining']}")
    print(f"Skipped, not auditable ({len(heartbeat['skipped'])}): {heartbeat['skipped']}")
    if heartbeat["failed"]:
        print(f"Failed ({len(heartbeat['failed'])}): {list(heartbeat['failed'])}")
    if heartbeat["status"] == "RUNNING" and heartbeat["is_stale"]:
        print(f"Resume safe: yes - re-run `select` with --resume {heartbeat['campaign_id']}")
    elif heartbeat["status"] == "RUNNING":
        print("Resume safe: not needed - campaign appears actively running.")
    else:
        print("Resume safe: n/a - campaign already reached a terminal state.")
    return 0


def cmd_research_epoch_b_finalize(args: argparse.Namespace) -> int:
    """Run Research Epoch B's finalize phase: unlock every holdout from the
    most recent selection run, compute DSR, confirm governance is loaded.

    Args:
        args: Parsed CLI arguments.

    Returns:
        0 on success, 1 if the selection result sidecar is missing or
        invalid - load_selection_result()'s FileNotFoundError/ValueError are
        caught here and reported as a clear message, never as a raw
        traceback: this is a real operator-run CLI path, not a stub. Also 1
        if finalize_campaign() itself refuses (RuntimeError - Gate 0 not
        passing, or a holdout this call would touch already evaluated):
        caught the same way, reported via the exception's own message,
        never a raw traceback.
    """
    sidecar_path = Path(args.selection_result)
    try:
        selection = load_selection_result(sidecar_path)
    except FileNotFoundError as exc:
        print(f"No selection result found: {exc}")
        return 1
    except ValueError as exc:
        print(f"Selection result at {sidecar_path} is invalid: {exc}")
        return 1

    try:
        report = finalize_campaign(selection, authorized_by=args.authorized_by, reason=args.reason)
    except RuntimeError as exc:
        print(f"finalize_campaign refused: {exc}")
        return 1

    print(f"Unlocked {len(report.unlocked_holdout_ids)} holdout(s): {report.unlocked_holdout_ids}")
    print(f"Evaluated {len(report.evaluated_holdout_ids)} holdout(s): {report.evaluated_holdout_ids}")
    print(f"Computed DSR for {len(report.dsr_by_strategy)} strategy(ies).")
    if report.skipped_holdout_evaluation:
        print(f"Holdout evaluation skipped for {len(report.skipped_holdout_evaluation)}:")
        for strategy_name, why in sorted(report.skipped_holdout_evaluation.items()):
            print(f"  {strategy_name}: {why}")
    print(f"Campaign report written to {report.campaign_report_path}")
    return 0


def cmd_research_audit_reclassify(args: argparse.Namespace) -> int:
    """Re-classify a stored evidence.json under a policy, without re-running the engine.

    Args:
        args: Parsed CLI arguments.

    Returns:
        0 on success, 1 if the evidence file's hash doesn't match its own content.
    """
    raw = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    evidence = evidence_from_dict(raw)

    recomputed_hash = compute_evidence_hash(evidence)
    if recomputed_hash != evidence.evidence_hash:
        logger.error(
            "Evidence file %s failed its own hash check (stored=%s, recomputed=%s) - "
            "refusing to classify possibly-tampered evidence.",
            args.evidence, evidence.evidence_hash, recomputed_hash,
        )
        return 1

    policy = load_policy(Path(args.policy) if args.policy else latest_policy_path())
    rule_outcomes = evaluate_rules(evidence, policy)

    alternate_rule_outcomes = None
    alternate_neighbors_profitable = False
    best_alternate = evidence.parameter_sensitivity.best_alternate
    if best_alternate is not None:
        alternate_rule_outcomes = evaluate_rules_for_alternate(best_alternate, policy)
        alternate_neighbors_profitable = best_alternate.neighbors_profitable

    classification = classify(
        evidence.strategy_name, rule_outcomes, policy, evidence.evidence_hash,
        AUDIT_FRAMEWORK_VERSION, CLASSIFIER_VERSION,
        alternate_rule_outcomes=alternate_rule_outcomes,
        alternate_neighbors_profitable=alternate_neighbors_profitable,
    )

    if args.json:
        print(json.dumps(dataclasses.asdict(classification), indent=2, default=str))
    else:
        print(f"{classification.strategy_name}: {classification.verdict}")
        print(classification.statement)
    return 0


# --- Argument parsing --------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Automated trading bot for Indian markets (NIFTY, BANKNIFTY, GOLD).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python main.py backtest --symbol NIFTY --days 59\n"
            "  python main.py paper\n"
            "  python main.py bot\n"
            "  python main.py dashboard\n"
            "  python main.py journal --adapt --dry-run\n"
        ),
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    strategy_choices = sorted(set(available_strategies()) | {"momentum"})

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--capital", type=float, default=CAPITAL, help=f"starting capital (default {CAPITAL:,.0f})"
        )
        sub.add_argument(
            "--symbols", nargs="+", default=MARKETS, help=f"symbols (default: {' '.join(MARKETS)})"
        )
        sub.add_argument(
            "--timeframe", default="5m", choices=TIMEFRAMES, help="candle timeframe (default 5m)"
        )
        sub.add_argument(
            "--strategy", default=DEFAULT_STRATEGY, choices=strategy_choices,
            help=f"strategy to run (default {DEFAULT_STRATEGY})",
        )

    bot = subparsers.add_parser("bot", help="Telegram bot + scanner")
    add_common(bot)
    bot.set_defaults(func=cmd_bot)

    paper = subparsers.add_parser("paper", help="paper trading (no real orders)")
    add_common(paper)
    paper.set_defaults(func=cmd_paper)

    live = subparsers.add_parser("live", help="live trading (REAL MONEY)")
    add_common(live)
    live.add_argument(
        "--confirm-real-money",
        action="store_true",
        help="required to arm live trading; without it the command refuses to run",
    )
    live.add_argument("--mode", choices=["sandbox", "live"], default=None, help="override $DHAN_MODE")
    live.add_argument("--sync-capital", action="store_true", help="read capital from the broker")
    live.set_defaults(func=cmd_live)

    backtest = subparsers.add_parser("backtest", help="backtest a strategy")
    backtest.add_argument("--symbol", default="NIFTY", help="symbol (default NIFTY)")
    backtest.add_argument("--days", type=int, default=59, help="days of history (default 59)")
    backtest.add_argument(
        "--timeframe", default="5m", choices=TIMEFRAMES, help="candle timeframe (default 5m)"
    )
    backtest.add_argument(
        "--strategy", default=DEFAULT_STRATEGY, choices=strategy_choices,
        help=f"strategy to backtest (default {DEFAULT_STRATEGY})",
    )
    backtest.add_argument("--capital", type=float, default=CAPITAL, help="starting capital")
    backtest.add_argument(
        "--no-trend-filter", action="store_true",
        help="ORB only: disable the previous-day trend filter",
    )
    backtest.add_argument(
        "--relaxed", action="store_true",
        help="swing only: drop the ADX filter and widen RSI to 20-80 (more trades)",
    )
    backtest.add_argument(
        "--start-date", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(), default=None,
        help="only trade from this date (YYYY-MM-DD); indicators still warm on earlier bars "
             "(walk-forward out-of-sample)",
    )
    backtest.add_argument(
        "--end-date", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(), default=None,
        help="ignore all data after this date (YYYY-MM-DD)",
    )
    backtest.add_argument("--no-save", action="store_true", help="don't write CSV/PNG")
    backtest.add_argument("--no-cache", action="store_true", help="force a fresh fetch")
    backtest.add_argument("--journal", action="store_true", help="record trades to the journal")
    backtest.add_argument(
        "--cost-model", choices=["intraday", "delivery"], default="intraday",
        help="intraday (0.18%% round trip, default) or delivery/ETF costs "
             "(post_selloff_reversion, turn_of_month)",
    )
    backtest.add_argument(
        "--daily-days", type=int, default=1825,
        help="expiry_orb/gap_fade/nr7 only: days of DAILY history for regime/setup "
             "detection, separate from --days' intraday window (default 1825 = 5 years)",
    )
    backtest.add_argument(
        "--walk-forward", action="store_true",
        help="expiry_orb/gap_fade/nr7 only: split the intraday window 60%% in-sample / "
             "40%% out-of-sample and report both",
    )
    backtest.set_defaults(func=cmd_backtest)

    dashboard = subparsers.add_parser("dashboard", help="launch the Streamlit dashboard")
    dashboard.add_argument("--port", type=int, default=8501, help="port (default 8501)")
    dashboard.set_defaults(func=cmd_dashboard)

    journal_cmd = subparsers.add_parser("journal", help="weekly journal summary")
    journal_cmd.add_argument(
        "--week-ending",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(),
        default=date.today(),
        help="last day of the week (YYYY-MM-DD, default today)",
    )
    journal_cmd.add_argument("--adapt", action="store_true", help="also run the adaptive engine")
    journal_cmd.add_argument("--dry-run", action="store_true", help="with --adapt, report without applying")
    journal_cmd.add_argument("--symbol", default="NIFTY", help="symbol to adapt for (default NIFTY)")
    journal_cmd.add_argument(
        "--strategy", default=DEFAULT_STRATEGY, choices=strategy_choices,
        help=f"strategy to adapt (default {DEFAULT_STRATEGY})",
    )
    journal_cmd.set_defaults(func=cmd_journal)

    gate0_cmd = subparsers.add_parser("research-gate0", help="Gate 0: validate research data integrity")
    gate0_cmd.add_argument("--strict", action="store_true", help="WARN-severity failures also fail the gate")
    gate0_cmd.add_argument("--json", action="store_true", help="print report.json to stdout")
    gate0_cmd.add_argument("--check", default=None, help="comma-separated check IDs to run (default: all enabled)")
    gate0_cmd.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="path to research config.yaml")
    gate0_cmd.set_defaults(func=cmd_research_gate0)

    audit_cmd = subparsers.add_parser("research-audit", help="Phase 1: audit strategies for statistical edge")
    audit_cmd.add_argument("--strategy", default=None, help="audit one strategy (default: all registered strategies)")
    audit_cmd.add_argument("--symbols", default=None, help="comma-separated symbols (default: config.settings.MARKETS)")
    audit_cmd.add_argument("--policy", default=None, help="path to a policy YAML (default: newest in policies/)")
    audit_cmd.add_argument("--json", action="store_true", help="print classifications as JSON instead of a summary table")
    audit_cmd.set_defaults(func=cmd_research_audit)

    audit_subparsers = audit_cmd.add_subparsers(dest="audit_command")
    reclassify_cmd = audit_subparsers.add_parser("reclassify", help="re-classify stored evidence under a policy")
    reclassify_cmd.add_argument("--evidence", required=True, help="path to a stored evidence.json")
    # --policy/--json are already defined on the parent `research-audit` parser.
    # Redefining them here with a normal default would silently overwrite a value
    # given before the subcommand ("research-audit --policy P reclassify ...").
    # SUPPRESS means "only set this if the user actually passed it here", so both
    # flag positions work and neither clobbers the other.
    reclassify_cmd.add_argument("--policy", default=argparse.SUPPRESS,
                                 help="path to a policy YAML (default: newest in policies/)")
    reclassify_cmd.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                                 help="print the classification as JSON")
    reclassify_cmd.set_defaults(func=cmd_research_audit_reclassify)

    epoch_b_cmd = subparsers.add_parser("research-epoch-b", help="Research Epoch B: the first statistically rigorous campaign")
    epoch_b_subparsers = epoch_b_cmd.add_subparsers(dest="epoch_b_command", required=True)

    select_cmd = epoch_b_subparsers.add_parser("select", help="Steps 1-3: register holdouts, audit every strategy against training-only data")
    select_cmd.add_argument("--symbols", required=True, help="comma-separated symbols, e.g. NIFTY,BANKNIFTY,NIFTYBEES")
    select_cmd.add_argument("--timeframes", default="5m,1d", help="comma-separated timeframes (default: 5m,1d)")
    select_cmd.add_argument("--policy", default=None, help="path to a policy YAML (default: newest in policies/)")
    select_cmd.add_argument(
        "--selection-result", default=DEFAULT_SELECTION_RESULT_PATH,
        help=(
            "where to write the SelectionResult sidecar "
            f"(default: {DEFAULT_SELECTION_RESULT_PATH}). Assumes one selection result in "
            "flight at a time per path - overriding this to a non-default path is the "
            "operator's own responsibility to track; there is no automatic supersession "
            "detection across different paths."
        ),
    )
    select_cmd.add_argument(
        "--power-screen", action="store_true",
        help=(
            "run the cheap Power/MDE pre-audit screen (Decision - Epoch C Power MDE Gate) "
            "before each expensive audit, and drop any candidate that screens UNDERPOWERED "
            "or UNAVAILABLE on every approved in-universe symbol. Off by default - the "
            "selection pipeline is otherwise unchanged. Uses the newest "
            "research/power_screen_policies/power_screen_policy_v*.yaml; there is no "
            "override flag for the screen's statistical assumptions, by design."
        ),
    )
    select_cmd.add_argument(
        "--distinctness-screen", action="store_true",
        help=(
            "run the Epoch C strategy distinctness gate (Decision - Epoch C Strategy "
            "Distinctness) after the Power/MDE screen and before each expensive audit. Every "
            "candidate must have a hash-guarded hypothesis card at "
            "research/hypotheses/<strategy>_<campaign_id>.yaml naming the predecessors it was "
            "checked against; a card verdict that isn't DISTINCT/PARTIALLY_DISTINCT, an extreme "
            "signal-overlap permutation result, a CANNOT_DETERMINE, or a missing/tampered card "
            "all block the candidate before the audit. Off by default; mandatory for the real "
            "Epoch C campaign. Uses the newest research/distinctness_policies/distinctness_policy_v*.yaml."
        ),
    )
    select_cmd.add_argument(
        "--resume", default=None, metavar="CAMPAIGN_ID",
        help=(
            "continue a prior, interrupted `select` run with this campaign_id instead of "
            "starting a fresh one - strategies that campaign already completed are not "
            "re-audited. Omit to always start a brand new campaign; resuming never happens "
            "implicitly. Find a prior campaign_id via `research-epoch-b status`."
        ),
    )
    select_cmd.set_defaults(func=cmd_research_epoch_b_select)

    status_cmd = epoch_b_subparsers.add_parser("status", help="Report a select run's status from its durable heartbeat file")
    status_cmd.add_argument(
        "--heartbeat-path", default=DEFAULT_HEARTBEAT_PATH,
        help=f"where to read the heartbeat from (default: {DEFAULT_HEARTBEAT_PATH})",
    )
    status_cmd.set_defaults(func=cmd_research_epoch_b_status)

    finalize_cmd = epoch_b_subparsers.add_parser("finalize", help="Steps 4-7: unlock holdouts, compute DSR, check governance - IRREVERSIBLE per holdout")
    finalize_cmd.add_argument("--authorized-by", required=True, help="who is authorizing every holdout unlock")
    finalize_cmd.add_argument("--reason", required=True, help="why - e.g. 'selection frozen, final evaluation'")
    finalize_cmd.add_argument(
        "--selection-result", default=DEFAULT_SELECTION_RESULT_PATH,
        help=(
            "path to the SelectionResult sidecar written by `select` "
            f"(default: {DEFAULT_SELECTION_RESULT_PATH}). Assumes one selection result in "
            "flight at a time per path - overriding this to a non-default path is the "
            "operator's own responsibility to track; there is no automatic supersession "
            "detection across different paths."
        ),
    )
    finalize_cmd.set_defaults(func=cmd_research_epoch_b_finalize)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch.

    Args:
        argv: Argument list. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        logger.info("Interrupted.")
        return 130
    except Exception as exc:
        logger.exception("Fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
