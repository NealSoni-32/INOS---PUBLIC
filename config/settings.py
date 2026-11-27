"""Central tunable settings for the trading bot.

Values here are defaults. Anything secret lives in .env (see config.dhan_config).
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

# --- Paths -------------------------------------------------------------------
ROOT_DIR: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = ROOT_DIR / "data"
CACHE_DIR: Final[Path] = DATA_DIR / "cache"
LOGS_DIR: Final[Path] = ROOT_DIR / "logs"
RESULTS_DIR: Final[Path] = ROOT_DIR / "backtesting" / "results"
JOURNAL_DB_PATH: Final[Path] = ROOT_DIR / "journal.db"

# --- Capital & risk ----------------------------------------------------------
CAPITAL: Final[float] = 100_000.0  # ₹100k starting capital
RISK_PER_TRADE_PCT: Final[float] = 1.0  # risk 1% of capital per trade
MAX_DAILY_LOSS_PCT: Final[float] = 2.0  # stop trading for the day at -2%
MAX_OPEN_POSITIONS: Final[int] = 3

# --- Markets -----------------------------------------------------------------
# The default watchlist. GOLD was dropped: it lost money in every swing variant
# and its Yahoo series (GC=F) is COMEX gold in USD, so the rupee cost model makes
# its P&L meaningless. It is still testable with `--symbol GOLD`.
MARKETS: Final[list[str]] = ["NIFTY", "BANKNIFTY"]
#: Every symbol the bot can resolve, watchlist or not (for CLI --symbol / dashboards).
ALL_SYMBOLS: Final[list[str]] = ["NIFTY", "BANKNIFTY", "GOLD"]
TIMEFRAMES: Final[list[str]] = ["5m", "1h", "4h", "1d"]

# --- Strategy selection ------------------------------------------------------
# Which strategy the CLI, scanner, and dashboard use unless told otherwise.
# "swing_ema" (daily EMA crossover) is the default because the daily timeframe
# has years of Yahoo history — enough trades to actually validate. "orb" and
# "candle_momentum" are intraday and kept for comparison. "pairs" (cointegration
# pairs trading) was tested and stays out of the running: none of the 7 spec'd
# pairs are cointegrated at p<0.05 over 2021-2026 (zero trades), and relaxing
# the threshold to admit two marginal pairs produced one healthy result and one
# catastrophic one (-87%) — see TUNING_LOG.md. See strategies/factory.py.
DEFAULT_STRATEGY: Final[str] = "swing_ema"

# Instruments that tend to move together. The risk manager refuses to stack
# same-direction trades across a correlated group (see execution.risk_manager).
CORRELATION_GROUPS: Final[dict[str, list[str]]] = {
    "INDIA_INDEX": ["NIFTY", "BANKNIFTY"],
    "COMMODITY": ["GOLD"],
}

# Contract/lot sizes used for position sizing. These change when the exchange
# revises them — verify against the Dhan security master before trading live.
LOT_SIZES: Final[dict[str, int]] = {
    "NIFTY": 75,
    "BANKNIFTY": 35,
    "GOLD": 100,
}

# --- Weekly index-options expiry weekday (0=Mon .. 4=Fri) --------------------
# NSE has changed these repeatedly, so this is a per-symbol PARAMETER — not a
# hardcoded assumption baked into strategy logic — reflecting the regime as of
# this writing (2026-07). Verify before trusting an older backtest window:
#   - NIFTY weekly expiry moved Thursday -> Tuesday effective 2025-09-01.
#   - BANKNIFTY weekly options were DISCONTINUED entirely on 2024-11-20 (monthly/
#     quarterly only since); None here means "no weekly expiry to trade."
# Sources: ICICI Direct and Paytm Money NSE circular summaries (2023-2025).
EXPIRY_WEEKDAY: Final[dict[str, int | None]] = {
    "NIFTY": 1,  # Tuesday
    "BANKNIFTY": None,  # weekly expiry discontinued 2024-11-20
}

# --- Trading sessions (IST, 24h clock) ---------------------------------------
# MCX commodities run an evening session; NSE indices do not.
SESSION_WINDOWS: Final[dict[str, tuple[str, str]]] = {
    "NIFTY": ("09:15", "15:30"),
    "BANKNIFTY": ("09:15", "15:30"),
    "GOLD": ("12:00", "22:00"),
}
TIMEZONE: Final[str] = "Asia/Kolkata"

# --- Strategy defaults -------------------------------------------------------
CONSECUTIVE_CANDLES: Final[int] = 4  # same-colour candles required to arm a setup
MIN_BODY_RATIO: Final[float] = 0.35  # body must be >=35% of the candle range
ATR_STOP_MULTIPLIER: Final[float] = 0.35  # stop buffer = 0.35 * avg 20-candle range
ATR_LOOKBACK: Final[int] = 20
RISK_REWARD_TARGET: Final[float] = 2.0  # take-profit at 2R

# --- Regime detection --------------------------------------------------------
ADX_TRENDING_THRESHOLD: Final[float] = 25.0
BB_SQUEEZE_PERCENTILE: Final[float] = 25.0  # BB width below this pct = ranging
ATR_VOLATILE_PERCENTILE: Final[float] = 80.0  # ATR above this pct = volatile

# --- Costs -------------------------------------------------------------------
SLIPPAGE_BPS: Final[float] = 5.0  # per side, in basis points

# --- Adaptive engine ---------------------------------------------------------
ADAPT_MIN_TRADES: Final[int] = 10  # need this many trades before adapting
ADAPT_WIN_RATE_FLOOR: Final[float] = 45.0  # below this, tighten filters
ADAPT_REGIME_LOSS_SHARE: Final[float] = 0.6  # regime causing >60% of losses gets downsized
