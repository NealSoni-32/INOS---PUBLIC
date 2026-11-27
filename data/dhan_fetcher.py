"""Fetch OHLCV market data from Dhan, with a local parquet cache and a Yahoo fallback.

Resolution order for :meth:`DhanFetcher.fetch_historical`:

1. Local parquet cache (unless stale or ``force_refresh``)
2. Dhan API (sandbox or live, per config.dhan_config)
3. Yahoo Finance, if Dhan has no data and ``allow_fallback`` is set

The fallback exists because Dhan's sandbox is a mock: it is fine for exercising
order plumbing but its historical data is not dependable, so backtests fall back
to Yahoo. Note that Yahoo's series are *not* identical to Dhan's — different
sessions, no MCX Gold (GC=F is COMEX), and index series carry no real volume.
Treat fallback data as directional, not as a substitute for broker data.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

import pandas as pd
import requests

from config.dhan_config import DhanConfig, load_dhan_config
from config.settings import CACHE_DIR

logger = logging.getLogger(__name__)

SECURITY_MASTER_URL: Final[str] = "https://images.dhan.co/api-data/api-scrip-master.csv"
SECURITY_MASTER_CACHE: Final[Path] = CACHE_DIR / "security_master.csv"
SECURITY_MASTER_TTL_SECONDS: Final[int] = 24 * 60 * 60

OHLCV_COLUMNS: Final[list[str]] = ["timestamp", "open", "high", "low", "close", "volume"]

# Minute intervals natively supported by Dhan's /charts/intraday endpoint.
NATIVE_MINUTE_INTERVALS: Final[dict[str, int]] = {"5m": 5, "1h": 60}
SUPPORTED_TIMEFRAMES: Final[set[str]] = {"5m", "1h", "4h", "1d"}

# How long a cached candle file stays usable before we re-fetch. Intraday data
# goes stale fast; daily data does not.
CACHE_TTL_SECONDS: Final[dict[str, int]] = {
    "5m": 5 * 60,
    "1h": 30 * 60,
    "4h": 2 * 60 * 60,
    "1d": 12 * 60 * 60,
}

# NIFTY/BANKNIFTY are indices with permanent security IDs (from Dhan's security master).
# NIFTYBEES (Nippon India ETF Nifty BeES) is the tradable spot/ETF counterpart to the
# NIFTY index, listed on NSE_EQ; security_id looked up from Dhan's security master
# (SEM_TRADING_SYMBOL == "NIFTYBEES", SEM_EXM_EXCH_ID == "NSE").
STATIC_INSTRUMENTS: Final[dict[str, dict[str, str]]] = {
    "NIFTY": {"security_id": "13", "exchange_segment": "IDX_I", "instrument_type": "INDEX"},
    "BANKNIFTY": {"security_id": "25", "exchange_segment": "IDX_I", "instrument_type": "INDEX"},
    "NIFTYBEES": {"security_id": "10576", "exchange_segment": "NSE_EQ", "instrument_type": "EQUITY"},
}

# MCX Gold futures roll to a new contract (and security ID) every month, so GOLD is
# resolved to the current front-month FUTCOM contract at call time.
DYNAMIC_INSTRUMENTS: Final[dict[str, dict[str, str]]] = {
    "GOLD": {
        "underlying": "GOLD",
        "exchange": "MCX",
        "instrument_name": "FUTCOM",
        "exchange_segment": "MCX_COMM",
        "instrument_type": "FUTCOM",
    },
}

#: Legacy/alternate spellings accepted by :func:`normalise_symbol`.
SYMBOL_ALIASES: Final[dict[str, str]] = {
    "GOLDPEG": "GOLD",
    "NIFTY50": "NIFTY",
    "BANK_NIFTY": "BANKNIFTY",
    "NIFTYBANK": "BANKNIFTY",
}

#: Individual NSE stocks and indices with no Dhan mapping in this codebase (no
#: STATIC/DYNAMIC_INSTRUMENTS entry, so _resolve_instrument always raises and
#: fetch_historical falls straight through to Yahoo). Used by pairs trading.
YAHOO_ONLY_SYMBOLS: Final[dict[str, str]] = {
    "SBIN": "SBIN.NS",
    "BANKBARODA": "BANKBARODA.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    # Tata Motors demerged into commercial/passenger-vehicle entities in 2025;
    # the original TATAMOTORS.NS ticker is delisted. TMPV.NS (Tata Motors
    # Passenger Vehicles) is the successor with continuous live data.
    "TATAMOTORS": "TMPV.NS",
    "MARUTI": "MARUTI.NS",
    "INFY": "INFY.NS",
    "HINDALCO": "HINDALCO.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "INDIAVIX": "^INDIAVIX",
}

SUPPORTED_SYMBOLS: Final[set[str]] = (
    set(STATIC_INSTRUMENTS) | set(DYNAMIC_INSTRUMENTS) | set(YAHOO_ONLY_SYMBOLS)
)

#: Yahoo Finance tickers used when Dhan data is unavailable.
YAHOO_TICKERS: Final[dict[str, str]] = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "NIFTYBEES": "NIFTYBEES.NS",
    "GOLD": "GC=F",
    **YAHOO_ONLY_SYMBOLS,
}

YAHOO_INTERVALS: Final[dict[str, str]] = {"5m": "5m", "1h": "1h", "4h": "1h", "1d": "1d"}

# Yahoo caps intraday history: 5m goes back 60 days, hourly 730.
YAHOO_MAX_DAYS: Final[dict[str, int]] = {"5m": 59, "1h": 729, "4h": 729, "1d": 10_000}

# Dhan's documented errorType categories. Auth failures should stop retries
# immediately; rate limits should back off and retry.
AUTH_ERROR_TYPES: Final[set[str]] = {"Invalid_Authentication", "Invalid_Access", "User_Account"}
RATE_LIMIT_ERROR_TYPES: Final[set[str]] = {"Rate_Limit"}

# Dhan's /charts/intraday endpoint accepts at most this many days per request;
# a longer window must be split into multiple chunked calls (see
# DhanFetcher._fetch_intraday). Historical Data Migration Plan,
# docs/superpowers/reports/2026-07-26-historical-data-migration-plan.md.
DHAN_INTRADAY_CHUNK_DAYS: Final[int] = 90

# Opt-in: paginate intraday requests past DHAN_INTRADAY_CHUNK_DAYS instead of
# issuing one unbounded call (which sandbox/live both silently truncate).
# Defaults off so existing behavior is unchanged unless explicitly enabled.
PAGINATE_INTRADAY_ENV_VAR: Final[str] = "DHAN_PAGINATE_INTRADAY"


def _env_flag(name: str) -> bool:
    """True if the named env var is set to a recognised truthy value."""
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


class DhanAuthError(Exception):
    """Raised when authentication with the Dhan API fails."""


class DhanDataError(Exception):
    """Raised when the Dhan API returns no data or an unexpected/failed response."""


class ResearchDataUnavailableError(Exception):
    """Raised when the validated warehouse cache has no file for a
    symbol/timeframe. Research reads never fall back to a live fetch or
    Yahoo - refreshing the warehouse is its own explicit step, never
    triggered implicitly by a research read."""


def research_source_for(symbol: str) -> str:
    """Which cached source a research read must use for one symbol.

    Decided up front from the symbol itself, never from a failed fetch: the
    symbols in YAHOO_ONLY_SYMBOLS have no Dhan instrument mapping in this
    codebase at all, so a ``*_dhan.parquet`` for them can never exist, while
    every mapped symbol must come from the validated Dhan warehouse and
    must never silently degrade to Yahoo. Both halves are deterministic -
    this is source *selection*, not fallback-on-failure.

    Args:
        symbol: e.g. ``"NIFTY"``, ``"sbin"``.

    Returns:
        ``"dhan"`` or ``"yahoo"`` - the cache-file source suffix to read.

    Raises:
        ValueError: If the symbol is not supported (via normalise_symbol).
    """
    return "yahoo" if normalise_symbol(symbol) in YAHOO_ONLY_SYMBOLS else "dhan"


def research_cache_path(symbol: str, timeframe: str, cache_dir: Path = CACHE_DIR) -> Path:
    """The validated-warehouse file a research read for this pair uses.

    Module-level, not a DhanFetcher method, deliberately: callers that only
    need the dataset's *identity* rather than its contents
    (research.core.dataset.dataset_version) must not have to construct a
    fetcher, which loads Dhan credentials and would fail without them.

    Args:
        symbol: e.g. ``"NIFTY"``.
        timeframe: e.g. ``"1d"`` or ``"5m"``.
        cache_dir: Where the warehouse lives.

    Returns:
        The cache path, whether or not the file exists.

    Raises:
        ValueError: If the symbol is not supported (via normalise_symbol).
    """
    symbol = normalise_symbol(symbol)
    return cache_dir / f"{symbol}_{timeframe}_{research_source_for(symbol)}.parquet"


def normalise_symbol(symbol: str) -> str:
    """Map a user-supplied symbol onto its canonical name.

    Args:
        symbol: e.g. ``"nifty"``, ``"GOLDPEG"``.

    Returns:
        The canonical symbol, e.g. ``"NIFTY"``, ``"GOLD"``.

    Raises:
        ValueError: If the symbol is not supported.
    """
    canonical = SYMBOL_ALIASES.get(symbol.upper().strip(), symbol.upper().strip())
    if canonical not in SUPPORTED_SYMBOLS:
        raise ValueError(
            f"Unsupported symbol '{symbol}'. Supported: {sorted(SUPPORTED_SYMBOLS)}"
        )
    return canonical


class DhanFetcher:
    """Fetches historical OHLCV market data from Dhan, with cache and fallback.

    Args:
        config: Pre-built Dhan config. Defaults to whatever ``$DHAN_MODE`` says
            (sandbox unless you opt in to live).
        cache_dir: Where parquet candle files are written.
        allow_fallback: Fall back to Yahoo Finance when Dhan has no data.
        paginate_intraday: Chunk intraday requests longer than
            ``DHAN_INTRADAY_CHUNK_DAYS`` into multiple Dhan calls instead of
            one unbounded call. Defaults to ``$DHAN_PAGINATE_INTRADAY``
            (off unless explicitly enabled) so existing behavior is
            unchanged for anyone who hasn't opted in.
    """

    def __init__(
        self,
        config: DhanConfig | None = None,
        cache_dir: Path = CACHE_DIR,
        allow_fallback: bool = True,
        paginate_intraday: bool | None = None,
    ) -> None:
        self.config = config or load_dhan_config()
        self.cache_dir = cache_dir
        self.allow_fallback = allow_fallback
        self.paginate_intraday = (
            _env_flag(PAGINATE_INTRADAY_ENV_VAR) if paginate_intraday is None else paginate_intraday
        )
        self.client: Any = None
        self._security_master: pd.DataFrame | None = None

    # --- Authentication ------------------------------------------------------

    def authenticate(self) -> Any:
        """Authenticate with Dhan and verify the credentials work.

        Returns:
            The authenticated ``dhanhq`` client.

        Raises:
            DhanAuthError: If credentials are missing or rejected.
        """
        from dhanhq import dhanhq

        try:
            context = self.config.build_context()
            client = dhanhq(context)
            response = client.get_fund_limits()
        except Exception as exc:
            logger.error("Dhan authentication request failed: %s", exc)
            raise DhanAuthError(f"Could not reach Dhan API: {exc}") from exc

        if response.get("status") != "success":
            logger.error("Dhan authentication rejected: %s", response.get("remarks"))
            raise DhanAuthError(f"Dhan API rejected credentials: {response.get('remarks')}")

        logger.info("Authenticated with Dhan API (mode=%s).", self.config.mode)
        self.client = client
        return self.client

    def _ensure_authenticated(self) -> Any:
        if self.client is None:
            self.authenticate()
        return self.client

    # --- Instrument resolution -----------------------------------------------

    def _load_security_master(self, force_refresh: bool = False) -> pd.DataFrame:
        """Load (and cache) Dhan's security master CSV, used to resolve rolling contracts."""
        if self._security_master is not None and not force_refresh:
            return self._security_master

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        is_stale = (
            not SECURITY_MASTER_CACHE.exists()
            or (time.time() - SECURITY_MASTER_CACHE.stat().st_mtime) > SECURITY_MASTER_TTL_SECONDS
        )

        if force_refresh or is_stale:
            logger.info("Downloading Dhan security master...")
            try:
                response = requests.get(SECURITY_MASTER_URL, timeout=30)
                response.raise_for_status()
                SECURITY_MASTER_CACHE.parent.mkdir(parents=True, exist_ok=True)
                SECURITY_MASTER_CACHE.write_bytes(response.content)
            except requests.RequestException as exc:
                if not SECURITY_MASTER_CACHE.exists():
                    raise DhanDataError(f"Could not download Dhan security master: {exc}") from exc
                logger.warning("Security master refresh failed, using stale cache: %s", exc)

        self._security_master = pd.read_csv(SECURITY_MASTER_CACHE, low_memory=False)
        return self._security_master

    def _resolve_instrument(self, symbol: str) -> dict[str, str]:
        """Map a canonical symbol to its Dhan security_id, segment, and instrument type."""
        symbol = normalise_symbol(symbol)
        if symbol in STATIC_INSTRUMENTS:
            return STATIC_INSTRUMENTS[symbol]
        if symbol not in DYNAMIC_INSTRUMENTS:
            # Yahoo-only symbol (e.g. individual NSE stocks, ^INDIAVIX): no Dhan
            # mapping exists. Raise the same error type fetch_historical already
            # catches to fall back to Yahoo, rather than a bare KeyError.
            raise DhanDataError(f"No Dhan instrument mapping for '{symbol}'.")

        spec = DYNAMIC_INSTRUMENTS[symbol]
        master = self._load_security_master()
        candidates = master[
            (master["SM_SYMBOL_NAME"] == spec["underlying"])
            & (master["SEM_EXM_EXCH_ID"] == spec["exchange"])
            & (master["SEM_INSTRUMENT_NAME"] == spec["instrument_name"])
        ].copy()

        if candidates.empty:
            raise DhanDataError(f"No contracts found for '{symbol}' in the Dhan security master.")

        candidates["SEM_EXPIRY_DATE"] = pd.to_datetime(candidates["SEM_EXPIRY_DATE"])
        upcoming = candidates[candidates["SEM_EXPIRY_DATE"] >= pd.Timestamp.now()]
        front_month = (
            (upcoming if not upcoming.empty else candidates)
            .sort_values("SEM_EXPIRY_DATE")
            .iloc[0]
        )
        logger.info(
            "Resolved %s to front-month contract expiring %s (security_id=%s).",
            symbol,
            front_month["SEM_EXPIRY_DATE"].date(),
            int(front_month["SEM_SMST_SECURITY_ID"]),
        )

        return {
            "security_id": str(int(front_month["SEM_SMST_SECURITY_ID"])),
            "exchange_segment": spec["exchange_segment"],
            "instrument_type": spec["instrument_type"],
        }

    # --- Caching -------------------------------------------------------------

    def _cache_path(self, symbol: str, timeframe: str, source: str) -> Path:
        return self.cache_dir / f"{symbol}_{timeframe}_{source}.parquet"

    def _read_cache(self, path: Path, timeframe: str, days: int) -> pd.DataFrame | None:
        """Return cached candles if the file is fresh and covers the window."""
        if not path.exists():
            return None

        age = time.time() - path.stat().st_mtime
        ttl = CACHE_TTL_SECONDS.get(timeframe, 3600)
        if age > ttl:
            logger.info("Cache stale for %s (%.0fs old, ttl %ss).", path.name, age, ttl)
            return None

        try:
            df = pd.read_parquet(path)
        except Exception as exc:
            logger.warning("Could not read cache %s: %s", path.name, exc)
            return None

        if df.empty:
            return None

        # A cache built for a shorter window can't answer a longer one.
        span_needed = pd.Timestamp.now() - pd.Timedelta(days=days)
        if df["timestamp"].min() > span_needed + pd.Timedelta(days=1):
            logger.info("Cache for %s doesn't reach back %s days; re-fetching.", path.name, days)
            return None

        logger.info("Cache hit: %s rows from %s (%.0fs old).", len(df), path.name, age)
        return self._trim_to_window(df, days)

    def _write_cache(self, df: pd.DataFrame, path: Path) -> None:
        if df.empty:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
            logger.info("Cached %s rows to %s.", len(df), path.name)
        except Exception as exc:
            # A cache write failure must never break a fetch.
            logger.warning("Could not write cache %s: %s", path.name, exc)

    @staticmethod
    def _trim_to_window(df: pd.DataFrame, days: int) -> pd.DataFrame:
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
        return df[df["timestamp"] >= cutoff].reset_index(drop=True)

    @staticmethod
    def _describe_coverage(df: pd.DataFrame, days: int) -> str | None:
        """Explain why ``df`` fails to cover the requested window, if it does.

        A response can be structurally valid yet useless — Dhan's sandbox returns
        canned candles from a fixed past date at fabricated prices. Treating that
        as a successful fetch silently poisons backtests, so callers use this to
        decide whether to fall back to another source.

        Args:
            df: Candles returned by a source.
            days: The window that was requested.

        Returns:
            A human-readable reason, or None if the data covers the window.
        """
        if df.empty:
            return "source returned no candles"

        cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
        latest = df["timestamp"].max()
        if latest < cutoff:
            return (
                f"newest candle is {latest:%Y-%m-%d}, entirely outside the requested "
                f"{days}-day window (starting {cutoff:%Y-%m-%d})"
            )
        return None

    # --- Dhan requests -------------------------------------------------------

    def _call_with_retry(
        self, func: Any, max_retries: int = 3, backoff_seconds: int = 2, **kwargs: Any
    ) -> dict[str, Any]:
        """Call a dhanhq API method, retrying on rate limits and raising on hard failures."""
        last_remarks: Any = None
        for attempt in range(1, max_retries + 1):
            response = func(**kwargs)
            if response.get("status") == "success":
                return response

            remarks = response.get("remarks")
            last_remarks = remarks
            error_type = remarks.get("error_type") if isinstance(remarks, dict) else None
            remarks_text = str(remarks).lower()

            if error_type in RATE_LIMIT_ERROR_TYPES or "rate limit" in remarks_text:
                wait = backoff_seconds * attempt
                logger.warning(
                    "Dhan API rate limited (attempt %s/%s), retrying in %ss",
                    attempt,
                    max_retries,
                    wait,
                )
                time.sleep(wait)
                continue

            if error_type in AUTH_ERROR_TYPES or "authenticat" in remarks_text:
                raise DhanAuthError(f"Dhan authentication error: {remarks}")

            raise DhanDataError(f"Dhan API request failed: {remarks}")

        raise DhanDataError(f"Dhan API request failed after {max_retries} retries: {last_remarks}")

    def _response_to_dataframe(self, response: dict[str, Any], symbol: str, timeframe: str) -> pd.DataFrame:
        data = response.get("data")
        if not data or not data.get("timestamp"):
            raise DhanDataError(f"No data returned for {symbol} ({timeframe}).")

        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(data["timestamp"], unit="s", utc=True)
                .tz_convert("Asia/Kolkata")
                .tz_localize(None),
                "open": data["open"],
                "high": data["high"],
                "low": data["low"],
                "close": data["close"],
                "volume": data["volume"],
            }
        )
        return df.sort_values("timestamp").reset_index(drop=True)

    @staticmethod
    def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
        """Aggregate candles up to a coarser timeframe (e.g. 1h -> 4h)."""
        if df.empty:
            return df
        return (
            df.set_index("timestamp")
            .resample(rule)
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna(subset=["open"])
            .reset_index()
        )

    def _fetch_from_dhan(self, symbol: str, timeframe: str, days: int) -> pd.DataFrame:
        """Fetch candles directly from the Dhan API."""
        client = self._ensure_authenticated()
        instrument = self._resolve_instrument(symbol)

        if timeframe == "1d":
            to_date = datetime.now()
            from_date = to_date - timedelta(days=days)
            response = self._call_with_retry(
                client.historical_daily_data,
                security_id=instrument["security_id"],
                exchange_segment=instrument["exchange_segment"],
                instrument_type=instrument["instrument_type"],
                from_date=from_date.strftime("%Y-%m-%d"),
                to_date=to_date.strftime("%Y-%m-%d"),
            )
            return self._response_to_dataframe(response, symbol, timeframe)

        # "4h" has no native Dhan interval, so fetch 60m candles and resample
        # once, after any pagination has assembled the full series.
        interval = NATIVE_MINUTE_INTERVALS.get(timeframe, NATIVE_MINUTE_INTERVALS["1h"])
        df = self._fetch_intraday(client, symbol, timeframe, instrument, interval, days)
        if timeframe == "4h":
            df = self._resample(df, "4h")
        return df

    def _fetch_intraday(
        self, client: Any, symbol: str, timeframe: str, instrument: dict[str, str], interval: int, days: int,
    ) -> pd.DataFrame:
        """Fetch intraday candles, paginating in ``DHAN_INTRADAY_CHUNK_DAYS``
        windows when ``paginate_intraday`` is on and the window needs it.

        With pagination off (the default) or a window that already fits in
        one chunk, this issues exactly the same single unbounded call
        ``_fetch_from_dhan`` always has - existing behavior is unchanged.
        """
        to_date = datetime.now()
        from_date = to_date - timedelta(days=days)

        if not self.paginate_intraday or days <= DHAN_INTRADAY_CHUNK_DAYS:
            response = self._call_with_retry(
                client.intraday_minute_data,
                security_id=instrument["security_id"],
                exchange_segment=instrument["exchange_segment"],
                instrument_type=instrument["instrument_type"],
                from_date=from_date.strftime("%Y-%m-%d"),
                to_date=to_date.strftime("%Y-%m-%d"),
                interval=interval,
            )
            return self._response_to_dataframe(response, symbol, timeframe)

        # Oldest-first, contiguous chunks: a mid-pagination failure leaves the
        # most recent data already fetched, which is the more useful half of
        # a partial result for a research window that always ends at "now".
        frames: list[pd.DataFrame] = []
        failed_ranges: list[tuple[str, str]] = []
        chunk_start = from_date
        while chunk_start < to_date:
            chunk_end = min(chunk_start + timedelta(days=DHAN_INTRADAY_CHUNK_DAYS), to_date)
            chunk_from_str = chunk_start.strftime("%Y-%m-%d")
            chunk_to_str = chunk_end.strftime("%Y-%m-%d")
            try:
                response = self._call_with_retry(
                    client.intraday_minute_data,
                    security_id=instrument["security_id"],
                    exchange_segment=instrument["exchange_segment"],
                    instrument_type=instrument["instrument_type"],
                    from_date=chunk_from_str,
                    to_date=chunk_to_str,
                    interval=interval,
                )
                frames.append(self._response_to_dataframe(response, symbol, timeframe))
            except DhanDataError as exc:
                # One bad chunk shouldn't discard every other chunk's data -
                # log the gap and keep going, same principle as the audit
                # engine's per-strategy batch-loop fix.
                failed_ranges.append((chunk_from_str, chunk_to_str))
                logger.warning(
                    "Dhan chunk fetch failed for %s %s [%s -> %s]: %s; continuing with remaining chunks.",
                    symbol, timeframe, chunk_from_str, chunk_to_str, exc,
                )
            chunk_start = chunk_end

        if not frames:
            raise DhanDataError(
                f"All {len(failed_ranges)} chunked intraday requests failed for {symbol} ({timeframe})."
            )
        if failed_ranges:
            logger.warning(
                "Paginated fetch for %s %s completed with %s gap(s): %s.",
                symbol, timeframe, len(failed_ranges), failed_ranges,
            )

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(subset="timestamp", keep="first")
        return combined.sort_values("timestamp").reset_index(drop=True)

    # --- Yahoo fallback ------------------------------------------------------

    def _fetch_from_yahoo(self, symbol: str, timeframe: str, days: int) -> pd.DataFrame:
        """Fetch candles from Yahoo Finance as a fallback source.

        Yahoo caps intraday history (5m: 60 days, 1h: 730), so ``days`` is clamped.

        Raises:
            DhanDataError: If Yahoo also returns nothing.
        """
        import yfinance as yf

        ticker = YAHOO_TICKERS[symbol]
        interval = YAHOO_INTERVALS[timeframe]
        capped = min(days, YAHOO_MAX_DAYS[timeframe])
        if capped < days:
            logger.warning(
                "Yahoo caps %s history at %s days; requested %s.", timeframe, capped, days
            )

        logger.info(
            "Falling back to Yahoo Finance | %s -> %s | interval=%s | days=%s",
            symbol,
            ticker,
            interval,
            capped,
        )
        try:
            raw = yf.download(
                ticker,
                period=f"{capped}d",
                interval=interval,
                progress=False,
                auto_adjust=False,
            )
        except Exception as exc:
            raise DhanDataError(f"Yahoo Finance fetch failed for {symbol}: {exc}") from exc

        if raw is None or raw.empty:
            raise DhanDataError(f"Yahoo Finance returned no data for {symbol} ({timeframe}).")

        # yfinance returns MultiIndex columns when given a ticker list; flatten either shape.
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = raw.reset_index()
        time_col = "Datetime" if "Datetime" in df.columns else "Date"
        df = df.rename(
            columns={
                time_col: "timestamp",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )[OHLCV_COLUMNS]

        # Normalise to naive IST to match Dhan's series.
        ts = pd.to_datetime(df["timestamp"])
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        df["timestamp"] = ts

        df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamp")
        df = df.reset_index(drop=True)

        if timeframe == "4h":
            df = self._resample(df, "4h")
        return df

    # --- Public API ----------------------------------------------------------

    def fetch_historical(
        self,
        symbol: str,
        timeframe: str,
        days: int,
        force_refresh: bool = False,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV candles for a symbol.

        Tries the local parquet cache, then Dhan, then Yahoo Finance.

        Args:
            symbol: ``"NIFTY"``, ``"BANKNIFTY"``, or ``"GOLD"``.
            timeframe: One of ``"5m"``, ``"1h"``, ``"4h"``, ``"1d"``.
            days: Calendar days of history to fetch.
            force_refresh: Ignore any cached data and re-fetch.
            use_cache: Read from and write to the parquet cache.

        Returns:
            Columns ``[timestamp, open, high, low, close, volume]``, ascending by
            timestamp.

        Raises:
            ValueError: If symbol or timeframe is unsupported.
            DhanDataError: If neither Dhan nor Yahoo returns data.
        """
        symbol = normalise_symbol(symbol)
        if timeframe not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe '{timeframe}'. Use one of {sorted(SUPPORTED_TIMEFRAMES)}."
            )
        if days < 1:
            raise ValueError(f"days must be >= 1, got {days}.")

        logger.info(
            "Fetch requested | %s %s | days=%s | mode=%s | force_refresh=%s",
            symbol,
            timeframe,
            days,
            self.config.mode,
            force_refresh,
        )

        if use_cache and not force_refresh:
            for source in ("dhan", "yahoo"):
                cached = self._read_cache(self._cache_path(symbol, timeframe, source), timeframe, days)
                if cached is not None and not cached.empty:
                    return cached

        try:
            df = self._fetch_from_dhan(symbol, timeframe, days)
            unusable = self._describe_coverage(df, days)
            if unusable is None:
                logger.info("Fetched %s %s candles for %s from Dhan.", len(df), timeframe, symbol)
                if use_cache:
                    self._write_cache(df, self._cache_path(symbol, timeframe, "dhan"))
                return self._trim_to_window(df, days)

            # Dhan answered, but with data we can't use.
            if not self.allow_fallback:
                raise DhanDataError(f"Dhan data for {symbol} {timeframe} unusable: {unusable}.")
            logger.warning(
                "Dhan returned unusable data for %s %s (%s)%s; falling back to Yahoo.",
                symbol,
                timeframe,
                unusable,
                " - expected in sandbox, whose historical data is mocked" if self.config.is_sandbox else "",
            )
        except (DhanDataError, DhanAuthError, ValueError) as exc:
            if not self.allow_fallback:
                raise
            logger.warning("Dhan fetch failed for %s %s (%s); trying Yahoo.", symbol, timeframe, exc)

        df = self._fetch_from_yahoo(symbol, timeframe, days)
        logger.info("Fetched %s %s candles for %s from Yahoo Finance.", len(df), timeframe, symbol)
        if use_cache:
            self._write_cache(df, self._cache_path(symbol, timeframe, "yahoo"))
        return self._trim_to_window(df, days)

    def fetch_research_data(
        self, symbol: str, timeframe: str, days: int | None = None
    ) -> pd.DataFrame:
        """Read the validated warehouse cache directly for research use.

        Deliberately bypasses fetch_historical()'s entire resolution chain:
        no CACHE_TTL_SECONDS freshness check (that TTL exists for live
        trading, where a few minutes' staleness matters; research needs the
        frozen, validated warehouse used exactly as it was validated), no
        live Dhan call, no fallback-on-failure. A research run must never
        silently swap in sandbox-mocked or differently-sourced data
        mid-campaign - refreshing the warehouse is a separate, explicit
        operation (see
        docs/superpowers/reports/2026-08-01-historical-data-warehouse-report.md),
        not something a research read triggers on its own.

        The source is chosen deterministically per symbol by
        research_source_for(): Dhan-mapped symbols read ``*_dhan.parquet``,
        YAHOO_ONLY_SYMBOLS (which have no Dhan mapping at all, so no
        ``*_dhan.parquet`` can ever exist for them) read ``*_yahoo.parquet``.
        Either way, a missing cache for that symbol's own source raises -
        one source is never substituted for the other.

        Args:
            symbol: e.g. "NIFTY".
            timeframe: e.g. "1d" or "5m".
            days: Calendar days of history to return, counted back from now.
                None (the default) returns the whole cached file.

        Returns:
            The cached dataset for this symbol/timeframe, ascending by
            timestamp, exactly as last written to the cache (trimmed to the
            last ``days`` days when one is given).

        Raises:
            ResearchDataUnavailableError: If no cache file exists for this
                symbol/timeframe under that symbol's own source - never
                falls back to a live fetch or to the other source.
        """
        path = research_cache_path(symbol, timeframe, self.cache_dir)
        if not path.exists():
            raise ResearchDataUnavailableError(
                f"No validated warehouse cache at {path} for {normalise_symbol(symbol)} "
                f"{timeframe}. Research reads never fetch live and never "
                "substitute another source - refresh the warehouse explicitly first."
            )
        df = pd.read_parquet(path)
        if days is None or df.empty:
            return df

        # tz-aware and naive caches both exist (Dhan writes naive, Yahoo can
        # write tz-aware), so anchor "now" in the frame's own tz rather than
        # comparing across the two - which raises.
        timestamps = pd.to_datetime(df["timestamp"])
        cutoff = pd.Timestamp.now(tz=timestamps.dt.tz) - pd.Timedelta(days=days)
        return df[timestamps >= cutoff].reset_index(drop=True)

    def get_latest_candle(self, symbol: str, timeframe: str) -> pd.Series:
        """Fetch the most recent completed candle for a symbol/timeframe.

        Args:
            symbol: ``"NIFTY"``, ``"BANKNIFTY"``, or ``"GOLD"``.
            timeframe: One of ``"5m"``, ``"1h"``, ``"4h"``, ``"1d"``.

        Returns:
            The last row: ``timestamp, open, high, low, close, volume``.

        Raises:
            DhanDataError: If no candles are available.
        """
        lookback_days = {"5m": 2, "1h": 5, "4h": 10, "1d": 10}.get(timeframe, 5)
        df = self.fetch_historical(symbol, timeframe, days=lookback_days)
        if df.empty:
            raise DhanDataError(f"No candles available for {symbol} ({timeframe}).")
        return df.iloc[-1]

    def clear_cache(self, symbol: str | None = None) -> int:
        """Delete cached parquet candle files.

        Args:
            symbol: Only clear this symbol's files. Defaults to all.

        Returns:
            The number of files removed.
        """
        pattern = f"{normalise_symbol(symbol)}_*.parquet" if symbol else "*.parquet"
        removed = 0
        for path in self.cache_dir.glob(pattern):
            path.unlink()
            removed += 1
        logger.info("Cleared %s cached candle file(s).", removed)
        return removed
