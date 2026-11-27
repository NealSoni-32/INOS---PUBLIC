"""Dataset normalization and fingerprinting: the frame every check runs
against IS the frame the hash is computed over, so the hash provably
represents what was actually checked.
"""
from __future__ import annotations

import hashlib

import pandas as pd

from data.dhan_fetcher import DhanFetcher, normalise_symbol, research_cache_path

#: Canonical timezone every timestamp is normalized to.
RESEARCH_TIMEZONE = "Asia/Kolkata"

#: dtype every OHLCV column is cast to before hashing/checking.
_NORMALIZED_DTYPES: dict[str, str] = {
    "open": "float64",
    "high": "float64",
    "low": "float64",
    "close": "float64",
    "volume": "int64",
}

_REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

#: Real NSE cash-market session, used only by _exclude_verified_off_session_bars.
_SESSION_START = pd.Timestamp("09:15").time()
_SESSION_END = pd.Timestamp("15:30").time()

# CEO-approved, permanent exclusion for verified off-session/weekend 5m bars
# in NIFTY and BANKNIFTY's earliest warehouse history. Live-verified against
# Dhan on 2026-08-15: a fresh re-fetch of the entire window returned data
# byte-identical to the cached warehouse (15,031 NIFTY rows, 14,803 BANKNIFTY
# rows, zero mismatches) - these are genuine Dhan API responses, not a local
# fabrication, but they don't represent real tradable session activity and
# don't belong in session-based research. Scoped to exactly what was
# verified: only these 2 symbols, only 5m, only this date range.
#
# A bar is excluded when either the calendar date is a Saturday/Sunday (NSE
# has no legitimate session at all that day, no matter what clock time a bar
# carries) or the clock time falls outside 09:15-15:30. Both conditions are
# needed: checking clock time alone was found, empirically, to miss 4 of the
# 5 fabricated Saturdays in this window (2021-08-21, 2021-11-13, 2022-01-08,
# 2022-04-30) - on those dates EVERY bar happens to be clock-stamped as if it
# were real 09:15-15:30 trading hours. A legitimate weekday session bar is
# never touched by either condition. See docs/superpowers/reports/
# 2026-08-13-epoch-b-research-universe-audit.md's 2026-08-15 update.
_VERIFIED_OFF_SESSION_EXCLUSIONS = (
    # (symbol, timeframe, start_date, end_date) - both dates inclusive.
    ("NIFTY", "5m", "2021-08-16", "2022-04-30"),
    ("BANKNIFTY", "5m", "2021-08-16", "2022-04-30"),
)


def _exclude_verified_off_session_bars(df: pd.DataFrame, symbol: str, timeframe: str) -> pd.DataFrame:
    """Drop verified off-session bars for the pinned (symbol, timeframe,
    date range) entries in ``_VERIFIED_OFF_SESSION_EXCLUSIONS``.

    Args:
        df: Raw candles for ``symbol``/``timeframe``, as returned by the
            fetcher - not yet normalized.
        symbol: The instrument ``df`` was loaded for.
        timeframe: The timeframe ``df`` was loaded for.

    Returns:
        ``df`` unchanged unless ``(symbol, timeframe)`` matches a pinned
        entry, in which case bars are removed for dates within that entry's
        range that are either a Saturday/Sunday or outside 09:15-15:30.
        Every legitimate weekday session bar is always kept.
    """
    if df is None or df.empty:
        return df

    matching_ranges = [
        (start, end) for exc_symbol, exc_timeframe, start, end in _VERIFIED_OFF_SESSION_EXCLUSIONS
        if exc_symbol == symbol and exc_timeframe == timeframe
    ]
    if not matching_ranges:
        return df

    timestamps = pd.to_datetime(df["timestamp"])
    dates = timestamps.dt.date
    times = timestamps.dt.time
    is_weekend = timestamps.dt.dayofweek >= 5  # 5=Saturday, 6=Sunday

    in_excluded_range = pd.Series(False, index=df.index)
    for start, end in matching_ranges:
        start_date, end_date = pd.Timestamp(start).date(), pd.Timestamp(end).date()
        in_excluded_range |= (dates >= start_date) & (dates <= end_date)

    outside_session = (times < _SESSION_START) | (times > _SESSION_END)
    drop = in_excluded_range & (is_weekend | outside_session)
    return df.loc[~drop].reset_index(drop=True)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by timestamp, tz-normalize to Asia/Kolkata, cast OHLCV dtypes.

    Args:
        df: Raw OHLCV candles, any order/tz.

    Returns:
        A new, normalized DataFrame. Empty input returns an empty frame
        with the expected columns.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=_REQUIRED_COLUMNS)

    normalized = df.sort_values("timestamp").reset_index(drop=True).copy()
    timestamps = pd.to_datetime(normalized["timestamp"])
    normalized["timestamp"] = (
        timestamps.dt.tz_localize(RESEARCH_TIMEZONE)
        if timestamps.dt.tz is None
        else timestamps.dt.tz_convert(RESEARCH_TIMEZONE)
    )
    for column, dtype in _NORMALIZED_DTYPES.items():
        if column in normalized.columns:
            normalized[column] = normalized[column].astype(dtype)
    return normalized


def fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 over the normalized frame's canonical byte serialization.

    Args:
        df: Candles to fingerprint (normalized internally, so the caller
            doesn't need to pre-normalize).

    Returns:
        A hex digest that changes iff the normalized data changes.
    """
    normalized = normalize(df)
    payload = normalized.to_csv(index=False, float_format="%.6f").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def dataset_version(symbol: str, timeframe: str, df: pd.DataFrame) -> str:
    """Stable identity of the data behind one (symbol, timeframe) read.

    Derived from the validated warehouse *cache file* — its path, mtime and
    size — not from the frame handed in. load_dataset() trims to a window
    counted back from wall-clock now, so fingerprint()ing that frame yields a
    different value every time a new bar crosses the trim boundary (every 5
    minutes on 5m data). Anything keyed on "did the data change" must not
    drift like that: the cache file only changes when the warehouse is
    explicitly refreshed, which is the real signal.

    Args:
        symbol: e.g. "NIFTY".
        timeframe: e.g. "1d" or "5m".
        df: Fallback subject — fingerprint()ed when no warehouse file backs
            this pair (an unsupported symbol, or synthetic/test data), so
            callers always get some identity rather than None.

    Returns:
        A hex digest, stable across wall-clock time while the cache file is.
    """
    try:
        stat = research_cache_path(symbol, timeframe).stat()
    except (ValueError, OSError):
        return fingerprint(df)
    payload = f"{symbol}|{timeframe}|{stat.st_mtime_ns}|{stat.st_size}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_dataset(symbol: str, timeframe: str, days: int) -> pd.DataFrame:
    """Load candles for research use via the validated warehouse cache only.

    Args:
        symbol: e.g. "NIFTY".
        timeframe: e.g. "1d" or "5m".
        days: Calendar days of history to return, counted back from now.
            Still honoured after the move to the cache-only read path - the
            cached warehouse spans ~5 years, so a caller asking for a
            narrower window (e.g. research/config.yaml's history_days) must
            get that window, not silently the whole file.

    Returns:
        Raw (not yet normalized) OHLCV candles from the validated warehouse,
        read from the source research_source_for() picks for this symbol.

    Raises:
        ResearchDataUnavailableError: If that symbol's own cache file is
            missing - a research read never live-fetches to fill the gap.
        ValueError: If symbol isn't a supported instrument.
    """
    symbol = normalise_symbol(symbol)
    fetcher = DhanFetcher()
    raw = fetcher.fetch_research_data(symbol=symbol, timeframe=timeframe, days=days)
    return _exclude_verified_off_session_bars(raw, symbol, timeframe)
