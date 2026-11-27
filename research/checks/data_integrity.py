"""DATA_001 — OHLC coherence and finite/positive price checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.core.models import CheckContext, CheckResult, CheckStatus, Severity
from research.core.registry import register_check

CHECK_ID = "DATA_001"
CHECK_NAME = "Data Integrity"
CATEGORY = "data_quality"

# Floating-point tolerance for the OHLC coherence comparison, not a data
# quality allowance: a 2026-08-09 investigation (see
# docs/superpowers/reports/2026-08-09-data001-investigation-report.md) found
# genuinely-coherent candles being flagged due to float32-rounded values
# mixed with float64-exact values in the same row, producing ~1e-8 relative
# noise, alongside real coherence violations with relative error of 1e-4 or
# larger. This warehouse's real OHLC data is also quantized to a 0.05
# minimum price increment, so rtol * price must never reach 0.05 at any
# price level the data actually spans (BANKNIFTY runs above 60,000). At
# 5e-7, RTOL sits ~4x above the float32 noise ceiling (~1.19e-7), ~220x
# below the smallest observed real anomaly's relative error (~1.1e-4), and
# yields at most ~0.031 of absorption even at BANKNIFTY's highest observed
# price (~61,557.65) - comfortably under the 0.05 quantum.
_COHERENCE_RTOL = 5e-7

# CEO-accepted, permanent exception for 4 documented, real OHLC-coherence
# anomalies (NSE's pre-open-auction open price genuinely diverging from that
# same candle's own continuous-trading high/low/close range). See the
# investigation (docs/superpowers/reports/2026-08-09-data001-investigation-report.md)
# and the governance decision (Brain/06 Decisions/Decision - Resolve Epoch
# B's Final Two Blockers.md), decided 2026-08-11. Matched on symbol,
# timestamp AND all four OHLC values exactly (see `_accepted_exceptions_mask`)
# so the exception silently stops applying the moment the underlying data
# ever changes - it must never widen into a blanket tolerance.
_ACCEPTED_EXCEPTIONS = (
    # (symbol, timestamp, open, high, low, close)
    ("NIFTY", "2022-03-25 09:15:00", 17289.00, 17287.0996, 17209.6504, 17215.0996),
    ("NIFTY", "2022-03-30 09:15:00", 17468.15, 17459.1992, 17401.25, 17404.6992),
    ("BANKNIFTY", "2022-03-30 09:15:00", 36241.55, 36228.8516, 36075.25, 36118.6484),
    ("BANKNIFTY", "2022-03-31 09:15:00", 36457.20, 36434.50, 36323.6484, 36378.6484),
)


def _accepted_exceptions_mask(df: pd.DataFrame, symbol: str) -> pd.Series:
    """Boolean mask of rows in ``df`` that exactly match one of the pinned,
    CEO-accepted OHLC-coherence exceptions for ``symbol``.

    Args:
        df: Candle dataframe with ``timestamp``, ``open``, ``high``, ``low``,
            ``close`` columns.
        symbol: The instrument ``df`` was loaded for. The pinned entries are
            per-instrument - a row must match both the symbol and every
            OHLC field exactly (not just the timestamp) to be exempt.

    Returns:
        A boolean ``Series`` aligned to ``df``'s index, True for rows that
        exactly match a pinned accepted exception.
    """
    # Gate 0's real path always hands us normalize()'s output, which
    # tz-localizes a tz-naive timestamp column to Asia/Kolkata (tz_localize,
    # never tz_convert - the wall-clock value is unchanged, only a tz label
    # is attached). The pinned entries above were transcribed as tz-naive
    # wall-clock values, so strip any tz label for this comparison only -
    # never tz_convert, which would shift the value instead of just
    # dropping its label. Work on a local copy; never mutate df itself.
    timestamps = df["timestamp"]
    if timestamps.dt.tz is not None:
        timestamps = timestamps.dt.tz_localize(None)

    mask = pd.Series(False, index=df.index)
    for exc_symbol, exc_ts, exc_open, exc_high, exc_low, exc_close in _ACCEPTED_EXCEPTIONS:
        if exc_symbol != symbol:
            continue
        mask |= (
            (timestamps == pd.Timestamp(exc_ts))
            & (df["open"] == exc_open)
            & (df["high"] == exc_high)
            & (df["low"] == exc_low)
            & (df["close"] == exc_close)
        )
    return mask


@register_check(id=CHECK_ID, name=CHECK_NAME, category=CATEGORY)
def run(context: CheckContext) -> CheckResult:
    """high >= max(open, close, low); low <= min(open, close, high), both
    within floating-point tolerance; no negative/zero/NaN/inf prices. Any
    violation beyond that tolerance is a data-integrity failure that
    invalidates downstream research, so CRITICAL - except the 4 pinned,
    CEO-accepted anomalies in `_ACCEPTED_EXCEPTIONS`, which are excluded
    from OHLC-coherence violations only (never from the non-positive/
    non-finite checks)."""
    df = context.dataframe
    ohlc = df[["open", "high", "low", "close"]]

    row_max = ohlc[["open", "close", "low"]].max(axis=1)
    row_min = ohlc[["open", "close", "high"]].min(axis=1)
    bad_range = (
        (df["high"] < row_max) & ~np.isclose(df["high"], row_max, rtol=_COHERENCE_RTOL, atol=0.0)
    ) | (
        (df["low"] > row_min) & ~np.isclose(df["low"], row_min, rtol=_COHERENCE_RTOL, atol=0.0)
    )

    accepted = _accepted_exceptions_mask(df, context.symbol)
    exempted = bad_range & accepted
    accepted_exceptions_count = int(exempted.sum())
    bad_range = bad_range & ~accepted

    non_positive = (ohlc <= 0).any(axis=1)
    non_finite = ~np.isfinite(ohlc.to_numpy()).all(axis=1)

    violations = bad_range | non_positive | non_finite
    violation_count = int(violations.sum())

    evidence = {"rows_checked": len(df), "violation_count": violation_count,
                "accepted_exceptions_count": accepted_exceptions_count}
    if accepted_exceptions_count:
        evidence["accepted_exception_timestamps"] = [str(ts) for ts in df.loc[exempted, "timestamp"]]

    if violation_count == 0:
        summary = f"All {len(df)} candles have coherent OHLC data."
        if accepted_exceptions_count:
            summary = (
                f"All {len(df)} candles have coherent OHLC data, except "
                f"{accepted_exceptions_count} documented, CEO-accepted exceptions."
            )
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.PASS,
            severity=Severity.INFO, summary=summary,
            evidence=evidence,
            recommendation="No action needed.", symbol=context.symbol, timeframe=context.timeframe,
        )

    affected = df.loc[violations, "timestamp"].head(10)
    evidence["affected_timestamps"] = [str(ts) for ts in affected]
    return CheckResult.make(
        check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.FAIL,
        severity=Severity.CRITICAL,
        summary=f"{violation_count} of {len(df)} candles have incoherent OHLC or non-finite prices.",
        evidence=evidence,
        recommendation="Re-fetch this symbol/timeframe with force_refresh=True; if it recurs, the source is bad.",
        symbol=context.symbol, timeframe=context.timeframe,
    )
