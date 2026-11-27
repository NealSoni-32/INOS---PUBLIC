"""DATA_003 — Missing candle detection: daily calendar gaps, intraday session coverage."""
from __future__ import annotations

from typing import Any

import pandas as pd

from research.core.models import CheckContext, CheckResult, CheckStatus, Severity
from research.core.registry import register_check

CHECK_ID = "DATA_003"
CHECK_NAME = "Missing Candles"
CATEGORY = "data_quality"


@register_check(id=CHECK_ID, name=CHECK_NAME, category=CATEGORY)
def run(context: CheckContext) -> CheckResult:
    df = context.dataframe
    thresholds = context.config["thresholds"]

    if df.empty:
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.FAIL,
            severity=Severity.CRITICAL, summary="No candles at all for this symbol/timeframe.",
            evidence={"rows": 0}, recommendation="Fetch data before running Gate 0.",
            symbol=context.symbol, timeframe=context.timeframe,
        )

    if context.timeframe == "1d":
        return _check_daily(context, df, thresholds)
    return _check_intraday(context, df, thresholds)


def _make(context: CheckContext, status: CheckStatus, severity: Severity, summary: str, evidence: dict[str, Any]) -> CheckResult:
    recommendation = (
        "No action needed." if status == CheckStatus.PASS
        else "Re-fetch the affected symbol/timeframe with force_refresh=True and re-run Gate 0."
    )
    return CheckResult.make(
        check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=status, severity=severity,
        summary=summary, evidence=evidence, recommendation=recommendation,
        symbol=context.symbol, timeframe=context.timeframe,
    )


def _check_daily(context: CheckContext, df: pd.DataFrame, thresholds: dict[str, Any]) -> CheckResult:
    warn_days = thresholds["missing_daily_warn_days"]
    error_days = thresholds["missing_daily_error_days"]

    gaps = df["timestamp"].diff().dt.days.dropna()
    worst = float(gaps.max()) if not gaps.empty else 0.0
    offending = df.loc[gaps[gaps > warn_days].index, "timestamp"]
    affected_dates = [str(pd.Timestamp(ts).date()) for ts in offending.head(10)]

    if worst > error_days:
        status, severity = CheckStatus.FAIL, Severity.ERROR
    elif worst > warn_days:
        status, severity = CheckStatus.FAIL, Severity.WARN
    else:
        status, severity = CheckStatus.PASS, Severity.INFO

    summary = f"Largest gap between daily bars is {worst:.0f} day(s)"
    summary += f", around {affected_dates[0]}." if affected_dates else "."

    return _make(context, status, severity, summary, {
        "max_gap_days": worst, "warn_threshold_days": warn_days,
        "error_threshold_days": error_days, "affected_dates": affected_dates,
    })


def _check_intraday(context: CheckContext, df: pd.DataFrame, thresholds: dict[str, Any]) -> CheckResult:
    expected = thresholds["expected_intraday_bars_per_day"]
    warn_pct = thresholds["missing_intraday_warn_pct"]
    error_pct = thresholds["missing_intraday_error_pct"]
    days_warn_pct = thresholds["missing_intraday_days_warn_pct"]
    days_error_pct = thresholds["missing_intraday_days_error_pct"]

    counts = df.groupby(df["timestamp"].dt.date).size()
    ratios = counts / expected
    total_days = len(ratios)

    error_days = ratios[ratios < error_pct]
    degraded_days = ratios[ratios < warn_pct]  # includes error_days
    error_days_pct = len(error_days) / total_days
    degraded_days_pct = len(degraded_days) / total_days

    if error_days_pct > days_error_pct:
        status, severity = CheckStatus.FAIL, Severity.ERROR
    elif degraded_days_pct > days_warn_pct:
        status, severity = CheckStatus.FAIL, Severity.WARN
    else:
        status, severity = CheckStatus.PASS, Severity.INFO

    worst_day = counts.idxmin()
    worst_count = int(counts.min())
    missing_bars = max(expected - worst_count, 0)
    summary = (
        f"{len(degraded_days)}/{total_days} day(s) ({degraded_days_pct:.1%}) below "
        f"{warn_pct:.0%} bar coverage, {len(error_days)} ({error_days_pct:.1%}) below "
        f"{error_pct:.0%}. Worst day {worst_day}: {worst_count}/{expected} bars."
    )

    return _make(context, status, severity, summary, {
        "expected_bars": expected, "found_bars": worst_count, "missing_bars": missing_bars,
        "total_days": total_days,
        "degraded_days_count": len(degraded_days), "degraded_days_pct": degraded_days_pct,
        "error_days_count": len(error_days), "error_days_pct": error_days_pct,
        "affected_dates": [str(d) for d in degraded_days.index[:10]],
    })
