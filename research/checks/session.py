"""DATA_004 — Per-bar NSE session-hours validation (intraday only)."""
from __future__ import annotations

from datetime import time as dt_time

from research.core.models import CheckContext, CheckResult, CheckStatus, Severity
from research.core.registry import register_check

CHECK_ID = "DATA_004"
CHECK_NAME = "Session Validation"
CATEGORY = "data_quality"


@register_check(id=CHECK_ID, name=CHECK_NAME, category=CATEGORY)
def run(context: CheckContext) -> CheckResult:
    if context.timeframe == "1d":
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.SKIPPED,
            severity=Severity.INFO, summary="Session-hours validation only applies to intraday timeframes.",
            evidence={"timeframe": context.timeframe}, recommendation="No action needed.",
            symbol=context.symbol, timeframe=context.timeframe,
        )

    thresholds = context.config["thresholds"]
    session_start = _parse_hhmm(thresholds["session_start"])
    session_end = _parse_hhmm(thresholds["session_end"])

    df = context.dataframe
    times = df["timestamp"].dt.time
    outside = (times < session_start) | (times > session_end)
    outside_count = int(outside.sum())

    if outside_count == 0:
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.PASS,
            severity=Severity.INFO,
            summary=f"All {len(df)} bars fall within the {thresholds['session_start']}-{thresholds['session_end']} session.",
            evidence={"rows_checked": len(df), "out_of_session_count": 0},
            recommendation="No action needed.", symbol=context.symbol, timeframe=context.timeframe,
        )

    affected = df.loc[outside, "timestamp"].head(10)
    return CheckResult.make(
        check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.FAIL, severity=Severity.WARN,
        summary=f"{outside_count} of {len(df)} bars fall outside the "
                f"{thresholds['session_start']}-{thresholds['session_end']} session.",
        evidence={
            "rows_checked": len(df), "out_of_session_count": outside_count,
            "affected_timestamps": [str(ts) for ts in affected],
        },
        recommendation="A few stray bars are usually pre/post-market ticks from the data source; "
                        "if the count is large, check DATA_005 (timezone) too.",
        symbol=context.symbol, timeframe=context.timeframe,
    )


def _parse_hhmm(value: str) -> dt_time:
    hour, minute = value.split(":")
    return dt_time(int(hour), int(minute))
