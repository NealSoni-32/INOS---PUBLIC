"""DATA_005 — Dataset-aggregate timezone-mislabeling detection (intraday only).

Distinct from DATA_004: that check flags individual stray bars; this one
flags the whole dataset being systematically clustered at the wrong clock
hours (e.g. UTC timestamps naive-labeled as IST).
"""
from __future__ import annotations

from datetime import time as dt_time

from research.core.models import CheckContext, CheckResult, CheckStatus, Severity
from research.core.registry import register_check

CHECK_ID = "DATA_005"
CHECK_NAME = "Timezone Validation"
CATEGORY = "data_quality"


@register_check(id=CHECK_ID, name=CHECK_NAME, category=CATEGORY)
def run(context: CheckContext) -> CheckResult:
    if context.timeframe == "1d":
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.SKIPPED,
            severity=Severity.INFO, summary="Timezone validation only applies to intraday timeframes.",
            evidence={"timeframe": context.timeframe}, recommendation="No action needed.",
            symbol=context.symbol, timeframe=context.timeframe,
        )

    thresholds = context.config["thresholds"]
    session_start = _parse_hhmm(thresholds["session_start"])
    session_end = _parse_hhmm(thresholds["session_end"])
    error_pct = thresholds["timezone_outside_session_error_pct"]

    df = context.dataframe
    times = df["timestamp"].dt.time
    outside = (times < session_start) | (times > session_end)
    outside_pct = float(outside.mean()) if len(df) else 0.0

    if outside_pct > error_pct:
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.FAIL,
            severity=Severity.ERROR,
            summary=f"{outside_pct:.0%} of bars fall outside the "
                    f"{thresholds['session_start']}-{thresholds['session_end']} session — "
                    "the dataset looks systematically mislabeled, not just a few stray bars.",
            evidence={
                "outside_session_pct": outside_pct, "error_threshold_pct": error_pct,
                "rows_checked": len(df), "sample_hour_histogram": _hour_histogram(times),
            },
            recommendation="Check the source's timezone handling — this looks like naive UTC "
                            "timestamps being treated as IST wall-clock time.",
            symbol=context.symbol, timeframe=context.timeframe,
        )

    return CheckResult.make(
        check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.PASS, severity=Severity.INFO,
        summary=f"Only {outside_pct:.0%} of bars fall outside the session window — data looks correctly localized.",
        evidence={"outside_session_pct": outside_pct, "error_threshold_pct": error_pct, "rows_checked": len(df)},
        recommendation="No action needed.", symbol=context.symbol, timeframe=context.timeframe,
    )


def _parse_hhmm(value: str) -> dt_time:
    hour, minute = value.split(":")
    return dt_time(int(hour), int(minute))


def _hour_histogram(times) -> dict[str, int]:
    hours = times.apply(lambda t: t.hour)
    return {str(hour): int(count) for hour, count in hours.value_counts().sort_index().items()}
