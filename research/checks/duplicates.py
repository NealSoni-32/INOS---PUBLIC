"""DATA_002 — Exact duplicate timestamp detection."""
from __future__ import annotations

from research.core.models import CheckContext, CheckResult, CheckStatus, Severity
from research.core.registry import register_check

CHECK_ID = "DATA_002"
CHECK_NAME = "Duplicate Timestamps"
CATEGORY = "data_quality"


@register_check(id=CHECK_ID, name=CHECK_NAME, category=CATEGORY)
def run(context: CheckContext) -> CheckResult:
    df = context.dataframe
    duplicate_mask = df["timestamp"].duplicated(keep=False)
    duplicate_count = int(duplicate_mask.sum())

    if duplicate_count == 0:
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.PASS,
            severity=Severity.INFO, summary=f"No duplicate timestamps among {len(df)} candles.",
            evidence={"rows_checked": len(df), "duplicate_count": 0},
            recommendation="No action needed.", symbol=context.symbol, timeframe=context.timeframe,
        )

    affected = df.loc[duplicate_mask, "timestamp"].drop_duplicates().head(10)
    return CheckResult.make(
        check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.FAIL,
        severity=Severity.ERROR,
        summary=f"{duplicate_count} candles share a duplicated timestamp with another row.",
        evidence={
            "rows_checked": len(df),
            "duplicate_count": duplicate_count,
            "affected_timestamps": [str(ts) for ts in affected],
        },
        recommendation="Deduplicate the cache for this symbol/timeframe and re-fetch.",
        symbol=context.symbol, timeframe=context.timeframe,
    )
