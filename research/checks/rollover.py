"""DATA_008 — Futures rollover validation.

Always SKIPPED: this system trades index/cash instruments (NIFTY, BANKNIFTY,
MCX Gold) and equity spot prices, never rolling futures contracts, so there
is no rollover to validate. A real, pluggable check file — not a runner
special-case — so the report states this explicitly instead of silently
omitting the check, and so it's trivial to make real if futures trading is
ever added.
"""
from __future__ import annotations

from research.core.models import CheckContext, CheckResult, CheckStatus, Severity
from research.core.registry import register_check

CHECK_ID = "DATA_008"
CHECK_NAME = "Futures Rollover"
CATEGORY = "methodology"


@register_check(id=CHECK_ID, name=CHECK_NAME, category=CATEGORY)
def run(context: CheckContext) -> CheckResult:
    return CheckResult.make(
        check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.SKIPPED,
        severity=Severity.INFO,
        summary="No futures contracts are traded by this system (indices and cash equities only); "
                "there is no rollover to validate.",
        evidence={"symbol": context.symbol, "instrument_type": "index_or_cash_equity"},
        recommendation="Implement this check for real if/when futures trading is added.",
        symbol=context.symbol, timeframe=context.timeframe,
    )
