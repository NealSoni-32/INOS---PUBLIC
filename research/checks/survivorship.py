"""DATA_009 — Survivorship bias validation.

Always SKIPPED: every strategy here backtests a single instrument or index
against its own history, never an assembled stock-basket universe where
delisted constituents could be silently dropped. A real, pluggable check
file — not a runner special-case — so the report states this explicitly.
"""
from __future__ import annotations

from research.core.models import CheckContext, CheckResult, CheckStatus, Severity
from research.core.registry import register_check

CHECK_ID = "DATA_009"
CHECK_NAME = "Survivorship Bias"
CATEGORY = "methodology"


@register_check(id=CHECK_ID, name=CHECK_NAME, category=CATEGORY)
def run(context: CheckContext) -> CheckResult:
    return CheckResult.make(
        check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.SKIPPED,
        severity=Severity.INFO,
        summary="Backtests run against a single instrument/index, not an assembled stock-basket "
                "universe; there are no delisted constituents to be survivorship-biased by.",
        evidence={"symbol": context.symbol, "instrument_type": "single_instrument_or_index"},
        recommendation="Implement this check for real if/when a basket-universe strategy is added.",
        symbol=context.symbol, timeframe=context.timeframe,
    )
