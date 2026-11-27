"""DATA_006 — Cost model config matches the schedule documented in README.md.

Not arithmetic re-verification (tests/test_cost_model.py already covers
CostModel/DeliveryCostModel's math against hand-computed figures) — this
guards against the RATE CARD silently drifting from what's documented,
which would make every backtest's net numbers wrong without anyone noticing.
"""
from __future__ import annotations

from typing import Any

from backtesting.cost_model import CostConfig, DeliveryCostConfig
from research.core.models import CheckContext, CheckResult, CheckStatus, Severity
from research.core.registry import register_check

CHECK_ID = "DATA_006"
CHECK_NAME = "Cost Model Validation"
CATEGORY = "cost_model"

#: The intraday schedule documented in README.md's "Costs" section.
_EXPECTED_INTRADAY = {
    "brokerage_flat": 20.0,
    "brokerage_pct": 0.0003,
    "stt_pct": 0.00025,
    "exchange_pct": 0.0000325,
    "sebi_per_crore": 10.0,
    "stamp_duty_pct": 0.00003,
    "gst_pct": 0.18,
}

#: The delivery schedule documented in DeliveryCostConfig's own docstring.
_EXPECTED_DELIVERY = {
    "brokerage_flat": 0.0,
    "brokerage_pct": 0.0,
    "stt_pct": 0.00001,
    "stamp_duty_pct": 0.00015,
    "exchange_pct": 0.0000297,
    "sebi_per_crore": 10.0,
    "dp_charge_flat": 14.75,
    "gst_pct": 0.18,
}


@register_check(id=CHECK_ID, name=CHECK_NAME, category=CATEGORY)
def run(context: CheckContext) -> CheckResult:
    mismatches: list[dict[str, Any]] = []
    mismatches += _diff("CostConfig", CostConfig(), _EXPECTED_INTRADAY)
    mismatches += _diff("DeliveryCostConfig", DeliveryCostConfig(), _EXPECTED_DELIVERY)

    if not mismatches:
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.PASS,
            severity=Severity.INFO,
            summary="CostConfig and DeliveryCostConfig match the schedule documented in README.md.",
            evidence={"fields_checked": len(_EXPECTED_INTRADAY) + len(_EXPECTED_DELIVERY)},
            recommendation="No action needed.", symbol=context.symbol, timeframe=context.timeframe,
        )

    return CheckResult.make(
        check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.FAIL,
        severity=Severity.CRITICAL,
        summary=f"{len(mismatches)} cost model field(s) diverge from the documented schedule.",
        evidence={"mismatches": mismatches},
        recommendation="Either update README.md's documented schedule or fix the drifted "
                        "CostConfig/DeliveryCostConfig field — every backtest's net P&L depends on this.",
        symbol=context.symbol, timeframe=context.timeframe,
    )


def _diff(config_name: str, config: Any, expected: dict[str, float]) -> list[dict[str, Any]]:
    mismatches = []
    for field, expected_value in expected.items():
        actual_value = getattr(config, field)
        if actual_value != expected_value:
            mismatches.append({
                "config": config_name, "field": field,
                "expected": expected_value, "actual": actual_value,
            })
    return mismatches
