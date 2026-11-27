"""AUDIT_EVAL_COST_SENSITIVITY — PF at 1x/1.5x/2x the documented cost
schedule, by scaling every fee/tax rate field (not slippage — see
slippage_sensitivity.py for that, kept orthogonal on purpose)."""
from __future__ import annotations

import dataclasses

from research.audit.evaluators._shared import cost_model_classes, pooled_trades_after_rerun, profit_factor
from research.audit.models import CostSensitivityEvidence, Measurement
from research.core.registry import register_check

CHECK_ID = "AUDIT_EVAL_COST_SENSITIVITY"
_MULTIPLIERS = (1.0, 1.5, 2.0)
_SCALABLE_FIELDS = (
    "brokerage_flat", "brokerage_pct", "stt_pct", "exchange_pct",
    "sebi_per_crore", "stamp_duty_pct", "dp_charge_flat",
)


@register_check(id=CHECK_ID, name="Cost Sensitivity", category="robustness")
def run(strategy_name, backtest_results, raw_data, config) -> CostSensitivityEvidence:
    config_class, model_class = cost_model_classes(config)
    base_config = config_class()

    pf_by_multiplier = {}
    for multiplier in _MULTIPLIERS:
        model = model_class(_scale(base_config, multiplier))
        trades = pooled_trades_after_rerun(strategy_name, backtest_results.keys(), raw_data, cost_model=model)
        pf_by_multiplier[multiplier] = profit_factor(trades)

    return CostSensitivityEvidence(
        profit_factor_at_1x_cost=Measurement(pf_by_multiplier[1.0]),
        profit_factor_at_1_5x_cost=Measurement(pf_by_multiplier[1.5]),
        profit_factor_at_2x_cost=Measurement(pf_by_multiplier[2.0]),
        breakeven_cost_multiplier=Measurement(_breakeven(pf_by_multiplier)),
    )


def _scale(base, multiplier: float):
    overrides = {
        field.name: getattr(base, field.name) * multiplier
        for field in dataclasses.fields(base)
        if field.name in _SCALABLE_FIELDS
    }
    return dataclasses.replace(base, **overrides)


def _breakeven(pf_by_multiplier: dict) -> float:
    """Linear-interpolate the cost multiplier at which PF crosses 1.0."""
    points = sorted(pf_by_multiplier.items())
    for (m1, pf1), (m2, pf2) in zip(points, points[1:]):
        if pf1 >= 1.0 > pf2:
            fraction = (pf1 - 1.0) / (pf1 - pf2) if pf1 != pf2 else 0.0
            return m1 + fraction * (m2 - m1)
    if points[-1][1] >= 1.0:
        return points[-1][0] * 2  # still profitable past the tested range
    return points[0][0]  # already unprofitable at the smallest tested multiplier
