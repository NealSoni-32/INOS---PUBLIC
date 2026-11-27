"""AUDIT_EVAL_SLIPPAGE_SENSITIVITY — PF at 1x/2x/4x the documented
slippage_bps, holding every fee/tax rate fixed (orthogonal to cost_sensitivity.py)."""
from __future__ import annotations

import dataclasses

from research.audit.evaluators._shared import cost_model_classes, pooled_trades_after_rerun, profit_factor
from research.audit.models import Measurement, SlippageSensitivityEvidence
from research.core.registry import register_check

CHECK_ID = "AUDIT_EVAL_SLIPPAGE_SENSITIVITY"
_MULTIPLIERS = (1.0, 2.0, 4.0)


@register_check(id=CHECK_ID, name="Slippage Sensitivity", category="robustness")
def run(strategy_name, backtest_results, raw_data, config) -> SlippageSensitivityEvidence:
    config_class, model_class = cost_model_classes(config)
    base_config = config_class()

    pf_by_multiplier = {}
    for multiplier in _MULTIPLIERS:
        scaled = dataclasses.replace(base_config, slippage_bps=base_config.slippage_bps * multiplier)
        model = model_class(scaled)
        trades = pooled_trades_after_rerun(strategy_name, backtest_results.keys(), raw_data, cost_model=model)
        pf_by_multiplier[multiplier] = profit_factor(trades)

    return SlippageSensitivityEvidence(
        profit_factor_at_documented_bps=Measurement(pf_by_multiplier[1.0]),
        profit_factor_at_2x_bps=Measurement(pf_by_multiplier[2.0]),
        profit_factor_at_4x_bps=Measurement(pf_by_multiplier[4.0]),
        breakeven_slippage_bps=Measurement(_breakeven_bps(pf_by_multiplier, base_config.slippage_bps)),
    )


def _breakeven_bps(pf_by_multiplier: dict, documented_bps: float) -> float:
    """Linear-interpolate the slippage_bps level at which PF crosses 1.0."""
    points = sorted((multiplier * documented_bps, pf) for multiplier, pf in pf_by_multiplier.items())
    for (bps1, pf1), (bps2, pf2) in zip(points, points[1:]):
        if pf1 >= 1.0 > pf2:
            fraction = (pf1 - 1.0) / (pf1 - pf2) if pf1 != pf2 else 0.0
            return bps1 + fraction * (bps2 - bps1)
    if points[-1][1] >= 1.0:
        return points[-1][0] * 2
    return points[0][0]
