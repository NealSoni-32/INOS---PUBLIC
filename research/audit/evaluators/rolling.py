"""AUDIT_EVAL_ROLLING — rolling 20-trade profit factor over the trade
sequence (chronological, pooled across symbols)."""
from __future__ import annotations

from research.audit.evaluators._shared import pool_trades, profit_factor
from research.audit.models import Measurement, RollingPerformanceEvidence
from research.core.registry import register_check

CHECK_ID = "AUDIT_EVAL_ROLLING"
WINDOW_SIZE_TRADES = 20
#: The last window's PF must exceed the first window's by this factor to
#: count as "improving" (and fall below the other to count as "degrading").
#: A +/-5% band around flat, so ordinary noise isn't reported as a trend.
IMPROVEMENT_THRESHOLD = 1.05
DEGRADATION_THRESHOLD = 0.95


@register_check(id=CHECK_ID, name="Rolling Performance", category="robustness")
def run(strategy_name, backtest_results, raw_data, config) -> RollingPerformanceEvidence:
    trades = pool_trades(backtest_results)
    if trades.empty:
        return RollingPerformanceEvidence(
            window_size_trades=WINDOW_SIZE_TRADES, rolling_profit_factor_min=Measurement(0.0),
            rolling_profit_factor_max=Measurement(0.0), rolling_profit_factor_current=Measurement(0.0),
            rolling_profit_factor_trend="flat",
        )

    trades = trades.sort_values("entry_time").reset_index(drop=True)
    window = min(WINDOW_SIZE_TRADES, len(trades))

    pf_series = []
    for end in range(window, len(trades) + 1):
        pf_series.append(profit_factor(trades.iloc[end - window : end]))

    trend = "flat"
    if len(pf_series) >= 2:
        if pf_series[-1] > pf_series[0] * IMPROVEMENT_THRESHOLD:
            trend = "improving"
        elif pf_series[-1] < pf_series[0] * DEGRADATION_THRESHOLD:
            trend = "degrading"

    return RollingPerformanceEvidence(
        window_size_trades=WINDOW_SIZE_TRADES,
        rolling_profit_factor_min=Measurement(min(pf_series)),
        rolling_profit_factor_max=Measurement(max(pf_series)),
        rolling_profit_factor_current=Measurement(pf_series[-1]),
        rolling_profit_factor_trend=trend,
    )
