"""AUDIT_EVAL_REGIME — per-regime trade/PF breakdown from the pooled
trades' existing `regime` column (no new data needed)."""
from __future__ import annotations

from research.audit.evaluators._shared import pool_trades
from research.audit.models import Measurement, RegimeBreakdownEvidence
from research.core.registry import register_check

CHECK_ID = "AUDIT_EVAL_REGIME"


@register_check(id=CHECK_ID, name="Regime Breakdown", category="robustness")
def run(strategy_name, backtest_results, raw_data, config) -> RegimeBreakdownEvidence:
    trades = pool_trades(backtest_results)
    if trades.empty:
        return RegimeBreakdownEvidence(per_regime={}, max_regime_profit_concentration_pct=Measurement(0.0))

    trades = trades.copy()
    trades["regime"] = trades["regime"].fillna("UNKNOWN")

    per_regime: dict[str, dict[str, float]] = {}
    for regime, group in trades.groupby("regime"):
        per_regime[str(regime)] = {
            "trades": float(len(group)),
            "win_rate": float((group["net_pnl"] > 0).mean() * 100),
            "net_pnl": float(group["net_pnl"].sum()),
        }

    total_positive_profit = sum(max(stats["net_pnl"], 0.0) for stats in per_regime.values())
    if total_positive_profit <= 0:
        concentration = 0.0
    else:
        concentration = max(max(stats["net_pnl"], 0.0) / total_positive_profit * 100 for stats in per_regime.values())

    return RegimeBreakdownEvidence(per_regime=per_regime, max_regime_profit_concentration_pct=Measurement(concentration))
