"""Pure evaluation of a DeploymentProtocol against observed metrics.

Deliberately has no side effects and touches nothing outside this module -
it answers "which conditions are breached", it does not disable a strategy,
send an alert, or write anywhere. Wiring this into execution/risk_manager.py
or any live-trading path is a distinct, separately-approved future step,
not part of this milestone.
"""
from __future__ import annotations

from research.governance.protocol import DeploymentProtocol, ShutdownCondition

#: Maps a condition's metric name to the keyword argument evaluate_shutdown()
#: expects for it - kept as an explicit table (not string-formatted lookups)
#: so an unrecognized metric name in a future protocol version fails loudly.
_METRIC_KWARGS = {
    "drawdown_pct": "drawdown_pct",
    "flat_days": "flat_days",
    "daily_loss_pct": "daily_loss_pct",
}


def evaluate_shutdown(
    protocol: DeploymentProtocol, *, drawdown_pct: float, flat_days: float, daily_loss_pct: float,
) -> list[ShutdownCondition]:
    """Check observed metrics against every shutdown_conditions entry.

    Args:
        protocol: The deployment protocol to evaluate against.
        drawdown_pct: Currently observed drawdown, percent.
        flat_days: Currently observed days since the last new equity high.
        daily_loss_pct: Today's observed loss, percent.

    Returns:
        Every breached condition, in the order they appear in the protocol.
        Empty if nothing is breached.

    Raises:
        KeyError: If a condition in the protocol names a metric this
            function doesn't know how to evaluate - fails loudly rather
            than silently skipping an unrecognized condition.
    """
    observed = {"drawdown_pct": drawdown_pct, "flat_days": flat_days, "daily_loss_pct": daily_loss_pct}
    breached = []
    for condition in protocol.shutdown_conditions:
        if condition.metric not in _METRIC_KWARGS:
            raise KeyError(
                f"Shutdown condition {condition.name!r} references unknown metric "
                f"{condition.metric!r} - evaluate_shutdown() only knows {sorted(_METRIC_KWARGS)}."
            )
        value = observed[condition.metric]
        if condition.direction == "exceeds" and value > condition.threshold:
            breached.append(condition)
        elif condition.direction == "falls_below" and value < condition.threshold:
            breached.append(condition)
    return breached
