"""Rule evaluation: turns StrategyEvidence + Policy into tri-state
RuleOutcomes. Generic and policy-parameterized - contains no threshold
values or rule names itself. This is the "Rule Evaluation" stage in
Evidence -> Rule Evaluation -> Policy -> Verdict.
"""
from __future__ import annotations

import re
from typing import Any

from research.audit.models import AlternateConfigurationEvidence, Policy, RuleOutcome, RuleStatus, StrategyEvidence

_LIST_INDEX_RE = re.compile(r"^(\w+)\[metric=(\w+)\]$")
_LOWER_RATIO_SUFFIX = ".confidence_interval.lower_ratio"

#: AlternateConfigurationEvidence only carries these four evidence
#: categories (deliberately - see its docstring). A rule is re-evaluable
#: against an alternate parameter configuration iff its evidence_path's
#: root attribute is one of these.
ALTERNATE_COMPATIBLE_ROOTS = frozenset({"performance", "walk_forward", "monte_carlo", "bootstrap"})


def evaluate_rules(evidence: StrategyEvidence, policy: Policy) -> list[RuleOutcome]:
    """Evaluate every rule in the policy against one strategy's evidence.

    Args:
        evidence: The immutable evidence to evaluate.
        policy: Defines which rules exist, their thresholds, and their
            documentation.

    Returns:
        One RuleOutcome per rule in the policy, in sorted-by-name order
        (deterministic regardless of dict iteration order).
    """
    return [
        _evaluate_one(name, policy.rules[name], evidence)
        for name in sorted(policy.rules)
    ]


def evaluate_rules_for_alternate(
    alternate: AlternateConfigurationEvidence, policy: Policy
) -> list[RuleOutcome]:
    """Evaluate only the rules an AlternateConfigurationEvidence can answer.

    Used by the REWRITE path: an alternate parameter configuration is
    re-validated on profitability/significance/walk-forward, but not on
    cost/slippage/regime/sample-size, which the parameter choice doesn't
    change (see AlternateConfigurationEvidence's docstring for why).

    Args:
        alternate: The best-grid-point's own re-validated evidence.
        policy: Same policy used for the primary evaluation.

    Returns:
        RuleOutcomes for exactly the rules whose evidence_path root is in
        ALTERNATE_COMPATIBLE_ROOTS, in sorted-by-name order.
    """
    applicable = {
        name: rule_def
        for name, rule_def in policy.rules.items()
        if rule_def.evidence_path.split(".")[0].split("[")[0] in ALTERNATE_COMPATIBLE_ROOTS
    }
    return [_evaluate_one(name, applicable[name], alternate) for name in sorted(applicable)]


def _evaluate_one(name: str, rule_def, evidence: StrategyEvidence) -> RuleOutcome:
    value = _resolve_evidence_path(rule_def.evidence_path, evidence)
    status = _classify(value, rule_def)
    return RuleOutcome(
        rule_name=name, status=status, observed_value=value,
        evidence_path=rule_def.evidence_path, rationale=rule_def.rationale,
    )


def _classify(value: float, rule_def) -> RuleStatus:
    if rule_def.direction == "higher_is_better":
        if value < rule_def.fail_boundary:
            return RuleStatus.FAILED
        if value >= rule_def.satisfied_boundary:
            return RuleStatus.SATISFIED
        return RuleStatus.BORDERLINE
    if rule_def.direction == "lower_is_better":
        if value > rule_def.fail_boundary:
            return RuleStatus.FAILED
        if value <= rule_def.satisfied_boundary:
            return RuleStatus.SATISFIED
        return RuleStatus.BORDERLINE
    raise ValueError(f"Unknown rule direction: {rule_def.direction!r}")


def _resolve_evidence_path(path: str, evidence: StrategyEvidence) -> float:
    if path.endswith(_LOWER_RATIO_SUFFIX):
        prefix = path[: -len(_LOWER_RATIO_SUFFIX)]
        bootstrap_evidence = _walk(prefix, evidence)
        point_estimate = bootstrap_evidence.point_estimate.value
        if point_estimate == 0:
            # Too few trades to resample (< MIN_TRADES_FOR_RESAMPLING in
            # monte_carlo.py) means point_estimate and lower are both the
            # evaluator's 0.0 "no evidence" sentinel - same convention every
            # other evaluator uses for empty input. Resolve to that same
            # sentinel rather than raising ZeroDivisionError.
            return 0.0
        return float(bootstrap_evidence.confidence_interval.lower / point_estimate)
    return float(_walk(path, evidence))


def _walk(path: str, evidence: StrategyEvidence) -> Any:
    current: Any = evidence
    for segment in path.split("."):
        match = _LIST_INDEX_RE.match(segment)
        if match:
            list_attr, metric_name = match.groups()
            current = _find_by_metric(getattr(current, list_attr), metric_name)
        else:
            current = getattr(current, segment)
    return current


def _find_by_metric(items: list, metric_name: str) -> Any:
    for item in items:
        name = getattr(item, "metric_tested", None) or getattr(item, "metric", None)
        if name == metric_name:
            return item
    raise ValueError(f"No evidence entry with metric '{metric_name}' found (checked {len(items)} entries)")
