"""The Policy stage: Evidence -> Rule Evaluation -> [Policy] -> Verdict.

Every verdict condition is evaluated independently against the complete
set of rule outcomes - never as an if/elif chain - so ordering can never
decide the outcome. classify() asserts at most one of {KEEP, REMOVE,
REWRITE} holds; a policy bug that makes two hold simultaneously produces
RESEARCH with the conflict recorded, never a silently-picked verdict.
"""
from __future__ import annotations

from research.audit.models import ClassificationResult, Policy, RuleOutcome, RuleStatus


def classify(
    strategy_name: str,
    rule_outcomes: list[RuleOutcome],
    policy: Policy,
    evidence_hash: str,
    audit_framework_version: str,
    classifier_version: str,
    alternate_rule_outcomes: list[RuleOutcome] | None = None,
    alternate_neighbors_profitable: bool = False,
) -> ClassificationResult:
    """Apply a policy's verdict_composition to a complete set of rule outcomes.

    Args:
        strategy_name: The strategy being classified.
        rule_outcomes: Every rule's outcome (from rules.evaluate_rules),
            not just the ones that end up deciding the verdict.
        policy: Defines keep_all_of / remove_any_of / the rewrite condition.
        evidence_hash: Stamped into the result for reproducibility checks.
        audit_framework_version: Stamped into the result.
        classifier_version: Stamped into the result.
        alternate_rule_outcomes: If a parameter-sensitivity sweep found a
            candidate alternate configuration, its re-validated outcomes
            (from rules.evaluate_rules_for_alternate) - required for a
            REWRITE verdict to be reachable.
        alternate_neighbors_profitable: Whether the alternate's grid
            neighbors are also profitable (not an isolated spike) -
            required for REWRITE.

    Returns:
        The classification, with every rule's outcome preserved in `reasons`.
    """
    by_name = {o.rule_name: o for o in rule_outcomes}
    composition = policy.verdict_composition

    keep_holds = all(_lookup(by_name, name).status == RuleStatus.SATISFIED for name in composition.keep_all_of)

    remove_holds = any(
        all(_lookup(by_name, req.rule).status == req.status for req in group)
        for group in composition.remove_any_of
    )

    rewrite_holds = _rewrite_holds(
        composition.keep_all_of, by_name, alternate_rule_outcomes, alternate_neighbors_profitable,
        remove_holds=remove_holds,
    )

    matched = [name for name, holds in (("KEEP", keep_holds), ("REMOVE", remove_holds), ("REWRITE", rewrite_holds)) if holds]

    reasons = list(rule_outcomes)
    if len(matched) > 1:
        verdict = "RESEARCH"
        reasons.append(RuleOutcome(
            rule_name="CLASSIFIER_INCONSISTENCY", status=RuleStatus.FAILED, observed_value=float(len(matched)),
            evidence_path="", rationale=f"Multiple verdict conditions held simultaneously: {matched}. "
                                        "This is a policy-authoring bug (the conditions should be mutually "
                                        "exclusive by construction) - defaulting to RESEARCH rather than "
                                        "silently picking one.",
        ))
    elif matched:
        verdict = matched[0]
    else:
        verdict = "RESEARCH"

    return ClassificationResult(
        strategy_name=strategy_name, verdict=verdict, reasons=reasons,
        policy_name=policy.policy_name, policy_version=policy.policy_version,
        audit_framework_version=audit_framework_version, classifier_version=classifier_version,
        evidence_hash=evidence_hash,
        statement=f"This verdict is valid under Threshold Policy v{policy.policy_version} ({policy.policy_name}).",
    )


def _lookup(by_name: dict[str, RuleOutcome], rule_id: str) -> RuleOutcome:
    """Resolve a verdict_composition rule reference, or say which one is wrong."""
    try:
        return by_name[rule_id]
    except KeyError:
        raise ValueError(
            f"Policy references unknown rule '{rule_id}' in verdict_composition "
            f"(evaluated rules: {sorted(by_name)})"
        ) from None


def _rewrite_holds(
    keep_all_of: list[str],
    by_name: dict[str, RuleOutcome],
    alternate_rule_outcomes: list[RuleOutcome] | None,
    alternate_neighbors_profitable: bool,
    remove_holds: bool = False,
) -> bool:
    """REWRITE requires: the default does NOT satisfy remove_any_of (a
    strategy with no salvageable edge is removed, not rewritten - REMOVE
    takes precedence, per the design spec's REWRITE preconditions), the
    default fails at least one keep_all_of rule, every "structural"
    keep_all_of rule (cost/slippage/regime/sample-size/parameter-surface-
    stability - none of which an alternate parameter choice changes) still
    passes on the DEFAULT's own evidence, and every keep_all_of rule an
    alternate config CAN answer (profitability/significance/walk-forward)
    is SATISFIED on the alternate, with non-isolated grid neighbors."""
    if remove_holds:
        return False  # REMOVE wins outright; not a policy inconsistency
    if not alternate_rule_outcomes:
        return False

    default_fails_keep = not all(_lookup(by_name, name).status == RuleStatus.SATISFIED for name in keep_all_of)
    if not default_fails_keep:
        return False  # nothing to rewrite - default already clears KEEP

    alt_by_name = {o.rule_name: o for o in alternate_rule_outcomes}
    alternate_answerable = {name for name in keep_all_of if name in alt_by_name}
    structural = set(keep_all_of) - alternate_answerable

    structural_ok = all(_lookup(by_name, name).status == RuleStatus.SATISFIED for name in structural)
    alternate_ok = all(alt_by_name[name].status == RuleStatus.SATISFIED for name in alternate_answerable)

    return structural_ok and alternate_ok and alternate_neighbors_profitable
