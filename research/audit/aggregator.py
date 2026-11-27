"""Combines every evaluator's independent output into one immutable,
hashed StrategyEvidence. This is the only place evidence categories are
assembled - evaluators never see each other's output.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any

from research.audit.models import SampleSizeEvidence, StrategyEvidence


def combine_evidence(
    strategy_name: str,
    symbols_tested: list[str],
    evaluator_results: dict[str, Any],
    sample_size: SampleSizeEvidence,
    artifact: dict[str, Any],
) -> StrategyEvidence:
    """Assemble StrategyEvidence from every evaluator's independent output.

    Args:
        strategy_name: The strategy being audited.
        symbols_tested: Symbols the evidence was computed across.
        evaluator_results: Keyed by evaluator ID; see module docstring in
            engine.py for the exact keys expected.
        sample_size: Computed directly from the base backtest (no dedicated evaluator).
        artifact: Provenance dict (git commit, config hash, etc.).

    Returns:
        The frozen, hashed StrategyEvidence.
    """
    monte_carlo_bundle = evaluator_results["AUDIT_EVAL_MONTE_CARLO"]
    partial = StrategyEvidence(
        strategy_name=strategy_name,
        symbols_tested=list(symbols_tested),
        performance=evaluator_results["AUDIT_EVAL_PERFORMANCE"],
        walk_forward=evaluator_results["AUDIT_EVAL_WALK_FORWARD"],
        monte_carlo=monte_carlo_bundle["monte_carlo"],
        bootstrap=monte_carlo_bundle["bootstrap"],
        parameter_sensitivity=evaluator_results["AUDIT_EVAL_PARAM_SENSITIVITY"],
        cost_sensitivity=evaluator_results["AUDIT_EVAL_COST_SENSITIVITY"],
        slippage_sensitivity=evaluator_results["AUDIT_EVAL_SLIPPAGE_SENSITIVITY"],
        regime_breakdown=evaluator_results["AUDIT_EVAL_REGIME"],
        rolling_performance=evaluator_results["AUDIT_EVAL_ROLLING"],
        sample_size=sample_size,
        artifact=artifact,
        evidence_hash="",
    )
    return dataclasses.replace(partial, evidence_hash=compute_evidence_hash(partial))


def compute_evidence_hash(evidence: StrategyEvidence) -> str:
    """The canonical SHA-256 of a StrategyEvidence's content.

    The one definition of this canonicalization: `main.py`'s `reclassify`
    re-derives it to detect tampering, so a second copy that drifted would
    make every stored evidence file look tampered with.

    Args:
        evidence: The evidence to hash. Its own `evidence_hash` field is
            excluded (blanked) so hashing is idempotent - hashing an
            already-stamped evidence reproduces the same digest.

    Returns:
        The hex digest.
    """
    stripped = dataclasses.replace(evidence, evidence_hash="")
    canonical = json.dumps(dataclasses.asdict(stripped), sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
