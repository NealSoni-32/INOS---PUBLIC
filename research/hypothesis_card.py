"""The Epoch C hypothesis "distinctness card": a small, versioned,
git-tracked YAML file, one per (candidate strategy, campaign), that records
- in the author's and reviewer's own words - how the candidate differs from
every previously-tested strategy family it could be confused with.

CEO-approved (Decision - Epoch C Strategy Distinctness, 2026-08-27) as the
MINIMAL lineage mechanism: a file convention plus a `HYPOTHESIS_CREATION`
trial referencing it. Deliberately NOT a schema change - no `predecessor_*`
columns on the `trials` table, no new lineage table.

The card carries its own SHA-256 content hash over its canonical body so a
silent post-registration edit (e.g. weakening a "TOO_SIMILAR" verdict to
"DISTINCT" after the fact) fails the load rather than passing unnoticed.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from research.distinctness_policy import ALLOWED_CARD_VERDICTS

#: Card fields that must be present and non-empty for the card to load.
#:
#: parameter_provenance / no_global_state_declaration (CEO directive
#: 2026-08-31, "INOS YELLOW->GREEN closure", Phase 4): governance controls,
#: not a sandbox - a required narrative plus a machine-checked literal-true
#: attestation, byte-for-byte the existing PowerSignoff/LookaheadSignoff
#: "reason + acknowledged_X = True" pattern. Not a distinctness_policy
#: change - this is card-schema validation, independent of the policy math.
_REQUIRED_SCALAR_FIELDS: tuple[str, ...] = (
    "strategy_name", "campaign", "mechanism", "information_set", "trigger",
    "expected_holding_period", "primary_failure_mode", "rationale",
    "reviewer", "registered_at", "policy_version",
    "parameter_provenance", "no_global_state_declaration",
)

#: Boolean attestations that must be the literal True (not just present).
_REQUIRED_TRUE_FIELDS: tuple[str, ...] = (
    "no_parameters_fitted_outside_training_window",
    "no_reliance_on_mutable_global_state",
)

#: How distinct each verdict is, most-distinct first. overall_verdict picks
#: the LEAST distinct across a card's predecessors (a TOO_SIMILAR or
#: CANNOT_DETERMINE against any one predecessor dominates).
_VERDICT_RANK: dict[str, int] = {
    "DISTINCT": 0,
    "PARTIALLY_DISTINCT": 1,
    "TOO_SIMILAR": 2,
    "CANNOT_DETERMINE": 3,
}


@dataclass(frozen=True)
class Predecessor:
    """One previously-tested strategy family the candidate was checked against."""

    name: str
    campaign: str | None
    comparison: str
    verdict: str


@dataclass(frozen=True)
class HypothesisCard:
    """A parsed, hash-verified distinctness card."""

    strategy_name: str
    campaign: str
    mechanism: str
    information_set: str
    trigger: str
    expected_holding_period: str
    primary_failure_mode: str
    predecessors: tuple[Predecessor, ...]
    rationale: str
    reviewer: str
    registered_at: str
    policy_version: str
    #: Governance declarations (2026-08-31): where every parameter came from,
    #: what window/method fitted it, and an explicit attestation that none
    #: was fitted using information outside the declared training/development
    #: window (never the spent holdout).
    parameter_provenance: str
    no_parameters_fitted_outside_training_window: bool
    #: The strategy does not intentionally rely on module-level mutable
    #: state, class-level mutable caches, singleton state, or external state
    #: that could influence a historical decision.
    no_global_state_declaration: str
    no_reliance_on_mutable_global_state: bool
    content_hash: str

    @property
    def overall_verdict(self) -> str:
        """The least-distinct verdict across every predecessor. An empty
        predecessor list is CANNOT_DETERMINE (there is nothing to compare
        against) - the policy's require_predecessor_comparison is what
        actually rejects that upstream; this keeps the property total."""
        if not self.predecessors:
            return "CANNOT_DETERMINE"
        return max(
            (p.verdict for p in self.predecessors),
            key=lambda verdict: _VERDICT_RANK[verdict],
        )


def canonical_card_hash(card: dict) -> str:
    """SHA-256 over the card's canonical body: every key except
    ``content_hash``, JSON-serialised with sorted keys so the digest is
    order-independent. This is what a stored ``content_hash`` must match.
    """
    body = {k: v for k, v in card.items() if k != "content_hash"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def load_hypothesis_card(path: Path | str) -> HypothesisCard:
    """Load, validate, and hash-verify a hypothesis card YAML file.

    Args:
        path: Path to a ``<strategy>_<campaign>.yaml`` card.

    Returns:
        The parsed, immutable, hash-verified card.

    Raises:
        FileNotFoundError: If the path doesn't exist.
        ValueError: If a required field is missing/empty, a predecessor
            verdict is unknown, or the stored content hash doesn't match the
            body (fail-closed on any tampering or malformed input).
    """
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Hypothesis card not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Hypothesis card {resolved} is not a mapping.")

    for field in _REQUIRED_SCALAR_FIELDS:
        value = raw.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Hypothesis card {resolved} is missing required field {field!r}.")

    for field in _REQUIRED_TRUE_FIELDS:
        if raw.get(field) is not True:
            raise ValueError(
                f"Hypothesis card {resolved}: {field!r} must be the literal boolean true "
                f"(got {raw.get(field)!r}). This is an explicit attestation, not a formality."
            )

    stored_hash = raw.get("content_hash")
    if not stored_hash or not str(stored_hash).strip():
        raise ValueError(f"Hypothesis card {resolved} has no content_hash.")
    expected = canonical_card_hash(raw)
    if str(stored_hash) != expected:
        raise ValueError(
            f"Hypothesis card {resolved} content hash mismatch: the body was edited after "
            f"registration (stored {stored_hash!r}, recomputed {expected!r})."
        )

    raw_predecessors = raw.get("predecessors") or []
    if not isinstance(raw_predecessors, list):
        raise ValueError(f"Hypothesis card {resolved}: predecessors must be a list.")
    predecessors: list[Predecessor] = []
    for entry in raw_predecessors:
        if not isinstance(entry, dict):
            raise ValueError(f"Hypothesis card {resolved}: each predecessor must be a mapping.")
        name = entry.get("name")
        comparison = entry.get("comparison")
        verdict = entry.get("verdict")
        if not name or not str(name).strip():
            raise ValueError(f"Hypothesis card {resolved}: a predecessor has no name.")
        if not comparison or not str(comparison).strip():
            raise ValueError(
                f"Hypothesis card {resolved}: predecessor {name!r} has no comparison/rationale."
            )
        if verdict not in ALLOWED_CARD_VERDICTS:
            raise ValueError(
                f"Hypothesis card {resolved}: predecessor {name!r} has unknown verdict "
                f"{verdict!r} - must be one of {sorted(ALLOWED_CARD_VERDICTS)}."
            )
        predecessors.append(
            Predecessor(
                name=str(name),
                campaign=(str(entry["campaign"]) if entry.get("campaign") else None),
                comparison=str(comparison),
                verdict=str(verdict),
            )
        )

    return HypothesisCard(
        strategy_name=str(raw["strategy_name"]),
        campaign=str(raw["campaign"]),
        mechanism=str(raw["mechanism"]),
        information_set=str(raw["information_set"]),
        trigger=str(raw["trigger"]),
        expected_holding_period=str(raw["expected_holding_period"]),
        primary_failure_mode=str(raw["primary_failure_mode"]),
        predecessors=tuple(predecessors),
        rationale=str(raw["rationale"]),
        reviewer=str(raw["reviewer"]),
        registered_at=str(raw["registered_at"]),
        policy_version=str(raw["policy_version"]),
        parameter_provenance=str(raw["parameter_provenance"]),
        no_parameters_fitted_outside_training_window=True,
        no_global_state_declaration=str(raw["no_global_state_declaration"]),
        no_reliance_on_mutable_global_state=True,
        content_hash=str(stored_hash),
    )
