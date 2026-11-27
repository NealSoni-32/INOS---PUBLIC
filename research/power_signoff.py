"""Explicit, auditable reviewer sign-off that lets an UNDERPOWERED Epoch C
candidate proceed to its expensive audit anyway.

CEO directive 2026-08-29 (Decision - Epoch C Over-Filtering Audit): the
Power/MDE screen's UNDERPOWERED outcome is a SOFT WARNING, not a hard stop.
A candidate that screens UNDERPOWERED on every approved symbol may still be
audited - but ONLY with a recorded sign-off that names the reviewer, gives a
reason addressing the *researchability limitation itself* (never "it looks
profitable"), and explicitly acknowledges the candidate is underpowered for
the planned reference horizon.

This is NOT a "force=true" flag. It is a versioned, git-tracked,
hash-guarded YAML file, one per (candidate strategy, campaign), mirroring
research/hypothesis_card.py exactly: a silent post-registration edit fails
the load rather than passing unnoticed. UNAVAILABLE is unaffected - it stays
a hard block; a sign-off cannot conjure a screen input that could not be
computed at all.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

#: Where the Power/MDE gate looks for a candidate's sign-off:
#: ``research/power_signoffs/<strategy>_<campaign_id>.yaml``. One versioned,
#: git-tracked, hash-guarded YAML per (candidate, campaign) - the same
#: minimal-artifact convention as research/hypotheses/.
DEFAULT_POWER_SIGNOFF_DIR: Path = Path(__file__).resolve().parent / "power_signoffs"

#: The closed set of researchability limitations a sign-off may cite. Taken
#: verbatim from the CEO directive's "Examples of acceptable reasoning" - a
#: closed vocabulary forces the reviewer to name a real structural reason;
#: if none of these fit, the sign-off should not be granted.
ALLOWED_LIMITATION_CATEGORIES = frozenset({
    "naturally_low_frequency",
    "event_driven",
    "longer_evidence_required",
    "sparse_predecessor",
})

#: Fields that must be present and non-empty for the sign-off to load.
_REQUIRED_FIELDS: tuple[str, ...] = (
    "strategy_name", "campaign", "reviewer", "signed_at", "reason",
    "limitation_category", "power_screen_policy_version",
    "reference_horizon_months", "observed_mde_r", "required_meaningful_effect_r",
    "acknowledged_underpowered",
)


@dataclass(frozen=True)
class PowerSignoff:
    """A parsed, hash-verified UNDERPOWERED sign-off."""

    strategy_name: str
    campaign: str
    reviewer: str
    signed_at: str
    reason: str
    limitation_category: str
    power_screen_policy_version: str
    reference_horizon_months: int
    observed_mde_r: float
    required_meaningful_effect_r: float
    acknowledged_underpowered: bool
    content_hash: str


def canonical_signoff_hash(card: dict) -> str:
    """SHA-256 over the sign-off's canonical body: every key except
    ``content_hash``, JSON-serialised with sorted keys so the digest is
    order-independent. Byte-for-byte the technique research/hypothesis_card.py
    uses.
    """
    body = {k: v for k, v in card.items() if k != "content_hash"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def load_power_signoff(path: Path | str) -> PowerSignoff:
    """Load, validate, and hash-verify an UNDERPOWERED sign-off YAML file.

    Args:
        path: Path to a ``<strategy>_<campaign>.yaml`` sign-off.

    Returns:
        The parsed, immutable, hash-verified sign-off.

    Raises:
        FileNotFoundError: If the path doesn't exist.
        ValueError: If the file is not a mapping, a required field is
            missing/empty, ``limitation_category`` is not in
            :data:`ALLOWED_LIMITATION_CATEGORIES`, ``acknowledged_underpowered``
            is not explicitly ``True``, a numeric field is not coercible, or
            the stored content hash doesn't match the body (fail-closed on
            any tampering or malformed input).
    """
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Power/MDE sign-off not found: {resolved}")

    try:
        with resolved.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"Power/MDE sign-off {resolved} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Power/MDE sign-off {resolved} is not a mapping.")

    for field in _REQUIRED_FIELDS:
        value = raw.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"Power/MDE sign-off {resolved} is missing required field {field!r}.")

    stored_hash = raw.get("content_hash")
    if not stored_hash or not str(stored_hash).strip():
        raise ValueError(f"Power/MDE sign-off {resolved} has no content_hash.")
    expected = canonical_signoff_hash(raw)
    if str(stored_hash) != expected:
        raise ValueError(
            f"Power/MDE sign-off {resolved} content hash mismatch: the body was edited after "
            f"registration (stored {stored_hash!r}, recomputed {expected!r})."
        )

    category = str(raw["limitation_category"])
    if category not in ALLOWED_LIMITATION_CATEGORIES:
        raise ValueError(
            f"Power/MDE sign-off {resolved}: limitation_category {category!r} is not one of "
            f"{sorted(ALLOWED_LIMITATION_CATEGORIES)}. The reason must address the researchability "
            "limitation itself, not the strategy's apparent profitability."
        )

    if raw["acknowledged_underpowered"] is not True:
        raise ValueError(
            f"Power/MDE sign-off {resolved}: acknowledged_underpowered must be the literal boolean "
            f"true - an explicit acknowledgment that the candidate is underpowered for the planned "
            f"reference horizon (got {raw['acknowledged_underpowered']!r})."
        )

    try:
        reference_horizon_months = int(raw["reference_horizon_months"])
        observed_mde_r = float(raw["observed_mde_r"])
        required_meaningful_effect_r = float(raw["required_meaningful_effect_r"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Power/MDE sign-off {resolved} has a non-numeric numeric field: {exc}") from exc
    if reference_horizon_months <= 0:
        raise ValueError(
            f"Power/MDE sign-off {resolved}: reference_horizon_months must be positive, "
            f"got {reference_horizon_months}."
        )

    return PowerSignoff(
        strategy_name=str(raw["strategy_name"]),
        campaign=str(raw["campaign"]),
        reviewer=str(raw["reviewer"]),
        signed_at=str(raw["signed_at"]),
        reason=str(raw["reason"]),
        limitation_category=category,
        power_screen_policy_version=str(raw["power_screen_policy_version"]),
        reference_horizon_months=reference_horizon_months,
        observed_mde_r=observed_mde_r,
        required_meaningful_effect_r=required_meaningful_effect_r,
        acknowledged_underpowered=True,
        content_hash=str(stored_hash),
    )
