"""Explicit, auditable reviewer authorization that lets a candidate proceed
past a FAIL / ERROR / UNCOVERED look-ahead probe result.

CEO directive 2026-08-30 ("INOS validator hardening", 3D): the bare
``run_lookahead_probe=False`` boolean is removed. The only way past the
strategy-side look-ahead gate is a versioned, git-tracked, hash-guarded YAML
file, one per (candidate strategy, campaign) — byte-for-byte the
research/power_signoff.py / research/hypothesis_card.py pattern. A silent
post-registration edit fails the load rather than passing unnoticed.

This authorises a KNOWN, NAMED look-ahead risk for ONE candidate in ONE
campaign; it is not a global switch and cannot be reused across campaigns or
survive a strategy code change (the reviewer records the strategy code
identity and the probe policy version, and the gate rejects a mismatch).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

#: ``research/lookahead_signoffs/<strategy>_<campaign>.yaml``.
DEFAULT_LOOKAHEAD_SIGNOFF_DIR: Path = Path(__file__).resolve().parent / "lookahead_signoffs"

#: The closed set of probe outcomes an authorization may cover. A sign-off
#: must name which non-PASS outcome it is accepting.
#:
#: FAIL is deliberately EXCLUDED (CEO directive 2026-08-31, "INOS YELLOW->GREEN
#: closure", Opus review): FAIL means the probe actually DETECTED the decision
#: at t changing under a future-only perturbation - a positive, reproducible
#: finding, not an ambiguous or infrastructural one. Overriding a detected
#: leak requires evidence that the specific finding is a false positive (a
#: methodology dispute to bring to the CEO/Opus), never a generic sign-off.
#: ERROR (the probe itself couldn't run - e.g. an architecture the probe
#: doesn't model) and UNCOVERED (not enough training history to probe at all)
#: are both "we couldn't establish causality", which a reviewer with
#: independent evidence of causality may reasonably attest to; FAIL is "we
#: established the opposite."
ALLOWED_ACCEPTED_OUTCOMES = frozenset({"ERROR", "UNCOVERED"})

_REQUIRED_FIELDS: tuple[str, ...] = (
    "strategy_name", "campaign", "reviewer", "signed_at", "reason",
    "accepted_outcome", "strategy_code_identity", "probe_policy_version",
    "acknowledged_lookahead_risk",
)


@dataclass(frozen=True)
class LookaheadSignoff:
    """A parsed, hash-verified look-ahead probe authorization."""

    strategy_name: str
    campaign: str
    reviewer: str
    signed_at: str
    reason: str
    accepted_outcome: str
    strategy_code_identity: str
    probe_policy_version: str
    acknowledged_lookahead_risk: bool
    content_hash: str


def canonical_signoff_hash(card: dict) -> str:
    """SHA-256 over the sign-off's canonical body: every key except
    ``content_hash``, JSON-serialised with sorted keys. Byte-for-byte the
    research/power_signoff.py technique."""
    body = {k: v for k, v in card.items() if k != "content_hash"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def load_lookahead_signoff(path: Path | str) -> LookaheadSignoff:
    """Load, validate, and hash-verify a look-ahead probe authorization YAML.

    Raises:
        FileNotFoundError: If the path doesn't exist.
        ValueError: If the file is not a mapping, a required field is
            missing/empty, ``accepted_outcome`` is not in
            :data:`ALLOWED_ACCEPTED_OUTCOMES`, ``acknowledged_lookahead_risk``
            is not the literal ``True``, or the stored content hash doesn't
            match the body (fail-closed on any tampering or malformed input).
    """
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"look-ahead sign-off not found: {resolved}")

    try:
        with resolved.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"look-ahead sign-off {resolved} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"look-ahead sign-off {resolved} is not a mapping.")

    for field in _REQUIRED_FIELDS:
        value = raw.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ValueError(f"look-ahead sign-off {resolved} is missing required field {field!r}.")

    stored_hash = raw.get("content_hash")
    if not stored_hash or not str(stored_hash).strip():
        raise ValueError(f"look-ahead sign-off {resolved} has no content_hash.")
    expected = canonical_signoff_hash(raw)
    if str(stored_hash) != expected:
        raise ValueError(
            f"look-ahead sign-off {resolved} content hash mismatch: the body was edited after "
            f"registration (stored {stored_hash!r}, recomputed {expected!r})."
        )

    accepted = str(raw["accepted_outcome"]).upper()
    if accepted not in ALLOWED_ACCEPTED_OUTCOMES:
        raise ValueError(
            f"look-ahead sign-off {resolved}: accepted_outcome {accepted!r} is not one of "
            f"{sorted(ALLOWED_ACCEPTED_OUTCOMES)}."
        )

    if raw["acknowledged_lookahead_risk"] is not True:
        raise ValueError(
            f"look-ahead sign-off {resolved}: acknowledged_lookahead_risk must be the literal "
            f"boolean true — an explicit acknowledgment that this candidate's decision causality "
            f"was not established by the probe (got {raw['acknowledged_lookahead_risk']!r})."
        )

    return LookaheadSignoff(
        strategy_name=str(raw["strategy_name"]),
        campaign=str(raw["campaign"]),
        reviewer=str(raw["reviewer"]),
        signed_at=str(raw["signed_at"]),
        reason=str(raw["reason"]),
        accepted_outcome=accepted,
        strategy_code_identity=str(raw["strategy_code_identity"]),
        probe_policy_version=str(raw["probe_policy_version"]),
        acknowledged_lookahead_risk=True,
        content_hash=str(stored_hash),
    )


def strategy_code_identity(strategy_name: str) -> str:
    """A stable identity for the strategy's implementation — ``sha256`` of the
    strategy class's source module file. The reviewer records this in the
    sign-off; the gate refuses a sign-off whose recorded identity no longer
    matches (the code changed since it was authorised).

    Returns ``"UNKNOWN:<reason>"`` when the source cannot be located rather
    than raising — the gate treats any non-matching identity, ``UNKNOWN``
    included, as a mismatch and blocks.
    """
    try:
        import inspect

        from strategies.factory import STRATEGY_REGISTRY

        cls = STRATEGY_REGISTRY.get(strategy_name.strip().lower())
        if cls is None:
            return f"UNKNOWN:not-registered:{strategy_name}"
        src = inspect.getsource(inspect.getmodule(cls))
        return "sha256:" + hashlib.sha256(src.encode("utf-8")).hexdigest()
    except Exception as exc:  # noqa: BLE001
        return f"UNKNOWN:{type(exc).__name__}"
