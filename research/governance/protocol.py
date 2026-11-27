"""Deployment protocol loading: pre-registered drawdown governance criteria,
versioned and documented, never a bare literal in code - the same idiom
research/audit/policy.py already uses for threshold policies, applied to
deployment/shutdown decisions instead of KEEP/REMOVE verdicts.

This protocol must be written and approved before any live deployment.
Future shutdown/restart decisions reference DeploymentProtocol via
evaluate_shutdown() (research/governance/evaluate.py), not ad hoc judgment.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PROTOCOL_DIR: Path = Path(__file__).resolve().parent / "protocols"

_SEMVER_RE = re.compile(r"^deployment_protocol_v(\d+)\.yaml$")


@dataclass(frozen=True)
class ShutdownCondition:
    """One named, checkable condition - used for both shutdown_conditions
    and restart_conditions (a restart condition is just a condition
    evaluated for re-enabling instead of disabling)."""

    name: str
    metric: str
    threshold: float
    direction: str  # "exceeds" | "falls_below"
    rationale: str


@dataclass(frozen=True)
class DeploymentProtocol:
    """A versioned, written deployment governance protocol.

    Attributes:
        protocol_name: Human-readable name.
        protocol_version: Semver string.
        protocol_rationale: Why these thresholds, in prose.
        max_drawdown_pct: Maximum tolerated drawdown before shutdown review.
        max_flat_days: Maximum days with no new equity high before shutdown review.
        daily_loss_limit_pct: Maximum single-day loss before shutdown review.
        shutdown_conditions: Named, checkable conditions that trigger a shutdown decision.
        restart_conditions: Named, checkable conditions that must hold before re-enabling.
        evidence_required_to_disable: What evidence must accompany a disable decision.
        evidence_required_to_reenable: What evidence must accompany a re-enable decision.
    """

    protocol_name: str
    protocol_version: str
    protocol_rationale: str
    max_drawdown_pct: float
    max_flat_days: int
    daily_loss_limit_pct: float
    shutdown_conditions: list[ShutdownCondition]
    restart_conditions: list[ShutdownCondition]
    evidence_required_to_disable: str
    evidence_required_to_reenable: str


def _conditions_from_raw(raw_list: list[dict]) -> list[ShutdownCondition]:
    return [
        ShutdownCondition(
            name=item["name"], metric=item["metric"], threshold=float(item["threshold"]),
            direction=item["direction"], rationale=item["rationale"],
        )
        for item in raw_list
    ]


def load_deployment_protocol(path: Path | str) -> DeploymentProtocol:
    """Load and parse a deployment protocol YAML file.

    Args:
        path: Path to a protocol YAML file.

    Returns:
        The parsed, immutable DeploymentProtocol.

    Raises:
        FileNotFoundError: If the path doesn't exist.
    """
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Deployment protocol file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    return DeploymentProtocol(
        protocol_name=raw["protocol_name"],
        protocol_version=raw["protocol_version"],
        protocol_rationale=raw["protocol_rationale"],
        max_drawdown_pct=float(raw["max_drawdown_pct"]),
        max_flat_days=int(raw["max_flat_days"]),
        daily_loss_limit_pct=float(raw["daily_loss_limit_pct"]),
        shutdown_conditions=_conditions_from_raw(raw.get("shutdown_conditions", [])),
        restart_conditions=_conditions_from_raw(raw.get("restart_conditions", [])),
        evidence_required_to_disable=raw["evidence_required_to_disable"],
        evidence_required_to_reenable=raw["evidence_required_to_reenable"],
    )


def latest_deployment_protocol_path(protocol_dir: Path | str = DEFAULT_PROTOCOL_DIR) -> Path:
    """Find the highest-semver deployment_protocol_vN.yaml in a directory.

    Args:
        protocol_dir: Directory to search.

    Returns:
        The path with the highest N.

    Raises:
        FileNotFoundError: If no matching protocol file exists.
    """
    candidates = []
    for path in Path(protocol_dir).glob("deployment_protocol_v*.yaml"):
        match = _SEMVER_RE.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No deployment_protocol_v*.yaml found in {protocol_dir}")
    return max(candidates, key=lambda pair: pair[0])[1]
