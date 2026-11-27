"""Policy loading: every threshold is a research assumption, versioned and
documented, never a bare literal in Python. See policies/default_policy_v1.yaml.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from research.audit.models import Policy, RuleDefinition, RuleStatus, RuleStatusRequirement, VerdictComposition

DEFAULT_POLICY_DIR: Path = Path(__file__).resolve().parent / "policies"

_SEMVER_RE = re.compile(r"^default_policy_v(\d+)\.yaml$")


def load_policy(path: Path | str) -> Policy:
    """Load and parse a policy YAML file into a Policy object.

    Args:
        path: Path to a policy YAML file.

    Returns:
        The parsed, immutable Policy.

    Raises:
        FileNotFoundError: If the path doesn't exist.
    """
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Policy file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    rules = {
        name: RuleDefinition(
            evidence_path=body["evidence_path"],
            direction=body["direction"],
            fail_boundary=float(body["fail_boundary"]),
            satisfied_boundary=float(body["satisfied_boundary"]),
            rationale=body["rationale"],
            source=body["source"],
            known_limitations=body["known_limitations"],
        )
        for name, body in raw.get("rules", {}).items()
    }

    composition_raw = raw["verdict_composition"]
    verdict_composition = VerdictComposition(
        keep_all_of=list(composition_raw.get("keep_all_of", [])),
        remove_any_of=[
            [RuleStatusRequirement(rule=req["rule"], status=RuleStatus(req["status"])) for req in group]
            for group in composition_raw.get("remove_any_of", [])
        ],
    )

    return Policy(
        policy_name=raw["policy_name"],
        policy_version=raw["policy_version"],
        policy_rationale=raw["policy_rationale"],
        rules=rules,
        verdict_composition=verdict_composition,
    )


def latest_policy_path(policy_dir: Path | str = DEFAULT_POLICY_DIR) -> Path:
    """Find the highest-semver default_policy_vN.yaml in a directory.

    Args:
        policy_dir: Directory to search.

    Returns:
        The path with the highest N.

    Raises:
        FileNotFoundError: If no matching policy file exists.
    """
    candidates = []
    for path in Path(policy_dir).glob("default_policy_v*.yaml"):
        match = _SEMVER_RE.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No default_policy_v*.yaml found in {policy_dir}")
    return max(candidates, key=lambda pair: pair[0])[1]
