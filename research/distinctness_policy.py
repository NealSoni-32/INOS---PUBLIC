"""Epoch C Strategy Distinctness Gate policy loading: the gate's decision
rules are a research decision, versioned and documented, never a bare
literal in Python or a per-invocation override. Mirrors
research/power_screen_policy.py's exact pattern.

See Brain/06 Decisions/Decision - Epoch C Strategy Distinctness.md for the
CEO-approved policy this loads.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_DISTINCTNESS_POLICY_DIR: Path = Path(__file__).resolve().parent / "distinctness_policies"

_SEMVER_RE = re.compile(r"^distinctness_policy_v(\d+)\.yaml$")

#: The full closed set of predecessor-comparison verdicts a hypothesis card
#: may carry. accepted_card_verdicts must be a non-empty subset of this.
ALLOWED_CARD_VERDICTS = frozenset({
    "DISTINCT", "PARTIALLY_DISTINCT", "TOO_SIMILAR", "CANNOT_DETERMINE",
})


@dataclass(frozen=True)
class DistinctnessPolicy:
    """A versioned, written distinctness-gate policy.

    Attributes:
        policy_name: Human-readable name.
        policy_version: Semver string.
        policy_rationale: Why these values, in prose.
        decisive_dimensions: The qualitative dimensions the reviewer's card
            verdict is built from - recorded for provenance; the gate treats
            the card's own overall verdict as authoritative.
        accepted_card_verdicts: The card verdicts that are allowed to
            proceed (the rest block). CEO-approved: DISTINCT and
            PARTIALLY_DISTINCT only.
        require_predecessor_comparison: If True, a card with an empty
            predecessor list fails closed - a retune cannot escape the gate
            by naming no predecessor.
        overlap_permutations: Permutation count for the signal-overlap null.
        overlap_alarm_p_value: If an observed overlap's permutation p-value
            is <= this, the empirical diagnostic CONTRADICTS the card's
            distinct claim and the candidate is blocked (downgraded to
            TOO_SIMILAR). A single significance level, not a raw overlap
            percentage - the null itself is pair-specific.
        overlap_date_tolerance_days: Entry dates within +/- this many
            calendar days count as coincident.
        min_predecessor_trades: Fewer training-window trades than this from a
            named predecessor => CANNOT_DETERMINE for that pair => block.
        min_candidate_trades: Fewer training-window trades than this from the
            candidate itself => CANNOT_DETERMINE => block.
        random_seed: Base seed for the (deterministic) permutation null.
    """

    policy_name: str
    policy_version: str
    policy_rationale: str
    decisive_dimensions: tuple[str, ...]
    accepted_card_verdicts: tuple[str, ...]
    require_predecessor_comparison: bool
    overlap_permutations: int
    overlap_alarm_p_value: float
    overlap_date_tolerance_days: int
    min_predecessor_trades: int
    min_candidate_trades: int
    random_seed: int

    def __post_init__(self) -> None:
        v = self.policy_version
        if not self.decisive_dimensions:
            raise ValueError(f"{v}: decisive_dimensions must be non-empty.")
        if not self.accepted_card_verdicts:
            raise ValueError(f"{v}: accepted_card_verdicts must be non-empty.")
        unknown = set(self.accepted_card_verdicts) - ALLOWED_CARD_VERDICTS
        if unknown:
            raise ValueError(
                f"{v}: accepted_card_verdicts has unknown value(s) {sorted(unknown)} - "
                f"must be a subset of {sorted(ALLOWED_CARD_VERDICTS)}."
            )
        if not (0.0 < self.overlap_alarm_p_value < 1.0):
            raise ValueError(
                f"{v}: overlap_alarm_p_value must be in (0, 1), got {self.overlap_alarm_p_value}."
            )
        if self.overlap_permutations < 100:
            raise ValueError(
                f"{v}: overlap_permutations must be >= 100 for a usable p-value, "
                f"got {self.overlap_permutations}."
            )
        if self.overlap_date_tolerance_days < 0:
            raise ValueError(
                f"{v}: overlap_date_tolerance_days must be >= 0, got {self.overlap_date_tolerance_days}."
            )
        if self.min_predecessor_trades < 1:
            raise ValueError(
                f"{v}: min_predecessor_trades must be >= 1, got {self.min_predecessor_trades}."
            )
        if self.min_candidate_trades < 1:
            raise ValueError(
                f"{v}: min_candidate_trades must be >= 1, got {self.min_candidate_trades}."
            )
        if self.random_seed < 0:
            raise ValueError(f"{v}: random_seed must be >= 0, got {self.random_seed}.")


def load_distinctness_policy(path: Path | str) -> DistinctnessPolicy:
    """Load and parse a distinctness-gate policy YAML file.

    Args:
        path: Path to a distinctness_policy_vN.yaml file.

    Returns:
        The parsed, immutable, validated DistinctnessPolicy.

    Raises:
        FileNotFoundError: If the path doesn't exist.
        ValueError: If the policy's values fail validation.
    """
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Distinctness policy file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    return DistinctnessPolicy(
        policy_name=raw["policy_name"],
        policy_version=raw["policy_version"],
        policy_rationale=raw["policy_rationale"],
        decisive_dimensions=tuple(raw["decisive_dimensions"]),
        accepted_card_verdicts=tuple(raw["accepted_card_verdicts"]),
        require_predecessor_comparison=bool(raw["require_predecessor_comparison"]),
        overlap_permutations=int(raw["overlap_permutations"]),
        overlap_alarm_p_value=float(raw["overlap_alarm_p_value"]),
        overlap_date_tolerance_days=int(raw["overlap_date_tolerance_days"]),
        min_predecessor_trades=int(raw["min_predecessor_trades"]),
        min_candidate_trades=int(raw["min_candidate_trades"]),
        random_seed=int(raw["random_seed"]),
    )


def latest_distinctness_policy_path(
    policy_dir: Path | str = DEFAULT_DISTINCTNESS_POLICY_DIR,
) -> Path:
    """Find the highest-semver distinctness_policy_vN.yaml in a directory.

    Args:
        policy_dir: Directory to search.

    Returns:
        The path with the highest N.

    Raises:
        FileNotFoundError: If no matching policy file exists.
    """
    candidates = []
    for path in Path(policy_dir).glob("distinctness_policy_v*.yaml"):
        match = _SEMVER_RE.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No distinctness_policy_v*.yaml found in {policy_dir}")
    return max(candidates, key=lambda pair: pair[0])[1]
