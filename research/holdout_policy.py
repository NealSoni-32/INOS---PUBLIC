"""Frozen Holdout Policy loading: the holdout length is a research
assumption, versioned and documented, never a bare literal in Python or a
CLI flag an operator could change per-invocation. Mirrors
research/audit/policy.py's exact pattern, applied to holdout length instead
of KEEP/REMOVE thresholds.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

DEFAULT_HOLDOUT_POLICY_DIR: Path = Path(__file__).resolve().parent / "holdout_policies"

_SEMVER_RE = re.compile(r"^holdout_policy_v(\d+)\.yaml$")


@dataclass(frozen=True)
class HoldoutPolicy:
    """A versioned, written Frozen Holdout policy.

    Exactly one holdout-boundary mode must be set:

    * **Relative** (``holdout_months``) — the original v1 behavior. The
      reserved window is whatever dataset it's registered against's own
      final N months, recomputed fresh every time
      ``HoldoutRegistry.register_holdout()`` runs. Moves if the underlying
      warehouse moves.
    * **Absolute-date** (``holdout_start_date`` + ``holdout_end_date``) — an
      exact, fixed calendar boundary, independent of whatever the warehouse
      happens to contain at registration time. Use ``is_absolute`` to tell
      which mode a given policy is in; see
      Brain/06 Decisions/Decision - Epoch C Fresh Holdout Policy.md for why
      this exists (a relative policy re-registered against a slightly
      refreshed warehouse can silently produce a "new" holdout that's
      almost entirely the same as an already-consumed one).

    Attributes:
        policy_name: Human-readable name.
        policy_version: Semver string.
        policy_rationale: Why this holdout length/boundary, in prose.
        training_period_description: What the training period is and how
            it's enforced.
        validation_period_description: How walk-forward validation relates
            to the training period (this project's Frozen Holdout is a
            two-way split; walk-forward validation happens inside the
            training period, not as a third reserved window).
        holdout_period_description: What the holdout period is and how it's
            revealed.
        holdout_months: Length of the reserved evaluation window, in
            calendar months (relative mode). ``None`` for an absolute-date
            policy.
        holdout_start_date: ISO ``YYYY-MM-DD`` — the holdout window's fixed
            start (absolute-date mode). ``None`` for a relative policy.
        holdout_end_date: ISO ``YYYY-MM-DD`` — the holdout window's fixed
            end (absolute-date mode). ``None`` for a relative policy.
        max_overlap_with_consumed_holdout: Fraction (0.0-1.0) of a NEW
            candidate holdout's own span that may overlap an
            already-evaluated ("consumed") holdout for the same
            (symbol, timeframe) before ``HoldoutRegistry.register_holdout()``
            refuses to register it. ``None`` means no threshold has been
            approved yet — registration then fails closed on ANY overlap
            with a consumed holdout, rather than silently picking a
            default. Applies to both relative and absolute-date policies.
    """

    policy_name: str
    policy_version: str
    policy_rationale: str
    training_period_description: str
    validation_period_description: str
    holdout_period_description: str
    holdout_months: int | None = None
    holdout_start_date: str | None = None
    holdout_end_date: str | None = None
    max_overlap_with_consumed_holdout: float | None = None

    def __post_init__(self) -> None:
        has_relative = self.holdout_months is not None
        has_absolute = self.holdout_start_date is not None or self.holdout_end_date is not None

        if has_relative and has_absolute:
            raise ValueError(
                f"{self.policy_version}: a HoldoutPolicy must be either relative "
                "(holdout_months) or absolute-date (holdout_start_date + holdout_end_date), "
                "never both."
            )
        if not has_relative and not has_absolute:
            raise ValueError(
                f"{self.policy_version}: a HoldoutPolicy must set either holdout_months "
                "(relative) or holdout_start_date + holdout_end_date (absolute) - neither was set."
            )
        if has_relative and self.holdout_months <= 0:
            raise ValueError(
                f"{self.policy_version}: holdout_months must be a positive integer, got "
                f"{self.holdout_months}."
            )
        if has_absolute:
            if self.holdout_start_date is None or self.holdout_end_date is None:
                raise ValueError(
                    f"{self.policy_version}: an absolute-date HoldoutPolicy needs both "
                    "holdout_start_date and holdout_end_date - only one was set."
                )
            try:
                start = date.fromisoformat(self.holdout_start_date)
                end = date.fromisoformat(self.holdout_end_date)
            except ValueError as exc:
                raise ValueError(
                    f"{self.policy_version}: holdout_start_date/holdout_end_date must be ISO "
                    f"YYYY-MM-DD strings ({exc})."
                ) from exc
            if start >= end:
                raise ValueError(
                    f"{self.policy_version}: holdout_start_date ({self.holdout_start_date}) must "
                    f"be strictly before holdout_end_date ({self.holdout_end_date})."
                )

        if self.max_overlap_with_consumed_holdout is not None:
            if not (0.0 <= self.max_overlap_with_consumed_holdout <= 1.0):
                raise ValueError(
                    f"{self.policy_version}: max_overlap_with_consumed_holdout must be in "
                    f"[0.0, 1.0], got {self.max_overlap_with_consumed_holdout}."
                )

    @property
    def is_absolute(self) -> bool:
        """True for an absolute-date policy, False for a relative one."""
        return self.holdout_start_date is not None


def load_holdout_policy(path: Path | str) -> HoldoutPolicy:
    """Load and parse a holdout policy YAML file.

    Args:
        path: Path to a holdout policy YAML file.

    Returns:
        The parsed, immutable HoldoutPolicy.

    Raises:
        FileNotFoundError: If the path doesn't exist.
        ValueError: If the parsed policy is invalid (see HoldoutPolicy's
            own validation - e.g. both/neither of relative and absolute-date
            set, a malformed or backwards date range, an out-of-range
            overlap fraction).
    """
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Holdout policy file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    return HoldoutPolicy(
        policy_name=raw["policy_name"],
        policy_version=raw["policy_version"],
        policy_rationale=raw["policy_rationale"],
        training_period_description=raw["training_period_description"],
        validation_period_description=raw["validation_period_description"],
        holdout_period_description=raw["holdout_period_description"],
        holdout_months=int(raw["holdout_months"]) if raw.get("holdout_months") is not None else None,
        holdout_start_date=raw.get("holdout_start_date"),
        holdout_end_date=raw.get("holdout_end_date"),
        max_overlap_with_consumed_holdout=(
            float(raw["max_overlap_with_consumed_holdout"])
            if raw.get("max_overlap_with_consumed_holdout") is not None else None
        ),
    )


def latest_holdout_policy_path(policy_dir: Path | str = DEFAULT_HOLDOUT_POLICY_DIR) -> Path:
    """Find the highest-semver holdout_policy_vN.yaml in a directory.

    Args:
        policy_dir: Directory to search.

    Returns:
        The path with the highest N.

    Raises:
        FileNotFoundError: If no matching policy file exists.
    """
    candidates = []
    for path in Path(policy_dir).glob("holdout_policy_v*.yaml"):
        match = _SEMVER_RE.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No holdout_policy_v*.yaml found in {policy_dir}")
    return max(candidates, key=lambda pair: pair[0])[1]
