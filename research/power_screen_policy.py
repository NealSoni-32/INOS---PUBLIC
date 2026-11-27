"""Power/MDE Pre-Screen Policy loading: the statistical assumptions behind
the cheap, training-only pre-audit power screen are a research decision,
versioned and documented, never a bare literal in Python or a per-invocation
override. Mirrors research/holdout_policy.py's exact pattern.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_POWER_SCREEN_POLICY_DIR: Path = Path(__file__).resolve().parent / "power_screen_policies"

_SEMVER_RE = re.compile(r"^power_screen_policy_v(\d+)\.yaml$")

#: The only effective-N dependence method this policy may specify - direct
#: CEO instruction not to substitute an autocorrelation/AR(1) or any other
#: dependence model without a separate methodology decision.
ALLOWED_EFFECTIVE_N_METHODS = frozenset({"overlap_clustering"})


@dataclass(frozen=True)
class PowerScreenPolicy:
    """A versioned, written Power/MDE pre-screen policy.

    Attributes:
        policy_name: Human-readable name.
        policy_version: Semver string.
        policy_rationale: Why these values, in prose.
        alpha: Two-sided significance level for the minimum-detectable-effect
            calculation.
        power_target: Target statistical power (1 - beta).
        effective_n_method: Which dependence-discount method governs the
            effective sample size - fixed to "overlap_clustering".
        cost_margin_multiplier: "Minimum meaningful effect" = this many
            times the training-window's own realized cost breakeven
            (in R-multiple terms). POWERED requires the MDE to clear this;
            UNDERPOWERED begins at underpowered_multiplier (derived, not
            stored - see the property below).
        reference_horizon_months: The PLANNING horizon the MDE calculation
            projects training-window frequency forward to. Does not set, and
            must never be read as, the actual future Epoch C holdout length
            (see Decision - Epoch C Fresh Holdout Policy) or authorize reuse
            of Epoch B's spent holdout.
    """

    policy_name: str
    policy_version: str
    policy_rationale: str
    alpha: float
    power_target: float
    effective_n_method: str
    cost_margin_multiplier: float
    reference_horizon_months: int

    def __post_init__(self) -> None:
        if self.effective_n_method not in ALLOWED_EFFECTIVE_N_METHODS:
            raise ValueError(
                f"{self.policy_version}: effective_n_method must be one of "
                f"{sorted(ALLOWED_EFFECTIVE_N_METHODS)} (got {self.effective_n_method!r}) - "
                "substituting a different dependence model is a separate methodology decision."
            )
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"{self.policy_version}: alpha must be in (0, 1), got {self.alpha}.")
        if not (0.0 < self.power_target < 1.0):
            raise ValueError(
                f"{self.policy_version}: power_target must be in (0, 1), got {self.power_target}."
            )
        if self.cost_margin_multiplier <= 0:
            raise ValueError(
                f"{self.policy_version}: cost_margin_multiplier must be positive, "
                f"got {self.cost_margin_multiplier}."
            )
        if self.reference_horizon_months <= 0:
            raise ValueError(
                f"{self.policy_version}: reference_horizon_months must be positive, "
                f"got {self.reference_horizon_months}."
            )

    @property
    def underpowered_multiplier(self) -> float:
        """UNDERPOWERED begins at 2x cost_margin_multiplier - derived
        mechanically from the single approved margin, not a second free
        parameter (CEO's explicit "smallest set of choices" instruction)."""
        return 2 * self.cost_margin_multiplier


def load_power_screen_policy(path: Path | str) -> PowerScreenPolicy:
    """Load and parse a Power/MDE pre-screen policy YAML file.

    Args:
        path: Path to a power_screen_policy_vN.yaml file.

    Returns:
        The parsed, immutable, validated PowerScreenPolicy.

    Raises:
        FileNotFoundError: If the path doesn't exist.
        ValueError: If the policy's values fail validation.
    """
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Power screen policy file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    return PowerScreenPolicy(
        policy_name=raw["policy_name"],
        policy_version=raw["policy_version"],
        policy_rationale=raw["policy_rationale"],
        alpha=float(raw["alpha"]),
        power_target=float(raw["power_target"]),
        effective_n_method=raw["effective_n_method"],
        cost_margin_multiplier=float(raw["cost_margin_multiplier"]),
        reference_horizon_months=int(raw["reference_horizon_months"]),
    )


def latest_power_screen_policy_path(policy_dir: Path | str = DEFAULT_POWER_SCREEN_POLICY_DIR) -> Path:
    """Find the highest-semver power_screen_policy_vN.yaml in a directory.

    Args:
        policy_dir: Directory to search.

    Returns:
        The path with the highest N.

    Raises:
        FileNotFoundError: If no matching policy file exists.
    """
    candidates = []
    for path in Path(policy_dir).glob("power_screen_policy_v*.yaml"):
        match = _SEMVER_RE.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No power_screen_policy_v*.yaml found in {policy_dir}")
    return max(candidates, key=lambda pair: pair[0])[1]
