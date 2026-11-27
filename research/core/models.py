"""Core data types for the Gate 0+ research framework.

Three distinct, never-conflated concepts: CheckStatus (did this one check
pass/fail/not-apply), Severity (how bad a failure is), GateStatus (the
overall verdict for a run). See the architectural spec for the full
rationale: docs/superpowers/specs/2026-07-21-gate0-research-framework-design.md
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd


class CheckStatus(str, Enum):
    """Outcome of one check run."""

    PASS = "PASS"
    FAIL = "FAIL"
    #: Check ran but doesn't apply to this data (e.g. futures rollover on an index).
    SKIPPED = "SKIPPED"


class Severity(str, Enum):
    """How serious a FAIL is. Meaningful mainly when status=FAIL."""

    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class GateStatus(str, Enum):
    """Overall verdict for a gate run, computed from all CheckResults."""

    PASS = "PASS"
    PASS_WITH_WARNINGS = "PASS_WITH_WARNINGS"
    FAIL = "FAIL"


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one check, for one (symbol, timeframe) if scope="single".

    Attributes:
        id: Stable ID, e.g. "DATA_003". Immutable once released — referenced
            by future phases, CI, and historical artifacts.
        name: Human-readable name, e.g. "Missing Candles".
        category: Grouping label, e.g. "data_quality".
        severity: How bad a FAIL is. Meaningful mainly when status=FAIL.
        status: PASS, FAIL, or SKIPPED.
        summary: One sentence, generated FROM evidence — never a static string.
        details: Fuller explanation; defaults to summary if not given.
        evidence: Structured, actionable data backing the summary.
        recommendation: What to do about it (or "No action needed.").
        execution_time: Seconds. Always 0.0 as returned by a check's run()
            function — the runner measures wall time around the call and
            stamps the real value via dataclasses.replace, so checks never
            need to self-time.
        metadata: Free-form extras — always includes symbol/timeframe.
    """

    id: str
    name: str
    category: str
    severity: Severity
    status: CheckStatus
    summary: str
    details: str
    evidence: dict[str, Any]
    recommendation: str
    execution_time: float
    metadata: dict[str, Any]

    @classmethod
    def make(
        cls,
        check_id: str,
        name: str,
        category: str,
        status: CheckStatus,
        severity: Severity,
        summary: str,
        evidence: dict[str, Any],
        recommendation: str,
        symbol: str = "",
        timeframe: str = "",
        details: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> "CheckResult":
        """Build a CheckResult with the common boilerplate filled in.

        Every check module should build its result through this factory
        rather than constructing CheckResult directly, so symbol/timeframe
        metadata and the execution_time convention stay consistent.
        """
        metadata = {"symbol": symbol, "timeframe": timeframe, **(extra_metadata or {})}
        return cls(
            id=check_id,
            name=name,
            category=category,
            severity=severity,
            status=status,
            summary=summary,
            details=details if details is not None else summary,
            evidence=evidence,
            recommendation=recommendation,
            execution_time=0.0,
            metadata=metadata,
        )


@dataclass(frozen=True)
class CheckContext:
    """Everything a scope="single" check needs. Read-only, deep-copied per check."""

    symbol: str
    timeframe: str
    dataframe: pd.DataFrame
    config: dict[str, Any]
    metadata: dict[str, Any]
    artifact: "PartialArtifact | None"


@dataclass(frozen=True)
class CrossCheckContext:
    """Everything a scope="cross" check needs — every loaded dataset at once."""

    datasets: dict[tuple[str, str], pd.DataFrame]
    config: dict[str, Any]
    metadata: dict[str, Any]
    artifact: "PartialArtifact | None"


@dataclass(frozen=True)
class PerformanceMetrics:
    """Timing, for the artifact. Report/total runtime are filled in after checks finish."""

    dataset_load_time: float
    per_check_time: dict[str, float]
    report_generation_time: float
    total_runtime: float


@dataclass(frozen=True)
class PartialArtifact:
    """Everything known about a run before checks finish executing."""

    run_id: str
    execution_timestamp: str
    git_commit: str
    python_version: str
    package_versions: dict[str, str]
    resolved_config: dict[str, Any]
    config_hash: str
    dataset_hashes: dict[str, str]
    random_seed: int
    data_source: str
    research_version: str
    gate_version: str
    framework_version: str


@dataclass(frozen=True)
class ArtifactMetadata:
    """PartialArtifact's fields plus performance, known only once checks/report finish.

    Deliberately NOT a subclass of PartialArtifact: inheriting would force
    `performance` to have a default value (dataclass field-ordering rules),
    which would make a required field falsely appear optional. Small
    duplication instead — see finalize_artifact(), the one place that maps
    a PartialArtifact into this.

    resolved_config exists because config.yaml is mutable and unversioned —
    only reports are immutable. Without the actual values embedded, an old
    artifact.json becomes unverifiable the moment config.yaml is next
    edited; config_hash alone detects drift but can't recover old values.
    """

    run_id: str
    execution_timestamp: str
    git_commit: str
    python_version: str
    package_versions: dict[str, str]
    resolved_config: dict[str, Any]
    config_hash: str
    dataset_hashes: dict[str, str]
    random_seed: int
    data_source: str
    research_version: str
    gate_version: str
    framework_version: str
    performance: PerformanceMetrics


def finalize_artifact(partial: PartialArtifact, performance: PerformanceMetrics) -> ArtifactMetadata:
    """Combine a PartialArtifact with its now-known PerformanceMetrics."""
    return ArtifactMetadata(
        run_id=partial.run_id,
        execution_timestamp=partial.execution_timestamp,
        git_commit=partial.git_commit,
        python_version=partial.python_version,
        package_versions=partial.package_versions,
        resolved_config=partial.resolved_config,
        config_hash=partial.config_hash,
        dataset_hashes=partial.dataset_hashes,
        random_seed=partial.random_seed,
        data_source=partial.data_source,
        research_version=partial.research_version,
        gate_version=partial.gate_version,
        framework_version=partial.framework_version,
        performance=performance,
    )


@dataclass(frozen=True)
class GateResult:
    """The full outcome of one run_gate() call."""

    gate_id: str
    status: GateStatus
    check_results: list[CheckResult]
    artifact: ArtifactMetadata
