"""Gate execution: dataset loading, check dispatch, fail-closed error
handling, and GateStatus computation. Nothing here is Gate-0-specific —
run_gate(gate_id, ...) is the generic entry point every future gate reuses.
"""
from __future__ import annotations

import dataclasses
import importlib.metadata
import logging
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research._version import FRAMEWORK_VERSION, GATE_VERSIONS, RESEARCH_VERSION
from research.core.config import config_hash
from research.core.dataset import fingerprint, load_dataset, normalize
from research.core.models import (
    CheckContext,
    CheckResult,
    CheckStatus,
    CrossCheckContext,
    GateResult,
    GateStatus,
    PartialArtifact,
    PerformanceMetrics,
    Severity,
    finalize_artifact,
)
from research.core.registry import RegisteredCheck, discover_checks

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: Severities that always block the gate, regardless of --strict.
_ALWAYS_BLOCKING = frozenset({Severity.ERROR, Severity.CRITICAL})


def compute_gate_status(results: list[CheckResult], strict: bool = False) -> GateStatus:
    """Roll individual CheckResults up into one GateStatus.

    Args:
        results: Every check's result for this run.
        strict: If True, WARN-severity failures also fail the gate.

    Returns:
        FAIL if any blocking failure exists; PASS_WITH_WARNINGS if failures
        exist but none are blocking; PASS otherwise.
    """
    blocking_severities = _ALWAYS_BLOCKING | ({Severity.WARN} if strict else set())
    failures = [r for r in results if r.status == CheckStatus.FAIL]
    blocking = [r for r in failures if r.severity in blocking_severities]

    if blocking:
        return GateStatus.FAIL
    if failures:
        return GateStatus.PASS_WITH_WARNINGS
    return GateStatus.PASS


def run_gate(gate_id: str, symbols: list[str], timeframes: list[str], config: dict[str, Any]) -> GateResult:
    """Load data, run every enabled check, and compute the gate verdict.

    Args:
        gate_id: e.g. "gate0". Used for the artifact's gate_version lookup
            and (by the reporter, not here) the output directory.
        symbols: Instruments to load.
        timeframes: Timeframes to load per symbol.
        config: Parsed config (research.core.config.load_config()'s output).

    Returns:
        The full GateResult: every CheckResult plus the run's artifact.
    """
    load_start = time.perf_counter()
    datasets: dict[tuple[str, str], Any] = {}
    dataset_hashes: dict[str, str] = {}
    for symbol in symbols:
        for timeframe in timeframes:
            days = config["history_days"][timeframe]
            normalized = normalize(load_dataset(symbol, timeframe, days))
            datasets[(symbol, timeframe)] = normalized
            dataset_hashes[f"{symbol}:{timeframe}"] = fingerprint(normalized)
    load_time = time.perf_counter() - load_start

    all_checks = discover_checks()
    enabled_ids = set(config.get("enabled_checks", list(all_checks.keys())))
    active_checks = {cid: c for cid, c in all_checks.items() if cid in enabled_ids}

    partial_artifact = _build_partial_artifact(gate_id, config, dataset_hashes)

    results: list[CheckResult] = []
    per_check_time: dict[str, float] = {}
    for check in sorted(active_checks.values(), key=lambda c: c.id):
        if check.scope == "single":
            for (symbol, timeframe), df in datasets.items():
                context = CheckContext(
                    symbol=symbol,
                    timeframe=timeframe,
                    dataframe=df.copy(deep=True),
                    config=config,
                    metadata={},
                    artifact=partial_artifact,
                )
                result = _execute_check(check, context)
                per_check_time[f"{check.id}:{symbol}:{timeframe}"] = result.execution_time
                results.append(result)
        else:  # scope == "cross"
            context = CrossCheckContext(
                datasets={key: df.copy(deep=True) for key, df in datasets.items()},
                config=config,
                metadata={},
                artifact=partial_artifact,
            )
            result = _execute_check(check, context)
            per_check_time[check.id] = result.execution_time
            results.append(result)

    gate_status = compute_gate_status(results, strict=bool(config.get("strict", False)))

    performance = PerformanceMetrics(
        dataset_load_time=load_time,
        per_check_time=per_check_time,
        report_generation_time=0.0,  # filled in by reporter.write_report
        total_runtime=load_time + sum(per_check_time.values()),
    )
    artifact = finalize_artifact(partial_artifact, performance)

    return GateResult(gate_id=gate_id, status=gate_status, check_results=results, artifact=artifact)


def _execute_check(check: RegisteredCheck, context: CheckContext | CrossCheckContext) -> CheckResult:
    """Run one check, timing it and converting any exception to a FAIL/CRITICAL result.

    This is the framework's fail-closed guarantee: a broken check (interface
    drift, an unhandled edge case, a genuine bug) never crashes the whole
    run and never silently vanishes from the report.
    """
    start = time.perf_counter()
    try:
        result = check.fn(context)
        if not isinstance(result, CheckResult):
            raise TypeError(
                f"{check.id}'s run() returned {result!r} ({type(result).__name__}), not a CheckResult."
            )
        elapsed = time.perf_counter() - start
        return dataclasses.replace(result, execution_time=elapsed)
    except Exception as exc:  # noqa: BLE001 - intentional: fail closed on ANY check error,
        # including a malformed return value (not just an exception raised inside run()) —
        # the isinstance check above turns "wrong shape" into the same code path as "raised".
        elapsed = time.perf_counter() - start
        symbol = getattr(context, "symbol", "")
        timeframe = getattr(context, "timeframe", "")
        logger.error("Check %s raised %s: %s", check.id, type(exc).__name__, exc)
        failed = CheckResult.make(
            check_id=check.id,
            name=check.name,
            category=check.category,
            status=CheckStatus.FAIL,
            severity=Severity.CRITICAL,
            summary=f"{check.id} raised {type(exc).__name__}: {exc}",
            evidence={
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "traceback": traceback.format_exc(),
            },
            recommendation=(
                "Fix the check implementation or the code path it exercises. "
                "This failure was not suppressed or downgraded."
            ),
            symbol=symbol,
            timeframe=timeframe,
        )
        return dataclasses.replace(failed, execution_time=elapsed)


def _build_partial_artifact(gate_id: str, config: dict[str, Any], dataset_hashes: dict[str, str]) -> PartialArtifact:
    now = datetime.now(timezone.utc)
    return PartialArtifact(
        run_id=now.strftime("%Y-%m-%d_%H%M"),
        execution_timestamp=now.isoformat(),
        git_commit=_git_commit(),
        python_version=sys.version.split()[0],
        package_versions=_package_versions(),
        resolved_config=config,
        config_hash=config_hash(config),
        dataset_hashes=dataset_hashes,
        random_seed=int(config.get("random_seed", 42)),
        data_source=(
            "data.dhan_fetcher.DhanFetcher (cache -> Dhan -> Yahoo fallback chain; "
            "per-tier source not individually tracked by Gate 0)"
        ),
        research_version=RESEARCH_VERSION,
        gate_version=GATE_VERSIONS.get(gate_id, "unversioned"),
        framework_version=FRAMEWORK_VERSION,
    )


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001 - provenance is best-effort, never fatal
        return "unknown"


def _package_versions() -> dict[str, str]:
    """Versions of every package declared in requirements.txt, via importlib.metadata."""
    requirements_path = _REPO_ROOT / "requirements.txt"
    versions: dict[str, str] = {}
    if not requirements_path.exists():
        return versions
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name = re.split(r"[<>=!~\[]", line, maxsplit=1)[0].strip()
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions
