"""Report generation: every run creates a new, immutable, timestamped
directory — never overwrites a previous run. research must be reproducible.
"""
from __future__ import annotations

import dataclasses
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research.core.models import GateResult

DEFAULT_REPORTS_BASE_DIR = Path(__file__).resolve().parents[1] / "reports"


def write_report(gate_result: GateResult, base_dir: Path | str = DEFAULT_REPORTS_BASE_DIR) -> dict[str, Path]:
    """Write report.md, report.json, report.html, artifact.json, and update latest.json.

    Args:
        gate_result: The full outcome of a run_gate() call.
        base_dir: Reports root. Files land under ``base_dir/<gate_id>/<run_id>/``.

    Returns:
        Paths written, keyed by "md", "json", "html", "artifact", "latest".
    """
    start = time.perf_counter()
    gate_dir = Path(base_dir) / gate_result.gate_id
    run_dir = _disambiguated_run_dir(gate_dir, gate_result.artifact.run_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    # Stamp the (possibly disambiguated) run_id back into the artifact so the
    # persisted files always agree with the directory they live in.
    final_run_id = run_dir.name
    if final_run_id != gate_result.artifact.run_id:
        updated_artifact = dataclasses.replace(gate_result.artifact, run_id=final_run_id)
        gate_result = dataclasses.replace(gate_result, artifact=updated_artifact)

    md_content = _render_markdown(gate_result)
    html_content = _render_html(gate_result)
    report_generation_time = time.perf_counter() - start

    final_performance = dataclasses.replace(
        gate_result.artifact.performance,
        report_generation_time=report_generation_time,
        total_runtime=(
            gate_result.artifact.performance.dataset_load_time
            + sum(gate_result.artifact.performance.per_check_time.values())
            + report_generation_time
        ),
    )
    final_artifact = dataclasses.replace(gate_result.artifact, performance=final_performance)
    gate_result = dataclasses.replace(gate_result, artifact=final_artifact)

    paths = {
        "md": run_dir / "report.md",
        "json": run_dir / "report.json",
        "html": run_dir / "report.html",
        "artifact": run_dir / "artifact.json",
        "latest": gate_dir / "latest.json",
    }

    paths["md"].write_text(md_content, encoding="utf-8")
    paths["html"].write_text(html_content, encoding="utf-8")
    paths["json"].write_text(
        json.dumps(_gate_result_to_dict(gate_result), indent=2, default=_json_default), encoding="utf-8"
    )
    paths["artifact"].write_text(
        json.dumps(dataclasses.asdict(gate_result.artifact), indent=2, default=_json_default), encoding="utf-8"
    )
    paths["latest"].write_text(
        json.dumps(
            {
                "run_dir": final_run_id,
                "gate_status": gate_result.status.value,
                "dataset_hashes": gate_result.artifact.dataset_hashes,
                # Which window Gate 0 actually validated. Consumers audit over
                # their own window (research.audit.engine.audit_window), which
                # can be far wider than this one - require_gate0's
                # expected_history_days check needs this recorded to catch that.
                "history_days": gate_result.artifact.resolved_config.get("history_days", {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return paths


def _disambiguated_run_dir(gate_dir: Path, base_run_id: str) -> Path:
    """The spec's run_id is minute-precision; append a numeric suffix on collision
    so back-to-back runs (or tests) never overwrite an existing directory."""
    candidate = gate_dir / base_run_id
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = gate_dir / f"{base_run_id}_{suffix}"
    return candidate


def _gate_result_to_dict(gate_result: GateResult) -> dict[str, Any]:
    return {
        "gate_id": gate_result.gate_id,
        "status": gate_result.status.value,
        "check_results": [
            {**dataclasses.asdict(r), "status": r.status.value, "severity": r.severity.value}
            for r in gate_result.check_results
        ],
        "artifact": dataclasses.asdict(gate_result.artifact),
    }


def _json_default(obj: Any) -> Any:
    """Handle the numpy/pandas/enum types that plain json.dumps chokes on."""
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "value"):  # Enum
        return obj.value
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable: {obj!r}")


def _render_markdown(gate_result: GateResult) -> str:
    lines = [
        f"# Gate {gate_result.gate_id} — {gate_result.status.value}",
        "",
        f"Run: `{gate_result.artifact.run_id}` | Commit: `{gate_result.artifact.git_commit[:12]}` "
        f"| {gate_result.artifact.execution_timestamp}",
        "",
        "| ID | Name | Symbol | Timeframe | Status | Severity | Summary |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in gate_result.check_results:
        lines.append(
            f"| {r.id} | {r.name} | {r.metadata.get('symbol', '')} | {r.metadata.get('timeframe', '')} "
            f"| {r.status.value} | {r.severity.value} | {r.summary} |"
        )

    failures = [r for r in gate_result.check_results if r.status == "FAIL"]
    if failures:
        lines += ["", "## Failures", ""]
        for r in failures:
            lines += [
                f"### {r.id} — {r.name} ({r.metadata.get('symbol', '')} {r.metadata.get('timeframe', '')})",
                f"**{r.severity.value}**: {r.details}",
                "",
                f"Evidence: `{r.evidence}`",
                "",
                f"Recommendation: {r.recommendation}",
                "",
            ]
    return "\n".join(lines)


def _render_html(gate_result: GateResult) -> str:
    rows = "\n".join(
        f"<tr><td>{r.id}</td><td>{r.name}</td><td>{r.metadata.get('symbol', '')}</td>"
        f"<td>{r.metadata.get('timeframe', '')}</td><td>{r.status.value}</td>"
        f"<td>{r.severity.value}</td><td>{r.summary}</td></tr>"
        for r in gate_result.check_results
    )
    return (
        f"<html><head><title>Gate {gate_result.gate_id} — {gate_result.status.value}</title>"
        "<style>table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ccc;padding:4px 8px;text-align:left}</style></head>"
        f"<body><h1>Gate {gate_result.gate_id} — {gate_result.status.value}</h1>"
        f"<p>Run {gate_result.artifact.run_id} | {gate_result.artifact.execution_timestamp}</p>"
        "<table><tr><th>ID</th><th>Name</th><th>Symbol</th><th>Timeframe</th>"
        f"<th>Status</th><th>Severity</th><th>Summary</th></tr>{rows}</table></body></html>"
    )
