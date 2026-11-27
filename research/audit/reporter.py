"""Report generation: versioned, immutable, self-contained artifacts per
strategy audit run — same never-overwrite pattern as Gate 0's reporter."""
from __future__ import annotations

import dataclasses
import html
import json
from datetime import datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research.audit.models import ClassificationResult, RuleStatus, StrategyEvidence

DEFAULT_REPORTS_BASE_DIR: Path = Path(__file__).resolve().parents[1] / "reports" / "gate1"


def write_report(
    evidence: StrategyEvidence,
    classification: ClassificationResult,
    base_dir: Path | str = DEFAULT_REPORTS_BASE_DIR,
    run_id: str | None = None,
) -> dict[str, Path]:
    """Write evidence.json, classification.json, report.md, and report.html
    for one strategy's audit run, into a new, never-overwritten directory.

    Args:
        evidence: The immutable evidence to persist.
        classification: The verdict computed from it.
        base_dir: Reports root. Files land under base_dir/<strategy>/<run_id>/.
        run_id: Use this run identifier instead of generating one from the
            current time. Still passed through _disambiguated_run_dir, so a
            collision (e.g. the same run_id reused) still gets a "_2"
            suffix rather than overwriting - callers that need the run_id
            actually used should read it back from paths["evidence"].parent.name.

    Returns:
        Paths written, keyed by "evidence", "classification", "md", "html".
    """
    run_id = run_id or datetime.now().strftime("%Y-%m-%d_%H%M")
    strategy_dir = Path(base_dir) / evidence.strategy_name
    run_dir = _disambiguated_run_dir(strategy_dir, run_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    paths = {
        "evidence": run_dir / "evidence.json",
        "classification": run_dir / "classification.json",
        "md": run_dir / "report.md",
        "html": run_dir / "report.html",
    }

    paths["evidence"].write_text(
        json.dumps(dataclasses.asdict(evidence), indent=2, default=_json_default), encoding="utf-8"
    )
    paths["classification"].write_text(
        json.dumps(dataclasses.asdict(classification), indent=2, default=_json_default), encoding="utf-8"
    )
    paths["md"].write_text(_render_markdown(evidence, classification), encoding="utf-8")
    paths["html"].write_text(_render_html(evidence, classification), encoding="utf-8")
    return paths


def render_summary_table(classifications: list[ClassificationResult]) -> str:
    """One markdown table across every strategy classified this run (printed, not persisted)."""
    lines = ["# Phase 1 Strategy Audit Summary", "", "| Strategy | Verdict | Policy |", "|---|---|---|"]
    for c in classifications:
        lines.append(f"| {c.strategy_name} | {c.verdict} | v{c.policy_version} ({c.policy_name}) |")
    return "\n".join(lines)


def _disambiguated_run_dir(strategy_dir: Path, base_run_id: str) -> Path:
    candidate = strategy_dir / base_run_id
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = strategy_dir / f"{base_run_id}_{suffix}"
    return candidate


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (pd.Timestamp, datetime, time)):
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


def _render_markdown(evidence: StrategyEvidence, classification: ClassificationResult) -> str:
    lines = [
        f"# {evidence.strategy_name} — {classification.verdict}",
        "",
        classification.statement,
        "",
        f"Audit framework v{classification.audit_framework_version} | "
        f"Classifier v{classification.classifier_version} | Evidence hash `{evidence.evidence_hash[:12]}`",
        "",
        "## Key metrics",
        f"- Net expectancy: {evidence.performance.expectancy_net.value:.2f} "
        f"(gross: {evidence.performance.expectancy_gross.value:.2f})",
        f"- Net profit factor: {evidence.performance.profit_factor_net.value:.2f}",
        f"- Trade count: {evidence.sample_size.trade_count} "
        f"({evidence.sample_size.date_range_start} to {evidence.sample_size.date_range_end})",
        f"- Walk-forward OOS PF: {evidence.walk_forward.aggregate_oos_profit_factor.value:.2f}",
        "",
    ]

    satisfied = [r for r in classification.reasons if r.status == RuleStatus.SATISFIED]
    failed = [r for r in classification.reasons if r.status == RuleStatus.FAILED]
    borderline = [r for r in classification.reasons if r.status == RuleStatus.BORDERLINE]

    for title, group in (("Satisfied Rules", satisfied), ("Failed Rules", failed), ("Borderline Rules", borderline)):
        lines += [f"## {title}", ""]
        if not group:
            lines.append("_None._")
        else:
            for r in group:
                lines.append(f"- **{r.rule_name}** ({r.observed_value:.4f}) — {r.rationale}")
        lines.append("")

    return "\n".join(lines)


def _render_html(evidence: StrategyEvidence, classification: ClassificationResult) -> str:
    # Everything interpolated here is repo-controlled today (policy YAML,
    # registered strategy names), so escaping is belt-and-braces rather than
    # a live fix - but a report that renders wrong the first time a rationale
    # contains "<" is not worth the saved keystrokes.
    esc = html.escape
    rows = "\n".join(
        f"<tr><td>{esc(r.rule_name)}</td><td>{esc(r.status.value)}</td>"
        f"<td>{r.observed_value:.4f}</td><td>{esc(r.rationale)}</td></tr>"
        for r in classification.reasons
    )
    heading = f"{esc(evidence.strategy_name)} — {esc(classification.verdict)}"
    return (
        f"<html><head><title>{heading}</title>"
        "<style>table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ccc;padding:4px 8px;text-align:left}</style></head>"
        f"<body><h1>{heading}</h1>"
        f"<p>{esc(classification.statement)}</p>"
        "<table><tr><th>Rule</th><th>Status</th><th>Value</th><th>Rationale</th></tr>"
        f"{rows}</table></body></html>"
    )
