"""Phase 1's consumer of Gate 0's artifact — the piece Gate 0's own spec
deferred to this phase. Research must never execute against unverified
datasets: every Phase 1 run checks this first.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_GATE0_REPORTS_DIR = Path(__file__).resolve().parent / "reports"

#: Gate statuses that permit Phase 1 to proceed.
_ACCEPTABLE_STATUSES = frozenset({"PASS", "PASS_WITH_WARNINGS"})


def require_gate0(
    reports_base_dir: Path | str | None = None,
    expected_dataset_hashes: dict[str, str] | None = None,
    expected_history_days: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Verify Gate 0 has passed before any Phase 1 research runs.

    Args:
        reports_base_dir: Directory containing gate0/latest.json. Defaults
            to research/reports/.
        expected_dataset_hashes: If given, every key present here must
            match Gate 0's recorded hash for that symbol:timeframe —
            catches the data changing since Gate 0 last ran.
        expected_history_days: If given, ``{timeframe: calendar days}`` the
            caller is about to read. Gate 0 must have validated at least
            that many days for each — otherwise the caller would be running
            against a window Gate 0's data-quality checks never looked at.
            Gate 0 checks a fixed window (research/config.yaml's
            history_days) while an audit picks its own (audit_window), so
            nothing but this check makes the two agree.

    Returns:
        The parsed latest.json content.

    Raises:
        RuntimeError: If latest.json is missing, Gate 0's status is FAIL,
            a dataset hash doesn't match, or Gate 0 validated a shorter
            window than the caller is about to read.
    """
    base = Path(reports_base_dir) if reports_base_dir is not None else DEFAULT_GATE0_REPORTS_DIR
    latest_path = base / "gate0" / "latest.json"
    if not latest_path.exists():
        raise RuntimeError(
            f"Gate 0 has never run (no latest.json at {latest_path}). "
            "Run `python main.py research-gate0` before any Phase 1 research."
        )

    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    status = latest.get("gate_status")
    if status not in _ACCEPTABLE_STATUSES:
        raise RuntimeError(
            f"Gate 0's last run status is {status!r}, not in {sorted(_ACCEPTABLE_STATUSES)}. "
            "Fix the data integrity issues and re-run Gate 0 before auditing strategies."
        )

    if expected_dataset_hashes:
        recorded = latest.get("dataset_hashes", {})
        mismatches = {
            key: (recorded.get(key), expected)
            for key, expected in expected_dataset_hashes.items()
            if recorded.get(key) != expected
        }
        if mismatches:
            raise RuntimeError(
                f"Dataset hash mismatch vs. Gate 0's last verified run: {mismatches}. "
                "The underlying data has changed since Gate 0 passed — re-run Gate 0."
            )

    if expected_history_days:
        validated = latest.get("history_days")
        if validated is None:
            raise RuntimeError(
                f"Gate 0's {latest_path} records no history_days, so there is no way to tell "
                "which window it actually validated. Re-run `python main.py research-gate0` "
                "before auditing strategies."
            )
        too_short = {
            timeframe: (validated.get(timeframe), needed)
            for timeframe, needed in expected_history_days.items()
            if validated.get(timeframe) is None or validated[timeframe] < needed
        }
        if too_short:
            raise RuntimeError(
                "Gate 0 validated a shorter window than this run reads, per timeframe "
                f"{{timeframe: (gate0_days, needed_days)}}: {too_short}. The extra days would "
                "be backtested having passed no data-quality check at all. Either narrow the "
                "audit window, or widen research/config.yaml's history_days — the latter is a "
                "Gate 0 re-calibration decision, since its intraday thresholds "
                "(missing_intraday_warn_pct etc.) were calibrated against the current "
                "population size."
            )

    return latest
