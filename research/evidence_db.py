"""Tier 1 Evidence Database: a SQLite-backed, queryable index over the
evidence.json/classification.json files the Strategy Audit Engine already
writes to research/reports/gate1/. Derived cache, not a source of truth -
see docs/superpowers/reports/2026-07-28-evidence-database-planning.md.

Follows analysis/trade_journal.py's existing pattern (schema-as-SQL-string
constants, a context-managed connection, sqlite3.Row, pandas reads) rather
than inventing a new idiom for what is, structurally, the same kind of
module: durable local state queried after the fact.

Two things this Tier 1 module deliberately does NOT do, and why:

* No trade-level table. StrategyEvidence never carries individual trades -
  only aggregated Measurements - so there is nothing to ingest. Adding that
  would mean changing what the audit engine persists, which is out of scope
  here (see the planning report's Tier 2).
* No stored "campaign" concept beyond a date-based backfill heuristic
  (campaign_id_for_run_id). No campaign identifier exists anywhere in the
  audit engine today; inventing a first-class one would mean touching
  main.py/engine.py, also out of scope for a data-layer-only change.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from research.audit.aggregator import compute_evidence_hash
from research.audit.models import (
    ClassificationResult,
    Measurement,
    RuleOutcome,
    RuleStatus,
    StrategyEvidence,
)
from research.audit.reporter import DEFAULT_REPORTS_BASE_DIR
from research.audit.serialization import evidence_from_dict

logger = logging.getLogger(__name__)

#: Co-located with the reports it derives from; *.db is already gitignored
#: (see .gitignore's "Databases... local state, not source"), same as
#: journal.db - no new gitignore entry needed.
DEFAULT_EVIDENCE_DB_PATH: Path = Path(__file__).resolve().parent / "evidence.db"

_RUN_ID_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})")

_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS campaigns (
        campaign_id TEXT PRIMARY KEY,
        label       TEXT NOT NULL,
        inferred    INTEGER NOT NULL DEFAULT 1,
        notes       TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS strategies (
        strategy_name  TEXT PRIMARY KEY,
        first_seen_at  TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_key                  TEXT PRIMARY KEY,
        strategy_name            TEXT NOT NULL REFERENCES strategies(strategy_name),
        campaign_id              TEXT REFERENCES campaigns(campaign_id),
        run_id                   TEXT NOT NULL,
        recorded_at              TEXT NOT NULL,
        symbols_tested           TEXT NOT NULL,
        evidence_hash            TEXT NOT NULL UNIQUE,
        git_commit               TEXT,
        python_version           TEXT,
        sample_size_trade_count  INTEGER,
        sample_size_start        TEXT,
        sample_size_end          TEXT,
        source_path              TEXT NOT NULL,
        ingested_at              TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS metrics (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        run_key      TEXT NOT NULL REFERENCES runs(run_key),
        category     TEXT NOT NULL,
        metric_name  TEXT NOT NULL,
        value        REAL,
        unit         TEXT,
        UNIQUE(run_key, category, metric_name)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS regime_stats (
        id        INTEGER PRIMARY KEY AUTOINCREMENT,
        run_key   TEXT NOT NULL REFERENCES runs(run_key),
        regime    TEXT NOT NULL,
        trades    REAL,
        win_rate  REAL,
        net_pnl   REAL,
        UNIQUE(run_key, regime)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS classifications (
        classification_id       INTEGER PRIMARY KEY AUTOINCREMENT,
        run_key                 TEXT NOT NULL REFERENCES runs(run_key),
        verdict                 TEXT NOT NULL,
        policy_name             TEXT,
        policy_version          TEXT,
        audit_framework_version TEXT,
        classifier_version      TEXT,
        evidence_hash           TEXT NOT NULL,
        statement               TEXT,
        classified_at           TEXT NOT NULL,
        is_original              INTEGER NOT NULL DEFAULT 1,
        UNIQUE(run_key, policy_version, classifier_version)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS rule_outcomes (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        classification_id   INTEGER NOT NULL REFERENCES classifications(classification_id),
        rule_name           TEXT NOT NULL,
        status               TEXT NOT NULL,
        observed_value       REAL,
        evidence_path        TEXT,
        rationale            TEXT
    );
    """,
)

_INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_runs_strategy ON runs(strategy_name);",
    "CREATE INDEX IF NOT EXISTS idx_runs_campaign ON runs(campaign_id);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_run ON metrics(run_key);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(metric_name);",
    "CREATE INDEX IF NOT EXISTS idx_regime_stats_run ON regime_stats(run_key);",
    "CREATE INDEX IF NOT EXISTS idx_classifications_run ON classifications(run_key);",
    "CREATE INDEX IF NOT EXISTS idx_rule_outcomes_classification ON rule_outcomes(classification_id);",
)


@dataclass
class BackfillResult:
    """Summary of one backfill_from_reports() run."""

    ingested: int
    refused: int
    campaigns: set[str]


def campaign_id_for_run_id(run_id: str) -> str:
    """The calendar date encoded in a run_id, used as a backfilled campaign_id.

    A simple, deterministic, inspectable heuristic - not a stored identifier,
    since none exists anywhere in the audit engine today. Can conflate
    multiple same-day attempts (e.g. a crashed run and its full rerun); see
    the Evidence Database planning report for why this tradeoff was accepted
    for Tier 1 rather than a fragile time-gap clustering heuristic.

    Args:
        run_id: A run directory name, e.g. "2026-07-26_1801" or
            "2026-07-26_1801_2" (the disambiguation-suffixed form).

    Returns:
        The date portion, e.g. "2026-07-26".

    Raises:
        ValueError: If run_id doesn't start with the expected YYYY-MM-DD_HHMM shape.
    """
    match = _RUN_ID_RE.match(run_id)
    if not match:
        raise ValueError(f"run_id {run_id!r} doesn't match the expected YYYY-MM-DD_HHMM[...] shape.")
    return match.group(1)


def _recorded_at_for_run_id(run_id: str) -> str:
    """The run's own timestamp, parsed from its run_id - not "now", so a
    backfilled run's recorded_at reflects when the audit actually ran, not
    when it was later ingested into this database."""
    match = _RUN_ID_RE.match(run_id)
    if not match:
        return datetime.now().isoformat()
    date_part, hour, minute = match.groups()
    return f"{date_part}T{hour}:{minute}:00"


def _classification_from_dict(data: dict[str, Any]) -> ClassificationResult:
    """Rebuild a ClassificationResult from its dict form (json.load of
    classification.json). No generic deserializer exists for this type today
    (only StrategyEvidence's, in research/audit/serialization.py) - written
    locally here rather than editing that module, keeping every new line of
    this migration inside this one new file."""
    reasons = [
        RuleOutcome(
            rule_name=r["rule_name"],
            status=RuleStatus(r["status"]),
            observed_value=r["observed_value"],
            evidence_path=r["evidence_path"],
            rationale=r["rationale"],
        )
        for r in data["reasons"]
    ]
    return ClassificationResult(
        strategy_name=data["strategy_name"],
        verdict=data["verdict"],
        reasons=reasons,
        policy_name=data["policy_name"],
        policy_version=data["policy_version"],
        audit_framework_version=data["audit_framework_version"],
        classifier_version=data["classifier_version"],
        evidence_hash=data["evidence_hash"],
        statement=data["statement"],
    )


def _flat_measurements(obj: Any, prefix: str = "") -> list[tuple[str, float, str]]:
    """Walk one dataclass instance, pulling out every Measurement-valued or
    plain numeric field as (name, value, unit). Nested dataclasses, lists,
    and dicts are deliberately skipped here - callers handle those shapes
    (monte_carlo/bootstrap lists, regime_breakdown's per-regime dict)
    explicitly, since they don't reduce to a single scalar per field.

    This is why adding a new scalar Measurement field to any evaluator never
    needs a schema change or a code change here: it's picked up automatically
    next time this walks that dataclass.
    """
    rows: list[tuple[str, float, str]] = []
    for field in dataclasses.fields(obj):
        value = getattr(obj, field.name)
        name = f"{prefix}{field.name}"
        if isinstance(value, Measurement):
            rows.append((name, value.value, value.unit))
        elif isinstance(value, bool):
            continue
        elif isinstance(value, (int, float)):
            rows.append((name, float(value), ""))
    return rows


def _metrics_for_evidence(evidence: StrategyEvidence) -> list[tuple[str, str, float, str]]:
    """Flatten every scalar metric across all evidence categories into
    (category, metric_name, value, unit) rows for the EAV `metrics` table."""
    rows: list[tuple[str, str, float, str]] = []

    for category, obj in (
        ("performance", evidence.performance),
        ("cost_sensitivity", evidence.cost_sensitivity),
        ("slippage_sensitivity", evidence.slippage_sensitivity),
        ("rolling_performance", evidence.rolling_performance),
        ("walk_forward", evidence.walk_forward),
        ("parameter_sensitivity", evidence.parameter_sensitivity),
        ("regime_breakdown", evidence.regime_breakdown),
    ):
        for name, value, unit in _flat_measurements(obj):
            rows.append((category, name, value, unit))

    for entry in evidence.monte_carlo:
        prefix = f"{entry.metric_tested}."
        for name, value, unit in _flat_measurements(entry, prefix=prefix):
            rows.append(("monte_carlo", name, value, unit))
        rows.append(("monte_carlo", f"{prefix}p_value", entry.significance.p_value, ""))
        if entry.significance.n_simulations is not None:
            rows.append(("monte_carlo", f"{prefix}n_simulations", float(entry.significance.n_simulations), "count"))

    for entry in evidence.bootstrap:
        prefix = f"{entry.metric}."
        for name, value, unit in _flat_measurements(entry, prefix=prefix):
            rows.append(("bootstrap", name, value, unit))
        ci = entry.confidence_interval
        rows.append(("bootstrap", f"{prefix}ci_lower", ci.lower, ""))
        rows.append(("bootstrap", f"{prefix}ci_upper", ci.upper, ""))
        rows.append(("bootstrap", f"{prefix}confidence_level", ci.confidence_level, ""))

    return rows


class EvidenceDatabase:
    """SQLite-backed, queryable index over Strategy Audit Engine evidence.

    A derived cache, never a source of truth - evidence.json/classification.json
    remain authoritative and unchanged by this class. See the module docstring
    for what's deliberately out of scope (Trades, first-class campaign IDs).

    Args:
        db_path: Where evidence.db lives. ``":memory:"`` works for tests.
    """

    def __init__(self, db_path: Path | str = DEFAULT_EVIDENCE_DB_PATH) -> None:
        self.db_path = str(db_path)
        # Mirrors analysis/trade_journal.py::TradeJournal: an in-memory DB
        # dies with its connection, so hold one open for the object's
        # lifetime instead of connecting per call.
        self._shared: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._shared = sqlite3.connect(self.db_path)
            self._shared.row_factory = sqlite3.Row
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection, committing on success."""
        if self._shared is not None:
            yield self._shared
            self._shared.commit()
            return

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _init_schema(self) -> None:
        with self._connect() as connection:
            for statement in _SCHEMA:
                connection.execute(statement)
            for index in _INDEXES:
                connection.execute(index)
        logger.debug("Evidence DB schema ready at %s.", self.db_path)

    # --- Writing ---------------------------------------------------------

    def record_run(
        self,
        evidence: StrategyEvidence,
        classification: ClassificationResult | None = None,
        *,
        run_id: str,
        source_path: str,
        campaign_id: str | None = None,
    ) -> str | None:
        """Ingest one strategy's evidence (and optional classification).

        Idempotent: re-ingesting the same evidence/classification twice
        (e.g. re-running a backfill) inserts no duplicate rows, enforced by
        UNIQUE constraints rather than manual existence checks.

        Args:
            evidence: The evidence to record. Its evidence_hash is
                re-verified against compute_evidence_hash before anything is
                written - a mismatch (tampered or corrupted evidence.json)
                is refused, not silently trusted, mirroring `reclassify`'s
                existing tamper-detection contract.
            classification: The verdict for this evidence, if available.
                `reclassify` can produce more than one classification for
                the same evidence under a different policy - each is its
                own row, keyed by (run_key, policy_version, classifier_version).
            run_id: The original run directory name, e.g. "2026-07-26_1801".
            source_path: Where this evidence came from, for traceability.
            campaign_id: A campaign to associate this run with. Not created
                automatically - pass one explicitly (e.g. via
                campaign_id_for_run_id).

        Returns:
            The run's key ("{strategy_name}__{run_id}"), or None if the
            evidence was refused for failing its own hash check.
        """
        recomputed = compute_evidence_hash(evidence)
        if recomputed != evidence.evidence_hash:
            logger.warning(
                "Refusing to ingest %s: evidence hash mismatch (stored=%s, recomputed=%s).",
                source_path, evidence.evidence_hash[:12], recomputed[:12],
            )
            return None

        run_key = f"{evidence.strategy_name}__{run_id}"
        now = datetime.now().isoformat()
        recorded_at = _recorded_at_for_run_id(run_id)

        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO strategies (strategy_name, first_seen_at) VALUES (?, ?)",
                (evidence.strategy_name, now),
            )

            if campaign_id is not None:
                conn.execute(
                    "INSERT OR IGNORE INTO campaigns (campaign_id, label, inferred, notes) VALUES (?, ?, 1, ?)",
                    (
                        campaign_id, f"Campaign {campaign_id}",
                        "Backfilled from run_id dates; may conflate multiple same-day attempts. "
                        "See docs/superpowers/reports/2026-07-28-evidence-database-planning.md.",
                    ),
                )

            conn.execute(
                """
                INSERT OR IGNORE INTO runs (
                    run_key, strategy_name, campaign_id, run_id, recorded_at, symbols_tested,
                    evidence_hash, git_commit, python_version,
                    sample_size_trade_count, sample_size_start, sample_size_end,
                    source_path, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_key, evidence.strategy_name, campaign_id, run_id, recorded_at,
                    json.dumps(evidence.symbols_tested), evidence.evidence_hash,
                    evidence.artifact.get("git_commit"), evidence.artifact.get("python_version"),
                    evidence.sample_size.trade_count, evidence.sample_size.date_range_start,
                    evidence.sample_size.date_range_end, source_path, now,
                ),
            )

            for category, name, value, unit in _metrics_for_evidence(evidence):
                conn.execute(
                    "INSERT OR IGNORE INTO metrics (run_key, category, metric_name, value, unit) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (run_key, category, name, value, unit),
                )

            for regime, stats in evidence.regime_breakdown.per_regime.items():
                conn.execute(
                    "INSERT OR IGNORE INTO regime_stats (run_key, regime, trades, win_rate, net_pnl) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (run_key, regime, stats.get("trades"), stats.get("win_rate"), stats.get("net_pnl")),
                )

            if classification is not None:
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO classifications (
                        run_key, verdict, policy_name, policy_version, audit_framework_version,
                        classifier_version, evidence_hash, statement, classified_at, is_original
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        run_key, classification.verdict, classification.policy_name,
                        classification.policy_version, classification.audit_framework_version,
                        classification.classifier_version, classification.evidence_hash,
                        classification.statement, recorded_at,
                    ),
                )
                if cursor.rowcount:
                    classification_id = cursor.lastrowid
                    for reason in classification.reasons:
                        conn.execute(
                            """
                            INSERT INTO rule_outcomes (
                                classification_id, rule_name, status, observed_value, evidence_path, rationale
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                classification_id, reason.rule_name, reason.status.value,
                                reason.observed_value, reason.evidence_path, reason.rationale,
                            ),
                        )

        return run_key

    def backfill_from_reports(self, base_dir: Path | str = DEFAULT_REPORTS_BASE_DIR) -> BackfillResult:
        """Walk base_dir/<strategy>/<run_id>/ and ingest every evidence.json
        (with its classification.json, if present) found.

        Read-only with respect to the JSON files - never writes, moves, or
        modifies anything under base_dir. Safe to re-run: already-ingested
        runs are re-verified and skipped (via record_run's UNIQUE
        constraints), not duplicated.

        Args:
            base_dir: Reports root, matching research/audit/reporter.py's
                own DEFAULT_REPORTS_BASE_DIR by default.

        Returns:
            A summary of how many runs were ingested vs. refused (failed
            hash verification), and which campaign_ids were touched.
        """
        ingested = 0
        refused = 0
        campaigns: set[str] = set()

        for evidence_path in sorted(Path(base_dir).glob("*/*/evidence.json")):
            run_dir = evidence_path.parent
            run_id = run_dir.name
            classification_path = run_dir / "classification.json"

            evidence = evidence_from_dict(json.loads(evidence_path.read_text(encoding="utf-8")))
            classification = None
            if classification_path.exists():
                classification = _classification_from_dict(
                    json.loads(classification_path.read_text(encoding="utf-8"))
                )

            campaign_id = campaign_id_for_run_id(run_id)
            run_key = self.record_run(
                evidence, classification=classification, run_id=run_id,
                source_path=str(evidence_path), campaign_id=campaign_id,
            )
            if run_key is None:
                refused += 1
            else:
                ingested += 1
                campaigns.add(campaign_id)

        logger.info(
            "Evidence DB backfill from %s: %s ingested, %s refused, %s campaign(s).",
            base_dir, ingested, refused, len(campaigns),
        )
        return BackfillResult(ingested=ingested, refused=refused, campaigns=campaigns)

    # --- Reading -----------------------------------------------------------

    def fetch_runs(self, strategy: str | None = None) -> pd.DataFrame:
        """Query runs as a DataFrame, oldest first.

        Args:
            strategy: Restrict to one strategy.

        Returns:
            Matching runs.
        """
        query = "SELECT * FROM runs WHERE 1=1"
        params: list[Any] = []
        if strategy:
            query += " AND strategy_name = ?"
            params.append(strategy)
        query += " ORDER BY recorded_at ASC"

        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def fetch_metrics(self, run_key: str | None = None, metric_name: str | None = None) -> pd.DataFrame:
        """Query the metrics table, optionally filtered.

        Args:
            run_key: Restrict to one run.
            metric_name: Restrict to one metric across every matching run -
                the "this number, over time" query this database exists for.

        Returns:
            Matching metric rows.
        """
        query = "SELECT * FROM metrics WHERE 1=1"
        params: list[Any] = []
        if run_key:
            query += " AND run_key = ?"
            params.append(run_key)
        if metric_name:
            query += " AND metric_name = ?"
            params.append(metric_name)

        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def fetch_latest_classifications(self) -> pd.DataFrame:
        """The most recent classification per strategy, by classified_at.

        Returns:
            One row per strategy: strategy_name, verdict, policy_version,
            classified_at, run_key.
        """
        query = """
            SELECT r.strategy_name, c.verdict, c.policy_version, c.classified_at, c.run_key
            FROM classifications c
            JOIN runs r ON r.run_key = c.run_key
            WHERE c.classified_at = (
                SELECT MAX(c2.classified_at)
                FROM classifications c2
                JOIN runs r2 ON r2.run_key = c2.run_key
                WHERE r2.strategy_name = r.strategy_name
            )
            ORDER BY r.strategy_name
        """
        with self._connect() as conn:
            return pd.read_sql_query(query, conn)

    def fetch_campaign_summary(self, campaign_id: str) -> pd.DataFrame:
        """Every run and its latest verdict within one campaign.

        Args:
            campaign_id: The campaign to summarize.

        Returns:
            One row per run in the campaign: strategy_name, run_id, verdict
            (if classified), recorded_at.
        """
        query = """
            SELECT r.strategy_name, r.run_id, r.recorded_at, c.verdict
            FROM runs r
            LEFT JOIN classifications c ON c.run_key = r.run_key
            WHERE r.campaign_id = ?
            ORDER BY r.recorded_at ASC
        """
        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=[campaign_id])
