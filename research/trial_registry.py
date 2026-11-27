"""Trial Registry: an immutable, insert-only ledger of every research
activity - hypotheses, strategy evaluations, rejected strategies, parameter
sweeps, walk-forward and Monte Carlo experiments, failed campaigns,
abandoned ideas. No experiment may disappear from history; hidden trials
are prohibited. Deliberately has no update or delete method.

Shares research/evidence_db.py's SQLite file (DEFAULT_EVIDENCE_DB_PATH) and
its exact schema/connection idiom (schema-as-SQL-tuple, context-managed
connection, sqlite3.Row) rather than a new database file - avoids duplicate
infrastructure while keeping this module's own concern (the trial ledger)
in its own file, same pattern evidence_db.py itself follows relative to
analysis/trade_journal.py.

trial_id is a UUID4, generated at record time, immutable thereafter -
the PRIMARY KEY constraint is what actually prevents an accidental
overwrite, not just documentation.
"""
from __future__ import annotations

import hashlib
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from research.core.dataset import fingerprint
from research.evidence_db import DEFAULT_EVIDENCE_DB_PATH

#: Same physical database file as the Evidence Database - one warehouse,
#: multiple focused tables, not a second database.
DEFAULT_TRIAL_DB_PATH: Path = DEFAULT_EVIDENCE_DB_PATH


class TrialType(str, Enum):
    """The canonical set of research-activity kinds. Deliberately a closed
    enum, not a free string: an uncontrolled vocabulary here would let a
    typo ("parameter_sweeps" vs "parameter_sweep") silently fragment trial
    counts, which is exactly the kind of undercount Selection Bias Controls
    exists to prevent."""

    HYPOTHESIS_CREATION = "hypothesis_creation"
    STRATEGY_EVALUATION = "strategy_evaluation"
    #: A holdout-phase (out-of-sample) evaluation, kept distinct from
    #: STRATEGY_EVALUATION on purpose: research/selection_bias.py excludes
    #: these from every selection-phase statistic, so a holdout Sharpe ratio
    #: can never be pooled into achieved_sharpe_ratios and reported as if it
    #: were a training-phase number.
    HOLDOUT_EVALUATION = "holdout_evaluation"
    REJECTED_STRATEGY = "rejected_strategy"
    PARAMETER_SWEEP = "parameter_sweep"
    WALK_FORWARD = "walk_forward"
    MONTE_CARLO = "monte_carlo"
    FAILED_CAMPAIGN = "failed_campaign"
    #: A sanity check of the BACKTESTING INFRASTRUCTURE ITSELF (a throwaway
    #: must-lose/must-win strategy, a cost-model line-item audit, a raw-data
    #: spot check, a known-profitable benchmark run through the same
    #: acceptance gates) - never a claim about a real strategy's edge. CEO
    #: directive 2026-09-20: kept distinct from STRATEGY_EVALUATION on
    #: purpose, the same way HOLDOUT_EVALUATION is kept distinct - an engine
    #: sanity check must never be pooled into achieved_sharpe_ratios or any
    #: other selection-phase statistic as if it were a strategy result.
    ENGINE_VALIDATION = "engine_validation"
    ABANDONED_IDEA = "abandoned_idea"


_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS trials (
        trial_id        TEXT PRIMARY KEY,
        trial_type      TEXT NOT NULL,
        timestamp       TEXT NOT NULL,
        strategy_name   TEXT,
        hypothesis      TEXT,
        dataset_version TEXT,
        policy_version  TEXT,
        code_commit     TEXT,
        campaign_id     TEXT REFERENCES campaigns(campaign_id),
        run_key         TEXT REFERENCES runs(run_key),
        outcome         TEXT,
        notes           TEXT
    );
    """,
)

_INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_trials_type ON trials(trial_type);",
    "CREATE INDEX IF NOT EXISTS idx_trials_strategy ON trials(strategy_name);",
    "CREATE INDEX IF NOT EXISTS idx_trials_campaign ON trials(campaign_id);",
)


def composite_dataset_version(raw_data: dict[tuple[str, str], pd.DataFrame]) -> str:
    """One deterministic version string for every DataFrame a trial was run
    against, order-independent (a dict's iteration order isn't part of its
    identity here).

    Args:
        raw_data: ``{(symbol, timeframe): candles}``, the exact shape
            ``research.audit.engine._fetch_raw_data`` produces.

    Returns:
        A SHA-256 hex digest over the sorted per-frame fingerprints.
    """
    per_frame = sorted(fingerprint(df) for df in raw_data.values())
    return hashlib.sha256("|".join(per_frame).encode("utf-8")).hexdigest()


class TrialRegistry:
    """Immutable, insert-only ledger of research activity.

    Args:
        db_path: Where the shared database lives. ``":memory:"`` for tests.
    """

    def __init__(self, db_path: Path | str = DEFAULT_TRIAL_DB_PATH) -> None:
        self.db_path = str(db_path)
        self._shared: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._shared = sqlite3.connect(self.db_path)
            self._shared.row_factory = sqlite3.Row
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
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

    def record_trial(
        self,
        trial_type: TrialType,
        *,
        strategy_name: str | None = None,
        hypothesis: str | None = None,
        dataset_version: str | None = None,
        policy_version: str | None = None,
        code_commit: str | None = None,
        campaign_id: str | None = None,
        run_key: str | None = None,
        outcome: str | None = None,
        notes: str | None = None,
        trial_id: str | None = None,
        timestamp: str | None = None,
    ) -> str:
        """Record one trial. Insert-only - there is no corresponding update
        or delete method, by design.

        Args:
            trial_type: What kind of research activity this was.
            strategy_name: The strategy involved, if any.
            hypothesis: The stated hypothesis, if any.
            dataset_version: ``composite_dataset_version()`` (or
                ``research.core.dataset.fingerprint()`` for a single frame)
                of the data this trial used, if any.
            policy_version: The threshold policy version in effect, if any.
            code_commit: The git commit the trial ran under, if any.
            campaign_id: The Tier 1 Evidence Database campaign this trial
                belongs to, if any (references the existing ``campaigns``
                table's ``campaign_id`` column only - no first-class
                Campaign Model columns are used or required).
            run_key: The Evidence Database run this trial produced, if any.
            outcome: Free-text result, e.g. a verdict or a reason.
            notes: Free-text context.
            trial_id: Override the generated UUID4 (tests only).
            timestamp: Override the generated timestamp (tests only).

        Returns:
            The trial's immutable ``trial_id``.
        """
        trial_id = trial_id or str(uuid.uuid4())
        timestamp = timestamp or datetime.now().isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trials (
                    trial_id, trial_type, timestamp, strategy_name, hypothesis,
                    dataset_version, policy_version, code_commit, campaign_id,
                    run_key, outcome, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trial_id, trial_type.value, timestamp, strategy_name, hypothesis,
                    dataset_version, policy_version, code_commit, campaign_id,
                    run_key, outcome, notes,
                ),
            )
        return trial_id

    def fetch_trials(
        self,
        trial_type: TrialType | None = None,
        strategy_name: str | None = None,
        campaign_id: str | None = None,
    ) -> pd.DataFrame:
        """Query trials, optionally filtered. Oldest first.

        Args:
            trial_type: Restrict to one trial type.
            strategy_name: Restrict to one strategy.
            campaign_id: Restrict to one campaign.

        Returns:
            Matching trial rows.
        """
        query = "SELECT * FROM trials WHERE 1=1"
        params: list[Any] = []
        if trial_type is not None:
            query += " AND trial_type = ?"
            params.append(trial_type.value)
        if strategy_name is not None:
            query += " AND strategy_name = ?"
            params.append(strategy_name)
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        query += " ORDER BY timestamp ASC"

        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def fetch_trial_counts(self) -> pd.DataFrame:
        """Total trial count per trial_type - the raw input Selection Bias
        Controls needs for "track total hypotheses/strategies/parameter
        searches/campaigns".

        Returns:
            Columns ``trial_type``, ``count``.
        """
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT trial_type, COUNT(*) AS count FROM trials GROUP BY trial_type", conn,
            )
