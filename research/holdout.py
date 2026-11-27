"""Frozen Holdout: reserves the final N months of a dataset as untouched
holdout data, so strategy selection happens against training data only,
never the holdout.

Operates on DataFrames already produced by data/dhan_fetcher.py or
research/core/dataset.py::load_dataset - this module never fetches data
itself and never modifies the fetcher or dataset loader. Shares
research/evidence_db.py's SQLite file and connection idiom, same reasoning
as research/trial_registry.py.

Fail-closed by construction: training_only() is the only path that needs
no permission and is always safe to call. Reading the holdout at all is a
separate, explicit, logged operation (unlock_holdout / evaluate_against_holdout,
Task B2) - there is no way to reach holdout rows through this class's
default path.
"""
from __future__ import annotations

import logging
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from research.evidence_db import DEFAULT_EVIDENCE_DB_PATH

logger = logging.getLogger(__name__)

DEFAULT_HOLDOUT_DB_PATH: Path = DEFAULT_EVIDENCE_DB_PATH


class HoldoutLockedError(Exception):
    """Raised when holdout data is requested without an explicit unlock."""


class HoldoutNotRegisteredError(RuntimeError):
    """Raised when a campaign audits a (symbol, timeframe) it registered no
    holdout for. Fails closed by design: fetching that pair unrestricted
    inside a campaign would train on the reserved evaluation window and
    still record the result as a legitimate trial - the exact failure Frozen
    Holdout exists to prevent.

    A RuntimeError subclass deliberately: the existing per-strategy audit
    guards (main.py::cmd_research_audit, research/campaign.py::run_selection)
    already catch RuntimeError, so an uncovered strategy is skipped and
    logged rather than aborting the whole campaign.
    """


class HoldoutOverlapPolicyUndefinedError(RuntimeError):
    """Raised when a new holdout candidate overlaps an already-evaluated
    ("consumed") holdout for the same (symbol, timeframe), and no explicit
    maximum-overlap threshold has been approved yet
    (HoldoutPolicy.max_overlap_with_consumed_holdout is None). Fails closed
    rather than silently choosing a default - see
    Brain/06 Decisions/Decision - Epoch C Fresh Holdout Policy.md.
    """


class HoldoutOverlapExceededError(RuntimeError):
    """Raised when a new holdout candidate's overlap with an
    already-evaluated ("consumed") holdout for the same (symbol, timeframe)
    exceeds the approved maximum overlap fraction.
    """


_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS holdout_periods (
        holdout_id      TEXT PRIMARY KEY,
        dataset_version TEXT NOT NULL,
        symbol          TEXT NOT NULL,
        timeframe       TEXT NOT NULL,
        training_start  TEXT NOT NULL,
        training_end    TEXT NOT NULL,
        holdout_start   TEXT NOT NULL,
        holdout_end     TEXT NOT NULL,
        registered_at   TEXT NOT NULL,
        registered_by   TEXT,
        locked          INTEGER NOT NULL DEFAULT 1,
        unlocked_at     TEXT,
        unlocked_by     TEXT,
        unlock_reason   TEXT
    );
    """,
)

_INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_holdout_symbol_tf ON holdout_periods(symbol, timeframe);",
)


def _migrate_add_columns(connection: sqlite3.Connection) -> None:
    """Add columns introduced after this table's original schema, on both
    fresh databases (CREATE TABLE IF NOT EXISTS already has them, this is a
    no-op) and pre-existing ones (this is the only way to add a column to a
    table SQLite has already created)."""
    existing = {row["name"] for row in connection.execute("PRAGMA table_info(holdout_periods)")}
    for column, ddl_type in (
        ("policy_version", "TEXT"), ("evaluated_at", "TEXT"), ("evaluated_by", "TEXT"),
    ):
        if column not in existing:
            connection.execute(f"ALTER TABLE holdout_periods ADD COLUMN {column} {ddl_type}")


class HoldoutRegistry:
    """Registers and enforces frozen holdout splits.

    Args:
        db_path: Where the shared database lives. ``":memory:"`` for tests.
    """

    def __init__(self, db_path: Path | str = DEFAULT_HOLDOUT_DB_PATH) -> None:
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
            _migrate_add_columns(connection)

    def register_holdout(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str,
        holdout_months: int | None = 12,
        *,
        holdout_start: str | pd.Timestamp | None = None,
        holdout_end: str | pd.Timestamp | None = None,
        registered_by: str = "operator",
        policy_version: str | None = None,
        max_overlap_fraction: float | None = None,
    ) -> str:
        """Reserve a holdout window of ``df`` as holdout data.

        Two mutually exclusive ways to specify the split:

        * **Relative** (default): ``holdout_months``, the final N months of
          ``df``'s own range - recomputed fresh from whatever ``df`` is
          passed in, so it moves if ``df`` moves.
        * **Absolute-date**: both ``holdout_start`` and ``holdout_end``, an
          exact calendar boundary independent of ``df``'s own range.
          Requires ``df`` to actually extend through ``holdout_end`` - fails
          closed otherwise, since a window that hasn't happened yet in the
          data can't be meaningfully reserved.

        Args:
            df: Full dataset to split. Must have a ``timestamp`` column.
            symbol: Instrument this split is for.
            timeframe: Timeframe this split is for.
            holdout_months: Length of the reserved window, in calendar
                months (12-18 per the adopted Frozen Holdout policy).
                Ignored when ``holdout_start``/``holdout_end`` are given.
            holdout_start: Absolute-date mode's fixed start. Must be given
                together with ``holdout_end``, never alone.
            holdout_end: Absolute-date mode's fixed end. Must be given
                together with ``holdout_start``, never alone.
            registered_by: Who/what registered this split.
            policy_version: Which HoldoutPolicy governed this registration,
                if known. None for pre-policy-freeze registrations (backward
                compatible).
            max_overlap_fraction: The maximum fraction (0.0-1.0) of THIS new
                window's own span that may overlap an already-evaluated
                ("consumed") holdout for the same (symbol, timeframe) before
                registration is refused. None (the default) means no
                threshold has been approved yet: registration then fails
                closed on ANY overlap with a consumed holdout. Never
                consulted for an idempotent re-registration of the exact
                same split (see Returns).

        Returns:
            The ``holdout_id`` - a new one, or the existing one if this exact
            split (same symbol, timeframe, dataset version and holdout start)
            was already registered. Idempotent by that key: re-running a
            campaign's selection phase after a partial failure must not
            append a second full set of holdout rows, which would permanently
            inflate the holdout table and every count derived from it. The
            dataset version comes from research.core.dataset.dataset_version,
            i.e. the warehouse cache file rather than ``df`` itself - keying
            on the frame would drift with wall-clock time, since load_dataset
            trims relative to now, and a retry minutes later would then
            register a duplicate row for the same logical split.

        Raises:
            ValueError: If the dataset is too short for the requested
                holdout window to leave any training data; if only one of
                ``holdout_start``/``holdout_end`` is given; or if an
                absolute-date window's end is beyond what ``df`` actually
                covers.
            HoldoutOverlapPolicyUndefinedError: If this is a genuinely new
                (non-idempotent) registration that overlaps an
                already-evaluated holdout for this (symbol, timeframe), and
                ``max_overlap_fraction`` is None.
            HoldoutOverlapExceededError: If it overlaps one by more than
                ``max_overlap_fraction`` allows.
        """
        from research.core.dataset import dataset_version as _dataset_version

        if df.empty:
            raise ValueError("Cannot register a holdout against an empty dataset.")

        timestamps = pd.to_datetime(df["timestamp"])
        data_start, data_end = timestamps.min(), timestamps.max()

        if (holdout_start is None) != (holdout_end is None):
            raise ValueError(
                "holdout_start and holdout_end must be given together for an absolute-date "
                "holdout, or neither at all for a relative (holdout_months) one."
            )

        if holdout_start is not None:
            resolved_start = pd.Timestamp(holdout_start)
            resolved_end = pd.Timestamp(holdout_end)
            if resolved_start >= resolved_end:
                raise ValueError(
                    f"holdout_start ({resolved_start.date()}) must be strictly before "
                    f"holdout_end ({resolved_end.date()})."
                )
            if resolved_end > data_end:
                raise ValueError(
                    f"Absolute holdout_end ({resolved_end.date()}) is beyond the dataset's actual "
                    f"coverage (ends {data_end.date()}) - cannot reserve a window that doesn't "
                    "exist in the data yet."
                )
        else:
            resolved_start = data_end - pd.DateOffset(months=holdout_months)
            resolved_end = data_end

        if resolved_start <= data_start:
            raise ValueError(
                f"Dataset too short for the requested holdout: spans {data_start.date()} to "
                f"{data_end.date()}, which leaves no training window before {resolved_start.date()}."
            )

        dataset_version = _dataset_version(symbol, timeframe, df)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT holdout_id FROM holdout_periods "
                "WHERE symbol = ? AND timeframe = ? AND dataset_version = ? AND holdout_start = ?",
                (symbol, timeframe, dataset_version, str(resolved_start.date())),
            ).fetchone()
        if existing is not None:
            # Same data, same split: this IS the already-registered holdout,
            # whether or not it has since been unlocked. Returning it is
            # honest; a fresh row would hide that the split was already used.
            # Never reaches the overlap check below - it isn't a new window.
            logger.info(
                "Reusing already-registered holdout %s for %s %s.",
                existing["holdout_id"], symbol, timeframe,
            )
            return str(existing["holdout_id"])

        self._check_non_overlap(symbol, timeframe, resolved_start, resolved_end, max_overlap_fraction)

        holdout_id = str(uuid.uuid4())
        now = datetime.now().isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO holdout_periods (
                    holdout_id, dataset_version, symbol, timeframe,
                    training_start, training_end, holdout_start, holdout_end,
                    registered_at, registered_by, locked, policy_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    holdout_id, dataset_version, symbol, timeframe,
                    str(data_start.date()), str((resolved_start - pd.Timedelta(days=1)).date()),
                    str(resolved_start.date()), str(resolved_end.date()),
                    now, registered_by, policy_version,
                ),
            )
        return holdout_id

    def _check_non_overlap(
        self,
        symbol: str,
        timeframe: str,
        holdout_start: pd.Timestamp,
        holdout_end: pd.Timestamp,
        max_overlap_fraction: float | None,
    ) -> None:
        """Refuse a new (symbol, timeframe) holdout candidate that overlaps
        an already-evaluated ("consumed") holdout for the same pair by more
        than ``max_overlap_fraction`` of the candidate's own span.

        Only evaluated holdouts count as "consumed" - a holdout that's
        merely registered (and possibly locked) has revealed nothing yet,
        so a candidate overlapping only that one is not a contamination
        risk and is never refused here.

        Args:
            symbol: Instrument to check.
            timeframe: Timeframe to check.
            holdout_start: The new candidate's start.
            holdout_end: The new candidate's end.
            max_overlap_fraction: See register_holdout's own docstring.

        Raises:
            HoldoutOverlapPolicyUndefinedError: Overlaps a consumed holdout
                and ``max_overlap_fraction`` is None.
            HoldoutOverlapExceededError: Overlaps one by more than
                ``max_overlap_fraction``.
        """
        candidate_days = (holdout_end - holdout_start).days
        if candidate_days <= 0:
            return  # degenerate window; register_holdout's own checks already cover this

        with self._connect() as conn:
            consumed_rows = conn.execute(
                "SELECT holdout_start, holdout_end FROM holdout_periods "
                "WHERE symbol = ? AND timeframe = ? AND evaluated_at IS NOT NULL",
                (symbol, timeframe),
            ).fetchall()

        for row in consumed_rows:
            consumed_start = pd.Timestamp(row["holdout_start"])
            consumed_end = pd.Timestamp(row["holdout_end"])
            overlap_start = max(holdout_start, consumed_start)
            overlap_end = min(holdout_end, consumed_end)
            overlap_days = (overlap_end - overlap_start).days
            if overlap_days <= 0:
                continue
            overlap_fraction = overlap_days / candidate_days

            if max_overlap_fraction is None:
                raise HoldoutOverlapPolicyUndefinedError(
                    f"New holdout for {symbol} {timeframe} ({holdout_start.date()} to "
                    f"{holdout_end.date()}) overlaps an already-evaluated holdout "
                    f"({consumed_start.date()} to {consumed_end.date()}) by {overlap_days} day(s) "
                    f"({overlap_fraction:.1%} of the new window's span) - no maximum-overlap "
                    "threshold has been approved yet (HoldoutPolicy.max_overlap_with_consumed_holdout "
                    "is unset), so registration is refused rather than silently allowed. Approve "
                    "an explicit threshold before registering a holdout that overlaps consumed data."
                )
            if overlap_fraction > max_overlap_fraction:
                raise HoldoutOverlapExceededError(
                    f"New holdout for {symbol} {timeframe} ({holdout_start.date()} to "
                    f"{holdout_end.date()}) overlaps an already-evaluated holdout "
                    f"({consumed_start.date()} to {consumed_end.date()}) by {overlap_fraction:.1%} "
                    f"of its own span, exceeding the approved maximum of {max_overlap_fraction:.1%}."
                )

    def metadata(self, holdout_id: str) -> dict[str, Any]:
        """Look up a registered holdout split's metadata.

        Args:
            holdout_id: The split to look up.

        Returns:
            Every stored column as a dict.

        Raises:
            KeyError: If no such holdout_id exists.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM holdout_periods WHERE holdout_id = ?", (holdout_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"No holdout registered with id {holdout_id!r}.")
        return dict(row)

    def training_only(self, df: pd.DataFrame, holdout_id: str) -> pd.DataFrame:
        """The default, always-safe path: rows strictly before the holdout
        window starts. No unlock needed - this is what strategy selection
        should read.

        Args:
            df: The full dataset (or any subset - only rows before the
                holdout start are ever returned, regardless of what's in df).
            holdout_id: Which registered split to apply.

        Returns:
            Training-window rows only.
        """
        meta = self.metadata(holdout_id)
        cutoff = pd.Timestamp(meta["holdout_start"])
        timestamps = pd.to_datetime(df["timestamp"])
        return df[timestamps < cutoff].reset_index(drop=True)

    def unlock_holdout(self, holdout_id: str, *, authorized_by: str, reason: str) -> None:
        """Explicitly, permanently unlock a holdout split for evaluation.

        This is the one deliberate way to reach holdout data - always
        logged with who authorized it and why. Idempotent: unlocking an
        already-unlocked split just re-stamps the reason.

        Args:
            holdout_id: Which registered split to unlock.
            authorized_by: Who authorized this (operator name, or a
                trial_id if the unlock itself was also recorded as a
                Trial Registry entry by the caller).
            reason: Why - e.g. "selection frozen, final evaluation".

        Raises:
            KeyError: If no such holdout_id exists.
        """
        self.metadata(holdout_id)  # raises KeyError if unknown, before writing anything
        now = datetime.now().isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE holdout_periods SET locked = 0, unlocked_at = ?, unlocked_by = ?, unlock_reason = ? "
                "WHERE holdout_id = ?",
                (now, authorized_by, reason, holdout_id),
            )

    def evaluate_against_holdout(self, df: pd.DataFrame, holdout_id: str) -> pd.DataFrame:
        """Return holdout-window rows. Only succeeds after ``unlock_holdout``.

        Bounded on both ends (``holdout_start <= timestamp <= holdout_end``):
        a no-op change for every relative-mode holdout, where ``holdout_end``
        always equals the dataset's own max at registration time, but a real
        correctness requirement for an absolute-date holdout, whose declared
        end can sit strictly before whatever ``df`` currently extends to -
        without the upper bound, this would silently reveal data past the
        holdout's own declared boundary.

        Args:
            df: The full dataset (or any subset).
            holdout_id: Which registered split to apply.

        Returns:
            Holdout-window rows only.

        Raises:
            HoldoutLockedError: If this split hasn't been unlocked.
        """
        meta = self.metadata(holdout_id)
        if meta["locked"]:
            raise HoldoutLockedError(
                f"Holdout {holdout_id} is locked. Call unlock_holdout() first, "
                "with an explicit reason, before evaluating against it."
            )
        holdout_start = pd.Timestamp(meta["holdout_start"])
        holdout_end = pd.Timestamp(meta["holdout_end"])
        timestamps = pd.to_datetime(df["timestamp"])
        return df[(timestamps >= holdout_start) & (timestamps <= holdout_end)].reset_index(drop=True)

    def mark_evaluated(self, holdout_id: str, *, evaluated_by: str) -> None:
        """Record that this holdout's reserved window has now been looked at,
        exactly once. The "exactly once" guarantee for holdout evaluation lives
        here, not in campaign-level code discipline: a second call for the same
        holdout_id raises, whether from a bug, a retry, or a deliberate second
        look.

        Args:
            holdout_id: Which registered split was evaluated.
            evaluated_by: Who/what performed the evaluation (mirrors
                unlock_holdout's authorized_by).

        Raises:
            KeyError: If no such holdout_id exists.
            RuntimeError: If this holdout was already marked evaluated.
        """
        meta = self.metadata(holdout_id)  # raises KeyError if unknown
        if meta["evaluated_at"] is not None:
            raise RuntimeError(
                f"Holdout {holdout_id} was already evaluated at {meta['evaluated_at']} "
                f"by {meta['evaluated_by']!r}. Holdout evaluation happens exactly once."
            )
        now = datetime.now().isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE holdout_periods SET evaluated_at = ?, evaluated_by = ? WHERE holdout_id = ?",
                (now, evaluated_by, holdout_id),
            )
