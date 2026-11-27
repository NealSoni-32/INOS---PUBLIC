"""Warehouse-level holdout seal (CEO directive 2026-09-10, Step 2).

Three windows, enforced in code on every row-returning read in
``warehouse.py`` BEFORE the seal-relevant data leaves the module:

  2018-01-01 .. 2023-12-31   OPEN      research, unrestricted.
  2024-01-01 .. 2026-07-31   RESERVED  readable, but every read that touches
                             it is LABELLED. Positioning data is clean here;
                             price was seen during Epoch B selection, so any
                             price-derived feature over this window is
                             training-contaminated and must be treated as
                             such.
  2026-08-01 .. forward      SEALED    a read requires a HoldoutAuthorization
                             naming exactly ONE strategy and a human. No
                             authorization -> refused. A blank / "all" /
                             multi-strategy request -> refused at
                             construction (batch unlock fails closed).

Every attempt - granted or refused - is appended as one JSON line to
``<warehouse_root>/_holdout_access.log`` and emitted through ``logging``.
This module has no interactive prompt: "human authorization" is the caller
deliberately constructing a HoldoutAuthorization and passing it to the
Warehouse. A process cannot reach sealed rows without that explicit act.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

OPEN_START = date(2018, 1, 1)
OPEN_END = date(2023, 12, 31)
RESERVED_START = date(2024, 1, 1)
RESERVED_END = date(2026, 7, 31)
SEALED_START = date(2026, 8, 1)

RESERVED_LABEL = (
    "RESERVED partition (2024-01-01..2026-07-31): participant/OI data is "
    "PIT-clean, but price over this window was seen during Epoch B selection "
    "- price-derived features here are training-contaminated."
)

ACCESS_LOG_NAME = "_holdout_access.log"

_BLANKET = {"", "*", "all", "any", "batch", "everything", "none"}


class HoldoutSealError(RuntimeError):
    """A read touched the SEALED window without a valid single-strategy
    HoldoutAuthorization. The read is refused; nothing is returned."""


@dataclass(frozen=True)
class HoldoutAuthorization:
    """Deliberate, logged permission to read SEALED (>= 2026-08-01) warehouse
    rows for exactly one named strategy. Constructing this is the code-level
    equivalent of a human unsealing the holdout for that strategy.

    Fails closed at construction: a blank, wildcard, or multi-strategy value
    raises ValueError - there is no way to build a "unlock everything" token.
    """

    strategy: str
    authorized_by: str
    reason: str = ""

    def __post_init__(self) -> None:
        s = (self.strategy or "").strip()
        if not s or s.lower() in _BLANKET:
            raise ValueError(f"HoldoutAuthorization.strategy must name ONE real strategy, got {self.strategy!r}")
        if any(ch in s for ch in ",;|/ \t\n") or "*" in s:
            raise ValueError(
                f"HoldoutAuthorization.strategy must be a single strategy name, not a list/pattern: {self.strategy!r}"
            )
        if not (self.authorized_by or "").strip():
            raise ValueError("HoldoutAuthorization.authorized_by must name the human granting access")


def _as_date(v) -> date:
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v)[:10])


def classify_range(start, end) -> set[str]:
    """Which windows {OPEN, RESERVED, SEALED} a [start, end] date span
    overlaps. An unbounded end (None) is treated as 'forward' -> includes
    SEALED."""
    s = _as_date(start) if start is not None else OPEN_START
    e = _as_date(end) if end is not None else date(9999, 12, 31)
    hit: set[str] = set()
    if s <= OPEN_END and e >= OPEN_START:
        hit.add("OPEN")
    if s <= RESERVED_END and e >= RESERVED_START:
        hit.add("RESERVED")
    if e >= SEALED_START:
        hit.add("SEALED")
    return hit


def _log_attempt(root: Path, record: dict) -> None:
    record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / ACCESS_LOG_NAME).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError:  # never let logging failure change the access decision
        logger.exception("could not append to %s", ACCESS_LOG_NAME)
    if record["decision"] == "REFUSED":
        logger.warning("holdout seal REFUSED: %s", record)
    else:
        logger.info("holdout seal %s: %s", record["decision"], record)


def enforce(start, end, *, context: str, root: Path,
            authorization: HoldoutAuthorization | None = None) -> list[str]:
    """Gate one warehouse read. Returns the list of labels the caller must
    attach to the result (empty if none). Raises HoldoutSealError if the
    read touches SEALED without a valid authorization. Always logs.
    """
    windows = classify_range(start, end)
    labels: list[str] = [RESERVED_LABEL] if "RESERVED" in windows else []

    base = {
        "context": context,
        "start": str(start),
        "end": str(end),
        "windows": sorted(windows),
        "strategy": getattr(authorization, "strategy", None),
        "authorized_by": getattr(authorization, "authorized_by", None),
    }

    if "SEALED" in windows:
        if authorization is None:
            _log_attempt(root, {**base, "decision": "REFUSED", "why": "no HoldoutAuthorization"})
            raise HoldoutSealError(
                f"{context}: read spans the SEALED holdout window (>= {SEALED_START.isoformat()}). "
                f"A read here requires a HoldoutAuthorization naming one strategy and a human. Refused."
            )
        _log_attempt(root, {**base, "decision": "GRANTED", "reason": authorization.reason})
        return labels

    _log_attempt(root, {**base, "decision": "GRANTED-OPEN" if not labels else "GRANTED-RESERVED"})
    return labels
