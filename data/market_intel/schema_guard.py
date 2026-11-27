"""Structural header validation BEFORE normalisation (D1 remediation).

The normalisers read named CSV columns (or, for participant files, positional
cells). A renamed/removed/re-ordered CRITICAL column used to become a silent
all-``None`` field with a VALID-looking QC report. This module closes that:

  * :func:`assert_schema` raises :class:`SchemaDriftError` (fail-closed) the
    moment a critical column is missing / renamed / re-ordered, so nothing
    downstream ever sees a half-parsed file.
  * :func:`schema_qc` produces a machine-readable :class:`QCReport` for the same
    check, with an explicit ``source_schema_drift`` finding.

Distinguishes: missing-required, renamed-candidate (required gone + unexpected
present), reordered (positional sources only), unexpected-addition (a new NSE
column - informational), optional-missing. NO fuzzy name mapping, NO column
substitution.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field

from data.market_intel.quality import QCReport, QCStatus
from data.market_intel.sources import SchemaDriftError, Source, get_source


@dataclass
class SchemaCheck:
    source_id: str
    status: QCStatus                         # VALID / WARNING / INVALID
    header: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    renamed_candidates: list[str] = field(default_factory=list)  # unexpected cols present while required ones are gone
    reordered: bool = False
    unexpected_additions: list[str] = field(default_factory=list)
    missing_optional: list[str] = field(default_factory=list)

    @property
    def detail(self) -> str:
        bits = []
        if self.missing_required:
            bits.append(f"missing required {self.missing_required}")
        if self.renamed_candidates:
            bits.append(f"possible rename -> unexpected {self.renamed_candidates}")
        if self.reordered:
            bits.append("critical columns re-ordered (positional parser)")
        if self.unexpected_additions:
            bits.append(f"new source column(s) {self.unexpected_additions}")
        if self.missing_optional:
            bits.append(f"missing optional {self.missing_optional}")
        return "; ".join(bits) or "canonical header"

    @property
    def breakdown(self) -> dict:
        return {
            "missing_required": self.missing_required,
            "renamed_candidates": self.renamed_candidates,
            "reordered": self.reordered,
            "unexpected_additions": self.unexpected_additions,
            "missing_optional": self.missing_optional,
        }


# --- raw header extraction ------------------------------------------

def _first_nonempty_line(text: str, skip: int = 0) -> str:
    seen = 0
    for ln in text.splitlines():
        if not ln.strip():
            continue
        if seen < skip:
            seen += 1
            continue
        return ln
    return ""


def participant_header_skip(source_id: str, text: str) -> int:
    """Some vintages of the participant OI/VOL files carry a leading title row
    ('...Participant wise Open Interest/Trading Volume... as on <date>'),
    others (observed starting mid-2018, non-monotonically - it is NOT a clean
    date cutoff) start directly with the 'Client Type' header. Detect the
    layout per-file from its own first line - never assume a fixed skip
    count, and never guess when neither known pattern matches (fail-closed:
    an unrecognised first line is a schema drift, not a skip=0/1 coin flip)."""
    first = _first_nonempty_line(text, skip=0)
    if "participant wise" in first.lower():
        return 1
    first_cell = _split_csv_line(first)[0].strip() if first else ""
    if first_cell == "Client Type":
        return 0
    raise SchemaDriftError(source_id, f"unrecognised participant file layout - first line is "
                                      f"neither a title row nor a 'Client Type' header: {first!r}")


def raw_header(source: Source, data: bytes) -> list[str]:
    """The column names as they appear in the raw payload."""
    if source.ext == "zip":
        z = zipfile.ZipFile(io.BytesIO(data))
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise SchemaDriftError(source.source_id, f"expected one .csv in the archive, found {names}")
        text = z.read(names[0]).decode("utf-8", "replace")
        line = _first_nonempty_line(text)
    elif source.ext == "json":
        payload = json.loads(data)
        if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
            raise SchemaDriftError(source.source_id, "JSON payload is not a non-empty list of objects")
        return list(payload[0].keys())
    else:  # csv - participant files sometimes carry a title row first (see participant_header_skip)
        text = data.decode("utf-8", "replace")
        skip = participant_header_skip(source.source_id, text) if source.positional else 0
        line = _first_nonempty_line(text, skip=skip)
    return [c.strip() for c in _split_csv_line(line)]


def _split_csv_line(line: str) -> list[str]:
    import csv
    return next(csv.reader([line]), [])


# --- the check ----------------------------------------------------

def check_headers(source: Source, header: list[str]) -> SchemaCheck:
    hset = {h.strip() for h in header}
    known = set(source.fields)
    critical = set(source.critical_fields)
    optional = known - critical

    missing_required = [c for c in source.critical_fields if c not in hset]
    missing_optional = [o for o in source.fields if o in optional and o not in hset]
    unexpected = [h for h in header if h.strip() and h.strip() not in known]

    reordered = False
    if source.positional and not missing_required:
        # the known columns must appear in the registry's declared order
        seen_known = [h.strip() for h in header if h.strip() in known]
        expected_known = [f for f in source.fields if f in hset]
        reordered = seen_known != expected_known

    renamed_candidates = list(unexpected) if missing_required else []

    if missing_required or reordered:
        status = QCStatus.INVALID
    elif unexpected or missing_optional:
        status = QCStatus.WARNING
    else:
        status = QCStatus.VALID

    return SchemaCheck(
        source_id=source.source_id, status=status, header=list(header),
        missing_required=missing_required, renamed_candidates=renamed_candidates,
        reordered=reordered,
        unexpected_additions=[u for u in unexpected if not missing_required],
        missing_optional=missing_optional,
    )


def assert_schema(source_id: str, data: bytes) -> SchemaCheck:
    """Fail-closed guard: raise :class:`SchemaDriftError` on any INVALID header
    (missing/renamed required column, or re-ordered positional columns).
    Returns the :class:`SchemaCheck` (possibly WARNING) when usable."""
    source = get_source(source_id)
    chk = check_headers(source, raw_header(source, data))
    if chk.status == QCStatus.INVALID:
        raise SchemaDriftError(source_id, chk.detail, breakdown=chk.breakdown)
    return chk


def schema_qc(source_id: str, data: bytes) -> QCReport:
    """Machine-readable form of the guard for the QC report bundle."""
    rep = QCReport(f"{source_id}:schema")
    source = get_source(source_id)
    try:
        chk = check_headers(source, raw_header(source, data))
    except SchemaDriftError as exc:
        rep.add("source_schema_drift", QCStatus.INVALID, str(exc), 1)
        return rep
    rep.add("source_schema_drift", chk.status, chk.detail,
            len(chk.missing_required) + len(chk.renamed_candidates) + (1 if chk.reordered else 0),
            chk.missing_required + chk.renamed_candidates)
    return rep
