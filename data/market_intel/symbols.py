"""Deterministic F&O underlying identity (CEO approval O3, 2026-09-03).

A hand-curated historical alias table - NOT a security master, NO price
adjustment. Rules (frozen):
  * mapping is deterministic and date-scoped ([effective_from, effective_to));
  * every alias carries provenance (a ``note``);
  * an UNKNOWN symbol is passed through UNCHANGED and reported (never guessed,
    never silently mapped);
  * a demerger/merger mints a NEW canonical id from the event date - it is a
    different underlying, not backfilled onto the parent;
  * if a real historical identity CONFLICT is found (same symbol, overlapping
    windows, different canonical ids), raise - do not expand the architecture.

The alias CSV lives at data/market_intel/reference/underlying_aliases.csv and is
git-tracked. It starts near-empty; rows are added as Phase 3/4 backfill surfaces
real renames in 2018->present.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from data.market_intel import PIPELINE_ROOT

ALIAS_CSV: Path = PIPELINE_ROOT / "reference" / "underlying_aliases.csv"

#: Index F&O underlyings -> the exact "Index Name" in ind_close_all. The F&O
#: index universe is era-dependent (FINNIFTY launched 2021, MIDCPNIFTY 2022,
#: NIFTYNXT50 later; 2018 traded a different set entirely - NIFTYIT/
#: NIFTYINFRA/NIFTYPSE/NIFTYCPSE/NIFTYMID50, none of which existed as F&O
#: underlyings by 2024). The 2024 set is verified against the 2024-06-25
#: file; the 2018 entries are verified against the real 2018-01-02 file
#: (found via the Phase 4 Stage A backfill - normalize_index_close was
#: silently dropping every one of these as "not an F&O underlying index",
#: which was true in 2024 but not in 2018).
#:
#: FTSE100 is a real 2018 F&O underlying (a licensed foreign-index product)
#: but is DELIBERATELY left unmapped: NSE's own ind_close_all never carries
#: an FTSE-100 row (confirmed absent from the raw 2018-01-02 file) - its
#: close is a London Stock Exchange value NSE does not republish here. There
#: is no NSE-native source for it; a permanent, structural join miss, not a
#: bug - the same "left None, not guessed" rule already applied to every
#: other missing-source join in this module.
INDEX_UNDERLYING_TO_NAME: dict[str, str] = {
    "NIFTY": "Nifty 50",
    "BANKNIFTY": "Nifty Bank",
    "FINNIFTY": "Nifty Financial Services",
    "MIDCPNIFTY": "Nifty Midcap Select",
    "NIFTYNXT50": "Nifty Next 50",
    "NIFTYIT": "Nifty IT",
    "NIFTYINFRA": "Nifty Infrastructure",
    "NIFTYPSE": "Nifty PSE",
    "NIFTYCPSE": "Nifty CPSE",
    "NIFTYMID50": "Nifty Midcap 50",
}
INDEX_NAME_TO_UNDERLYING: dict[str, str] = {v: k for k, v in INDEX_UNDERLYING_TO_NAME.items()}


class SymbolIdentityConflict(RuntimeError):
    """Two alias rows claim the same symbol on the same date with different ids."""


@dataclass(frozen=True)
class Alias:
    alias_symbol: str
    canonical_id: str
    effective_from: date
    effective_to: date | None      # None == open-ended
    kind: str                      # rename | demerger | merger
    note: str


def _parse_date(s: str) -> date | None:
    s = s.strip()
    return date.fromisoformat(s) if s and s.lower() not in ("none", "-", "") else None


def load_aliases(path: Path | None = None) -> list[Alias]:
    p = path or ALIAS_CSV
    if not p.exists():
        return []
    out: list[Alias] = []
    with p.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if not row.get("alias_symbol", "").strip() or row["alias_symbol"].lstrip().startswith("#"):
                continue
            out.append(Alias(
                alias_symbol=row["alias_symbol"].strip().upper(),
                canonical_id=row["canonical_id"].strip().upper(),
                effective_from=_parse_date(row["effective_from"]) or date(1900, 1, 1),
                effective_to=_parse_date(row.get("effective_to", "")),
                kind=row.get("kind", "rename").strip(),
                note=row.get("note", "").strip(),
            ))
    # conflict check: same alias_symbol, overlapping windows, different canonical_id
    by_sym: dict[str, list[Alias]] = {}
    for a in out:
        by_sym.setdefault(a.alias_symbol, []).append(a)
    for sym, rows in by_sym.items():
        rows = sorted(rows, key=lambda a: a.effective_from)
        for x, y in zip(rows, rows[1:]):
            x_end = x.effective_to or date(9999, 12, 31)
            if y.effective_from < x_end and x.canonical_id != y.canonical_id:
                raise SymbolIdentityConflict(
                    f"alias {sym!r}: [{x.effective_from}..{x_end}) -> {x.canonical_id} overlaps "
                    f"[{y.effective_from}..] -> {y.canonical_id}. Escalate; do not auto-resolve."
                )
    return out


class SymbolResolver:
    """`resolve(symbol, trade_date) -> (underlying_id, mapped: bool)`.
    `mapped` is False when the symbol had no alias row (passed through unchanged
    and worth reporting)."""

    def __init__(self, aliases: list[Alias] | None = None):
        self._aliases = aliases if aliases is not None else load_aliases()
        self._unknown: set[str] = set()

    def resolve(self, symbol: str, trade_date: date) -> tuple[str, bool]:
        s = str(symbol).strip().upper()
        for a in self._aliases:
            if a.alias_symbol == s and a.effective_from <= trade_date and (
                a.effective_to is None or trade_date < a.effective_to
            ):
                return a.canonical_id, True
        self._unknown.add(s)
        return s, False

    @property
    def unmapped_symbols(self) -> list[str]:
        return sorted(self._unknown)
