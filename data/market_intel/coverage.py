"""SOURCE_CAPABILITY vs INGESTED_COVERAGE (directive P1 remediation).

The registry advertises what each NSE source *can* serve (e.g. participant OI
from ~2018). That is NOT what INOS has on disk. This module reports both, side
by side, straight from the raw store - so a report can never present a
capability range as ingested history.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from data.market_intel.raw_store import RawStore
from data.market_intel.sources import SOURCE_REGISTRY


@dataclass
class CoverageRow:
    source_id: str
    dataset: str
    pit_class: str
    # what the SOURCE can serve
    source_capability_start: str
    source_capability_end: str
    # what INOS has actually fetched and stored
    ingested_start: str | None
    ingested_end: str | None
    ingested_session_count: int
    ingested_keys: list[str]
    note: str = ""


def _fmt_key(source_id: str, key: str) -> str:
    """Date-keyed sources use YYYYMMDD; the FII/DII latest endpoint keys by the
    retrieval instant (YYYYMMDDTHHMMSSZ) - keep it verbatim, it is not a
    trading date."""
    if len(key) == 8 and key.isdigit():
        return f"{key[:4]}-{key[4:6]}-{key[6:]}"
    return key


def coverage_report(store: RawStore | None = None) -> list[dict]:
    store = store or RawStore()
    rows: list[dict] = []
    for sid, s in SOURCE_REGISTRY.items():
        keys = store.list_keys(sid, s.ext)
        first = _fmt_key(sid, keys[0]) if keys else None
        last = _fmt_key(sid, keys[-1]) if keys else None
        note = ""
        if sid == "nse_fiidii_cash_latest":
            note = ("latest-day-only endpoint; keys are RETRIEVAL instants, not trading "
                    "dates; no as-was-known history is obtainable here")
        elif not keys:
            note = "registered source, NOTHING ingested yet"
        rows.append(asdict(CoverageRow(
            source_id=sid, dataset=s.dataset, pit_class=s.pit_class.value,
            source_capability_start=s.source_capability_start or "unknown",
            source_capability_end=s.source_capability_end or "unknown",
            ingested_start=first, ingested_end=last,
            ingested_session_count=len(keys), ingested_keys=keys, note=note,
        )))
    return rows


def format_coverage_table(rows: list[dict] | None = None) -> str:
    rows = rows if rows is not None else coverage_report()
    out = ["source_id                | capability            | ingested                | sessions",
           "-" * 92]
    for r in rows:
        cap = f"{r['source_capability_start']}..{r['source_capability_end']}"
        ing = (f"{r['ingested_start']}..{r['ingested_end']}"
               if r["ingested_start"] else "(none)")
        out.append(f"{r['source_id']:<24} | {cap:<21} | {ing:<23} | {r['ingested_session_count']}")
    return "\n".join(out)
