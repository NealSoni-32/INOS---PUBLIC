"""Authoritative source registry (CEO directive 2026-09-03, §2).

One entry per dataset. NO silent fallback between vendors: a failing source
raises :class:`SourceFailure` (typed), the failure is recorded, and nothing
else is substituted.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from data.market_intel.pit import PITClass


class SourceFailure(RuntimeError):
    """A source could not be retrieved or returned an unusable payload.

    Carries the source id and the concrete reason so a caller records the
    failure rather than silently trying another vendor.
    """

    def __init__(self, source_id: str, reason: str, *, http_status: int | None = None):
        self.source_id = source_id
        self.reason = reason
        self.http_status = http_status
        super().__init__(f"[{source_id}] {reason}" + (f" (HTTP {http_status})" if http_status else ""))


class SchemaDriftError(ValueError):
    """A raw file's header is missing/renamed/re-ordered a CRITICAL column.

    Raised BY THE SCHEMA GUARD BEFORE normalisation, so a renamed price column
    can never become a silent all-``None`` field. Carries the machine-readable
    breakdown (missing / renamed-candidates / reordered / unexpected).
    """

    def __init__(self, source_id: str, detail: str, *, breakdown: dict | None = None):
        self.source_id = source_id
        self.detail = detail
        self.breakdown = breakdown or {}
        super().__init__(f"[{source_id}] SOURCE_SCHEMA_DRIFT: {detail}")


@dataclass(frozen=True)
class Source:
    source_id: str
    name: str
    #: A URL *template* — ``{yyyy}`` ``{mm}`` ``{dd}`` ``{MON}`` ``{DDMMMYYYY}``
    #: ``{DDMMYYYY}`` placeholders are filled per trading date by ``fetch.py``.
    url_template: str
    dataset: str
    fields: tuple[str, ...]
    #: The subset of ``fields`` whose absence / rename makes the file unusable.
    #: The schema guard raises SchemaDriftError (fail-closed) when any of these
    #: is missing from the raw header, BEFORE normalisation runs. Columns in
    #: ``fields`` but not here are optional -> a missing one is only a WARNING.
    critical_fields: tuple[str, ...]
    #: True when the normaliser reads cells by POSITION (participant files):
    #: the guard then also fails on any re-ordering of the known columns.
    positional: bool
    frequency: str                       # "daily" | "on-publish"
    coverage: str                        # human description of available history
    #: What the SOURCE can serve (advertised capability) - NOT what INOS has
    #: ingested. Coverage reporting keeps these strictly apart from the on-disk
    #: ingested range. ISO date, "" if genuinely unknown, "present" for end.
    source_capability_start: str
    source_capability_end: str
    licensing: str
    pit_class: PITClass
    pit_notes: str
    known_revisions: str
    known_gaps: str
    ext: str                             # stored raw file extension
    priority: int                        # 1 = most authoritative
    enabled: bool = True
    notes: str = ""
    #: filled at fetch time, not registration
    retrieval_timestamp: str | None = field(default=None, compare=False)


# --- NSE official archives (host: nsearchives.nseindia.com) -----------------
# Verified reachable without cookie bootstrap on 2026-09-03 (one GET each):
#   F&O bhav (old + UDiFF), CM bhav (UDiFF), participant-wise OI  -> 200
#   www.nseindia.com/api/fiidiiTradeReact                         -> 200 (latest day only)
#   www.nseindia.com homepage                                     -> 403 (not needed)

SOURCE_REGISTRY: dict[str, Source] = {
    "nse_fo_bhav_udiff": Source(
        source_id="nse_fo_bhav_udiff",
        name="NSE F&O Bhavcopy (UDiFF format)",
        url_template="https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{yyyy}{mm}{dd}_F_0000.csv.zip",
        dataset="fo_bhav",
        # the FULL real UDiFF header (verified 2026-08-25 file) so the schema
        # guard treats only genuinely NEW columns as unexpected additions
        fields=(
            "TradDt", "BizDt", "Sgmt", "Src", "FinInstrmTp", "FinInstrmId", "ISIN",
            "TckrSymb", "SctySrs", "XpryDt", "FininstrmActlXpryDt", "StrkPric", "OptnTp",
            "FinInstrmNm", "OpnPric", "HghPric", "LwPric", "ClsPric", "LastPric",
            "PrvsClsgPric", "UndrlygPric", "SttlmPric", "OpnIntrst", "ChngInOpnIntrst",
            "TtlTradgVol", "TtlTrfVal", "TtlNbOfTxsExctd", "SsnId", "NewBrdLotQty",
            "Rmks", "Rsvd1", "Rsvd2", "Rsvd3", "Rsvd4",
        ),
        critical_fields=(
            "TradDt", "FinInstrmTp", "TckrSymb", "XpryDt", "StrkPric", "OptnTp",
            "OpnPric", "HghPric", "LwPric", "ClsPric", "LastPric", "SttlmPric",
            "OpnIntrst", "ChngInOpnIntrst", "TtlTradgVol",
        ),
        positional=False,
        frequency="daily",
        coverage="UDiFF format from ~2024-07 forward (the old fo<DDMMMYYYY>bhav format was retired mid-2024).",
        source_capability_start="2024-07-08",
        source_capability_end="present",
        licensing="NSE public archive. Free for research use; NSE's website terms prohibit redistribution as a data product.",
        pit_class=PITClass.PIT_SAFE_T0_EOD,
        pit_notes="EOD file, published ~18:00-20:00 IST for trading date D; immutable once posted. Usable for a D+1 decision.",
        known_revisions="Rare same-evening re-issue for a market-wide correction; historical files are stable.",
        known_gaps="Trading holidays (no file). Muhurat / special sessions are published normally.",
        ext="zip",
        priority=1,
    ),
    "nse_fo_bhav_legacy": Source(
        source_id="nse_fo_bhav_legacy",
        name="NSE F&O Bhavcopy (legacy fo<DDMMMYYYY>bhav format)",
        url_template="https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{yyyy}/{MON}/fo{DDMMMYYYY}bhav.csv.zip",
        dataset="fo_bhav",
        fields=(
            "INSTRUMENT", "SYMBOL", "EXPIRY_DT", "STRIKE_PR", "OPTION_TYP", "OPEN", "HIGH",
            "LOW", "CLOSE", "SETTLE_PR", "CONTRACTS", "VAL_INLAKH", "OPEN_INT", "CHG_IN_OI", "TIMESTAMP",
        ),
        critical_fields=(
            "INSTRUMENT", "SYMBOL", "EXPIRY_DT", "STRIKE_PR", "OPTION_TYP",
            "OPEN", "HIGH", "LOW", "CLOSE", "SETTLE_PR", "OPEN_INT", "CHG_IN_OI",
            "CONTRACTS", "TIMESTAMP",
        ),
        positional=False,
        frequency="daily",
        coverage="Legacy format, from ~2000 up to ~2024-07 (overlaps a few weeks with UDiFF).",
        source_capability_start="2000-06-12",
        source_capability_end="2024-07-05",
        licensing="NSE public archive; same terms as UDiFF.",
        pit_class=PITClass.PIT_SAFE_T0_EOD,
        pit_notes="EOD file for trading date D; immutable. No UndrlygPric column - basis needs a CM-bhav join for this era.",
        known_revisions="None known for historical files.",
        known_gaps="Trading holidays. STRIKE_PR=0 / OPTION_TYP='XX' marks a futures row.",
        ext="zip",
        priority=1,
    ),
    "nse_cm_bhav_udiff": Source(
        source_id="nse_cm_bhav_udiff",
        name="NSE Cash-Market Bhavcopy (UDiFF format)",
        url_template="https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyy}{mm}{dd}_F_0000.csv.zip",
        dataset="cm_bhav",
        # full real UDiFF CM header (verified 2024-06-03 file); same layout as
        # F&O UDiFF but with Rsvd01..04 rather than Rsvd1..4
        fields=(
            "TradDt", "BizDt", "Sgmt", "Src", "FinInstrmTp", "FinInstrmId", "ISIN",
            "TckrSymb", "SctySrs", "XpryDt", "FininstrmActlXpryDt", "StrkPric", "OptnTp",
            "FinInstrmNm", "OpnPric", "HghPric", "LwPric", "ClsPric", "LastPric",
            "PrvsClsgPric", "UndrlygPric", "SttlmPric", "OpnIntrst", "ChngInOpnIntrst",
            "TtlTradgVol", "TtlTrfVal", "TtlNbOfTxsExctd", "SsnId", "NewBrdLotQty",
            "Rmks", "Rsvd01", "Rsvd02", "Rsvd03", "Rsvd04",
        ),
        critical_fields=("TradDt", "TckrSymb", "SctySrs", "ClsPric"),
        positional=False,
        frequency="daily",
        coverage="UDiFF CM bhavcopy; verified available from at least 2024-06-03 (exact start not established here).",
        source_capability_start="2024-06-03",
        source_capability_end="present",
        licensing="NSE public archive; same terms.",
        pit_class=PITClass.PIT_SAFE_T0_EOD,
        pit_notes="EOD file for trading date D. Used only to source the underlying index/ETF close for basis on legacy-era F&O rows.",
        known_revisions="None known for historical files.",
        known_gaps="Trading holidays.",
        ext="zip",
        priority=2,
    ),
    "nse_cm_bhav_legacy": Source(
        source_id="nse_cm_bhav_legacy",
        name="NSE Cash-Market Bhavcopy (legacy cm<DDMMMYYYY>bhav format)",
        url_template="https://nsearchives.nseindia.com/content/historical/EQUITIES/{yyyy}/{MON}/cm{DDMMMYYYY}bhav.csv.zip",
        dataset="cm_bhav",
        # real legacy CM header verified 2024-06-25 file (trailing comma -> one empty col)
        fields=(
            "SYMBOL", "SERIES", "OPEN", "HIGH", "LOW", "CLOSE", "LAST", "PREVCLOSE",
            "TOTTRDQTY", "TOTTRDVAL", "TIMESTAMP", "TOTALTRADES", "ISIN",
        ),
        critical_fields=("SYMBOL", "SERIES", "CLOSE", "TIMESTAMP"),
        positional=False,
        frequency="daily",
        coverage="Legacy CM bhavcopy; verified 200 for 2020-06-01 and 2024-06-25; 2018 boundary to confirm in Phase 1. 404 from 2024-07-08 (UDiFF-only).",
        source_capability_start="2018-01-01",
        source_capability_end="2024-07-05",
        licensing="NSE public archive; same terms.",
        pit_class=PITClass.PIT_SAFE_T0_EOD,
        pit_notes="EOD file for trading date D; immutable. Supplies the equity underlying close for legacy-era F&O basis.",
        known_revisions="None known for historical files.",
        known_gaps="Trading holidays. SERIES column (EQ / BE / ... plus non-equity series like N3).",
        ext="zip",
        priority=2,
    ),
    "nse_indices_close": Source(
        source_id="nse_indices_close",
        name="NSE Indices Close (ind_close_all)",
        url_template="https://nsearchives.nseindia.com/content/indices/ind_close_all_{DDMMYYYY}.csv",
        dataset="index_close",
        # real header verified 2024-06-25 file
        fields=(
            "Index Name", "Index Date", "Open Index Value", "High Index Value",
            "Low Index Value", "Closing Index Value", "Points Change", "Change(%)",
            "Volume", "Turnover (Rs. Cr.)", "P/E", "P/B", "Div Yield",
        ),
        critical_fields=("Index Name", "Index Date", "Closing Index Value"),
        positional=False,
        frequency="daily",
        coverage="EOD index values for ~117 NSE indices; verified 200 for 2018-01-02 / 2020-06-01 / 2024. Only the 5 F&O-underlying indices are retained by the pipeline.",
        source_capability_start="2018-01-02",   # probed OK; Phase 1 confirms the true earliest
        source_capability_end="present",
        licensing="NSE public archive; same terms.",
        pit_class=PITClass.PIT_SAFE_T0_EOD,     # Phase 1 confirms publication timing; downgrade to PIT_UNCERTAIN if it can't be established
        pit_notes="EOD index close for trading date D. Index Date is DD-MM-YYYY. Some rows carry '-' for open/high/low (derivative/arbitrage indices).",
        known_revisions="None known for historical files.",
        known_gaps="Trading holidays.",
        ext="csv",
        priority=1,
    ),
    "nse_fao_participant_oi": Source(
        source_id="nse_fao_participant_oi",
        name="NSE Participant-wise Open Interest in Equity Derivatives",
        url_template="https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{DDMMYYYY}.csv",
        dataset="participant_oi",
        fields=(
            "Client Type", "Future Index Long", "Future Index Short", "Future Stock Long", "Future Stock Short",
            "Option Index Call Long", "Option Index Put Long", "Option Index Call Short", "Option Index Put Short",
            "Option Stock Call Long", "Option Stock Put Long", "Option Stock Call Short", "Option Stock Put Short",
            "Total Long Contracts", "Total Short Contracts",
        ),
        critical_fields=(
            "Client Type", "Future Index Long", "Future Index Short", "Future Stock Long", "Future Stock Short",
            "Option Index Call Long", "Option Index Put Long", "Option Index Call Short", "Option Index Put Short",
            "Option Stock Call Long", "Option Stock Put Long", "Option Stock Call Short", "Option Stock Put Short",
            "Total Long Contracts", "Total Short Contracts",
        ),
        positional=True,
        frequency="daily",
        coverage="From ~2018 forward. One row each for Client / DII / FII / Pro; a title row carries the 'as on <Mon DD, YYYY>' date.",
        source_capability_start="2018-01-01",
        source_capability_end="present",
        licensing="NSE / NSCCL public archive; same terms.",
        pit_class=PITClass.PIT_SAFE_T0_EOD,
        pit_notes="EOD file for trading date D; this is the FINAL participant OI (not provisional). Immutable once posted.",
        known_revisions="None known.",
        known_gaps="Trading holidays. Column names carry trailing spaces - the parser strips them.",
        ext="csv",
        priority=1,
    ),
    "nse_fao_participant_vol": Source(
        source_id="nse_fao_participant_vol",
        name="NSE Participant-wise Trading Volume in Equity Derivatives",
        url_template="https://nsearchives.nseindia.com/content/nsccl/fao_participant_vol_{DDMMYYYY}.csv",
        dataset="participant_vol",
        fields=(
            "Client Type", "Future Index Long", "Future Index Short", "Future Stock Long", "Future Stock Short",
            "Option Index Call Long", "Option Index Put Long", "Option Index Call Short", "Option Index Put Short",
            "Option Stock Call Long", "Option Stock Put Long", "Option Stock Call Short", "Option Stock Put Short",
            "Total Long Contracts", "Total Short Contracts",
        ),
        critical_fields=(
            "Client Type", "Future Index Long", "Future Index Short", "Future Stock Long", "Future Stock Short",
            "Option Index Call Long", "Option Index Put Long", "Option Index Call Short", "Option Index Put Short",
            "Option Stock Call Long", "Option Stock Put Long", "Option Stock Call Short", "Option Stock Put Short",
            "Total Long Contracts", "Total Short Contracts",
        ),
        positional=True,
        frequency="daily",
        coverage="From ~2018 forward. Same shape as participant_oi but VOLUME (contracts traded), not open positions.",
        source_capability_start="2018-01-01",
        source_capability_end="present",
        licensing="NSE / NSCCL public archive; same terms.",
        pit_class=PITClass.PIT_SAFE_T0_EOD,
        pit_notes="EOD file for trading date D; final.",
        known_revisions="None known.",
        known_gaps="Trading holidays.",
        ext="csv",
        priority=2,
    ),
    "nse_fiidii_cash_latest": Source(
        source_id="nse_fiidii_cash_latest",
        name="NSE FII/DII Cash-Market Provisional Flow (latest day only)",
        url_template="https://www.nseindia.com/api/fiidiiTradeReact",
        dataset="fiidii_cash",
        fields=("date", "category", "buyValue", "sellValue", "netValue"),
        critical_fields=("date", "category", "buyValue", "sellValue", "netValue"),
        positional=False,
        frequency="on-publish",
        coverage="LATEST trading day ONLY. No history via this endpoint. Two rows: 'DII' and 'FII/FPI'. Values in Rs crore.",
        source_capability_start="",
        source_capability_end="present",
        licensing="NSE public JSON API; website terms apply.",
        pit_class=PITClass.PIT_UNCERTAIN,
        pit_notes=(
            "These are PROVISIONAL EOD figures, published ~18:30 IST on D and REVISED to final on D+1. "
            "The value captured on D is a point-in-time estimate; the final value is a distinct observation. "
            "Going forward, a daily capture at retrieval time IS point-in-time clean for the provisional series. "
            "Historical provisional-as-was-known is NOT reconstructable from this endpoint."
        ),
        known_revisions="Provisional -> final at T+1 (typically small; occasionally material).",
        known_gaps=(
            "No historical backfill via this endpoint. Historical FII/DII cash daily requires a separate "
            "source (NSE monthly report archives / BSE) - registered as a KNOWN GAP, not silently substituted."
        ),
        ext="json",
        priority=1,
    ),
}


def get_source(source_id: str) -> Source:
    try:
        return SOURCE_REGISTRY[source_id]
    except KeyError:
        raise SourceFailure(source_id, "not in SOURCE_REGISTRY") from None


def registry_as_records() -> list[dict]:
    """The registry as plain dicts, for the machine-readable report."""
    out = []
    for s in SOURCE_REGISTRY.values():
        out.append({
            "source_id": s.source_id, "name": s.name, "url_template": s.url_template,
            "dataset": s.dataset, "fields": list(s.fields),
            "critical_fields": list(s.critical_fields), "positional": s.positional,
            "frequency": s.frequency, "coverage": s.coverage,
            "source_capability_start": s.source_capability_start,
            "source_capability_end": s.source_capability_end,
            "licensing": s.licensing, "pit_class": s.pit_class.value,
            "pit_notes": s.pit_notes, "known_revisions": s.known_revisions,
            "known_gaps": s.known_gaps, "ext": s.ext, "priority": s.priority, "enabled": s.enabled,
        })
    return out
