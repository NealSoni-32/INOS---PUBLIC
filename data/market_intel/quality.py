"""Quality-control framework (CEO directive 2026-09-03, §5).

Produces a machine-readable report. Every check yields a status in
{VALID, WARNING, INVALID, PIT_UNCERTAIN, SOURCE_UNAVAILABLE}. Nothing is
silently repaired - a check reports, it never mutates a value.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from enum import Enum


class QCStatus(str, Enum):
    VALID = "VALID"
    WARNING = "WARNING"
    INVALID = "INVALID"
    PIT_UNCERTAIN = "PIT_UNCERTAIN"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"


_SEVERITY = {
    QCStatus.VALID: 0, QCStatus.PIT_UNCERTAIN: 1, QCStatus.WARNING: 2,
    QCStatus.SOURCE_UNAVAILABLE: 3, QCStatus.INVALID: 4,
}


@dataclass
class QCFinding:
    check: str
    status: QCStatus
    detail: str
    count: int = 0
    sample: list = field(default_factory=list)


@dataclass
class QCReport:
    dataset: str
    findings: list[QCFinding] = field(default_factory=list)

    @property
    def overall(self) -> QCStatus:
        if not self.findings:
            return QCStatus.VALID
        return max((f.status for f in self.findings), key=lambda s: _SEVERITY[s])

    def add(self, check, status, detail, count=0, sample=None):
        self.findings.append(QCFinding(check, QCStatus(status), detail, count, list(sample or [])[:5]))

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset, "overall": self.overall.value,
            "findings": [
                {**asdict(f), "status": f.status.value} for f in self.findings
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


# --- generic helpers -------------------------------------------------

def _dupe_keys(records: list[dict], key_fields: tuple[str, ...]) -> list[tuple]:
    seen, dupes = set(), []
    for r in records:
        k = tuple(r.get(f) for f in key_fields)
        if k in seen:
            dupes.append(k)
        seen.add(k)
    return dupes


def _trading_day_gaps(dates: list) -> list[str]:
    """Weekday gaps of >1 business day between consecutive observed dates
    (does not know NSE holidays - a real gap here is 'investigate', not
    necessarily 'INVALID'). Accepts ``date`` objects or ISO-8601 strings
    (the normalised records carry ISO strings via ``as_record``)."""
    ds = sorted({d if isinstance(d, date) else date.fromisoformat(str(d)) for d in dates})
    gaps = []
    for a, b in zip(ds, ds[1:]):
        step = a + timedelta(days=1)
        missing = 0
        while step < b:
            if step.weekday() < 5:
                missing += 1
            step += timedelta(days=1)
        if missing >= 1:
            gaps.append(f"{a.isoformat()} -> {b.isoformat()} ({missing} weekday(s) with no data)")
    return gaps


# --- F&O bhav QC ---------------------------------------------------

def qc_fo_bhav(records: list[dict], normalize_result=None) -> QCReport:
    rep = QCReport("fo_bhav")
    if not records:
        rep.add("non_empty", QCStatus.SOURCE_UNAVAILABLE, "no normalised rows", 0)
        return rep

    if normalize_result is not None and normalize_result.n_dropped:
        frac = normalize_result.n_dropped / max(normalize_result.n_input_rows, 1)
        rep.add("parse_drop_rate",
                QCStatus.WARNING if frac < 0.02 else QCStatus.INVALID,
                f"{normalize_result.n_dropped}/{normalize_result.n_input_rows} rows unparseable "
                f"({frac:.2%}); reasons={normalize_result.drop_reasons}", normalize_result.n_dropped)

    dupes = _dupe_keys(records, ("trade_date", "contract_key"))
    rep.add("duplicate_rows",
            QCStatus.VALID if not dupes else QCStatus.INVALID,
            f"{len(dupes)} duplicate (trade_date, contract_key) rows", len(dupes), dupes)

    bad_ohlc, neg, zero_close, bad_expiry, oi_neg, untraded = [], [], [], [], [], []
    settle_mark, unknown_roll = [], []
    for r in records:
        o, h, l, c = r["open"], r["high"], r["low"], r["close"]
        last, settle = r.get("last"), r.get("settle")
        vol = r["volume_contracts"] or 0
        # untraded contract: NSE reports OHL = 0 (or blank) with a model/
        # settlement close. Not an error - informational, excluded from the
        # traded-range test.
        if vol == 0 and (o or 0) == 0 and (h or 0) == 0 and (l or 0) == 0:
            untraded.append(r["contract_key"])
        elif vol > 0 and None not in (o, h, l):
            traded_range_ok = l <= o <= h and l <= h
            last_ok = last is None or (l <= last <= h)
            if not traded_range_ok or not last_ok:
                bad_ohlc.append(r["contract_key"])           # the TRADED prices are internally inconsistent
            elif c is not None and not (l <= c <= h):
                # close outside the traded range. NSE sets ClsPric = SttlmPric
                # (a computed daily settlement, not a traded price) for illiquid
                # far-month futures - legitimately outside [low, high].
                if settle is not None and abs(c - settle) < 1e-6:
                    settle_mark.append(r["contract_key"])
                else:
                    bad_ohlc.append(r["contract_key"])       # outside range AND not the settlement mark
        for fld in ("volume_contracts", "volume_value"):
            if r[fld] is not None and r[fld] < 0:
                neg.append((r["contract_key"], fld))
        if r["open_interest"] is not None and r["open_interest"] < 0:
            oi_neg.append(r["contract_key"])
        if c == 0.0 and vol > 0:
            zero_close.append(r["contract_key"])
        if r["expiry"] < r["trade_date"]:
            bad_expiry.append(r["contract_key"])
        if not r.get("is_option", False) and r.get("roll_position") == "unknown":
            unknown_roll.append(r["contract_key"])

    # Severity scales with prevalence: a handful of genuinely inconsistent
    # traded rows in ~30k is WARNING ("investigate these contracts"); a material
    # fraction is INVALID ("do not trust this file"). Rows are listed unaltered.
    ohlc_frac = len(bad_ohlc) / max(len(records), 1)
    rep.add("impossible_ohlc",
            QCStatus.VALID if not bad_ohlc else (QCStatus.WARNING if ohlc_frac < 0.001 else QCStatus.INVALID),
            f"{len(bad_ohlc)} TRADED rows ({ohlc_frac:.3%}) with an internally inconsistent traded range "
            f"(low>high, open/last outside [low,high], or close outside [low,high] and != settlement)",
            len(bad_ohlc), bad_ohlc)
    rep.add("close_is_settlement_mark",
            QCStatus.VALID,
            f"{len(settle_mark)} traded rows whose close == settlement price and lies outside [low, high] - "
            f"NSE's daily-settlement convention for illiquid far-month futures, NOT corruption; values untouched",
            len(settle_mark), settle_mark)
    rep.add("unknown_roll_position",
            QCStatus.VALID if not unknown_roll else QCStatus.WARNING,
            f"{len(unknown_roll)} futures rows whose roll position could not be classified "
            f"(expiry not among the file's live futures expiries for that underlying/date) - "
            f"excluded from front-month-OI-share buckets, not dropped",
            len(unknown_roll), unknown_roll)
    frac_untraded = len(untraded) / max(len(records), 1)
    rep.add("untraded_contracts",
            QCStatus.VALID if frac_untraded < 0.85 else QCStatus.WARNING,
            f"{len(untraded)} rows ({frac_untraded:.0%}) are untraded (OHL=0, vol=0) - normal for illiquid options; "
            f"their 'close' is a model/settlement mark", len(untraded))
    rep.add("negative_volume", QCStatus.VALID if not neg else QCStatus.INVALID,
            f"{len(neg)} negative volume/turnover cells", len(neg), neg)
    rep.add("negative_oi", QCStatus.VALID if not oi_neg else QCStatus.INVALID,
            f"{len(oi_neg)} negative open_interest values", len(oi_neg), oi_neg)
    rep.add("suspicious_zero_close", QCStatus.VALID if not zero_close else QCStatus.WARNING,
            f"{len(zero_close)} rows with close==0 but volume>0", len(zero_close), zero_close)
    rep.add("expiry_before_trade_date", QCStatus.VALID if not bad_expiry else QCStatus.INVALID,
            f"{len(bad_expiry)} rows whose expiry precedes the trade date", len(bad_expiry), bad_expiry)

    # OI discontinuity: change_in_oi should reconcile day-over-day for a contract
    by_ck: dict[str, list[dict]] = {}
    for r in records:
        by_ck.setdefault(r["contract_key"], []).append(r)
    oi_mismatch = []
    for ck, rows in by_ck.items():
        rows = sorted(rows, key=lambda x: x["trade_date"])
        for a, b in zip(rows, rows[1:]):
            if None in (a["open_interest"], b["open_interest"], b["change_in_oi"]):
                continue
            if abs((b["open_interest"] - a["open_interest"]) - b["change_in_oi"]) > 1:
                oi_mismatch.append((ck, a["trade_date"], b["trade_date"]))
    rep.add("oi_change_reconciliation",
            QCStatus.VALID if not oi_mismatch else QCStatus.WARNING,
            f"{len(oi_mismatch)} contract-days where OI[t]-OI[t-1] != change_in_oi[t]",
            len(oi_mismatch), oi_mismatch)

    gaps = _trading_day_gaps([r["trade_date"] for r in records])
    rep.add("session_gaps", QCStatus.VALID if not gaps else QCStatus.WARNING,
            f"{len(gaps)} weekday gap(s) between observed trade dates (holidays not modelled)", len(gaps), gaps)

    pit = {r["src_pit_class"] for r in records}
    rep.add("pit_class", QCStatus.PIT_UNCERTAIN if "PIT_UNCERTAIN" in pit or "PIT_UNKNOWN" in pit else QCStatus.VALID,
            f"pit classes present: {sorted(pit)}")
    return rep


# --- participant QC ----------------------------------------------

def qc_participant(records: list[dict]) -> QCReport:
    rep = QCReport("participant_oi_vol")
    if not records:
        rep.add("non_empty", QCStatus.SOURCE_UNAVAILABLE, "no rows", 0)
        return rep
    dupes = _dupe_keys(records, ("trade_date", "participant", "measure"))
    rep.add("duplicate_rows", QCStatus.VALID if not dupes else QCStatus.INVALID,
            f"{len(dupes)} duplicate (trade_date, participant, measure)", len(dupes), dupes)
    neg, tot_mismatch, missing_part = [], [], []
    by_date_measure: dict[tuple, set] = {}
    for r in records:
        by_date_measure.setdefault((r["trade_date"], r["measure"]), set()).add(r["participant"])
        longs = [r[k] for k in r if k.endswith("_long") and k != "total_long"]
        shorts = [r[k] for k in r if k.endswith("_short") and k != "total_short"]
        if any((v is not None and v < 0) for v in [*longs, *shorts, r["total_long"], r["total_short"]]):
            neg.append((r["trade_date"], r["participant"]))
        if r["total_long"] is not None and abs(sum(v for v in longs if v is not None) - r["total_long"]) > 1:
            tot_mismatch.append((r["trade_date"], r["participant"], "long"))
        if r["total_short"] is not None and abs(sum(v for v in shorts if v is not None) - r["total_short"]) > 1:
            tot_mismatch.append((r["trade_date"], r["participant"], "short"))
    for (td, measure), parts in by_date_measure.items():
        if not {"Client", "DII", "FII", "Pro"} <= {p for p in parts}:
            missing_part.append((td, measure, sorted(parts)))
    rep.add("negative_values", QCStatus.VALID if not neg else QCStatus.INVALID,
            f"{len(neg)} participant-days with a negative long/short", len(neg), neg)
    rep.add("total_reconciliation", QCStatus.VALID if not tot_mismatch else QCStatus.WARNING,
            f"{len(tot_mismatch)} participant-days where component longs/shorts != stated total",
            len(tot_mismatch), tot_mismatch)
    rep.add("all_four_participants_present", QCStatus.VALID if not missing_part else QCStatus.WARNING,
            f"{len(missing_part)} (date, measure) missing one of Client/DII/FII/Pro", len(missing_part), missing_part)
    gaps = _trading_day_gaps([r["trade_date"] for r in records])
    rep.add("session_gaps", QCStatus.VALID if not gaps else QCStatus.WARNING,
            f"{len(gaps)} weekday gap(s) (holidays not modelled)", len(gaps), gaps)
    return rep


# --- FII/DII QC ------------------------------------------------

def qc_fiidii_cash(records: list[dict]) -> QCReport:
    rep = QCReport("fiidii_cash")
    if not records:
        rep.add("non_empty", QCStatus.SOURCE_UNAVAILABLE, "no rows", 0)
        return rep
    dupes = _dupe_keys(records, ("trade_date", "category", "src_retrieved_at"))
    rep.add("duplicate_rows", QCStatus.VALID if not dupes else QCStatus.INVALID,
            f"{len(dupes)} duplicate (trade_date, category, retrieved_at)", len(dupes), dupes)
    net_mismatch = []
    for r in records:
        if abs((r["buy_value_cr"] - r["sell_value_cr"]) - r["net_value_cr"]) > 0.5:
            net_mismatch.append((r["trade_date"], r["category"]))
    rep.add("net_reconciliation", QCStatus.VALID if not net_mismatch else QCStatus.WARNING,
            f"{len(net_mismatch)} rows where buy-sell != net (>Rs0.5cr)", len(net_mismatch), net_mismatch)
    if all(r["provisional"] for r in records):
        rep.add("pit_class", QCStatus.PIT_UNCERTAIN,
                "all rows are PROVISIONAL FII/DII cash figures (revised to final at T+1); "
                "each capture is point-in-time as-known, the final value is a distinct observation")
    return rep


# --- CM close (equity underlying) QC ------------------------------

def qc_cm_close(records: list[dict]) -> QCReport:
    rep = QCReport("cm_close")
    if not records:
        rep.add("non_empty", QCStatus.SOURCE_UNAVAILABLE, "no rows", 0)
        return rep
    dupes = _dupe_keys(records, ("trade_date", "ticker", "series"))
    rep.add("duplicate_rows", QCStatus.VALID if not dupes else QCStatus.INVALID,
            f"{len(dupes)} duplicate (trade_date, ticker, series)", len(dupes), dupes)
    neg = [r["ticker"] for r in records if r.get("close") is not None and r["close"] < 0]
    rep.add("negative_close", QCStatus.VALID if not neg else QCStatus.INVALID,
            f"{len(neg)} rows with a negative close", len(neg), neg)
    null_close = sum(1 for r in records if r.get("close") is None)
    frac = null_close / max(len(records), 1)
    rep.add("null_close", QCStatus.VALID if frac < 0.05 else QCStatus.WARNING,
            f"{null_close} rows ({frac:.1%}) with no close (suspended / non-traded series)", null_close)
    pit = {r["src_pit_class"] for r in records}
    rep.add("pit_class", QCStatus.PIT_UNCERTAIN if pit & {"PIT_UNCERTAIN", "PIT_UNKNOWN"} else QCStatus.VALID,
            f"pit classes present: {sorted(pit)}")
    rep.add("lineage_present",
            QCStatus.VALID if all(r.get("src_file") and r.get("src_sha256") for r in records) else QCStatus.INVALID,
            "every row carries src_file + src_sha256")
    return rep


# --- index close QC ---------------------------------------------

def qc_index_close(records: list[dict], *, expect_underlyings: set | None = None,
                   expected_trade_date=None) -> QCReport:
    rep = QCReport("index_close")
    if not records:
        rep.add("non_empty", QCStatus.SOURCE_UNAVAILABLE, "no rows", 0)
        return rep
    if expected_trade_date is not None:
        # ind_close_all's "Index Date" column has been observed in BOTH
        # DD-MM-YYYY (the norm) and, for a short 2023-04 window, MM-DD-YYYY -
        # for day<=12 both parse as a syntactically valid date with no error,
        # silently mis-dating the row (e.g. "04-06-2023" as 04-Jun instead of
        # the requested 06-Apr). Cross-check the parsed date against the date
        # this file was actually fetched for; a mismatch is INVALID, never
        # silently accepted or corrected.
        mismatched = sorted({r["index_name"] for r in records if str(r["trade_date"]) != str(expected_trade_date)})
        rep.add("trade_date_matches_request",
                QCStatus.VALID if not mismatched else QCStatus.INVALID,
                f"{len(mismatched)} index row(s) whose parsed Index Date != the requested trading date "
                f"{expected_trade_date} (source date-format ambiguity, e.g. DD-MM vs MM-DD for day<=12)",
                len(mismatched), mismatched)
    dupes = _dupe_keys(records, ("trade_date", "index_name"))
    rep.add("duplicate_rows", QCStatus.VALID if not dupes else QCStatus.INVALID,
            f"{len(dupes)} duplicate (trade_date, index_name)", len(dupes), dupes)
    neg = [r["index_name"] for r in records if r.get("close") is not None and r["close"] <= 0]
    rep.add("nonpositive_close", QCStatus.VALID if not neg else QCStatus.INVALID,
            f"{len(neg)} rows with a non-positive close", len(neg), neg)
    null_close = [r["index_name"] for r in records if r.get("close") is None]
    rep.add("null_close", QCStatus.VALID if not null_close else QCStatus.INVALID,
            f"{len(null_close)} retained index rows with no close", len(null_close), null_close)
    if expect_underlyings:
        by_date: dict = {}
        for r in records:
            by_date.setdefault(r["trade_date"], set()).add(r["underlying_id"])
        missing = [(d, sorted(expect_underlyings - got)) for d, got in by_date.items() if expect_underlyings - got]
        rep.add("expected_indices_present",
                QCStatus.VALID if not missing else QCStatus.INVALID,
                f"{len(missing)} date(s) missing an expected F&O-underlying index", len(missing), missing)
    pit = {r["src_pit_class"] for r in records}
    rep.add("pit_class", QCStatus.PIT_UNCERTAIN if pit & {"PIT_UNCERTAIN", "PIT_UNKNOWN"} else QCStatus.VALID,
            f"pit classes present: {sorted(pit)}")
    rep.add("lineage_present",
            QCStatus.VALID if all(r.get("src_file") and r.get("src_sha256") for r in records) else QCStatus.INVALID,
            "every row carries src_file + src_sha256")
    return rep
