"""Compact F&O research warehouse - backfill writer (spec: Decision - F&O
Research Warehouse Specification, CEO-approved O1-O7 2026-09-03).

Per trading date, for one era (legacy | udiff): fetch fo_bhav + cm_bhav +
index_close + participant_oi (retry x3, no cross-source fallback), store raw
immutably, normalise, resolve underlying identity, run the per-day QC gate, and
- only if every dataset passes its CRITICAL gate - append the day to the
normalised Parquet. Manifest / coverage / failures / version JSONs are written
after the batch.

This module is the BACKFILL TOOL. It is NOT the query layer (that is
warehouse.py, read-only). It imports nothing from research/ / strategies/ /
backtesting/ / execution/.

Two entry points:
  * run(specs)         - fast BATCH ingestion of NEW days (the common case for
    a bulk backfill). Unchanged behaviour from Phases 1-3: accumulate the
    batch, write each dataset's affected partition once.
  * replace_day(spec)  - day-level, atomic REPLACEMENT (CEO directive
    2026-09-05, closing the Phase-3 "known gap" below). Use this whenever a
    date that may already be in the warehouse needs to be (re)ingested - a QC
    rule changed, a source correction arrived, or a prior FAILED/REJECTED day
    is being retried. It retracts any existing rows for that exact date
    BEFORE publishing new ones, in every source dataset, and rebuilds the
    derived layer. See replace_day()'s docstring for the exact atomicity
    guarantee (per-file atomic; the manifest is the transaction boundary).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from data.market_intel import PIPELINE_ROOT, code_version
from data.market_intel.fetch import (
    _real_opener,
    fetch_cm_bhav,
    fetch_fo_bhav,
    fetch_index_close,
    fetch_participant_oi,
)
from data.market_intel.normalize import (
    normalize_cm_bhav_legacy,
    normalize_cm_bhav_udiff,
    normalize_fo_bhav_legacy,
    normalize_fo_bhav_udiff,
    normalize_index_close,
    normalize_participant,
)
from data.market_intel.quality import (
    QCStatus,
    qc_cm_close,
    qc_fo_bhav,
    qc_index_close,
    qc_participant,
)
from data.market_intel.raw_store import RawStore
from data.market_intel.sources import SchemaDriftError, SourceFailure
from data.market_intel.symbols import INDEX_UNDERLYING_TO_NAME, SymbolResolver

WAREHOUSE_SCHEMA_VERSION = "1"
DEFAULT_WAREHOUSE_ROOT: Path = PIPELINE_ROOT / "warehouse"
DEFAULT_DERIVED_ROOT: Path = PIPELINE_ROOT / "warehouse_derived"
PARSE_DROP_TOLERANCE = 0.005          # O5
ROW_COUNT_ANOMALY_BAND = 0.40         # O6
INDEX_UNDERLYINGS = set(INDEX_UNDERLYING_TO_NAME)

_FO_BHAV_COLUMNS = [
    "trade_date", "source_era", "underlying", "underlying_id", "instrument_type",
    "is_option", "expiry", "contract_month", "strike", "option_type", "contract_key",
    "open", "high", "low", "close", "last", "prev_close", "underlying_price", "settle",
    "open_interest", "change_in_oi", "volume_contracts", "volume_value", "n_trades",
    "lot_size", "roll_position",
    "src_source_id", "src_file", "src_sha256", "src_retrieved_at", "src_code_version",
    "src_transform", "src_pit_class",
]
_CM_COLUMNS = ["trade_date", "ticker", "underlying_id", "series", "close", "prev_close",
               "src_source_id", "src_file", "src_sha256", "src_retrieved_at",
               "src_code_version", "src_transform", "src_pit_class"]
_IDX_COLUMNS = ["trade_date", "index_name", "underlying_id", "open", "high", "low", "close",
                "src_source_id", "src_file", "src_sha256", "src_retrieved_at",
                "src_code_version", "src_transform", "src_pit_class"]
_PART_COLUMNS = [
    "trade_date", "participant", "measure",
    "fut_idx_long", "fut_idx_short", "fut_stk_long", "fut_stk_short",
    "opt_idx_call_long", "opt_idx_put_long", "opt_idx_call_short", "opt_idx_put_short",
    "opt_stk_call_long", "opt_stk_put_long", "opt_stk_call_short", "opt_stk_put_short",
    "total_long", "total_short",
    "src_source_id", "src_file", "src_sha256", "src_retrieved_at", "src_code_version",
    "src_transform", "src_pit_class",
]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write `text` to `path` with no possibility of a half-written or
    corrupted target file: write to a sibling temp file, then a single atomic
    filesystem rename over the real path (os.replace - atomic on POSIX and
    Windows/NTFS). A crash/interruption before the rename leaves `path`
    completely untouched."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


@dataclass
class DaySpec:
    trade_date: date
    era: str                          # "legacy" | "udiff"


@dataclass
class DatasetOutcome:
    status: str = "PENDING"           # OK | REJECTED | FAILED
    rows: int = 0
    content_sha256: str = ""
    qc_overall: str = ""
    reject_reason: str = ""
    # O6 - trailing-20-day row-count anomaly (FLAG_FOR_REVIEW, never a reject)
    row_count_baseline: str = "NOT_ESTABLISHED"   # NOT_ESTABLISHED | PROVISIONAL(n=k) | ESTABLISHED
    row_count_flag: bool = False
    row_count_detail: str = ""


@dataclass
class DayResult:
    trade_date: str
    era: str
    status: str = "PENDING"           # INGESTED | REJECTED | FAILED
    datasets: dict = field(default_factory=dict)
    note: str = ""


class WarehouseWriter:
    def __init__(self, *, root: Path | str = DEFAULT_WAREHOUSE_ROOT,
                 derived_root: Path | str = DEFAULT_DERIVED_ROOT,
                 raw_store: RawStore | None = None, opener=_real_opener,
                 resolver: SymbolResolver | None = None, retry_sleep=time.sleep,
                 retry_backoff=(5, 30, 120), phase: str = "phase-1"):
        self.root = Path(root)
        self.derived_root = Path(derived_root)
        self.raw = raw_store or RawStore()
        self.opener = opener
        self.resolver = resolver or SymbolResolver()
        self.retry_sleep = retry_sleep
        self.retry_backoff = retry_backoff
        self.phase = phase
        self._failures: list[dict] = []

    # --- fetch with retry (no cross-source fallback) -------------

    def _fetch_retry(self, fn, *args, dataset: str, d: date, **kw):
        last: Exception | None = None
        for i in range(3):
            try:
                return fn(*args, store=self.raw, opener=self.opener, **kw)
            except (SchemaDriftError,) as exc:
                raise                                       # never retried - halts the phase
            except SourceFailure as exc:
                last = exc
                if i < 2:
                    self.retry_sleep(self.retry_backoff[i])
        rec = {"dataset": dataset, "date": d.isoformat(), "url": getattr(last, "args", [""])[0],
               "http_status": getattr(last, "http_status", None), "reason": str(last),
               "attempts": 3, "last_attempt": _now()}
        self._failures.append(rec)
        raise last

    # --- per-day pipeline --------------------------------------

    def _fo_records(self, data: bytes, meta, era: str) -> tuple[list[dict], object]:
        res = (normalize_fo_bhav_udiff if era == "udiff" else normalize_fo_bhav_legacy)(data, meta)
        recs = []
        for row in res.rows:
            r = row.as_record()
            uid, _mapped = self.resolver.resolve(r["underlying"], row.trade_date)
            r["underlying_id"] = uid
            r["source_era"] = era
            recs.append(r)
        return recs, res

    def _cm_records(self, data: bytes, meta, era: str) -> tuple[list[dict], object]:
        res = (normalize_cm_bhav_udiff if era == "udiff" else normalize_cm_bhav_legacy)(data, meta)
        for r in res.rows:
            uid, _ = self.resolver.resolve(r["ticker"], r["trade_date"])
            r["underlying_id"] = uid
        return res.rows, res

    @staticmethod
    def _critical(rep) -> tuple[bool, str]:
        bad = [f for f in rep.findings if f.status == QCStatus.INVALID]
        if bad:
            return False, "; ".join(f"{f.check}: {f.detail}" for f in bad)[:400]
        pit_bad = [f for f in rep.findings if f.check == "pit_class" and f.status != QCStatus.VALID]
        if pit_bad:
            return False, f"pit not safe: {pit_bad[0].detail}"[:400]
        return True, ""

    def _load_prior_counts(self) -> dict[str, list[tuple[str, int]]]:
        """Per-dataset [(date, row_count)] from every INGESTED day already in the
        manifest, sorted by date - the legitimate prior observations for the O6
        trailing-20-day baseline. No fabrication: only what is actually stored."""
        man = self.root / "_manifest.json"
        out: dict[str, list[tuple[str, int]]] = {}
        if not man.exists():
            return out
        for d, rec in json.loads(man.read_text()).get("days", {}).items():
            if rec.get("status") != "INGESTED":
                continue
            for ds, dso in rec.get("datasets", {}).items():
                out.setdefault(ds, []).append((d, int(dso.get("rows", 0))))
        for ds in out:
            out[ds].sort()
        return out

    @staticmethod
    def _row_count_check(priors: list[int], count: int) -> tuple[str, bool, str]:
        n = len(priors)
        if n == 0:
            return "NOT_ESTABLISHED", False, "no legitimately available prior observations"
        s = sorted(priors)
        med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
        lo, hi = med * (1 - ROW_COUNT_ANOMALY_BAND), med * (1 + ROW_COUNT_ANOMALY_BAND)
        flagged = not (lo <= count <= hi)
        status = "ESTABLISHED" if n >= 20 else f"PROVISIONAL(n={n})"
        detail = (f"count {count} vs trailing-{n} median {med:g} "
                  f"(+/-{int(ROW_COUNT_ANOMALY_BAND*100)}% band [{lo:.0f}, {hi:.0f}])"
                  + (" -> FLAG_FOR_REVIEW" if flagged else " -> ok"))
        return status, flagged, detail

    def run(self, specs: list[DaySpec]) -> list[DayResult]:
        self.root.mkdir(parents=True, exist_ok=True)
        self._failures = []            # per-call, so a reused writer across multiple
        self._row_flags = []           # batches (e.g. one call per month) never double-records
        fo_rows: list[dict] = []
        cm_rows: list[dict] = []
        idx_rows: list[dict] = []
        part_rows: list[dict] = []
        results: list[DayResult] = []
        qc_dump: dict = {}
        # O6: trailing row-count baseline seeded from prior INGESTED days, grown
        # in-batch so later days in this run see earlier days as priors.
        prior_counts = self._load_prior_counts()

        for spec in sorted(specs, key=lambda s: s.trade_date):
            dr, recs, day_qc = self._process_day(spec, prior_counts)
            qc_dump[dr.trade_date] = day_qc
            if dr.status == "INGESTED":
                fo_rows += recs["fo_bhav"]
                cm_rows += recs["cm_close"]
                idx_rows += recs["index_close"]
                part_rows += recs["participant_oi"]
                for name, cnt in {k: len(v) for k, v in recs.items()}.items():
                    prior_counts.setdefault(name, []).append((dr.trade_date, cnt))
                    prior_counts[name].sort()
            results.append(dr)

        self._write_parquet(fo_rows, cm_rows, idx_rows, part_rows)
        self._write_manifests(results, qc_dump)
        return results

    def _process_day(self, spec: DaySpec, prior_counts: dict) -> tuple[DayResult, dict, dict]:
        """Fetch + normalise + QC exactly one day - the gate shared by both
        run() (batch) and replace_day() (atomic single-day). Touches NO
        Parquet or manifest state; purely computes the outcome. Returns
        (DayResult, {dataset: [records]} - only populated datasets that passed
        contribute rows if the day is INGESTED, else empty lists -, day_qc)."""
        d, era = spec.trade_date, spec.era
        dr = DayResult(trade_date=d.isoformat(), era=era)
        empty = {"fo_bhav": [], "cm_close": [], "index_close": [], "participant_oi": []}
        try:
            fo_data, fo_meta = self._fetch_retry(fetch_fo_bhav, d, dataset="fo_bhav", d=d, prefer=era)
            cm_data, cm_meta = self._fetch_retry(fetch_cm_bhav, d, dataset="cm_close", d=d, prefer=era)
            ix_data, ix_meta = self._fetch_retry(fetch_index_close, d, dataset="index_close", d=d)
            pt_data, pt_meta = self._fetch_retry(fetch_participant_oi, d, dataset="participant_oi", d=d)
        except SourceFailure as exc:
            dr.status = "FAILED"
            dr.note = str(exc)[:300]
            return dr, empty, {}

        fo_recs, fo_res = self._fo_records(fo_data, fo_meta, era)
        cm_recs, cm_res = self._cm_records(cm_data, cm_meta, era)
        ix_res = normalize_index_close(ix_data, ix_meta)
        pt_res = normalize_participant(pt_data, pt_meta, measure="oi")
        pt_recs = [r.as_record() for r in pt_res.rows]

        # index_close is only REQUIRED for the indices this day's own fo_bhav
        # proves were live F&O underlyings - not unconditionally all 5 known
        # names. The F&O index universe is era-dependent (FINNIFTY launched
        # 2021, MIDCPNIFTY 2022, NIFTYNXT50 later; 2018 traded a different
        # index set entirely, e.g. NIFTYIT/NIFTYINFRA/FTSE100, none of which
        # are in the index-close map). Hardcoding "all 5 always expected"
        # wrongly REJECTED genuine 2018 files correctly lacking indices not
        # yet F&O-listed.
        day_index_unds = {r["underlying"] for r in fo_recs
                          if r["instrument_type"] in ("INDEX_FUT", "INDEX_OPT")} & INDEX_UNDERLYINGS

        reps = {
            "fo_bhav": qc_fo_bhav(fo_recs, fo_res),
            "cm_close": qc_cm_close(cm_recs),
            "index_close": qc_index_close(ix_res.rows, expect_underlyings=day_index_unds, expected_trade_date=d),
            "participant_oi": qc_participant(pt_recs),
        }
        row_counts = {"fo_bhav": len(fo_recs), "cm_close": len(cm_recs),
                      "index_close": len(ix_res.rows), "participant_oi": len(pt_recs)}
        csha = {"fo_bhav": fo_meta.content_sha256, "cm_close": cm_meta.content_sha256,
                "index_close": ix_meta.content_sha256, "participant_oi": pt_meta.content_sha256}
        day_qc: dict = {}
        day_ok = True
        for name, rep in reps.items():
            ok, why = self._critical(rep)
            cnt = row_counts[name]
            dstr = d.isoformat()
            # distinct prior trading days only (dedupe by date - a resumed run
            # must not double-count a day already in the manifest)
            seen: dict[str, int] = {}
            for dt_, c in prior_counts.get(name, []):
                if dt_ < dstr:
                    seen[dt_] = c
            priors = [seen[k] for k in sorted(seen)][-20:]
            rc_status, rc_flag, rc_detail = self._row_count_check(priors, cnt)
            dr.datasets[name] = asdict(DatasetOutcome(
                status="OK" if ok else "REJECTED", rows=cnt, content_sha256=csha[name],
                qc_overall=rep.overall.value, reject_reason=why,
                row_count_baseline=rc_status, row_count_flag=rc_flag, row_count_detail=rc_detail,
            ))
            if rc_flag:
                self._row_flags.append({"date": dstr, "dataset": name, "detail": rc_detail})
            day_qc[name] = rep.to_dict()
            day_ok = day_ok and ok                       # O6 FLAG never affects day_ok

        # extra O5 explicit check on fo_bhav parse drop
        drop_frac = fo_res.n_dropped / max(fo_res.n_input_rows, 1)
        if drop_frac > PARSE_DROP_TOLERANCE:
            day_ok = False
            dr.datasets["fo_bhav"]["status"] = "REJECTED"
            dr.datasets["fo_bhav"]["reject_reason"] = (
                f"parse drop {drop_frac:.3%} > {PARSE_DROP_TOLERANCE:.1%} (O5)")

        if day_ok:
            dr.status = "INGESTED"
            return dr, {"fo_bhav": fo_recs, "cm_close": cm_recs,
                       "index_close": ix_res.rows, "participant_oi": pt_recs}, day_qc
        dr.status = "REJECTED"
        return dr, empty, day_qc

    # --- parquet writers (deterministic order) ------------------

    @staticmethod
    def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
        """Write `df` to `path` with no possibility of a half-written or
        corrupted target file: write to a sibling temp file, then a single
        atomic filesystem rename over the real path. A crash/interruption at
        any point before the rename leaves `path` completely untouched (still
        its old content, or absent if it never existed); a crash during the
        rename is not possible on POSIX/NTFS (os.replace is atomic)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
        df.to_parquet(tmp, engine="pyarrow", compression="zstd", index=False)
        os.replace(tmp, path)              # atomic on POSIX and Windows (NTFS)

    def _write_df(self, rows: list[dict], cols: list[str], path: Path, sort_by: list[str]):
        df = pd.DataFrame(rows, columns=cols)
        if not df.empty:
            df = df.sort_values(sort_by, kind="stable").reset_index(drop=True)
        if path.exists():
            old = pd.read_parquet(path)
            df = pd.concat([old, df], ignore_index=True)
            df = df.drop_duplicates(subset=sort_by, keep="last").sort_values(sort_by, kind="stable").reset_index(drop=True)
        self._atomic_write_parquet(df, path)

    def _write_parquet(self, fo, cm, idx, part):
        by_ym: dict[str, list[dict]] = {}
        for r in fo:
            by_ym.setdefault(str(r["trade_date"])[:7], []).append(r)
        for ym, rows in by_ym.items():
            y = ym[:4]
            self._write_df(rows, _FO_BHAV_COLUMNS,
                           self.root / "fo_bhav" / f"year={y}" / f"fo_bhav_{ym}.parquet",
                           ["trade_date", "underlying_id", "instrument_type", "expiry", "option_type", "strike"])
        by_y: dict[str, list[dict]] = {}
        for r in cm:
            by_y.setdefault(str(r["trade_date"])[:4], []).append(r)
        for y, rows in by_y.items():
            self._write_df(rows, _CM_COLUMNS,
                           self.root / "cm_close" / f"year={y}" / f"cm_close_{y}.parquet",
                           ["trade_date", "ticker", "series"])
        if idx:
            self._write_df(idx, _IDX_COLUMNS, self.root / "index_close" / "index_close_all_years.parquet",
                           ["trade_date", "index_name"])
        if part:
            self._write_df(part, _PART_COLUMNS, self.root / "participant_oi" / "participant_oi_all_years.parquet",
                           ["trade_date", "participant", "measure"])

    # --- day-level atomic REPLACE (CEO directive 2026-09-05) ---------

    def _day_targets(self, d: date) -> list[tuple[str, Path, list[str], list[str]]]:
        """(dataset, path, columns, sort_by) for every file that could hold
        rows for date `d` - the exact set _write_parquet would touch for a
        batch containing only this date."""
        ym, y = f"{d:%Y-%m}", f"{d:%Y}"
        return [
            ("fo_bhav", self.root / "fo_bhav" / f"year={y}" / f"fo_bhav_{ym}.parquet",
             _FO_BHAV_COLUMNS, ["trade_date", "underlying_id", "instrument_type", "expiry", "option_type", "strike"]),
            ("cm_close", self.root / "cm_close" / f"year={y}" / f"cm_close_{y}.parquet",
             _CM_COLUMNS, ["trade_date", "ticker", "series"]),
            ("index_close", self.root / "index_close" / "index_close_all_years.parquet",
             _IDX_COLUMNS, ["trade_date", "index_name"]),
            ("participant_oi", self.root / "participant_oi" / "participant_oi_all_years.parquet",
             _PART_COLUMNS, ["trade_date", "participant", "measure"]),
        ]

    def _replace_day_in_file(self, d: date, path: Path, cols: list[str], sort_by: list[str],
                             new_rows: list[dict]) -> None:
        """RETRACT any existing rows for date `d` in this file, then publish
        `new_rows` for `d` (which may be empty - a pure retraction) - as ONE
        atomic write. Old rows for `d` cannot survive: they are dropped from
        the in-memory frame before the (single, atomic) write, so the file on
        disk is replaced in a single filesystem operation whose result is
        either the fully-old file (write never happened) or the fully-new one
        (write completed) - never a mix."""
        dstr = d.isoformat()
        existed = path.exists()
        if not existed and not new_rows:
            return                      # nothing to retract, nothing new - don't create an empty file
        if existed:
            old = pd.read_parquet(path)
            old = old[old["trade_date"].astype(str) != dstr]
        else:
            old = pd.DataFrame(columns=cols)
        new = pd.DataFrame(new_rows, columns=cols)
        df = pd.concat([old, new], ignore_index=True)
        if not df.empty:
            df = df.sort_values(sort_by, kind="stable").reset_index(drop=True)
        self._atomic_write_parquet(df, path)

    def replace_day(self, spec: DaySpec, *, rebuild_derived: bool = True) -> DayResult:
        """Atomically (re)ingest exactly one trading date, retracting any
        prior version of that date first. Use this (not run()) whenever the
        date might already be in the warehouse.

        Atomicity guarantee: each of the 4 source-dataset files is replaced by
        a single atomic filesystem rename (never a half-written or corrupted
        file). The manifest is written ONLY after all 4 file replacements
        succeed - it is the transaction boundary. If any step raises (a fetch
        failure, a schema-drift halt, or an I/O error mid-replacement):
          * every file not yet reached still holds its exact prior content;
          * the manifest is not updated, so the OFFICIAL record (what
            check_date_gaps/coverage() read) still shows this date's PREVIOUS
            status - an interrupted replacement never appears as "done";
          * re-calling replace_day() for the same date is safe and will
            complete the operation (any files already replaced are simply
            replaced again with the same content).
        This is NOT a single cross-file transaction (a crash between file 2's
        and file 3's write leaves 2 updated and 3 stale) - that would need a
        much heavier mechanism the CEO directive did not ask for
        ("do not redesign the warehouse"); the manifest-as-boundary rule keeps
        that partial state invisible to every reader that goes through the
        manifest first, and a re-run reaches full consistency.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        self._failures = []
        self._row_flags = []
        prior_counts = self._load_prior_counts()

        dr, recs, day_qc = self._process_day(spec, prior_counts)
        if dr.status == "FAILED":
            # never touched Parquet - nothing to retract, old day (if any) is
            # simply whatever the manifest already says. Record the failure.
            self._write_manifests([dr], {})
            return dr

        for name, path, cols, sort_by in self._day_targets(spec.trade_date):
            self._replace_day_in_file(spec.trade_date, path, cols, sort_by, recs[name])

        self._write_manifests([dr], {dr.trade_date: day_qc} if day_qc else {})

        if rebuild_derived:
            from data.market_intel import warehouse_derived
            warehouse_derived.build_all(self.root, self.derived_root)

        return dr

    # --- manifests --------------------------------------------

    def _write_manifests(self, results: list[DayResult], qc_dump: dict):
        man_path = self.root / "_manifest.json"
        manifest = json.loads(man_path.read_text()) if man_path.exists() else {"days": {}}
        for dr in results:
            manifest["days"][dr.trade_date] = {
                "era": dr.era, "status": dr.status, "phase": self.phase,
                "datasets": dr.datasets, "note": dr.note, "recorded_at": _now(),
            }
        _atomic_write_text(man_path, json.dumps(manifest, indent=2, default=str))

        qc_path = self.root / "_qc_reports.json"
        all_qc = json.loads(qc_path.read_text()) if qc_path.exists() else {}
        all_qc.update(qc_dump)          # merge - a later batch must not erase an earlier one's QC history
        _atomic_write_text(qc_path, json.dumps(all_qc, indent=2, default=str))

        rf_path = self.root / "_row_count_flags.json"
        existing_rf = json.loads(rf_path.read_text()) if rf_path.exists() else []
        _atomic_write_text(rf_path, json.dumps(existing_rf + getattr(self, "_row_flags", []), indent=2, default=str))

        if self._failures:
            fp = self.root / "_failures.json"
            existing = json.loads(fp.read_text()) if fp.exists() else []
            _atomic_write_text(fp, json.dumps(existing + self._failures, indent=2, default=str))

        days = manifest["days"]
        ing = sorted(k for k, v in days.items() if v["status"] == "INGESTED")
        cov = {
            "generated_at": _now(),
            "phase": self.phase,
            "ingested_start": ing[0] if ing else None,
            "ingested_end": ing[-1] if ing else None,
            "ingested_session_count": len(ing),
            "by_status": _count_by(days.values(), "status"),
            "unmapped_symbols": self.resolver.unmapped_symbols,
        }
        _atomic_write_text(self.root / "_coverage.json", json.dumps(cov, indent=2, default=str))

        _atomic_write_text(self.root / "_version.json", json.dumps({
            "warehouse_schema_version": WAREHOUSE_SCHEMA_VERSION,
            "code_version": code_version(),
            "built_at": _now(),
            "phase": self.phase,
            "window_start": "2018-01-01",
            "window_end": "current-date (spec); Phase 1 slice only",
        }, indent=2))


def _count_by(items, key: str) -> dict:
    out: dict = {}
    for it in items:
        out[it[key]] = out.get(it[key], 0) + 1
    return out


def record_non_trading(root: Path | str, day: date, *, status: str = "HOLIDAY",
                       reason: str = "", phase: str = "") -> None:
    """Mark a weekday as HOLIDAY / KNOWN_GAP in the manifest so the date-gap
    check does not treat it as MISSING. status must be HOLIDAY or KNOWN_GAP."""
    assert status in ("HOLIDAY", "KNOWN_GAP")
    root = Path(root)
    man = root / "_manifest.json"
    m = json.loads(man.read_text()) if man.exists() else {"days": {}}
    m["days"][day.isoformat()] = {"status": status, "reason": reason, "phase": phase,
                                  "datasets": {}, "recorded_at": _now()}
    _atomic_write_text(man, json.dumps(m, indent=2, default=str))


def check_date_gaps(root: Path | str, start: date, end: date) -> list[dict]:
    """Every weekday in [start, end] must be INGESTED / HOLIDAY / KNOWN_GAP in
    the manifest. Returns the list of unexplained weekdays (empty = clean)."""
    from datetime import timedelta
    days = json.loads((Path(root) / "_manifest.json").read_text()).get("days", {})
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            st = days.get(d.isoformat(), {}).get("status")
            if st not in ("INGESTED", "HOLIDAY", "KNOWN_GAP"):
                out.append({"date": d.isoformat(), "status": st or "MISSING"})
        d += timedelta(days=1)
    return out
