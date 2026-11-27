"""Compact F&O research warehouse - derived layer.

Pure deterministic functions over the NORMALISED Parquet (never over raw). Each
regenerates byte-identical output on re-run. Separated tree:
``warehouse_derived/``. No ML, no optimisation, no trading signal.

Datasets: contract_master, basis, front_month_oi_share, participant_positioning.
The old "rollover_pct" name is gone (see the spec §9/§10); no true rollover-flow
metric is produced here.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from data.market_intel import PIPELINE_ROOT
from data.market_intel.derived import (
    compute_basis,
    compute_front_month_oi_share,
    compute_participant_positioning,
)
from data.market_intel.join import build_cm_price_index, underlying_price_for
from data.market_intel.symbols import INDEX_UNDERLYING_TO_NAME

DEFAULT_WAREHOUSE_ROOT: Path = PIPELINE_ROOT / "warehouse"
DEFAULT_DERIVED_ROOT: Path = PIPELINE_ROOT / "warehouse_derived"
_INDEX_UNDS = set(INDEX_UNDERLYING_TO_NAME)


def _read_all(root: Path, dataset: str, columns: list[str] | None = None,
              row_filter=None, filter_fields: tuple[str, ...] = ()) -> pd.DataFrame:
    """Read a whole dataset's Parquet tree into one DataFrame.

    ``columns`` projects to just those columns AT READ TIME, and
    ``row_filter`` (a pyarrow.compute Expression) is pushed into the scan so
    only matching rows are ever materialised. fo_bhav is the only large tree
    (tens of millions of rows once Phase 4 ingests several years); reading it
    full-width and full-height materialised the whole thing in memory and
    OOM'd (ArrowMemoryError, worse every stage). Projection + predicate
    push-down cut that to what each caller actually consumes - e.g.
    build_basis wants only the ~5% of rows that are futures. cm_close /
    index_close / participant_oi are small - no projection/filter needed.

    Row order is NOT the per-file-append order the old pd.concat produced -
    every consumer here groups or explicitly sorts before writing, none rely
    on it. Legacy-era files store the all-None numeric columns as Arrow
    `null` type and UDiFF-era files as `double`; unify_schemas(...,
    promote_options="permissive") widens `null` -> `double` (the cast that
    direction is lossless; it was the reverse the raw scan choked on)."""
    base = root / dataset
    files = sorted(base.rglob("*.parquet")) if base.exists() else []
    if not files:
        return pd.DataFrame()
    return _read_files(files, columns, row_filter, filter_fields)


#: the fo_bhav fields _futures_only_filter's predicate references. Both are
#: NON-NULL in every real fo_bhav row (is_option: bool, instrument_type: str
#: are required in the normaliser). They only come back Arrow-`null`-typed
#: when a scanned parquet file has ZERO rows - i.e. an all-retracted day.
_FUTURES_FILTER_FIELDS = ("is_option", "instrument_type")


def _read_files(files: list[Path], columns: list[str] | None, row_filter=None,
                filter_fields: tuple[str, ...] = ()) -> pd.DataFrame:
    """The scan itself, over an explicit file list - so a caller that needs
    to bound memory can feed it one partition (e.g. one year) at a time
    instead of the whole tree.

    ``filter_fields`` names the columns ``row_filter``'s predicate touches.
    If (and ONLY if) one of them is Arrow-`null`-typed across every scanned
    file - which means those files hold no rows at all - the predicate is
    dropped (it would raise ``ends_with(null)`` with no kernel, and the scan
    is empty regardless). Any OTHER pyarrow failure propagates loudly rather
    than being swallowed into a silent empty result."""
    if not files:
        return pd.DataFrame()
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    unified = pa.unify_schemas([pq.read_schema(f) for f in files], promote_options="permissive")
    if columns is not None:
        unified = pa.schema([unified.field(c) for c in columns])
    dataset = ds.dataset([str(f) for f in files], format="parquet", schema=unified)
    cols = list(columns) if columns is not None else None
    if row_filter is not None and any(
        pa.types.is_null(unified.field(f).type) for f in filter_fields
    ):
        row_filter = None                         # every scanned file is empty; see docstring
    table = dataset.to_table(columns=cols, filter=row_filter)
    return table.to_pandas(split_blocks=True, self_destruct=True)


def _fo_bhav_total_rows(root: Path) -> int:
    """Row count across the fo_bhav parquet footers - cheap (no data read).
    Used to tell a genuinely-empty warehouse from a populated one whose
    futures scan wrongly came back empty."""
    import pyarrow.parquet as pq
    base = root / "fo_bhav"
    files = sorted(base.rglob("*.parquet")) if base.exists() else []
    return sum(pq.read_metadata(f).num_rows for f in files)


def _futures_only_filter():
    """pyarrow predicate for the futures rows build_basis /
    build_front_month_oi_share keep - pushed into the scan so the ~95% that
    are options never leave Parquet."""
    import pyarrow.compute as pc
    return pc.equal(pc.field("is_option"), False) & pc.ends_with(pc.field("instrument_type"), "_FUT")


# fo_bhav columns each build_* function actually reads (filter keys + every
# field the compute_* helpers and output dicts touch). Audited against
# derived.py + join.py; a missing entry would KeyError loudly, not corrupt.
_CM_MASTER_COLS = ["contract_key", "underlying_id", "instrument_type", "is_option", "expiry",
                   "contract_month", "strike", "option_type", "trade_date", "source_era"]
_BASIS_FO_COLS = ["contract_key", "underlying_id", "underlying", "instrument_type", "is_option",
                  "expiry", "trade_date", "roll_position", "close", "underlying_price",
                  "src_file", "src_sha256", "src_pit_class"]
_FMOS_FO_COLS = ["contract_key", "underlying_id", "underlying", "instrument_type", "is_option",
                 "expiry", "trade_date", "roll_position", "open_interest", "close",
                 "src_file", "src_sha256", "src_pit_class"]


def _write(df: pd.DataFrame, path: Path, sort_by: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not df.empty:
        df = df.sort_values(sort_by, kind="stable").reset_index(drop=True)
    df.to_parquet(path, engine="pyarrow", compression="zstd", index=False)


# --- contract_master ---------------------------------------------

_CM_MASTER_OUT_COLS = ["contract_key", "underlying_id", "instrument_type", "is_option", "expiry",
                       "contract_month", "strike", "option_type", "first_seen", "last_seen",
                       "n_days_seen", "source_eras"]
_CM_MASTER_ID_COLS = ["underlying_id", "instrument_type", "is_option", "expiry",
                      "contract_month", "strike", "option_type"]


def _fo_bhav_files_by_year(root: Path) -> dict[str, list[Path]]:
    """fo_bhav parquet files grouped by their ``year=YYYY`` partition - the
    chunk unit every bounded-memory build_* function below reads one of at a
    time, never the whole (tens-of-millions-of-rows, ever-growing) tree at
    once. Shared by build_contract_master, build_basis and
    build_front_month_oi_share - fo_bhav is month-partitioned, so a given
    trade_date's row always lives in exactly one file, and that file's
    year=YYYY always matches the row's own trade_date year."""
    from collections import defaultdict
    base = root / "fo_bhav"
    files = sorted(base.rglob("*.parquet")) if base.exists() else []
    by_year: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        yr = next((p.split("=", 1)[1] for p in f.parts if p.startswith("year=")), f.stem)
        by_year[yr].append(f)
    return dict(by_year)


def build_contract_master(root: Path, derived_root: Path) -> pd.DataFrame:
    by_year = _fo_bhav_files_by_year(root)
    if not by_year:
        return pd.DataFrame()
    # Bounded memory: aggregate ONE year-partition at a time into a running
    # per-contract_key accumulator, then finalise. Equivalent, to the byte,
    # to the single fo.groupby("contract_key").agg(...) this replaces - just
    # without ever materialising the whole (tens-of-millions-of-rows) tree,
    # which OOM'd once Phase 4 had ingested several years. It is exact, not
    # approximate:
    #   * the identity columns are constant within a contract_key by
    #     construction (contract_key encodes underlying/type/expiry/strike/
    #     option_type), so "first" is order-independent;
    #   * fo_bhav is month-partitioned, so a given trade_date lives in exactly
    #     one file - distinct-day counts are therefore additive across chunks;
    #   * first_seen / last_seen combine by min-of-mins / max-of-maxes;
    #   * source_eras is the sorted union of the per-chunk era sets.
    acc: dict = {}
    for yr in sorted(by_year):
        chunk = _read_files(by_year[yr], _CM_MASTER_COLS)
        if chunk.empty:
            continue
        g = chunk.groupby("contract_key", sort=False)
        ident = g[_CM_MASTER_ID_COLS].first()
        fseen, lseen = g["trade_date"].min(), g["trade_date"].max()
        ndays = g["trade_date"].nunique()
        eras = g["source_era"].agg(set)
        for ck in ident.index:
            a = acc.get(ck)
            if a is None:
                a = {c: ident.at[ck, c] for c in _CM_MASTER_ID_COLS}
                a["first_seen"], a["last_seen"] = fseen.at[ck], lseen.at[ck]
                a["n_days_seen"] = int(ndays.at[ck])
                a["source_eras"] = set(eras.at[ck])
                acc[ck] = a
            else:
                if fseen.at[ck] < a["first_seen"]:
                    a["first_seen"] = fseen.at[ck]
                if lseen.at[ck] > a["last_seen"]:
                    a["last_seen"] = lseen.at[ck]
                a["n_days_seen"] += int(ndays.at[ck])
                a["source_eras"] |= set(eras.at[ck])
        del chunk, g, ident, fseen, lseen, ndays, eras

    rows = [{"contract_key": ck,
             **{c: a[c] for c in _CM_MASTER_ID_COLS},
             "first_seen": a["first_seen"], "last_seen": a["last_seen"],
             "n_days_seen": a["n_days_seen"],
             "source_eras": ",".join(sorted(a["source_eras"]))}
            for ck, a in acc.items()]
    df = pd.DataFrame(rows, columns=_CM_MASTER_OUT_COLS)
    df["is_option"] = df["is_option"].astype(bool)
    _write(df, derived_root / "contract_master" / "contract_master.parquet", ["contract_key"])
    return df


# --- basis ------------------------------------------------------

_CM_BASIS_COLS = ["trade_date", "ticker", "series", "close", "src_file", "src_sha256"]


def _lean_records(df: pd.DataFrame, cols: list[str]):
    """Yield one dict per row from ``cols`` WITHOUT materialising the whole
    df.to_dict("records") list at once - cm_close is millions of rows and
    that list (plus its transient zip) blew memory."""
    series = [df[c] for c in cols]
    for vals in zip(*series):
        yield dict(zip(cols, vals))


def build_basis(root: Path, derived_root: Path) -> pd.DataFrame:
    by_year = _fo_bhav_files_by_year(root)
    if not by_year:
        return pd.DataFrame()
    # cm_close / index_close are read in full ONCE, up front - they're ~10x
    # smaller than fo_bhav and every year's futures need the same join
    # targets. What used to OOM was fo_bhav itself: this function read the
    # WHOLE (ever-growing) futures-only tree into one DataFrame, then made a
    # full .copy() of it. Bounded memory here means the same thing it means
    # in build_contract_master: one fo_bhav year-partition materialised at a
    # time, its rows computed and WRITTEN immediately, then dropped before
    # the next year is read. Unlike contract_master's output (one row per
    # unique contract, small regardless of years), basis's output is one row
    # per futures-contract-day - not reduced - so the accumulated `all_rows`
    # returned to the caller still grows with total years. That's a real,
    # smaller-but-not-eliminated memory cost on the OUTPUT side; the INPUT-side
    # doubling (the full-tree read + its .copy()) is what's actually removed.
    cm = _read_all(root, "cm_close", columns=_CM_BASIS_COLS)
    idx = _read_all(root, "index_close")
    # build_cm_price_index only reads series/close/trade_date/ticker and
    # stores the row for its src_file/src_sha256 (used by compute_basis's
    # lineage) - feed it a lean generator, not millions of full dicts.
    cm_index = build_cm_price_index(_lean_records(cm, _CM_BASIS_COLS)) if not cm.empty else {}
    idx_index: dict = {}
    for r in idx.to_dict("records") if not idx.empty else []:
        idx_index[(str(r["trade_date"]), r["underlying_id"])] = (r["close"], r)
    del cm, idx

    all_rows: list[dict] = []
    for yr in sorted(by_year):
        chunk = _read_files(by_year[yr], _BASIS_FO_COLS, row_filter=_futures_only_filter(),
                            filter_fields=_FUTURES_FILTER_FIELDS)
        if chunk.empty:
            continue
        futs = chunk[~chunk["is_option"].astype(bool) & chunk["instrument_type"].str.endswith("_FUT")].copy()
        year_rows = []
        for r in _lean_records(futs, list(futs.columns)):
            und = r["underlying_id"]
            td = str(r["trade_date"])
            if und in _INDEX_UNDS:
                hit = idx_index.get((td, und))
                price, urow = (hit[0], hit[1]) if hit else (None, None)
                src = "index_join" if hit else None
                reason = None if hit else "no index_close row for (trade_date, underlying_id)"
            else:
                price, urow, reason = underlying_price_for(r, cm_index)
                src = "cm_join" if price is not None else None
            b = compute_basis(r, underlying_price=price, underlying_row=urow)
            year_rows.append({
                "trade_date": r["trade_date"], "contract_key": r["contract_key"],
                "underlying_id": und, "instrument_type": r["instrument_type"],
                "roll_position": r["roll_position"],
                "futures_close": b.futures_price, "underlying_price": b.underlying_price,
                "underlying_price_source": src, "basis": b.basis, "basis_pct": b.basis_pct,
                "annualized_basis_pct": b.annualized_basis_pct,
                "calendar_days_to_expiry": b.calendar_days_to_expiry,
                "basis_unavailable_reason": reason if b.basis is None else None,
                "pit_class": b.pit_class,
            })
        if year_rows:
            _write(pd.DataFrame(year_rows), derived_root / "basis" / f"year={yr}" / f"basis_{yr}.parquet",
                   ["trade_date", "contract_key"])
        all_rows.extend(year_rows)
        del chunk, futs, year_rows

    if not all_rows:
        n = _fo_bhav_total_rows(root)
        if n > 0:
            raise ValueError(f"build_basis: fo_bhav parquet holds {n} rows but the futures scan "
                             f"returned none - refusing to overwrite basis with an empty result")
        return pd.DataFrame()                      # genuinely empty warehouse
    return pd.DataFrame(all_rows)


# --- front_month_oi_share --------------------------------------

def build_front_month_oi_share(root: Path, derived_root: Path) -> pd.DataFrame:
    # Same bounded-memory shape as build_basis: one fo_bhav year-partition
    # read at a time. Unlike basis, this output IS reduced (one row per
    # trade_date+underlying, not per futures-contract-day) - small regardless
    # of how many years feed in, same quality of fix as build_contract_master.
    by_year = _fo_bhav_files_by_year(root)
    if not by_year:
        return pd.DataFrame()
    all_rows: list[dict] = []
    for yr in sorted(by_year):
        chunk = _read_files(by_year[yr], _FMOS_FO_COLS, row_filter=_futures_only_filter(),
                            filter_fields=_FUTURES_FILTER_FIELDS)
        if chunk.empty:
            continue
        futs = chunk[~chunk["is_option"].astype(bool) & chunk["instrument_type"].str.endswith("_FUT")].copy()
        year_rows = []
        for (td, und), sub in futs.groupby(["trade_date", "underlying_id"]):
            m = compute_front_month_oi_share(sub.to_dict("records"))
            year_rows.append({
                "trade_date": td, "underlying_id": und,
                "near_expiry": m.near_expiry, "next_expiry": m.next_expiry,
                "near_oi": m.near_oi, "next_oi": m.next_oi, "far_oi": m.far_oi, "total_oi": m.total_oi,
                "front_month_oi_share_pct": m.front_month_oi_share_pct,
                "oi_outside_front_month_pct": m.oi_outside_front_month_pct,
                "near_next_calendar_spread": m.near_next_calendar_spread,
                "n_unknown_roll_rows": m.n_unknown_roll_rows, "unknown_roll_oi": m.unknown_roll_oi,
                "pit_class": m.pit_class,
            })
        if year_rows:
            _write(pd.DataFrame(year_rows),
                   derived_root / "front_month_oi_share" / f"year={yr}" / f"front_month_oi_share_{yr}.parquet",
                   ["trade_date", "underlying_id"])
        all_rows.extend(year_rows)
        del chunk, futs, year_rows

    if not all_rows:
        n = _fo_bhav_total_rows(root)
        if n > 0:
            raise ValueError(f"build_front_month_oi_share: fo_bhav parquet holds {n} rows but the "
                             f"futures scan returned none - refusing to overwrite with an empty result")
        return pd.DataFrame()                      # genuinely empty warehouse
    return pd.DataFrame(all_rows)


# --- participant_positioning ----------------------------------

#: the raw buckets _oi_share needs a market-wide total for - summed per
#: (trade_date, measure) across all four participant categories BEFORE any
#: individual row's share can be computed.
_DAY_TOTAL_KEYS = ["fut_idx_long", "fut_idx_short", "fut_stk_long", "fut_stk_short",
                   "total_long", "total_short"]


def build_participant_positioning(root: Path, derived_root: Path) -> pd.DataFrame:
    part = _read_all(root, "participant_oi")
    if part.empty:
        return part
    # day_totals keyed by (trade_date, measure): OI and VOL totals must never
    # mix, and a share is only meaningful against its own leg's market-wide
    # total for that exact day.
    day_totals: dict[tuple, dict] = {}
    for (td, meas), sub in part.groupby(["trade_date", "measure"]):
        day_totals[(td, meas)] = {k: sub[k].sum() for k in _DAY_TOTAL_KEYS}
    out = []
    for r in part.to_dict("records"):
        p = compute_participant_positioning(r, day_totals=day_totals.get((r["trade_date"], r["measure"])))
        out.append({
            "trade_date": r["trade_date"], "participant": p.participant, "measure": p.measure,
            "net_fut_idx_oi_contracts": p.net_fut_idx_oi_contracts,
            "net_fut_stk_oi_contracts": p.net_fut_stk_oi_contracts,
            "net_total_oi_contracts": p.net_total_oi_contracts,
            "net_fut_idx_oi_share": p.net_fut_idx_oi_share,
            "net_fut_stk_oi_share": p.net_fut_stk_oi_share,
            "net_total_oi_share": p.net_total_oi_share,
            "notional_unavailable_reason": p.notional_unavailable_reason,
            "fut_idx_long_short_ratio": p.fut_idx_long_short_ratio,
            "opt_idx_call_long": p.opt_idx_call_long, "opt_idx_put_long": p.opt_idx_put_long,
            "opt_idx_call_short": p.opt_idx_call_short, "opt_idx_put_short": p.opt_idx_put_short,
            "pit_class": p.pit_class,
        })
    df = pd.DataFrame(out)
    _write(df, derived_root / "participant_positioning" / "participant_positioning_all_years.parquet",
           ["trade_date", "participant", "measure"])
    return df


def build_all(root: Path | str = DEFAULT_WAREHOUSE_ROOT,
              derived_root: Path | str = DEFAULT_DERIVED_ROOT) -> dict:
    root, derived_root = Path(root), Path(derived_root)
    return {
        "contract_master": len(build_contract_master(root, derived_root)),
        "basis": len(build_basis(root, derived_root)),
        "front_month_oi_share": len(build_front_month_oi_share(root, derived_root)),
        "participant_positioning": len(build_participant_positioning(root, derived_root)),
    }
