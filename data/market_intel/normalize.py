"""Raw bytes -> normalised rows (CEO directive 2026-09-03, §4).

Deterministic. Never repairs a value silently - a row that cannot be parsed
into a stable identity is dropped and reported (the count is returned so the
quality framework can flag it). Every emitted row carries full lineage.
"""
from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import date, datetime

from data.market_intel.contracts import (
    ContractParseError,
    classify_roll_position,
    identity_from_legacy,
    identity_from_udiff,
    parse_expiry,
)
from data.market_intel.raw_store import RawMeta
from data.market_intel.schema import FiiDiiCashRow, FoBhavRow, Lineage, ParticipantRow
from data.market_intel.schema_guard import assert_schema, participant_header_skip


@dataclass
class NormalizeResult:
    rows: list
    n_input_rows: int
    n_dropped: int
    drop_reasons: dict            # reason -> count
    trade_dates: set              # every distinct trade_date seen


def _lineage(meta: RawMeta, transform: str) -> Lineage:
    return Lineage(
        source_id=meta.source_id, source_file=f"{meta.key}", source_sha256=meta.sha256,
        retrieved_at=meta.retrieved_at, code_version=meta.code_version,
        transform=transform, pit_class=meta.pit_class,
    )


def _f(v) -> float | None:
    s = str(v).strip()
    if s in ("", "-", "NA", "nan", "None"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _i(v) -> int | None:
    f = _f(v)
    return int(round(f)) if f is not None else None


def _unzip_single_csv(data: bytes) -> list[str]:
    z = zipfile.ZipFile(io.BytesIO(data))
    names = [n for n in z.namelist() if n.lower().endswith(".csv")]
    if len(names) != 1:
        raise ValueError(f"expected exactly one .csv in the archive, found {names}")
    return z.read(names[0]).decode("utf-8", "replace").splitlines()


# --- F&O bhavcopy: UDiFF -----------------------------------------------

def normalize_fo_bhav_udiff(data: bytes, meta: RawMeta) -> NormalizeResult:
    assert_schema(meta.source_id, data)          # fail-closed on critical schema drift
    lines = _unzip_single_csv(data)
    rdr = csv.DictReader(lines)
    lg = _lineage(meta, "normalize_fo_bhav_udiff")
    out: list[FoBhavRow] = []
    dropped, reasons, dates = 0, {}, set()
    n = 0
    # roll position is a function of the live futures expiries for THIS
    # (underlying, instrument_type, trade_date) - never mixed across dates, so
    # concatenating files that span an expiry cannot pollute an earlier day.
    fut_expiries: dict[tuple, set] = {}
    parsed: list[tuple] = []
    for r in rdr:
        n += 1
        try:
            ident = identity_from_udiff(r["FinInstrmTp"], r["TckrSymb"], r["XpryDt"], r.get("StrkPric"), r.get("OptnTp"))
            td = datetime.strptime(r["TradDt"].strip(), "%Y-%m-%d").date()
        except (ContractParseError, KeyError, ValueError) as exc:
            dropped += 1
            reasons[type(exc).__name__] = reasons.get(type(exc).__name__, 0) + 1
            continue
        dates.add(td)
        if not ident.is_option:
            fut_expiries.setdefault((ident.underlying, ident.instrument_type, td), set()).add(ident.expiry)
        parsed.append((r, ident, td))
    for r, ident, td in parsed:
        roll = classify_roll_position(
            td, ident.expiry, sorted(fut_expiries.get((ident.underlying, ident.instrument_type, td), []))
        ) if not ident.is_option else "n/a"
        out.append(FoBhavRow(
            trade_date=td, underlying=ident.underlying, instrument_type=ident.instrument_type,
            is_option=ident.is_option, expiry=ident.expiry, contract_month=ident.contract_month,
            strike=ident.strike, option_type=ident.option_type, contract_key=ident.contract_key,
            open=_f(r.get("OpnPric")), high=_f(r.get("HghPric")), low=_f(r.get("LwPric")),
            close=_f(r.get("ClsPric")), last=_f(r.get("LastPric")), prev_close=_f(r.get("PrvsClsgPric")),
            underlying_price=_f(r.get("UndrlygPric")), settle=_f(r.get("SttlmPric")),
            open_interest=_i(r.get("OpnIntrst")), change_in_oi=_i(r.get("ChngInOpnIntrst")),
            volume_contracts=_i(r.get("TtlTradgVol")), volume_value=_f(r.get("TtlTrfVal")),
            n_trades=_i(r.get("TtlNbOfTxsExctd")), lot_size=_i(r.get("NewBrdLotQty")),
            roll_position=roll, lineage=lg,
        ))
    return NormalizeResult(out, n, dropped, reasons, dates)


def _parse_trade_date_timestamp(raw: str, meta_key: str) -> date:
    """TIMESTAMP columns in legacy fo_bhav/cm_bhav files are meant to be the
    file's OWN trading date. parse_expiry() (contracts.py, shared with real
    contract-EXPIRY_DT parsing) handles every normal 4-digit-year vintage and
    correctly REFUSES a 2-digit year - genuinely ambiguous for an expiry
    date. But a TIMESTAMP field's job here is only to confirm a date we
    already independently know: meta.key, the same date the request URL was
    built from. A real 2020-07-13 CM legacy file was found (Phase 4 Stage B)
    using "13-Jul-20" (2-digit year) instead of the usual 4-digit form,
    which silently dropped every one of its 2001 real equity rows as
    unparseable. Resolve the ambiguity by cross-checking against meta.key
    rather than guessing a century - if the 2-digit-year parse doesn't land
    on the requested date, this still fails closed exactly like before."""
    try:
        return parse_expiry(raw)
    except ContractParseError:
        pass
    key_td = date(int(meta_key[:4]), int(meta_key[4:6]), int(meta_key[6:8]))
    try:
        two_digit_year_td = datetime.strptime(raw.strip(), "%d-%b-%y").date()
    except ValueError:
        raise ContractParseError(f"unparseable trade-date timestamp {raw!r}")
    if two_digit_year_td != key_td:
        raise ContractParseError(f"2-digit-year timestamp {raw!r} parses to {two_digit_year_td}, which does "
                                 f"not match the requested trade date {key_td} - refusing to guess the century")
    return key_td


# --- F&O bhavcopy: legacy fo<DDMMMYYYY>bhav -------------------------------

def normalize_fo_bhav_legacy(data: bytes, meta: RawMeta) -> NormalizeResult:
    assert_schema(meta.source_id, data)          # fail-closed on critical schema drift
    lines = _unzip_single_csv(data)
    rdr = csv.DictReader(lines)
    lg = _lineage(meta, "normalize_fo_bhav_legacy")
    out: list[FoBhavRow] = []
    dropped, reasons, dates = 0, {}, set()
    n = 0
    fut_expiries: dict[tuple, set] = {}          # keyed by (underlying, instrument_type, trade_date)
    parsed = []
    for r in rdr:
        n += 1
        try:
            ident = identity_from_legacy(r["INSTRUMENT"], r["SYMBOL"], r["EXPIRY_DT"],
                                         r.get("STRIKE_PR"), r.get("OPTION_TYP"))
            td = _parse_trade_date_timestamp(r["TIMESTAMP"], meta.key)          # TIMESTAMP is the trading date (03-JUN-2024)
        except (ContractParseError, KeyError, ValueError) as exc:
            dropped += 1
            reasons[type(exc).__name__] = reasons.get(type(exc).__name__, 0) + 1
            continue
        dates.add(td)
        if not ident.is_option:
            fut_expiries.setdefault((ident.underlying, ident.instrument_type, td), set()).add(ident.expiry)
        parsed.append((r, ident, td))
    for r, ident, td in parsed:
        roll = classify_roll_position(
            td, ident.expiry, sorted(fut_expiries.get((ident.underlying, ident.instrument_type, td), []))
        ) if not ident.is_option else "n/a"
        out.append(FoBhavRow(
            trade_date=td, underlying=ident.underlying, instrument_type=ident.instrument_type,
            is_option=ident.is_option, expiry=ident.expiry, contract_month=ident.contract_month,
            strike=ident.strike, option_type=ident.option_type, contract_key=ident.contract_key,
            open=_f(r.get("OPEN")), high=_f(r.get("HIGH")), low=_f(r.get("LOW")),
            close=_f(r.get("CLOSE")), last=None, prev_close=None,
            underlying_price=None,                    # legacy format has no underlying column
            settle=_f(r.get("SETTLE_PR")),
            open_interest=_i(r.get("OPEN_INT")), change_in_oi=_i(r.get("CHG_IN_OI")),
            volume_contracts=_i(r.get("CONTRACTS")),
            volume_value=(_f(r.get("VAL_INLAKH")) * 1e5 if _f(r.get("VAL_INLAKH")) is not None else None),
            n_trades=None, lot_size=None, roll_position=roll, lineage=lg,
        ))
    return NormalizeResult(out, n, dropped, reasons, dates)


# --- Cash-market bhavcopy (equity underlying close) ----------------
# Only what the basis join needs: the EOD close per ticker/series. Plain dicts
# (an internal join input, not a first-class research row). UDiFF and legacy
# emit the same shape: {trade_date, ticker, series, close, prev_close, src_*}.

def _cm_lineage_cols(lg: Lineage) -> dict:
    return {
        "src_source_id": lg.source_id, "src_file": lg.source_file,
        "src_sha256": lg.source_sha256, "src_retrieved_at": lg.retrieved_at,
        "src_code_version": lg.code_version, "src_transform": lg.transform,
        "src_pit_class": lg.pit_class,
    }


def normalize_cm_bhav_udiff(data: bytes, meta: RawMeta) -> NormalizeResult:
    assert_schema(meta.source_id, data)
    lines = _unzip_single_csv(data)
    rdr = csv.DictReader(lines)
    lg = _lineage(meta, "normalize_cm_bhav_udiff")
    out, dropped, reasons, dates = [], 0, {}, set()
    n = 0
    for r in rdr:
        n += 1
        try:
            td = datetime.strptime(r["TradDt"].strip(), "%Y-%m-%d").date()
            tkr = r["TckrSymb"].strip().upper()
        except (KeyError, ValueError) as exc:
            dropped += 1
            reasons[type(exc).__name__] = reasons.get(type(exc).__name__, 0) + 1
            continue
        dates.add(td)
        out.append({
            "trade_date": td, "ticker": tkr,
            "series": (r.get("SctySrs") or "").strip().upper(),
            "close": _f(r.get("ClsPric")), "prev_close": _f(r.get("PrvsClsgPric")),
            **_cm_lineage_cols(lg),
        })
    return NormalizeResult(out, n, dropped, reasons, dates)


def normalize_cm_bhav_legacy(data: bytes, meta: RawMeta) -> NormalizeResult:
    assert_schema(meta.source_id, data)
    lines = _unzip_single_csv(data)
    rdr = csv.DictReader(lines)
    lg = _lineage(meta, "normalize_cm_bhav_legacy")
    out, dropped, reasons, dates = [], 0, {}, set()
    n = 0
    for r in rdr:
        n += 1
        try:
            td = _parse_trade_date_timestamp(r["TIMESTAMP"], meta.key)            # e.g. 25-JUN-2024
            tkr = r["SYMBOL"].strip().upper()
        except (ContractParseError, KeyError, ValueError) as exc:
            dropped += 1
            reasons[type(exc).__name__] = reasons.get(type(exc).__name__, 0) + 1
            continue
        dates.add(td)
        out.append({
            "trade_date": td, "ticker": tkr,
            "series": (r.get("SERIES") or "").strip().upper(),
            "close": _f(r.get("CLOSE")), "prev_close": _f(r.get("PREVCLOSE")),
            **_cm_lineage_cols(lg),
        })
    return NormalizeResult(out, n, dropped, reasons, dates)


# --- Indices close (ind_close_all) --------------------------------
# Only the F&O-underlying indices are retained (NIFTY/BANKNIFTY/FINNIFTY/
# MIDCPNIFTY/NIFTYNXT50). Row shape: {trade_date, index_name, underlying_id,
# open, high, low, close, src_*}.

def normalize_index_close(data: bytes, meta: RawMeta) -> NormalizeResult:
    assert_schema(meta.source_id, data)
    from data.market_intel.symbols import INDEX_NAME_TO_UNDERLYING
    text = data.decode("utf-8", "replace")
    rdr = csv.DictReader(ln for ln in text.splitlines() if ln.strip())
    lg = _lineage(meta, "normalize_index_close")
    out, dropped, reasons, dates = [], 0, {}, set()
    n = 0
    for r in rdr:
        n += 1
        name = (r.get("Index Name") or "").strip()
        und = INDEX_NAME_TO_UNDERLYING.get(name)
        if und is None:
            continue                                    # not an F&O underlying index - skipped, not an error
        try:
            td = datetime.strptime(r["Index Date"].strip(), "%d-%m-%Y").date()
        except (KeyError, ValueError) as exc:
            dropped += 1
            reasons[type(exc).__name__] = reasons.get(type(exc).__name__, 0) + 1
            continue
        dates.add(td)
        out.append({
            "trade_date": td, "index_name": name, "underlying_id": und,
            "open": _f(r.get("Open Index Value")), "high": _f(r.get("High Index Value")),
            "low": _f(r.get("Low Index Value")), "close": _f(r.get("Closing Index Value")),
            "src_source_id": lg.source_id, "src_file": lg.source_file,
            "src_sha256": lg.source_sha256, "src_retrieved_at": lg.retrieved_at,
            "src_code_version": lg.code_version, "src_transform": lg.transform,
            "src_pit_class": lg.pit_class,
        })
    return NormalizeResult(out, n, dropped, reasons, dates)


# --- Participant-wise OI / VOL ----------------------------------------

_PARTICIPANT_COLMAP = [
    "fut_idx_long", "fut_idx_short", "fut_stk_long", "fut_stk_short",
    "opt_idx_call_long", "opt_idx_put_long", "opt_idx_call_short", "opt_idx_put_short",
    "opt_stk_call_long", "opt_stk_put_long", "opt_stk_call_short", "opt_stk_put_short",
    "total_long", "total_short",
]


def normalize_participant(data: bytes, meta: RawMeta, *, measure: str) -> NormalizeResult:
    assert_schema(meta.source_id, data)          # fail-closed: positional parser, order matters
    text = data.decode("utf-8", "replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    lg = _lineage(meta, f"normalize_participant_{measure}")
    skip = participant_header_skip(meta.source_id, text)
    # meta.key is the exact trading date this file was FETCHED for (the same
    # value used to build the request URL - see fetch_participant_oi). Some
    # vintages carry no in-file date at all (no title row): meta.key is then
    # the ONLY source of trade_date, not an invented one.
    key_td = date(int(meta.key[:4]), int(meta.key[4:6]), int(meta.key[6:8]))
    # title row (when present): '"...as on Jun 02, 2025"...'. Observed vintages
    # vary the month spelling (abbreviated "Jun" vs full "June"), and the
    # punctuation around the year: a plain ", 2025"; a doubled-double-quote
    # CSV escape like ',"2023"""""' with no preceding space; no comma at all
    # ("Aug 05 2019", real 2019-08-05 file); or a comma preceded by a space
    # instead of following the day directly ("Feb 28 ,2020", real 2020-02-28
    # file) - all found via the Phase 4 Stage A/B backfill. Tolerate all of
    # these without inventing any date: the day/month/year always come from
    # real digits and letters present in the source title.
    title_td = None
    if skip == 1:
        title = lines[0]
        m = re.search(r"([A-Za-z]+)\s+(\d{1,2})\s*,?[\s\"]*(\d{4})", title)
        if m:
            month, day, year = m.group(1), int(m.group(2)), m.group(3)
            for fmt in ("%b %d, %Y", "%B %d, %Y"):
                try:
                    title_td = datetime.strptime(f"{month} {day}, {year}", fmt).date()
                    break
                except ValueError:
                    continue
            if title_td is None:
                # the day/year parsed but the month name itself didn't (e.g. a
                # genuine NSE typo like "Decemebr" for "December", seen in the
                # real 2018-12-03 file) - NOT a new title format, just a garbled
                # spelling of a real month. Fall back to the independently-known
                # request date ONLY if its day/year agree with what the title
                # itself says; otherwise this is a real ambiguity, not a typo,
                # and must not be guessed away.
                if (day, year) != (key_td.day, str(key_td.year)):
                    raise ValueError(f"participant title date has an unparseable month {month!r} AND its "
                                     f"day/year ({day}, {year}) disagree with the requested trade date "
                                     f"{key_td} - refusing to guess: {title!r}")
                title_td = key_td
        else:
            # some real vintages truncate the title with NO year at all
            # ("...as on Jun 08,,,,,,,,,," - real 2021-06-08 file). Month and
            # day are still there: accept the independently-known request date
            # ONLY if the title's own month + day agree with it, else fail
            # closed (same rule as the month-typo path above, just missing a
            # different field).
            m2 = re.search(r"as\s+on\s+([A-Za-z]+)\s+(\d{1,2})\b", title, re.I)
            tmonth = None
            if m2:
                for fmt in ("%b", "%B"):
                    try:
                        tmonth = datetime.strptime(m2.group(1), fmt).month
                        break
                    except ValueError:
                        continue
            if not m2 or tmonth is None:
                raise ValueError(f"could not parse the 'as on <date>' from participant title row: {title!r}")
            tday = int(m2.group(2))
            if (tmonth, tday) != (key_td.month, key_td.day):
                raise ValueError(f"participant title row carries no year and its month/day "
                                 f"({m2.group(1)!r} {tday}) do not match the requested trade date "
                                 f"{key_td} - refusing to guess: {title!r}")
            title_td = key_td
    # where a title date WAS cleanly parsed, cross-check it against meta.key
    # rather than trusting either blindly - a real source/requested-date
    # mismatch was already found this way once for index_close in Phase 3.
    if title_td is not None and title_td != key_td:
        raise ValueError(f"participant file title date {title_td} does not match the requested "
                         f"trade date {key_td} (key={meta.key!r}) - refusing to silently pick one")
    td = title_td if title_td is not None else key_td

    rdr = csv.reader(lines[skip:])
    header = [h.strip() for h in next(rdr)]
    out, dropped, reasons = [], 0, {}
    n = 0
    for row in rdr:
        if not row or not row[0].strip():
            continue
        n += 1
        cells = [c.strip() for c in row]
        participant = cells[0]
        pu = participant.upper()
        if pu == "TOTAL":
            # the file's own aggregate row - a derived sum, not a participant.
            # Excluded from the primitive participant set; downstream code can
            # re-sum Client+DII+FII+Pro and cross-check against it if desired.
            dropped += 1
            reasons["aggregate_total_row_excluded"] = reasons.get("aggregate_total_row_excluded", 0) + 1
            continue
        if pu not in ("CLIENT", "DII", "FII", "PRO"):
            dropped += 1
            reasons["unknown_participant"] = reasons.get("unknown_participant", 0) + 1
            continue
        vals = [_i(c) for c in cells[1:15]]
        if any(v is None for v in vals):
            dropped += 1
            reasons["non_numeric_cell"] = reasons.get("non_numeric_cell", 0) + 1
            continue
        kw = dict(zip(_PARTICIPANT_COLMAP, vals))
        out.append(ParticipantRow(trade_date=td, participant=participant, measure=measure, lineage=lg, **kw))
    return NormalizeResult(out, n, dropped, reasons, {td})


# --- FII/DII cash provisional ----------------------------------------

def normalize_fiidii_cash(data: bytes, meta: RawMeta) -> NormalizeResult:
    assert_schema(meta.source_id, data)          # fail-closed on critical schema drift
    payload = json.loads(data)
    lg = _lineage(meta, "normalize_fiidii_cash")
    out, dropped, reasons, dates = [], 0, {}, set()
    n = 0
    for item in payload:
        n += 1
        try:
            td = datetime.strptime(item["date"].strip(), "%d-%b-%Y").date()
            cat_raw = item["category"].strip().upper()
            cat = "FII" if cat_raw.startswith("FII") else ("DII" if cat_raw.startswith("DII") else cat_raw)
            buy, sell, net = float(item["buyValue"]), float(item["sellValue"]), float(item["netValue"])
        except (KeyError, ValueError) as exc:
            dropped += 1
            reasons[type(exc).__name__] = reasons.get(type(exc).__name__, 0) + 1
            continue
        dates.add(td)
        out.append(FiiDiiCashRow(
            trade_date=td, category=cat, buy_value_cr=buy, sell_value_cr=sell,
            net_value_cr=net, provisional=True, lineage=lg,
        ))
    return NormalizeResult(out, n, dropped, reasons, dates)
