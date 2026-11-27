"""Contract identity normalisation (CEO directive 2026-09-03, §4).

Turns the many surface forms of an NSE derivative into a stable identity:
underlying, instrument type, expiry date, contract month, and (for options)
strike + option type. Also classifies a contract's roll position (near / next
/ far) among the live expiries for its underlying on a given trading date.

No destructive overwrite anywhere: this module is pure functions over rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}

#: legacy INSTRUMENT code  -> (instrument_type, is_option)
_LEGACY_INSTR = {
    "FUTIDX": ("INDEX_FUT", False), "OPTIDX": ("INDEX_OPT", True),
    "FUTSTK": ("STOCK_FUT", False), "OPTSTK": ("STOCK_OPT", True),
    "FUTIVX": ("VIX_FUT", False),
}
#: UDiFF FinInstrmTp -> (instrument_type, is_option)
_UDIFF_INSTR = {
    "IDF": ("INDEX_FUT", False), "IDO": ("INDEX_OPT", True),
    "STF": ("STOCK_FUT", False), "STO": ("STOCK_OPT", True),
}


class ContractParseError(ValueError):
    """A contract row could not be resolved to a stable identity."""


@dataclass(frozen=True)
class ContractIdentity:
    underlying: str            # e.g. "NIFTY", "BANKNIFTY", "RELIANCE"
    instrument_type: str       # INDEX_FUT / INDEX_OPT / STOCK_FUT / STOCK_OPT / VIX_FUT
    is_option: bool
    expiry: date
    contract_month: str        # "YYYY-MM" of the expiry
    strike: float | None       # options only
    option_type: str | None    # "CE" / "PE", options only
    #: a deterministic, collision-free key for this exact contract
    contract_key: str


def parse_expiry(raw: str) -> date:
    """Accepts '26-Jun-2024', '2025-06-26', '26JUN2024', '26-JUN-2024'."""
    s = raw.strip()
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d%b%Y", "%d-%B-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    # last resort: DDMMMYYYY upper
    su = s.upper().replace("-", "")
    if len(su) == 9 and su[2:5] in _MONTHS:
        try:
            return date(int(su[5:]), _MONTHS[su[2:5]], int(su[:2]))
        except ValueError:
            pass
    raise ContractParseError(f"unparseable expiry {raw!r}")


def _clean_strike(raw) -> float | None:
    try:
        v = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return None if v == 0.0 else v


def identity_from_legacy(instrument: str, symbol: str, expiry_dt: str, strike_pr, option_typ) -> ContractIdentity:
    key = _LEGACY_INSTR.get(instrument.strip().upper())
    if key is None:
        raise ContractParseError(f"unknown legacy INSTRUMENT {instrument!r}")
    itype, is_opt = key
    exp = parse_expiry(expiry_dt)
    strike = _clean_strike(strike_pr) if is_opt else None
    otyp = (option_typ or "").strip().upper() if is_opt else None
    if is_opt and otyp not in ("CE", "PE"):
        raise ContractParseError(f"option row with OPTION_TYP {option_typ!r}")
    return _build(symbol.strip().upper(), itype, is_opt, exp, strike, otyp)


def identity_from_udiff(fin_instrm_tp: str, tckr_symb: str, xpry_dt: str, strk_pric, optn_tp) -> ContractIdentity:
    key = _UDIFF_INSTR.get(fin_instrm_tp.strip().upper())
    if key is None:
        raise ContractParseError(f"unknown UDiFF FinInstrmTp {fin_instrm_tp!r}")
    itype, is_opt = key
    exp = parse_expiry(xpry_dt)
    strike = _clean_strike(strk_pric) if is_opt else None
    otyp = (optn_tp or "").strip().upper() if is_opt else None
    if is_opt and otyp not in ("CE", "PE"):
        raise ContractParseError(f"option row with OptnTp {optn_tp!r}")
    return _build(tckr_symb.strip().upper(), itype, is_opt, exp, strike, otyp)


def _build(underlying, itype, is_opt, exp: date, strike, otyp) -> ContractIdentity:
    cm = f"{exp.year:04d}-{exp.month:02d}"
    if is_opt:
        ck = f"{underlying}|{itype}|{exp.isoformat()}|{otyp}|{strike:g}"
    else:
        ck = f"{underlying}|{itype}|{exp.isoformat()}"
    return ContractIdentity(underlying, itype, is_opt, exp, cm, strike, otyp, ck)


def classify_roll_position(trade_dt: date, expiry: date, live_expiries: list[date]) -> str:
    """Where this expiry sits among the underlying's live futures expiries on
    ``trade_dt`` — 'near' (front), 'next', 'far', or 'expired' / 'unknown'."""
    if expiry < trade_dt:
        return "expired"
    fut = sorted({e for e in live_expiries if e >= trade_dt})
    if not fut or expiry not in fut:
        return "unknown"
    idx = fut.index(expiry)
    return {0: "near", 1: "next"}.get(idx, "far")
