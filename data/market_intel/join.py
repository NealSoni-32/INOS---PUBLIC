"""Minimal deterministic legacy-F&O -> underlying-price join (directive P1).

Legacy ``fo<DDMMMYYYY>bhav`` rows have no ``UndrlygPric`` column, so basis for
that era needs the underlying close from elsewhere. This does the SMALLEST such
join: exact ``(trade_date, underlying)`` against a normalised CM bhavcopy.

Hard rules:
  * exact trading date only - NO forward-fill
  * NO nearest-date matching
  * NO future-date fallback
  * a miss returns ``(None, None, reason)`` - basis then stays ``None`` and the
    reason travels into lineage

Index-futures underlyings (NIFTY, BANKNIFTY, ...) are NOT in the CM segment;
their close comes from the NSE index-close file, which is not a registered
source. For those this join returns ``None`` with that reason - it does not
guess.
"""
from __future__ import annotations

from datetime import date

#: CM series that represent a normal tradeable equity line.
_EQUITY_SERIES = {"EQ", "BE", "BZ", "BT", "IL", "SM", "ST"}


def _as_date(v) -> date:
    return date.fromisoformat(v) if isinstance(v, str) else v


def build_cm_price_index(cm_rows: list[dict]) -> dict[tuple, tuple]:
    """``{(trade_date, ticker): (close, cm_row)}`` for equity-series rows with a
    close. A duplicate (date, ticker) keeps the first and is otherwise ignored -
    the caller can dedupe upstream if that ever happens."""
    idx: dict[tuple, tuple] = {}
    for r in cm_rows:
        if r.get("series") in _EQUITY_SERIES and r.get("close") is not None:
            key = (_as_date(r["trade_date"]), r["ticker"].upper())
            idx.setdefault(key, (r["close"], r))
    return idx


def underlying_price_for(fo_row: dict, cm_price_index: dict[tuple, tuple]):
    """-> ``(price | None, cm_row | None, reason)``."""
    itype = fo_row.get("instrument_type", "")
    if itype in ("INDEX_FUT", "INDEX_OPT", "VIX_FUT"):
        return None, None, ("index underlying is not in the CM segment; needs the NSE "
                            "index-close source (not registered) - basis left None, not guessed")
    td = _as_date(fo_row["trade_date"])
    und = str(fo_row["underlying"]).upper()
    hit = cm_price_index.get((td, und))
    if hit is None:
        return None, None, (f"no CM equity-series row for ({td.isoformat()}, {und}) - "
                            "no forward-fill / nearest-date / future fallback applied")
    price, cm_row = hit
    return price, cm_row, "exact (trade_date, underlying) CM equity-series close"
