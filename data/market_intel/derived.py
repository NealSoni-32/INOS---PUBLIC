"""Deterministic derived metrics (CEO directive 2026-09-03, §6).

Pure functions over normalised rows. No ML, no optimisation, no trading
signal. Every derived row carries:
  * ``pit_class`` - the weakest RAW PIT class of its inputs (``weakest_raw``),
    so a consumer can tell at a glance whether the number is safe for
    PIT-sensitive research (a metric touching any PIT_UNCERTAIN source stays
    PIT_UNCERTAIN here);
  * ``inputs`` - the exact source file(s)/sha256/fields it was computed from.
Where a required input is missing, the output is ``None`` - nothing is invented.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from data.market_intel.pit import weakest_raw

_UNKNOWN_PIT = "PIT_UNKNOWN"


def _pit(*rows: dict) -> str:
    return weakest_raw(*[r.get("src_pit_class", _UNKNOWN_PIT) for r in rows]).value


# --- futures basis --------------------------------------------------


@dataclass(frozen=True)
class BasisRow:
    trade_date: date
    underlying: str
    expiry: date
    roll_position: str
    futures_price: float | None
    underlying_price: float | None
    basis: float | None
    basis_pct: float | None
    annualized_basis_pct: float | None   # SIMPLE (non-compounded) annualisation, CALENDAR days
    calendar_days_to_expiry: int | None
    pit_class: str
    inputs: dict            # lineage: which fields on which contract_key


def compute_basis(fut_row: dict, underlying_price: float | None = None,
                  underlying_row: dict | None = None) -> BasisRow:
    """``basis = futures_close - underlying_price``.

    ``underlying_price`` may be passed explicitly (e.g. from a CM-bhav join for
    legacy-era rows, which have no ``UndrlygPric`` column); otherwise the F&O
    row's own ``underlying_price`` is used. ``underlying_row`` (the CM-bhav row
    the price came from) is recorded in lineage when supplied. If no underlying
    price is available, ``basis`` and everything downstream are ``None`` - not
    guessed.

    ``annualized_basis_pct = basis_pct * 365 / dte`` is a SIMPLE annualisation
    over CALENDAR days - a diagnostic, NOT a cost-of-carry model.
    """
    fp = fut_row.get("close")
    up = underlying_price if underlying_price is not None else fut_row.get("underlying_price")
    td = date.fromisoformat(fut_row["trade_date"]) if isinstance(fut_row["trade_date"], str) else fut_row["trade_date"]
    exp = date.fromisoformat(fut_row["expiry"]) if isinstance(fut_row["expiry"], str) else fut_row["expiry"]
    dte = (exp - td).days if exp and td else None
    basis = (fp - up) if (fp is not None and up is not None) else None
    basis_pct = (basis / up * 100.0) if (basis is not None and up not in (None, 0)) else None
    ann = basis_pct * (365.0 / dte) if (basis_pct is not None and dte and dte > 0) else None
    price_src = "cm_join" if underlying_price is not None else "fo_row.underlying_price"
    contributing = [fut_row] + ([underlying_row] if underlying_row is not None else [])
    return BasisRow(
        trade_date=td, underlying=fut_row["underlying"], expiry=exp,
        roll_position=fut_row.get("roll_position", "unknown"),
        futures_price=fp, underlying_price=up, basis=basis, basis_pct=basis_pct,
        annualized_basis_pct=ann, calendar_days_to_expiry=dte,
        pit_class=_pit(*contributing),
        inputs={"contract_key": fut_row["contract_key"],
                "fields": ["close", "expiry", "trade_date"],
                "underlying_price_source": price_src,
                "fo_src_file": fut_row.get("src_file"), "fo_src_sha256": fut_row.get("src_sha256"),
                "cm_src_file": (underlying_row or {}).get("src_file"),
                "cm_src_sha256": (underlying_row or {}).get("src_sha256")},
    )


# --- OI change + price/OI quadrant --------------------------------

@dataclass(frozen=True)
class OIChangeRow:
    trade_date: date
    contract_key: str
    open_interest: int | None
    prev_open_interest: int | None
    delta_oi: int | None
    delta_oi_pct: float | None
    price: float | None
    prev_price: float | None
    delta_price: float | None
    price_oi_quadrant: str | None     # long_buildup / short_buildup / long_unwinding / short_covering / flat
    pit_class: str
    inputs: dict


def compute_oi_change(row: dict, prev_row: dict | None) -> OIChangeRow:
    td = date.fromisoformat(row["trade_date"]) if isinstance(row["trade_date"], str) else row["trade_date"]
    oi, pc = row.get("open_interest"), row.get("close")
    poi = prev_row.get("open_interest") if prev_row else None
    ppc = prev_row.get("close") if prev_row else None
    # prefer the source's own change_in_oi when a prev row is unavailable
    d_oi = (oi - poi) if (oi is not None and poi is not None) else row.get("change_in_oi")
    d_oi_pct = (d_oi / poi * 100.0) if (d_oi is not None and poi not in (None, 0)) else None
    d_px = (pc - ppc) if (pc is not None and ppc is not None) else None
    quad = None
    if d_oi is not None and d_px is not None:
        if d_px > 0 and d_oi > 0:
            quad = "long_buildup"
        elif d_px < 0 and d_oi > 0:
            quad = "short_buildup"
        elif d_px < 0 and d_oi < 0:
            quad = "long_unwinding"
        elif d_px > 0 and d_oi < 0:
            quad = "short_covering"
        else:
            quad = "flat"
    return OIChangeRow(
        trade_date=td, contract_key=row["contract_key"], open_interest=oi, prev_open_interest=poi,
        delta_oi=d_oi, delta_oi_pct=d_oi_pct, price=pc, prev_price=ppc, delta_price=d_px,
        price_oi_quadrant=quad,
        pit_class=_pit(*([row] + ([prev_row] if prev_row else []))),
        inputs={"fields": ["open_interest", "close", "change_in_oi"],
                "src_file": row.get("src_file"), "src_sha256": row.get("src_sha256"),
                "prev_src_file": prev_row.get("src_file") if prev_row else None,
                "prev_src_sha256": prev_row.get("src_sha256") if prev_row else None},
    )


# --- front-month OI share (NOT a rollover metric) ----------------
#
# D2 remediation: the previous name `rollover_pct` was misleading. This is a
# STATIC end-of-day distribution snapshot - how futures open interest is split
# across the near / next / far contracts on ONE trading date. It is NOT the
# expiry-window rollover FLOW (OI migrating from the expiring contract into the
# next as expiry approaches). NO true rollover metric exists in this pipeline
# yet; implementing one is deferred to the warehouse phase, where multi-day OI
# history makes a real near->next transfer measurable.

@dataclass(frozen=True)
class FrontMonthOiShareRow:
    trade_date: date
    underlying: str
    near_expiry: date | None
    next_expiry: date | None
    near_oi: int | None
    next_oi: int | None
    far_oi: int | None
    total_oi: int | None
    front_month_oi_share_pct: float | None   # near_oi / total_oi * 100  (share IN the front month)
    oi_outside_front_month_pct: float | None  # 100 - front_month_oi_share_pct
    near_next_calendar_spread: float | None   # next futures close - near futures close (NOT a spot basis)
    n_unknown_roll_rows: int                  # futures rows whose roll position could not be classified
    unknown_roll_oi: int                      # their OI, EXCLUDED from the buckets above - surfaced, not hidden
    pit_class: str
    inputs: dict


def compute_front_month_oi_share(fut_rows_for_underlying_on_date: list[dict]) -> FrontMonthOiShareRow:
    """Given every INDEX_FUT / STOCK_FUT row for one underlying on one trading
    date, snapshot how open interest is distributed across near / next / far.

    Rows whose ``roll_position`` is not near/next/far (``"unknown"`` /
    ``"expired"``) are NOT dropped silently - their count and OI are reported in
    ``n_unknown_roll_rows`` / ``unknown_roll_oi`` so a consumer knows the
    buckets are partial.
    """
    rows = [r for r in fut_rows_for_underlying_on_date if not r.get("is_option", False)]
    if not rows:
        raise ValueError("compute_front_month_oi_share needs at least one futures row")
    td = date.fromisoformat(rows[0]["trade_date"]) if isinstance(rows[0]["trade_date"], str) else rows[0]["trade_date"]
    und = rows[0]["underlying"]

    near = next_ = None
    far_oi, far_present = 0, False
    n_unknown, unknown_oi = 0, 0
    for r in rows:
        rp = r.get("roll_position")
        if rp == "near":
            near = r
        elif rp == "next":
            next_ = r
        elif rp == "far":
            far_oi += (r.get("open_interest") or 0)
            far_present = True
        else:
            n_unknown += 1
            unknown_oi += (r.get("open_interest") or 0)

    near_oi = near.get("open_interest") if near else None
    next_oi = next_.get("open_interest") if next_ else None
    far_oi = far_oi if far_present else None
    parts = [v for v in (near_oi, next_oi, far_oi) if v is not None]
    total = sum(parts) if parts else None
    front_share = (near_oi / total * 100.0) if (total and near_oi is not None) else None
    outside = (100.0 - front_share) if front_share is not None else None
    spread = None
    if near and next_ and near.get("close") is not None and next_.get("close") is not None:
        spread = next_["close"] - near["close"]
    return FrontMonthOiShareRow(
        trade_date=td, underlying=und,
        near_expiry=_as_date(near.get("expiry")) if near else None,
        next_expiry=_as_date(next_.get("expiry")) if next_ else None,
        near_oi=near_oi, next_oi=next_oi, far_oi=far_oi, total_oi=total,
        front_month_oi_share_pct=front_share, oi_outside_front_month_pct=outside,
        near_next_calendar_spread=spread,
        n_unknown_roll_rows=n_unknown, unknown_roll_oi=unknown_oi,
        pit_class=_pit(*rows),
        inputs={"fields": ["open_interest", "close", "roll_position"],
                "contract_keys": [r["contract_key"] for r in rows],
                "src_files": sorted({r.get("src_file") for r in rows}),
                "src_sha256_by_contract": {r["contract_key"]: r.get("src_sha256") for r in rows}},
    )


def _as_date(v):
    return date.fromisoformat(v) if isinstance(v, str) else v


# --- participant positioning + FII/DII net flow -----------------
#
# The participant file is END-OF-DAY OPEN INTEREST in NUMBER OF CONTRACTS, per
# participant category (Client / DII / FII / Pro). NOT volume, NOT notional,
# NOT delta-adjusted exposure. Futures OI is linear so `long - short` is a
# meaningful net position (in contracts, per underlying class). Option OI is
# NOT: a long call is bullish and a long put bearish, so call-long + put-long
# is not a directional quantity - the raw four buckets are exposed instead and
# NO net option figure is computed.

#: Why a notional (contracts x price x lot size) form is never produced here
#: (CEO directive 2026-09-11: "both normalised forms... raw contract counts
#: never reach a feature" - ratio is the default, notional secondary, but
#: notional still must not be fabricated). participant_oi is aggregated
#: across every underlying in the leg with no embedded price or lot size; a
#: real notional figure needs a per-contract price/lot-size join this source
#: cannot provide. Stated once and carried on every row rather than silently
#: omitted, so a reader never mistakes "not built" for "checked and empty".
NOTIONAL_UNAVAILABLE_REASON = (
    "participant_oi has no embedded price or lot size and is aggregated across "
    "every underlying in the leg - a genuine notional figure would need a "
    "per-contract price/lot-size join this source cannot provide; not fabricated"
)


@dataclass(frozen=True)
class ParticipantPositioningRow:
    trade_date: date
    participant: str
    measure: str                             # "oi" (open interest) | "vol" (contracts traded)
    net_fut_idx_oi_contracts: int            # index-futures  long OI - short OI  (contracts) - diagnostic, not a feature input
    net_fut_stk_oi_contracts: int            # stock-futures  long OI - short OI  (contracts) - diagnostic, not a feature input
    net_total_oi_contracts: int              # stated total_long - total_short    (contracts) - diagnostic, not a feature input
    # DEFAULT feature form: net position as a share of that day's total gross
    # OI in the same leg, summed across all four participant categories. None
    # when the day's peer rows weren't supplied (day_totals) or that leg's
    # market-wide OI is zero that day - never fabricated as 0.
    net_fut_idx_oi_share: float | None
    net_fut_stk_oi_share: float | None
    net_total_oi_share: float | None
    notional_unavailable_reason: str         # secondary form; see NOTIONAL_UNAVAILABLE_REASON
    fut_idx_long_short_ratio: float | None
    # raw index-option OI buckets, NOT netted (a call-long + put-long sum is not directional)
    opt_idx_call_long: int
    opt_idx_put_long: int
    opt_idx_call_short: int
    opt_idx_put_short: int
    pit_class: str
    inputs: dict


def _oi_share(net: float, gross_keys: tuple[str, str], day_totals: dict | None) -> float | None:
    if not day_totals:
        return None
    total_gross = day_totals.get(gross_keys[0], 0) + day_totals.get(gross_keys[1], 0)
    return (net / total_gross) if total_gross else None


def compute_participant_positioning(row: dict, day_totals: dict[str, float] | None = None) -> ParticipantPositioningRow:
    """``day_totals`` is that (trade_date, measure)'s summed raw buckets across
    all participant categories - see ``build_participant_positioning``'s
    grouping. Without it (e.g. a single row examined in isolation) the share
    fields are None: a share cannot be computed from one participant alone,
    and this module invents nothing missing."""
    td = date.fromisoformat(row["trade_date"]) if isinstance(row["trade_date"], str) else row["trade_date"]
    ratio = (row["fut_idx_long"] / row["fut_idx_short"]) if row["fut_idx_short"] else None
    net_fut_idx = row["fut_idx_long"] - row["fut_idx_short"]
    net_fut_stk = row["fut_stk_long"] - row["fut_stk_short"]
    net_total = row["total_long"] - row["total_short"]
    return ParticipantPositioningRow(
        trade_date=td, participant=row["participant"], measure=row["measure"],
        net_fut_idx_oi_contracts=net_fut_idx,
        net_fut_stk_oi_contracts=net_fut_stk,
        net_total_oi_contracts=net_total,
        net_fut_idx_oi_share=_oi_share(net_fut_idx, ("fut_idx_long", "fut_idx_short"), day_totals),
        net_fut_stk_oi_share=_oi_share(net_fut_stk, ("fut_stk_long", "fut_stk_short"), day_totals),
        net_total_oi_share=_oi_share(net_total, ("total_long", "total_short"), day_totals),
        notional_unavailable_reason=NOTIONAL_UNAVAILABLE_REASON,
        fut_idx_long_short_ratio=ratio,
        opt_idx_call_long=row["opt_idx_call_long"], opt_idx_put_long=row["opt_idx_put_long"],
        opt_idx_call_short=row["opt_idx_call_short"], opt_idx_put_short=row["opt_idx_put_short"],
        pit_class=_pit(row),
        inputs={"fields": [k for k in row if k.startswith(("fut_", "opt_", "total_"))],
                "src_file": row.get("src_file"), "src_sha256": row.get("src_sha256"),
                "units": "contracts of end-of-day open interest"},
    )


@dataclass(frozen=True)
class FiiDiiNetFlowRow:
    trade_date: date
    fii_net_cr: float | None
    dii_net_cr: float | None
    combined_net_cr: float | None
    provisional: bool
    pit_class: str                           # PIT_UNCERTAIN as long as any input is provisional
    inputs: dict


def compute_fiidii_net_flow(rows_for_date: list[dict]) -> FiiDiiNetFlowRow:
    by_cat = {r["category"]: r for r in rows_for_date}
    td_raw = rows_for_date[0]["trade_date"]
    td = date.fromisoformat(td_raw) if isinstance(td_raw, str) else td_raw
    fii = by_cat.get("FII", {}).get("net_value_cr")
    dii = by_cat.get("DII", {}).get("net_value_cr")
    combined = (fii + dii) if (fii is not None and dii is not None) else None
    return FiiDiiNetFlowRow(
        trade_date=td, fii_net_cr=fii, dii_net_cr=dii, combined_net_cr=combined,
        provisional=any(r.get("provisional", True) for r in rows_for_date),
        pit_class=_pit(*rows_for_date),
        inputs={"fields": ["net_value_cr"],
                "src_files": sorted({r.get("src_file") for r in rows_for_date}),
                "src_sha256": sorted({r.get("src_sha256") for r in rows_for_date if r.get("src_sha256")})},
    )
