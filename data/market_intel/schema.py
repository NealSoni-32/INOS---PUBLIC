"""Normalised row schemas + column contracts (CEO directive 2026-09-03, §4).

Every normalised row carries a :class:`Lineage` block: which raw file produced
it, when that file was retrieved, its sha256, the code version, and the
transform name. No row exists without lineage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Lineage:
    source_id: str
    source_file: str            # the raw file name/key
    source_sha256: str
    retrieved_at: str           # ISO-8601 UTC
    code_version: str
    transform: str              # e.g. "normalize_fo_bhav_udiff"
    pit_class: str


# --- F&O per-contract daily row -------------------------------------------

FO_BHAV_COLUMNS: tuple[str, ...] = (
    "trade_date", "underlying", "instrument_type", "is_option", "expiry",
    "contract_month", "strike", "option_type", "contract_key",
    "open", "high", "low", "close", "last", "prev_close", "underlying_price",
    "settle", "open_interest", "change_in_oi", "volume_contracts", "volume_value",
    "n_trades", "lot_size", "roll_position",
    "src_source_id", "src_file", "src_sha256", "src_retrieved_at", "src_code_version",
    "src_transform", "src_pit_class",
)


@dataclass(frozen=True)
class FoBhavRow:
    trade_date: date
    underlying: str
    instrument_type: str
    is_option: bool
    expiry: date
    contract_month: str
    strike: float | None
    option_type: str | None
    contract_key: str
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    last: float | None
    prev_close: float | None
    underlying_price: float | None
    settle: float | None
    open_interest: int | None
    change_in_oi: int | None
    volume_contracts: int | None
    volume_value: float | None
    n_trades: int | None
    lot_size: int | None
    roll_position: str
    lineage: Lineage

    def as_record(self) -> dict:
        d = {
            "trade_date": self.trade_date.isoformat(),
            "underlying": self.underlying, "instrument_type": self.instrument_type,
            "is_option": self.is_option, "expiry": self.expiry.isoformat(),
            "contract_month": self.contract_month, "strike": self.strike,
            "option_type": self.option_type, "contract_key": self.contract_key,
            "open": self.open, "high": self.high, "low": self.low, "close": self.close,
            "last": self.last, "prev_close": self.prev_close,
            "underlying_price": self.underlying_price, "settle": self.settle,
            "open_interest": self.open_interest, "change_in_oi": self.change_in_oi,
            "volume_contracts": self.volume_contracts, "volume_value": self.volume_value,
            "n_trades": self.n_trades, "lot_size": self.lot_size,
            "roll_position": self.roll_position,
        }
        lg = self.lineage
        d.update({
            "src_source_id": lg.source_id, "src_file": lg.source_file, "src_sha256": lg.source_sha256,
            "src_retrieved_at": lg.retrieved_at, "src_code_version": lg.code_version,
            "src_transform": lg.transform, "src_pit_class": lg.pit_class,
        })
        return d


# --- Participant-wise OI / VOL daily row ---------------------------------

PARTICIPANT_COLUMNS: tuple[str, ...] = (
    "trade_date", "participant", "measure",              # measure: "oi" | "vol"
    "fut_idx_long", "fut_idx_short", "fut_stk_long", "fut_stk_short",
    "opt_idx_call_long", "opt_idx_put_long", "opt_idx_call_short", "opt_idx_put_short",
    "opt_stk_call_long", "opt_stk_put_long", "opt_stk_call_short", "opt_stk_put_short",
    "total_long", "total_short",
    "src_source_id", "src_file", "src_sha256", "src_retrieved_at", "src_code_version",
    "src_transform", "src_pit_class",
)


@dataclass(frozen=True)
class ParticipantRow:
    trade_date: date
    participant: str            # "Client" | "DII" | "FII" | "Pro"
    measure: str                # "oi" | "vol"
    fut_idx_long: int
    fut_idx_short: int
    fut_stk_long: int
    fut_stk_short: int
    opt_idx_call_long: int
    opt_idx_put_long: int
    opt_idx_call_short: int
    opt_idx_put_short: int
    opt_stk_call_long: int
    opt_stk_put_long: int
    opt_stk_call_short: int
    opt_stk_put_short: int
    total_long: int
    total_short: int
    lineage: Lineage

    def as_record(self) -> dict:
        base = {k: getattr(self, k) for k in PARTICIPANT_COLUMNS if hasattr(self, k)}
        base["trade_date"] = self.trade_date.isoformat()
        lg = self.lineage
        base.update({
            "src_source_id": lg.source_id, "src_file": lg.source_file, "src_sha256": lg.source_sha256,
            "src_retrieved_at": lg.retrieved_at, "src_code_version": lg.code_version,
            "src_transform": lg.transform, "src_pit_class": lg.pit_class,
        })
        return base


# --- FII/DII cash provisional row --------------------------------------

FIIDII_COLUMNS: tuple[str, ...] = (
    "trade_date", "category", "buy_value_cr", "sell_value_cr", "net_value_cr", "provisional",
    "src_source_id", "src_file", "src_sha256", "src_retrieved_at", "src_code_version",
    "src_transform", "src_pit_class",
)


@dataclass(frozen=True)
class FiiDiiCashRow:
    trade_date: date
    category: str               # "FII" | "DII"
    buy_value_cr: float
    sell_value_cr: float
    net_value_cr: float
    provisional: bool
    lineage: Lineage

    def as_record(self) -> dict:
        d = {
            "trade_date": self.trade_date.isoformat(), "category": self.category,
            "buy_value_cr": self.buy_value_cr, "sell_value_cr": self.sell_value_cr,
            "net_value_cr": self.net_value_cr, "provisional": self.provisional,
        }
        lg = self.lineage
        d.update({
            "src_source_id": lg.source_id, "src_file": lg.source_file, "src_sha256": lg.source_sha256,
            "src_retrieved_at": lg.retrieved_at, "src_code_version": lg.code_version,
            "src_transform": lg.transform, "src_pit_class": lg.pit_class,
        })
        return d
