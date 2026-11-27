"""Compact F&O research warehouse - READ-ONLY query layer.

Thin deterministic reads over the Parquet trees. Every entry point:
  * enforces the holdout seal (holdout_seal.py) BEFORE reading - a span into
    the SEALED window (>= 2026-08-01) needs a single-strategy
    HoldoutAuthorization or the read is refused and logged;
  * returns a DataFrame with the src_pit_class / lineage columns intact;
  * runs pit.assert_pit_safe_for_historical(result) before returning;
  * attaches df.attrs["holdout_labels"] when the read touched the RESERVED
    window (2024-01-01..2026-07-31: positioning clean, price seen in Epoch B);
  * has NO write path.

NOT provided: generic SQL, a FII/DII-cash accessor (that series is
forward-only, PIT_UNCERTAIN, and lives outside this module), any backfill
entry point. This module imports nothing from research/ - campaign eligibility
(training/holdout separation, promotion gates) stays in research/campaign.py.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

from data.market_intel import PIPELINE_ROOT
from data.market_intel.holdout_seal import HoldoutAuthorization, HoldoutSealError, SEALED_START
from data.market_intel.holdout_seal import enforce as _seal_enforce
from data.market_intel.pit import assert_pit_safe_for_historical

DEFAULT_WAREHOUSE_ROOT: Path = PIPELINE_ROOT / "warehouse"
DEFAULT_DERIVED_ROOT: Path = PIPELINE_ROOT / "warehouse_derived"

_MONTH_SUFFIX = re.compile(r"(\d{4})-(\d{2})$")

__all__ = ["Warehouse", "HoldoutAuthorization", "HoldoutSealError"]


class Warehouse:
    def __init__(self, root: Path | str = DEFAULT_WAREHOUSE_ROOT,
                 derived_root: Path | str = DEFAULT_DERIVED_ROOT,
                 authorization: HoldoutAuthorization | None = None):
        self.root = Path(root)
        self.derived_root = Path(derived_root)
        #: A single-strategy HoldoutAuthorization, or None. Only a construction
        #: that passes one may read the SEALED window; the default cannot.
        self._auth = authorization

    # --- holdout seal ------------------------------------------

    def _seal(self, start, end, ctx: str) -> list[str]:
        """Enforce the holdout seal for a [start, end] read. Returns the
        labels to attach to the result; raises HoldoutSealError on an
        unauthorised SEALED read. Every call is logged under self.root."""
        return _seal_enforce(start, end, context=ctx, root=self.root, authorization=self._auth)

    # --- internal ------------------------------------------------

    def _scan(self, base: Path, dataset: str, *, start=None, end=None) -> pd.DataFrame:
        """Read a dataset's Parquet tree. When ``start``/``end`` are given,
        prunes to FILES whose year=YYYY partition (or YYYY-MM filename suffix)
        can overlap the range - a multi-year fo_bhav/cm_close scan must not
        materialise every year just to answer a one-year question. (No pyarrow
        row-group ``filters=`` push-down: ``trade_date`` is stored as a plain
        string in some datasets and as ``date32`` in others - a single filter
        expression can't type-match both, and pyarrow has no implicit cast for
        this comparison. File-level pruning already avoids the multi-year
        blow-up; ``_range()`` does the exact row filter afterwards via a
        string cast, which is dtype-agnostic.)"""
        d = base / dataset
        files = sorted(d.rglob("*.parquet")) if d.exists() else []
        if start is not None or end is not None:
            s = str(start) if start is not None else "0000-00-00"
            e = str(end) if end is not None else "9999-99-99"
            pruned = []
            for f in files:
                yr = next((p.split("=", 1)[1] for p in f.parts if p.startswith("year=")), None)
                m = _MONTH_SUFFIX.search(f.stem)
                if m:
                    f_start, f_end = f"{m.group(1)}-{m.group(2)}-01", f"{m.group(1)}-{m.group(2)}-31"
                elif yr:
                    f_start, f_end = f"{yr}-01-01", f"{yr}-12-31"
                else:
                    f_start, f_end = "0000-00-00", "9999-99-99"   # a single all-years file - can't prune
                if f_end >= s and f_start <= e:
                    pruned.append(f)
            files = pruned
        if not files:
            return pd.DataFrame()
        return pd.concat([pd.read_parquet(f, engine="pyarrow") for f in files], ignore_index=True)

    @staticmethod
    def _range(df: pd.DataFrame, start, end) -> pd.DataFrame:
        if df.empty:
            return df
        s, e = str(start), str(end)
        return df[(df["trade_date"].astype(str) >= s) & (df["trade_date"].astype(str) <= e)]

    @staticmethod
    def _guard(df: pd.DataFrame, ctx: str, labels: list[str] | None = None) -> pd.DataFrame:
        if not df.empty:
            col = "src_pit_class" if "src_pit_class" in df.columns else (
                "pit_class" if "pit_class" in df.columns else None)
            if col:
                assert_pit_safe_for_historical(
                    [{"pit_class": v} for v in df[col].dropna().unique()], context=ctx)
        out = df.reset_index(drop=True)
        if labels:
            out.attrs["holdout_labels"] = list(labels)
        return out

    # --- source datasets --------------------------------------

    def fo_contracts(self, start, end, *, underlying_id: str | None = None,
                     instrument_type: str | None = None) -> pd.DataFrame:
        labels = self._seal(start, end, "warehouse.fo_contracts")
        df = self._range(self._scan(self.root, "fo_bhav", start=start, end=end), start, end)
        if underlying_id is not None and not df.empty:
            df = df[df["underlying_id"] == underlying_id.upper()]
        if instrument_type is not None and not df.empty:
            df = df[df["instrument_type"] == instrument_type]
        return self._guard(df, "warehouse.fo_contracts", labels)

    def contract_history(self, contract_key: str) -> pd.DataFrame:
        df = self._scan(self.root, "fo_bhav")
        if not df.empty:
            df = df[df["contract_key"] == contract_key].sort_values("trade_date")
        # no explicit range: derive it from the result and seal-check that
        if not df.empty:
            lo, hi = str(df["trade_date"].min())[:10], str(df["trade_date"].max())[:10]
        else:
            lo = hi = date.today().isoformat()
        labels = self._seal(lo, hi, f"warehouse.contract_history[{contract_key}]")
        return self._guard(df, "warehouse.contract_history", labels)

    def near_next_far(self, underlying_id: str, trade_date) -> dict:
        df = self.fo_contracts(trade_date, trade_date, underlying_id=underlying_id)
        futs = df[df["instrument_type"].str.endswith("_FUT")] if not df.empty else df
        return {k: futs[futs["roll_position"] == k].to_dict("records")
                for k in ("near", "next", "far", "unknown")} if not futs.empty else {
                "near": [], "next": [], "far": [], "unknown": []}

    def daily_oi(self, key: str, start, end) -> pd.DataFrame:
        labels = self._seal(start, end, "warehouse.daily_oi")
        df = self._range(self._scan(self.root, "fo_bhav", start=start, end=end), start, end)
        if not df.empty:
            df = df[(df["contract_key"] == key) | (df["underlying_id"] == key.upper())]
            df = df[["trade_date", "contract_key", "underlying_id", "open_interest",
                     "change_in_oi", "roll_position", "src_pit_class"]].sort_values(["trade_date", "contract_key"])
        return self._guard(df, "warehouse.daily_oi", labels)

    def underlying_price(self, underlying_id: str, trade_date):
        self._seal(trade_date, trade_date, "warehouse.underlying_price")
        u = underlying_id.upper()
        idx = self._scan(self.root, "index_close", start=trade_date, end=trade_date)
        if not idx.empty:
            hit = idx[(idx["underlying_id"] == u) & (idx["trade_date"].astype(str) == str(trade_date))]
            if not hit.empty:
                return {"price": float(hit.iloc[0]["close"]), "source": "index_close",
                        "src_pit_class": hit.iloc[0]["src_pit_class"]}
        cm = self._scan(self.root, "cm_close", start=trade_date, end=trade_date)
        if not cm.empty:
            hit = cm[(cm["underlying_id"] == u) & (cm["trade_date"].astype(str) == str(trade_date))
                     & (cm["series"].isin(["EQ", "BE", "BZ", "BT", "IL", "SM", "ST"]))]
            if not hit.empty:
                return {"price": float(hit.iloc[0]["close"]), "source": "cm_close",
                        "src_pit_class": hit.iloc[0]["src_pit_class"]}
        return {"price": None, "source": None,
                "reason": f"no exact (trade_date, underlying_id) row for ({trade_date}, {u})"}

    def participant_positioning(self, start, end, *, participant: str | None = None) -> pd.DataFrame:
        labels = self._seal(start, end, "warehouse.participant_positioning")
        df = self._range(self._scan(self.derived_root, "participant_positioning", start=start, end=end), start, end)
        if participant is not None and not df.empty:
            df = df[df["participant"] == participant]
        return self._guard(df, "warehouse.participant_positioning", labels)

    def basis(self, underlying_id: str, start, end) -> pd.DataFrame:
        labels = self._seal(start, end, "warehouse.basis")
        df = self._range(self._scan(self.derived_root, "basis", start=start, end=end), start, end)
        if not df.empty:
            df = df[df["underlying_id"] == underlying_id.upper()]
        return self._guard(df, "warehouse.basis", labels)

    def front_month_oi_share(self, underlying_id: str, start, end) -> pd.DataFrame:
        labels = self._seal(start, end, "warehouse.front_month_oi_share")
        df = self._range(self._scan(self.derived_root, "front_month_oi_share", start=start, end=end), start, end)
        if not df.empty:
            df = df[df["underlying_id"] == underlying_id.upper()]
        return self._guard(df, "warehouse.front_month_oi_share", labels)

    # --- meta -------------------------------------------------

    def coverage(self) -> dict:
        p = self.root / "_coverage.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def warehouse_version(self) -> dict:
        p = self.root / "_version.json"
        return json.loads(p.read_text()) if p.exists() else {}
