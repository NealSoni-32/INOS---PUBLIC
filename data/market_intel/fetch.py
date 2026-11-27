"""HTTP fetchers for the registered sources (CEO directive 2026-09-03, §2).

Each fetcher retrieves ONE dataset for ONE trading date, stores the raw bytes
immutably via :class:`RawStore`, and returns ``(bytes, RawMeta)``. On any
failure it raises :class:`SourceFailure` (typed) - it never silently falls
back to another source. The ``opener`` seam lets tests inject a fake without
network.
"""
from __future__ import annotations

import calendar
import json
import ssl
import urllib.request
from datetime import date
from typing import Callable

from data.market_intel.raw_store import RawStore, now_utc_iso, sha256_hex
from data.market_intel.sources import Source, SourceFailure, get_source

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
_MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

#: (bytes, http_status, content_type) — the minimal contract a real or fake opener returns.
Opener = Callable[[str, dict], tuple[bytes, int, str]]


def _real_opener(url: str, headers: dict) -> tuple[bytes, int, str]:
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=45, context=ctx) as r:
        return r.read(), int(r.status), r.headers.get("content-type", "")


def fill_url(template: str, d: date) -> str:
    return (template
            .replace("{yyyy}", f"{d.year:04d}")
            .replace("{mm}", f"{d.month:02d}")
            .replace("{dd}", f"{d.day:02d}")
            .replace("{MON}", _MON[d.month - 1])
            .replace("{DDMMMYYYY}", f"{d.day:02d}{_MON[d.month - 1]}{d.year:04d}")
            .replace("{DDMMYYYY}", f"{d.day:02d}{d.month:02d}{d.year:04d}"))


def _headers(url: str) -> dict:
    h = {"User-Agent": _UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9"}
    if "/api/" in url:
        h["Accept"] = "application/json"
        h["Referer"] = "https://www.nseindia.com/reports/fii-dii"
    return h


def _fetch(source: Source, url: str, key: str, *, store: RawStore, opener: Opener,
           expect_zip: bool = False, expect_json: bool = False) -> tuple[bytes, "object"]:
    try:
        data, status, ctype = opener(url, _headers(url))
    except Exception as exc:  # noqa: BLE001 - normalise every transport error to SourceFailure
        raise SourceFailure(source.source_id, f"transport error fetching {url}: {type(exc).__name__}: {exc}") from exc
    if status != 200:
        raise SourceFailure(source.source_id, f"non-200 fetching {url}", http_status=status)
    if not data:
        raise SourceFailure(source.source_id, f"empty body from {url}", http_status=status)
    if expect_zip and data[:2] != b"PK":
        raise SourceFailure(source.source_id, f"expected a zip from {url}, got {data[:16]!r}", http_status=status)
    if expect_json:
        try:
            json.loads(data)
        except ValueError as exc:
            raise SourceFailure(source.source_id, f"expected JSON from {url}: {exc}", http_status=status) from exc
    try:
        meta = store.put(
            source_id=source.source_id, key=key, ext=source.ext, data=data, url=url,
            http_status=status, content_type=ctype, pit_class=source.pit_class.value,
            retrieved_at=now_utc_iso(),
        )
    except ValueError as exc:                 # corrupt / truncated archive - never store it
        raise SourceFailure(source.source_id, f"unusable payload from {url}: {exc}", http_status=status) from exc
    return data, meta


def fetch_fo_bhav(d: date, *, store: RawStore | None = None, opener: Opener = _real_opener,
                  prefer: str = "udiff") -> tuple[bytes, "object"]:
    """F&O bhavcopy for trading date ``d``. ``prefer`` picks the format; there
    is NO automatic cross-format fallback - a caller that wants the legacy
    format for a pre-2024 date asks for it explicitly."""
    store = store or RawStore()
    sid = "nse_fo_bhav_udiff" if prefer == "udiff" else "nse_fo_bhav_legacy"
    src = get_source(sid)
    return _fetch(src, fill_url(src.url_template, d), key=f"{d:%Y%m%d}", store=store, opener=opener, expect_zip=True)


def fetch_cm_bhav(d: date, *, store: RawStore | None = None, opener: Opener = _real_opener,
                  prefer: str = "udiff") -> tuple[bytes, "object"]:
    """Cash-market bhavcopy for ``d``. ``prefer`` picks UDiFF (>=2024-06-03) or
    the legacy cm<DDMMMYYYY>bhav format (<=2024-07-05). NO cross-format fallback."""
    store = store or RawStore()
    src = get_source("nse_cm_bhav_udiff" if prefer == "udiff" else "nse_cm_bhav_legacy")
    return _fetch(src, fill_url(src.url_template, d), key=f"{d:%Y%m%d}", store=store, opener=opener, expect_zip=True)


def fetch_index_close(d: date, *, store: RawStore | None = None, opener: Opener = _real_opener) -> tuple[bytes, "object"]:
    """NSE EOD indices-close file (ind_close_all) for trading date ``d``."""
    store = store or RawStore()
    src = get_source("nse_indices_close")
    return _fetch(src, fill_url(src.url_template, d), key=f"{d:%Y%m%d}", store=store, opener=opener)


def fetch_participant_oi(d: date, *, store: RawStore | None = None, opener: Opener = _real_opener,
                         which: str = "oi") -> tuple[bytes, "object"]:
    store = store or RawStore()
    src = get_source("nse_fao_participant_oi" if which == "oi" else "nse_fao_participant_vol")
    return _fetch(src, fill_url(src.url_template, d), key=f"{d:%Y%m%d}", store=store, opener=opener)


def fetch_fiidii_cash_latest(*, store: RawStore | None = None, opener: Opener = _real_opener) -> tuple[bytes, "object"]:
    """The latest-day provisional FII/DII cash flow. The store key is the
    RETRIEVAL instant (not a trading date) because this endpoint has no
    history and the value is provisional - each capture is its own PIT
    observation."""
    store = store or RawStore()
    src = get_source("nse_fiidii_cash_latest")
    key = now_utc_iso().replace(":", "").replace("-", "")
    return _fetch(src, src.url_template, key=key, store=store, opener=opener, expect_json=True)
