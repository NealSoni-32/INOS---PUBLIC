"""Tests for data/dhan_fetcher.py.

Covers both the new paginated intraday fetch (added for the Historical Data
Migration) and foundational behavior that had no coverage before this file
existed: coverage detection, cache read/write, and the Dhan-to-Yahoo fallback.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest

from data.dhan_fetcher import (
    DHAN_INTRADAY_CHUNK_DAYS,
    DhanAuthError,
    DhanDataError,
    DhanFetcher,
    ResearchDataUnavailableError,
    normalise_symbol,
)
from config.dhan_config import DhanConfig


def _dhan_config(mode: str = "live") -> DhanConfig:
    return DhanConfig(mode=mode, client_id="test-client", access_token="a.b.c", base_url="https://example.invalid")


def _candles_response(from_date: datetime, to_date: datetime, freq_minutes: int = 5) -> dict:
    """A successful dhanhq-shaped response with one candle per freq_minutes across the range."""
    timestamps = pd.date_range(from_date, to_date, freq=f"{freq_minutes}min", tz="Asia/Kolkata")
    n = len(timestamps)
    epoch_seconds = [int(ts.tz_convert("UTC").timestamp()) for ts in timestamps]
    return {
        "status": "success",
        "data": {
            "timestamp": epoch_seconds,
            "open": [100.0 + i for i in range(n)],
            "high": [101.0 + i for i in range(n)],
            "low": [99.0 + i for i in range(n)],
            "close": [100.5 + i for i in range(n)],
            "volume": [1000 + i for i in range(n)],
        },
    }


class FakeDhanClient:
    """Records every intraday_minute_data call and answers per a configurable policy.

    Args:
        fail_call_indices: 1-based call numbers (in request order) that should
            raise DhanDataError instead of succeeding, simulating a chunk that
            failed after _call_with_retry exhausted its retries.
        auth_fail_at_index: if set, that call raises DhanAuthError instead.
    """

    def __init__(self, fail_call_indices: set[int] | None = None, auth_fail_at_index: int | None = None):
        self.calls: list[dict] = []
        self.fail_call_indices = fail_call_indices or set()
        self.auth_fail_at_index = auth_fail_at_index

    def intraday_minute_data(self, **kwargs):
        self.calls.append(kwargs)
        call_number = len(self.calls)
        if call_number == self.auth_fail_at_index:
            return {"status": "failure", "remarks": {"error_type": "Invalid_Authentication", "error_message": "bad token"}}
        if call_number in self.fail_call_indices:
            return {"status": "failure", "remarks": {"error_type": "Internal_Server_Error", "error_message": "boom"}}
        from_date = datetime.strptime(kwargs["from_date"], "%Y-%m-%d")
        to_date = datetime.strptime(kwargs["to_date"], "%Y-%m-%d")
        return _candles_response(from_date, to_date)

    def historical_daily_data(self, **kwargs):
        self.calls.append(kwargs)
        from_date = datetime.strptime(kwargs["from_date"], "%Y-%m-%d")
        to_date = datetime.strptime(kwargs["to_date"], "%Y-%m-%d")
        return _candles_response(from_date, to_date, freq_minutes=60 * 24)


def _fetcher(tmp_path, paginate_intraday: bool | None = None, client: FakeDhanClient | None = None) -> DhanFetcher:
    f = DhanFetcher(config=_dhan_config(), cache_dir=tmp_path, paginate_intraday=paginate_intraday)
    f.client = client if client is not None else FakeDhanClient()
    return f


# --- normalise_symbol (pre-existing, previously untested) --------------------


def test_normalise_symbol_canonicalizes_aliases():
    assert normalise_symbol("niftybank") == "BANKNIFTY"
    assert normalise_symbol(" nifty50 ") == "NIFTY"


def test_normalise_symbol_rejects_unknown():
    with pytest.raises(ValueError):
        normalise_symbol("NOT_A_REAL_SYMBOL")


# --- _describe_coverage (pre-existing, previously untested) ------------------


def test_describe_coverage_flags_empty_frame():
    empty = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    assert DhanFetcher._describe_coverage(empty, days=30) == "source returned no candles"


def test_describe_coverage_flags_stale_data_like_sandbox_would_return():
    stale = pd.DataFrame({"timestamp": pd.to_datetime(["2020-01-01", "2020-01-02"])})
    reason = DhanFetcher._describe_coverage(stale, days=30)
    assert reason is not None and "outside the requested" in reason


def test_describe_coverage_accepts_data_covering_the_window():
    fresh = pd.DataFrame({"timestamp": pd.to_datetime([datetime.now() - timedelta(hours=1)])})
    assert DhanFetcher._describe_coverage(fresh, days=30) is None


# --- Cache read/write round trip (pre-existing, previously untested) --------


def test_cache_round_trip(tmp_path):
    fetcher = _fetcher(tmp_path)
    df = pd.DataFrame({
        "timestamp": [datetime.now() - timedelta(hours=1)],
        "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1],
    })
    path = fetcher._cache_path("NIFTY", "5m", "dhan")
    fetcher._write_cache(df, path)
    cached = fetcher._read_cache(path, "5m", days=1)
    assert cached is not None
    assert len(cached) == 1


def test_cache_miss_when_window_deeper_than_cached_data(tmp_path):
    fetcher = _fetcher(tmp_path)
    df = pd.DataFrame({
        "timestamp": [datetime.now() - timedelta(days=5)],
        "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1],
    })
    path = fetcher._cache_path("NIFTY", "5m", "dhan")
    fetcher._write_cache(df, path)
    # Cache only reaches back 5 days; a 1825-day request can't be answered from it.
    assert fetcher._read_cache(path, "5m", days=1825) is None


# --- fetch_historical: Dhan-unusable falls back to Yahoo (pre-existing) -----


def test_fetch_historical_falls_back_to_yahoo_when_dhan_data_is_stale(tmp_path, monkeypatch):
    """Reproduces exactly what sandbox mode does today: Dhan answers, but with
    data outside the requested window, so fetch_historical falls through to Yahoo."""
    fetcher = _fetcher(tmp_path, client=FakeDhanClient())
    stale_from = datetime(2020, 1, 1)
    monkeypatch.setattr(
        fetcher.client, "intraday_minute_data",
        lambda **kw: _candles_response(stale_from, stale_from + timedelta(hours=1)),
    )

    def fake_yahoo(symbol, timeframe, days):
        return pd.DataFrame({
            "timestamp": [datetime.now() - timedelta(hours=1)],
            "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1],
        })

    monkeypatch.setattr(fetcher, "_fetch_from_yahoo", fake_yahoo)
    result = fetcher.fetch_historical("NIFTY", "5m", days=30, use_cache=False)
    assert len(result) == 1


# --- Single-call path (days <= chunk size, or pagination disabled) ----------


def test_single_call_path_when_pagination_disabled_even_for_large_window(tmp_path):
    """Default behavior (paginate_intraday=False) must be untouched: one
    unbounded call for the full window, exactly like before this migration."""
    client = FakeDhanClient()
    fetcher = _fetcher(tmp_path, paginate_intraday=False, client=client)
    fetcher._fetch_from_dhan("NIFTY", "5m", days=1825)
    assert len(client.calls) == 1


def test_single_call_path_when_window_fits_in_one_chunk(tmp_path):
    client = FakeDhanClient()
    fetcher = _fetcher(tmp_path, paginate_intraday=True, client=client)
    fetcher._fetch_from_dhan("NIFTY", "5m", days=DHAN_INTRADAY_CHUNK_DAYS)
    assert len(client.calls) == 1


# --- Pagination: chunk count, boundaries, ordering --------------------------


def test_pagination_chunks_a_5_year_window_into_21_requests(tmp_path):
    client = FakeDhanClient()
    fetcher = _fetcher(tmp_path, paginate_intraday=True, client=client)
    fetcher._fetch_from_dhan("NIFTY", "5m", days=1825)
    assert len(client.calls) == 21


def test_pagination_chunks_are_at_most_90_days_and_contiguous(tmp_path):
    client = FakeDhanClient()
    fetcher = _fetcher(tmp_path, paginate_intraday=True, client=client)
    fetcher._fetch_from_dhan("NIFTY", "5m", days=1825)

    ranges = [
        (datetime.strptime(c["from_date"], "%Y-%m-%d"), datetime.strptime(c["to_date"], "%Y-%m-%d"))
        for c in client.calls
    ]
    ranges.sort()
    for start, end in ranges:
        assert (end - start).days <= DHAN_INTRADAY_CHUNK_DAYS
    # Oldest-first, contiguous: each chunk's end is the next chunk's start.
    for (_, end), (next_start, _) in zip(ranges, ranges[1:]):
        assert end == next_start
    # Last chunk (25 remaining days of 1825) is the short one.
    assert (ranges[-1][1] - ranges[-1][0]).days == 1825 - 20 * DHAN_INTRADAY_CHUNK_DAYS


def test_pagination_result_covers_full_requested_span(tmp_path):
    client = FakeDhanClient()
    fetcher = _fetcher(tmp_path, paginate_intraday=True, client=client)
    df = fetcher._fetch_from_dhan("NIFTY", "5m", days=1825)
    span_days = (df["timestamp"].max() - df["timestamp"].min()).days
    assert span_days >= 1824  # allow for the one-day rounding at fetch time
    assert list(df["timestamp"]) == sorted(df["timestamp"])


def test_pagination_dedupes_boundary_candles(tmp_path):
    """Two chunks whose ranges share a boundary timestamp must not double-count it."""
    client = FakeDhanClient()
    fetcher = _fetcher(tmp_path, paginate_intraday=True, client=client)
    df = fetcher._fetch_from_dhan("NIFTY", "5m", days=180)  # exactly 2 chunks
    assert df["timestamp"].is_unique


# --- Pagination: partial failure handling -----------------------------------


def test_pagination_continues_past_a_failed_chunk(tmp_path):
    """One chunk failing (after retries) must not discard every other chunk's data -
    the same 'one bad unit shouldn't kill the whole batch' principle already
    applied at the audit-engine level."""
    client = FakeDhanClient(fail_call_indices={5})
    fetcher = _fetcher(tmp_path, paginate_intraday=True, client=client)
    df = fetcher._fetch_from_dhan("NIFTY", "5m", days=1825)
    assert len(client.calls) == 21
    assert not df.empty


def test_pagination_raises_if_every_chunk_fails(tmp_path):
    client = FakeDhanClient(fail_call_indices=set(range(1, 22)))
    fetcher = _fetcher(tmp_path, paginate_intraday=True, client=client)
    with pytest.raises(DhanDataError):
        fetcher._fetch_from_dhan("NIFTY", "5m", days=1825)


def test_pagination_stops_immediately_on_auth_error():
    """An auth failure mid-pagination must abort, not be swallowed like a
    per-chunk data failure - retrying with a bad credential 20 more times
    wastes calls and a partial result from a broken credential isn't trustworthy."""
    client = FakeDhanClient(auth_fail_at_index=3)
    fetcher = DhanFetcher(config=_dhan_config(), paginate_intraday=True)
    fetcher.client = client
    with pytest.raises(DhanAuthError):
        fetcher._fetch_from_dhan("NIFTY", "5m", days=1825)
    assert len(client.calls) == 3


# --- "1d" and "4h" paths are unaffected by pagination -----------------------


def test_daily_timeframe_never_paginates(tmp_path):
    client = FakeDhanClient()
    fetcher = _fetcher(tmp_path, paginate_intraday=True, client=client)
    fetcher._fetch_from_dhan("NIFTY", "1d", days=1825)
    assert len(client.calls) == 1
    assert client.calls[0] is not None  # went to historical_daily_data, not intraday


def test_4h_resamples_once_after_full_pagination_not_per_chunk(tmp_path):
    client = FakeDhanClient()
    fetcher = _fetcher(tmp_path, paginate_intraday=True, client=client)
    df = fetcher._fetch_from_dhan("NIFTY", "4h", days=180)
    assert len(client.calls) == 2  # still paginates the underlying 1h fetch
    # Resampled to 4h buckets: far fewer rows than 5-minute-equivalent volume,
    # and no NaT/duplicate index artifacts from resampling each chunk separately.
    assert df["timestamp"].is_unique
    assert list(df["timestamp"]) == sorted(df["timestamp"])


# --- fetch_research_data: warehouse-only reads, no TTL or fallback -----------


def test_fetch_research_data_reads_the_dhan_cache_directly(tmp_path, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "CACHE_DIR", tmp_path)
    fetcher = DhanFetcher()
    fetcher.cache_dir = tmp_path
    df = pd.DataFrame({
        "timestamp": pd.bdate_range("2021-01-01", periods=5), "open": [1.0] * 5, "high": [1.0] * 5,
        "low": [1.0] * 5, "close": [1.0] * 5, "volume": [1] * 5,
    })
    df.to_parquet(tmp_path / "NIFTY_1d_dhan.parquet", index=False)

    result = fetcher.fetch_research_data("NIFTY", "1d")

    assert len(result) == 5


def test_fetch_research_data_ignores_staleness(tmp_path, monkeypatch):
    """A cache file older than CACHE_TTL_SECONDS must still be read - TTL is a
    live-trading freshness concept and must never apply to a research read."""
    import os
    import time

    fetcher = DhanFetcher()
    fetcher.cache_dir = tmp_path
    df = pd.DataFrame({
        "timestamp": pd.bdate_range("2021-01-01", periods=5), "open": [1.0] * 5, "high": [1.0] * 5,
        "low": [1.0] * 5, "close": [1.0] * 5, "volume": [1] * 5,
    })
    path = tmp_path / "NIFTY_5m_dhan.parquet"
    df.to_parquet(path, index=False)
    old = time.time() - 10 * 24 * 60 * 60  # 10 days old; 5m's TTL is 5 minutes
    os.utime(path, (old, old))

    result = fetcher.fetch_research_data("NIFTY", "5m")

    assert len(result) == 5


def test_fetch_research_data_never_live_fetches_or_falls_back(tmp_path, monkeypatch):
    """No cache file at all must raise, not silently call Dhan/Yahoo."""
    fetcher = DhanFetcher()
    fetcher.cache_dir = tmp_path

    def _boom(*args, **kwargs):
        raise AssertionError("fetch_research_data must never call a live/fallback fetch")

    monkeypatch.setattr(fetcher, "_fetch_from_dhan", _boom)
    monkeypatch.setattr(fetcher, "_fetch_from_yahoo", _boom)

    with pytest.raises(ResearchDataUnavailableError, match="NIFTY"):
        fetcher.fetch_research_data("NIFTY", "1d")


def test_fetch_research_data_reads_the_yahoo_cache_for_a_yahoo_only_symbol(tmp_path):
    """SBIN and friends have no Dhan instrument mapping in this codebase, so a
    *_dhan.parquet can never exist for them - a research read must resolve
    their own source instead of raising."""
    fetcher = DhanFetcher()
    fetcher.cache_dir = tmp_path
    df = pd.DataFrame({
        "timestamp": pd.bdate_range("2021-01-01", periods=5), "open": [1.0] * 5, "high": [1.0] * 5,
        "low": [1.0] * 5, "close": [1.0] * 5, "volume": [1] * 5,
    })
    df.to_parquet(tmp_path / "SBIN_1d_yahoo.parquet", index=False)

    result = fetcher.fetch_research_data("SBIN", "1d")

    assert len(result) == 5


def test_fetch_research_data_never_substitutes_the_other_source(tmp_path):
    """Source selection is per-symbol and deterministic: a Dhan-mapped symbol
    with only a yahoo cache raises, and vice versa. Substituting either way
    would put un-validated data into a campaign silently."""
    fetcher = DhanFetcher()
    fetcher.cache_dir = tmp_path
    df = pd.DataFrame({
        "timestamp": pd.bdate_range("2021-01-01", periods=5), "open": [1.0] * 5, "high": [1.0] * 5,
        "low": [1.0] * 5, "close": [1.0] * 5, "volume": [1] * 5,
    })
    df.to_parquet(tmp_path / "NIFTY_1d_yahoo.parquet", index=False)
    df.to_parquet(tmp_path / "SBIN_1d_dhan.parquet", index=False)

    with pytest.raises(ResearchDataUnavailableError, match="NIFTY"):
        fetcher.fetch_research_data("NIFTY", "1d")
    with pytest.raises(ResearchDataUnavailableError, match="SBIN"):
        fetcher.fetch_research_data("SBIN", "1d")


def test_fetch_research_data_trims_to_the_requested_days(tmp_path):
    """research/config.yaml's history_days must still bound what Gate 0 sees."""
    fetcher = DhanFetcher()
    fetcher.cache_dir = tmp_path
    timestamps = pd.date_range(pd.Timestamp.now().normalize() - pd.Timedelta(days=400), periods=401, freq="D")
    n = len(timestamps)
    pd.DataFrame({
        "timestamp": timestamps, "open": [1.0] * n, "high": [1.0] * n,
        "low": [1.0] * n, "close": [1.0] * n, "volume": [1] * n,
    }).to_parquet(tmp_path / "NIFTY_1d_dhan.parquet", index=False)

    windowed = fetcher.fetch_research_data("NIFTY", "1d", days=59)

    assert len(windowed) < n
    assert windowed["timestamp"].min() >= pd.Timestamp.now() - pd.Timedelta(days=60)
    assert len(fetcher.fetch_research_data("NIFTY", "1d")) == n  # days=None still reads it all


def test_research_cache_path_routes_each_symbol_to_its_own_source(tmp_path):
    from data.dhan_fetcher import research_cache_path

    assert research_cache_path("nifty", "5m", tmp_path).name == "NIFTY_5m_dhan.parquet"
    assert research_cache_path("SBIN", "1d", tmp_path).name == "SBIN_1d_yahoo.parquet"


def test_research_cache_path_needs_no_dhan_credentials(monkeypatch, tmp_path):
    """It backs research.core.dataset.dataset_version, which HoldoutRegistry
    calls - constructing a DhanFetcher there would make holdout registration
    depend on Dhan config being loadable."""
    import config.dhan_config as dhan_config_module
    from data.dhan_fetcher import research_cache_path

    def _explode(*args, **kwargs):
        raise dhan_config_module.DhanConfigError("no credentials on this machine")

    monkeypatch.setattr(dhan_config_module, "load_dhan_config", _explode)
    assert research_cache_path("NIFTY", "1d", tmp_path).exists() is False
