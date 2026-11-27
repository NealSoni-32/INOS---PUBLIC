"""Single-pass stationary block-bootstrap synthetic OHLCV generator with an
exogenous deterministic trigger, for the validator-assurance controls.

FROZEN by the Phase-0 pre-registration v3 in
``Brain/06 Decisions/Decision - Validator Assurance Results.md``
(content hash 0da9e7a0e5c0d94bf54d91aa1ddf9c081655525f9f7ffd064ab0cdc13fe3d5f6,
over the LF-normalised text between the PREREG markers). Every constant and
formula mirrors §2 / §2c / §3 of that document.

Method (§2 / §2c):
  * Stationary bootstrap (Politis & Romano 1994) of NIFTY *training-window*
    (<= 2025-01-30) daily bars, mean block 10, circular, N-stable.
  * Exogenous trigger: row r is a trigger iff ``r % P == 0`` (P = 20). It
    reads no price/return/RNG - so a delta = 0 path is exactly the raw
    bootstrap and has no post-trigger conditional structure.
  * Planted drift: each trigger t adds ``delta / H`` to bars t+1..t+H. With
    P = 20 > H = 5 the windows never overlap, so drift_k is 0 or exactly
    delta/H. Closed form: C^(C)_k = C^(C0)_k * exp((delta_C / H) * G_k),
    G_k = count of post-trigger bars up to k. Hence C1 = C0 + exactly +delta,
    C2 = C0 + exactly +3.5 delta, C3 = C0 - exactly delta, bar for bar.

The Epoch B holdout window is never read.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# --- frozen constants (pre-registration v3 §2 / §2c) --------------------
START_PRICE: float = 20000.0
MEAN_BLOCK_LEN: int = 10
ANCHOR_DAILY: str = "2016-01-04"
TRIGGER_PERIOD: int = 20  # P
H_HOLD: int = 5           # H
TRAIN_END: str = "2025-01-30"


@dataclass(frozen=True)
class SourceReturns:
    """Causal, scale-free per-bar transforms of the real source bars."""

    ret: np.ndarray  # ln(C_i / C_{i-1})
    hi: np.ndarray   # H_i / C_i
    lo: np.ndarray   # L_i / C_i
    op: np.ndarray   # O_i / C_{i-1}
    vol: np.ndarray  # V_i (verbatim)
    last_source_date: pd.Timestamp


def load_source_returns(path: str, train_end: str = TRAIN_END) -> SourceReturns:
    """Load and transform the training-window source bars (rows after
    ``train_end`` are never read)."""
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df[df["timestamp"] <= pd.Timestamp(train_end)].reset_index(drop=True)
    if len(df) < 200:
        raise ValueError(f"Only {len(df)} training-window source bars in {path}.")
    c = df["close"].to_numpy(dtype=float)
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    lw = df["low"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)
    return SourceReturns(
        ret=np.log(c[1:] / c[:-1]),
        hi=h[1:] / c[1:],
        lo=lw[1:] / c[1:],
        op=o[1:] / c[:-1],
        vol=v[1:],
        last_source_date=pd.Timestamp(df["timestamp"].iloc[-1]),
    )


def _stationary_bootstrap_indices(m: int, n: int, mean_block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Length-``n`` circular index sequence into ``0..m-1`` under the
    stationary bootstrap. Draws are interleaved one step at a time so a
    length-``n`` sequence is a strict prefix of any longer one from the same
    seed (§2, N-stable)."""
    idx = np.empty(n, dtype=np.int64)
    p = 1.0 / mean_block_len
    cur = int(rng.integers(0, m))
    for k in range(n):
        idx[k] = cur
        restart = rng.random() < p
        cand = int(rng.integers(0, m))
        cur = cand if restart else (cur + 1) % m
    return idx


def trigger_rows(n: int, period: int = TRIGGER_PERIOD) -> np.ndarray:
    """0-indexed rows of an ``n``-row frame that are trigger bars: ``r % P == 0``."""
    return np.arange(0, n, period, dtype=np.int64)


def post_trigger_flag(n: int, period: int = TRIGGER_PERIOD, hold: int = H_HOLD) -> np.ndarray:
    """``g[r]`` for rows ``0..n-1``: 1 iff row ``r`` is within ``hold`` bars
    after a trigger row (i.e. some trigger t has ``t < r <= t + hold``).
    Windows never overlap because ``period > hold``, so ``g in {0, 1}``."""
    g = np.zeros(n, dtype=np.int64)
    for t in trigger_rows(n, period):
        lo = t + 1
        hi = min(t + hold, n - 1)
        if hi >= lo:
            g[lo:hi + 1] = 1
    return g


def generate(
    n_bars: int,
    seed: int,
    *,
    delta: float = 0.0,
    source: SourceReturns,
    timeframe: str = "1d",
) -> pd.DataFrame:
    """Generate one synthetic OHLCV path (§2 / §2c single-pass).

    Args:
        n_bars: Rows to produce (excludes the START_PRICE anchor).
        seed: Deterministic RNG seed (numpy default_rng).
        delta: Cumulative planted excess log-return per trigger, spread over
            ``H_HOLD`` bars as ``delta / H`` per bar. 0 = null (C0/C4/C5).
        source: Pre-loaded :class:`SourceReturns`.
        timeframe: "1d" only for now.

    Returns:
        DataFrame ``[timestamp, open, high, low, close, volume]``, ``n_bars`` rows.
    """
    if timeframe != "1d":
        raise ValueError("generate() currently supports timeframe='1d' only.")
    rng = np.random.default_rng(int(seed))
    m = source.ret.shape[0]
    s = _stationary_bootstrap_indices(m, n_bars, MEAN_BLOCK_LEN, rng)
    ret_seq = source.ret[s]  # log-return into row k-1 (k = 1..n)

    g = post_trigger_flag(n_bars)          # rows 0..n-1
    per_bar = (delta / H_HOLD) if delta != 0.0 else 0.0
    drift = per_bar * g                    # drift applied to row r's close-return

    close = np.empty(n_bars + 1, dtype=float)
    open_ = np.empty(n_bars + 1, dtype=float)
    high = np.empty(n_bars + 1, dtype=float)
    low = np.empty(n_bars + 1, dtype=float)
    vol = np.empty(n_bars + 1, dtype=float)
    close[0] = START_PRICE
    for k in range(1, n_bars + 1):
        si = int(s[k - 1])
        close[k] = close[k - 1] * np.exp(ret_seq[k - 1] + drift[k - 1])
        open_[k] = close[k - 1] * source.op[si]
        hi_raw = close[k] * source.hi[si]
        lo_raw = close[k] * source.lo[si]
        high[k] = max(hi_raw, open_[k], close[k])
        low[k] = min(lo_raw, open_[k], close[k])
        vol[k] = source.vol[si]

    ts = pd.bdate_range(ANCHOR_DAILY, periods=n_bars)
    return pd.DataFrame({
        "timestamp": ts,
        "open": open_[1:], "high": high[1:], "low": low[1:],
        "close": close[1:], "volume": vol[1:],
    })
