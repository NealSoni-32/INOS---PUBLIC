"""Shared PIT-safe plumbing for the three Epoch C "participant positioning"
hypotheses (crowded_oi_reversal, fii_client_divergence, positioning_flow).

CEO directive 2026-09-18: all three read ``participant_positioning`` ONLY, in
ratio (share-of-total-OI) form - never raw contract counts. All three take
their secondary daily series through the EXISTING ``daily_df`` /
``set_daily_df`` convention (see strategies/nr7_breakout.py,
strategies/expiry_day_orb.py), not a new kwarg name - the look-ahead probe
(research/validation/lookahead_probe.py, frozen) only knows how to wire
``set_daily_df`` / ``set_vix_df`` into a strategy under test, and this repo's
standing rule this session is "research/ stays frozen": reusing the existing
name means the probe works unmodified.

PIT NOTE (stated in full on each strategy's own hypothesis card):
``participant_oi``'s own publication lag is NOT documented in the F&O
Research Warehouse Specification - only ``fo_bhav``'s "~4h after the 15:30
IST close" is. T+1-open execution is therefore an ASSUMPTION with an
estimated ~12h margin (the fo_bhav lag as the nearest documented comparable),
not a verified NSE posting time. See STATE.md Known Problems.

``daily_df`` is expected in WIDE form here: one row per trade_date, columns
``fii_share`` and/or ``client_share`` (that participant's
``net_fut_idx_oi_share`` from ``participant_positioning``, measure="oi").
Reshaping the raw long-form participant_positioning table into this shape is
the responsibility of whatever assembles the backtest inputs - deliberately
not built here (CEO directive: registration and cards only, no backtest
wiring, no select run).
"""
from __future__ import annotations

import pandas as pd

#: Columns every one of the three strategies' daily_df is expected to carry.
#: Not all three need both - crowded_oi_reversal and positioning_flow only
#: read fii_share; fii_client_divergence reads both.
FII_SHARE_COL = "fii_share"
CLIENT_SHARE_COL = "client_share"


def prior_series(daily_df: pd.DataFrame | None, day, column: str) -> pd.Series:
    """Every ``column`` value in ``daily_df`` strictly before ``day`` - the
    same ``.dt.date < day`` convention nr7_breakout / expiry_day_orb already
    use for their own daily_df lookups, so "the day about to be filled" can
    never see its own (not-yet-published) participant OI. Returns an empty
    Series (never raises) when daily_df is unset, empty, or lacks the
    column - callers treat that as "still warming up", not an error."""
    if daily_df is None or daily_df.empty or column not in daily_df.columns:
        return pd.Series(dtype=float)
    prior = daily_df[daily_df["timestamp"].dt.date < day]
    return prior[column].dropna()


def rolling_zscore(series: pd.Series, window: int) -> float:
    """The latest value's z-score against a trailing ``window`` (INCLUSIVE of
    itself, same windowing convention as
    strategies.regime_detector.percentile_rank - "rank/score against the
    trailing window", not "against everything before it"). NaN if there
    isn't enough clean history or the window has zero variance - never a
    fabricated 0."""
    clean = series.dropna()
    if len(clean) < 2:
        return float("nan")
    recent = clean.iloc[-window:] if len(clean) > window else clean
    std = recent.std(ddof=0)
    if not std or std != std or std <= 0:
        return float("nan")
    return float((recent.iloc[-1] - recent.mean()) / std)
