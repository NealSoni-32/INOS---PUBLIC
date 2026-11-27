"""Epoch C Strategy Distinctness Gate: a pre-registered, pre-audit check
that a proposed Epoch C strategy is genuinely distinct from a
previously-tested, already-REMOVE'd strategy family rather than a retune
under a new name.

QUALITATIVE-FIRST (CEO authorization 2026-08-27, Decision - Epoch C Strategy
Distinctness): the reviewer-signed hypothesis card's verdict over the five
decisive dimensions IS the decision. The empirical signal-overlap
permutation test is a pair-specific corroborating diagnostic - it can only
CONTRADICT a distinct claim (observed overlap in the alarm tail of its own
null => block), never manufacture a pass. Return correlation is report-only
and never forces pass or fail.

CANNOT_DETERMINE handling changed on 2026-08-29 (CEO directive, Decision -
Epoch C Over-Filtering Audit): a *computed* CANNOT_DETERMINE - the empirical
overlap test could not be built because a named predecessor produced too few
training trades - is now a DIAGNOSTIC, not a hard block, WHEN the card's
qualitative verdict is accepted by policy (DISTINCT / PARTIALLY_DISTINCT).
The candidate then proceeds, deferring to the signed card, with the
limitation recorded in full. The card's own verdict stays decisive:
TOO_SIMILAR / a verdict outside the accepted set / an empirical alarm /
a missing, tampered, or unknown-predecessor card all still hard-block, as
does the candidate itself producing too few training trades to compare.

Training data only. This module never receives, reads, or references a
holdout - the caller passes it training-window signals and a training-window
trading calendar, and this module only compares them.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from research.distinctness_policy import DistinctnessPolicy
from research.hypothesis_card import HypothesisCard

#: Trial outcome recorded for a candidate the gate blocks.
DISTINCTNESS_REJECTED = "DISTINCTNESS_REJECTED"


@dataclass(frozen=True)
class OverlapDiagnostic:
    """The pair-specific signal-overlap permutation-null result for one
    (candidate, predecessor, symbol) - a corroborating diagnostic, reported
    in full (observed / null expectation / p-value / effect size / n)."""

    predecessor: str
    symbol: str
    candidate_entries: int
    predecessor_entries: int
    observed_overlap: int
    null_expected_overlap: float
    permutation_p_value: float
    effect_size: float
    status: str  # "COMPUTED" | "CANNOT_DETERMINE"
    detail: str


@dataclass(frozen=True)
class ReturnCorrelationDiagnostic:
    """Report-only: correlation between the candidate's and a predecessor's
    training-window trade returns on their date-paired trades. Never forces
    the gate's decision."""

    predecessor: str
    symbol: str
    n_paired: int
    correlation: float | None
    ci_low: float | None
    ci_high: float | None
    status: str  # "COMPUTED" | "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class DistinctnessResult:
    """One candidate's distinctness-gate outcome."""

    strategy_name: str
    verdict: str  # "DISTINCT" | "PARTIALLY_DISTINCT" | "TOO_SIMILAR" | "CANNOT_DETERMINE"
    decision: str  # "PROCEED" | "BLOCK"
    reason: str
    card_verdict: str
    card_hash: str
    policy_name: str
    policy_version: str
    overlap_diagnostics: tuple[OverlapDiagnostic, ...]
    return_correlation_diagnostics: tuple[ReturnCorrelationDiagnostic, ...]


# --------------------------------------------------------------------------
# Signal-overlap permutation-null diagnostic
# --------------------------------------------------------------------------

def _ordinals(dates) -> np.ndarray:
    """Unique, sorted day-ordinals for a set of timestamps (time-of-day
    dropped - overlap is a calendar-coincidence question)."""
    idx = pd.to_datetime(pd.Series(list(dates)))
    return np.unique(idx.to_numpy().astype("datetime64[D]").astype(np.int64))


def _coincident_count(a: np.ndarray, b: np.ndarray, tol: int) -> int:
    """How many entries of sorted ``a`` fall within +/- ``tol`` days of any
    entry of sorted ``b``."""
    if a.size == 0 or b.size == 0:
        return 0
    idx = np.searchsorted(b, a)
    lo = np.clip(idx - 1, 0, b.size - 1)
    hi = np.clip(idx, 0, b.size - 1)
    dist = np.minimum(np.abs(a - b[lo]), np.abs(a - b[hi]))
    return int(np.count_nonzero(dist <= tol))


def overlap_permutation_test(
    *,
    candidate_dates,
    predecessor_dates,
    trading_calendar,
    tolerance_days: int,
    permutations: int,
    seed: int,
) -> OverlapDiagnostic:
    """Permutation-null test of calendar coincidence between a candidate's
    and a predecessor's entry dates.

    The null holds the predecessor's entries fixed and resamples the
    candidate's entries (same count) uniformly without replacement from the
    training-window trading calendar. The reported p-value is the fraction
    of null draws whose coincidence count is >= the observed one.

    Args:
        candidate_dates: The candidate strategy's training-window entry dates.
        predecessor_dates: The predecessor's training-window entry dates.
        trading_calendar: Every trading day in the shared training window.
        tolerance_days: Entries within +/- this many days count as coincident.
        permutations: Null-draw count.
        seed: Seed for the deterministic RNG.

    Returns:
        An :class:`OverlapDiagnostic` with ``status="COMPUTED"``.
    """
    cand = _ordinals(candidate_dates)
    pred = _ordinals(predecessor_dates)
    cal = _ordinals(trading_calendar)

    observed = _coincident_count(cand, pred, tolerance_days)

    rng = np.random.default_rng(seed)
    n = cand.size
    null = np.empty(permutations, dtype=np.int64)
    if n == 0 or cal.size == 0:
        null[:] = 0
    else:
        draw_size = min(n, cal.size)
        for i in range(permutations):
            sample = np.sort(rng.choice(cal, size=draw_size, replace=False))
            null[i] = _coincident_count(sample, pred, tolerance_days)

    null_mean = float(null.mean())
    null_std = float(null.std())
    p_value = (1 + int(np.count_nonzero(null >= observed))) / (1 + permutations)
    effect = 0.0 if null_std == 0.0 else (observed - null_mean) / null_std

    return OverlapDiagnostic(
        predecessor="", symbol="",
        candidate_entries=int(cand.size), predecessor_entries=int(pred.size),
        observed_overlap=int(observed), null_expected_overlap=null_mean,
        permutation_p_value=p_value, effect_size=effect,
        status="COMPUTED",
        detail=(
            f"observed {observed} coincident entr{'y' if observed == 1 else 'ies'} vs. null "
            f"mean {null_mean:.2f} (sd {null_std:.2f}); permutation p={p_value:.4f}, "
            f"effect size {effect:.2f} over {permutations} draws."
        ),
    )


def _pair_seed(policy: DistinctnessPolicy, *parts: str) -> int:
    """Deterministic per-pair seed: the policy's base seed XOR a stable hash
    of the (candidate, predecessor, symbol) triple - so each pair's
    permutation null is independent but exactly reproducible."""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return policy.random_seed ^ int.from_bytes(digest[:4], "big")


def _return_correlation(
    predecessor: str,
    symbol: str,
    candidate: pd.DataFrame,
    predecessor_trades: pd.DataFrame,
    tolerance_days: int,
) -> ReturnCorrelationDiagnostic:
    """Report-only Pearson correlation between date-paired trade returns,
    with a Fisher-z 95% CI. Never influences the gate decision."""
    if candidate.empty or predecessor_trades.empty:
        return ReturnCorrelationDiagnostic(predecessor, symbol, 0, None, None, None, "INSUFFICIENT_DATA")

    cand = candidate.sort_values("entry_date").reset_index(drop=True)
    pred = predecessor_trades.sort_values("entry_date").reset_index(drop=True)
    cand_ord = _series_ordinals(cand["entry_date"])
    pred_ord = _series_ordinals(pred["entry_date"])

    pairs: list[tuple[float, float]] = []
    for i, c_day in enumerate(cand_ord):
        j = int(np.argmin(np.abs(pred_ord - c_day)))
        if abs(pred_ord[j] - c_day) <= tolerance_days:
            pairs.append((float(cand["trade_return"].iloc[i]), float(pred["trade_return"].iloc[j])))

    n = len(pairs)
    if n < 4:
        return ReturnCorrelationDiagnostic(predecessor, symbol, n, None, None, None, "INSUFFICIENT_DATA")

    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    if a.std() == 0 or b.std() == 0:
        return ReturnCorrelationDiagnostic(predecessor, symbol, n, None, None, None, "INSUFFICIENT_DATA")

    r = float(np.corrcoef(a, b)[0, 1])
    z = math.atanh(max(min(r, 0.999999), -0.999999))
    se = 1.0 / math.sqrt(n - 3)
    lo, hi = math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)
    return ReturnCorrelationDiagnostic(predecessor, symbol, n, r, lo, hi, "COMPUTED")


def _series_ordinals(series: pd.Series) -> np.ndarray:
    return pd.to_datetime(series).to_numpy().astype("datetime64[D]").astype(np.int64)


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------

#: signals_provider(strategy_name, symbol) -> a DataFrame with columns
#: ["entry_date", "trade_return"] of that strategy's TRAINING-window trades,
#: or None if it could not be run / produced no usable trades.
SignalsProvider = Callable[[str, str], "pd.DataFrame | None"]
#: calendar_provider(symbol) -> a Series of every TRAINING-window trading day.
CalendarProvider = Callable[[str], pd.Series]


def screen_distinctness(
    strategy_name: str,
    symbols: list[str],
    card: HypothesisCard,
    policy: DistinctnessPolicy,
    *,
    signals_provider: SignalsProvider,
    calendar_provider: CalendarProvider,
) -> DistinctnessResult:
    """Decide whether one candidate proceeds to the expensive audit.

    Qualitative-first: the card's ``overall_verdict`` must be in
    ``policy.accepted_card_verdicts`` or the candidate is blocked outright.
    Then, for corroboration only, the signal-overlap permutation test runs
    per named predecessor per symbol - an observed overlap in the
    ``overlap_alarm_p_value`` tail of its own null CONTRADICTS the card's
    claim and blocks (verdict downgraded to TOO_SIMILAR). If a named
    predecessor is too sparse to build a null, the result is
    ``CANNOT_DETERMINE``; since we only get here with an accepted card, that
    is a DIAGNOSTIC and the candidate PROCEEDS (CEO directive 2026-08-29),
    with the limitation recorded. The candidate producing too few training
    trades itself, or its signals failing to compute, remains a hard block.
    Return correlation is attached for the record and never changes the
    decision.

    Args:
        strategy_name: The candidate strategy.
        symbols: Approved in-universe symbols.
        card: The parsed, hash-verified hypothesis card.
        policy: The governing DistinctnessPolicy.
        signals_provider: Training-window trades per (strategy, symbol).
        calendar_provider: Training-window trading calendar per symbol.

    Returns:
        A :class:`DistinctnessResult` (``decision`` is "PROCEED" or "BLOCK").
    """
    def _result(verdict: str, decision: str, reason: str, overlaps, correlations) -> DistinctnessResult:
        return DistinctnessResult(
            strategy_name=strategy_name, verdict=verdict, decision=decision, reason=reason,
            card_verdict=card.overall_verdict, card_hash=card.content_hash,
            policy_name=policy.policy_name, policy_version=policy.policy_version,
            overlap_diagnostics=tuple(overlaps),
            return_correlation_diagnostics=tuple(correlations),
        )

    # 1. Policy requires at least one named predecessor comparison.
    if policy.require_predecessor_comparison and not card.predecessors:
        return _result(
            "CANNOT_DETERMINE", "BLOCK",
            "distinctness policy requires at least one predecessor comparison; the hypothesis "
            "card names none.", [], [],
        )

    # 2. Qualitative-first: the reviewer-signed card verdict is decisive.
    if card.overall_verdict not in policy.accepted_card_verdicts:
        return _result(
            card.overall_verdict, "BLOCK",
            f"hypothesis card overall verdict is {card.overall_verdict}; the gate only admits "
            f"{list(policy.accepted_card_verdicts)}.", [], [],
        )

    # 3. The candidate's own training signals.
    candidate_by_symbol: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            df = signals_provider(strategy_name, symbol)
        except Exception as exc:  # noqa: BLE001 - fail closed, never abort
            return _result(
                "CANNOT_DETERMINE", "BLOCK",
                f"could not produce {strategy_name}'s training-window signals for {symbol}: "
                f"{type(exc).__name__}: {exc}", [], [],
            )
        if df is not None and not df.empty:
            candidate_by_symbol[symbol] = df

    total_candidate_trades = sum(len(df) for df in candidate_by_symbol.values())
    if total_candidate_trades < policy.min_candidate_trades:
        return _result(
            "CANNOT_DETERMINE", "BLOCK",
            f"only {total_candidate_trades} training-window trade(s) for {strategy_name} across "
            f"the universe; need >= {policy.min_candidate_trades} to run the overlap diagnostic.",
            [], [],
        )

    overlaps: list[OverlapDiagnostic] = []
    correlations: list[ReturnCorrelationDiagnostic] = []
    cannot_determine: list[str] = []
    #: A predecessor's training-window backtest RAISED (infrastructure
    #: failure) - "malformed evidence", a hard-block category, distinct from
    #: the predecessor merely being too sparse. Never softened to a
    #: diagnostic.
    predecessor_evidence_errors: list[str] = []
    alarming: list[str] = []

    for predecessor in card.predecessors:
        for symbol, cand_df in candidate_by_symbol.items():
            try:
                pred_df = signals_provider(predecessor.name, symbol)
            except Exception as exc:  # noqa: BLE001 - fail closed
                pred_df = None
                detail = f"predecessor backtest raised {type(exc).__name__}: {exc}"
                predecessor_evidence_errors.append(f"{predecessor.name}/{symbol}: {detail}")
            else:
                detail = ""

            if pred_df is None or len(pred_df) < policy.min_predecessor_trades:
                have = 0 if pred_df is None else len(pred_df)
                msg = detail or (
                    f"only {have} training-window trade(s) for predecessor {predecessor.name} on "
                    f"{symbol}; need >= {policy.min_predecessor_trades}."
                )
                overlaps.append(OverlapDiagnostic(
                    predecessor=predecessor.name, symbol=symbol,
                    candidate_entries=len(cand_df), predecessor_entries=(0 if pred_df is None else len(pred_df)),
                    observed_overlap=0, null_expected_overlap=0.0,
                    permutation_p_value=1.0, effect_size=0.0,
                    status="CANNOT_DETERMINE", detail=msg,
                ))
                cannot_determine.append(f"{predecessor.name}/{symbol}: {msg}")
                continue

            diag = overlap_permutation_test(
                candidate_dates=cand_df["entry_date"],
                predecessor_dates=pred_df["entry_date"],
                trading_calendar=calendar_provider(symbol),
                tolerance_days=policy.overlap_date_tolerance_days,
                permutations=policy.overlap_permutations,
                seed=_pair_seed(policy, strategy_name, predecessor.name, symbol),
            )
            diag = OverlapDiagnostic(
                predecessor=predecessor.name, symbol=symbol,
                candidate_entries=diag.candidate_entries, predecessor_entries=diag.predecessor_entries,
                observed_overlap=diag.observed_overlap, null_expected_overlap=diag.null_expected_overlap,
                permutation_p_value=diag.permutation_p_value, effect_size=diag.effect_size,
                status="COMPUTED", detail=diag.detail,
            )
            overlaps.append(diag)
            if diag.permutation_p_value <= policy.overlap_alarm_p_value:
                alarming.append(
                    f"{predecessor.name}/{symbol} (p={diag.permutation_p_value:.4f}, "
                    f"effect {diag.effect_size:.2f})"
                )

            correlations.append(_return_correlation(
                predecessor.name, symbol, cand_df, pred_df, policy.overlap_date_tolerance_days,
            ))

    # An empirical alarm (observed overlap in the p<=alarm tail of its own
    # null) CONTRADICTS the card's distinct claim and hard-blocks. Checked
    # BEFORE the CANNOT_DETERMINE handling below: a contradicted claim is a
    # contradicted claim even if a *different* predecessor pair happened to be
    # too sparse to test.
    if alarming:
        return _result(
            "TOO_SIMILAR", "BLOCK",
            "signal-overlap permutation test contradicts the card's distinct claim for "
            + "; ".join(alarming)
            + f" (observed overlap in the p<={policy.overlap_alarm_p_value} tail of its own null).",
            overlaps, correlations,
        )

    # A predecessor's backtest RAISING is malformed evidence, not sparse
    # evidence - the CEO directive lists "malformed evidence" as a hard-block
    # category. This is NOT eligible for the CANNOT_DETERMINE-diagnostic
    # softening below.
    if predecessor_evidence_errors:
        return _result(
            "CANNOT_DETERMINE", "BLOCK",
            "a named predecessor's training-window backtest could not be produced (error, not "
            "sparsity) - failing closed: " + "; ".join(predecessor_evidence_errors),
            overlaps, correlations,
        )

    if cannot_determine:
        # CEO directive 2026-08-29 (Decision - Epoch C Over-Filtering Audit):
        # a computed CANNOT_DETERMINE - the empirical overlap test could not
        # be built because a NAMED PREDECESSOR produced too few training
        # trades - is now a DIAGNOSTIC, not a hard block, when the qualitative
        # card verdict is accepted by policy. Reaching this point already
        # guarantees that (step 2 above blocks any card whose overall verdict
        # is outside policy.accepted_card_verdicts), so the candidate PROCEEDS,
        # deferring to the reviewer-signed card. The limitation is recorded in
        # full - both here and in each affected OverlapDiagnostic
        # (status="CANNOT_DETERMINE") - so it is never silently dropped.
        return _result(
            "CANNOT_DETERMINE", "PROCEED",
            "empirical signal-overlap comparison unavailable because a named predecessor's "
            "training-window evidence is too sparse to build a permutation null: "
            + "; ".join(cannot_determine)
            + f". Per CEO directive (Decision - Epoch C Over-Filtering Audit, 2026-08-29) this is a "
            f"DIAGNOSTIC when the qualitative card is accepted: proceeding on the reviewer-signed "
            f"card verdict {card.overall_verdict} (reviewer {card.reviewer}). The limitation is "
            "recorded, not waived - the expensive audit remains the real test.",
            overlaps, correlations,
        )

    return _result(
        card.overall_verdict, "PROCEED",
        f"hypothesis card verdict {card.overall_verdict} (reviewer {card.reviewer}); "
        f"signal overlap vs. {len(card.predecessors)} predecessor(s) not distinguishable from "
        "chance across the universe.",
        overlaps, correlations,
    )
