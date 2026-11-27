"""DATA_007 — Look-ahead bias detection.

Two distinct mechanisms, because RegimeDetector.detect() and every
strategy's generate_signal() both evaluate only the LAST row of whatever df
they're given — see the spec's Post-freeze amendments for why a naive
"compare data[:k+1] vs data[:k+1+m]" test is unimplementable as originally
worded.

* Regime detector: cross-checks detect_series(...)[k] against
  detect(df.iloc[:k+1]).regime (a single truncated call) at sampled k. A
  mismatch means detect_series stopped being causal. detect_series is called
  on a lookback-bounded tail ending at k, not the full df from position 0 —
  its per-position loop recomputes every indicator over an ever-growing
  window from scratch (O(n^2) over the full history), which is fine at a
  bounded lookback but hangs for hours on a 5m-scale (~95k row) series. The
  bound is generous enough that indicator warm-up and percentile ranking are
  fully converged (see _bounded_regime_value), so this is the same value
  detect_series(df)[k] would have produced, just without the wasted O(n^2)
  full-series computation only 20 sampled points ever read.
* Strategies: a PURITY/DETERMINISM check, not full look-ahead coverage.
  generate_signal(df.iloc[:k+1])'s result depends only on that slice's
  content, which is identical regardless of the source array's total
  length — so this checks that calling it from a short vs. a padded-longer
  source array produces the identical Signal, which catches hidden mutable
  state or code reading len(df)/absolute position instead of the last row.
  It does NOT substitute for reviewing each strategy's indicator math for
  rolling(center=True)/shift(-1)-style bugs (noted in every recommendation).

Coverage is explicit, not implied:
* Covered: RegimeDetector, swing_ema, orb, candle_momentum,
  post_selloff_reversion, turn_of_month — deterministic functions of one
  already-loaded series, evaluable via generate_signal(df) alone.
* Excluded: expiry_orb, nr7 (need a second daily-history df threaded via
  DAILY_CONTEXT_KWARG, truncated independently — not modeled here),
  gap_fade (same, keyed to a VIX series), pairs (generate_signal operates
  on a pre-constructed multi-instrument spread, not a raw single-symbol df).
* Future work: these four need strategy-specific look-ahead validation in a
  later research phase, not Gate 0.

Fails closed: any exception, or any non-Signal / invalid-.signal return
from a covered strategy, is FAIL/CRITICAL with the offending value recorded.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from research.core.models import CheckContext, CheckResult, CheckStatus, Severity
from research.core.registry import register_check
from strategies.base_strategy import Signal
from strategies.factory import create_strategy
from strategies.regime_detector import RegimeDetector

CHECK_ID = "DATA_007"
CHECK_NAME = "Look-Ahead Bias"
CATEGORY = "methodology"

#: timeframe -> strategy names covered on that timeframe (matches how
#: main.py's --timeframe/--strategy pairing is actually used).
_COVERED_BY_TIMEFRAME: dict[str, list[str]] = {
    "1d": ["swing_ema", "post_selloff_reversion", "turn_of_month"],
    "5m": ["orb", "candle_momentum"],
}
_EXCLUDED_STRATEGIES: dict[str, str] = {
    "expiry_orb": "needs a second daily-history df threaded via DAILY_CONTEXT_KWARG, truncated independently",
    "nr7": "needs a second daily-history df threaded via DAILY_CONTEXT_KWARG, truncated independently",
    "gap_fade": "needs a second VIX-history df threaded via DAILY_CONTEXT_KWARG, truncated independently",
    "pairs": "generate_signal operates on a pre-constructed multi-instrument spread, not a raw single-symbol df",
}
_VALID_SIGNAL_TYPES = {"LONG", "SHORT", "WAIT"}


@register_check(id=CHECK_ID, name=CHECK_NAME, category=CATEGORY)
def run(context: CheckContext) -> CheckResult:
    df = context.dataframe
    thresholds = context.config["thresholds"]
    m = thresholds["lookahead_future_bars"]
    n_samples = thresholds["lookahead_sample_points"]

    detector = RegimeDetector()
    strategies_here = _COVERED_BY_TIMEFRAME.get(context.timeframe, [])

    min_k = detector.min_bars
    max_k = len(df) - m - 1
    if max_k <= min_k:
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.SKIPPED,
            severity=Severity.INFO,
            summary=f"Only {len(df)} bars available; need > {min_k + m + 1} to sample look-ahead checks safely.",
            evidence={"rows_available": len(df), "min_required": min_k + m + 1},
            recommendation="Fetch more history for this symbol/timeframe.",
            symbol=context.symbol, timeframe=context.timeframe,
        )

    sample_ks = sorted(set(np.linspace(min_k, max_k, num=n_samples, dtype=int)))

    regime_mismatches = _check_regime_detector(detector, df, sample_ks, m)

    strategy_mismatches: dict[str, list[int]] = {}
    fatal: dict[str, Any] | None = None
    for name in strategies_here:
        try:
            outcome = _check_strategy_purity(name, context.symbol, df, sample_ks, m)
        except _FatalCheckError as exc:
            fatal = {"strategy": name, **exc.evidence}
            break
        if outcome:
            strategy_mismatches[name] = outcome

    evidence = {
        "covered_strategies": strategies_here,
        "excluded_strategies": _EXCLUDED_STRATEGIES,
        "sampled_bars": sample_ks,
        "regime_mismatches": regime_mismatches,
        "strategy_mismatches": strategy_mismatches,
    }
    recommendation = (
        "This check does not substitute for reviewing each covered strategy's indicator math "
        "for rolling(center=True)/shift(-1)-style bugs."
    )

    if fatal is not None:
        evidence["fatal_error"] = fatal
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.FAIL,
            severity=Severity.CRITICAL,
            summary=f"Strategy '{fatal['strategy']}' failed closed during the look-ahead harness: "
                    f"{fatal.get('reason', 'see evidence')}.",
            evidence=evidence, recommendation=recommendation,
            symbol=context.symbol, timeframe=context.timeframe,
        )

    if regime_mismatches or strategy_mismatches:
        return CheckResult.make(
            check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.FAIL,
            severity=Severity.CRITICAL,
            summary=(
                f"{len(regime_mismatches)} regime-detector mismatch(es) and "
                f"{len(strategy_mismatches)} strategy purity mismatch(es) at sampled bars."
            ),
            evidence=evidence, recommendation=recommendation,
            symbol=context.symbol, timeframe=context.timeframe,
        )

    return CheckResult.make(
        check_id=CHECK_ID, name=CHECK_NAME, category=CATEGORY, status=CheckStatus.PASS, severity=Severity.INFO,
        summary=f"No look-ahead mismatches across {len(sample_ks)} sampled bars "
                f"for the regime detector and {len(strategies_here)} covered strategy(ies).",
        evidence=evidence, recommendation=recommendation,
        symbol=context.symbol, timeframe=context.timeframe,
    )


class _FatalCheckError(Exception):
    def __init__(self, evidence: dict[str, Any]):
        super().__init__(evidence.get("reason", "fatal check error"))
        self.evidence = evidence


#: Multiple of the detector's longest indicator period given as backward
#: warm-up margin to the bounded detect_series() call in
#: _bounded_regime_value, so Wilder EMA convergence and the percentile rank
#: both settle to the same value the unbounded, full-history computation
#: would produce. Scaled off the detector's own periods (not a flat
#: constant) so this stays correct if DATA_007 is ever pointed at a
#: RegimeDetector built with non-default periods, not just today's
#: RegimeDetector() defaults. Verified empirically by
#: test_bounded_regime_check_matches_original_full_history_computation.
_REGIME_WARMUP_PERIODS_MULTIPLE = 15


def _bounded_regime_value(detector: RegimeDetector, df, k: int, forward_margin: int) -> str:
    """detect_series(...)'s regime at bar k, computed over a small bounded
    window around k rather than the full df from position 0.

    The window extends backward far enough for indicator/percentile warm-up
    to converge, AND forward past k by `forward_margin` bars — real future
    data for detect_series to leak from if it ever stops being causal.
    Ending the window exactly at k (no forward margin) would starve
    detect_series of anything to leak regardless of how broken it became,
    silently defeating the check this helper exists to keep alive — see
    test_regime_check_still_catches_a_noncausal_detect_series.
    """
    lookback = detector.percentile_window + _REGIME_WARMUP_PERIODS_MULTIPLE * max(
        detector.adx_period, detector.atr_period, detector.bb_period
    )
    start = max(0, k + 1 - lookback)
    end = min(len(df), k + 1 + forward_margin)
    series = detector.detect_series(df.iloc[start:end])
    return series.iloc[k - start]


def _check_regime_detector(
    detector: RegimeDetector, df, sample_ks: list[int], m: int
) -> list[dict[str, Any]]:
    mismatches = []
    for k in sample_ks:
        series_value = _bounded_regime_value(detector, df, k, forward_margin=m)
        truncated_value = detector.detect(df.iloc[: k + 1]).regime
        if series_value != truncated_value:
            mismatches.append({"bar": k, "detect_series": series_value, "detect_truncated": truncated_value})
    return mismatches


def _check_strategy_purity(name: str, symbol: str, df, sample_ks: list[int], m: int) -> list[int]:
    """generate_signal(df.iloc[:k+1]) must be identical whether df has exactly
    k+1 rows or k+1+m rows — see module docstring for what this does/doesn't prove."""
    mismatches = []
    for k in sample_ks:
        short_signal = _run_strategy(name, symbol, df.iloc[: k + 1])
        long_source_signal = _run_strategy(name, symbol, df.iloc[: min(k + 1 + m, len(df))].iloc[: k + 1])
        if _signal_key(short_signal) != _signal_key(long_source_signal):
            mismatches.append(k)
    return mismatches


def _run_strategy(name: str, symbol: str, sliced_df) -> Signal:
    try:
        strategy = create_strategy(name, symbol)
        signal = strategy.generate_signal(sliced_df)
    except Exception as exc:  # noqa: BLE001 - deliberately fail closed with diagnostics
        raise _FatalCheckError({
            "reason": f"{type(exc).__name__}: {exc}", "exception_type": type(exc).__name__,
        }) from exc

    if not isinstance(signal, Signal) or signal.signal not in _VALID_SIGNAL_TYPES:
        raise _FatalCheckError({
            "reason": f"generate_signal returned {signal!r}, not a valid Signal", "returned_value": repr(signal),
        })
    return signal


def _signal_key(signal: Signal) -> tuple:
    return (signal.signal, signal.entry, signal.stop_loss, signal.take_profit)
