"""Deflated Sharpe Ratio (DSR): the actual statistical correction Selection
Bias Controls (research/selection_bias.py) prepares the inputs for, but
deliberately does not compute itself.

Implements Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting, and Non-Normality".
Uses the normal-approximation form (skewness=0, kurtosis=3): this project's
Evidence Database stores aggregated per-run metrics, not trade-level
returns (a deliberate Tier 1 scope decision - see research/evidence_db.py's
module docstring), so the return distribution's true skewness/kurtosis
aren't available to condition on. This is a disclosed simplification, not a
silent one - callers who later build Tier 2 trade-level persistence can
pass real skewness/kurtosis and get the full, non-normal-approximated form
for free, since both parameters are already exposed here.
"""
from __future__ import annotations

import math
from statistics import NormalDist, variance

from research.selection_bias import DSRInputs

_NORMAL = NormalDist()

#: Euler-Mascheroni constant, per Bailey & Lopez de Prado (2014) eq. 10.
_EULER_MASCHERONI = 0.5772156649015329


def probabilistic_sharpe_ratio(
    observed_sr: float, benchmark_sr: float, n_observations: int, *, skewness: float = 0.0, kurtosis: float = 3.0,
) -> float:
    """P(true Sharpe ratio > benchmark_sr), given an observed Sharpe ratio
    estimated from n_observations returns.

    Args:
        observed_sr: The strategy's achieved Sharpe ratio.
        benchmark_sr: The Sharpe ratio to test significance against - 0 for
            "is this strategy's edge real at all", or expected_max_sharpe_ratio()'s
            output for "is it real after accounting for how many trials it beat".
        n_observations: Number of return observations the Sharpe ratio was
            computed from (e.g. StrategyEvidence.sample_size.trade_count).
        skewness: Sample skewness of returns. 0.0 (normal) unless real
            trade-level returns are available to compute it from.
        kurtosis: Sample kurtosis of returns. 3.0 (normal) unless real
            trade-level returns are available to compute it from.

    Returns:
        A probability in [0, 1].

    Raises:
        ValueError: If n_observations < 2 (the estimator is undefined), or if the
            denominator term (1 - skewness*observed_sr + ((kurtosis-1)/4)*observed_sr**2)
            is negative (the distribution parameters are invalid).
    """
    if n_observations < 2:
        raise ValueError(f"n_observations must be >= 2 to estimate a Sharpe ratio's distribution, got {n_observations}.")

    numerator = (observed_sr - benchmark_sr) * (n_observations - 1) ** 0.5
    denominator_squared = 1 - skewness * observed_sr + ((kurtosis - 1) / 4) * observed_sr ** 2
    if denominator_squared < 0:
        raise ValueError(
            f"Invalid distribution parameters: denominator term (1 - skewness*observed_sr + "
            f"((kurtosis-1)/4)*observed_sr**2) = {denominator_squared} < 0 is undefined. "
            f"Inputs: observed_sr={observed_sr}, benchmark_sr={benchmark_sr}, "
            f"n_observations={n_observations}, skewness={skewness}, kurtosis={kurtosis}."
        )
    denominator = denominator_squared ** 0.5
    return _NORMAL.cdf(numerator / denominator)


def expected_max_sharpe_ratio(sharpe_ratios: list[float], n_trials: int) -> float:
    """E[max Sharpe ratio] expected under the null across n_trials
    independent trials, given the variance observed across achieved ones.

    This is DSR's "benchmark" - not zero, but the Sharpe ratio you'd expect
    the best of n_trials attempts to show even with no real edge, purely
    from selection (Winner's Curse - see selection_bias.WINNERS_CURSE_NOTE).

    Args:
        sharpe_ratios: Achieved Sharpe ratios across the trials to estimate
            variance from (need not be all n_trials of them - a sample is
            fine, but at least 2 values are needed for a variance estimate).
        n_trials: Total number of independent trials actually run (from
            SelectionBiasSummary.total_trials or DSRInputs.n_trials) - the
            true denominator, including trials that never finished a run.

    Returns:
        The expected maximum Sharpe ratio under the null.

    Raises:
        ValueError: If fewer than 2 sharpe_ratios are given, or n_trials < 2.
    """
    if len(sharpe_ratios) < 2:
        raise ValueError(f"Need at least 2 Sharpe ratios to estimate their variance, got {len(sharpe_ratios)}.")
    if n_trials < 2:
        raise ValueError(f"n_trials must be >= 2 (a single trial has no selection to correct for), got {n_trials}.")

    var = variance(sharpe_ratios)
    return var ** 0.5 * (
        (1 - _EULER_MASCHERONI) * _NORMAL.inv_cdf(1 - 1 / n_trials)
        + _EULER_MASCHERONI * _NORMAL.inv_cdf(1 - 1 / (n_trials * math.e))
    )


def deflated_sharpe_ratio(
    dsr_inputs: DSRInputs, n_observations: int, *, skewness: float = 0.0, kurtosis: float = 3.0,
) -> float:
    """The actual Winner's Curse correction: P(true Sharpe ratio > the
    Sharpe ratio expected from selection alone), for the strategy's best
    achieved Sharpe ratio.

    Args:
        dsr_inputs: fetch_dsr_inputs()'s output for one strategy.
        n_observations: Number of return observations the strategy's best
            Sharpe ratio was computed from.
        skewness: See probabilistic_sharpe_ratio.
        kurtosis: See probabilistic_sharpe_ratio.

    Returns:
        A probability in [0, 1] - DSR conditions significance on n_trials,
        so this is harder to clear than a naive single-trial PSR at the
        same observed Sharpe ratio.

    Raises:
        ValueError: If dsr_inputs has no achieved Sharpe ratios at all, or
            fewer than 2 (can't estimate their variance).
    """
    if dsr_inputs.best_sharpe_ratio is None or not dsr_inputs.achieved_sharpe_ratios:
        raise ValueError(
            f"No achieved Sharpe ratios for {dsr_inputs.strategy_name!r} - "
            "check that its trials have a run_key linking them to real Evidence "
            "Database runs (see research/audit/engine.py's run_id parameter)."
        )
    if len(dsr_inputs.achieved_sharpe_ratios) < 2:
        raise ValueError(
            f"Need >= 2 achieved Sharpe ratios to estimate their variance for DSR, "
            f"got {len(dsr_inputs.achieved_sharpe_ratios)} for {dsr_inputs.strategy_name!r}."
        )

    benchmark_sr = expected_max_sharpe_ratio(dsr_inputs.achieved_sharpe_ratios, dsr_inputs.n_trials)
    return probabilistic_sharpe_ratio(
        dsr_inputs.best_sharpe_ratio, benchmark_sr, n_observations, skewness=skewness, kurtosis=kurtosis,
    )
