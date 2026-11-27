"""Epoch C Power/MDE Pre-Screen: a cheap, training-only check of whether a
strategy hypothesis is statistically worth sending into a full audit
(hours) at all. Answers "is this observable and testable", never "is this
profitable" - it runs a candidate's own shipped default parameters exactly
ONCE (no grid, no folds, no cost/slippage sensitivity, no alternates), and
never reads holdout data.

See Brain/06 Decisions/Decision - Epoch C Power MDE Gate.md for the full
design and the CEO-approved statistical assumptions this implements.

Deliberately reuses existing infrastructure rather than inventing a
parallel one: research.audit.evaluators._shared.run_strategy() for the one
cheap backtest, research.holdout.HoldoutRegistry.training_only() for the
holdout boundary (the same mechanism every other training-phase read in
this project already trusts), and statistics.NormalDist for the power
calculation (the same stdlib class research.dsr already uses).
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import pandas as pd

from research.audit.evaluators._shared import run_strategy
from research.holdout import HoldoutRegistry
from research.power_screen_policy import PowerScreenPolicy
from strategies.factory import DAILY_CONTEXT_KWARG

_NORMAL = NormalDist()

#: Below this, an aggregate gross_pnl or r_multiple sum is treated as "no
#: stable estimate exists" rather than divided by - see cost_breakeven_r().
#: Relative, not absolute: a $0.50 net edge across $50,000 of gross trade
#: activity is exactly as "cancels out" as a literal cent-for-cent wash,
#: regardless of the dollar scale involved - a fixed absolute epsilon on a
#: dollar sum would miss the former entirely.
_NEAR_ZERO_RELATIVE_FRACTION = 0.01


@dataclass(frozen=True)
class PowerScreenResult:
    """One candidate's Power/MDE pre-screen outcome - every field the CEO's
    reporting spec requires, nothing that implies a profitability claim."""

    strategy_name: str
    symbol: str
    timeframe: str
    training_start: str
    training_end: str
    signal_opportunity_count: int
    effective_n_training: int
    projected_effective_n_holdout: float | None
    dispersion_r: float | None
    cost_breakeven_r: float | None
    minimum_meaningful_effect_r: float | None
    mde_r: float | None
    alpha: float
    power_target: float
    reference_horizon_months: int
    classification: str
    reason: str
    policy_name: str
    policy_version: str


def effective_sample_size(trades: pd.DataFrame) -> int:
    """Overlap-clustering effective sample size: merge trades whose
    [entry_time, exit_time] windows overlap (transitively) into one cluster
    each, and return the cluster count - the CEO-approved, sole-authorized
    dependence-discount method (never an autocorrelation/AR(1) model).

    Deterministic and order-independent: sorts by entry_time first.

    Args:
        trades: A trades frame with entry_time/exit_time columns (any
            other columns are ignored).

    Returns:
        The number of independent clusters, 0 for an empty frame.
    """
    if trades.empty:
        return 0
    pairs = sorted(zip(trades["entry_time"], trades["exit_time"]))
    clusters = 1
    current_end = pairs[0][1]
    for entry, exit_ in pairs[1:]:
        if entry < current_end:
            current_end = max(current_end, exit_)
        else:
            clusters += 1
            current_end = exit_
    return clusters


def minimum_detectable_effect(sigma: float, n_eff: float, alpha: float, power: float) -> float:
    """The smallest true mean effect a sample of n_eff roughly-independent
    observations, at this dispersion, could detect with the given power and
    significance level - standard one-sample power-analysis formula.

    Args:
        sigma: Sample standard deviation of the outcome variable.
        n_eff: Effective (dependence-discounted) sample size.
        alpha: Two-sided significance level.
        power: Target statistical power (1 - beta).

    Returns:
        The minimum detectable effect, in the same units as sigma.

    Raises:
        ValueError: If n_eff <= 0 (undefined - nothing to detect from).
    """
    if n_eff <= 0:
        raise ValueError(f"n_eff must be positive to compute a minimum detectable effect, got {n_eff}.")
    z_alpha = _NORMAL.inv_cdf(1 - alpha / 2)
    z_power = _NORMAL.inv_cdf(power)
    return (z_alpha + z_power) * sigma / (n_eff ** 0.5)


def cost_breakeven_r(trades: pd.DataFrame) -> float | None:
    """The per-trade R-multiple needed just to cover this run's own real,
    realized trading costs - "how many R of edge do costs eat, on average."

    Derived in aggregate, not per-trade, to stay robust to individual
    near-zero-gross-P&L trades: average risk-per-trade in dollars is
    estimated as mean(gross_pnl) / mean(r_multiple) (both aggregated over
    the whole sample, since gross_pnl_i = r_multiple_i * risk_dollars_i for
    every trade), then breakeven_R = mean(costs) / that estimate. Uses only
    columns BacktestResult.trades_dataframe() already provides - no new
    cost-model call, no re-run.

    Args:
        trades: A trades frame with gross_pnl/costs/r_multiple columns.

    Returns:
        The breakeven R-multiple (>= 0 in the ordinary case), or None if
        the aggregate gross edge is too close to zero to derive a stable
        dollars-per-R estimate - fails closed rather than dividing by a
        near-zero denominator.
    """
    if trades.empty:
        return None
    gross_sum = float(trades["gross_pnl"].sum())
    r_sum = float(trades["r_multiple"].sum())
    gross_scale = float(trades["gross_pnl"].abs().sum())
    r_scale = float(trades["r_multiple"].abs().sum())
    if gross_scale == 0.0 or r_scale == 0.0:
        return None
    if abs(gross_sum) < _NEAR_ZERO_RELATIVE_FRACTION * gross_scale:
        return None
    if abs(r_sum) < _NEAR_ZERO_RELATIVE_FRACTION * r_scale:
        return None
    costs_sum = float(trades["costs"].sum())
    n = len(trades)
    return costs_sum * r_sum / (gross_sum * n)


def classify(mde_r: float, minimum_meaningful_effect_r: float, policy: PowerScreenPolicy) -> str:
    """POWERED / BORDERLINE / UNDERPOWERED, per the policy's cost_margin_multiplier
    and its mechanically-derived underpowered_multiplier (2x it) - never a
    third free number.

    Args:
        mde_r: The candidate's own computed minimum detectable effect.
        minimum_meaningful_effect_r: cost_margin_multiplier * cost_breakeven_r.
        policy: The governing PowerScreenPolicy.

    Returns:
        "POWERED", "BORDERLINE", or "UNDERPOWERED".
    """
    underpowered_threshold = (policy.underpowered_multiplier / policy.cost_margin_multiplier) * minimum_meaningful_effect_r
    if mde_r <= minimum_meaningful_effect_r:
        return "POWERED"
    if mde_r > underpowered_threshold:
        return "UNDERPOWERED"
    return "BORDERLINE"


def _unavailable(strategy_name, symbol, timeframe, training_start, training_end, policy, reason) -> PowerScreenResult:
    """The one fail-closed result shape: never guesses, never substitutes a
    default, never marks a candidate POWERED when a required input
    couldn't be computed reliably."""
    return PowerScreenResult(
        strategy_name=strategy_name, symbol=symbol, timeframe=timeframe,
        training_start=str(training_start), training_end=str(training_end),
        signal_opportunity_count=0, effective_n_training=0, projected_effective_n_holdout=None,
        dispersion_r=None, cost_breakeven_r=None, minimum_meaningful_effect_r=None, mde_r=None,
        alpha=policy.alpha, power_target=policy.power_target,
        reference_horizon_months=policy.reference_horizon_months,
        classification="UNAVAILABLE", reason=reason,
        policy_name=policy.policy_name, policy_version=policy.policy_version,
    )


def screen_candidate(
    strategy_name: str,
    symbol: str,
    timeframe: str,
    raw_data: dict,
    holdout_registry: HoldoutRegistry,
    holdout_id: str,
    policy: PowerScreenPolicy,
    *,
    context_holdout_id: str | None = None,
    capital: float = 100_000.0,
) -> PowerScreenResult:
    """Screen one (strategy, symbol, timeframe) candidate: training data
    only, one unmodified run_strategy() call, no parameter search, no
    profitability optimization.

    Args:
        strategy_name: Registered strategy name (strategies.factory).
        symbol: Instrument to screen.
        timeframe: Primary timeframe ("5m" or "1d").
        raw_data: (symbol, timeframe) -> full OHLCV DataFrame (and, for
            dual-timeframe strategies, the daily/VIX context key too) - the
            UNRESTRICTED frame as loaded from the warehouse. This function,
            not the caller, is responsible for cutting it to the training
            window; it never passes the unrestricted frame to run_strategy().
        holdout_registry: Where holdout_id (and context_holdout_id, if
            given) are registered - training_only() is the sole path this
            function ever reads raw_data through.
        holdout_id: The registered holdout whose training_start defines
            this screen's data boundary for (symbol, timeframe). Using an
            already-registered id (e.g. Epoch B's own) means this never
            needs to invent a boundary date of its own.
        policy: The governing PowerScreenPolicy (alpha, power_target,
            cost_margin_multiplier, reference_horizon_months).
        context_holdout_id: Required if strategy_name needs a daily/VIX
            context series (strategies.factory.DAILY_CONTEXT_KWARG) - the
            registered holdout for that context (symbol, "1d") pair.
            Omitting it for a strategy that needs context fails closed
            (UNAVAILABLE), it never silently reads the context series
            unrestricted.
        capital: Starting capital for the one backtest run - does not
            affect any R-multiple-based statistic here, since R-multiples
            are scale-invariant by construction.

    Returns:
        The screen's result - UNAVAILABLE (never POWERED) if any required
        statistical input could not be computed reliably.
    """
    meta = holdout_registry.metadata(holdout_id)
    training_start = pd.Timestamp(meta["training_start"])
    training_end = pd.Timestamp(meta["training_end"])

    scoped_raw_data = dict(raw_data)
    scoped_raw_data[(symbol, timeframe)] = holdout_registry.training_only(raw_data[(symbol, timeframe)], holdout_id)

    if strategy_name in DAILY_CONTEXT_KWARG:
        if context_holdout_id is None:
            return _unavailable(
                strategy_name, symbol, timeframe, training_start, training_end, policy,
                f"{strategy_name} requires daily/VIX context data (DAILY_CONTEXT_KWARG) but no "
                "context_holdout_id was provided - refusing to read that series unrestricted.",
            )
        context_symbol = "INDIAVIX" if DAILY_CONTEXT_KWARG[strategy_name] == "vix_df" else symbol
        scoped_raw_data[(context_symbol, "1d")] = holdout_registry.training_only(
            raw_data[(context_symbol, "1d")], context_holdout_id,
        )

    try:
        result = run_strategy(strategy_name, symbol, timeframe, scoped_raw_data, capital=capital)
    except ValueError as exc:
        # BacktestEngine.run() raises ValueError below strategy.min_bars (or
        # for empty data) - a training window too short for this strategy's
        # own warmup is exactly a "required input can't be computed
        # reliably" case, not a crash.
        return _unavailable(
            strategy_name, symbol, timeframe, training_start, training_end, policy,
            f"insufficient training-window history for {strategy_name}'s own warmup: {exc}",
        )
    trades = result.trades_dataframe()

    n_signals = len(trades)
    if n_signals < 2:
        return _unavailable(
            strategy_name, symbol, timeframe, training_start, training_end, policy,
            f"only {n_signals} trade(s) in the training window; need at least 2 to estimate "
            "return dispersion.",
        )

    training_days = (training_end - training_start).days
    if training_days <= 0:
        return _unavailable(
            strategy_name, symbol, timeframe, training_start, training_end, policy,
            f"degenerate training window ({training_days} days) - training_end must be after training_start.",
        )

    training_cluster_count = effective_sample_size(trades)
    clusters_per_year = training_cluster_count / (training_days / 365.25)
    n_eff_holdout = clusters_per_year * (policy.reference_horizon_months / 12)

    breakeven = cost_breakeven_r(trades)
    if breakeven is None:
        return _unavailable(
            strategy_name, symbol, timeframe, training_start, training_end, policy,
            "cannot derive a stable cost-breakeven estimate: the training window's aggregate "
            "gross edge is too close to zero for a reliable dollars-per-R estimate.",
        )

    sigma = float(trades["r_multiple"].std(ddof=1))
    mde = minimum_detectable_effect(sigma, n_eff_holdout, policy.alpha, policy.power_target)
    minimum_meaningful_effect = policy.cost_margin_multiplier * breakeven
    classification = classify(mde, minimum_meaningful_effect, policy)

    reason = (
        f"MDE={mde:.4f}R vs. minimum meaningful effect={minimum_meaningful_effect:.4f}R "
        f"({policy.cost_margin_multiplier:g}x the {breakeven:.4f}R training-window cost breakeven), "
        f"projected to {policy.reference_horizon_months} months at n_eff≈{n_eff_holdout:.1f} "
        f"(from {training_cluster_count} training-window cluster(s))."
    )

    return PowerScreenResult(
        strategy_name=strategy_name, symbol=symbol, timeframe=timeframe,
        training_start=str(training_start.date()), training_end=str(training_end.date()),
        signal_opportunity_count=n_signals, effective_n_training=training_cluster_count,
        projected_effective_n_holdout=n_eff_holdout, dispersion_r=sigma, cost_breakeven_r=breakeven,
        minimum_meaningful_effect_r=minimum_meaningful_effect, mde_r=mde,
        alpha=policy.alpha, power_target=policy.power_target,
        reference_horizon_months=policy.reference_horizon_months,
        classification=classification, reason=reason,
        policy_name=policy.policy_name, policy_version=policy.policy_version,
    )
