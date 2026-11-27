"""AUDIT_EVAL_PARAM_SENSITIVITY — one-at-a-time parameter grid sweep, with
independent walk-forward/Monte Carlo/bootstrap re-validation of the best
alternate configuration found (not just a better full-sample number)."""
from __future__ import annotations

import numpy as np

from research.audit.evaluators._shared import (
    cost_model_for,
    pooled_trades_after_rerun,
    profit_factor,
    run_strategy,
)
from research.audit.models import (
    AlternateConfigurationEvidence,
    Measurement,
    ParameterGridPoint,
    ParameterSensitivityEvidence,
)
from research.core.registry import register_check
from strategies.factory import create_strategy

CHECK_ID = "AUDIT_EVAL_PARAM_SENSITIVITY"
PERTURBATION_FRACTIONS = (0.8, 1.2)
#: An alternate must beat the default's PF by more than this to be worth
#: flagging - guards against chasing noise in a flat parameter surface.
IMPROVEMENT_THRESHOLD = 1.05
#: Share of ALL grid points (not just the best one's literal neighbors)
#: that must be net-profitable for the best point to count as non-isolated.
NEIGHBOR_PROFITABLE_FRACTION = 0.8


@register_check(id=CHECK_ID, name="Parameter Sensitivity", category="robustness")
def run(strategy_name, backtest_results, raw_data, config) -> ParameterSensitivityEvidence:
    any_symbol = next(iter(backtest_results.keys()))[0]
    default_params = dict(create_strategy(strategy_name, any_symbol).params)
    numeric_params = {
        name: value for name, value in default_params.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    # Every grid point must be priced under the strategy's real cost schedule -
    # a delivery strategy swept under the intraday default produces a wrong
    # parameter surface (and so a wrong parameter_surface_stable verdict).
    cost_model = cost_model_for(config)

    default_point = _evaluate_point(strategy_name, backtest_results.keys(), raw_data, default_params, cost_model)
    if default_point is None:
        # Unlike a perturbation, the default (shipped) params have nothing to
        # fall back to - if even they can't be backtested, there is no valid
        # point to build a grid around at all.
        raise RuntimeError(
            f"Parameter sensitivity for '{strategy_name}' could not evaluate its own "
            f"default params {default_params} - the re-run raised before producing trades."
        )
    grid: list[ParameterGridPoint] = [default_point]
    for param_name, base_value in numeric_params.items():
        for fraction in PERTURBATION_FRACTIONS:
            candidate = dict(default_params)
            candidate[param_name] = base_value * fraction
            point = _evaluate_point(strategy_name, backtest_results.keys(), raw_data, candidate, cost_model)
            if point is not None:
                grid.append(point)

    finite_pfs = [g.profit_factor.value for g in grid if np.isfinite(g.profit_factor.value)]
    mean_pf = float(np.mean(finite_pfs)) if finite_pfs else 0.0
    coefficient_of_variation = (float(np.std(finite_pfs)) / mean_pf) if finite_pfs and mean_pf > 0 else 0.0

    best_point = max(grid, key=lambda g: g.profit_factor.value)

    best_alternate = None
    if (
        best_point.params != default_params
        and best_point.profit_factor.value > default_point.profit_factor.value * IMPROVEMENT_THRESHOLD
    ):
        profitable_share = sum(1 for g in grid if g.profit_factor.value >= 1.0) / len(grid)
        best_alternate = _validate_alternate(
            strategy_name, backtest_results, raw_data, config, best_point.params,
            neighbors_profitable=profitable_share >= NEIGHBOR_PROFITABLE_FRACTION,
            cost_model=cost_model,
        )

    return ParameterSensitivityEvidence(
        grid=grid,
        shipped_default_params=default_params,
        shipped_default_profit_factor=default_point.profit_factor,
        profit_factor_coefficient_of_variation=Measurement(coefficient_of_variation),
        best_alternate=best_alternate,
    )


def _evaluate_point(strategy_name, symbol_timeframe_keys, raw_data, params, cost_model=None) -> ParameterGridPoint | None:
    """Backtest one parameter combination, or None if the OAT sweep's blind
    +-20% perturbation produces a value the re-run can't actually backtest -
    e.g. orb's range_minutes rejected outright by create_strategy's discrete-
    value validation, or a shrunk lookback (e.g. sma_period, atr_lookback)
    leaving BacktestEngine.run() with fewer bars than the strategy's own
    warm-up floor. Not every numeric parameter is continuously tunable, and
    the sweep has no way to know that ahead of time. Excluding the point
    from the grid is correct; letting the exception abort the whole
    strategy's audit is not. (The caller separately guards the DEFAULT
    params point, which has no such excuse to fail.)"""
    try:
        trades = pooled_trades_after_rerun(
            strategy_name, symbol_timeframe_keys, raw_data, cost_model=cost_model, params=params
        )
    except ValueError:
        return None

    if trades.empty:
        return ParameterGridPoint(params=dict(params), profit_factor=Measurement(0.0), expectancy=Measurement(0.0))

    return ParameterGridPoint(
        params=dict(params),
        profit_factor=Measurement(profit_factor(trades)),
        expectancy=Measurement(float(trades["net_pnl"].mean())),
    )


def _validate_alternate(
    strategy_name, backtest_results, raw_data, config, alt_params, neighbors_profitable, cost_model=None
) -> AlternateConfigurationEvidence:
    # Local imports to avoid a module-level import cycle (these evaluator
    # modules don't otherwise depend on each other).
    from research.audit.evaluators.monte_carlo import run as monte_carlo_run
    from research.audit.evaluators.performance import run as performance_run
    from research.audit.evaluators.walk_forward import run as walk_forward_run

    alt_backtest_results = {
        (symbol, timeframe): run_strategy(
            strategy_name, symbol, timeframe, raw_data, cost_model=cost_model, params=alt_params
        )
        for symbol, timeframe in backtest_results.keys()
    }
    alt_config = {**config, "strategy_params_override": alt_params}

    performance = performance_run(strategy_name, alt_backtest_results, raw_data, alt_config)
    walk_forward = walk_forward_run(strategy_name, alt_backtest_results, raw_data, alt_config)
    monte_carlo_bundle = monte_carlo_run(strategy_name, alt_backtest_results, raw_data, alt_config)

    return AlternateConfigurationEvidence(
        params=alt_params,
        performance=performance,
        walk_forward=walk_forward,
        monte_carlo=monte_carlo_bundle["monte_carlo"],
        bootstrap=monte_carlo_bundle["bootstrap"],
        neighbors_profitable=neighbors_profitable,
    )
