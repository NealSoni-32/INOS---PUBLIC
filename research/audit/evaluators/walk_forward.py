"""AUDIT_EVAL_WALK_FORWARD — automated N-fold anchored walk-forward,
formalizing the existing manual --start-date/--end-date workflow into a
repeatable procedure."""
from __future__ import annotations

import dataclasses

import pandas as pd

from research.audit.evaluators._shared import PF_CAP, cost_model_for, run_strategy
from research.audit.models import Measurement, WalkForwardEvidence, WalkForwardFold
from research.core.registry import register_check

CHECK_ID = "AUDIT_EVAL_WALK_FORWARD"
DEFAULT_N_FOLDS = 4


@register_check(id=CHECK_ID, name="Walk-Forward Validation", category="validation")
def run(strategy_name, backtest_results, raw_data, config) -> WalkForwardEvidence:
    n_folds = config.get("walk_forward_folds", DEFAULT_N_FOLDS)
    # Set by parameter_sensitivity.py when re-validating an alternate
    # configuration's walk-forward robustness — None uses the strategy's
    # shipped defaults, matching every other caller.
    params_override = config.get("strategy_params_override")
    # Delivery strategies must fold under the delivery cost schedule; letting
    # BacktestEngine fall back to its intraday default would silently feed
    # wrong OOS numbers into net_profit_factor_oos and friends.
    cost_model = cost_model_for(config)

    folds: list[WalkForwardFold] = []
    for symbol, timeframe in backtest_results.keys():
        folds.extend(
            _folds_for_symbol(strategy_name, symbol, timeframe, raw_data, n_folds, params_override, cost_model)
        )

    if not folds:
        return _empty()

    folds = [dataclasses.replace(fold, fold_index=i) for i, fold in enumerate(folds)]

    oos_pfs = [f.out_of_sample_profit_factor.value for f in folds]
    oos_expectancies = [f.out_of_sample_expectancy.value for f in folds]
    is_pfs = [f.in_sample_profit_factor.value for f in folds]
    profitable_count = sum(1 for f in folds if f.out_of_sample_profitable)

    aggregate_oos_pf = sum(oos_pfs) / len(oos_pfs)
    aggregate_oos_expectancy = sum(oos_expectancies) / len(oos_expectancies)
    avg_is_pf = sum(is_pfs) / len(is_pfs)
    degradation = (aggregate_oos_pf / avg_is_pf) if avg_is_pf > 0 else 0.0

    return WalkForwardEvidence(
        folds=folds,
        aggregate_oos_profit_factor=Measurement(aggregate_oos_pf),
        aggregate_oos_expectancy=Measurement(aggregate_oos_expectancy),
        oos_degradation_ratio=Measurement(degradation),
        pct_folds_oos_profitable=Measurement(profitable_count / len(folds)),
    )


def _folds_for_symbol(
    strategy_name, symbol, timeframe, raw_data, n_folds, params_override=None, cost_model=None
) -> list[WalkForwardFold]:
    df = raw_data[(symbol, timeframe)]
    dates = sorted(df["timestamp"].dt.date.unique())
    if len(dates) < (n_folds + 1) * 2:
        return []  # too few distinct trading days to split meaningfully

    segment_size = len(dates) // (n_folds + 1)
    segments = [dates[i * segment_size : (i + 1) * segment_size] for i in range(n_folds)]
    segments.append(dates[n_folds * segment_size :])  # last segment absorbs the remainder

    folds = []
    for i in range(n_folds):
        is_end_date = segments[i][-1]
        oos_dates = segments[i + 1]
        if not oos_dates:
            continue
        oos_start_date, oos_end_date = oos_dates[0], oos_dates[-1]

        try:
            is_result = run_strategy(strategy_name, symbol, timeframe, raw_data, cost_model=cost_model,
                                       params=params_override, end_date=is_end_date)
            oos_result = run_strategy(
                strategy_name, symbol, timeframe, raw_data, cost_model=cost_model, params=params_override,
                trade_from=pd.Timestamp(oos_start_date), end_date=oos_end_date,
            )
        except ValueError:
            continue  # not enough bars to warm up on this fold - skip, don't crash

        is_pf = min(is_result.stats.get("profit_factor_net", 0.0), PF_CAP)
        oos_pf = min(oos_result.stats.get("profit_factor_net", 0.0), PF_CAP)
        folds.append(WalkForwardFold(
            fold_index=i,
            in_sample_start=str(segments[0][0]), in_sample_end=str(is_end_date),
            out_of_sample_start=str(oos_start_date), out_of_sample_end=str(oos_end_date),
            in_sample_profit_factor=Measurement(is_pf),
            out_of_sample_profit_factor=Measurement(oos_pf),
            in_sample_expectancy=Measurement(is_result.stats.get("expectancy", 0.0)),
            out_of_sample_expectancy=Measurement(oos_result.stats.get("expectancy", 0.0)),
            out_of_sample_profitable=oos_pf >= 1.0,
        ))
    return folds


def _empty() -> WalkForwardEvidence:
    zero = Measurement(0.0)
    return WalkForwardEvidence(
        folds=[], aggregate_oos_profit_factor=zero, aggregate_oos_expectancy=zero,
        oos_degradation_ratio=zero, pct_folds_oos_profitable=zero,
    )
