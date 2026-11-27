"""Small helpers shared by evaluators that pool trades/dates across
multiple (symbol, timeframe) BacktestResults for one strategy. Not a
check/evaluator itself - pkgutil discovery imports it harmlessly (no
@register_check call, nothing gets registered).
"""
from __future__ import annotations

import pandas as pd

#: Profit factor is unbounded (Infinity) when a strategy has no losing
#: trades. Cap every PF the framework reports at this value so no evidence
#: value can serialize as `Infinity` — not valid RFC 8259 JSON, which a
#: strict consumer (browser JSON.parse, most non-Python languages) rejects —
#: and so one "no losers yet" window can't make an average meaningless.
PF_CAP = 10.0


def cost_model_classes(config: dict) -> tuple[type, type]:
    """The (CostConfig, CostModel) classes this audit run uses.

    Single source of truth for cost-model selection: `config["cost_model_type"]`
    is set by engine.py from DELIVERY_COST_STRATEGIES. Every evaluator that
    re-runs a backtest MUST select through here — a delivery strategy silently
    backtested under the intraday schedule produces a wrong verdict.

    Args:
        config: The audit run's config dict.

    Returns:
        (config class, model class) — delivery pair if
        `config["cost_model_type"] == "delivery"`, else the intraday pair.
    """
    from backtesting.cost_model import CostConfig, CostModel, DeliveryCostConfig, DeliveryCostModel

    if config.get("cost_model_type") == "delivery":
        return DeliveryCostConfig, DeliveryCostModel
    return CostConfig, CostModel


def cost_model_for(config: dict):
    """The default-schedule cost model instance this audit run uses.

    Args:
        config: The audit run's config dict (see cost_model_classes).

    Returns:
        A DeliveryCostModel or CostModel, at its documented default schedule.
    """
    _, model_class = cost_model_classes(config)
    return model_class()


def profit_factor(trades: pd.DataFrame, column: str = "net_pnl") -> float:
    """Gross profit / gross loss over a trades frame, capped at PF_CAP.

    Args:
        trades: Trades frame (pooled or a single window's slice).
        column: P&L column to use ("net_pnl" or "gross_pnl").

    Returns:
        The profit factor, or 0.0 for an empty frame / no winners — the same
        "no evidence" sentinel every evaluator uses for empty input.
    """
    if trades.empty:
        return 0.0
    pnl = trades[column]
    profit = float(pnl[pnl > 0].sum())
    loss = abs(float(pnl[pnl <= 0].sum()))
    if loss <= 0:
        return PF_CAP if profit > 0 else 0.0
    return min(profit / loss, PF_CAP)


def pool_trades(backtest_results: dict) -> pd.DataFrame:
    """Concatenate every symbol/timeframe's trades into one DataFrame.

    Args:
        backtest_results: (symbol, timeframe) -> BacktestResult.

    Returns:
        All trades pooled, empty DataFrame (no columns) if there are none.
    """
    frames = [r.trades_dataframe() for r in backtest_results.values()]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return pd.DataFrame()
    return pd.concat(non_empty, ignore_index=True)


def date_span_days(backtest_results: dict) -> float:
    """Calendar days spanned by the earliest start to the latest end across results.

    Args:
        backtest_results: (symbol, timeframe) -> BacktestResult.

    Returns:
        Days spanned, or 0.0 if no result has both a start and end.
    """
    starts = [r.start for r in backtest_results.values() if r.start is not None]
    ends = [r.end for r in backtest_results.values() if r.end is not None]
    if not starts or not ends:
        return 0.0
    return (max(ends) - min(starts)).total_seconds() / 86400.0


def max_drawdown_pct(backtest_results: dict) -> float:
    """Worst (largest magnitude) max_drawdown_pct across every result's own stats.

    Args:
        backtest_results: (symbol, timeframe) -> BacktestResult.

    Returns:
        The worst drawdown percentage, or 0.0 if no results.
    """
    values = [abs(r.stats.get("max_drawdown_pct", 0.0)) for r in backtest_results.values()]
    return max(values, default=0.0)


def run_strategy(
    strategy_name: str,
    symbol: str,
    timeframe: str,
    raw_data: dict,
    cost_model=None,
    params: dict | None = None,
    trade_from=None,
    end_date=None,
    capital: float = 100_000.0,
):
    """Build a fresh strategy instance and run one backtest window.

    Mirrors main.py::cmd_backtest_dual_timeframe's run_window helper: dual-
    timeframe strategies (expiry_orb, nr7, gap_fade) get their daily/VIX
    context threaded in via set_<kwarg>() before running, exactly as the
    existing CLI command already does.

    Args:
        strategy_name: Registered strategy name (strategies.factory).
        symbol: Instrument to trade.
        timeframe: Primary timeframe ("5m" or "1d").
        raw_data: (symbol, timeframe) -> OHLCV DataFrame. Must contain the
            (symbol, timeframe) key, and for dual-timeframe strategies, the
            daily/VIX context key too (see strategies.factory.DAILY_CONTEXT_KWARG).
        cost_model: Overrides the strategy's default cost model.
        params: Overrides the strategy's default tunable params.
        trade_from: Walk-forward out-of-sample boundary (BacktestEngine.run's trade_from).
        end_date: Truncate every input series (primary and context) to this date.
        capital: Starting capital.

    Returns:
        The BacktestResult.
    """
    from backtesting.backtest_engine import BacktestEngine
    from strategies.factory import DAILY_CONTEXT_KWARG, create_strategy

    primary_df = raw_data[(symbol, timeframe)]
    if end_date is not None:
        primary_df = primary_df[primary_df["timestamp"].dt.date <= end_date].reset_index(drop=True)

    strategy = create_strategy(strategy_name, symbol, params=params)

    if strategy_name in DAILY_CONTEXT_KWARG:
        kwarg_name = DAILY_CONTEXT_KWARG[strategy_name]
        context_symbol = "INDIAVIX" if kwarg_name == "vix_df" else symbol
        context_df = raw_data[(context_symbol, "1d")]
        if end_date is not None:
            context_df = context_df[context_df["timestamp"].dt.date <= end_date].reset_index(drop=True)
        getattr(strategy, f"set_{kwarg_name}")(context_df)

    engine = BacktestEngine(strategy, capital=capital, cost_model=cost_model)
    return engine.run(primary_df, symbol, timeframe, trade_from=trade_from)


def pooled_trades_after_rerun(
    strategy_name: str,
    symbol_timeframe_keys,
    raw_data: dict,
    cost_model=None,
    params: dict | None = None,
) -> "pd.DataFrame":
    """Re-run a strategy on every (symbol, timeframe) key and pool the
    resulting trades into one DataFrame.

    Shared by every evaluator that needs "PF/expectancy under a modified
    cost model or parameter set" (cost sensitivity, slippage sensitivity,
    parameter sensitivity) — three near-identical copies of this loop is
    exactly the kind of duplication that doesn't belong in three files.

    Args:
        strategy_name: Registered strategy name.
        symbol_timeframe_keys: Iterable of (symbol, timeframe) pairs to re-run.
        raw_data: (symbol, timeframe) -> OHLCV DataFrame (plus context entries).
        cost_model: Overrides the strategy's default cost model.
        params: Overrides the strategy's default tunable params.

    Returns:
        Pooled trades, empty DataFrame if none.
    """
    import pandas as pd

    frames = [
        run_strategy(strategy_name, symbol, timeframe, raw_data, cost_model=cost_model, params=params).trades_dataframe()
        for symbol, timeframe in symbol_timeframe_keys
    ]
    non_empty = [f for f in frames if not f.empty]
    return pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()
