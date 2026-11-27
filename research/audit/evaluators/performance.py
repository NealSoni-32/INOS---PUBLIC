"""AUDIT_EVAL_PERFORMANCE — expectancy, PF, win rate, drawdown, Sharpe,
Sortino, exposure, Calmar, trade frequency, pooled across every symbol/
timeframe the strategy was tested on. Sortino/exposure/Calmar are computed
here (not added to backtest_engine.py) since they're audit-specific, not
needed by paper/live trading.
"""
from __future__ import annotations

import numpy as np

from research.audit.evaluators._shared import date_span_days, max_drawdown_pct, pool_trades, profit_factor
from research.audit.models import Measurement, PerformanceEvidence
from research.core.registry import register_check

CHECK_ID = "AUDIT_EVAL_PERFORMANCE"
TRADING_DAYS_PER_YEAR = 252


@register_check(id=CHECK_ID, name="Performance Metrics", category="performance")
def run(strategy_name, backtest_results, raw_data, config) -> PerformanceEvidence:
    trades = pool_trades(backtest_results)
    if trades.empty:
        return _empty()

    net = trades["net_pnl"]
    gross = trades["gross_pnl"]

    profit_factor_net = profit_factor(trades, "net_pnl")
    profit_factor_gross = profit_factor(trades, "gross_pnl")

    sharpe = _annualized_ratio(net, float(net.std(ddof=1)) if len(net) > 1 else 0.0)
    downside = net[net < 0]
    downside_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sortino = _annualized_ratio(net, downside_std)

    max_dd_pct = max_drawdown_pct(backtest_results)
    starting_capital = sum(r.starting_capital for r in backtest_results.values())
    total_net_return_pct = float(net.sum() / starting_capital * 100) if starting_capital else 0.0

    span_days = date_span_days(backtest_results)
    # Calmar = annualized return / max drawdown (spec: docs/superpowers/specs/
    # 2026-07-23-phase1-strategy-audit-design.md:158). Annualize the cumulative
    # return linearly (matches this codebase's existing style; not CAGR) before
    # dividing by drawdown, so backtests of different lengths are comparable.
    annualized_return_pct = (total_net_return_pct * 365.0 / span_days) if span_days > 0 else total_net_return_pct
    calmar = (annualized_return_pct / max_dd_pct) if max_dd_pct > 0 else 0.0

    trade_frequency_per_year = (len(trades) / span_days * 365) if span_days > 0 else 0.0
    span_minutes = span_days * 24 * 60
    total_hold_minutes = float(trades["hold_time_minutes"].sum())
    exposure_pct = (total_hold_minutes / span_minutes * 100) if span_minutes > 0 else 0.0

    return PerformanceEvidence(
        expectancy_gross=Measurement(float(gross.mean())),
        expectancy_net=Measurement(float(net.mean())),
        expectancy_r=Measurement(float(trades["r_multiple"].mean())),
        profit_factor_gross=Measurement(profit_factor_gross),
        profit_factor_net=Measurement(profit_factor_net),
        win_rate=Measurement(float((net > 0).mean() * 100)),
        max_drawdown_pct=Measurement(max_dd_pct),
        sharpe=Measurement(sharpe),
        sortino=Measurement(sortino),
        exposure_pct=Measurement(exposure_pct),
        calmar=Measurement(calmar),
        trade_frequency_per_year=Measurement(trade_frequency_per_year),
        total_net_return_pct=Measurement(total_net_return_pct),
        trade_count=len(trades),
    )


def _annualized_ratio(returns, denom_std: float) -> float:
    if denom_std <= 0 or len(returns) < 2:
        return 0.0
    return float(returns.mean() / denom_std * np.sqrt(TRADING_DAYS_PER_YEAR))


def _empty() -> PerformanceEvidence:
    zero = Measurement(0.0)
    return PerformanceEvidence(
        expectancy_gross=zero, expectancy_net=zero, expectancy_r=zero,
        profit_factor_gross=zero, profit_factor_net=zero, win_rate=zero,
        max_drawdown_pct=zero, sharpe=zero, sortino=zero, exposure_pct=zero,
        calmar=zero, trade_frequency_per_year=zero, total_net_return_pct=zero,
        trade_count=0,
    )
