"""AUDIT_EVAL_MONTE_CARLO — sign-flip Monte Carlo significance test and
bootstrap confidence intervals, sharing one seeded resampling engine.
Consumes Gate 0's random_seed convention for reproducibility."""
from __future__ import annotations

import numpy as np

from research.audit.evaluators._shared import pool_trades
from research.audit.models import (
    BootstrapEvidence,
    ConfidenceInterval,
    Measurement,
    MonteCarloEvidence,
    SignificanceTest,
)
from research.core.registry import register_check

CHECK_ID = "AUDIT_EVAL_MONTE_CARLO"
N_SIMULATIONS = 1000
CONFIDENCE_LEVEL = 0.95
TRADING_DAYS_PER_YEAR = 252
MIN_TRADES_FOR_RESAMPLING = 2


@register_check(id=CHECK_ID, name="Monte Carlo & Bootstrap", category="statistical_significance")
def run(strategy_name, backtest_results, raw_data, config):
    trades = pool_trades(backtest_results)
    seed = int(config.get("random_seed", 42))
    rng = np.random.default_rng(seed)

    if trades.empty or len(trades) < MIN_TRADES_FOR_RESAMPLING:
        return {"monte_carlo": [_empty_monte_carlo()], "bootstrap": [_empty_bootstrap()]}

    net = trades["net_pnl"].to_numpy(dtype=float)
    return {
        "monte_carlo": [_monte_carlo_sharpe(net, rng)],
        "bootstrap": [_bootstrap_expectancy(net, rng)],
    }


def _sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    std = float(returns.std(ddof=1))
    if std <= 0:
        return 0.0
    return float(returns.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def _monte_carlo_sharpe(net: np.ndarray, rng: np.random.Generator) -> MonteCarloEvidence:
    observed = _sharpe(net)
    magnitudes = np.abs(net)
    null_values = np.empty(N_SIMULATIONS)
    for i in range(N_SIMULATIONS):
        signs = rng.choice([-1.0, 1.0], size=len(net))
        null_values[i] = _sharpe(magnitudes * signs)

    p_value = float((null_values >= observed).mean())
    return MonteCarloEvidence(
        metric_tested="sharpe_ratio",
        observed_value=Measurement(observed),
        null_distribution_mean=Measurement(float(null_values.mean())),
        null_distribution_std=Measurement(float(null_values.std(ddof=1))),
        significance=SignificanceTest(
            p_value=p_value,
            method="monte_carlo_sign_flip",
            null_hypothesis="Trade win/loss magnitudes are real, but direction is random (no directional edge).",
            n_simulations=N_SIMULATIONS,
        ),
    )


def _bootstrap_expectancy(net: np.ndarray, rng: np.random.Generator) -> BootstrapEvidence:
    point_estimate = float(net.mean())
    resample_means = np.empty(N_SIMULATIONS)
    for i in range(N_SIMULATIONS):
        resample = rng.choice(net, size=len(net), replace=True)
        resample_means[i] = resample.mean()

    lower = float(np.percentile(resample_means, (1 - CONFIDENCE_LEVEL) / 2 * 100))
    upper = float(np.percentile(resample_means, (1 + CONFIDENCE_LEVEL) / 2 * 100))

    return BootstrapEvidence(
        metric="expectancy_net",
        point_estimate=Measurement(point_estimate),
        confidence_interval=ConfidenceInterval(
            lower=lower, upper=upper, confidence_level=CONFIDENCE_LEVEL, method="bootstrap_percentile",
        ),
        n_resamples=N_SIMULATIONS,
    )


def _empty_monte_carlo() -> MonteCarloEvidence:
    zero = Measurement(0.0)
    return MonteCarloEvidence(
        metric_tested="sharpe_ratio", observed_value=zero, null_distribution_mean=zero, null_distribution_std=zero,
        significance=SignificanceTest(
            p_value=1.0, method="monte_carlo_sign_flip",
            null_hypothesis="insufficient trades to resample", n_simulations=0,
        ),
    )


def _empty_bootstrap() -> BootstrapEvidence:
    zero = Measurement(0.0)
    return BootstrapEvidence(
        metric="expectancy_net", point_estimate=zero,
        confidence_interval=ConfidenceInterval(lower=0.0, upper=0.0, confidence_level=CONFIDENCE_LEVEL,
                                                 method="bootstrap_percentile"),
        n_resamples=0,
    )
