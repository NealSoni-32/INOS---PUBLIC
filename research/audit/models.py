"""Core data types for the Phase 1 Strategy Audit framework.

Evidence -> Rule Evaluation -> Policy -> Verdict. Evaluators produce
evidence dataclasses only (Measurement/ConfidenceInterval/SignificanceTest
composed per category) — none of them may contain a verdict field. See
docs/superpowers/specs/2026-07-23-phase1-strategy-audit-design.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class Measurement:
    value: float
    unit: str = ""


@dataclass(frozen=True)
class ConfidenceInterval:
    lower: float
    upper: float
    confidence_level: float
    method: str


@dataclass(frozen=True)
class SignificanceTest:
    p_value: float
    method: str
    null_hypothesis: str
    n_simulations: int | None = None


@dataclass(frozen=True)
class PerformanceEvidence:
    expectancy_gross: Measurement
    expectancy_net: Measurement
    expectancy_r: Measurement
    profit_factor_gross: Measurement
    profit_factor_net: Measurement
    win_rate: Measurement
    max_drawdown_pct: Measurement
    sharpe: Measurement
    sortino: Measurement
    exposure_pct: Measurement
    calmar: Measurement
    trade_frequency_per_year: Measurement
    total_net_return_pct: Measurement
    trade_count: int


@dataclass(frozen=True)
class WalkForwardFold:
    fold_index: int
    in_sample_start: str
    in_sample_end: str
    out_of_sample_start: str
    out_of_sample_end: str
    in_sample_profit_factor: Measurement
    out_of_sample_profit_factor: Measurement
    in_sample_expectancy: Measurement
    out_of_sample_expectancy: Measurement
    out_of_sample_profitable: bool


@dataclass(frozen=True)
class WalkForwardEvidence:
    folds: list[WalkForwardFold]
    aggregate_oos_profit_factor: Measurement
    aggregate_oos_expectancy: Measurement
    oos_degradation_ratio: Measurement
    pct_folds_oos_profitable: Measurement


@dataclass(frozen=True)
class MonteCarloEvidence:
    metric_tested: str
    observed_value: Measurement
    null_distribution_mean: Measurement
    null_distribution_std: Measurement
    significance: SignificanceTest


@dataclass(frozen=True)
class BootstrapEvidence:
    metric: str
    point_estimate: Measurement
    confidence_interval: ConfidenceInterval
    n_resamples: int


@dataclass(frozen=True)
class ParameterGridPoint:
    params: dict[str, Any]
    profit_factor: Measurement
    expectancy: Measurement


@dataclass(frozen=True)
class AlternateConfigurationEvidence:
    params: dict[str, Any]
    performance: PerformanceEvidence
    walk_forward: WalkForwardEvidence
    monte_carlo: list[MonteCarloEvidence]
    bootstrap: list[BootstrapEvidence]
    neighbors_profitable: bool


@dataclass(frozen=True)
class ParameterSensitivityEvidence:
    grid: list[ParameterGridPoint]
    shipped_default_params: dict[str, Any]
    shipped_default_profit_factor: Measurement
    profit_factor_coefficient_of_variation: Measurement
    best_alternate: AlternateConfigurationEvidence | None


@dataclass(frozen=True)
class CostSensitivityEvidence:
    profit_factor_at_1x_cost: Measurement
    profit_factor_at_1_5x_cost: Measurement
    profit_factor_at_2x_cost: Measurement
    breakeven_cost_multiplier: Measurement


@dataclass(frozen=True)
class SlippageSensitivityEvidence:
    profit_factor_at_documented_bps: Measurement
    profit_factor_at_2x_bps: Measurement
    profit_factor_at_4x_bps: Measurement
    breakeven_slippage_bps: Measurement


@dataclass(frozen=True)
class RegimeBreakdownEvidence:
    per_regime: dict[str, dict[str, float]]
    max_regime_profit_concentration_pct: Measurement


@dataclass(frozen=True)
class RollingPerformanceEvidence:
    window_size_trades: int
    rolling_profit_factor_min: Measurement
    rolling_profit_factor_max: Measurement
    rolling_profit_factor_current: Measurement
    rolling_profit_factor_trend: str


@dataclass(frozen=True)
class SampleSizeEvidence:
    trade_count: int
    date_range_start: str
    date_range_end: str


@dataclass(frozen=True)
class StrategyEvidence:
    strategy_name: str
    symbols_tested: list[str]
    performance: PerformanceEvidence
    walk_forward: WalkForwardEvidence
    monte_carlo: list[MonteCarloEvidence]
    bootstrap: list[BootstrapEvidence]
    parameter_sensitivity: ParameterSensitivityEvidence
    cost_sensitivity: CostSensitivityEvidence
    slippage_sensitivity: SlippageSensitivityEvidence
    regime_breakdown: RegimeBreakdownEvidence
    rolling_performance: RollingPerformanceEvidence
    sample_size: SampleSizeEvidence
    artifact: dict[str, Any]
    evidence_hash: str


class RuleStatus(str, Enum):
    SATISFIED = "SATISFIED"
    BORDERLINE = "BORDERLINE"
    FAILED = "FAILED"


@dataclass(frozen=True)
class RuleOutcome:
    rule_name: str
    status: RuleStatus
    observed_value: float
    evidence_path: str
    rationale: str


@dataclass(frozen=True)
class RuleDefinition:
    evidence_path: str
    direction: str
    fail_boundary: float
    satisfied_boundary: float
    rationale: str
    source: str
    known_limitations: str


@dataclass(frozen=True)
class RuleStatusRequirement:
    rule: str
    status: RuleStatus


@dataclass(frozen=True)
class VerdictComposition:
    #: Which rules must all be SATISFIED for KEEP, and which AND-groups
    #: trigger REMOVE. REWRITE's alternate-rule scoping is NOT policy
    #: content: it's derived structurally from each rule's evidence_path
    #: root (rules.ALTERNATE_COMPATIBLE_ROOTS), reflecting
    #: AlternateConfigurationEvidence's fixed shape rather than a threshold.
    keep_all_of: list[str]
    remove_any_of: list[list[RuleStatusRequirement]]


@dataclass(frozen=True)
class Policy:
    policy_name: str
    policy_version: str
    policy_rationale: str
    rules: dict[str, RuleDefinition]
    verdict_composition: VerdictComposition


@dataclass(frozen=True)
class ClassificationResult:
    strategy_name: str
    verdict: str
    reasons: list[RuleOutcome]
    policy_name: str
    policy_version: str
    audit_framework_version: str
    classifier_version: str
    evidence_hash: str
    statement: str
