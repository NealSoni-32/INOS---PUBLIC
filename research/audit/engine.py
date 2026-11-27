"""AuditEngine: Engine -> Evaluators -> Aggregator -> Rules -> Classifier,
for one strategy. Refuses to run against data Gate 0 hasn't verified."""
from __future__ import annotations

import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.audit._version import AUDIT_FRAMEWORK_VERSION, CLASSIFIER_VERSION
from research.audit.aggregator import combine_evidence
from research.audit.classifier import classify
from research.audit.evaluators._shared import cost_model_for, pool_trades, run_strategy
from research.audit.models import ClassificationResult, Policy, SampleSizeEvidence, StrategyEvidence
from research.audit.rules import evaluate_rules, evaluate_rules_for_alternate
from research.core.dataset import load_dataset
from research.core.registry import discover_checks
from research.gate0_consumer import require_gate0
from research.holdout import HoldoutNotRegisteredError, HoldoutRegistry
from research.trial_registry import TrialRegistry, TrialType, composite_dataset_version
from strategies.factory import DAILY_CONTEXT_KWARG

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: Strategies that use the delivery cost model (positional/ETF) instead of
#: the default intraday one — see strategies_post_selloff_reversion.py /
#: turn_of_month.py and README.md's Costs section.
DELIVERY_COST_STRATEGIES = frozenset({"post_selloff_reversion", "turn_of_month", "mean_reversion"})

#: Strategies that trade 5-minute intraday bars rather than daily ones.
INTRADAY_STRATEGIES = frozenset({"orb", "candle_momentum", "expiry_orb", "gap_fade", "nr7"})

#: Matches DAILY_HISTORY_DAYS now that research reads the validated ~5-year
#: Dhan warehouse (see load_dataset) instead of Yahoo's 60-day-capped 5m
#: history. Raising this was explicitly deferred as "a Research Epoch B
#: decision, not an infrastructure one" - see Brain/MASTER_INDEX.md and
#: docs/superpowers/reports/2026-07-28-historical-data-migration-implementation-report.md.
INTRADAY_HISTORY_DAYS = 1825

#: ~5 years — the daily-bar audit window, and the history fetched for a
#: dual-timeframe strategy's daily/VIX context.
DAILY_HISTORY_DAYS = 1825


def audit_window(strategy_name: str) -> tuple[str, int]:
    """The (timeframe, days) one strategy's audit should run over.

    Kept here alongside DELIVERY_COST_STRATEGIES so every per-strategy
    audit-setup decision lives in one file rather than being re-derived by
    each caller.

    Args:
        strategy_name: Registered strategy name.

    Returns:
        ("5m", INTRADAY_HISTORY_DAYS) for an intraday strategy, else
        ("1d", DAILY_HISTORY_DAYS).
    """
    if strategy_name in INTRADAY_STRATEGIES:
        return "5m", INTRADAY_HISTORY_DAYS
    return "1d", DAILY_HISTORY_DAYS


def audit_strategy(
    strategy_name: str,
    symbols: list[str],
    timeframe: str,
    days: int,
    policy: Policy,
    random_seed: int = 42,
    walk_forward_folds: int = 4,
    reports_base_dir: Any = None,
    trial_registry: TrialRegistry | None = None,
    run_id: str | None = None,
    holdout_registry: HoldoutRegistry | None = None,
    holdout_ids: dict[tuple[str, str], str] | None = None,
    holdout_mode: str = "training",
    campaign_id: str | None = None,
) -> tuple[StrategyEvidence, ClassificationResult]:
    """Run the full audit pipeline for one strategy.

    Args:
        strategy_name: Registered strategy name.
        symbols: Instruments to audit it on.
        timeframe: Primary timeframe.
        days: Calendar days of history to fetch for the primary timeframe.
        policy: The threshold policy to classify against.
        random_seed: Seeds Monte Carlo/bootstrap resampling.
        walk_forward_folds: Number of walk-forward folds.
        reports_base_dir: Passed through to require_gate0.
        trial_registry: Where to record this run as a trial. Defaults to a
            TrialRegistry against the shared database if not given - every
            audit run is recorded unless a caller deliberately opts out by
            passing one pointed at ``:memory:``.
        run_id: The run identifier this audit will be reported and
            evidence-DB-ingested under (e.g. "2026-08-03_1200"), if the
            caller already knows it. When given, the recorded trial's
            run_key is set to f"{strategy_name}__{run_id}", linking this
            trial to its eventual EvidenceDatabase row - the exact
            "run_key linkage" the Selection Bias Controls readiness
            assessment flagged as unbuilt. When None (the default), the
            trial is recorded with no run_key, exactly as before this
            parameter existed.
        holdout_registry: If given (together with holdout_ids), every
            fetched (symbol, timeframe) frame is restricted to
            holdout_registry.training_only() before backtesting - the
            campaign runner's seam for Frozen Holdout. None (the default)
            fetches the full dataset, exactly as before these parameters
            existed.
        holdout_ids: Maps (symbol, timeframe) -> a registered holdout_id.
            Only consulted when holdout_registry is given. A pair whose
            symbol is NOT in ``symbols`` and is missing from this map is
            fetched unrestricted (e.g. INDIAVIX daily context, which is a
            filter input rather than something the campaign trades). A pair
            whose symbol IS in ``symbols`` but is missing from this map
            raises HoldoutNotRegisteredError instead - see
            _restrict_to_training.
        holdout_mode: "training" (default) restricts every in-campaign fetch
            to holdout_registry.training_only() - unchanged default
            behavior. "holdout" restricts to
            holdout_registry.evaluate_against_holdout() instead, revealing
            the reserved window - only meaningful after that holdout has
            been explicitly unlocked (HoldoutLockedError propagates
            otherwise, not reimplemented here). Only consulted when
            holdout_registry is given. Also decides which trial type this run
            is ledgered under: TrialType.HOLDOUT_EVALUATION in "holdout" mode,
            TrialType.STRATEGY_EVALUATION in "training" mode - the two must
            stay distinguishable in the shared trial database, since
            research/selection_bias.py's selection-phase statistics read only
            the latter.
        campaign_id: The campaign this trial belongs to, stamped onto the
            recorded trial unchanged - metadata only, read later by
            research/selection_bias.py to scope a DSR calculation to one
            campaign's own trials instead of pooling every trial ever
            recorded for a strategy across this project's history. None
            (the default) records the trial with no campaign_id, exactly as
            before this parameter existed.

    Returns:
        The strategy's evidence and its classification.

    Raises:
        RuntimeError: If Gate 0 hasn't passed, if Gate 0 validated a
            narrower window than this audit reads, or any evaluator raises.
        HoldoutNotRegisteredError: If a holdout_registry is given but an
            in-campaign (symbol, timeframe) this strategy fetches has no
            registered holdout (a RuntimeError subclass).
        ValueError: If holdout_mode is neither "training" nor "holdout".
        HoldoutLockedError: If holdout_mode="holdout" and an in-campaign
            holdout hasn't been unlocked yet.
    """
    if holdout_mode not in ("training", "holdout"):
        raise ValueError(f"holdout_mode must be 'training' or 'holdout', got {holdout_mode!r}.")

    # Every timeframe this audit is about to read, with the window it reads.
    # Passing them is what stops the audit backtesting over days Gate 0 never
    # validated: Gate 0's own window is research/config.yaml's history_days,
    # which is independent of (and can be far narrower than) audit_window's.
    require_gate0(
        reports_base_dir=reports_base_dir,
        expected_history_days={
            dataset_timeframe: dataset_days
            for _, dataset_timeframe, dataset_days in required_datasets(
                strategy_name, symbols, timeframe, days
            )
        },
    )

    raw_data = _fetch_raw_data(strategy_name, symbols, timeframe, days)
    if holdout_registry is not None:
        if holdout_mode == "holdout":
            raw_data = _restrict_to_holdout(raw_data, symbols, holdout_registry, holdout_ids or {})
        else:
            raw_data = _restrict_to_training(raw_data, symbols, holdout_registry, holdout_ids or {})

    config = {
        "cost_model_type": "delivery" if strategy_name in DELIVERY_COST_STRATEGIES else "intraday",
        "random_seed": random_seed,
        "walk_forward_folds": walk_forward_folds,
    }

    # Every backtest in this run - here and inside every evaluator - selects
    # its cost model from config["cost_model_type"] via this one helper.
    cost_model = cost_model_for(config)
    backtest_results = {}
    for symbol in symbols:
        try:
            backtest_results[(symbol, timeframe)] = run_strategy(
                strategy_name, symbol, timeframe, raw_data, cost_model=cost_model
            )
        except Exception as exc:  # noqa: BLE001 - deliberately fail closed, see module docstring
            raise RuntimeError(f"Backtest failed for strategy '{strategy_name}' on {symbol}: {exc}") from exc

    checks = discover_checks(package_name="research.audit.evaluators")
    evaluator_results: dict[str, Any] = {}
    for check_id, check in sorted(checks.items()):
        try:
            evaluator_results[check_id] = check.fn(strategy_name, backtest_results, raw_data, config)
        except Exception as exc:  # noqa: BLE001 - deliberately fail closed, see module docstring
            raise RuntimeError(f"Evaluator {check_id} failed for strategy '{strategy_name}': {exc}") from exc

    sample_size = _sample_size_evidence(backtest_results)
    artifact = _build_artifact(strategy_name, config)
    evidence = combine_evidence(strategy_name, list(symbols), evaluator_results, sample_size, artifact)

    rule_outcomes = evaluate_rules(evidence, policy)

    alternate_rule_outcomes = None
    alternate_neighbors_profitable = False
    best_alternate = evidence.parameter_sensitivity.best_alternate
    if best_alternate is not None:
        alternate_rule_outcomes = evaluate_rules_for_alternate(best_alternate, policy)
        alternate_neighbors_profitable = best_alternate.neighbors_profitable

    classification = classify(
        strategy_name, rule_outcomes, policy, evidence.evidence_hash,
        AUDIT_FRAMEWORK_VERSION, CLASSIFIER_VERSION,
        alternate_rule_outcomes=alternate_rule_outcomes,
        alternate_neighbors_profitable=alternate_neighbors_profitable,
    )

    registry = trial_registry if trial_registry is not None else TrialRegistry()
    registry.record_trial(
        # A holdout-phase run is not a selection-phase trial and must never be
        # recorded as one: research/selection_bias.py pools every
        # STRATEGY_EVALUATION trial's Sharpe ratio into the selection-phase
        # achieved_sharpe_ratios a later campaign's DSR is computed from, so an
        # indistinguishable holdout trial would put an out-of-sample number
        # there - silently reported as a training-phase one. Trials are
        # insert-only, so this cannot be corrected afterwards.
        TrialType.HOLDOUT_EVALUATION if holdout_mode == "holdout" else TrialType.STRATEGY_EVALUATION,
        strategy_name=strategy_name,
        dataset_version=composite_dataset_version(raw_data),
        policy_version=policy.policy_version,
        code_commit=artifact.get("git_commit"),
        outcome=classification.verdict,
        notes=f"symbols={list(symbols)}, timeframe={timeframe}, days={days}",
        run_key=f"{strategy_name}__{run_id}" if run_id is not None else None,
        campaign_id=campaign_id,
    )

    return evidence, classification


def _restrict_to_training(
    raw_data: dict,
    symbols: list[str],
    holdout_registry: HoldoutRegistry,
    holdout_ids: dict[tuple[str, str], str],
) -> dict:
    """Restrict every in-campaign frame to its holdout's training window.

    Fails closed rather than passing an unrestricted frame through: a
    campaign symbol whose (symbol, timeframe) has no registered holdout
    would otherwise be trained on including the reserved evaluation window,
    and still recorded as a legitimate STRATEGY_EVALUATION trial whose
    Sharpe ratio feeds DSR. That is silent, and it is exactly what Frozen
    Holdout exists to prevent - so it must raise, not warn.

    Args:
        raw_data: ``{(symbol, timeframe): candles}`` as fetched.
        symbols: The campaign's own symbols. Anything outside this set is a
            context input (e.g. INDIAVIX as a volatility filter), not
            something the campaign selects on, and passes through
            unrestricted by design.
        holdout_registry: The registry holding every registered split.
        holdout_ids: Maps (symbol, timeframe) -> registered holdout_id.

    Returns:
        The same mapping, with every in-campaign frame replaced by its
        training-only rows.

    Raises:
        HoldoutNotRegisteredError: If an in-campaign key has no holdout_id.
    """
    campaign_symbols = set(symbols)
    restricted = {}
    for key, df in raw_data.items():
        if key in holdout_ids:
            restricted[key] = holdout_registry.training_only(df, holdout_ids[key])
        elif key[0] in campaign_symbols:
            raise HoldoutNotRegisteredError(
                f"No Frozen Holdout registered for {key} - refusing to audit it "
                "unrestricted inside a campaign. Register a holdout for every "
                "(symbol, timeframe) the audited strategies actually fetch (see "
                "required_datasets), not only the ones named on the command line."
            )
        else:
            restricted[key] = df
    return restricted


def _restrict_to_holdout(
    raw_data: dict,
    symbols: list[str],
    holdout_registry: HoldoutRegistry,
    holdout_ids: dict[tuple[str, str], str],
) -> dict:
    """Restrict every in-campaign frame to its holdout's reserved evaluation
    window. Mirrors _restrict_to_training exactly, except it reveals the
    holdout window instead of hiding it - safe to call only after every
    registered holdout has been explicitly unlocked.
    HoldoutRegistry.evaluate_against_holdout enforces that itself.

    Args:
        raw_data: ``{(symbol, timeframe): candles}`` as fetched.
        symbols: The campaign's own symbols - anything outside this set
            passes through unrestricted (context inputs like INDIAVIX).
        holdout_registry: The registry holding every registered split.
        holdout_ids: Maps (symbol, timeframe) -> registered holdout_id.

    Returns:
        The same mapping, with every in-campaign frame replaced by its
        holdout-window rows.

    Raises:
        HoldoutNotRegisteredError: If an in-campaign key has no holdout_id.
        HoldoutLockedError: If an in-campaign holdout hasn't been unlocked.
    """
    campaign_symbols = set(symbols)
    restricted = {}
    for key, df in raw_data.items():
        if key in holdout_ids:
            restricted[key] = holdout_registry.evaluate_against_holdout(df, holdout_ids[key])
        elif key[0] in campaign_symbols:
            raise HoldoutNotRegisteredError(
                f"No Frozen Holdout registered for {key} - refusing to evaluate it "
                "against a holdout window that was never reserved for it."
            )
        else:
            restricted[key] = df
    return restricted


def required_datasets(
    strategy_name: str, symbols: list[str], timeframe: str, days: int,
) -> list[tuple[str, str, int]]:
    """Every dataset one strategy's audit will fetch, known before fetching.

    The single source of truth for that set: _fetch_raw_data() loads exactly
    these, and a campaign runner uses the same list to work out which
    (symbol, timeframe) pairs it must register a Frozen Holdout for. Deriving
    it twice is how a campaign ends up auditing a timeframe it registered no
    holdout for.

    Args:
        strategy_name: Registered strategy name.
        symbols: Instruments the audit runs on.
        timeframe: The audit's primary timeframe (see audit_window).
        days: Calendar days of history for the primary timeframe.

    Returns:
        ``(symbol, timeframe, days)`` triples - the primary datasets first,
        then any daily context dataset the strategy needs (INDIAVIX for a
        VIX-filtered strategy, else the symbol's own daily bars).
    """
    required = [(symbol, timeframe, days) for symbol in symbols]
    if strategy_name in DAILY_CONTEXT_KWARG:
        kwarg_name = DAILY_CONTEXT_KWARG[strategy_name]
        seen = {(symbol, tf) for symbol, tf, _ in required}
        for symbol in symbols:
            context_symbol = "INDIAVIX" if kwarg_name == "vix_df" else symbol
            if (context_symbol, "1d") not in seen:
                required.append((context_symbol, "1d", DAILY_HISTORY_DAYS))
                seen.add((context_symbol, "1d"))
    return required


def _fetch_raw_data(strategy_name: str, symbols: list[str], timeframe: str, days: int) -> dict:
    return {
        (symbol, tf): load_dataset(symbol, tf, dataset_days)
        for symbol, tf, dataset_days in required_datasets(strategy_name, symbols, timeframe, days)
    }


def _sample_size_evidence(backtest_results: dict) -> SampleSizeEvidence:
    trades = pool_trades(backtest_results)
    starts = [r.start for r in backtest_results.values() if r.start is not None]
    ends = [r.end for r in backtest_results.values() if r.end is not None]
    return SampleSizeEvidence(
        trade_count=len(trades),
        date_range_start=str(min(starts).date()) if starts else "",
        date_range_end=str(max(ends).date()) if ends else "",
    )


def _build_artifact(strategy_name: str, config: dict) -> dict:
    return {
        "strategy_name": strategy_name,
        "execution_timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python_version": sys.version.split()[0],
        "config": config,
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001 - provenance is best-effort, never fatal
        return "unknown"
