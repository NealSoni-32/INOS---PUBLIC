"""Selection Bias Controls: infrastructure to count trials and assemble
Deflated Sharpe Ratio (DSR) inputs, per the independent quant review's
adopted findings.

Deliberately does NOT calculate DSR or any other performance adjustment -
that's Epoch B's job, once it has real results to adjust. This module only
prepares the inputs: total trial counts (so a future adjustment knows how
many tries a result survived) and each strategy's achieved Sharpe ratios
across every trial that has a linked Evidence Database run.

No new storage - pure read/aggregation over TrialRegistry and
EvidenceDatabase, both already built (research/trial_registry.py,
research/evidence_db.py). Avoids duplicate infrastructure by construction:
there is nothing here to duplicate.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from research.audit.aggregator import compute_evidence_hash
from research.audit.models import StrategyEvidence
from research.audit.serialization import evidence_from_dict
from research.evidence_db import EvidenceDatabase
from research.trial_registry import TrialRegistry, TrialType

#: Documents Winner's Curse as an expected phenomenon, per the adopted
#: Fable 5 review findings - the best-performing strategy among many tried
#: is expected to look better in-sample than it performs out-of-sample,
#: purely from selection, even with zero data mining. A strategy's Sharpe
#: ratio from fetch_dsr_inputs() should be read with this in mind: the
#: strategy with the highest achieved Sharpe in a batch of N trials is
#: *expected* to regress toward the mean out-of-sample, and that regression
#: alone is not evidence the strategy is broken - it's the statistically
#: expected cost of having searched N candidates instead of testing one.
#: The more trials a strategy "won" against, the more this regression
#: should be expected, which is exactly why DSR conditions its significance
#: threshold on the trial count rather than treating every Sharpe ratio as
#: if it were the only one ever computed.
WINNERS_CURSE_NOTE = (
    "Winner's Curse: the best-performing strategy among many tried is expected "
    "to look better in-sample than it performs out-of-sample, purely from "
    "selection, even with zero data mining. The more trials a strategy 'won' "
    "against (see SelectionBiasSummary.total_trials), the more this regression "
    "should be expected - it is not, by itself, evidence the strategy is broken. "
    "Deflated Sharpe Ratio exists to correct for exactly this: it conditions a "
    "strategy's significance on how many trials it was selected from, not just "
    "its raw Sharpe ratio in isolation."
)


@dataclass(frozen=True)
class SelectionBiasSummary:
    """Trial counts, the raw input any future selection-bias correction needs."""

    total_trials: int
    trials_by_type: dict[str, int]
    total_strategies_evaluated: int
    total_parameter_searches: int
    total_campaign_count: int


@dataclass(frozen=True)
class DSRInputs:
    """Metadata prepared for a future Deflated Sharpe Ratio calculation -
    not the calculation itself."""

    strategy_name: str
    n_trials: int
    achieved_sharpe_ratios: list[float]
    best_sharpe_ratio: float | None
    #: Which run_key actually produced best_sharpe_ratio - a caller deflating
    #: this Sharpe ratio needs the sample size (trade count) from THIS run
    #: specifically, not just any run for the strategy (e.g. its most
    #: recent one), which would silently pair the wrong n_observations with
    #: the Sharpe ratio being deflated. Defaulted so existing callers that
    #: construct DSRInputs(...) positionally/without this field still work.
    best_sharpe_run_key: str | None = None


def _selection_phase_only(trials: pd.DataFrame) -> pd.DataFrame:
    """Drop holdout-phase trials from a trial frame.

    Every statistic in this module describes the *selection* phase - how many
    candidates a winner was chosen from, and what Sharpe ratios those
    candidates achieved on training data. A TrialType.HOLDOUT_EVALUATION row
    is the out-of-sample result of that choice, not one of the choices: pooling
    it in would both double-count the strategy as a fresh hypothesis and let a
    holdout Sharpe ratio be reported as a selection-phase number.

    Args:
        trials: Any frame returned by ``TrialRegistry.fetch_trials()``.

    Returns:
        The same frame without its HOLDOUT_EVALUATION rows.
    """
    return trials[trials["trial_type"] != TrialType.HOLDOUT_EVALUATION.value]


def fetch_selection_bias_summary(
    trial_registry: TrialRegistry, campaign_id: str | None = None,
) -> SelectionBiasSummary:
    """Count selection-phase trials by type and by distinct strategy/campaign.

    Holdout-phase trials (TrialType.HOLDOUT_EVALUATION) are excluded from
    every count here - see _selection_phase_only.

    Args:
        trial_registry: The registry to summarize.
        campaign_id: Restrict to one campaign's own trials - the population
            a DSR calculation for that campaign should draw from, not every
            trial ever recorded for the strategies involved. None (the
            default) pools every campaign's history, exactly as before this
            parameter existed - the same behavior SelectionResult.campaign_id
            being None (old fixtures/callers) already falls back to.

    Returns:
        Aggregate counts - the "track total hypotheses tested / strategies
        evaluated / parameter searches / campaign count" requirement.
    """
    all_trials = _selection_phase_only(trial_registry.fetch_trials(campaign_id=campaign_id))
    if all_trials.empty:
        return SelectionBiasSummary(
            total_trials=0, trials_by_type={}, total_strategies_evaluated=0,
            total_parameter_searches=0, total_campaign_count=0,
        )

    # Derived from the same already-scoped `all_trials` frame, not a second,
    # differently-scoped fetch_trial_counts() query - that call is global
    # (no campaign_id filter exists on it) and would silently re-pool every
    # campaign's history right back in.
    trials_by_type = all_trials["trial_type"].value_counts().to_dict()

    strategy_evals = all_trials[all_trials["trial_type"] == TrialType.STRATEGY_EVALUATION.value]
    parameter_sweeps = all_trials[all_trials["trial_type"] == TrialType.PARAMETER_SWEEP.value]

    return SelectionBiasSummary(
        total_trials=len(all_trials),
        trials_by_type=trials_by_type,
        total_strategies_evaluated=strategy_evals["strategy_name"].nunique(),
        total_parameter_searches=len(parameter_sweeps),
        total_campaign_count=all_trials["campaign_id"].dropna().nunique(),
    )


def fetch_dsr_inputs(
    strategy_name: str,
    trial_registry: TrialRegistry,
    evidence_db: EvidenceDatabase,
    campaign_id: str | None = None,
) -> DSRInputs:
    """Assemble one strategy's selection-phase trial count and achieved
    Sharpe ratios.

    Holdout-phase trials are excluded (see _selection_phase_only): DSR's
    variance term is the spread of Sharpe ratios across the *candidates a
    winner was selected from*, all of which are training-phase numbers. Letting
    a holdout run's Sharpe ratio in would mix an out-of-sample result into a
    selection-phase statistic - and it could even become best_sharpe_ratio,
    which is then reported as the selection-phase headline.

    Args:
        strategy_name: Strategy to summarize.
        trial_registry: Source of trial records.
        evidence_db: Source of each linked run's performance metrics.
        campaign_id: Restrict to one campaign's own trials for this strategy
            - the population the *current* campaign's DSR should be
            conditioned on, not every prior attempt across this project's
            history (interrupted re-runs included). None (the default)
            pools every campaign's history, exactly as before this
            parameter existed.

    Returns:
        n_trials counts every selection-phase trial for this strategy,
        regardless of whether it has a linked run; achieved_sharpe_ratios only
        includes selection-phase trials whose run_key resolves to a real
        'sharpe' metric.
    """
    trials = _selection_phase_only(
        trial_registry.fetch_trials(strategy_name=strategy_name, campaign_id=campaign_id)
    )
    n_trials = len(trials)

    sharpe_by_run: list[tuple[str, float]] = []
    for run_key in trials["run_key"].dropna().unique():
        metrics = evidence_db.fetch_metrics(run_key=run_key, metric_name="sharpe")
        for value in metrics["value"].tolist():
            sharpe_by_run.append((run_key, value))

    best_run_key, best_sharpe = max(sharpe_by_run, key=lambda pair: pair[1]) if sharpe_by_run else (None, None)

    return DSRInputs(
        strategy_name=strategy_name,
        n_trials=n_trials,
        achieved_sharpe_ratios=[value for _, value in sharpe_by_run],
        best_sharpe_ratio=best_sharpe,
        best_sharpe_run_key=best_run_key,
    )


def canonical_evidence_hash(evidence: StrategyEvidence) -> str:
    """compute_evidence_hash() with the one field expected to differ between
    any two separate runs - artifact['execution_timestamp'], real wall-clock
    provenance - normalized away first.

    Two backtests that are otherwise byte-identical (same code, same data,
    same params, just run at a different moment - an infrastructure retry,
    not a new hypothesis) hash equal under this function even though their
    real, stored evidence_hash values differ. Reuses compute_evidence_hash()
    itself (the project's one canonicalization, also used by main.py's
    `reclassify` to detect tampering) rather than reimplementing hashing;
    only the timestamp normalization step is new here - the same ad hoc
    technique the Epoch C performance-optimization passes already used to
    prove cached and uncached runs produce exact-equivalent output, now a
    first-class, reusable, tested function instead of one-off script code.

    Args:
        evidence: The evidence to hash.

    Returns:
        The hex digest of the timestamp-normalized content.
    """
    normalized_artifact = dict(evidence.artifact)
    normalized_artifact["execution_timestamp"] = ""
    return compute_evidence_hash(dataclasses.replace(evidence, artifact=normalized_artifact))


def _read_evidence(source_path: str) -> StrategyEvidence | None:
    """Best-effort read of one run's evidence.json from its recorded
    source_path. Returns None (never raises) if the file no longer exists -
    a stale source_path must never crash a program-level DSR query; the
    caller falls back to treating that run as its own, undeduplicated
    trial rather than silently dropping it.
    """
    path = Path(source_path)
    if not path.exists():
        return None
    return evidence_from_dict(json.loads(path.read_text(encoding="utf-8")))


def fetch_program_dsr_inputs(
    strategy_name: str, trial_registry: TrialRegistry, evidence_db: EvidenceDatabase,
) -> DSRInputs:
    """Program-level analogue of fetch_dsr_inputs(): pools this strategy's
    selection-phase trials across every campaign ever recorded - no
    campaign_id restriction, by design, since the whole point is that a new
    campaign must never reset the population (see Decision - Epoch C DSR
    Trial-Scoping Review.md).

    Deduplicates trials whose linked evidence is canonically identical
    (canonical_evidence_hash()) - an infrastructure retry of the exact same
    backtest counts once, not once per attempt. A trial with no run_key (a
    failed or refused audit) can't be deduplicated against anything and has
    no Sharpe ratio to contribute; it still counts as its own distinct
    trial toward n_trials, per explicit CEO policy: a failed attempt is
    still evidence a hypothesis was tried. A trial WITH a run_key whose
    evidence.json can no longer be read from disk is treated the same way -
    counted, never dropped, never deduplicated without real content to
    compare.

    Args:
        strategy_name: Strategy to summarize. Callers are responsible for
            excluding NOT_AUDITABLE strategies before calling this - it has
            no opinion on which strategies should be pooled, only how to
            pool one.
        trial_registry: Source of trial records.
        evidence_db: Source of each linked run's evidence and metrics.

    Returns:
        n_trials counts one per distinct canonical-evidence group among
        run-linked trials whose evidence carries a real Sharpe ratio, plus
        one per trial that has no run_key, no matching run row, or no
        'sharpe' metric - every trial counts toward n_trials, resolvable or
        not; only a resolvable one with a real Sharpe ever contributes to
        achieved_sharpe_ratios.
    """
    trials = _selection_phase_only(trial_registry.fetch_trials(strategy_name=strategy_name))
    runs = evidence_db.fetch_runs(strategy=strategy_name)
    runs_by_key = {row["run_key"]: row for _, row in runs.iterrows()}

    # group key -> (run_key, sharpe or None). None means "counts toward
    # n_trials, contributes no Sharpe" - a trial whose run was never
    # actually written (e.g. record_run() refused it) or carries no
    # 'sharpe' metric at all. Every trial gets a group and is counted
    # exactly once: real content is deduplicated by canonical evidence,
    # anything without real content to compare is keyed by its own
    # run_key so it can never collide with, or be silently merged into,
    # a different dangling trial.
    groups: dict[str, tuple[str, float | None]] = {}

    for run_key in trials["run_key"].dropna().unique():
        run_row = runs_by_key.get(run_key)
        if run_row is None:
            groups[f"__no_run__{run_key}"] = (run_key, None)
            continue
        metrics = evidence_db.fetch_metrics(run_key=run_key, metric_name="sharpe")
        if metrics.empty:
            groups[f"__no_sharpe__{run_key}"] = (run_key, None)
            continue
        sharpe = float(metrics.iloc[0]["value"])
        evidence = _read_evidence(run_row["source_path"])
        group_key = canonical_evidence_hash(evidence) if evidence is not None else f"__unhashed__{run_key}"
        groups.setdefault(group_key, (run_key, sharpe))

    unlinked_trials = int(trials["run_key"].isna().sum())
    n_trials = len(groups) + unlinked_trials
    scored = [(run_key, sharpe) for run_key, sharpe in groups.values() if sharpe is not None]
    achieved = [sharpe for _, sharpe in scored]
    best_run_key, best_sharpe = max(scored, key=lambda pair: pair[1]) if scored else (None, None)

    return DSRInputs(
        strategy_name=strategy_name,
        n_trials=n_trials,
        achieved_sharpe_ratios=achieved,
        best_sharpe_ratio=best_sharpe,
        best_sharpe_run_key=best_run_key,
    )
