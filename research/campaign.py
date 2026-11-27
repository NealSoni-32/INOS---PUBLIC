"""Research Epoch B campaign runner: wires Frozen Holdout, the Trial
Registry, and Selection Bias Controls into one campaign, per
docs/superpowers/reports/2026-08-01-epoch-b-protocol-specification.md's
7-step sequence.

run_selection() - steps 1-3: register a holdout per (symbol, timeframe),
audit every strategy against training-only data, record a trial for every
strategy including the ones that can't be audited at all. Writes each
audit's report and ingests it into the Evidence Database itself (mirroring
main.py::cmd_research_audit's own fix for the run_key linkage gap) -
without this, a later DSR computation would find no achieved Sharpe ratios
for any strategy this campaign evaluates. Safe to re-run; never reads a
holdout window.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

import research.evidence_db as evidence_db_module
import research.holdout as holdout_module
import research.trial_registry as trial_registry_module
from data.dhan_fetcher import ResearchDataUnavailableError
from research.audit.engine import (
    DAILY_HISTORY_DAYS,
    INTRADAY_HISTORY_DAYS,
    audit_strategy,
    audit_window,
    required_datasets,
)
from research.audit.models import ClassificationResult, Policy
from research.audit.policy import load_policy
from research.audit.reporter import DEFAULT_REPORTS_BASE_DIR, write_report
from research.core.dataset import dataset_version, load_dataset
from research.dsr import deflated_sharpe_ratio
from research.evidence_db import EvidenceDatabase, campaign_id_for_run_id
from research.gate0_consumer import require_gate0
from research.governance.protocol import (
    DeploymentProtocol,
    latest_deployment_protocol_path,
    load_deployment_protocol,
)
from research.holdout import (
    HoldoutLockedError,
    HoldoutNotRegisteredError,
    HoldoutOverlapExceededError,
    HoldoutOverlapPolicyUndefinedError,
    HoldoutRegistry,
)
from research.audit.evaluators._shared import run_strategy
from research.distinctness import (
    DISTINCTNESS_REJECTED,
    DistinctnessResult,
    OverlapDiagnostic,
    ReturnCorrelationDiagnostic,
    screen_distinctness,
)
from research.distinctness_policy import DistinctnessPolicy
from research.holdout_policy import HoldoutPolicy, latest_holdout_policy_path, load_holdout_policy
from research.hypothesis_card import load_hypothesis_card
from research.power_screen import PowerScreenResult, screen_candidate
from research.power_screen_policy import PowerScreenPolicy
from research.lookahead_signoff import DEFAULT_LOOKAHEAD_SIGNOFF_DIR
from research.power_signoff import DEFAULT_POWER_SIGNOFF_DIR, load_power_signoff
from research.selection_bias import (
    WINNERS_CURSE_NOTE,
    SelectionBiasSummary,
    fetch_dsr_inputs,
    fetch_program_dsr_inputs,
    fetch_selection_bias_summary,
)
from research.trial_registry import TrialRegistry, TrialType
from strategies.factory import available_strategies

logger = logging.getLogger(__name__)

#: Why each NOT_AUDITABLE strategy is excluded, recorded verbatim on its
#: ABANDONED_IDEA trial - keeps the audit trail strategy-specific instead of
#: pooling unrelated reasons under one shared note. This dict, not a
#: separately-listed frozenset, is NOT_AUDITABLE's actual source of truth
#: (below) - a strategy can only be excluded if it has a recorded reason, so
#: the two can never drift apart (e.g. a future addition forgetting its
#: reason and silently falling back to a generic trial note).
#:
#: pairs_trading needs two symbols backtested jointly; audit_strategy's
#: single-symbol loop can't run it - confirmed by the first real campaign,
#: see docs/superpowers/reports/2026-07-26-first-research-campaign-report.md's
#: "pairs remains unauditable" finding. gap_fade needs INDIAVIX 1d as a
#: daily context filter, which is outside the approved Epoch B research
#: universe (research/config.yaml's symbols: NIFTY, BANKNIFTY, NIFTYBEES
#: only) - confirmed by the 2026-08-16..17 select run's own FAILED_CAMPAIGN
#: trial (ResearchDataUnavailableError on INDIAVIX_1d_yahoo.parquet).
#: gap_fade is separately, permanently dispositioned REMOVE in
#: Brain/03 Strategies/Strategies.md; excluding it here is a scope-alignment
#: correction to a pre-existing strategy/data-scope mismatch, not a new
#: selection decision made in response to that run's result. Every
#: NOT_AUDITABLE strategy is recorded as an explicit ABANDONED_IDEA trial
#: on every selection run, never silently dropped.
_NOT_AUDITABLE_REASONS: dict[str, str] = {
    "pairs": (
        "Needs a joint multi-symbol backtest audit_strategy() can't run - see "
        "docs/superpowers/reports/2026-07-26-first-research-campaign-report.md."
    ),
    "gap_fade": (
        "Needs INDIAVIX 1d as a daily context filter, outside the approved Epoch B "
        "research universe (research/config.yaml: NIFTY, BANKNIFTY, NIFTYBEES only). "
        "Already permanently dispositioned REMOVE in Brain/03 Strategies/Strategies.md - "
        "excluded here as a scope-alignment correction, not a new strategy-selection "
        "decision. See docs/superpowers/reports/2026-08-08-epoch-b-final-readiness-report.md's "
        "2026-08-17 update."
    ),
    "mean_reversion": (
        "REJECTED by CEO disposition 2026-09-01 (Brain/06 Decisions/Decision - Mean "
        "Reversion Rejection.md), BEFORE any holdout. Training-window expectancy is "
        "negative under BOTH tested execution conventions (shipped market-on-close "
        "exit -0.1205R; symmetric next-bar-open exit -0.0615R), so the Epoch C "
        "holdout is not justified as a rescue test - the holdout is reserved for "
        "candidates with sufficient positive training evidence. The strategy code, "
        "hypothesis card, provenance record, and the distinctness / exit-asymmetry "
        "diagnostics are all preserved; this is a governance exclusion, not a code "
        "deletion. Not a retune request. mean_rev is an alias of the same class."
    ),
}

NOT_AUDITABLE: frozenset[str] = frozenset(_NOT_AUDITABLE_REASONS)


def _history_days(timeframe: str) -> int:
    """Days of history a holdout for this timeframe must be registered over.

    Must match what the audits themselves will read (audit_window()'s days),
    or the holdout would be split over a different span than the data every
    strategy is trained on.

    Args:
        timeframe: e.g. "5m" or "1d".

    Returns:
        INTRADAY_HISTORY_DAYS for "5m", else DAILY_HISTORY_DAYS.
    """
    return INTRADAY_HISTORY_DAYS if timeframe == "5m" else DAILY_HISTORY_DAYS


@dataclass
class SelectionResult:
    """What one run_selection() call produced.

    ``skipped`` and ``failed`` are deliberately separate: "this strategy was
    never auditable" and "this strategy's audit blew up" are opposite
    signals, and pooling them is how a real failure reaches an operator
    looking like an expected inapplicability.
    """

    holdout_ids: dict[tuple[str, str], str]
    classifications: list[ClassificationResult]
    #: The campaign's own instruments - needed by finalize_campaign() to
    #: re-run audit_strategy() in holdout mode for every surviving strategy.
    symbols: list[str]
    #: The threshold policy every strategy was classified against during
    #: selection - reused unchanged for the holdout-phase classification.
    policy: Policy
    #: NOT_AUDITABLE strategies - inapplicable by design, ledgered as
    #: ABANDONED_IDEA trials. Never an error.
    skipped: list[str] = field(default_factory=list)
    #: strategy_name -> why it failed. One entry per FAILED_CAMPAIGN trial
    #: this run recorded; the caller should treat a non-empty dict as a
    #: nonzero-exit condition.
    failed: dict[str, str] = field(default_factory=dict)
    #: The shared identity tagging every strategy's runs/trials this
    #: selection produced (see run_selection()'s campaign_id parameter) -
    #: what an operator passes to `select --resume` to continue this same
    #: attempt after an interruption. None only for SelectionResult objects
    #: built by code that predates this field (e.g. old test fixtures).
    campaign_id: str | None = None
    #: Which HoldoutPolicy governed every holdout_id above - recorded here
    #: directly (not just reachable indirectly via holdout_ids ->
    #: HoldoutRegistry.metadata()["policy_version"]), per Decision - Epoch C
    #: Fresh Holdout Policy.md. None only for SelectionResult objects built
    #: by code that predates this field (old test fixtures, old sidecars).
    holdout_policy_name: str | None = None
    holdout_policy_version: str | None = None
    #: Power/MDE pre-audit screen (Decision - Epoch C Power MDE Gate.md).
    #: Populated only when run_selection() was given a power_screen_policy;
    #: None/empty on the default path and on sidecars predating this field.
    power_screen_policy_name: str | None = None
    power_screen_policy_version: str | None = None
    #: strategy_name -> why the Power/MDE screen stopped it before its
    #: expensive audit. Aggregation rule (CEO decision, 2026-08-27): a
    #: strategy is stopped ONLY when every approved in-universe symbol
    #: screened UNDERPOWERED or UNAVAILABLE (all-UNAVAILABLE is the
    #: fail-closed case); it proceeds on the first POWERED/BORDERLINE symbol.
    power_screened_out: dict[str, str] = field(default_factory=dict)
    #: Every per-(strategy, symbol) PowerScreenResult this run produced - for
    #: the strategies that proceeded to audit and the ones that were stopped
    #: alike - so an operator can see exactly why each was allowed through or
    #: held back.
    power_screen_results: list[PowerScreenResult] = field(default_factory=list)
    #: Every recorded UNDERPOWERED sign-off this run accepted (Decision -
    #: Epoch C Over-Filtering Audit, 2026-08-29): a candidate that screened
    #: UNDERPOWERED on every approved symbol proceeded to the expensive audit
    #: ANYWAY because a hash-guarded reviewer sign-off
    #: (research/power_signoff.py) authorised it. Empty on every run where no
    #: candidate needed one. Round-trips through the guarded sidecar so the
    #: authorisation is part of campaign provenance, not just a log line.
    #: Like power_screen_results / distinctness_results, this is populated
    #: only for candidates still in `to_audit` this run - a candidate already
    #: durably completed under this campaign_id (resume) won't re-appear here,
    #: but its git-tracked sign-off file remains the durable artifact.
    power_signoffs: list["PowerSignoffRecord"] = field(default_factory=list)
    #: Epoch C strategy distinctness gate (Decision - Epoch C Strategy
    #: Distinctness.md). Populated only when run_selection() was given a
    #: distinctness_policy; None/empty on the default path and on sidecars
    #: predating this field.
    distinctness_policy_name: str | None = None
    distinctness_policy_version: str | None = None
    #: strategy_name -> why the distinctness gate blocked it before its
    #: expensive audit (card verdict not accepted, extreme signal overlap,
    #: CANNOT_DETERMINE, missing/tampered card, unknown predecessor, ...).
    distinctness_rejected: dict[str, str] = field(default_factory=dict)
    #: Every DistinctnessResult this run produced (blocked and proceeded
    #: candidates alike) - carries the full per-predecessor overlap
    #: permutation-null diagnostics and the report-only return correlations.
    distinctness_results: list[DistinctnessResult] = field(default_factory=list)
    #: Strategy-side look-ahead probe (Decision - Validator Lookahead
    #: Defense.md, CEO directive 2026-08-30). On by default; a candidate
    #: whose decision at t changes when data strictly after t is perturbed
    #: is dropped from to_audit here, recorded as an ABANDONED_IDEA/
    #: LOOKAHEAD_PROBE_FAILED trial, and never reaches audit_strategy() or
    #: the Evidence DB. Fails closed on an infra error mid-probe.
    lookahead_probe_ran: bool = False
    #: strategy_name -> why the look-ahead probe blocked it (FAIL = leak
    #: detected, ERROR = probe raised, UNCOVERED = causality could not be
    #: established). Every non-PASS outcome blocks unless signed.
    lookahead_rejected: dict[str, str] = field(default_factory=dict)
    #: strategy_name -> the coverage-gap detail for a candidate the probe
    #: could not exercise on any symbol (also blocked now - 3C), plus the
    #: KNOWN_UNCOVERED note for each NOT_AUDITABLE strategy (never in to_audit).
    lookahead_uncovered: dict[str, str] = field(default_factory=dict)
    #: Compact per-(strategy, symbol) probe summaries for provenance.
    lookahead_probe_results: list[dict] = field(default_factory=list)
    #: Every accepted LookaheadSignoff this run honoured - a candidate that
    #: returned a non-PASS probe outcome but proceeded because a valid,
    #: hash-guarded, version-matched reviewer authorization
    #: (research/lookahead_signoffs/<strategy>_<campaign>.yaml) covered that
    #: exact outcome. Round-trips through the guarded sidecar.
    lookahead_signoffs: list["LookaheadSignoffRecord"] = field(default_factory=list)


@dataclass(frozen=True)
class PowerSignoffRecord:
    """One accepted UNDERPOWERED sign-off, as recorded in campaign provenance.

    Carries every field the CEO's sign-off spec requires (reviewer, timestamp,
    reason, candidate, PowerScreenPolicy version, the reviewer's stated
    observed MDE / required meaningful effect, the explicit acknowledgment)
    plus, for the record, the screen's OWN aggregated per-symbol MDE-gap
    summary computed live at run time - so an auditor can see both what the
    reviewer stated and what the screen actually found.
    """

    strategy_name: str
    campaign: str
    reviewer: str
    signed_at: str
    reason: str
    limitation_category: str
    power_screen_policy_version: str
    reference_horizon_months: int
    observed_mde_r: float
    required_meaningful_effect_r: float
    acknowledged_underpowered: bool
    signoff_path: str
    content_hash: str
    #: The screen's live aggregated per-symbol verdict string at run time.
    screen_mde_summary: str


#: Where save_selection_result()/load_selection_result() read/write by
#: default - the same research/reports/ tree research/audit/reporter.py's
#: own DEFAULT_REPORTS_BASE_DIR (research/reports/gate1) lives under, as a
#: sibling `epoch_b/` subdirectory. One file, overwritten on each fresh
#: `select` run - there is only ever one selection result "in flight"
#: between `select` and `finalize` at a time.
DEFAULT_SELECTION_RESULT_PATH: Path = Path(__file__).resolve().parent / "reports" / "epoch_b" / "selection_result.json"


def _selection_result_payload(result: SelectionResult, policy_path: Path | str) -> dict:
    """Build the JSON-native ``{"selection_result": ..., "policy_path": ...}``
    dict both save_selection_result() and load_selection_result() hash -
    everything the sidecar stores except the hash itself.

    ``policy`` is deliberately not included here beyond its name/version:
    Policy carries no source path of its own and its rules tree doesn't
    round-trip faithfully, so only the path it was loaded from is persisted
    (load_selection_result() reloads the real Policy object from that path).

    Also persists each ``(symbol, timeframe)`` pair's dataset_version at
    build time (Fix D) - a cheap warehouse-cache-file fingerprint (path,
    mtime, size; never the dataframe's contents), so load_selection_result()
    can later prove the sidecar still corresponds to the data that's live
    right now, before finalize_campaign() ever reads it. The hash covers
    this like every other field here, so it can't be silently dropped or
    edited out of a tampered sidecar.

    Also persists the policy file's full-content hash (Fix F) - unlike Fix
    D's dataset_version, which deliberately avoids reading a large parquet
    file in full, a policy YAML is small, so hashing its actual bytes
    (``hashlib.sha256(Path(policy_path).read_bytes()).hexdigest()``) is
    simpler and stronger than a stat-based fingerprint here. This lets
    load_selection_result() prove the policy file's *content*, not just its
    path, is unchanged since `select` ran - an in-place edit to the policy
    YAML between `select` and `finalize` would otherwise silently change
    what holdout verdicts get computed against.

    Args:
        result: The SelectionResult to serialize.
        policy_path: The path result.policy was loaded from.

    Returns:
        The payload dict, ready to canonicalize/hash or write to disk once
        a "content_hash" key is added alongside it.
    """
    holdout_ids = {
        f"{symbol}|{timeframe}": holdout_id
        for (symbol, timeframe), holdout_id in result.holdout_ids.items()
    }
    dataset_versions = {
        f"{symbol}|{timeframe}": dataset_version(symbol, timeframe, pd.DataFrame())
        for (symbol, timeframe) in result.holdout_ids
    }
    # dataclasses.asdict() recurses into each ClassificationResult's nested
    # RuleOutcome list automatically. RuleOutcome.status is a RuleStatus
    # (str-subclassed Enum) - json.dumps already serializes a str-subclass
    # instance as its own characters with no special handling, the same
    # thing research/audit/reporter.py::write_report() already relies on.
    classifications = [dataclasses.asdict(c) for c in result.classifications]
    return {
        "selection_result": {
            "holdout_ids": holdout_ids,
            "dataset_versions": dataset_versions,
            "classifications": classifications,
            "symbols": result.symbols,
            "policy_name": result.policy.policy_name,
            "policy_version": result.policy.policy_version,
            "policy_hash": hashlib.sha256(Path(policy_path).read_bytes()).hexdigest(),
            "skipped": result.skipped,
            "failed": result.failed,
            "campaign_id": result.campaign_id,
            "holdout_policy_name": result.holdout_policy_name,
            "holdout_policy_version": result.holdout_policy_version,
            "power_screen_policy_name": result.power_screen_policy_name,
            "power_screen_policy_version": result.power_screen_policy_version,
            "power_screened_out": result.power_screened_out,
            "power_screen_results": [dataclasses.asdict(r) for r in result.power_screen_results],
            "power_signoffs": [dataclasses.asdict(r) for r in result.power_signoffs],
            "distinctness_policy_name": result.distinctness_policy_name,
            "distinctness_policy_version": result.distinctness_policy_version,
            "distinctness_rejected": result.distinctness_rejected,
            "distinctness_results": [dataclasses.asdict(r) for r in result.distinctness_results],
            "lookahead_probe_ran": result.lookahead_probe_ran,
            "lookahead_rejected": result.lookahead_rejected,
            "lookahead_uncovered": result.lookahead_uncovered,
            "lookahead_probe_results": result.lookahead_probe_results,
            "lookahead_signoffs": [dataclasses.asdict(r) for r in result.lookahead_signoffs],
        },
        "policy_path": str(Path(policy_path)),
    }


def _content_hash(payload: dict) -> str:
    """SHA-256 hex digest of a JSON-native dict, canonicalized exactly the
    way research/audit/aggregator.py::compute_evidence_hash canonicalizes a
    StrategyEvidence - the one other content-hash in this codebase, kept
    byte-for-byte identical (same ``sort_keys=True``, same ``default=str``)
    so this isn't a second, potentially-drifting canonicalization.

    Args:
        payload: The dict to hash.

    Returns:
        The hex digest.
    """
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def save_selection_result(result: SelectionResult, path: Path | str, *, policy_path: Path | str) -> None:
    """Persist a run_selection() result as a hash-guarded JSON sidecar, so a
    later, separate `research-epoch-b finalize` CLI invocation can safely
    receive it.

    Args:
        result: The SelectionResult to persist.
        path: Where to write the sidecar. Overwritten if it already exists -
            there is only ever one selection result "in flight" at a time
            (see DEFAULT_SELECTION_RESULT_PATH).
        policy_path: The path result.policy was loaded from. Stored verbatim
            so load_selection_result() can reload the exact same Policy
            object later, rather than reconstructing it from serialized
            content.

    Raises:
        OSError: If the sidecar's parent directory can't be created or the
            file can't be written.
    """
    payload = _selection_result_payload(result, policy_path)
    sidecar = dict(payload)
    sidecar["content_hash"] = _content_hash(payload)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sidecar, indent=2, sort_keys=True, default=str), encoding="utf-8")


def load_selection_result(path: Path | str) -> SelectionResult:
    """Reload a SelectionResult previously written by save_selection_result(),
    fail-closed on anything short of an exact, untampered round-trip.

    Args:
        path: Where the sidecar was written.

    Returns:
        The reconstructed SelectionResult. ``policy`` is reloaded fresh via
        research.audit.policy.load_policy() against the saved policy_path -
        not reconstructed from serialized content - guaranteeing this uses
        the literal policy file `select` used, not whatever's newest now.

    Raises:
        FileNotFoundError: If path does not exist.
        ValueError: If the file is not valid JSON, is not a JSON object, is
            missing an expected key, its content_hash does not match its own
            recomputed content (corruption or tampering), any
            (symbol, timeframe) pair's saved dataset_version no longer
            matches its current one (Fix D: the underlying warehouse cache
            file changed since `select` ran), or the policy file's content
            no longer matches its saved hash (Fix F: the policy YAML was
            edited in place since `select` ran) - the message names which of
            these it was, and for a staleness failure, exactly which
            (symbol, timeframe) pairs drifted or which policy path changed.
            Never returns a partially-reconstructed SelectionResult.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No selection result sidecar at {path}.")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Selection result sidecar at {path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Selection result sidecar at {path} is not a JSON object.")

    try:
        selection_result_dict = raw["selection_result"]
        policy_path_str = raw["policy_path"]
        stored_hash = raw["content_hash"]
    except KeyError as exc:
        raise ValueError(f"Selection result sidecar at {path} is missing required key {exc}.") from exc

    recomputed_hash = _content_hash({"selection_result": selection_result_dict, "policy_path": policy_path_str})
    if recomputed_hash != stored_hash:
        raise ValueError(
            f"Selection result sidecar at {path} failed its own content hash check "
            f"(stored={stored_hash!r}, recomputed={recomputed_hash!r}) - refusing to load "
            "possibly-tampered or corrupted data."
        )

    try:
        holdout_ids = {
            tuple(key.split("|", 1)): holdout_id
            for key, holdout_id in selection_result_dict["holdout_ids"].items()
        }
        saved_dataset_versions = selection_result_dict["dataset_versions"]
        saved_policy_hash = selection_result_dict["policy_hash"]
        classifications = [
            evidence_db_module._classification_from_dict(c)
            for c in selection_result_dict["classifications"]
        ]
        symbols = selection_result_dict["symbols"]
        skipped = selection_result_dict["skipped"]
        failed = selection_result_dict["failed"]
        # .get(), not [...]: sidecars written before this field existed
        # (pre-dating the resume-safety work) never had it - not a
        # corruption, just an older, still-valid sidecar shape.
        campaign_id = selection_result_dict.get("campaign_id")
        # Same reasoning: sidecars written before the fresh-holdout-policy
        # work never had these.
        holdout_policy_name = selection_result_dict.get("holdout_policy_name")
        holdout_policy_version = selection_result_dict.get("holdout_policy_version")
        # Same reasoning again: sidecars written before the Power/MDE gate was
        # wired into run_selection() never had these - an older, still-valid
        # sidecar shape, not corruption.
        power_screen_policy_name = selection_result_dict.get("power_screen_policy_name")
        power_screen_policy_version = selection_result_dict.get("power_screen_policy_version")
        power_screened_out = selection_result_dict.get("power_screened_out") or {}
        power_screen_results = [
            PowerScreenResult(**entry)
            for entry in selection_result_dict.get("power_screen_results") or []
        ]
        # .get() again: sidecars written before UNDERPOWERED became a soft
        # warning (Decision - Epoch C Over-Filtering Audit) never had this.
        power_signoffs = [
            PowerSignoffRecord(**entry)
            for entry in selection_result_dict.get("power_signoffs") or []
        ]
        # Same again: sidecars written before the distinctness gate never had these.
        distinctness_policy_name = selection_result_dict.get("distinctness_policy_name")
        distinctness_policy_version = selection_result_dict.get("distinctness_policy_version")
        distinctness_rejected = selection_result_dict.get("distinctness_rejected") or {}
        distinctness_results = [
            _distinctness_result_from_payload(entry)
            for entry in selection_result_dict.get("distinctness_results") or []
        ]
        # .get() again: sidecars written before the look-ahead probe never had these.
        lookahead_probe_ran = bool(selection_result_dict.get("lookahead_probe_ran", False))
        lookahead_rejected = selection_result_dict.get("lookahead_rejected") or {}
        lookahead_uncovered = selection_result_dict.get("lookahead_uncovered") or {}
        lookahead_probe_results = selection_result_dict.get("lookahead_probe_results") or []
        lookahead_signoffs = [
            LookaheadSignoffRecord(**entry)
            for entry in selection_result_dict.get("lookahead_signoffs") or []
        ]
    except KeyError as exc:
        raise ValueError(f"Selection result sidecar at {path} is missing required key {exc}.") from exc

    # Fix D: fail closed if the warehouse cache file backing any (symbol,
    # timeframe) pair changed since `select` saved this sidecar - proving
    # the sidecar still corresponds to the data that's live right now,
    # before finalize_campaign() ever reads it. dataset_version() is cheap
    # (a Path.stat() against the cache file, never the dataframe's
    # contents), so this adds no real cost to a load.
    drifted = {}
    for key, saved_version in saved_dataset_versions.items():
        symbol, timeframe = key.split("|", 1)
        current_version = dataset_version(symbol, timeframe, pd.DataFrame())
        if current_version != saved_version:
            drifted[key] = {"saved": saved_version, "current": current_version}
    if drifted:
        raise ValueError(
            f"Selection result sidecar at {path} is stale for {sorted(drifted)}: the underlying "
            f"warehouse cache file has changed since `select` saved this sidecar ({drifted}). "
            "Re-run `research-epoch-b select` before `finalize` can proceed."
        )

    # Fix F: fail closed if the policy file's content changed since `select`
    # saved this sidecar - an in-place edit to the policy YAML between
    # `select` and `finalize` must not silently change what holdout verdicts
    # get computed against. A full-content hash (not a stat-based
    # fingerprint like Fix D's dataset_version, which is specifically
    # optimized to avoid reading a large parquet file) - a policy YAML is
    # small, so hashing its actual bytes is simpler and stronger.
    current_policy_hash = hashlib.sha256(Path(policy_path_str).read_bytes()).hexdigest()
    if current_policy_hash != saved_policy_hash:
        raise ValueError(
            f"Selection result sidecar at {path} is stale: the policy file at {policy_path_str} "
            f"has changed since `select` saved this sidecar (saved hash={saved_policy_hash!r}, "
            f"current hash={current_policy_hash!r}). Re-run `research-epoch-b select` before "
            "`finalize` can proceed."
        )

    policy = load_policy(policy_path_str)

    return SelectionResult(
        holdout_ids=holdout_ids, classifications=classifications, symbols=symbols, policy=policy,
        skipped=skipped, failed=failed, campaign_id=campaign_id,
        holdout_policy_name=holdout_policy_name, holdout_policy_version=holdout_policy_version,
        power_screen_policy_name=power_screen_policy_name,
        power_screen_policy_version=power_screen_policy_version,
        power_screened_out=power_screened_out, power_screen_results=power_screen_results,
        power_signoffs=power_signoffs,
        distinctness_policy_name=distinctness_policy_name,
        distinctness_policy_version=distinctness_policy_version,
        distinctness_rejected=distinctness_rejected, distinctness_results=distinctness_results,
        lookahead_probe_ran=lookahead_probe_ran,
        lookahead_rejected=lookahead_rejected,
        lookahead_uncovered=lookahead_uncovered,
        lookahead_probe_results=lookahead_probe_results,
        lookahead_signoffs=lookahead_signoffs,
    )


def _distinctness_result_from_payload(entry: dict) -> DistinctnessResult:
    """Rebuild a DistinctnessResult (with its nested diagnostic tuples) from
    the plain-dict form dataclasses.asdict() produced for the sidecar."""
    return DistinctnessResult(
        strategy_name=entry["strategy_name"],
        verdict=entry["verdict"],
        decision=entry["decision"],
        reason=entry["reason"],
        card_verdict=entry["card_verdict"],
        card_hash=entry["card_hash"],
        policy_name=entry["policy_name"],
        policy_version=entry["policy_version"],
        overlap_diagnostics=tuple(
            OverlapDiagnostic(**d) for d in entry.get("overlap_diagnostics") or []
        ),
        return_correlation_diagnostics=tuple(
            ReturnCorrelationDiagnostic(**d)
            for d in entry.get("return_correlation_diagnostics") or []
        ),
    )


#: Where a select run's heartbeat lives by default - a sibling of
#: DEFAULT_SELECTION_RESULT_PATH, overwritten in place throughout one
#: campaign_id's lifetime (never appended, never per-strategy files) so an
#: operator or `research-epoch-b status` always reads one current file.
DEFAULT_HEARTBEAT_PATH: Path = Path(__file__).resolve().parent / "reports" / "epoch_b" / "heartbeat.json"

#: Where the distinctness gate looks for a candidate's hypothesis card:
#: ``research/hypotheses/<strategy>_<campaign_id>.yaml``. One versioned,
#: git-tracked, hash-guarded YAML per (candidate, campaign) - the minimal
#: lineage mechanism, no Evidence Database schema change.
DEFAULT_HYPOTHESES_DIR: Path = Path(__file__).resolve().parent / "hypotheses"

#: How long a "RUNNING" heartbeat can go without an update before
#: read_heartbeat() calls it stale (interrupted) rather than live.
#:
#: The heartbeat only updates at strategy start/finish/fail, never
#: mid-audit (audit_strategy() has no progress hook, and adding one is out
#: of scope here) - so this threshold is a coarse, best-effort signal for
#: "the whole select process is most likely dead," not "this specific
#: strategy audit is hanging." It must sit safely above the longest real
#: single-strategy runtime this project has actually observed, or a
#: perfectly healthy long audit gets misreported as dead - exactly the
#: failure this feature exists to prevent. Real observed single-strategy
#: runtimes (Epoch B Run 1, 2026-08-16/17): up to ~21.5 hours (expiry_orb).
#: 1800 minutes (30 hours) leaves real margin above that while still being
#: well under one full campaign's ~34-hour total, so a genuinely dead
#: process is still flagged well before an operator would otherwise have
#: to wait out the whole campaign to notice.
HEARTBEAT_STALE_AFTER_MINUTES = 1800


def _write_heartbeat(
    path: Path | str, *, campaign_id: str, status: str, current_strategy: str | None,
    completed: list[str], remaining: list[str], skipped: list[str], failed: dict[str, str],
) -> None:
    """Overwrite the heartbeat file with the campaign's current state.

    Best-effort observability, not a source of truth: resume correctness
    comes entirely from the real Evidence Database / Trial Registry (see
    run_selection()'s own resume logic), never from this file. A write
    failure here (e.g. a read-only filesystem) must never abort a real
    campaign over a status-reporting nicety.

    Args:
        path: Where to write. Overwritten every call.
        campaign_id: This campaign's shared identity.
        status: One of "RUNNING", "COMPLETED", "COMPLETED_WITH_FAILURES".
        current_strategy: The strategy actively being audited, or None
            between strategies / at start-of-run / at completion.
        completed: Strategy names with a durably persisted classification
            so far (this run's own progress plus anything resumed).
        remaining: Auditable strategy names not yet attempted this run.
        skipped: NOT_AUDITABLE strategy names.
        failed: strategy_name -> reason, for audits that raised.
    """
    payload = {
        "campaign_id": campaign_id,
        "status": status,
        "current_strategy": current_strategy,
        "completed": completed,
        "remaining": remaining,
        "skipped": skipped,
        "failed": failed,
        "last_updated": datetime.now().isoformat(),
    }
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    except OSError:
        logger.warning("Could not write campaign heartbeat to %s - continuing without it.", path, exc_info=True)


def read_heartbeat(path: Path | str = DEFAULT_HEARTBEAT_PATH) -> dict | None:
    """What `research-epoch-b status` reads to answer: is a campaign still
    running, what strategy is it on, how much is done, is resume safe.

    Args:
        path: Where the heartbeat was written. Defaults to the same path
            run_selection() writes to by default.

    Returns:
        None if no heartbeat file exists yet (no select run has ever
        written one at this path). Otherwise the last-written payload plus
        a derived "is_stale" bool: True when status is still "RUNNING" but
        last_updated is older than HEARTBEAT_STALE_AFTER_MINUTES - the
        process most likely died without reaching a terminal state
        (interrupted, not actively running, not safely completed).
    """
    path = Path(path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    is_stale = False
    if payload.get("status") == "RUNNING":
        last_updated = datetime.fromisoformat(payload["last_updated"])
        is_stale = (datetime.now() - last_updated) > timedelta(minutes=HEARTBEAT_STALE_AFTER_MINUTES)
    payload["is_stale"] = is_stale
    return payload


def _fresh_campaign_id(evidence_db: EvidenceDatabase) -> str:
    """A new campaign_id guaranteed to have no existing runs under it.

    A bare ``<timestamp>_select`` (minute granularity) is not itself unique:
    two fresh (non-resuming) `select` invocations started in the same
    clock minute would otherwise silently share one campaign_id, and the
    second would then treat the first's in-progress or completed
    strategies as its own already-done work - "resuming never happens
    implicitly" is a real invariant this project promises the operator
    (see `select --resume`'s own CLI help), so a fresh campaign must
    actually be fresh, not just usually fresh. Disambiguated with the same
    numeric-suffix-on-collision idiom write_report() and
    _write_campaign_report() already use elsewhere in this module, rather
    than inventing a different one.

    Args:
        evidence_db: Checked for any existing runs under each candidate id.

    Returns:
        A campaign_id with zero rows in evidence_db under it yet.
    """
    base = datetime.now().strftime("%Y-%m-%d_%H%M") + "_select"
    candidate = base
    suffix = 1
    while not evidence_db.fetch_campaign_summary(candidate).empty:
        suffix += 1
        candidate = f"{base}_{suffix}"
    return candidate


def _completed_classifications_for_campaign(
    evidence_db: EvidenceDatabase, campaign_id: str, reports_base_dir: Path | str, policy: Policy,
) -> dict[str, ClassificationResult]:
    """Which auditable strategies this campaign_id already has a real,
    durably persisted classification for - the resume skip-list.

    Reuses fetch_campaign_summary() (existing, already used elsewhere for
    campaign reporting) rather than a new query, and
    evidence_db_module._classification_from_dict() (the same deserializer
    backfill_from_reports() and load_selection_result() already use)
    rather than a new one - no new persistence mechanism, just reading what
    a prior, interrupted run_selection() call for this campaign_id already
    wrote to disk and the database.

    A campaign_id row with a NULL verdict (present in `runs` but never
    classified - shouldn't happen given run_selection() always classifies
    before recording, but fail-closed rather than assume) is treated as not
    completed, so it gets retried rather than silently reconstructed from
    nothing. Same treatment if the prior classification's policy_version
    doesn't match the policy this call was given: an operator resuming a
    campaign after editing the policy file between attempts must not have
    the old, differently-classified strategies silently mixed into a
    result nominally classified under the new policy - re-audit under the
    current policy instead of reusing a stale verdict.

    Args:
        evidence_db: Where this campaign's runs/classifications live.
        campaign_id: The campaign to resume.
        reports_base_dir: Where each run's classification.json lives, at
            reports_base_dir/<strategy_name>/<run_id>/classification.json -
            the same layout write_report() always uses.
        policy: The threshold policy this run_selection() call was given -
            a resumed strategy's classification must have been produced
            under this same policy to count as done.

    Returns:
        strategy_name -> its reconstructed ClassificationResult, for every
        strategy this campaign_id already completed successfully under the
        given policy.
    """
    summary = evidence_db.fetch_campaign_summary(campaign_id)
    completed: dict[str, ClassificationResult] = {}
    for _, row in summary.iterrows():
        if row["verdict"] is None:
            continue
        classification_path = Path(reports_base_dir) / row["strategy_name"] / row["run_id"] / "classification.json"
        if not classification_path.exists():
            # DB says completed but the report file is gone - don't trust a
            # reconstruction with nothing behind it; let it be re-audited.
            logger.warning(
                "Campaign %s: DB shows %s completed (run_id=%s) but %s is missing - "
                "will re-audit rather than reconstruct.",
                campaign_id, row["strategy_name"], row["run_id"], classification_path,
            )
            continue
        data = json.loads(classification_path.read_text(encoding="utf-8"))
        classification = evidence_db_module._classification_from_dict(data)
        if classification.policy_version != policy.policy_version:
            logger.warning(
                "Campaign %s: %s was classified under policy_version=%s, but this run is using "
                "policy_version=%s - will re-audit under the current policy rather than reuse a "
                "stale verdict.",
                campaign_id, row["strategy_name"], classification.policy_version, policy.policy_version,
            )
            continue
        completed[row["strategy_name"]] = classification
    return completed


def run_selection(
    symbols: list[str],
    timeframes: list[str],
    policy: Policy,
    *,
    campaign_id: str | None = None,
    holdout_policy: HoldoutPolicy | None = None,
    power_screen_policy: PowerScreenPolicy | None = None,
    power_signoffs_dir: Path | None = None,
    distinctness_policy: DistinctnessPolicy | None = None,
    hypotheses_dir: Path | None = None,
    lookahead_signoffs_dir: Path | None = None,
    lookahead_cut_points: int = 100,
    trial_registry: TrialRegistry | None = None,
    holdout_registry: HoldoutRegistry | None = None,
    evidence_db: EvidenceDatabase | None = None,
    reports_base_dir=None,
    heartbeat_path: Path | str | None = None,
) -> SelectionResult:
    """Steps 1-3 of the Epoch B protocol.

    Registers one Frozen Holdout per (symbol, timeframe) pair every audited
    strategy will actually read, then audits every registered strategy
    except NOT_AUDITABLE ones against training-only data. Every strategy
    gets a recorded trial - auditable ones via audit_strategy()'s own
    STRATEGY_EVALUATION trial, skipped ones via an explicit ABANDONED_IDEA
    trial here. Each auditable strategy's report is written and ingested
    into evidence_db immediately, exactly like main.py::cmd_research_audit
    does (see Task 3) - without this, the trial's run_key would have nothing
    to link to, and a later DSR computation would have no real Sharpe ratios
    to compute from.

    The holdout scope is deliberately NOT just ``symbols x timeframes``:
    each strategy picks its own timeframe via audit_window(), so
    ``--timeframes 1d`` alone would leave every intraday strategy auditing
    5m data with no holdout restriction at all. The registered set is the
    union of the requested timeframes and every dataset the audited
    strategies actually fetch (research.audit.engine.required_datasets), and
    audit_strategy() raises rather than silently passing through anything
    still uncovered.

    Never unlocks a holdout. Safe to re-run: register_holdout() is
    idempotent per (symbol, timeframe, dataset fingerprint, holdout start),
    so a retry after a partial failure reuses the same splits instead of
    appending a second set of rows.

    Resume-safe by construction, not by any special "resume mode": every
    strategy this campaign_id already has a durably persisted classification
    for (a real runs+classifications row in evidence_db, plus its
    classification.json still on disk) is skipped and its real, prior
    result is reconstructed into ``classifications`` - it is never
    re-audited, so a process that died partway through a long selection run
    (session restart, machine sleep, anything) can simply be re-invoked with
    the same campaign_id and pick up where it left off. Nothing in-memory
    from the crashed process is required; the durability comes entirely
    from evidence_db and the report files write_report() already writes.

    Args:
        symbols: Instruments in scope, e.g. ["NIFTY", "BANKNIFTY", "NIFTYBEES"].
        timeframes: Timeframes to register a holdout for, e.g. ["5m", "1d"].
            The audited strategies' own timeframes are added to these.
        policy: The threshold policy to classify every strategy against.
        campaign_id: This selection's shared identity, tagging every
            strategy's evidence_db row (instead of the old per-strategy
            campaign_id_for_run_id(actual_run_id) inference, which gave
            every strategy in the same select invocation a different
            campaign_id and made resume impossible to reason about). Pass
            the same campaign_id as a prior, interrupted call to resume it;
            omit to start a fresh campaign (a new campaign_id is generated
            and returned on the result).
        holdout_policy: Which frozen holdout length/rationale to register
            against. Defaults to the production frozen policy
            (research/holdout_policies/) - never silently substitutes a
            different length; tests inject their own via this parameter.
        power_screen_policy: If given, run the cheap Power/MDE pre-audit
            screen (Decision - Epoch C Power MDE Gate.md) on every candidate
            before its expensive audit, and drop any strategy that screens
            UNDERPOWERED or UNAVAILABLE on EVERY approved in-universe symbol
            (all-UNAVAILABLE is the fail-closed case). A strategy proceeds on
            its first POWERED/BORDERLINE symbol. None (the default) skips the
            screen entirely - run_selection() then behaves exactly as it did
            before the gate existed. Never optimizes parameters; screen_candidate()
            runs each candidate once at its shipped defaults per symbol.
        trial_registry: Where every trial in this campaign is recorded.
            Defaults to a TrialRegistry against the shared database.
        holdout_registry: Where every holdout is registered. Defaults to a
            HoldoutRegistry against the shared database.
        evidence_db: Where every audited strategy's run is ingested.
            Defaults to an EvidenceDatabase against the shared database.
        reports_base_dir: Where each audit's report is written. Defaults to
            research/audit/reporter.py's own DEFAULT_REPORTS_BASE_DIR when
            not given - but that default applies ONLY to report writing.
            The raw, caller-supplied value (None unless a caller overrides
            it) is what's forwarded into every audit_strategy(reports_base_dir=...)
            call, since that parameter is passed through unchanged into
            audit_strategy's own require_gate0() call - require_gate0 needs
            a *different* default (research/gate0_consumer.py's own
            DEFAULT_GATE0_REPORTS_DIR) than the audit report tree, and must
            still see None (to fall through to its own default) rather than
            silently inheriting this function's report-writing default.

    Returns:
        Every (symbol, timeframe)'s holdout_id, every auditable strategy's
        classification, the NOT_AUDITABLE strategies in ``skipped``, and
        every strategy whose audit actually failed in ``failed`` (mapped to
        why). A failure is logged, recorded as a FAILED_CAMPAIGN trial, and
        never aborts the strategies after it - but it is never reported as
        a plain skip either.
    """
    # Reading each DEFAULT_..._PATH module attribute live at call time (not
    # relying on EvidenceDatabase()/TrialRegistry()/HoldoutRegistry()'s own
    # frozen default arguments) - the same fix main.py::cmd_research_audit
    # already needed (Task 3): a bare class call's default is bound once at
    # class-definition/import time, so a test's monkeypatch on the module
    # constant would otherwise never reach it, silently falling through to
    # the real production database.
    trial_registry = (
        trial_registry if trial_registry is not None
        else TrialRegistry(db_path=trial_registry_module.DEFAULT_TRIAL_DB_PATH)
    )
    holdout_registry = (
        holdout_registry if holdout_registry is not None
        else HoldoutRegistry(db_path=holdout_module.DEFAULT_HOLDOUT_DB_PATH)
    )
    evidence_db = (
        evidence_db if evidence_db is not None
        else EvidenceDatabase(db_path=evidence_db_module.DEFAULT_EVIDENCE_DB_PATH)
    )
    # Fix A: keep the raw, caller-supplied value (None unless overridden)
    # separate from the write_report()-bound resolution below - only the
    # latter should ever substitute the audit reports default. Routed into
    # every audit_strategy(reports_base_dir=...) call instead of the
    # resolved value, since audit_strategy forwards it unchanged into its
    # own require_gate0() call, which needs gate0_consumer.py's own default,
    # not this one's.
    gate0_reports_base_dir = reports_base_dir
    reports_base_dir = reports_base_dir if reports_base_dir is not None else DEFAULT_REPORTS_BASE_DIR
    holdout_policy = (
        holdout_policy if holdout_policy is not None
        else load_holdout_policy(latest_holdout_policy_path())
    )
    campaign_id = campaign_id or _fresh_campaign_id(evidence_db)
    heartbeat_path = heartbeat_path if heartbeat_path is not None else DEFAULT_HEARTBEAT_PATH

    auditable = [name for name in available_strategies() if name not in NOT_AUDITABLE]
    already_done = _completed_classifications_for_campaign(evidence_db, campaign_id, reports_base_dir, policy)

    holdout_ids: dict[tuple[str, str], str] = {}
    # Kept for the Power/MDE pre-audit screen only (used just below, when a
    # power_screen_policy is supplied) - the full, UNRESTRICTED warehouse
    # frame per pair. screen_candidate() itself is responsible for cutting it
    # to the training window via HoldoutRegistry.training_only(); it is never
    # handed to audit_strategy() (which does its own holdout-scoped fetch).
    raw_data: dict[tuple[str, str], pd.DataFrame] = {}
    for symbol, timeframe, days in _holdout_scope(symbols, timeframes, auditable):
        try:
            full_df = load_dataset(symbol, timeframe, days)
            raw_data[(symbol, timeframe)] = full_df
            holdout_ids[(symbol, timeframe)] = holdout_registry.register_holdout(
                full_df, symbol, timeframe, holdout_months=holdout_policy.holdout_months,
                holdout_start=holdout_policy.holdout_start_date, holdout_end=holdout_policy.holdout_end_date,
                policy_version=holdout_policy.policy_version,
                max_overlap_fraction=holdout_policy.max_overlap_with_consumed_holdout,
            )
        except (
            ResearchDataUnavailableError, ValueError,
            HoldoutOverlapPolicyUndefinedError, HoldoutOverlapExceededError,
        ) as exc:
            # No holdout registered means every strategy that reads this pair
            # fails closed in audit_strategy() and is skipped below - never
            # audited unrestricted. A refused-for-overlap candidate (see
            # HoldoutRegistry._check_non_overlap) is handled the same way as
            # any other reason registration can legitimately fail - never a
            # silent fallback to an unprotected registration.
            logger.error("No Frozen Holdout for %s %s: %s", symbol, timeframe, exc)

    classifications: list[ClassificationResult] = list(already_done.values())
    skipped: list[str] = []
    failed: dict[str, str] = {}
    for strategy_name in sorted(NOT_AUDITABLE & set(available_strategies())):
        skipped.append(strategy_name)
        trial_registry.record_trial(
            TrialType.ABANDONED_IDEA,
            strategy_name=strategy_name,
            outcome="NOT_AUDITED",
            notes=_NOT_AUDITABLE_REASONS[strategy_name],
            campaign_id=campaign_id,
        )

    # Already durably completed under this campaign_id (this run's own
    # earlier progress, or a prior interrupted attempt being resumed) -
    # reconstructed into `classifications` above already, never re-audited.
    to_audit = [name for name in auditable if name not in already_done]

    # Strategy-side look-ahead probe (Decision - Validator Lookahead
    # Defense.md; CEO directive 2026-08-30 "INOS validator hardening", 3E).
    # The FIRST cheap pre-audit check - decision causality must be established
    # before a candidate gets any downstream research treatment. Always runs
    # (there is no boolean bypass): anything that is not a PASS drops the
    # candidate from to_audit and records an ABANDONED_IDEA trial with no
    # Evidence DB run, UNLESS a valid signed LookaheadSignoff authorises that
    # exact non-PASS outcome (research/lookahead_signoff.py).
    lookahead_probe_results: list[dict] = []
    lookahead_rejected: dict[str, str] = {}
    lookahead_signoffs: list[LookaheadSignoffRecord] = []
    lookahead_uncovered: dict[str, str] = {
        name: LOOKAHEAD_KNOWN_UNCOVERED + f": {_NOT_AUDITABLE_REASONS[name]}"
        for name in sorted(NOT_AUDITABLE & set(available_strategies()))
    }
    (
        to_audit, lookahead_probe_results, lookahead_rejected,
        _probe_uncovered, lookahead_signoffs,
    ) = _apply_lookahead_probe(
        to_audit, symbols, raw_data, holdout_ids, holdout_registry,
        trial_registry, campaign_id,
        lookahead_signoffs_dir if lookahead_signoffs_dir is not None
        else DEFAULT_LOOKAHEAD_SIGNOFF_DIR,
        n_cut_points=lookahead_cut_points,
    )
    lookahead_uncovered.update(_probe_uncovered)

    # Power/MDE pre-audit gate (Decision - Epoch C Power MDE Gate.md). Off by
    # default (power_screen_policy=None) - the whole block is skipped and this
    # function behaves exactly as it did before the gate existed. When a
    # policy IS supplied, every candidate about to be audited is screened
    # first, and the ones no approved symbol can testably power are dropped
    # from `to_audit` here - before a single expensive audit_strategy() call.
    power_screen_results: list[PowerScreenResult] = []
    power_screened_out: dict[str, str] = {}
    power_signoffs: list[PowerSignoffRecord] = []
    if power_screen_policy is not None:
        to_audit, power_screen_results, power_screened_out, power_signoffs = _apply_power_screen(
            to_audit, symbols, raw_data, holdout_ids, holdout_registry,
            power_screen_policy, trial_registry, campaign_id,
            power_signoffs_dir if power_signoffs_dir is not None else DEFAULT_POWER_SIGNOFF_DIR,
        )

    # Epoch C strategy distinctness gate (Decision - Epoch C Strategy
    # Distinctness.md). Runs AFTER the Power/MDE screen and BEFORE the
    # expensive audit - no reason to demand a distinctness card for a
    # candidate that's already underpowered. Off by default
    # (distinctness_policy=None): the whole block is skipped and this
    # function behaves exactly as before the gate existed. A blocked
    # candidate is dropped from to_audit here, recorded as an
    # ABANDONED_IDEA/DISTINCTNESS_REJECTED trial, and never reaches
    # audit_strategy() or the Evidence Database.
    distinctness_results: list[DistinctnessResult] = []
    distinctness_rejected: dict[str, str] = {}
    if distinctness_policy is not None:
        to_audit, distinctness_results, distinctness_rejected = _apply_distinctness_gate(
            to_audit, symbols, raw_data, holdout_ids, holdout_registry,
            distinctness_policy, hypotheses_dir or DEFAULT_HYPOTHESES_DIR,
            trial_registry, campaign_id,
        )

    _write_heartbeat(
        heartbeat_path, campaign_id=campaign_id, status="RUNNING", current_strategy=None,
        completed=list(already_done), remaining=list(to_audit), skipped=skipped, failed=failed,
    )

    for position, strategy_name in enumerate(to_audit):
        _write_heartbeat(
            heartbeat_path, campaign_id=campaign_id, status="RUNNING", current_strategy=strategy_name,
            completed=[c.strategy_name for c in classifications], remaining=to_audit[position + 1:],
            skipped=skipped, failed=failed,
        )

        timeframe, days = audit_window(strategy_name)
        run_id = datetime.now().strftime("%Y-%m-%d_%H%M")
        try:
            evidence, classification = audit_strategy(
                strategy_name, symbols, timeframe, days, policy,
                reports_base_dir=gate0_reports_base_dir, trial_registry=trial_registry, run_id=run_id,
                holdout_registry=holdout_registry, holdout_ids=holdout_ids, campaign_id=campaign_id,
            )
        except (RuntimeError, ResearchDataUnavailableError, ValueError) as exc:
            # Same reasoning as main.py::cmd_research_audit: one strategy's
            # failure must not discard every later strategy's audit, each of
            # which costs many real backtests. ResearchDataUnavailableError
            # is not a RuntimeError, so it needs naming explicitly; ValueError
            # for the same reason the holdout loop above catches it
            # (normalise_symbol on an unsupported symbol, reached via
            # load_dataset inside audit_strategy).
            logger.error("Selection audit failed for %s: %s", strategy_name, exc)
            failed[strategy_name] = f"{type(exc).__name__}: {exc}"
            trial_registry.record_trial(
                TrialType.FAILED_CAMPAIGN,
                strategy_name=strategy_name,
                outcome="AUDIT_FAILED",
                notes=f"{type(exc).__name__}: {exc}",
                campaign_id=campaign_id,
            )
            _write_heartbeat(
                heartbeat_path, campaign_id=campaign_id, status="RUNNING", current_strategy=None,
                completed=[c.strategy_name for c in classifications], remaining=to_audit[position + 1:],
                skipped=skipped, failed=failed,
            )
            continue

        paths = write_report(evidence, classification, base_dir=reports_base_dir, run_id=run_id)
        actual_run_id = paths["evidence"].parent.name
        recorded_run_key = evidence_db.record_run(
            evidence, classification, run_id=actual_run_id,
            source_path=str(paths["evidence"]), campaign_id=campaign_id,
        )
        if recorded_run_key is None:
            # record_run() only warns and returns None on a hash mismatch, so
            # the trial's run_key would point at a row that was never
            # written and fetch_dsr_inputs() would silently find no metrics.
            logger.error(
                "Evidence for %s was refused by the Evidence Database (hash mismatch); "
                "its trial's run_key links to nothing.", strategy_name,
            )
            trial_registry.record_trial(
                TrialType.FAILED_CAMPAIGN,
                strategy_name=strategy_name,
                outcome="EVIDENCE_REFUSED",
                notes=f"record_run() refused {paths['evidence']} - evidence hash mismatch.",
                campaign_id=campaign_id,
            )
            failed[strategy_name] = f"Evidence Database refused {paths['evidence']} (hash mismatch)."
        classifications.append(classification)
        _write_heartbeat(
            heartbeat_path, campaign_id=campaign_id, status="RUNNING", current_strategy=None,
            completed=[c.strategy_name for c in classifications], remaining=to_audit[position + 1:],
            skipped=skipped, failed=failed,
        )

    _write_heartbeat(
        heartbeat_path, campaign_id=campaign_id,
        status="COMPLETED_WITH_FAILURES" if failed else "COMPLETED", current_strategy=None,
        completed=[c.strategy_name for c in classifications], remaining=[], skipped=skipped, failed=failed,
    )

    return SelectionResult(
        holdout_ids=holdout_ids, classifications=classifications, symbols=symbols, policy=policy,
        skipped=skipped, failed=failed, campaign_id=campaign_id,
        holdout_policy_name=holdout_policy.policy_name, holdout_policy_version=holdout_policy.policy_version,
        power_screen_policy_name=power_screen_policy.policy_name if power_screen_policy else None,
        power_screen_policy_version=power_screen_policy.policy_version if power_screen_policy else None,
        power_screened_out=power_screened_out, power_screen_results=power_screen_results,
        power_signoffs=power_signoffs,
        distinctness_policy_name=distinctness_policy.policy_name if distinctness_policy else None,
        distinctness_policy_version=distinctness_policy.policy_version if distinctness_policy else None,
        distinctness_rejected=distinctness_rejected, distinctness_results=distinctness_results,
        lookahead_probe_ran=True,
        lookahead_rejected=lookahead_rejected,
        lookahead_uncovered=lookahead_uncovered,
        lookahead_probe_results=lookahead_probe_results,
        lookahead_signoffs=lookahead_signoffs,
    )


#: The two Power/MDE classifications that let a candidate proceed to its
#: expensive audit. UNDERPOWERED and UNAVAILABLE are the two that don't -
#: see _apply_power_screen()'s aggregation rule.
_POWER_SCREEN_PROCEED: frozenset[str] = frozenset({"POWERED", "BORDERLINE"})


def _screen_unavailable(
    strategy_name: str, symbol: str, timeframe: str, policy: PowerScreenPolicy, reason: str,
) -> PowerScreenResult:
    """A synthetic UNAVAILABLE PowerScreenResult for a (strategy, symbol)
    pair the screen could not evaluate at all - no registered Frozen Holdout
    to bound the training window, or the screen backtest itself raised.
    Fail-closed: an un-screenable pair is never treated as "fine to proceed",
    and it never aborts the campaign (mirrors the audit loop's own
    per-strategy failure handling)."""
    return PowerScreenResult(
        strategy_name=strategy_name, symbol=symbol, timeframe=timeframe,
        training_start="", training_end="",
        signal_opportunity_count=0, effective_n_training=0,
        projected_effective_n_holdout=None, dispersion_r=None, cost_breakeven_r=None,
        minimum_meaningful_effect_r=None, mde_r=None,
        alpha=policy.alpha, power_target=policy.power_target,
        reference_horizon_months=policy.reference_horizon_months,
        classification="UNAVAILABLE", reason=reason,
        policy_name=policy.policy_name, policy_version=policy.policy_version,
    )


def _screened_out_reason(per_symbol: list[PowerScreenResult]) -> str:
    """The one aggregated, human-readable reason string recorded for a
    strategy the Power/MDE screen stopped - lists every symbol's own verdict
    so an operator can see it really was every symbol, not just one."""
    parts = "; ".join(f"{r.symbol}={r.classification}: {r.reason}" for r in per_symbol)
    return (
        "Power/MDE screen: every approved in-universe symbol screened UNDERPOWERED or "
        f"UNAVAILABLE ({parts}). Aggregation rule (CEO decision, 2026-08-27): a strategy "
        "proceeds to the expensive audit on its first POWERED/BORDERLINE symbol; it is "
        "stopped only when none clears. See Decision - Epoch C Power MDE Gate.md."
    )


def _mde_gap_summary(per_symbol: list[PowerScreenResult]) -> str:
    """A compact per-symbol MDE-vs-required summary, for the sign-off record
    and the operator log - the observed MDE gap the CEO's spec asks to be
    reported clearly, never buried."""
    return "; ".join(
        f"{r.symbol}={r.classification}"
        + (
            f" (MDE={r.mde_r:.4f}R vs required {r.minimum_meaningful_effect_r:.4f}R)"
            if r.mde_r is not None and r.minimum_meaningful_effect_r is not None
            else f" ({r.reason})"
        )
        for r in per_symbol
    )


def _apply_power_screen(
    to_audit: list[str],
    symbols: list[str],
    raw_data: dict[tuple[str, str], pd.DataFrame],
    holdout_ids: dict[tuple[str, str], str],
    holdout_registry: HoldoutRegistry,
    policy: PowerScreenPolicy,
    trial_registry: TrialRegistry,
    campaign_id: str,
    power_signoffs_dir: Path,
) -> tuple[list[str], list[PowerScreenResult], dict[str, str], list["PowerSignoffRecord"]]:
    """Screen every candidate about to be audited, and decide - per the
    CEO's two-tier rule - whether each proceeds, needs a sign-off, or is
    hard-blocked.

    **Aggregation rule** (CEO decision, 2026-08-27, Decision - Epoch C Power
    MDE Gate.md): a strategy PROCEEDS to the expensive audit as soon as ONE
    approved in-universe symbol screens POWERED or BORDERLINE.

    **When no symbol clears** (CEO directive, 2026-08-29, Decision - Epoch C
    Over-Filtering Audit):

    * If any non-clearing symbol is ``UNAVAILABLE`` -> **HARD BLOCK**. A
      sign-off cannot override a symbol that could not be screened at all;
      ``UNAVAILABLE`` is unchanged from the old behaviour.
    * If every non-clearing symbol is ``UNDERPOWERED`` -> **SOFT WARNING**.
      The candidate proceeds to the expensive audit ONLY if a hash-guarded
      reviewer sign-off (``research/power_signoff.py``) exists at
      ``<power_signoffs_dir>/<strategy>_<campaign_id>.yaml`` AND its
      ``power_screen_policy_version`` / ``reference_horizon_months`` match the
      running policy. Otherwise it is stopped exactly as before, and the
      reason names the missing/invalid sign-off.

    The per-symbol Power/MDE calculation (research/power_screen.py) is NOT
    touched by any of this - a sign-off is a governance artifact, never an
    input to the math. The expensive audit, when a strategy proceeds, still
    runs against the full, unchanged ``symbols`` list.

    A hard-blocked / unsigned strategy is recorded as a
    ``TrialType.ABANDONED_IDEA`` trial (outcome ``"POWER_SCREENED_OUT"``) with
    no Evidence Database run - exactly as before. A strategy that proceeds
    under a sign-off gets no extra trial here: it reaches ``audit_strategy()``
    and its normal ``STRATEGY_EVALUATION`` trial, so DSR accounting is
    unchanged. The accepted sign-off is recorded on the SelectionResult (and
    thus the hash-guarded sidecar) as campaign provenance.

    Args:
        to_audit: The auditable strategies not already completed this campaign.
        symbols: The approved in-universe symbols.
        raw_data: ``(symbol, timeframe) -> unrestricted warehouse frame``.
        holdout_ids: ``(symbol, timeframe) -> registered holdout id``.
        holdout_registry: Passed straight through to screen_candidate() - the
            sole path it reads raw_data through, via training_only().
        policy: The governing PowerScreenPolicy.
        trial_registry: Where a stopped strategy's ABANDONED_IDEA trial is recorded.
        campaign_id: Tags that trial, and names the sign-off file this run looks for.
        power_signoffs_dir: Directory of hash-guarded UNDERPOWERED sign-offs.

    Returns:
        ``(kept, results, stopped, signoffs)`` - the filtered audit list,
        every PowerScreenResult produced, ``{strategy_name: reason}`` for the
        stopped ones, and every accepted PowerSignoffRecord.
    """
    from strategies.factory import DAILY_CONTEXT_KWARG

    kept: list[str] = []
    results: list[PowerScreenResult] = []
    stopped: dict[str, str] = {}
    signoffs: list[PowerSignoffRecord] = []

    def _stop(strategy_name: str, reason: str) -> None:
        stopped[strategy_name] = reason
        logger.warning("Power/MDE screen stopped %s before the expensive audit: %s", strategy_name, reason)
        trial_registry.record_trial(
            TrialType.ABANDONED_IDEA,
            strategy_name=strategy_name,
            outcome="POWER_SCREENED_OUT",
            notes=reason,
            policy_version=policy.policy_version,
            campaign_id=campaign_id,
        )

    for strategy_name in to_audit:
        timeframe, _ = audit_window(strategy_name)
        needs_context = strategy_name in DAILY_CONTEXT_KWARG
        context_is_vix = needs_context and DAILY_CONTEXT_KWARG[strategy_name] == "vix_df"

        per_symbol: list[PowerScreenResult] = []
        for symbol in symbols:
            holdout_id = holdout_ids.get((symbol, timeframe))
            if holdout_id is None:
                per_symbol.append(_screen_unavailable(
                    strategy_name, symbol, timeframe, policy,
                    f"no Frozen Holdout registered for ({symbol}, {timeframe}) - the Power/MDE "
                    "screen has no training boundary to compute against for this pair.",
                ))
                continue
            context_holdout_id = None
            if needs_context:
                context_symbol = "INDIAVIX" if context_is_vix else symbol
                context_holdout_id = holdout_ids.get((context_symbol, "1d"))
            try:
                per_symbol.append(
                    screen_candidate(
                        strategy_name, symbol, timeframe, raw_data,
                        holdout_registry, holdout_id, policy,
                        context_holdout_id=context_holdout_id,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - fail closed, never abort the campaign
                # screen_candidate() already turns an expected short-window
                # ValueError into UNAVAILABLE itself; this catches everything
                # else a backtest can raise (RuntimeError, KeyError, a data
                # error, ...) so one flaky candidate/symbol can't kill a
                # multi-hour selection run - exactly how the expensive audit
                # loop below already handles a per-strategy blow-up.
                logger.error(
                    "Power/MDE screen raised for %s/%s - treating as UNAVAILABLE: %s",
                    strategy_name, symbol, exc,
                )
                per_symbol.append(_screen_unavailable(
                    strategy_name, symbol, timeframe, policy,
                    f"the Power/MDE screen backtest raised {type(exc).__name__}: {exc}",
                ))

        results.extend(per_symbol)

        if any(r.classification in _POWER_SCREEN_PROCEED for r in per_symbol):
            kept.append(strategy_name)
            continue

        # No symbol cleared. UNAVAILABLE among the non-clearing symbols is a
        # hard block (a sign-off cannot conjure a screen input that could not
        # be computed). Only an all-UNDERPOWERED aggregate is sign-off
        # eligible (SOFT WARNING).
        if any(r.classification == "UNAVAILABLE" for r in per_symbol):
            _stop(
                strategy_name,
                _screened_out_reason(per_symbol)
                + " At least one symbol screened UNAVAILABLE - this is a HARD BLOCK; a reviewer "
                "sign-off cannot override a symbol the screen could not evaluate at all "
                "(Decision - Epoch C Over-Filtering Audit, 2026-08-29).",
            )
            continue

        # Every non-clearing symbol is UNDERPOWERED -> SOFT WARNING. Proceed
        # only with a valid, policy-matched, hash-guarded reviewer sign-off.
        gap = _mde_gap_summary(per_symbol)
        soft_note = (
            f"Power/MDE screen: {strategy_name} is UNDERPOWERED on every approved symbol "
            f"[{gap}]. Under the CEO directive (Decision - Epoch C Over-Filtering Audit, "
            "2026-08-29) this is a SOFT WARNING, not an automatic stop"
        )
        signoff_path = Path(power_signoffs_dir) / f"{strategy_name}_{campaign_id}.yaml"
        try:
            signoff = load_power_signoff(signoff_path)
        except FileNotFoundError:
            _stop(
                strategy_name,
                soft_note + f" - but no reviewer sign-off was found at {signoff_path}. A candidate "
                "underpowered on every symbol proceeds to the expensive audit ONLY with an explicit, "
                "recorded sign-off (research/power_signoff.py). Not a force flag.",
            )
            continue
        except ValueError as exc:
            _stop(
                strategy_name,
                soft_note + f" - and the reviewer sign-off at {signoff_path} is invalid: {exc}",
            )
            continue

        if signoff.power_screen_policy_version != policy.policy_version:
            _stop(
                strategy_name,
                soft_note + f" - and the sign-off at {signoff_path} was written for PowerScreenPolicy "
                f"v{signoff.power_screen_policy_version}, but this screen ran under policy "
                f"v{policy.policy_version}. Re-sign against the current policy.",
            )
            continue
        if signoff.reference_horizon_months != policy.reference_horizon_months:
            _stop(
                strategy_name,
                soft_note + f" - and the sign-off at {signoff_path} acknowledges an underpowered "
                f"candidate for a {signoff.reference_horizon_months}-month reference horizon, but "
                f"this screen ran at {policy.reference_horizon_months} months.",
            )
            continue
        if signoff.strategy_name != strategy_name:
            _stop(
                strategy_name,
                soft_note + f" - and the sign-off at {signoff_path} names strategy "
                f"{signoff.strategy_name!r}, not {strategy_name!r}.",
            )
            continue
        if signoff.campaign != campaign_id:
            _stop(
                strategy_name,
                soft_note + f" - and the sign-off at {signoff_path} is registered for campaign "
                f"{signoff.campaign!r}, not this run's {campaign_id!r}. A sign-off is per "
                "(candidate, campaign); re-sign for this campaign.",
            )
            continue

        # Valid sign-off: the candidate proceeds to the expensive audit.
        kept.append(strategy_name)
        signoffs.append(PowerSignoffRecord(
            strategy_name=strategy_name,
            campaign=signoff.campaign,
            reviewer=signoff.reviewer,
            signed_at=signoff.signed_at,
            reason=signoff.reason,
            limitation_category=signoff.limitation_category,
            power_screen_policy_version=signoff.power_screen_policy_version,
            reference_horizon_months=signoff.reference_horizon_months,
            observed_mde_r=signoff.observed_mde_r,
            required_meaningful_effect_r=signoff.required_meaningful_effect_r,
            acknowledged_underpowered=signoff.acknowledged_underpowered,
            signoff_path=str(signoff_path),
            content_hash=signoff.content_hash,
            screen_mde_summary=gap,
        ))
        logger.warning(
            "Power/MDE screen: %s is UNDERPOWERED on every approved symbol [%s] but PROCEEDS to the "
            "expensive audit under a recorded sign-off (reviewer=%s, category=%s): %s",
            strategy_name, gap, signoff.reviewer, signoff.limitation_category, signoff.reason,
        )

    return kept, results, stopped, signoffs


def _training_signal_providers(
    symbols: list[str],
    raw_data: dict[tuple[str, str], "pd.DataFrame"],
    holdout_ids: dict[tuple[str, str], str],
    holdout_registry: HoldoutRegistry,
):
    """Build the two closures the distinctness gate reads training-window
    signals through - both cut to the training window via
    ``HoldoutRegistry.training_only()``, the only path either one touches
    raw_data, and never a holdout evaluation call.

    Returns:
        ``(signals_provider, calendar_provider)`` where
        ``signals_provider(name, symbol)`` returns a
        ``["entry_date", "trade_return"]`` frame of that strategy's
        training-window trades (or None if it can't be run / has no trades),
        and ``calendar_provider(symbol)`` returns every training-window
        trading day for that symbol.
    """
    from strategies.factory import DAILY_CONTEXT_KWARG

    def signals_provider(name: str, symbol: str):
        timeframe, _ = audit_window(name)
        holdout_id = holdout_ids.get((symbol, timeframe))
        if holdout_id is None:
            return None
        scoped = dict(raw_data)
        scoped[(symbol, timeframe)] = holdout_registry.training_only(
            raw_data[(symbol, timeframe)], holdout_id,
        )
        if name in DAILY_CONTEXT_KWARG:
            context_symbol = "INDIAVIX" if DAILY_CONTEXT_KWARG[name] == "vix_df" else symbol
            context_holdout_id = holdout_ids.get((context_symbol, "1d"))
            if context_holdout_id is None:
                return None
            scoped[(context_symbol, "1d")] = holdout_registry.training_only(
                raw_data[(context_symbol, "1d")], context_holdout_id,
            )
        try:
            result = run_strategy(name, symbol, timeframe, scoped)
        except ValueError:
            # Training window shorter than the strategy's own warm-up - a
            # "can't produce signals" case, handled by the gate as
            # CANNOT_DETERMINE, not a crash.
            return None
        trades = result.trades_dataframe()
        if trades.empty:
            return None
        return pd.DataFrame({
            "entry_date": pd.to_datetime(trades["entry_time"]),
            "trade_return": trades["r_multiple"].astype(float),
        })

    def calendar_provider(symbol: str) -> "pd.Series":
        frames = []
        for (a_symbol, a_timeframe), holdout_id in holdout_ids.items():
            if a_symbol != symbol:
                continue
            training_df = holdout_registry.training_only(
                raw_data[(a_symbol, a_timeframe)], holdout_id,
            )
            frames.append(pd.to_datetime(training_df["timestamp"]))
        if not frames:
            return pd.Series([], dtype="datetime64[ns]")
        return pd.concat(frames, ignore_index=True)

    return signals_provider, calendar_provider


def _apply_distinctness_gate(
    to_audit: list[str],
    symbols: list[str],
    raw_data: dict[tuple[str, str], "pd.DataFrame"],
    holdout_ids: dict[tuple[str, str], str],
    holdout_registry: HoldoutRegistry,
    policy: DistinctnessPolicy,
    hypotheses_dir: Path,
    trial_registry: TrialRegistry,
    campaign_id: str,
) -> tuple[list[str], list[DistinctnessResult], dict[str, str]]:
    """Screen every candidate about to be audited against its pre-registered
    hypothesis card, and drop the ones that are a retune of an
    already-tested strategy family.

    QUALITATIVE-FIRST (Decision - Epoch C Strategy Distinctness): the
    reviewer-signed card verdict is decisive; the signal-overlap
    permutation test only corroborates (extreme observed overlap
    contradicts a distinct claim and blocks). CANNOT_DETERMINE blocks -
    there is no automatic override. A missing card, a hash mismatch, an
    unknown predecessor, or any internal error all fail closed (block).

    A blocked candidate is dropped from ``to_audit``, recorded as one
    ``ABANDONED_IDEA`` trial (``outcome="DISTINCTNESS_REJECTED"``) - never a
    ``STRATEGY_EVALUATION`` trial, and no Evidence Database run - exactly the
    Power/MDE gate's contract. A candidate whose card loads is also recorded
    as a ``HYPOTHESIS_CREATION`` trial referencing the card by path + hash
    (the minimal lineage mechanism; no Evidence DB schema change).

    Returns:
        ``(kept, results, rejected)`` - the filtered audit list, every
        DistinctnessResult produced (blocked and proceeded alike), and
        ``{strategy_name: reason}`` for the blocked ones.
    """
    from strategies.factory import available_strategies

    registered = set(available_strategies())
    signals_provider, calendar_provider = _training_signal_providers(
        symbols, raw_data, holdout_ids, holdout_registry,
    )

    kept: list[str] = []
    results: list[DistinctnessResult] = []
    rejected: dict[str, str] = {}

    def _already_recorded(trial_type: TrialType, strategy_name: str, *, outcome: str | None = None) -> bool:
        """Resume-safety: a blocked candidate has no classification, so it
        re-enters `to_audit` on every `--resume` of this campaign_id. The
        gate is deterministic, so re-recording its HYPOTHESIS_CREATION /
        DISTINCTNESS_REJECTED trial would only inflate that strategy's
        n_trials (the multiple-testing / DSR penalty) for nothing."""
        prior = trial_registry.fetch_trials(trial_type, strategy_name=strategy_name, campaign_id=campaign_id)
        if outcome is not None and not prior.empty:
            prior = prior[prior["outcome"] == outcome]
        return not prior.empty

    def _block(strategy_name: str, reason: str) -> None:
        rejected[strategy_name] = reason
        logger.warning("Distinctness gate blocked %s before the expensive audit: %s", strategy_name, reason)
        if _already_recorded(TrialType.ABANDONED_IDEA, strategy_name, outcome=DISTINCTNESS_REJECTED):
            return
        trial_registry.record_trial(
            TrialType.ABANDONED_IDEA,
            strategy_name=strategy_name,
            outcome=DISTINCTNESS_REJECTED,
            notes=reason,
            policy_version=policy.policy_version,
            campaign_id=campaign_id,
        )

    for strategy_name in to_audit:
        card_path = Path(hypotheses_dir) / f"{strategy_name}_{campaign_id}.yaml"
        try:
            card = load_hypothesis_card(card_path)
        except FileNotFoundError:
            _block(
                strategy_name,
                f"no hypothesis card registered at {card_path} - the distinctness gate is "
                "mandatory for Epoch C; a candidate cannot be audited without one.",
            )
            continue
        except ValueError as exc:
            _block(strategy_name, f"invalid hypothesis card {card_path.name}: {exc}")
            continue

        # The card loaded and hash-verified: record the lineage trial (once
        # per campaign_id - a resume must not re-record it).
        if not _already_recorded(TrialType.HYPOTHESIS_CREATION, strategy_name):
            trial_registry.record_trial(
                TrialType.HYPOTHESIS_CREATION,
                strategy_name=strategy_name,
                hypothesis=str(card_path),
                outcome=card.overall_verdict,
                notes=f"content_hash={card.content_hash}; reviewer={card.reviewer}",
                policy_version=policy.policy_version,
                campaign_id=campaign_id,
            )

        unknown = [p.name for p in card.predecessors if p.name not in registered]
        if unknown:
            _block(
                strategy_name,
                f"hypothesis card names predecessor(s) not in the strategy registry: {unknown} - "
                "cannot compare against a strategy that does not exist.",
            )
            continue

        try:
            result = screen_distinctness(
                strategy_name, symbols, card, policy,
                signals_provider=signals_provider,
                calendar_provider=calendar_provider,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed, never abort the campaign
            _block(
                strategy_name,
                f"distinctness gate raised {type(exc).__name__}: {exc} - failing closed.",
            )
            continue

        results.append(result)
        if result.decision == "BLOCK":
            _block(strategy_name, result.reason)
        else:
            kept.append(strategy_name)

    return kept, results, rejected


LOOKAHEAD_PROBE_FAILED = "LOOKAHEAD_PROBE_FAILED"
LOOKAHEAD_PROBE_UNCOVERED = "LOOKAHEAD_PROBE_UNCOVERED"
LOOKAHEAD_KNOWN_UNCOVERED = "LOOKAHEAD_PROBE=KNOWN_UNCOVERED"


@dataclass(frozen=True)
class LookaheadSignoffRecord:
    """One accepted look-ahead probe authorization, recorded in campaign
    provenance (Decision - Validator Lookahead Defense.md 3D)."""

    strategy_name: str
    campaign: str
    reviewer: str
    signed_at: str
    reason: str
    accepted_outcome: str
    strategy_code_identity: str
    probe_policy_version: str
    acknowledged_lookahead_risk: bool
    observed_status: str
    signoff_path: str


def _apply_lookahead_probe(
    to_audit: list[str],
    symbols: list[str],
    raw_data: dict[tuple[str, str], "pd.DataFrame"],
    holdout_ids: dict[tuple[str, str], str],
    holdout_registry: HoldoutRegistry,
    trial_registry: TrialRegistry,
    campaign_id: str,
    lookahead_signoffs_dir: Path,
    *,
    n_cut_points: int = 100,
    n_stratified: int = 20,
) -> tuple[list[str], list[dict], dict[str, str], dict[str, str], list[LookaheadSignoffRecord]]:
    """Adversarial strategy-side look-ahead gate — the FIRST cheap pre-audit
    check (Decision - Validator Lookahead Defense.md; CEO directive
    2026-08-30 "INOS validator hardening").

    For every candidate about to be audited, on **training-window data only**
    (``HoldoutRegistry.training_only`` — never a holdout), re-run
    ``precompute()`` + ``generate_signal()`` (and ``manage_position()`` where
    applicable) on a clean frame and on frames whose rows strictly after each
    of ``n_cut_points`` deterministic cut points (~``n_stratified`` at
    structurally important locations) are perturbed five ways, and require the
    decision at ``t`` to be bit-for-bit identical.

    Fail-closed contract — **anything that is not a PASS blocks**, unless a
    valid ``LookaheadSignoff`` (``research/lookahead_signoff.py``) authorises
    that exact non-PASS outcome:

    * **FAIL** / **ERROR** on any symbol → dropped from ``to_audit``, one
      ``ABANDONED_IDEA``/``LOOKAHEAD_PROBE_FAILED`` trial, no Evidence DB run.
    * **UNCOVERED** on every symbol (no holdout / build error / window shorter
      than warm-up) → ``ABANDONED_IDEA``/``LOOKAHEAD_PROBE_UNCOVERED`` trial,
      no Evidence DB run. Causality could not be established ⇒ not admitted.
    * A **valid signed authorization** → the candidate proceeds and the
      authorization is recorded on ``SelectionResult.lookahead_signoffs``.
    * Every exercised symbol **PASS** → proceeds.

    Returns ``(kept, probe_summaries, rejected, uncovered, signoffs)``.
    """
    from research.lookahead_signoff import load_lookahead_signoff, strategy_code_identity
    from research.validation.lookahead_probe import PROBE_POLICY_VERSION, probe_strategy
    from strategies.factory import DAILY_CONTEXT_KWARG

    kept: list[str] = []
    summaries: list[dict] = []
    rejected: dict[str, str] = {}
    uncovered: dict[str, str] = {}
    signoffs: list[LookaheadSignoffRecord] = []

    def _already_recorded(strategy_name: str, outcome: str) -> bool:
        prior = trial_registry.fetch_trials(
            TrialType.ABANDONED_IDEA, strategy_name=strategy_name, campaign_id=campaign_id,
        )
        if not prior.empty:
            prior = prior[prior["outcome"] == outcome]
        return not prior.empty

    def _accepting_signoff(strategy_name: str, observed_status: str) -> LookaheadSignoffRecord | None:
        """Return a recordable authorization iff a valid, matching sign-off
        exists for this (strategy, campaign) that accepts ``observed_status``."""
        path = Path(lookahead_signoffs_dir) / f"{strategy_name}_{campaign_id}.yaml"
        try:
            so = load_lookahead_signoff(path)
        except FileNotFoundError:
            return None
        except ValueError as exc:
            logger.warning("Look-ahead sign-off for %s is invalid, treating as absent: %s",
                           strategy_name, exc)
            return None
        if so.strategy_name != strategy_name or so.campaign != campaign_id:
            logger.warning("Look-ahead sign-off %s names %s/%s, not %s/%s — ignored.",
                           path, so.strategy_name, so.campaign, strategy_name, campaign_id)
            return None
        if so.probe_policy_version != PROBE_POLICY_VERSION:
            logger.warning("Look-ahead sign-off %s was granted against probe policy v%s, "
                           "this run uses v%s — ignored.", path, so.probe_policy_version,
                           PROBE_POLICY_VERSION)
            return None
        current_identity = strategy_code_identity(strategy_name)
        if so.strategy_code_identity != current_identity:
            logger.warning("Look-ahead sign-off %s recorded strategy code identity %s, current is "
                           "%s — the strategy changed since it was authorised; ignored.",
                           path, so.strategy_code_identity, current_identity)
            return None
        if so.accepted_outcome != observed_status:
            logger.warning("Look-ahead sign-off %s accepts %s, but the probe returned %s — ignored.",
                           path, so.accepted_outcome, observed_status)
            return None
        return LookaheadSignoffRecord(
            strategy_name=so.strategy_name, campaign=so.campaign, reviewer=so.reviewer,
            signed_at=so.signed_at, reason=so.reason, accepted_outcome=so.accepted_outcome,
            strategy_code_identity=so.strategy_code_identity,
            probe_policy_version=so.probe_policy_version,
            acknowledged_lookahead_risk=True, observed_status=observed_status,
            signoff_path=str(path),
        )

    def _block(strategy_name: str, reason: str, outcome: str) -> None:
        rejected[strategy_name] = reason
        logger.warning("Look-ahead probe blocked %s before any downstream gate: %s",
                       strategy_name, reason)
        if _already_recorded(strategy_name, outcome):
            return
        trial_registry.record_trial(
            TrialType.ABANDONED_IDEA, strategy_name=strategy_name,
            outcome=outcome, notes=reason, campaign_id=campaign_id,
        )

    def _resolve(strategy_name: str, observed_status: str, reason: str, outcome: str) -> None:
        """Non-PASS outcome: block unless a valid signed authorization covers it."""
        rec = _accepting_signoff(strategy_name, observed_status)
        if rec is not None:
            signoffs.append(rec)
            kept.append(strategy_name)
            logger.warning("Look-ahead probe: %s returned %s but proceeds under signed "
                           "authorization %s (reviewer %s).", strategy_name, observed_status,
                           rec.signoff_path, rec.reviewer)
            return
        _block(strategy_name, reason, outcome)

    for strategy_name in to_audit:
        timeframe, _ = audit_window(strategy_name)
        needs_context = strategy_name in DAILY_CONTEXT_KWARG
        context_is_vix = needs_context and DAILY_CONTEXT_KWARG[strategy_name] == "vix_df"

        exercised: list["object"] | None = []
        infra_error: str | None = None
        no_data_reasons: list[str] = []
        for symbol in symbols:
            holdout_id = holdout_ids.get((symbol, timeframe))
            if holdout_id is None:
                no_data_reasons.append(f"{symbol}: no Frozen Holdout for ({symbol}, {timeframe})")
                continue
            try:
                training_df = holdout_registry.training_only(
                    raw_data[(symbol, timeframe)], holdout_id,
                )
                context_df = None
                if needs_context:
                    context_symbol = "INDIAVIX" if context_is_vix else symbol
                    ctx_hid = holdout_ids.get((context_symbol, "1d"))
                    if ctx_hid is None:
                        no_data_reasons.append(f"{symbol}: no context holdout for ({context_symbol}, 1d)")
                        continue
                    context_df = holdout_registry.training_only(
                        raw_data[(context_symbol, "1d")], ctx_hid,
                    )
                result = probe_strategy(
                    strategy_name, symbol, timeframe, training_df,
                    context_df=context_df, n_cut_points=n_cut_points, n_stratified=n_stratified,
                )
            except Exception as exc:  # noqa: BLE001 - infra error -> fail closed
                infra_error = (f"look-ahead probe raised {type(exc).__name__}: {exc} "
                               f"(symbol {symbol}) - failing closed.")
                exercised = None
                break
            summaries.append(result.summary())
            if result.status in ("PASS", "FAIL", "ERROR"):
                exercised.append(result)
            else:  # UNCOVERED (short window etc.)
                no_data_reasons.append(f"{symbol}: {result.reason}")

        if exercised is None:                       # infra error mid-probe
            _resolve(strategy_name, "ERROR", infra_error or "look-ahead probe infra error",
                     LOOKAHEAD_PROBE_FAILED)
            continue
        if not exercised:                           # nothing testable on any symbol
            reason = "; ".join(no_data_reasons) or "no symbol was probeable"
            uncovered[strategy_name] = reason
            _resolve(strategy_name, "UNCOVERED",
                     f"look-ahead probe could not establish decision causality: {reason}",
                     LOOKAHEAD_PROBE_UNCOVERED)
            continue
        bad = [r for r in exercised if r.status in ("FAIL", "ERROR")]
        if bad:
            _resolve(strategy_name, bad[0].status,
                     "; ".join(f"{r.symbol}: {r.status}: {r.reason}" for r in bad),
                     LOOKAHEAD_PROBE_FAILED)
        else:
            kept.append(strategy_name)

    return kept, summaries, rejected, uncovered, signoffs


def _holdout_scope(
    symbols: list[str], timeframes: list[str], auditable: list[str],
) -> list[tuple[str, str, int]]:
    """Every (symbol, timeframe, days) this campaign must register a holdout for.

    The union of the requested ``symbols x timeframes`` and every in-campaign
    dataset the audited strategies actually fetch - each strategy picks its
    own timeframe via audit_window(), independently of what the caller asked
    for, and dual-timeframe strategies also pull daily context. Out-of-campaign
    context symbols (INDIAVIX) are excluded: they are filter inputs, not
    instruments this campaign selects on.

    Args:
        symbols: The campaign's instruments.
        timeframes: The timeframes explicitly requested.
        auditable: The strategies that will actually be audited.

    Returns:
        ``(symbol, timeframe, days)`` triples, deduplicated, first occurrence
        winning.
    """
    scope: dict[tuple[str, str], int] = {
        (symbol, timeframe): _history_days(timeframe)
        for symbol in symbols for timeframe in timeframes
    }
    for strategy_name in auditable:
        timeframe, days = audit_window(strategy_name)
        for symbol, dataset_timeframe, dataset_days in required_datasets(
            strategy_name, symbols, timeframe, days
        ):
            if symbol in set(symbols):
                scope.setdefault((symbol, dataset_timeframe), dataset_days)
    return [(symbol, timeframe, days) for (symbol, timeframe), days in scope.items()]


@dataclass
class CampaignReport:
    """What one finalize_campaign() call produced.

    dsr_by_strategy is a selection-phase (training-window) number, corrected
    for selection bias - not an out-of-sample result. holdout_classifications
    is the actual out-of-sample result: finalize_campaign() unlocks the
    campaign's holdouts, deflates the training-phase Sharpe ratios, and then
    re-runs every surviving (non-REMOVE) strategy against the now-revealed
    holdout window via HoldoutRegistry.evaluate_against_holdout. The two are
    kept in separate fields and never combined into one "final" verdict here.
    """

    unlocked_holdout_ids: list[str]
    selection_bias_summary: SelectionBiasSummary
    dsr_by_strategy: dict[str, float]
    winners_curse_note: str
    deployment_protocol: DeploymentProtocol
    #: Who authorized this finalize call and why - stamped into the written
    #: campaign report.
    authorized_by: str
    reason: str
    #: Every surviving (non-REMOVE) strategy's holdout-phase classification.
    #: Never merged back into selection.classifications - the training-phase
    #: verdict stays exactly what selection produced; see the module's
    #: "never influence strategy selection" design decision.
    holdout_classifications: list[ClassificationResult] = field(default_factory=list)
    #: The holdout_ids this call actually evaluated something against - the
    #: ones mark_evaluated() was called for. Deliberately separate from
    #: unlocked_holdout_ids, which is populated by the unlock loop whether or
    #: not any evaluation afterwards succeeded: "unlocked" and "evaluated" are
    #: different events, and a report that conflates them would claim
    #: out-of-sample results exist for a holdout that was merely spent.
    evaluated_holdout_ids: list[str] = field(default_factory=list)
    #: strategy_name -> why its holdout evaluation could not complete.
    skipped_holdout_evaluation: dict[str, str] = field(default_factory=dict)
    #: Where the campaign-level markdown summary was written.
    campaign_report_path: Path | None = None
    #: strategy_name -> why no DSR could be computed for it. Keeps "we tried
    #: and could not" distinguishable from "nothing to report" in the report
    #: data itself, not only in the logs.
    skipped_dsr: dict[str, str] = field(default_factory=dict)
    #: Option C (Decision - Epoch C DSR Trial-Scoping Review.md): dsr_by_strategy
    #: above stays the diagnostic, scoped to this campaign's own trials only,
    #: exactly as before this field existed. program_dsr_by_strategy is the
    #: governing number - the same strategies, deflated against a pool of
    #: every campaign's deduplicated trial history instead of just this one,
    #: so splitting research across more campaigns can never make the
    #: correction easier. Never merged into dsr_by_strategy; always reported
    #: alongside it.
    program_dsr_by_strategy: dict[str, float] = field(default_factory=dict)
    #: Mirrors skipped_dsr, for the program-level computation.
    skipped_program_dsr: dict[str, str] = field(default_factory=dict)
    #: The exact program-level population size DSR was deflated against -
    #: "make the trial population explicit" (CEO directive). Sums every
    #: non-NOT_AUDITABLE strategy's deduplicated trial count across the
    #: whole registry, not just this campaign's roster.
    program_pooled_n_trials: int = 0
    #: The deduplicated Sharpe ratios that population's variance term was
    #: estimated from - exposed raw (not just its count) so the pool itself
    #: is auditable, not just asserted.
    program_pooled_sharpe_ratios: list[float] = field(default_factory=list)


def finalize_campaign(
    selection: SelectionResult,
    *,
    authorized_by: str,
    reason: str,
    trial_registry: TrialRegistry | None = None,
    holdout_registry: HoldoutRegistry | None = None,
    evidence_db: EvidenceDatabase | None = None,
    reports_base_dir=None,
) -> CampaignReport:
    """Steps 4-7 of the Epoch B protocol: unlock every holdout registered
    during selection, compute each finalist strategy's Deflated Sharpe
    Ratio, evaluate every surviving strategy against the now-unlocked
    holdout, and confirm a deployment protocol is loaded.

    Every fail-closed check runs BEFORE the unlock loop, never after: Gate 0
    must be passing for the window the surviving strategies will read, and no
    holdout this call would touch may already be evaluated. Unlocking is
    irreversible (unlock_holdout() has no re-lock), so a check that fired
    afterwards - per-strategy, inside the evaluation loop - would leave every
    campaign holdout permanently unlocked with nothing evaluated.

    Unlocks the holdouts (making HoldoutRegistry.evaluate_against_holdout
    usable), deflates the Sharpe ratios the training-only selection phase
    produced, and then - the step this function used to leave undone -
    re-runs audit_strategy() in holdout mode for every surviving (non-REMOVE)
    strategy, so the reserved window actually gets looked at. Each holdout is
    marked evaluated (HoldoutRegistry.mark_evaluated) exactly once per
    finalize call, never per strategy: several strategies can share one
    (symbol, timeframe) holdout. The holdout-phase classifications are kept
    entirely separate from selection.classifications - nothing here mutates
    or feeds back into the training-phase verdicts.

    Call only after selection is genuinely frozen - unlock_holdout() has no
    corresponding re-lock. Idempotent per holdout (unlock_holdout() already
    is), so a retried finalize after a partial failure is safe - except that
    a holdout's evaluation itself is a true one-time event: a second
    finalize_campaign() call touching an already-evaluated holdout raises
    (HoldoutRegistry.mark_evaluated's guarantee), rather than silently
    re-evaluating it.

    DSR is computed the way Bailey & Lopez de Prado (2014) define it: the
    variance term is the spread of Sharpe ratios *across the trials the
    winner was selected from*, which here is every strategy this campaign
    audited - not repeated runs of one strategy. Pooling per-strategy was
    what made dsr_by_strategy empty on every first-ever campaign, since one
    campaign produces exactly one run per strategy and a single value has no
    variance. n_trials is the total trial count across those strategies,
    which errs high (it includes their trials from earlier campaigns) and so
    errs toward a harder significance bar, never an easier one.

    Args:
        selection: A prior run_selection() call's result.
        authorized_by: Who is authorizing every unlock in this call.
        reason: Why - passed to every unlock_holdout() call verbatim.
        trial_registry: Where every trial in this campaign is recorded.
            Defaults to a TrialRegistry against the shared database.
        holdout_registry: Where the holdouts from selection.holdout_ids live.
            Defaults to a HoldoutRegistry against the shared database.
        evidence_db: Source of each finalist's achieved Sharpe ratios.
            Defaults to an EvidenceDatabase against the shared database.
        reports_base_dir: Where each surviving strategy's holdout-evaluation
            report is written. Defaults to research/audit/reporter.py's own
            DEFAULT_REPORTS_BASE_DIR when not given - but that default
            applies ONLY to report writing. The raw, caller-supplied value
            (None unless a caller overrides it) is what's forwarded into
            this function's own direct require_gate0() call and into every
            audit_strategy(reports_base_dir=...) call in the holdout
            evaluation loop below (which forwards it unchanged into its own
            require_gate0() call) - require_gate0 needs a *different*
            default (research/gate0_consumer.py's own
            DEFAULT_GATE0_REPORTS_DIR) than the audit report tree, and must
            still see None (to fall through to its own default) rather than
            silently inheriting this function's report-writing default.

    Returns:
        Every unlocked holdout_id, every holdout_id actually evaluated
        (the two are separate fields on purpose - unlocking is not
        evaluating). unlocked_holdout_ids is scoped to holdout_ids_to_touch -
        the holdouts surviving strategies will actually read - not every
        holdout_id selection.holdout_ids ever registered, so a REMOVE'd
        candidate's holdout is never spent for zero benefit. Also: the
        campaign-wide selection bias summary, each
        finalist's DSR (only for strategies whose trials carry a real
        run_key - see fetch_dsr_inputs), a reason per strategy that could
        not be deflated, the Winner's Curse note to quote alongside any
        headline result, the loaded deployment protocol, every surviving
        (non-REMOVE) strategy's holdout classification, which strategies'
        holdout evaluation could not complete and why, and the path to a
        written campaign-level report summarizing all of it. Holdout
        evaluation happens exactly once per holdout_id
        (HoldoutRegistry.mark_evaluated enforces this) and never mutates
        selection.classifications - the training-phase verdict stays
        exactly what selection produced.

    Raises:
        RuntimeError: If Gate 0 has not passed for the window the surviving
            strategies are about to read, or if any holdout this call would
            touch was already evaluated. Checked before a single holdout is
            unlocked, so a refusal leaves every holdout locked rather than
            spent.
        FileNotFoundError: If no deployment protocol YAML can be loaded.
            Also checked before any holdout is unlocked.
    """
    # Fix A: same raw-vs-resolved split as run_selection() (see its own
    # comment). The raw value is routed into this function's own
    # require_gate0() call below and into every audit_strategy(reports_base_dir=...)
    # call in the holdout evaluation loop; only write_report()/
    # _write_campaign_report() get the resolved (audit-default-substituted)
    # value.
    gate0_reports_base_dir = reports_base_dir
    reports_base_dir = reports_base_dir if reports_base_dir is not None else DEFAULT_REPORTS_BASE_DIR
    # Same live-module-attribute read as run_selection() (see its own
    # comment above) - a bare class default binds once at import time, so
    # a test's monkeypatch on the module constant would never reach it.
    trial_registry = (
        trial_registry if trial_registry is not None
        else TrialRegistry(db_path=trial_registry_module.DEFAULT_TRIAL_DB_PATH)
    )
    holdout_registry = (
        holdout_registry if holdout_registry is not None
        else HoldoutRegistry(db_path=holdout_module.DEFAULT_HOLDOUT_DB_PATH)
    )
    evidence_db = (
        evidence_db if evidence_db is not None
        else EvidenceDatabase(db_path=evidence_db_module.DEFAULT_EVIDENCE_DB_PATH)
    )

    # Steps 5-6's scope, worked out BEFORE anything irreversible happens:
    # which strategies survived selection, which holdout_ids their holdout-mode
    # audits will actually reveal, and which window they will read. KEEP,
    # REWRITE, and RESEARCH all "survived" selection - matches this project's
    # own Phase 1 convention where RESEARCH-verdict strategies were treated as
    # inconclusive-not-rejected, never REMOVE. Nothing here touches
    # selection.classifications: the training-phase verdict stays exactly what
    # selection produced.
    #
    # The holdout_ids a strategy touches are not just its primary (symbol,
    # audit_window timeframe) pair, but also any daily-context pair
    # required_datasets() adds (e.g. expiry_orb/nr7's own daily bars, via
    # DAILY_CONTEXT_KWARG) - required_datasets is the exact same source
    # _restrict_to_holdout consults key-for-key to decide what to reveal, and
    # the same source _holdout_scope already uses to decide what to register a
    # holdout for. A context holdout that gets revealed must not be able to
    # slip past mark_evaluated just because it wasn't the strategy's primary
    # pair.
    surviving = [c for c in selection.classifications if c.verdict != "REMOVE"]

    strategy_holdout_ids: dict[str, set[str]] = {}
    holdout_ids_to_touch: set[str] = set()
    holdout_history_days: dict[str, int] = {}
    for classification in surviving:
        strategy_name = classification.strategy_name
        timeframe, days = audit_window(strategy_name)
        touched: set[str] = set()
        for symbol, dataset_timeframe, dataset_days in required_datasets(
            strategy_name, selection.symbols, timeframe, days
        ):
            if (symbol, dataset_timeframe) in selection.holdout_ids:
                touched.add(selection.holdout_ids[(symbol, dataset_timeframe)])
            holdout_history_days[dataset_timeframe] = max(
                holdout_history_days.get(dataset_timeframe, 0), dataset_days,
            )
        strategy_holdout_ids[strategy_name] = touched
        holdout_ids_to_touch.update(touched)

    # Gate 0 pre-flight, deliberately BEFORE the unlock loop. Every
    # holdout-mode audit_strategy() call below already re-checks Gate 0 and
    # fails closed - but by then every campaign holdout has been unlocked, and
    # unlock_holdout() has no re-lock. A Gate 0 refusal discovered per-strategy
    # therefore lands every strategy in skipped_holdout_evaluation with the
    # holdouts already spent for nothing. That is not hypothetical: Gate 0
    # currently returns FAIL on the real warehouse (a disclosed, pre-existing
    # DATA_001 finding), so the first real finalize call would hit exactly
    # this. Checking the same condition up front - including the same window
    # the surviving strategies are about to read, since a window mismatch
    # strands holdouts identically - aborts finalize_campaign() entirely
    # instead, with every holdout still locked. Raises RuntimeError, uncaught
    # here on purpose.
    require_gate0(reports_base_dir=gate0_reports_base_dir, expected_history_days=holdout_history_days)

    # A genuine pre-flight check too, per this function's own "every
    # fail-closed check runs BEFORE the unlock loop" rule - not a step-7
    # confirmation performed after every holdout is already unlocked and
    # evaluated. A missing/malformed protocol file discovered that late would
    # leave real holdout evidence safely recorded (mark_evaluated() below is
    # atomic per strategy) but no campaign report ever written, and an
    # uncaught FileNotFoundError surfacing well past the point where anything
    # could still be aborted cleanly.
    protocol = load_deployment_protocol(latest_deployment_protocol_path())

    # Preventive, not detected-after-the-fact: if ANY holdout this call would
    # touch was already evaluated (e.g. a second, separate finalize_campaign()
    # call on the same selection), raise here - before a single holdout is
    # unlocked or a single holdout-mode audit_strategy call executes, let alone
    # writes a report or ingests evidence. mark_evaluated() below still
    # enforces "exactly once" too, but only this upfront check keeps a repeat
    # call from re-exposing the holdout data to every survivor first and
    # raising only once it's already done all of that.
    already_evaluated = sorted(
        holdout_id for holdout_id in holdout_ids_to_touch
        if holdout_registry.metadata(holdout_id)["evaluated_at"] is not None
    )
    if already_evaluated:
        raise RuntimeError(
            f"Holdout(s) {already_evaluated} were already evaluated. Holdout "
            "evaluation happens exactly once - refusing to re-run any "
            "strategy's holdout audit for this selection."
        )

    unlocked = []
    for holdout_id in sorted(holdout_ids_to_touch):
        holdout_registry.unlock_holdout(holdout_id, authorized_by=authorized_by, reason=reason)
        unlocked.append(holdout_id)

    # Scoped to this campaign's own trials - not every trial ever recorded
    # for these strategies across this project's history (interrupted
    # re-runs and unrelated earlier campaigns included). selection.campaign_id
    # is None only for SelectionResult objects predating this field (old
    # test fixtures), which falls back to the old, fully-pooled behavior -
    # see fetch_selection_bias_summary/fetch_dsr_inputs's own docstrings.
    bias_summary = fetch_selection_bias_summary(trial_registry, campaign_id=selection.campaign_id)

    per_strategy = {
        classification.strategy_name: fetch_dsr_inputs(
            classification.strategy_name, trial_registry, evidence_db,
            campaign_id=selection.campaign_id,
        )
        for classification in selection.classifications
    }
    # The trials the winner was selected from: every Sharpe ratio this
    # campaign's strategies achieved, pooled. See the docstring - this, not a
    # per-strategy pool, is what DSR's variance term means.
    pooled_sharpe_ratios = [
        value for inputs in per_strategy.values() for value in inputs.achieved_sharpe_ratios
    ]
    pooled_n_trials = sum(inputs.n_trials for inputs in per_strategy.values())

    dsr_by_strategy: dict[str, float] = {}
    skipped_dsr: dict[str, str] = {}

    def _skip(strategy_name: str, why: str) -> None:
        logger.warning("No DSR for %s: %s", strategy_name, why)
        skipped_dsr[strategy_name] = why

    for strategy_name, dsr_inputs in per_strategy.items():
        if len(pooled_sharpe_ratios) < 2 or pooled_n_trials < 2:
            _skip(
                strategy_name,
                f"the campaign pooled only {len(pooled_sharpe_ratios)} Sharpe ratio(s) across "
                f"{pooled_n_trials} trial(s); DSR needs at least 2 to estimate the spread the "
                "Winner's Curse correction is based on.",
            )
            continue
        if dsr_inputs.best_sharpe_ratio is None or dsr_inputs.best_sharpe_run_key is None:
            _skip(
                strategy_name,
                "no trial for it resolves to an Evidence Database run carrying a 'sharpe' "
                "metric (check the trial's run_key linkage).",
            )
            continue
        runs = evidence_db.fetch_runs(strategy=strategy_name)
        matching_run = runs[runs["run_key"] == dsr_inputs.best_sharpe_run_key]
        if matching_run.empty:
            _skip(
                strategy_name,
                f"best_sharpe_run_key {dsr_inputs.best_sharpe_run_key!r} does not resolve to a "
                "real run row.",
            )
            continue
        trade_count = matching_run.iloc[0]["sample_size_trade_count"]
        if pd.isna(trade_count):
            _skip(
                strategy_name,
                f"run {dsr_inputs.best_sharpe_run_key!r} has no sample_size_trade_count, so the "
                "Sharpe ratio's n_observations is unknown.",
            )
            continue
        n_observations = int(trade_count)
        if n_observations < 2:
            _skip(
                strategy_name,
                f"run {dsr_inputs.best_sharpe_run_key!r} has only {n_observations} trade(s); a "
                "Sharpe ratio's distribution is undefined below 2 observations.",
            )
            continue
        dsr_by_strategy[strategy_name] = deflated_sharpe_ratio(
            replace(dsr_inputs, n_trials=pooled_n_trials, achieved_sharpe_ratios=pooled_sharpe_ratios),
            n_observations,
        )

    # Option C (Decision - Epoch C DSR Trial-Scoping Review.md): a second,
    # separately-computed pool - every non-NOT_AUDITABLE strategy's entire
    # deduplicated trial history, across every campaign this registry has
    # ever recorded, not just this one. Deliberately does not touch or reuse
    # `per_strategy`/`pooled_sharpe_ratios`/`pooled_n_trials`/`dsr_by_strategy`
    # above - dsr_by_strategy (the diagnostic) must remain byte-identical to
    # its pre-existing behavior regardless of what this block does.
    all_trials = trial_registry.fetch_trials()
    non_holdout_trials = all_trials[all_trials["trial_type"] != TrialType.HOLDOUT_EVALUATION.value]
    program_strategy_names = sorted(set(non_holdout_trials["strategy_name"].dropna()) - NOT_AUDITABLE)
    per_strategy_program = {
        name: fetch_program_dsr_inputs(name, trial_registry, evidence_db) for name in program_strategy_names
    }
    program_pooled_sharpe_ratios = [
        value for inputs in per_strategy_program.values() for value in inputs.achieved_sharpe_ratios
    ]
    program_pooled_n_trials = sum(inputs.n_trials for inputs in per_strategy_program.values())

    program_dsr_by_strategy: dict[str, float] = {}
    skipped_program_dsr: dict[str, str] = {}

    def _skip_program(strategy_name: str, why: str) -> None:
        logger.warning("No program-level DSR for %s: %s", strategy_name, why)
        skipped_program_dsr[strategy_name] = why

    for strategy_name in per_strategy:  # same strategies this campaign reports on, not every program_strategy_names entry
        dsr_inputs = per_strategy_program.get(strategy_name)
        if dsr_inputs is None:
            _skip_program(strategy_name, "excluded from the program-level pool (e.g. NOT_AUDITABLE).")
            continue
        if len(program_pooled_sharpe_ratios) < 2 or program_pooled_n_trials < 2:
            _skip_program(
                strategy_name,
                f"the program pooled only {len(program_pooled_sharpe_ratios)} Sharpe ratio(s) across "
                f"{program_pooled_n_trials} trial(s); DSR needs at least 2 to estimate the spread the "
                "Winner's Curse correction is based on.",
            )
            continue
        if dsr_inputs.best_sharpe_ratio is None or dsr_inputs.best_sharpe_run_key is None:
            _skip_program(
                strategy_name,
                "no trial for it resolves to an Evidence Database run carrying a 'sharpe' "
                "metric (check the trial's run_key linkage).",
            )
            continue
        runs = evidence_db.fetch_runs(strategy=strategy_name)
        matching_run = runs[runs["run_key"] == dsr_inputs.best_sharpe_run_key]
        if matching_run.empty:
            _skip_program(
                strategy_name,
                f"best_sharpe_run_key {dsr_inputs.best_sharpe_run_key!r} does not resolve to a "
                "real run row.",
            )
            continue
        trade_count = matching_run.iloc[0]["sample_size_trade_count"]
        if pd.isna(trade_count):
            _skip_program(
                strategy_name,
                f"run {dsr_inputs.best_sharpe_run_key!r} has no sample_size_trade_count, so the "
                "Sharpe ratio's n_observations is unknown.",
            )
            continue
        n_observations = int(trade_count)
        if n_observations < 2:
            _skip_program(
                strategy_name,
                f"run {dsr_inputs.best_sharpe_run_key!r} has only {n_observations} trade(s); a "
                "Sharpe ratio's distribution is undefined below 2 observations.",
            )
            continue
        program_dsr_by_strategy[strategy_name] = deflated_sharpe_ratio(
            replace(dsr_inputs, n_trials=program_pooled_n_trials, achieved_sharpe_ratios=program_pooled_sharpe_ratios),
            n_observations,
        )

    # Steps 5-6: reveal the now-unlocked holdout to every surviving
    # (non-REMOVE) strategy scoped out above.
    holdout_classifications: list[ClassificationResult] = []
    skipped_holdout_evaluation: dict[str, str] = {}
    touched_holdout_ids: set[str] = set()

    for classification in surviving:
        strategy_name = classification.strategy_name
        timeframe, days = audit_window(strategy_name)
        holdout_run_id = datetime.now().strftime("%Y-%m-%d_%H%M") + "_holdout"
        try:
            holdout_evidence, holdout_classification = audit_strategy(
                strategy_name, selection.symbols, timeframe, days, selection.policy,
                reports_base_dir=gate0_reports_base_dir, trial_registry=trial_registry,
                run_id=holdout_run_id, holdout_registry=holdout_registry,
                holdout_ids=selection.holdout_ids, holdout_mode="holdout",
            )
        except (HoldoutLockedError, HoldoutNotRegisteredError, RuntimeError,
                ResearchDataUnavailableError, ValueError) as exc:
            logger.error("Holdout evaluation failed for %s: %s", strategy_name, exc)
            skipped_holdout_evaluation[strategy_name] = f"{type(exc).__name__}: {exc}"
            continue

        paths = write_report(holdout_evidence, holdout_classification, base_dir=reports_base_dir, run_id=holdout_run_id)
        actual_run_id = paths["evidence"].parent.name
        recorded_run_key = evidence_db.record_run(
            holdout_evidence, holdout_classification, run_id=actual_run_id,
            source_path=str(paths["evidence"]), campaign_id=campaign_id_for_run_id(actual_run_id),
        )
        if recorded_run_key is None:
            logger.error("Holdout evidence for %s refused by Evidence Database (hash mismatch).", strategy_name)
            skipped_holdout_evaluation[strategy_name] = (
                f"Evidence Database refused holdout evidence at {paths['evidence']} (hash mismatch)."
            )
            continue

        holdout_classifications.append(holdout_classification)

        # Marked immediately, per strategy - not batched into a loop after
        # every survivor finishes. mark_evaluated() must be atomic with THIS
        # strategy's own durable success (report written, evidence recorded),
        # so a later strategy's uncaught exception can never retroactively
        # cost an already-succeeded strategy its "exactly once" guarantee: if
        # write_report/record_run above succeeded, this holdout_id is spent
        # right now, before the loop can reach anything that might fail.
        # "Exactly once" is still per holdout_id, not per strategy - only
        # mark ids this strategy is the first to touch, since
        # mark_evaluated() raises on a second call for the same id (two
        # survivors sharing one holdout both get evaluated against it before
        # it's marked, same as before this fix).
        for holdout_id in sorted(strategy_holdout_ids[strategy_name] - touched_holdout_ids):
            holdout_registry.mark_evaluated(holdout_id, evaluated_by=authorized_by)
        touched_holdout_ids.update(strategy_holdout_ids[strategy_name])

    report = CampaignReport(
        unlocked_holdout_ids=unlocked,
        selection_bias_summary=bias_summary,
        dsr_by_strategy=dsr_by_strategy,
        winners_curse_note=WINNERS_CURSE_NOTE,
        deployment_protocol=protocol,
        authorized_by=authorized_by,
        reason=reason,
        holdout_classifications=holdout_classifications,
        evaluated_holdout_ids=sorted(touched_holdout_ids),
        skipped_holdout_evaluation=skipped_holdout_evaluation,
        skipped_dsr=skipped_dsr,
        program_dsr_by_strategy=program_dsr_by_strategy,
        skipped_program_dsr=skipped_program_dsr,
        program_pooled_n_trials=program_pooled_n_trials,
        program_pooled_sharpe_ratios=program_pooled_sharpe_ratios,
    )
    report.campaign_report_path = _write_campaign_report(report, reports_base_dir)
    return report


def _write_campaign_report(report: CampaignReport, reports_base_dir) -> Path:
    """Write one markdown summary of a finalized campaign - the "generate
    final reports" step. Never overwritten, same idiom as write_report(): a
    collision on the timestamp-based filename appends a numeric suffix
    rather than replacing an existing report.

    Args:
        report: The CampaignReport to render - every field except
            ``campaign_report_path`` itself is already populated by the
            caller (finalize_campaign sets that field to this function's
            return value immediately after).
        reports_base_dir: Where the report is written, under an
            ``epoch_b/`` subdirectory.

    Returns:
        The path the report was written to.
    """
    campaign_dir = Path(reports_base_dir) / "epoch_b"
    campaign_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y-%m-%d_%H%M") + "_campaign"
    path = campaign_dir / f"{run_id}.md"
    suffix = 1
    while path.exists():
        suffix += 1
        path = campaign_dir / f"{run_id}_{suffix}.md"
    path.write_text(_render_campaign_report_markdown(report), encoding="utf-8")
    return path


def _render_campaign_report_markdown(report: CampaignReport) -> str:
    """Render a CampaignReport as the markdown body _write_campaign_report
    writes to disk: DSR (selection-phase, bias-corrected) and holdout
    evaluation results (out-of-sample) are rendered as two clearly separate
    sections - never merged into one table - so a reader can't mistake a
    selection-phase Sharpe-derived number for an out-of-sample result. For the
    same reason, unlocked holdouts and evaluated holdouts get their own
    sections: unlocked_holdout_ids is populated whether or not any evaluation
    afterwards succeeded, so one combined "unlocked and evaluated" list would
    claim out-of-sample evidence exists for holdouts that were only spent.

    Args:
        report: The CampaignReport to render.

    Returns:
        The full markdown document as one string.
    """
    lines = [
        "# Research Epoch B — Campaign Finalize Report", "",
        f"Authorized by: {report.authorized_by} — {report.reason}", "",
        "## Deflated Sharpe Ratios — campaign-scoped (diagnostic)", "",
        "Selection-phase, corrected for selection bias against THIS campaign's own "
        f"trials only ({report.selection_bias_summary.total_trials} pooled). See the "
        "program-level section below for the governing number.",
        "", "| Strategy | DSR |", "|---|---|",
    ]
    for name, dsr in sorted(report.dsr_by_strategy.items()):
        lines.append(f"| {name} | {dsr:.4f} |")
    if report.skipped_dsr:
        lines += ["", "### Campaign-scoped DSR not computed for:", ""]
        lines += [f"- **{name}**: {why}" for name, why in sorted(report.skipped_dsr.items())]
    lines += [
        "", "## Deflated Sharpe Ratios — program-level (GOVERNING)", "",
        "Selection-phase, corrected for selection bias against every campaign this "
        f"research program has ever recorded ({report.program_pooled_n_trials} "
        f"deduplicated trials, {len(report.program_pooled_sharpe_ratios)} distinct Sharpe "
        "ratios pooled) - a new campaign can only add to this population, never reset it. "
        "This is the number research-readiness decisions should read, not the diagnostic above.",
        "", "| Strategy | Program DSR |", "|---|---|",
    ]
    for name, dsr in sorted(report.program_dsr_by_strategy.items()):
        lines.append(f"| {name} | {dsr:.4f} |")
    if report.skipped_program_dsr:
        lines += ["", "### Program-level DSR not computed for:", ""]
        lines += [f"- **{name}**: {why}" for name, why in sorted(report.skipped_program_dsr.items())]
    lines += ["", "## Holdout Evaluation Results", "", "| Strategy | Holdout Verdict |", "|---|---|"]
    for c in report.holdout_classifications:
        lines.append(f"| {c.strategy_name} | {c.verdict} |")
    if report.skipped_holdout_evaluation:
        lines += ["", "### Holdout evaluation not completed for:", ""]
        lines += [f"- **{name}**: {why}" for name, why in sorted(report.skipped_holdout_evaluation.items())]
    lines += [
        "", "## Winner's Curse", "", report.winners_curse_note, "",
        "## Deployment Protocol Loaded", "",
        f"{report.deployment_protocol.protocol_name} v{report.deployment_protocol.protocol_version}", "",
        "## Holdouts Unlocked (irreversible)", "",
    ]
    lines += [f"- `{hid}`" for hid in report.unlocked_holdout_ids] or ["_None._"]
    lines += [
        "", "## Holdouts Evaluated (one-time)", "",
        "Unlocking and evaluating are separate events. A holdout listed under "
        "\"Unlocked\" but missing here was revealed and permanently spent "
        "without any strategy being evaluated against it - there is no "
        "out-of-sample result for it, and this campaign produced none.", "",
    ]
    lines += [f"- `{hid}`" for hid in report.evaluated_holdout_ids] or [
        "_None - no holdout was evaluated in this campaign._"
    ]
    return "\n".join(lines)
