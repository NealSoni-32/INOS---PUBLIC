"""Per-path runner + per-control aggregator for the validator-assurance controls.

Routes one synthetic OHLCV path through the REAL research pipeline
(screen_candidate -> audit_strategy -> 12-rule classify -> DSR), patching only
the two data-plane entry points that assume the real warehouse
(research.audit.engine.load_dataset, .require_gate0) in-process and restoring
them after. No audit evaluator, rule, or threshold is touched. Nothing is
written to the real evidence.db or holdout registry.

Bound by pre-registration v5 (Decision - Validator Assurance Results, hash
7fcccc3e...). §5 unit normalisation: OHLC / PRICE_SCALE before the frame
enters the pipeline.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from research.validation.controls import CONTROL_REGISTRY
from research.validation.generator import SourceReturns, generate
from research.validation.registry import register_controls

# --- pre-registration v6 constants ------------------------------------
PRICE_SCALE: float = 200.0
SEED_BASE: int = 20260830
STOP_FRAC: float = 0.10          # v4 §3/§4, fixed
Z_ALPHA_HALF: float = 1.960      # z_{1-0.05/2}
Z_POWER: float = 0.842           # z_{1-0.20}  (power = 0.80)
C2_MULTIPLIER: float = 3.5       # v6 §3, frozen
PREREG_HASH: str = "4bf95ab088f306564f1f4c0455bb9ce014d33748031db6457154ab55811b2692"
PREREG_PATH: Path = (
    Path(__file__).resolve().parents[2] / "Brain" / "06 Decisions"
    / "Decision - Validator Assurance Results.md"
)

#: The D5 detection event (pre-registration §5).
_DETECTION_RULES = (
    "monte_carlo_significant",
    "bootstrap_ci_excludes_zero",
    "gross_edge_positive",
    "net_expectancy_positive",
)


def frozen_prereg_hash(path: Path | None = None) -> str:
    """SHA-256 over the LF-normalised text between the PREREG:BEGIN/PREREG:END
    marker lines (exclusive of the marker lines). ``path`` defaults to the
    module ``PREREG_PATH`` read at call time (so tests can repoint it)."""
    path = path or PREREG_PATH
    t = path.read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    b = t.index("<!-- PREREG:BEGIN -->")
    e = t.index("<!-- PREREG:END -->")
    body = t[t.index("\n", b) + 1: t.rfind("\n", 0, e) + 1]
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def verify_prereg_hash() -> None:
    """Refuse to run a control if the frozen pre-registration block has changed
    since it was committed."""
    got = frozen_prereg_hash()
    if got != PREREG_HASH:
        raise RuntimeError(
            f"Pre-registration frozen block hash mismatch: expected {PREREG_HASH}, got {got}. "
            "The controls must not run against a modified pre-registration."
        )


def seed_for(control_id: str, p: int) -> int:
    """§6 per-path seed."""
    ctrl_salt = int.from_bytes(hashlib.sha256(control_id.encode()).digest()[:4], "big")
    return (SEED_BASE ^ ctrl_salt ^ ((p * 2654435761) % (2 ** 32))) & 0xFFFFFFFF


def compute_deltas(sigma_r: float, n_hat: float) -> dict[str, float]:
    """v6 §3: the C1/C2/C3 injected effects, derived ONLY from the null-C0
    statistics ``sigma_r`` (= median C0 dispersion_r) and ``n_hat`` (= median
    C0 audit trade_count).

    ``δ_C1 = (z_{1-α/2} + z_{1-β}) · σ̂_R · stop_frac / √n̂`` - the per-trigger
    cumulative injected log-return whose per-trade R-multiple contribution is
    the effect at which a one-sample test has power exactly 0.80.
    """
    if sigma_r <= 0 or n_hat < 1:
        raise ValueError(f"compute_deltas needs sigma_r>0, n_hat>=1 (got {sigma_r}, {n_hat}).")
    d1 = (Z_ALPHA_HALF + Z_POWER) * float(sigma_r) * STOP_FRAC / (float(n_hat) ** 0.5)
    return {"C1": d1, "C2": C2_MULTIPLIER * d1, "C3": -d1, "C0": 0.0}


def economic_effect_floor(cost_breakeven_r: float) -> float:
    """The policy's ``minimum_meaningful_effect_r = 2 · cost_breakeven_r`` -
    the economic effect floor. Reported, NOT used to size C1 (see v6 §3)."""
    return 2.0 * float(cost_breakeven_r)


def rescale_frame(df: pd.DataFrame, scale: float = PRICE_SCALE) -> pd.DataFrame:
    """§5 unit normalisation: divide OHLC by ``scale``; leave volume/timestamp."""
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col] / scale
    return out


@contextmanager
def _synthetic_pipeline(rescaled_df: pd.DataFrame):
    """Patch the two warehouse-assuming data-plane entry points in
    research.audit.engine, in-process, restored on exit. Nothing else."""
    import research.audit.engine as engine

    def _fake_load_dataset(symbol, timeframe, days):
        if symbol.upper() != "SYNTH":
            raise RuntimeError(f"validator harness: unexpected load_dataset({symbol!r}).")
        return rescaled_df.copy()

    with patch.object(engine, "load_dataset", _fake_load_dataset), \
         patch.object(engine, "require_gate0", lambda **kw: {"gate_status": "PASS"}):
        yield


@dataclass
class PathResult:
    control: str
    seed: int
    delta: float
    n_bars: int
    # screen
    screen_classification: str
    mde_r: float | None
    minimum_meaningful_effect_r: float | None
    cost_breakeven_r: float | None
    dispersion_r: float | None
    signal_opportunity_count: int
    effective_n_training: int
    # audit
    verdict: str
    rules: dict[str, str]
    sharpe: float
    expectancy_r: float
    pf_net: float
    pf_gross: float
    trade_count: int
    wf_folds: int
    wf_oos_profitable: int
    rejected_signals: int
    evidence_hash: str
    error: str | None = None

    @property
    def wf_majority_satisfied(self) -> bool:
        return self.rules.get("walk_forward_majority_profitable") == "SATISFIED"

    @property
    def detected(self) -> bool:
        if self.error is not None:
            return False
        return (
            self.verdict != "REMOVE"
            and all(self.rules.get(r) == "SATISFIED" for r in _DETECTION_RULES)
        )

    @property
    def mc_significant(self) -> bool:
        return self.rules.get("monte_carlo_significant") == "SATISFIED"

    @property
    def is_keep(self) -> bool:
        return self.verdict == "KEEP"


def run_path(
    control_id: str,
    strategy_name: str,
    seed: int,
    delta: float,
    n_bars: int,
    source: SourceReturns,
    *,
    extra_params: dict | None = None,
) -> PathResult:
    """Run one synthetic path end-to-end through the real pipeline."""
    from research.audit.engine import audit_strategy
    from research.audit.policy import latest_policy_path, load_policy
    from research.holdout import HoldoutRegistry
    from research.holdout_policy import latest_holdout_policy_path, load_holdout_policy
    from research.power_screen import screen_candidate
    from research.power_screen_policy import (
        latest_power_screen_policy_path,
        load_power_screen_policy,
    )
    from research.trial_registry import TrialRegistry

    raw = rescale_frame(generate(n_bars, seed=seed, delta=delta, source=source))
    raw_data = {("SYNTH", "1d"): raw}
    audit_policy = load_policy(latest_policy_path())
    power_policy = load_power_screen_policy(latest_power_screen_policy_path())
    holdout_policy = load_holdout_policy(latest_holdout_policy_path())

    reg_map = {strategy_name: CONTROL_REGISTRY[strategy_name]}
    err = None
    with register_controls(reg_map):
        hr = HoldoutRegistry(db_path=":memory:")
        hid = hr.register_holdout(
            raw, "SYNTH", "1d", holdout_months=6, policy_version=holdout_policy.policy_version,
        )
        # --- Power/MDE screen (real) ---
        try:
            with _params_override(strategy_name, extra_params):
                sc = screen_candidate(strategy_name, "SYNTH", "1d", raw_data, hr, hid, power_policy)
            screen = dict(
                screen_classification=sc.classification, mde_r=sc.mde_r,
                minimum_meaningful_effect_r=sc.minimum_meaningful_effect_r,
                cost_breakeven_r=sc.cost_breakeven_r, dispersion_r=sc.dispersion_r,
                signal_opportunity_count=int(sc.signal_opportunity_count),
                effective_n_training=int(sc.effective_n_training),
            )
        except Exception as exc:  # noqa: BLE001 - record, fail closed
            screen = dict(
                screen_classification="ERROR", mde_r=None, minimum_meaningful_effect_r=None,
                cost_breakeven_r=None, dispersion_r=None, signal_opportunity_count=0,
                effective_n_training=0,
            )
            err = f"screen: {type(exc).__name__}: {exc}"

        # --- Audit (real) ---
        try:
            with _synthetic_pipeline(raw), _params_override(strategy_name, extra_params):
                evidence, classification = audit_strategy(
                    strategy_name, ["SYNTH"], "1d", days=n_bars, policy=audit_policy,
                    walk_forward_folds=4, trial_registry=TrialRegistry(db_path=":memory:"),
                    holdout_registry=hr, holdout_ids={("SYNTH", "1d"): hid},
                    run_id=f"{control_id}_{seed}", campaign_id=f"validator_{control_id}",
                )
        except Exception as exc:  # noqa: BLE001
            return PathResult(
                control=control_id, seed=seed, delta=delta, n_bars=n_bars,
                verdict="ERROR", rules={}, sharpe=float("nan"), expectancy_r=float("nan"),
                pf_net=float("nan"), pf_gross=float("nan"), trade_count=0,
                wf_folds=0, wf_oos_profitable=0, rejected_signals=0, evidence_hash="",
                error=(err + " | " if err else "") + f"audit: {type(exc).__name__}: {exc}",
                **screen,
            )

    rules = {ro.rule_name: ro.status for ro in classification.reasons}
    perf = evidence.performance
    wf = evidence.walk_forward
    folds = list(getattr(wf, "folds", []) or [])
    return PathResult(
        control=control_id, seed=seed, delta=delta, n_bars=n_bars,
        verdict=classification.verdict, rules=rules,
        sharpe=float(_mv(perf, "sharpe")),
        expectancy_r=float(_mv(perf, "expectancy_r")),
        pf_net=float(_mv(perf, "profit_factor_net")),
        pf_gross=float(_mv(perf, "profit_factor_gross")),
        trade_count=int(_mv(perf, "trade_count")),
        wf_folds=len(folds),
        wf_oos_profitable=sum(1 for f in folds if bool(getattr(f, "out_of_sample_profitable", False))),
        rejected_signals=0,
        evidence_hash=evidence.evidence_hash,
        error=err,
        **screen,
    )


def _mv(perf, name: str):
    """Read a Measurement value off the performance evidence (dataclass or dict)."""
    m = getattr(perf, name, None)
    if m is None and isinstance(perf, dict):
        m = perf.get(name)
    return getattr(m, "value", m)


@contextmanager
def _params_override(strategy_name: str, extra_params: dict | None):
    """Inject extra_params (e.g. ctrl_rand's entry_seed) by wrapping the class's
    __init__ for the duration of the run - the audit builds many instances via
    create_strategy(name, symbol, params=...) and we must not lose our extras."""
    if not extra_params:
        yield
        return
    cls = CONTROL_REGISTRY[strategy_name]
    orig_init = cls.__init__

    def wrapped(self, symbol="SYNTH", params=None, regime_detector=None):
        merged = {**extra_params, **(params or {})}
        orig_init(self, symbol, merged, regime_detector)

    cls.__init__ = wrapped
    try:
        yield
    finally:
        cls.__init__ = orig_init


# --- per-control aggregation --------------------------------------

@dataclass
class ControlSummary:
    control: str
    n_paths: int
    paths: list[PathResult] = field(default_factory=list)

    def rate(self, pred) -> float:
        ok = [p for p in self.paths if p.error is None]
        return (sum(1 for p in ok if pred(p)) / len(ok)) if ok else float("nan")

    @property
    def detection_rate(self) -> float:
        return self.rate(lambda p: p.detected)

    @property
    def mc_significant_rate(self) -> float:
        return self.rate(lambda p: p.mc_significant)

    @property
    def remove_rate(self) -> float:
        return self.rate(lambda p: p.verdict == "REMOVE")

    @property
    def keep_rate(self) -> float:
        return self.rate(lambda p: p.is_keep)

    @property
    def wf_majority_rate(self) -> float:
        return self.rate(lambda p: p.wf_majority_satisfied)

    def _finite(self, attr) -> np.ndarray:
        vals = [getattr(p, attr) for p in self.paths if p.error is None]
        arr = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
        return arr

    def mean_ci(self, attr) -> tuple[float, float, float]:
        a = self._finite(attr)
        if a.size < 2:
            return (float("nan"), float("nan"), float("nan"))
        m = float(a.mean())
        se = float(a.std(ddof=1) / np.sqrt(a.size))
        return (m, m - 1.96 * se, m + 1.96 * se)

    def dsr_series(self) -> np.ndarray:
        """Per-path DSR: expected_max_sharpe over this control's own path Sharpes,
        n_trials = n_paths; then probabilistic_sharpe_ratio per path (§9)."""
        from research.dsr import expected_max_sharpe_ratio, probabilistic_sharpe_ratio

        ok = [p for p in self.paths if p.error is None and np.isfinite(p.sharpe) and p.trade_count >= 2]
        sh = [p.sharpe for p in ok]
        if len(sh) < 2 or np.var(sh) == 0:
            return np.array([])
        bench = expected_max_sharpe_ratio(sh, max(self.n_paths, 2))
        out = []
        for p in ok:
            try:
                out.append(probabilistic_sharpe_ratio(p.sharpe, bench, p.trade_count))
            except ValueError:
                pass
        return np.array(out, dtype=float)


def run_control(
    control_id: str,
    strategy_name: str,
    n_paths: int,
    n_bars: int,
    delta: float,
    source: SourceReturns,
    *,
    rand_entry: bool = False,
    on_path=None,
) -> ControlSummary:
    """Run all paths of one control. ``on_path(i, PathResult)`` is called after
    each path (for progress logging under research.longrun)."""
    verify_prereg_hash()
    summ = ControlSummary(control=control_id, n_paths=n_paths)
    for p in range(n_paths):
        seed = seed_for(control_id, p)
        extra = {"entry_seed": (seed ^ 0x5EED) & 0xFFFFFFFF} if rand_entry else None
        res = run_path(control_id, strategy_name, seed, delta, n_bars, source, extra_params=extra)
        summ.paths.append(res)
        if on_path is not None:
            on_path(p, res)
    return summ
