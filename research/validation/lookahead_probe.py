"""Strategy-side look-ahead probe — a pre-audit adversarial detector.

CEO directive 2026-08-30 ("Validator Assurance: YELLOW -> GREEN", Option A).
See ``Brain/06 Decisions/Decision - Validator Lookahead Defense.md``.

CORE PROPERTY
-------------
For a causal strategy, changing OHLCV data strictly after bar ``t`` MUST NOT
change the decision the strategy makes at ``t``::

    decision_clean(t) == decision_perturbed_future(t)

The probe re-runs ``precompute()`` + ``generate_signal()`` (and
``manage_position()`` where the architecture permits) on a clean frame and on
frames whose rows ``> t`` are perturbed four ways, at >=50 deterministic cut
points, and requires the decision at ``t`` to be **bit-for-bit identical**
across ``signal / entry / stop_loss / take_profit / confidence / regime /
sorted metadata``.

The only legitimate way a strategy sees the future through the interface is a
reference kept from ``precompute(full_df)`` (``BacktestEngine.run`` hands it the
whole frame; ``generate_signal`` / ``manage_position`` get truncated slices).
So the probe's discriminating step is re-running ``precompute`` on the perturbed
full frame before asking for the decision at ``t``.

NOT A PROOF. It is an adversarial detector over the tested interface and these
four perturbation modes. Documented blind spots live in the Decision doc.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, ExitAction, PositionView, Signal

# --- decision comparison -------------------------------------------------

#: Scalar Signal fields compared exactly. ``reason`` is deliberately excluded
#: (free text, may legitimately embed a formatted price); the CEO's field list
#: is signal/entry/stop_loss/take_profit/confidence/regime/metadata.
_SIGNAL_SCALARS = ("signal", "entry", "stop_loss", "take_profit", "confidence", "regime")


def _canon(value):
    """Deterministic, order-stable canonical form for a metadata value."""
    if isinstance(value, float):
        # exact bit pattern, so NaN != NaN never masks a mismatch and -0.0
        # and 0.0 compare equal via the hex of +0.0
        return ("f", float(value).hex() if value == value else "nan")
    if isinstance(value, (int, str, bool, type(None))):
        return ("s", value)
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_canon(v) for v in value))
    if isinstance(value, dict):
        return ("map", tuple(sorted((str(k), _canon(v)) for k, v in value.items())))
    if isinstance(value, np.generic):
        return _canon(value.item())
    return ("repr", repr(value))


def decision_key(sig: Signal) -> tuple:
    """Exact, hashable identity of a ``generate_signal`` decision."""
    scalars = tuple((f, _canon(getattr(sig, f))) for f in _SIGNAL_SCALARS)
    meta = tuple(sorted((str(k), _canon(v)) for k, v in (sig.metadata or {}).items()))
    return ("signal", scalars, ("meta", meta))


def exit_key(action: ExitAction | None) -> tuple:
    """Exact, hashable identity of a ``manage_position`` decision."""
    if action is None:
        return ("exit", None)
    return ("exit", _canon(action.kind), _canon(action.price),
            _canon(action.reason), _canon(action.stop))


# --- probe policy identity -------------------------------------------

#: Bumped on any change to the probe's detection surface OR its governance —
#: cut-point count, stratification, perturbation modes, comparison fields,
#: UNCOVERED policy, or which outcomes a LookaheadSignoff may authorise.
#: A LookaheadSignoff (research/lookahead_signoff.py) records the version it
#: was granted against; the gate refuses a sign-off from a different version.
#: 1.2.0 (2026-08-31, CEO "INOS YELLOW->GREEN closure"): FAIL removed from
#: ALLOWED_ACCEPTED_OUTCOMES - a detected leak can no longer be signed off,
#: only ERROR/UNCOVERED. Any signoff pinned to an older version is rejected.
PROBE_POLICY_VERSION = "1.2.0"

#: Production defaults (CEO directive 2026-08-30 "INOS validator hardening").
DEFAULT_CUT_POINTS = 100
DEFAULT_STRATIFIED_POINTS = 20

#: Wall-clock budget for one probe_strategy() call (CEO directive 2026-08-31,
#: "INOS YELLOW->GREEN closure", Q3). A real strategy at the production
#: default (100 cut points x 5 modes) measures 3-25s; this is a generous ~5x
#: margin, not a tight bound, so it never prematurely kills a legitimate
#: strategy. Checked once per cut point inside the loop (not an external
#: watcher/thread/subprocess - this runs in-process inside run_selection(),
#: so a wall-clock check between iterations is the appropriate, minimal
#: mechanism; research.longrun is for multi-hour external commands, not a
#: sub-minute in-process call). Exceeding it raises TimeoutError, which the
#: existing fail-closed try/except turns into status="ERROR" -> the gate
#: BLOCKS exactly as any other probe error.
PROBE_TIME_BUDGET_SECONDS = 120.0

# --- perturbation ------------------------------------------------------

#: Deterministic additive future level shift, in units of the pre-t close
#: standard deviation. Large enough to move any future location statistic
#: (mean / median / quantile / absolute level) well outside its clean range.
LEVEL_SHIFT_SIGMAS = 8.0

PERTURBATION_MODES: tuple[str, ...] = ("shuffle", "noise", "reverse", "constant", "level_shift")
_OHLCV = ("open", "high", "low", "close", "volume")


def _seed_int(*parts: object) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "big")


def perturb_future(df: pd.DataFrame, t: int, mode: str, seed: int) -> pd.DataFrame:
    """Return a copy of ``df`` with every row **after index ``t``** replaced.

    ``timestamp`` is left untouched (session/calendar logic must stay valid).
    Dispatches on shape (CEO directive 2026-09-19, scoped unfreeze to unblock
    the participant-positioning strategies' hypothesis cards - no other
    behavioural change): a genuine OHLCV frame (every one of ``_OHLCV``
    present) takes the ORIGINAL, unmodified code path below - byte-identical
    to before this change, verified against nr7/expiry_orb/gap_fade. Any
    other numeric-column shape (e.g. a ratio-valued context like
    participant_positioning's ``fii_share``/``client_share`` - no OHLC
    relationship, no privileged "close"/"volume" column) takes a generic
    path that applies the same five transform shapes without the OHLC-only
    steps (a "close" anchor, a "volume" median, the high=max/low=min
    bar-validity reconstruction) that only mean something for real price
    bars.
    """
    if set(_OHLCV) <= set(df.columns):
        return _perturb_future_ohlcv(df, t, mode, seed)
    return _perturb_future_generic(df, t, mode, seed)


def _perturb_future_ohlcv(df: pd.DataFrame, t: int, mode: str, seed: int) -> pd.DataFrame:
    """The original OHLCV perturbation - unchanged. OHLC bar validity
    (``low <= o,c <= high``) is re-established after the transform so a
    strategy does not merely crash."""
    out = df.copy(deep=True)
    # OHLCV may arrive as int64 (integer volume in some fixtures/warehouses);
    # the perturbed block is float, so widen the columns first or the
    # write-back raises "Invalid value ... for dtype 'int64'".
    for _c in _OHLCV:
        if out[_c].dtype.kind not in "f":
            out[_c] = out[_c].astype("float64")
    fut = slice(t + 1, len(out))
    n = len(out) - (t + 1)
    if n <= 0:
        return out
    rng = np.random.default_rng(seed)
    block = np.array(out.iloc[fut][list(_OHLCV)].to_numpy(), dtype=float)  # writable copy

    if mode == "shuffle":
        block = block[rng.permutation(n)]
    elif mode == "reverse":
        block = block[::-1].copy()
    elif mode == "constant":
        anchor = float(out["close"].iloc[t])
        block[:, 0:4] = anchor
        block[:, 4] = float(np.nanmedian(out["volume"].iloc[: t + 1].to_numpy()) or 1.0)
    elif mode == "noise":
        factor = 1.0 + rng.uniform(-0.5, 0.5, size=(n, 1))
        block[:, 0:4] = block[:, 0:4] * factor
        block[:, 4] = block[:, 4] * (1.0 + rng.uniform(-0.9, 5.0, size=n))
    elif mode == "level_shift":
        # Deterministic additive shift of the whole future block. shuffle and
        # reverse preserve the multiset of future values (hence every location
        # and shape statistic); noise's mean multiplier is ~1 in expectation.
        # A large fixed +k moves the future MEAN / MEDIAN / QUANTILE / absolute
        # LEVEL far outside its clean range - the class of leak those other
        # modes are weakest against (e.g. "if mean(future 20 bars) > level: ...").
        prior_close = out["close"].iloc[: t + 1].to_numpy()
        sigma = float(np.std(prior_close, ddof=1)) if len(prior_close) > 1 else float(abs(prior_close[-1]) or 1.0)
        k = LEVEL_SHIFT_SIGMAS * (sigma if sigma > 0 else float(abs(prior_close[-1]) or 1.0))
        block[:, 0:4] = block[:, 0:4] + k
    else:  # pragma: no cover - guarded by caller
        raise ValueError(f"unknown perturbation mode {mode!r}")

    o, h, l, c, v = block.T
    hi = np.maximum.reduce([o, h, l, c])
    lo = np.minimum.reduce([o, h, l, c])
    out.iloc[fut, [out.columns.get_loc(x) for x in _OHLCV]] = np.column_stack(
        [o, hi, lo, c, np.abs(v)]
    )
    return out


def _perturb_future_generic(df: pd.DataFrame, t: int, mode: str, seed: int) -> pd.DataFrame:
    """Perturb every numeric, non-``timestamp`` column of a non-OHLCV
    context (e.g. participant_positioning's ratio-valued ``fii_share`` /
    ``client_share``) - the same five transform shapes as the OHLCV path,
    generalised per-column since there is no "close"/"volume"-style
    privileged column and no OHLC validity relationship to preserve:
      * shuffle / reverse: the whole future block's ROW order, same as OHLCV.
      * constant: each column anchored to ITS OWN value at ``t`` (the
        generalisation of "anchor to close[t]" when there is no close).
      * noise: one shared per-row multiplicative factor across all columns
        (mirrors the OHLC price block moving together).
      * level_shift: each column shifted by its OWN trailing-history sigma
        (mirrors "sigma from prior close" - each ratio series has its own
        scale).
    """
    out = df.copy(deep=True)
    cols = [c for c in out.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(out[c])]
    for _c in cols:
        if out[_c].dtype.kind not in "f":
            out[_c] = out[_c].astype("float64")
    fut = slice(t + 1, len(out))
    n = len(out) - (t + 1)
    if n <= 0 or not cols:
        return out
    rng = np.random.default_rng(seed)
    block = np.array(out.iloc[fut][cols].to_numpy(), dtype=float)  # writable copy

    if mode == "shuffle":
        block = block[rng.permutation(n)]
    elif mode == "reverse":
        block = block[::-1].copy()
    elif mode == "constant":
        anchor = out.iloc[t][cols].to_numpy(dtype=float)
        block[:, :] = anchor
    elif mode == "noise":
        factor = 1.0 + rng.uniform(-0.5, 0.5, size=(n, 1))
        block = block * factor
    elif mode == "level_shift":
        prior = out.iloc[: t + 1][cols].to_numpy(dtype=float)
        sigma = np.nanstd(prior, axis=0, ddof=1) if len(prior) > 1 else np.abs(prior[-1])
        sigma = np.where((sigma > 0) & np.isfinite(sigma), sigma, np.abs(prior[-1]))
        sigma = np.where((sigma > 0) & np.isfinite(sigma), sigma, 1.0)
        block = block + LEVEL_SHIFT_SIGMAS * sigma
    else:  # pragma: no cover - guarded by caller
        raise ValueError(f"unknown perturbation mode {mode!r}")

    out.iloc[fut, [out.columns.get_loc(x) for x in cols]] = block
    return out


def deterministic_cut_points(n_rows: int, min_bars: int, n_points: int = DEFAULT_CUT_POINTS) -> list[int]:
    """``n_points`` distinct bar indices spread across the usable range
    ``[max(min_bars, 5), n_rows - 2]`` (need at least one bar after ``t``)."""
    lo = max(int(min_bars), 5)
    hi = n_rows - 2
    if hi <= lo:
        return []
    pts = np.unique(np.linspace(lo, hi, num=min(n_points, hi - lo + 1), dtype=int))
    return [int(x) for x in pts]


def _pick_spread(candidates: list[int], k: int) -> list[int]:
    """Deterministically thin ``candidates`` (already sorted, in-range) to at
    most ``k`` roughly-even picks — no RNG, reproducible."""
    c = sorted(set(candidates))
    if len(c) <= k:
        return c
    idx = np.unique(np.linspace(0, len(c) - 1, num=k, dtype=int))
    return [c[i] for i in idx]


def stratified_cut_points(
    df: pd.DataFrame,
    min_bars: int,
    *,
    n_total: int = DEFAULT_CUT_POINTS,
    n_stratified: int = DEFAULT_STRATIFIED_POINTS,
    timeframe: str = "1d",
) -> tuple[list[int], list[int]]:
    """Deterministic cut points: ~``n_stratified`` at structurally important
    locations + the remainder on a uniform spread. Returns
    ``(all_cut_points_sorted, stratified_subset_sorted)``. No RNG — identical
    ``df`` + params → identical output on every run.

    Stratified locations (only those that land in the usable range are kept):
    warm-up boundary, start/end of the training window, month boundaries,
    session open/close (intraday), high-volatility bars (top decile of a
    causal rolling |return|), and trend-flip bars (20-bar SMA slope sign
    change) as a cheap regime-transition proxy.
    """
    n = len(df)
    lo = max(int(min_bars), 5)
    hi = n - 2
    if hi <= lo:
        return [], []

    close = df["close"].to_numpy(dtype=float)
    ts = pd.to_datetime(df["timestamp"])
    strat: list[int] = []

    # warm-up boundary + window edges
    strat += [lo, lo + 1, lo + 2, hi, hi - 1, hi - 2]

    # month boundaries
    month = ts.dt.year * 12 + ts.dt.month
    mb = [int(i) for i in np.where(month.to_numpy()[1:] != month.to_numpy()[:-1])[0] + 1]
    strat += _pick_spread([i for i in mb if lo <= i <= hi], 6)

    # session open / close (intraday: date changes)
    if timeframe != "1d":
        date = ts.dt.normalize().to_numpy()
        opens = [int(i) for i in np.where(date[1:] != date[:-1])[0] + 1]
        closes = [int(i - 1) for i in np.where(date[1:] != date[:-1])[0] + 1]
        strat += _pick_spread([i for i in opens if lo <= i <= hi], 3)
        strat += _pick_spread([i for i in closes if lo <= i <= hi], 3)

    # high-volatility bars: top decile of a causal 20-bar rolling |log return|
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.abs(np.diff(np.log(np.where(close > 0, close, np.nan))))
    roll = pd.Series(r).rolling(20, min_periods=5).mean().to_numpy()
    order = [int(i) for i in np.argsort(np.nan_to_num(roll, nan=-1.0))[::-1] if lo <= i <= hi]
    strat += _pick_spread(order[: max(1, len(order) // 10)], 4)

    # trend-flip bars (20-bar SMA slope sign change) — cheap regime proxy
    sma = pd.Series(close).rolling(20, min_periods=5).mean().to_numpy()
    slope = np.sign(np.diff(sma))
    flips = [int(i + 1) for i in np.where(slope[1:] != slope[:-1])[0] + 1]
    strat += _pick_spread([i for i in flips if lo <= i <= hi], 3)

    strat = sorted({int(i) for i in strat if lo <= int(i) <= hi})
    strat = _pick_spread(strat, n_stratified)

    # fill the rest with a uniform spread, avoiding duplicates
    want = max(n_total - len(strat), 0)
    uniform = [p for p in deterministic_cut_points(n, min_bars, n_total) if p not in set(strat)]
    allpts = sorted(set(strat) | set(uniform[:want] if want else []))
    # if still short of n_total (small frame), take whatever uniform we have
    if len(allpts) < n_total:
        allpts = sorted(set(allpts) | set(uniform))
    return allpts, strat


# --- result types ----------------------------------------------------

@dataclass
class ProbeMismatch:
    t: int
    mode: str
    stage: str          # "generate_signal" | "manage_position"
    field: str
    clean: str
    perturbed: str


@dataclass
class ProbeResult:
    strategy_name: str
    symbol: str
    timeframe: str
    status: str          # "PASS" | "FAIL" | "ERROR" | "UNCOVERED"
    n_cut_points: int = 0
    n_stratified: int = 0
    n_comparisons: int = 0
    modes: tuple[str, ...] = PERTURBATION_MODES
    probe_policy_version: str = PROBE_POLICY_VERSION
    mismatches: list[ProbeMismatch] = field(default_factory=list)
    runtime_seconds: float = 0.0
    reason: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "PASS"

    def summary(self) -> dict:
        return {
            "strategy": self.strategy_name, "symbol": self.symbol, "timeframe": self.timeframe,
            "status": self.status, "n_cut_points": self.n_cut_points,
            "n_stratified": self.n_stratified, "n_comparisons": self.n_comparisons,
            "n_mismatches": len(self.mismatches), "probe_policy_version": self.probe_policy_version,
            "modes": list(self.modes),
            "runtime_seconds": round(self.runtime_seconds, 4), "reason": self.reason,
            "first_mismatches": [vars(m) for m in self.mismatches[:5]],
        }


# --- the probe -----------------------------------------------------

def _mismatch_fields(a: tuple, b: tuple) -> list[tuple[str, str, str]]:
    """(field, clean_repr, perturbed_repr) for every top-level difference."""
    if a == b:
        return []
    # decision_key shape: ("signal", ((f,val)...), ("meta", ((k,val)...)))
    out: list[tuple[str, str, str]] = []
    if a[0] != b[0] or len(a) != len(b):
        return [("<shape>", repr(a), repr(b))]
    da = dict(a[1]); db = dict(b[1])
    for f in _SIGNAL_SCALARS:
        if da.get(f) != db.get(f):
            out.append((f, repr(da.get(f)), repr(db.get(f))))
    if a[2] != b[2]:
        out.append(("metadata", repr(a[2]), repr(b[2])))
    return out or [("<opaque>", repr(a), repr(b))]


def _build(strategy_factory, strategy_name: str, symbol: str, context_df: pd.DataFrame | None):
    strat = strategy_factory(strategy_name, symbol)
    if context_df is not None:
        if hasattr(strat, "set_daily_df"):
            strat.set_daily_df(context_df)
        elif hasattr(strat, "set_vix_df"):
            strat.set_vix_df(context_df)
    return strat


def probe_strategy(
    strategy_name: str,
    symbol: str,
    timeframe: str,
    training_df: pd.DataFrame,
    *,
    context_df: pd.DataFrame | None = None,
    n_cut_points: int = DEFAULT_CUT_POINTS,
    n_stratified: int = DEFAULT_STRATIFIED_POINTS,
    modes: tuple[str, ...] = PERTURBATION_MODES,
    strategy_factory=None,
    probe_manage_position: bool = True,
    time_budget_seconds: float = PROBE_TIME_BUDGET_SECONDS,
) -> ProbeResult:
    """Run the look-ahead probe for one (strategy, symbol, timeframe).

    ``training_df`` must already be cut to the training window (the caller uses
    ``HoldoutRegistry.training_only``). Never touches a holdout. Deterministic
    for any strategy that finishes inside ``time_budget_seconds``: same inputs
    -> same ProbeResult.

    Every probe arm — clean baseline AND each (cut point, mode) perturbed arm —
    builds a **completely fresh strategy instance** and calls ``precompute`` on
    it exactly once, so no instance cache, accumulated field, or per-bar state
    can leak between arms or between cut points.

    The ENTIRE body — data setup, cut-point selection, every strategy build,
    every ``precompute``/``generate_signal``/``manage_position`` call, and the
    decision comparison — runs inside one fail-closed boundary: any exception
    or a wall-clock overrun (``time_budget_seconds``, a generous ~5x the
    slowest real strategy measured) becomes ``status="ERROR"``, never a silent
    pass, skip, or partial result.
    """
    if strategy_factory is None:
        from strategies.factory import create_strategy as strategy_factory  # noqa: N806

    started = time.perf_counter()

    def _elapsed() -> float:
        return time.perf_counter() - started

    def _check_budget() -> None:
        if _elapsed() > time_budget_seconds:
            raise TimeoutError(
                f"look-ahead probe exceeded its {time_budget_seconds:.0f}s wall-clock budget "
                f"for {strategy_name} on {symbol} {timeframe} - failing closed."
            )

    cut_points: list[int] = []
    stratified: list[int] = []
    comparisons = 0
    try:
        df = training_df.reset_index(drop=True).copy()
        for _c in _OHLCV:  # match perturb_future's float widening so dtype never
            if _c in df.columns and df[_c].dtype.kind not in "f":  # drives a mismatch
                df[_c] = df[_c].astype("float64")

        probe0 = _build(strategy_factory, strategy_name, symbol, context_df)
        min_bars = int(getattr(probe0, "min_bars", 50) or 50)

        cut_points, stratified = stratified_cut_points(
            df, min_bars, n_total=n_cut_points, n_stratified=n_stratified, timeframe=timeframe,
        )
        if not cut_points:
            # A coverage gap, not a detected leak: too little training history
            # to form even one (t, t+1) pair past warm-up. Real production
            # data (years of history) never hits this; the caller BLOCKS the
            # candidate (Decision - Validator Lookahead Defense.md 3C) unless
            # a signed LookaheadSignoff authorises it.
            return ProbeResult(strategy_name, symbol, timeframe, "UNCOVERED",
                               modes=tuple(modes),
                               reason=f"training window too short: {len(df)} rows, min_bars={min_bars}",
                               runtime_seconds=_elapsed())

        ctx_ts = pd.to_datetime(context_df["timestamp"]).to_numpy() if context_df is not None else None
        mism: list[ProbeMismatch] = []

        # --- clean baseline: a FRESH instance + fresh precompute per cut point ---
        clean_sig: dict[int, tuple] = {}
        clean_exit: dict[int, tuple] = {}
        for t in cut_points:
            _check_budget()
            base = _build(strategy_factory, strategy_name, symbol, context_df)
            base.precompute(df.copy(deep=True))
            s = base.generate_signal(df.iloc[: t + 1].copy(deep=True))
            clean_sig[t] = decision_key(s)
            if probe_manage_position and getattr(base, "manages_exits", False):
                clean_exit[t] = exit_key(base.manage_position(_synth_view(s, df, t),
                                                              df.iloc[: t + 1].copy(deep=True)))

        # --- perturbed: fresh precompute per (t, mode) ---
        for t in cut_points:
            _check_budget()
            row_ts = pd.to_datetime(df["timestamp"].iloc[t])
            for mode in modes:
                seed = _seed_int(strategy_name, symbol, timeframe, mode, t)
                pdf = perturb_future(df, t, mode, seed)
                pctx = None
                if context_df is not None:
                    pctx = context_df.copy(deep=True)
                    fut_ctx = np.asarray(ctx_ts) > np.datetime64(row_ts)
                    if fut_ctx.any():
                        ci = int(np.argmax(fut_ctx))
                        pctx = perturb_future(pctx.reset_index(drop=True), ci - 1, mode,
                                              _seed_int(strategy_name, symbol, "ctx", mode, t))
                p = _build(strategy_factory, strategy_name, symbol, pctx)
                p.precompute(pdf.copy(deep=True))
                ps = p.generate_signal(pdf.iloc[: t + 1].copy(deep=True))
                comparisons += 1
                for f, cv, pv in _mismatch_fields(clean_sig[t], decision_key(ps)):
                    mism.append(ProbeMismatch(t, mode, "generate_signal", f, cv, pv))
                if probe_manage_position and getattr(p, "manages_exits", False) and t in clean_exit:
                    pe = exit_key(p.manage_position(_synth_view(ps, pdf, t),
                                                    pdf.iloc[: t + 1].copy(deep=True)))
                    comparisons += 1
                    if pe != clean_exit[t]:
                        mism.append(ProbeMismatch(t, mode, "manage_position", "exit_action",
                                                  repr(clean_exit[t]), repr(pe)))
    except Exception as exc:  # noqa: BLE001 - fail closed, ANY setup or per-arm failure
        return ProbeResult(strategy_name, symbol, timeframe, "ERROR",
                           n_cut_points=len(cut_points), n_stratified=len(stratified),
                           n_comparisons=comparisons, modes=tuple(modes),
                           reason=f"probe raised {type(exc).__name__}: {exc}",
                           runtime_seconds=_elapsed())

    status = "FAIL" if mism else "PASS"
    reason = "" if status == "PASS" else (
        f"decision at t changed under future-only perturbation "
        f"({len({m.t for m in mism})}/{len(cut_points)} cut points, "
        f"modes: {sorted({m.mode for m in mism})})"
    )
    return ProbeResult(strategy_name, symbol, timeframe, status,
                       n_cut_points=len(cut_points), n_stratified=len(stratified),
                       n_comparisons=comparisons, modes=tuple(modes), mismatches=mism,
                       runtime_seconds=_elapsed(), reason=reason)


def _synth_view(sig: Signal, df: pd.DataFrame, t: int) -> PositionView:
    """Best-effort synthetic open position anchored at bar ``t`` so
    ``manage_position`` is exercised even when the bar's own signal is WAIT."""
    entry = float(sig.entry) if sig.is_actionable and sig.entry else float(df["close"].iloc[t])
    stop = float(sig.stop_loss) if sig.is_actionable and sig.stop_loss else entry * 0.99
    tp = float(sig.take_profit) if sig.is_actionable and sig.take_profit else entry * 1.03
    direction = sig.signal if sig.signal in ("LONG", "SHORT") else "LONG"
    return PositionView(direction=direction, entry=entry, initial_stop=stop,
                        stop_loss=stop, take_profit=tp, bars_held=1)


def uncovered_result(strategy_name: str, reason: str) -> ProbeResult:
    """Explicit KNOWN_UNCOVERED record for a strategy the probe cannot exercise
    (NOT_AUDITABLE, or missing required multi-df context) — never a silent pass."""
    return ProbeResult(strategy_name, symbol="", timeframe="", status="UNCOVERED",
                       reason=reason)


def aggregate_report(results: list[ProbeResult]) -> dict:
    """Roll ``ProbeResult``s into the CEO-requested performance/coverage stats."""
    by_status: dict[str, int] = {}
    for r in results:
        by_status[r.status] = by_status.get(r.status, 0) + 1
    return {
        "n_results": len(results),
        "status_counts": by_status,
        "probe_calls": len(results),
        "total_comparisons": sum(r.n_comparisons for r in results),
        "total_runtime_seconds": round(sum(r.runtime_seconds for r in results), 3),
        "slowest": sorted(
            ({"strategy": r.strategy_name, "symbol": r.symbol,
              "runtime_seconds": round(r.runtime_seconds, 3)} for r in results),
            key=lambda d: d["runtime_seconds"], reverse=True,
        )[:5],
        "failures": [r.summary() for r in results if r.status in ("FAIL", "ERROR")],
    }
