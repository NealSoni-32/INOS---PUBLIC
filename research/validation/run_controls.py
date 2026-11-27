"""CLI runner for one validator-assurance control (pre-registration v6).

    python -m research.validation.run_controls C0

Bound by ``Decision - Validator Assurance Results.md`` (frozen block hash
4bf95ab…2692). Path counts, bar counts, deltas and acceptance bands are all
pre-registered (§2, §6, §7) — nothing here is tunable. C1/C2/C3 read their
injected delta from ``deltas.json`` (written from the C0 medians via the
frozen §3 formula, after C0, before C1/C2/C3).

Durable output: ``research/reports/validator_assurance/<ID>.json`` (per-path
rows + summary). Progress + CHECKPOINT lines go to stdout for research.longrun.
"""
from __future__ import annotations

import json
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

from research.validation.generator import load_source_returns
from research.validation.harness import (
    PREREG_HASH,
    compute_deltas,
    economic_effect_floor,
    frozen_prereg_hash,
    run_control,
)

OUT_DIR = Path(__file__).resolve().parents[1] / "reports" / "validator_assurance"
DELTAS_PATH = OUT_DIR / "deltas.json"
SOURCE_1D = "data/cache/NIFTY_1d_dhan.parquet"

# (strategy_name, n_paths, n_bars, rand_entry) — §6/§7, immutable.
_SPEC = {
    "C0": ("ctrl_sched", 50, 1500, False),
    "C4": ("ctrl_rand", 300, 1500, True),
    "C3": ("ctrl_sched", 100, 1500, False),
    "C1": ("ctrl_sched", 150, 1500, False),
    "C2": ("ctrl_sched", 150, 1500, False),
    "C5": ("ctrl_leak", 30, 500, False),
}


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _delta_for(control_id: str) -> float:
    if control_id in ("C0", "C4", "C5"):
        return 0.0
    if not DELTAS_PATH.exists():
        sys.exit(
            f"{control_id} needs {DELTAS_PATH} (the Phase 0b deltas from C0). "
            "Run C0 first, then write deltas.json."
        )
    return float(json.loads(DELTAS_PATH.read_text())[control_id])


def _summarise(summ, control_id: str) -> dict:
    ok = [p for p in summ.paths if p.error is None]
    disp = [p.dispersion_r for p in ok]
    tc = [p.trade_count for p in ok]
    cbr = [p.cost_breakeven_r for p in ok]
    dsr = summ.dsr_series()
    scr = {}
    for p in ok:
        scr[p.screen_classification] = scr.get(p.screen_classification, 0) + 1
    s = {
        "control": control_id,
        "n_paths": summ.n_paths,
        "n_ok": len(ok),
        "n_error": len(summ.paths) - len(ok),
        "detection_rate": summ.detection_rate,
        "mc_significant_rate": summ.mc_significant_rate,
        "remove_rate": summ.remove_rate,
        "keep_rate": summ.keep_rate,
        "wf_majority_rate": summ.wf_majority_rate,
        "sharpe_mean_ci": summ.mean_ci("sharpe"),
        "expectancy_r_mean_ci": summ.mean_ci("expectancy_r"),
        "pf_net_mean_ci": summ.mean_ci("pf_net"),
        "median_dispersion_r": _median(disp),
        "median_trade_count": _median(tc),
        "median_cost_breakeven_r": _median(cbr),
        "economic_effect_floor_2x": (economic_effect_floor(_median(cbr))
                                     if _median(cbr) is not None else None),
        "median_mde_r": _median([p.mde_r for p in ok]),
        "screen_classification_counts": scr,
        "dsr_median": (float(statistics.median(dsr)) if len(dsr) else None),
        "dsr_frac_gt_1e-6": (float((dsr > 1e-6).mean()) if len(dsr) else None),
    }
    return s


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in _SPEC:
        print(f"usage: python -m research.validation.run_controls {{{'|'.join(_SPEC)}}}")
        return 2
    control_id = argv[0]

    got = frozen_prereg_hash()
    if got != PREREG_HASH:
        print(f"CHECKPOINT: ABORT — prereg hash mismatch ({got} != {PREREG_HASH})")
        return 1
    print(f"CHECKPOINT: {control_id} start — prereg hash OK ({got[:12]}…)")

    strat, n_paths, n_bars, rand_entry = _SPEC[control_id]
    delta = _delta_for(control_id)
    print(f"{control_id}: strategy={strat} n_paths={n_paths} n_bars={n_bars} "
          f"delta={delta:.8g} rand_entry={rand_entry}")

    source = load_source_returns(SOURCE_1D)
    done = [0]

    def _on_path(i, res):
        done[0] += 1
        tag = "ERR " + (res.error or "") if res.error else (
            f"verdict={res.verdict} detected={res.detected} "
            f"mc_sig={res.mc_significant} sharpe={res.sharpe:.3f} "
            f"trades={res.trade_count} disp_r={res.dispersion_r}")
        print(f"[{control_id} {done[0]}/{n_paths}] seed={res.seed} {tag}", flush=True)
        if done[0] % 10 == 0 or done[0] == n_paths:
            print(f"CHECKPOINT: {control_id} {done[0]}/{n_paths} paths done", flush=True)

    summ = run_control(control_id, strat, n_paths, n_bars, delta, source,
                       rand_entry=rand_entry, on_path=_on_path)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = _summarise(summ, control_id)
    (OUT_DIR / f"{control_id}.json").write_text(json.dumps(
        {"summary": summary, "paths": [asdict(p) for p in summ.paths]},
        indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))

    if control_id == "C0":
        sig = summary["median_dispersion_r"]
        nhat = summary["median_trade_count"]
        if sig and nhat:
            d = compute_deltas(sig, nhat)
            DELTAS_PATH.write_text(json.dumps(
                {**d, "sigma_r": sig, "n_hat": nhat,
                 "economic_effect_floor_2x": summary["economic_effect_floor_2x"]},
                indent=2))
            print("CHECKPOINT: C0 deltas — "
                  f"sigma_r={sig:.6g} n_hat={nhat} "
                  f"dC1={d['C1']:.6g} dC2={d['C2']:.6g} dC3={d['C3']:.6g} "
                  f"econ_floor_2x={summary['economic_effect_floor_2x']}")

    print(f"CHECKPOINT: {control_id} COMPLETE — "
          f"detection={summary['detection_rate']} mc_sig={summary['mc_significant_rate']} "
          f"remove={summary['remove_rate']} n_error={summary['n_error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
