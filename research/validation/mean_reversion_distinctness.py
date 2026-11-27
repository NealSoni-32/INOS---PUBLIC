"""Empirical distinctness diagnostic: mean_reversion vs post_selloff_reversion.

Pre-registered in Brain/06 Decisions/Decision - Mean Reversion Distinctness
Diagnostic.md (frozen-block hash 36112dec1c82ef1399a601692889555b2b855d3759b097d546645c8d3b65fb77).
Training data only (timestamp <= 2025-01-30). Deterministic. Never reads the
spent Epoch B holdout. Writes research/reports/mean_reversion_distinctness.json.

    python -m research.validation.mean_reversion_distinctness
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_END = "2025-01-30"
SYMBOLS = ("NIFTY", "BANKNIFTY", "NIFTYBEES")
TIMEFRAME = "1d"
OUT = Path(__file__).resolve().parents[1] / "reports" / "mean_reversion_distinctness.json"

# pre-registered thresholds (this diagnostic only; not policy)
OVERLAP_FAIL = 0.40
CORR_FAIL = 0.60
MIN_SIGNALS = 10
MIN_MATCHED = 10


def _training_frame(symbol: str) -> pd.DataFrame:
    df = pd.read_parquet(f"data/cache/{symbol}_{TIMEFRAME}_dhan.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"] <= TRAIN_END].sort_values("timestamp").reset_index(drop=True)
    return df


def _jaccard_pm1(dates_a: set, dates_b: set) -> float:
    """Symmetric Jaccard of two date sets with a +/-1 calendar-day tolerance
    on the intersection (union stays exact)."""
    if not dates_a and not dates_b:
        return 0.0
    b_expanded = set()
    for d in dates_b:
        b_expanded |= {d - pd.Timedelta(days=1), d, d + pd.Timedelta(days=1)}
    a_expanded = set()
    for d in dates_a:
        a_expanded |= {d - pd.Timedelta(days=1), d, d + pd.Timedelta(days=1)}
    inter = len(dates_a & b_expanded) + len(dates_b & a_expanded)
    union = len(dates_a | dates_b)
    return inter / (2 * union) if union else 0.0


def _mr_signal_dates(df: pd.DataFrame) -> set:
    """mean_reversion trigger: Wilder RSI(2) on the LAST COMPLETED bar < 10."""
    from strategies.mean_reversion import wilder_rsi

    rsi = wilder_rsi(df["close"], 2).to_numpy()
    out = set()
    for i in range(2, len(df) - 1):          # signal on bar i-> entry next bar
        if np.isfinite(rsi[i]) and rsi[i] < 10.0:
            out.add(df["timestamp"].iloc[i + 1].normalize())
    return out


def _ps_signal_dates(df: pd.DataFrame) -> set:
    """post_selloff trigger: daily-return z-score over the prior 100 bars
    <= -2.0 AND close >= its 200-DMA (reconstructed from the shipped rule)."""
    c = df["close"].astype(float)
    ret = c.pct_change()
    base = ret.shift(1)                       # [t-100, t-1], no same-bar
    z = (ret - base.rolling(100).mean()) / base.rolling(100).std()
    sma200 = c.rolling(200).mean()
    trig = (z <= -2.0) & (c >= sma200)
    out = set()
    idx = np.where(trig.to_numpy())[0]
    for i in idx:
        if i + 1 < len(df):
            out.add(df["timestamp"].iloc[i + 1].normalize())
    return out


def _trades(strategy_name: str, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    from research.audit.engine import run_strategy

    res = run_strategy(strategy_name, symbol, TIMEFRAME, {(symbol, TIMEFRAME): df})
    tr = res.trades_dataframe()
    if tr.empty:
        return pd.DataFrame(columns=["date", "r_multiple"])
    out = pd.DataFrame({
        "date": pd.to_datetime(tr["entry_time"]).dt.normalize(),
        "r_multiple": tr["r_multiple"].astype(float),
    })
    return out


def main() -> int:
    mr_sig: set = set()
    ps_sig: set = set()
    mr_tr = []
    ps_tr = []
    per_symbol = {}
    for sym in SYMBOLS:
        df = _training_frame(sym)
        a, b = _mr_signal_dates(df), _ps_signal_dates(df)
        mr_sig |= a
        ps_sig |= b
        t_mr = _trades("mean_reversion", sym, df)
        t_ps = _trades("post_selloff_reversion", sym, df)
        mr_tr.append(t_mr)
        ps_tr.append(t_ps)
        per_symbol[sym] = {
            "training_bars": int(len(df)),
            "mr_signal_dates": len(a), "ps_signal_dates": len(b),
            "mr_trades": int(len(t_mr)), "ps_trades": int(len(t_ps)),
        }

    mr_trades = pd.concat(mr_tr, ignore_index=True) if mr_tr else pd.DataFrame()
    ps_trades = pd.concat(ps_tr, ignore_index=True) if ps_tr else pd.DataFrame()

    m1 = _jaccard_pm1(mr_sig, ps_sig)
    m2 = _jaccard_pm1(
        set(mr_trades["date"]) if len(mr_trades) else set(),
        set(ps_trades["date"]) if len(ps_trades) else set(),
    )

    # M3: matched-trade return correlation (+/-1 day matched pairs, date-mean r)
    matched = []
    if len(mr_trades) and len(ps_trades):
        mr_by_date = mr_trades.groupby("date")["r_multiple"].mean()
        ps_by_date = ps_trades.groupby("date")["r_multiple"].mean()
        for d, rv in mr_by_date.items():
            for dd in (d - pd.Timedelta(days=1), d, d + pd.Timedelta(days=1)):
                if dd in ps_by_date.index:
                    matched.append((rv, float(ps_by_date.loc[dd])))
                    break
    n_matched = len(matched)
    if n_matched >= 2:
        a = np.array([x[0] for x in matched]); b = np.array([x[1] for x in matched])
        m3 = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    else:
        m3 = float("nan")

    # M4: existing INOS metric (best-effort; corroboration only)
    m4 = None
    try:
        from research.distinctness import screen_distinctness  # noqa: F401
        m4 = {"status": "not_run_here",
              "note": "screen_distinctness needs a hypothesis card + policy context; "
                      "run via _apply_distinctness_gate at SELECT. M1-M3 stand alone."}
    except Exception as exc:  # noqa: BLE001
        m4 = {"status": "unavailable", "error": str(exc)}

    n_mr_sig, n_ps_sig = len(mr_sig), len(ps_sig)
    inconclusive = (n_matched < MIN_MATCHED) or (n_mr_sig < MIN_SIGNALS) or (n_ps_sig < MIN_SIGNALS)
    fail = (max(m1, m2) > OVERLAP_FAIL) and (np.isfinite(m3) and m3 > CORR_FAIL)
    if inconclusive:
        verdict = "INCONCLUSIVE"
    elif fail:
        verdict = "FAIL"
    else:
        verdict = "PASS"

    result = {
        "prereg_hash": "36112dec1c82ef1399a601692889555b2b855d3759b097d546645c8d3b65fb77",
        "train_end": TRAIN_END, "symbols": list(SYMBOLS),
        "thresholds": {"overlap_fail_gt": OVERLAP_FAIL, "corr_fail_gt": CORR_FAIL,
                       "min_signals": MIN_SIGNALS, "min_matched_pairs": MIN_MATCHED},
        "M1_signal_date_overlap_jaccard_pm1": round(m1, 4),
        "M2_trade_entry_overlap_jaccard_pm1": round(m2, 4),
        "M3_matched_trade_return_correlation": (round(m3, 4) if np.isfinite(m3) else None),
        "M3_n_matched_pairs": n_matched,
        "M4_existing_inos_metric": m4,
        "mr_total_signal_dates": n_mr_sig, "ps_total_signal_dates": n_ps_sig,
        "mr_total_trades": int(len(mr_trades)), "ps_total_trades": int(len(ps_trades)),
        "per_symbol": per_symbol,
        "VERDICT": verdict,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ===========================================================================
# Adversarial-review finalization (CEO 2026-09-01) — raw counts + exit asym.
# All TRAINING-ONLY. No holdout. No threshold/interpretation change. Run:
#   python -c "from research.validation.mean_reversion_distinctness import \
#             finalization_main; raise SystemExit(finalization_main())"
# writes research/reports/mean_reversion_distinctness_finalization.json
# ===========================================================================

def _mr_signal_dates_list(df: pd.DataFrame) -> list:
    from strategies.mean_reversion import wilder_rsi
    rsi = wilder_rsi(df["close"], 2).to_numpy()
    return [df["timestamp"].iloc[i + 1].normalize()
            for i in range(2, len(df) - 1)
            if np.isfinite(rsi[i]) and rsi[i] < 10.0]


def _ps_signal_dates_list(df: pd.DataFrame) -> list:
    c = df["close"].astype(float)
    ret = c.pct_change(); base = ret.shift(1)
    z = (ret - base.rolling(100).mean()) / base.rolling(100).std()
    sma200 = c.rolling(200).mean()
    idx = np.where(((z <= -2.0) & (c >= sma200)).to_numpy())[0]
    return [df["timestamp"].iloc[i + 1].normalize() for i in idx if i + 1 < len(df)]


def raw_frequency_report() -> dict:
    """Per-strategy raw counts (signals, trades, per-year, by symbol, by
    symbol/year), the overlap, and the matched-pair count + ceiling."""
    fns = {"mean_reversion": _mr_signal_dates_list,
           "post_selloff_reversion": _ps_signal_dates_list}
    rep: dict = {"train_end": TRAIN_END, "symbols": list(SYMBOLS), "by_strategy": {}}
    trade_dates = {}
    tot_yrs = 0.0
    for sym in SYMBOLS:
        df = _training_frame(sym)
        tot_yrs += (df["timestamp"].max() - df["timestamp"].min()).days / 365.25
    for label, fn in fns.items():
        sig_all, tr_all, by_sym, by_sy = [], [], {}, {}
        for sym in SYMBOLS:
            df = _training_frame(sym)
            sd = fn(df)
            td = _trades(label, sym, df)
            sig_all += sd
            tr_all.append(td)
            yrs = (df["timestamp"].max() - df["timestamp"].min()).days / 365.25
            by_sym[sym] = {
                "signals": len(sd), "unique_signal_dates": len(set(sd)),
                "trades": int(len(td)), "unique_trade_entry_dates": int(td["date"].nunique()),
                "signals_per_year": round(len(sd) / yrs, 2), "trades_per_year": round(len(td) / yrs, 2),
            }
            for d in sd:
                by_sy.setdefault(f"{sym}/{d.year}", {"signals": 0, "trades": 0})["signals"] += 1
            for d in td["date"]:
                by_sy.setdefault(f"{sym}/{d.year}", {"signals": 0, "trades": 0})["trades"] += 1
        trdf = pd.concat(tr_all, ignore_index=True) if tr_all else pd.DataFrame(columns=["date", "r_multiple"])
        trade_dates[label] = set(trdf["date"])
        rep["by_strategy"][label] = {
            "total_signals": len(sig_all), "unique_signal_dates": len(set(sig_all)),
            "total_trades": int(len(trdf)), "unique_trade_entry_dates": int(trdf["date"].nunique()),
            "signals_per_year_pooled": round(len(sig_all) / tot_yrs, 2),
            "trades_per_year_pooled": round(len(trdf) / tot_yrs, 2),
            "by_symbol": by_sym, "by_symbol_year": dict(sorted(by_sy.items())),
            "_sig_set": set(sig_all),
        }
    a_s = rep["by_strategy"]["mean_reversion"].pop("_sig_set")
    b_s = rep["by_strategy"]["post_selloff_reversion"].pop("_sig_set")
    a_t, b_t = trade_dates["mean_reversion"], trade_dates["post_selloff_reversion"]

    def pm1(a, b):
        be = set()
        for d in b:
            be |= {d - pd.Timedelta(days=1), d, d + pd.Timedelta(days=1)}
        return len([d for d in a if d in be])

    rep["overlap"] = {
        "signal_date_exact_intersection": len(a_s & b_s),
        "signal_date_pm1": pm1(a_s, b_s),
        "trade_entry_exact_intersection": len(a_t & b_t),
        "trade_entry_pm1_matched_pairs": pm1(a_t, b_t),
        "mr_trade_dates": len(a_t), "ps_trade_dates": len(b_t),
        "matched_pair_ceiling": min(len(a_t), len(b_t)),
    }
    return rep


def exit_asymmetry_report() -> dict:
    """A (current: RSI-recovery & time-stop fill at the current bar CLOSE) vs
    B (symmetric: those exits detected on a completed bar, filled at the NEXT
    bar OPEN). Training-only. Does NOT modify the shipped strategy."""
    from backtesting.backtest_engine import BacktestEngine
    from strategies.base_strategy import ExitAction
    from strategies.mean_reversion import MeanReversionStrategy

    class _NextOpenExit(MeanReversionStrategy):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._pending = None

        def manage_position(self, position, df):
            if self._pending is not None:
                r, self._pending = self._pending, None
                return ExitAction.exit(float(df.iloc[-1]["open"]), r)
            rsi_now = float(self._rsi_frame(df)["rsi"].to_numpy()[-1])
            if np.isfinite(rsi_now) and rsi_now > float(self.params["rsi_exit"]):
                self._pending = "RSI_RECOVERY"; return None
            if position.bars_held >= int(self.params["max_hold_days"]):
                self._pending = "TIME_STOP"; return None
            return None

    def _run(cls, sym, df):
        res = BacktestEngine(cls(sym), capital=100_000).run(df, sym, "1d")
        tr = res.trades_dataframe(); st = res.stats or {}
        if tr.empty:
            return {"trades": 0, "net": 0.0, "mean_net": 0.0, "expectancy_r": 0.0, "sharpe": None, "max_dd": None}
        return {
            "trades": int(len(tr)), "net": round(float(tr["net_pnl"].sum()), 2),
            "mean_net": round(float(tr["net_pnl"].mean()), 2),
            "expectancy_r": round(float(tr["r_multiple"].mean()), 4),
            "sharpe": round(float(st.get("sharpe_ratio", st.get("sharpe", float("nan")))), 3),
            "max_dd": round(float(st.get("max_drawdown_pct", float("nan"))), 3),
        }

    out = {"train_end": TRAIN_END, "by_symbol": {}}
    tot = {"A": [0, 0.0, 0.0], "B": [0, 0.0, 0.0]}   # [trades, net, expectancy_r*trades]
    for sym in SYMBOLS:
        df = _training_frame(sym)
        A = _run(MeanReversionStrategy, sym, df)
        B = _run(_NextOpenExit, sym, df)
        out["by_symbol"][sym] = {"A_current_MOC": A, "B_symmetric_next_open": B,
                                 "delta_net": round(B["net"] - A["net"], 2),
                                 "delta_expectancy_r": round(B["expectancy_r"] - A["expectancy_r"], 4)}
        for k, r in (("A", A), ("B", B)):
            tot[k][0] += r["trades"]; tot[k][1] += r["net"]; tot[k][2] += r["expectancy_r"] * r["trades"]
    pooled = {}
    for k in ("A", "B"):
        n = tot[k][0]
        pooled[k] = {"trades": n, "net": round(tot[k][1], 2),
                     "mean_net": round(tot[k][1] / n, 2) if n else 0.0,
                     "expectancy_r": round(tot[k][2] / n, 4) if n else 0.0}
    pooled["delta_net_B_minus_A"] = round(pooled["B"]["net"] - pooled["A"]["net"], 2)
    pooled["delta_expectancy_r"] = round(pooled["B"]["expectancy_r"] - pooled["A"]["expectancy_r"], 4)
    out["pooled"] = pooled
    return out


def finalization_main() -> int:
    payload = {"raw_frequency": raw_frequency_report(), "exit_asymmetry": exit_asymmetry_report()}
    p = OUT.parent / "mean_reversion_distinctness_finalization.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps(payload, indent=2, default=str))
    return 0
