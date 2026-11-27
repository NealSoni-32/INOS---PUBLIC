"""Streamlit dashboard.

Five pages — Overview, Trades, Performance, Journal, Backtest — over the same
journal database and data pipeline the bot uses, so what you see here is what
the bot saw.

Run it with ``python main.py dashboard`` (or ``streamlit run dashboard/app.py``).

The dashboard is read-only with one exception: the Backtest page runs a backtest
on demand. It never places an order and never touches live trading.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any, Final

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis.trade_journal import TradeJournal
from config.logging_setup import setup_logging
from config.settings import ALL_SYMBOLS, CAPITAL, JOURNAL_DB_PATH, MARKETS

logger = logging.getLogger(__name__)

# --- Theme -------------------------------------------------------------------
BG: Final[str] = "#0e1117"
PANEL: Final[str] = "#161a25"
GREEN: Final[str] = "#26a69a"
RED: Final[str] = "#ef5350"
YELLOW: Final[str] = "#f4c025"
TEXT: Final[str] = "#d1d4dc"
MUTED: Final[str] = "#787b86"
GRID: Final[str] = "#2a2e39"

REGIME_COLOURS: Final[dict[str, str]] = {
    "TRENDING": GREEN,
    "RANGING": YELLOW,
    "VOLATILE": RED,
    "UNKNOWN": MUTED,
}

CUSTOM_CSS: Final[str] = f"""
<style>
    .stApp {{ background-color: {BG}; }}
    section[data-testid="stSidebar"] {{ background-color: {PANEL}; }}
    h1, h2, h3, h4 {{ color: {TEXT} !important; font-weight: 600; }}
    .metric-card {{
        background: {PANEL};
        border: 1px solid {GRID};
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 10px;
    }}
    .metric-label {{
        color: {MUTED}; font-size: 0.72rem; text-transform: uppercase;
        letter-spacing: 0.08em; margin-bottom: 6px;
    }}
    .metric-value {{ font-size: 1.6rem; font-weight: 700; line-height: 1.2; }}
    .metric-sub {{ color: {MUTED}; font-size: 0.75rem; margin-top: 4px; }}
    .pill {{
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 0.72rem; font-weight: 600;
    }}
    /* Stack metric cards cleanly on a phone. */
    @media (max-width: 640px) {{
        .metric-value {{ font-size: 1.25rem; }}
        .block-container {{ padding: 1rem 0.6rem; }}
    }}
</style>
"""


def money(value: float) -> str:
    """Format a rupee amount with a sign."""
    return f"₹{value:,.2f}"


def colour_for(value: float) -> str:
    """Green for profit, red for loss, muted for flat."""
    if value > 0:
        return GREEN
    if value < 0:
        return RED
    return MUTED


def metric_card(label: str, value: str, sub: str = "", colour: str = TEXT) -> str:
    """Render a metric card as HTML.

    Args:
        label: Small uppercase label.
        value: The headline value.
        sub: Optional sub-caption.
        colour: Value colour.

    Returns:
        An HTML string for ``st.markdown``.
    """
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{colour}">{value}</div>{sub_html}</div>'
    )


def style_figure(figure: go.Figure, height: int = 380) -> go.Figure:
    """Apply the dark theme to a Plotly figure.

    Args:
        figure: The figure to style.
        height: Chart height in pixels.

    Returns:
        The styled figure.
    """
    figure.update_layout(
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font={"color": TEXT, "size": 12},
        height=height,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        hovermode="x unified",
        legend={"bgcolor": PANEL, "bordercolor": GRID, "borderwidth": 1},
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return figure


@st.cache_resource
def get_journal() -> TradeJournal:
    """Return a cached journal handle."""
    return TradeJournal(JOURNAL_DB_PATH)


@st.cache_data(ttl=30)
def load_trades() -> pd.DataFrame:
    """Load all trades, cached briefly so the page stays responsive."""
    return get_journal().fetch_trades()


@st.cache_data(ttl=30)
def load_adaptations() -> pd.DataFrame:
    """Load the adaptation log, cached briefly."""
    return get_journal().fetch_adaptations(limit=100)


def equity_from_trades(trades: pd.DataFrame, starting: float = CAPITAL) -> pd.DataFrame:
    """Build an equity curve from journalled trades.

    Args:
        trades: Journal rows, oldest first.
        starting: Starting capital.

    Returns:
        Columns ``timestamp``, ``equity``, ``peak``, ``drawdown``, ``drawdown_pct``.
    """
    if trades.empty:
        return pd.DataFrame(columns=["timestamp", "equity", "peak", "drawdown", "drawdown_pct"])

    curve = trades[["timestamp", "pnl"]].copy().sort_values("timestamp")
    curve["equity"] = starting + curve["pnl"].cumsum()

    anchor = pd.DataFrame(
        [{"timestamp": curve["timestamp"].iloc[0] - timedelta(minutes=1), "equity": starting, "pnl": 0.0}]
    )
    curve = pd.concat([anchor, curve], ignore_index=True)

    curve["peak"] = curve["equity"].cummax()
    curve["drawdown"] = curve["equity"] - curve["peak"]
    curve["drawdown_pct"] = curve["drawdown"] / curve["peak"] * 100
    return curve


# --- Pages -------------------------------------------------------------------


def page_overview(trades: pd.DataFrame) -> None:
    """Render the OVERVIEW page: capital, daily P&L, positions, regime."""
    st.header("Overview")

    starting = CAPITAL
    net = float(trades["pnl"].sum()) if not trades.empty else 0.0
    capital = starting + net

    today = date.today()
    todays = trades[trades["timestamp"].dt.date == today] if not trades.empty else trades
    daily_pnl = float(todays["pnl"].sum()) if not todays.empty else 0.0

    columns = st.columns(4)
    with columns[0]:
        st.markdown(
            metric_card("Capital", money(capital), f"Started at {money(starting)}", colour_for(net)),
            unsafe_allow_html=True,
        )
    with columns[1]:
        st.markdown(
            metric_card(
                "Today's P&L",
                money(daily_pnl),
                f"{len(todays)} trade(s) closed today",
                colour_for(daily_pnl),
            ),
            unsafe_allow_html=True,
        )
    with columns[2]:
        total_return = net / starting * 100 if starting else 0.0
        st.markdown(
            metric_card("Total return", f"{total_return:+.2f}%", money(net), colour_for(net)),
            unsafe_allow_html=True,
        )
    with columns[3]:
        win_rate = float((trades["pnl"] > 0).mean() * 100) if not trades.empty else 0.0
        st.markdown(
            metric_card(
                "Win rate",
                f"{win_rate:.1f}%",
                f"{len(trades)} trades",
                GREEN if win_rate >= 50 else (YELLOW if win_rate >= 40 else RED),
            ),
            unsafe_allow_html=True,
        )

    st.markdown("### Market regime")
    st.caption(
        "Live regime needs a data fetch. This reads what the bot recorded on its most recent trade "
        "per instrument."
    )

    regime_columns = st.columns(len(MARKETS))
    for column, symbol in zip(regime_columns, MARKETS):
        recent = trades[trades["symbol"] == symbol] if not trades.empty else pd.DataFrame()
        regime = str(recent["regime"].iloc[-1]) if not recent.empty else "UNKNOWN"
        when = f"as of {recent['timestamp'].iloc[-1]:%d %b %H:%M}" if not recent.empty else "no trades yet"
        with column:
            st.markdown(
                metric_card(symbol, regime.title(), when, REGIME_COLOURS.get(regime, MUTED)),
                unsafe_allow_html=True,
            )

    st.markdown("### Open positions")
    st.info(
        "Open positions live in the running bot's memory. Start the bot with `python main.py paper` "
        "and query them with the Telegram `/status` command. This dashboard reads closed trades from "
        "the journal.",
        icon="ℹ️",
    )

    if not trades.empty:
        st.markdown("### Recent activity")
        recent = trades.tail(8).sort_values("timestamp", ascending=False)
        st.dataframe(
            recent[["timestamp", "symbol", "direction", "entry", "exit", "pnl", "exit_reason", "regime"]],
            width="stretch",
            hide_index=True,
        )


def page_trades(trades: pd.DataFrame) -> None:
    """Render the TRADES page: a filterable table of every trade."""
    st.header("Trades")

    if trades.empty:
        st.info("No trades recorded yet. Run `python main.py paper` or a backtest to populate the journal.")
        return

    filters = st.columns([1, 1, 1, 2])
    with filters[0]:
        symbols = st.multiselect("Symbol", sorted(trades["symbol"].unique()), default=[])
    with filters[1]:
        directions = st.multiselect("Direction", sorted(trades["direction"].unique()), default=[])
    with filters[2]:
        modes = st.multiselect("Mode", sorted(trades["mode"].unique()), default=[])
    with filters[3]:
        earliest, latest = trades["timestamp"].min().date(), trades["timestamp"].max().date()
        date_range = st.date_input("Date range", value=(earliest, latest), min_value=earliest, max_value=latest)

    filtered = trades.copy()
    if symbols:
        filtered = filtered[filtered["symbol"].isin(symbols)]
    if directions:
        filtered = filtered[filtered["direction"].isin(directions)]
    if modes:
        filtered = filtered[filtered["mode"].isin(modes)]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        filtered = filtered[
            (filtered["timestamp"].dt.date >= start) & (filtered["timestamp"].dt.date <= end)
        ]

    if filtered.empty:
        st.warning("No trades match those filters.")
        return

    net = float(filtered["pnl"].sum())
    wins = int((filtered["pnl"] > 0).sum())
    summary = st.columns(4)
    with summary[0]:
        st.markdown(metric_card("Trades", str(len(filtered)), colour=TEXT), unsafe_allow_html=True)
    with summary[1]:
        st.markdown(metric_card("Net P&L", money(net), colour=colour_for(net)), unsafe_allow_html=True)
    with summary[2]:
        rate = wins / len(filtered) * 100
        st.markdown(
            metric_card("Win rate", f"{rate:.1f}%", f"{wins}W / {len(filtered) - wins}L",
                        GREEN if rate >= 50 else RED),
            unsafe_allow_html=True,
        )
    with summary[3]:
        costs = float(filtered["costs"].sum())
        st.markdown(metric_card("Costs paid", money(costs), colour=YELLOW), unsafe_allow_html=True)

    display = filtered.sort_values("timestamp", ascending=False)[
        ["timestamp", "symbol", "direction", "quantity", "entry", "exit", "pnl",
         "costs", "r_multiple", "exit_reason", "regime", "hold_time_minutes", "reason"]
    ]

    st.dataframe(
        display.style.map(
            lambda v: f"color: {colour_for(v)}" if isinstance(v, (int, float)) else "",
            subset=["pnl", "r_multiple"],
        ).format({
            "entry": "{:,.2f}", "exit": "{:,.2f}", "pnl": "₹{:,.2f}",
            "costs": "₹{:,.2f}", "r_multiple": "{:+.2f}R", "hold_time_minutes": "{:.0f}m",
        }),
        width="stretch",
        hide_index=True,
        height=460,
    )

    st.download_button(
        "Download CSV",
        display.to_csv(index=False).encode("utf-8"),
        file_name=f"trades_{date.today():%Y%m%d}.csv",
        mime="text/csv",
    )


def page_performance(trades: pd.DataFrame) -> None:
    """Render the PERFORMANCE page: equity, drawdown, win rate, profit factor."""
    st.header("Performance")

    if trades.empty:
        st.info("No trades recorded yet.")
        return

    curve = equity_from_trades(trades)

    st.markdown("### Equity curve")
    profitable = curve["equity"].iloc[-1] >= CAPITAL
    line = GREEN if profitable else RED

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=curve["timestamp"], y=curve["equity"], mode="lines", name="Equity",
            line={"color": line, "width": 2},
            fill="tozeroy", fillcolor=f"rgba({'38,166,154' if profitable else '239,83,80'},0.12)",
        )
    )
    figure.add_hline(y=CAPITAL, line={"color": MUTED, "dash": "dash", "width": 1})
    figure.update_yaxes(title="Equity (₹)")
    st.plotly_chart(style_figure(figure), width="stretch")

    left, right = st.columns(2)

    with left:
        st.markdown("### Drawdown")
        dd = go.Figure()
        dd.add_trace(
            go.Scatter(
                x=curve["timestamp"], y=curve["drawdown_pct"], mode="lines", name="Drawdown",
                line={"color": RED, "width": 1.5}, fill="tozeroy", fillcolor="rgba(239,83,80,0.25)",
            )
        )
        dd.update_yaxes(title="Drawdown (%)")
        st.plotly_chart(style_figure(dd, height=300), width="stretch")

    with right:
        st.markdown("### Win rate over time")
        rolling = trades.copy().sort_values("timestamp")
        window = min(10, max(2, len(rolling) // 2))
        rolling["win"] = (rolling["pnl"] > 0).astype(float)
        rolling["win_rate"] = rolling["win"].rolling(window, min_periods=1).mean() * 100

        wr = go.Figure()
        wr.add_trace(
            go.Scatter(
                x=rolling["timestamp"], y=rolling["win_rate"], mode="lines+markers",
                name=f"{window}-trade win rate", line={"color": GREEN, "width": 2},
                marker={"size": 4},
            )
        )
        wr.add_hline(y=50, line={"color": MUTED, "dash": "dash", "width": 1})
        wr.add_hline(y=45, line={"color": YELLOW, "dash": "dot", "width": 1},
                     annotation_text="adapt floor", annotation_font_color=YELLOW)
        wr.update_yaxes(title="Win rate (%)", range=[0, 100])
        st.plotly_chart(style_figure(wr, height=300), width="stretch")

    st.markdown("### Profit factor trend")
    st.caption("Cumulative gross profit divided by gross loss, recomputed after each trade.")
    ordered = trades.sort_values("timestamp").copy()
    profits = ordered["pnl"].clip(lower=0).cumsum()
    losses = (-ordered["pnl"].clip(upper=0)).cumsum()
    ordered["profit_factor"] = (profits / losses.replace(0, pd.NA)).astype(float)

    pf = go.Figure()
    pf.add_trace(
        go.Scatter(
            x=ordered["timestamp"], y=ordered["profit_factor"], mode="lines+markers",
            name="Profit factor", line={"color": YELLOW, "width": 2}, marker={"size": 4},
        )
    )
    pf.add_hline(y=1.0, line={"color": MUTED, "dash": "dash", "width": 1},
                 annotation_text="breakeven", annotation_font_color=MUTED)
    pf.update_yaxes(title="Profit factor")
    st.plotly_chart(style_figure(pf, height=320), width="stretch")

    st.markdown("### By regime")
    by_regime = (
        trades.groupby("regime")
        .agg(trades_count=("pnl", "size"), net_pnl=("pnl", "sum"), win_rate=("pnl", lambda s: (s > 0).mean() * 100))
        .reset_index()
    )
    bars = go.Figure()
    bars.add_trace(
        go.Bar(
            x=by_regime["regime"], y=by_regime["net_pnl"],
            marker_color=[colour_for(v) for v in by_regime["net_pnl"]],
            text=[f"{money(v)}<br>{c} trades" for v, c in zip(by_regime["net_pnl"], by_regime["trades_count"])],
            textposition="auto",
        )
    )
    bars.update_yaxes(title="Net P&L (₹)")
    st.plotly_chart(style_figure(bars, height=320), width="stretch")


def page_journal(trades: pd.DataFrame) -> None:
    """Render the JOURNAL page: weekly review, mistake patterns, adaptations."""
    st.header("Journal")
    journal = get_journal()

    week_ending = st.date_input("Week ending", value=date.today())
    summary = journal.weekly_summary(week_ending)

    if not summary.get("trades"):
        st.info(f"No trades in the week ending {week_ending}.")
    else:
        cards = st.columns(4)
        with cards[0]:
            st.markdown(
                metric_card("Net P&L", money(summary["net_pnl"]), colour=colour_for(summary["net_pnl"])),
                unsafe_allow_html=True,
            )
        with cards[1]:
            st.markdown(
                metric_card("Win rate", f"{summary['win_rate']:.1f}%",
                            f"{summary['wins']}W / {summary['losses']}L",
                            GREEN if summary["win_rate"] >= 50 else RED),
                unsafe_allow_html=True,
            )
        with cards[2]:
            pf = summary["profit_factor"]
            st.markdown(
                metric_card("Profit factor", "inf" if pf == float("inf") else f"{pf:.2f}",
                            colour=GREEN if pf >= 1 else RED),
                unsafe_allow_html=True,
            )
        with cards[3]:
            st.markdown(
                metric_card("Avg hold", f"{summary['avg_hold_minutes']:.0f} min",
                            f"{summary['trades']} trades", TEXT),
                unsafe_allow_html=True,
            )

        st.markdown("### Mistake patterns")
        if summary.get("mistakes"):
            for mistake in summary["mistakes"]:
                icon = "🚨" if mistake["severity"] == "critical" else "⚠️"
                st.warning(f"{icon} {mistake['message']}")
        else:
            st.success("✅ No loss patterns detected this week.")

    st.markdown("### Adaptations log")
    st.caption("Every automatic change the adaptive engine made, and why.")
    adaptations = load_adaptations()
    if adaptations.empty:
        st.info("No adaptations yet. The engine needs enough trades in a week before it will act.")
    else:
        for row in adaptations.itertuples():
            with st.expander(f"🔧 {row.timestamp:%d %b %Y %H:%M} — {row.change}"):
                st.write(row.explanation)
                st.caption(f"Trigger: `{row.trigger}`")

    st.markdown("### All journal entries")
    if trades.empty:
        st.info("No entries yet.")
    else:
        st.dataframe(
            trades.sort_values("timestamp", ascending=False)[
                ["timestamp", "symbol", "direction", "pnl", "regime", "exit_reason", "reason"]
            ],
            width="stretch",
            hide_index=True,
            height=340,
        )


def page_backtest() -> None:
    """Render the BACKTEST page: configure and run a backtest inline."""
    from strategies.factory import STRATEGY_LABELS, available_strategies

    st.header("Backtest")
    st.caption("Runs the same engine as the CLI. Never places an order.")

    strategies = available_strategies()

    controls = st.columns(5)
    with controls[0]:
        strategy_name = st.selectbox(
            "Strategy", strategies, format_func=lambda s: STRATEGY_LABELS.get(s, s)
        )
    is_swing = strategy_name in ("swing_ema", "swing_ema_crossover")
    with controls[1]:
        symbol = st.selectbox("Symbol", ALL_SYMBOLS)  # GOLD still testable here
    with controls[2]:
        # Swing runs on daily bars; intraday strategies on 5m.
        tf_options = ["5m", "1h", "4h", "1d"]
        timeframe = st.selectbox("Timeframe", tf_options, index=3 if is_swing else 0)
    with controls[3]:
        days = st.number_input(
            "Days", min_value=5, max_value=3650, value=1825 if is_swing else 59, step=1
        )
    with controls[4]:
        capital = st.number_input("Capital (₹)", min_value=10_000, value=int(CAPITAL), step=10_000)

    # Filters are strategy-specific.
    params: dict[str, object] = {}
    with st.expander("Filters"):
        if is_swing:
            cols = st.columns(4)
            with cols[0]:
                params["fast_ema"] = st.slider("Fast EMA", 5, 15, 9)
            with cols[1]:
                params["slow_ema"] = st.slider("Slow EMA", 18, 34, 21)
            with cols[2]:
                params["adx_threshold"] = st.slider("ADX threshold", 0.0, 30.0, 20.0, 5.0)
            with cols[3]:
                params["confirm_window"] = st.slider("Confirm window (days)", 1, 10, 5)
        elif strategy_name in ("orb", "opening_range_breakout"):
            cols = st.columns(4)
            with cols[0]:
                params["range_minutes"] = st.select_slider("Opening range (min)", [15, 30, 45], value=15)
            with cols[1]:
                params["risk_reward"] = st.slider("Risk:reward target", 1.0, 3.0, 1.5, 0.5)
            with cols[2]:
                params["stop_range_fraction"] = st.slider("Stop (fraction of range)", 0.25, 1.0, 0.5, 0.25)
            with cols[3]:
                params["use_trend_filter"] = st.checkbox("Trend filter", value=True)
        else:
            cols = st.columns(3)
            with cols[0]:
                params["consecutive_candles"] = st.slider("Consecutive candles", 3, 6, 4)
            with cols[1]:
                params["min_body_ratio"] = st.slider("Min body ratio", 0.1, 0.7, 0.35, 0.05)
            with cols[2]:
                params["trade_ranging"] = st.checkbox("Trade ranging markets", value=False)

    if not st.button("Run backtest", type="primary"):
        return

    from backtesting.backtest_engine import BacktestEngine
    from data.dhan_fetcher import DhanFetcher
    from strategies.factory import create_strategy

    with st.spinner(f"Fetching {days}d of {symbol} {timeframe} and simulating..."):
        try:
            df = DhanFetcher().fetch_historical(symbol, timeframe, int(days))
            strategy = create_strategy(strategy_name, symbol, params=params)
            engine = BacktestEngine(strategy, capital=float(capital))
            result = engine.run(df, symbol, timeframe)
        except Exception as exc:
            logger.exception("Dashboard backtest failed: %s", exc)
            st.error(f"Backtest failed: {exc}")
            return

    stats = result.stats
    if not stats.get("total_trades"):
        st.warning("No trades were taken over this window — the filters never lined up.")
        return

    cards = st.columns(5)
    metrics = [
        ("Net P&L", money(stats["net_pnl"]), f"{stats['return_pct']:+.2f}%", colour_for(stats["net_pnl"])),
        ("Trades", str(stats["total_trades"]), f"{stats['wins']}W / {stats['losses']}L", TEXT),
        ("Win rate", f"{stats['win_rate']:.1f}%", "", GREEN if stats["win_rate"] >= 50 else RED),
        ("Profit factor", f"{stats['profit_factor_net']:.2f}", "net of costs",
         GREEN if stats["profit_factor_net"] >= 1 else RED),
        ("Max drawdown", f"{stats['max_drawdown_pct']:.2f}%", money(stats["max_drawdown"]), RED),
    ]
    for column, (label, value, sub, colour) in zip(cards, metrics):
        with column:
            st.markdown(metric_card(label, value, sub, colour), unsafe_allow_html=True)

    curve = result.equity_curve
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=curve["timestamp"], y=curve["equity"], mode="lines",
            line={"color": GREEN if stats["net_pnl"] >= 0 else RED, "width": 2}, name="Equity",
        )
    )
    figure.add_hline(y=result.starting_capital, line={"color": MUTED, "dash": "dash", "width": 1})
    figure.update_yaxes(title="Equity (₹)")
    st.plotly_chart(style_figure(figure), width="stretch")

    st.markdown("### Trades")
    st.dataframe(result.trades_dataframe(), width="stretch", hide_index=True, height=300)

    with st.expander("Full report"):
        st.code(result.summary_text())


def page_pairs() -> None:
    """Render the PAIRS page: cointegration status and live spread z-scores."""
    from data.dhan_fetcher import DhanFetcher
    from strategies.pairs_trading import PAIRS, SCREENING_DAYS, build_spread_df, find_cointegrated_pairs

    st.header("Pairs Trading")
    st.caption(
        "Engle-Granger cointegration screen + live spread z-scores. Backtest results: "
        "run `python main.py backtest --symbol PAIRS --strategy pairs` or see TUNING_LOG.md."
    )

    if not st.button("Fetch data & screen pairs", type="primary"):
        st.info("Fetches ~2 years of daily data per symbol and tests all 7 candidate pairs live.")
        return

    fetcher = DhanFetcher()
    symbols = sorted({s for a, b, _ in PAIRS for s in (a, b)})
    price_data: dict[str, Any] = {}
    with st.spinner(f"Fetching {len(symbols)} symbols..."):
        for symbol in symbols:
            try:
                price_data[symbol] = fetcher.fetch_historical(symbol, "1d", SCREENING_DAYS + 30)
            except Exception as exc:
                logger.warning("Pairs dashboard: could not fetch %s: %s", symbol, exc)

    results = find_cointegrated_pairs(price_data, PAIRS)

    st.markdown("### Cointegration status")
    rows = []
    for r in results:
        z_now = None
        if r.cointegrated and r.symbol_a in price_data and r.symbol_b in price_data:
            spread = build_spread_df(price_data[r.symbol_a], price_data[r.symbol_b], r.beta)
            window = spread["close"].rolling(60)
            z_series = (spread["close"] - window.mean()) / window.std()
            if not z_series.empty and pd.notna(z_series.iloc[-1]):
                z_now = round(float(z_series.iloc[-1]), 2)
        rows.append(
            {
                "Pair": r.label, "Legs": f"{r.symbol_a}/{r.symbol_b}", "p-value": r.pvalue,
                "Beta": r.beta, "Cointegrated": "Yes" if r.cointegrated else "No",
                "Current z-score": z_now if z_now is not None else "-",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    passed = [r for r in results if r.cointegrated]
    st.caption(
        f"{len(passed)}/{len(results)} candidate pairs cointegrated (p<0.05) on the trailing "
        f"{SCREENING_DAYS}-day screen. |z| >= 2.0 arms an entry; a pair already past the screen "
        f"trades that spread until the next re-screen."
    )

    st.markdown("### Open pair positions")
    st.info(
        "Open positions live in the running bot's memory, same as every other strategy on this "
        "dashboard — start `python main.py paper --strategy pairs` and check via Telegram `/status`. "
        "This page shows the live screen, not a running session's state.",
        icon="ℹ️",
    )


# --- Entry point -------------------------------------------------------------


def main() -> None:
    """Configure the page and route to the selected view."""
    st.set_page_config(
        page_title="TradingBot",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    setup_logging()

    st.sidebar.title("📈 TradingBot")
    st.sidebar.caption("Candle momentum · Indian markets")

    page = st.sidebar.radio(
        "Page", ["Overview", "Trades", "Performance", "Journal", "Backtest", "Pairs"],
        label_visibility="collapsed",
    )

    if st.sidebar.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()

    trades = load_trades()
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Journal: `{JOURNAL_DB_PATH.name}`")
    st.sidebar.caption(f"{len(trades)} trade(s) recorded")
    st.sidebar.caption(f"Updated {datetime.now():%H:%M:%S}")

    if page == "Overview":
        page_overview(trades)
    elif page == "Trades":
        page_trades(trades)
    elif page == "Performance":
        page_performance(trades)
    elif page == "Journal":
        page_journal(trades)
    elif page == "Pairs":
        page_pairs()
    else:
        page_backtest()


if __name__ == "__main__":
    main()
