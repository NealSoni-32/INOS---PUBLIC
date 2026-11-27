"""Indian intraday trading cost model.

Models the round-trip cost of an intraday equity/index trade on an Indian
exchange: brokerage, STT, exchange transaction charges, SEBI turnover fee,
stamp duty, GST, and slippage.

Two deliberate choices worth flagging:

* **GST base.** GST (18%) is levied on brokerage *plus* exchange transaction
  charges *plus* the SEBI fee — not on brokerage alone. Charging it on brokerage
  alone understates cost, so that is the default. Set
  ``CostConfig.gst_on_brokerage_only=True`` for the simpler (optimistic) rule.
* **Side-specific levies.** STT is charged on the sell leg only and stamp duty on
  the buy leg only, for both LONG and SHORT — a short's *entry* is its sell leg.

Rates are the intraday equity schedule as of 2026 and are configurable; verify
against your contract note before trusting live P&L.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from config.settings import SLIPPAGE_BPS

logger = logging.getLogger(__name__)

Direction = Literal["LONG", "SHORT"]

BPS: Final[float] = 1e-4  # one basis point
CRORE: Final[float] = 1e7


@dataclass(frozen=True)
class CostConfig:
    """Rate card for Indian intraday costs.

    Attributes:
        brokerage_flat: Per-order brokerage cap in rupees.
        brokerage_pct: Per-order brokerage as a fraction of turnover.
        stt_pct: Securities Transaction Tax, sell side only.
        exchange_pct: Exchange transaction charges, both sides.
        sebi_per_crore: SEBI turnover fee in rupees per crore of turnover.
        stamp_duty_pct: Stamp duty, buy side only.
        gst_pct: GST rate applied to statutory charges.
        slippage_bps: Slippage per side, in basis points.
        gst_on_brokerage_only: Apply GST to brokerage alone (understates cost).
    """

    brokerage_flat: float = 20.0
    brokerage_pct: float = 0.0003  # 0.03%
    stt_pct: float = 0.00025  # 0.025%, sell side
    exchange_pct: float = 0.0000325  # 0.00325%
    sebi_per_crore: float = 10.0
    stamp_duty_pct: float = 0.00003  # 0.003%, buy side
    gst_pct: float = 0.18
    slippage_bps: float = SLIPPAGE_BPS
    gst_on_brokerage_only: bool = False


@dataclass
class CostBreakdown:
    """Itemised cost of one round-trip trade, in rupees.

    Attributes:
        gross_pnl: P&L before any costs, at the requested prices.
        slippage: Cost of adverse fills on both legs.
        brokerage: Brokerage on both legs.
        stt: Securities Transaction Tax (sell leg).
        exchange_charges: Exchange transaction charges (both legs).
        sebi_fee: SEBI turnover fee (both legs).
        stamp_duty: Stamp duty (buy leg).
        gst: GST on statutory charges.
        effective_entry: Entry price actually filled, after slippage.
        effective_exit: Exit price actually filled, after slippage.
    """

    gross_pnl: float = 0.0
    slippage: float = 0.0
    brokerage: float = 0.0
    stt: float = 0.0
    exchange_charges: float = 0.0
    sebi_fee: float = 0.0
    stamp_duty: float = 0.0
    gst: float = 0.0
    effective_entry: float = 0.0
    effective_exit: float = 0.0

    @property
    def total_charges(self) -> float:
        """Every cost except slippage (slippage is priced into the fills)."""
        return (
            self.brokerage
            + self.stt
            + self.exchange_charges
            + self.sebi_fee
            + self.stamp_duty
            + self.gst
        )

    @property
    def total_cost(self) -> float:
        """All-in cost of the round trip, including slippage."""
        return self.total_charges + self.slippage

    @property
    def net_pnl(self) -> float:
        """P&L after slippage and all charges."""
        return self.gross_pnl - self.total_cost

    def as_dict(self) -> dict[str, float]:
        """Return the breakdown as a flat dict, rounded to paise."""
        return {
            "gross_pnl": round(self.gross_pnl, 2),
            "slippage": round(self.slippage, 2),
            "brokerage": round(self.brokerage, 2),
            "stt": round(self.stt, 2),
            "exchange_charges": round(self.exchange_charges, 2),
            "sebi_fee": round(self.sebi_fee, 2),
            "stamp_duty": round(self.stamp_duty, 2),
            "gst": round(self.gst, 2),
            "total_charges": round(self.total_charges, 2),
            "total_cost": round(self.total_cost, 2),
            "net_pnl": round(self.net_pnl, 2),
        }


class CostModel:
    """Calculates realistic round-trip trading costs.

    Args:
        config: Rate card to use. Defaults to the standard intraday schedule.
    """

    def __init__(self, config: CostConfig | None = None) -> None:
        self.config = config or CostConfig()

    def brokerage_for_leg(self, turnover: float) -> float:
        """Brokerage for a single leg: the lower of the flat fee and the percentage.

        Args:
            turnover: Value of the leg (price * quantity), in rupees.

        Returns:
            Brokerage in rupees.
        """
        return min(self.config.brokerage_flat, turnover * self.config.brokerage_pct)

    def apply_slippage(self, price: float, side: Literal["BUY", "SELL"]) -> float:
        """Adjust a price for slippage, always against the trader.

        Args:
            price: The intended price.
            side: ``"BUY"`` fills higher, ``"SELL"`` fills lower.

        Returns:
            The realistic fill price.
        """
        drift = price * self.config.slippage_bps * BPS
        return price + drift if side == "BUY" else price - drift

    def breakdown(
        self,
        entry_price: float,
        exit_price: float,
        quantity: int,
        direction: Direction,
        apply_slippage: bool = True,
    ) -> CostBreakdown:
        """Itemise every cost of one round-trip trade.

        Args:
            entry_price: Intended entry price.
            exit_price: Intended exit price.
            quantity: Number of units traded.
            direction: ``"LONG"`` or ``"SHORT"``.
            apply_slippage: Model adverse fills on both legs.

        Returns:
            The full cost breakdown, including ``net_pnl``.

        Raises:
            ValueError: If direction is unknown or inputs are non-positive.
        """
        if direction not in ("LONG", "SHORT"):
            raise ValueError(f"direction must be 'LONG' or 'SHORT', got {direction!r}.")
        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity}.")
        if entry_price <= 0 or exit_price <= 0:
            raise ValueError("entry_price and exit_price must be positive.")

        cfg = self.config
        # A long buys at entry and sells at exit; a short does the reverse.
        entry_side: Literal["BUY", "SELL"] = "BUY" if direction == "LONG" else "SELL"
        exit_side: Literal["BUY", "SELL"] = "SELL" if direction == "LONG" else "BUY"

        fill_entry = self.apply_slippage(entry_price, entry_side) if apply_slippage else entry_price
        fill_exit = self.apply_slippage(exit_price, exit_side) if apply_slippage else exit_price

        ideal_gross = (
            (exit_price - entry_price) * quantity
            if direction == "LONG"
            else (entry_price - exit_price) * quantity
        )
        filled_gross = (
            (fill_exit - fill_entry) * quantity
            if direction == "LONG"
            else (fill_entry - fill_exit) * quantity
        )

        entry_turnover = fill_entry * quantity
        exit_turnover = fill_exit * quantity
        total_turnover = entry_turnover + exit_turnover

        buy_turnover = entry_turnover if direction == "LONG" else exit_turnover
        sell_turnover = exit_turnover if direction == "LONG" else entry_turnover

        brokerage = self.brokerage_for_leg(entry_turnover) + self.brokerage_for_leg(exit_turnover)
        stt = sell_turnover * cfg.stt_pct
        exchange_charges = total_turnover * cfg.exchange_pct
        sebi_fee = total_turnover / CRORE * cfg.sebi_per_crore
        stamp_duty = buy_turnover * cfg.stamp_duty_pct

        gst_base = brokerage if cfg.gst_on_brokerage_only else brokerage + exchange_charges + sebi_fee
        gst = gst_base * cfg.gst_pct

        return CostBreakdown(
            gross_pnl=ideal_gross,
            slippage=ideal_gross - filled_gross,
            brokerage=brokerage,
            stt=stt,
            exchange_charges=exchange_charges,
            sebi_fee=sebi_fee,
            stamp_duty=stamp_duty,
            gst=gst,
            effective_entry=fill_entry,
            effective_exit=fill_exit,
        )

    def calculate_trade_cost(
        self,
        entry_price: float,
        exit_price: float,
        quantity: int,
        direction: Direction,
        apply_slippage: bool = True,
    ) -> float:
        """Net P&L of a round-trip trade after slippage and all charges.

        Args:
            entry_price: Intended entry price.
            exit_price: Intended exit price.
            quantity: Number of units traded.
            direction: ``"LONG"`` or ``"SHORT"``.
            apply_slippage: Model adverse fills on both legs.

        Returns:
            Net P&L in rupees (negative for a loss).
        """
        result = self.breakdown(entry_price, exit_price, quantity, direction, apply_slippage)
        logger.debug(
            "Cost | %s %s @ %.2f -> %.2f | gross=%.2f cost=%.2f net=%.2f",
            direction,
            quantity,
            entry_price,
            exit_price,
            result.gross_pnl,
            result.total_cost,
            result.net_pnl,
        )
        return result.net_pnl


@dataclass(frozen=True)
class DeliveryCostConfig:
    """Rate card for Indian equity/ETF **delivery** costs (T+1 settlement, no
    same-day square-off) — as distinct from :class:`CostConfig`'s intraday
    schedule above. Discount brokers typically charge zero brokerage on
    delivery, but add a flat per-scrip Depository Participant (DP) debit on
    every sell that intraday trading never sees (delivery actually moves
    shares into/out of the demat account; intraday squares off same-day and
    never touches the depository).

    Attributes:
        brokerage_flat: Per-order brokerage cap in rupees. Zero for most
            discount brokers' delivery segment.
        brokerage_pct: Per-order brokerage as a fraction of turnover.
        stt_pct: Securities Transaction Tax, sell side only. Far lower than
            the intraday equity rate (delivery STT is charged once on the
            full value, not the intraday-squareoff rate).
        stamp_duty_pct: Stamp duty, buy side only.
        exchange_pct: Exchange transaction charges, both sides.
        sebi_per_crore: SEBI turnover fee in rupees per crore, both sides.
        dp_charge_flat: Depository Participant charge, rupees, once per sell
            leg — a flat CDSL/NSDL debit per scrip per day, independent of
            quantity or turnover. This is the one component with no intraday
            equivalent.
        gst_pct: GST rate, applied to brokerage + exchange charges + SEBI fee
            (delivery GST is not offered on a brokerage-only base).
        slippage_bps: Slippage per side, in basis points.
    """

    brokerage_flat: float = 0.0
    brokerage_pct: float = 0.0
    stt_pct: float = 0.00001  # 0.001%, sell side
    stamp_duty_pct: float = 0.00015  # 0.015%, buy side
    exchange_pct: float = 0.0000297  # 0.00297%
    sebi_per_crore: float = 10.0  # 0.0001%
    dp_charge_flat: float = 14.75
    gst_pct: float = 0.18
    slippage_bps: float = 3.0


@dataclass
class DeliveryCostBreakdown:
    """Itemised cost of one delivery round trip, in rupees.

    Same shape as :class:`CostBreakdown` plus ``dp_charge`` — the flat
    depository debit that has no intraday counterpart.
    """

    gross_pnl: float = 0.0
    slippage: float = 0.0
    brokerage: float = 0.0
    stt: float = 0.0
    exchange_charges: float = 0.0
    sebi_fee: float = 0.0
    stamp_duty: float = 0.0
    dp_charge: float = 0.0
    gst: float = 0.0
    effective_entry: float = 0.0
    effective_exit: float = 0.0

    @property
    def total_charges(self) -> float:
        """Every cost except slippage (slippage is priced into the fills)."""
        return (
            self.brokerage
            + self.stt
            + self.exchange_charges
            + self.sebi_fee
            + self.stamp_duty
            + self.dp_charge
            + self.gst
        )

    @property
    def total_cost(self) -> float:
        """All-in cost of the round trip, including slippage."""
        return self.total_charges + self.slippage

    @property
    def net_pnl(self) -> float:
        """P&L after slippage and all charges."""
        return self.gross_pnl - self.total_cost

    def as_dict(self) -> dict[str, float]:
        """Return the breakdown as a flat dict, rounded to paise."""
        return {
            "gross_pnl": round(self.gross_pnl, 2),
            "slippage": round(self.slippage, 2),
            "brokerage": round(self.brokerage, 2),
            "stt": round(self.stt, 2),
            "exchange_charges": round(self.exchange_charges, 2),
            "sebi_fee": round(self.sebi_fee, 2),
            "stamp_duty": round(self.stamp_duty, 2),
            "dp_charge": round(self.dp_charge, 2),
            "gst": round(self.gst, 2),
            "total_charges": round(self.total_charges, 2),
            "total_cost": round(self.total_cost, 2),
            "net_pnl": round(self.net_pnl, 2),
        }


class DeliveryCostModel:
    """Calculates realistic round-trip **delivery** trading costs.

    Exposes the same public interface as :class:`CostModel`
    (``apply_slippage``, ``breakdown``, ``calculate_trade_cost``,
    ``brokerage_for_leg``) so it is a drop-in replacement anywhere a
    ``cost_model`` is accepted (:class:`~backtesting.backtest_engine.BacktestEngine`,
    :class:`~execution.paper_trader.PaperTrader`) — only the rate card and the
    added DP charge differ.

    Args:
        config: Rate card to use. Defaults to the standard delivery schedule.
    """

    def __init__(self, config: DeliveryCostConfig | None = None) -> None:
        self.config = config or DeliveryCostConfig()

    def brokerage_for_leg(self, turnover: float) -> float:
        """Brokerage for a single leg: the lower of the flat fee and the percentage."""
        return min(self.config.brokerage_flat, turnover * self.config.brokerage_pct)

    def apply_slippage(self, price: float, side: Literal["BUY", "SELL"]) -> float:
        """Adjust a price for slippage, always against the trader."""
        drift = price * self.config.slippage_bps * BPS
        return price + drift if side == "BUY" else price - drift

    def breakdown(
        self,
        entry_price: float,
        exit_price: float,
        quantity: int,
        direction: Direction,
        apply_slippage: bool = True,
    ) -> DeliveryCostBreakdown:
        """Itemise every cost of one delivery round-trip trade.

        Args:
            entry_price: Intended entry price.
            exit_price: Intended exit price.
            quantity: Number of units traded.
            direction: ``"LONG"`` or ``"SHORT"`` (delivery is realistically
                long-only — an ETF can't be sold short without an existing
                holding — but the mechanics are kept symmetric for API parity
                with :class:`CostModel`).
            apply_slippage: Model adverse fills on both legs.

        Returns:
            The full cost breakdown, including ``net_pnl``.

        Raises:
            ValueError: If direction is unknown or inputs are non-positive.
        """
        if direction not in ("LONG", "SHORT"):
            raise ValueError(f"direction must be 'LONG' or 'SHORT', got {direction!r}.")
        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity}.")
        if entry_price <= 0 or exit_price <= 0:
            raise ValueError("entry_price and exit_price must be positive.")

        cfg = self.config
        entry_side: Literal["BUY", "SELL"] = "BUY" if direction == "LONG" else "SELL"
        exit_side: Literal["BUY", "SELL"] = "SELL" if direction == "LONG" else "BUY"

        fill_entry = self.apply_slippage(entry_price, entry_side) if apply_slippage else entry_price
        fill_exit = self.apply_slippage(exit_price, exit_side) if apply_slippage else exit_price

        ideal_gross = (
            (exit_price - entry_price) * quantity
            if direction == "LONG"
            else (entry_price - exit_price) * quantity
        )
        filled_gross = (
            (fill_exit - fill_entry) * quantity
            if direction == "LONG"
            else (fill_entry - fill_exit) * quantity
        )

        entry_turnover = fill_entry * quantity
        exit_turnover = fill_exit * quantity
        total_turnover = entry_turnover + exit_turnover

        buy_turnover = entry_turnover if direction == "LONG" else exit_turnover
        sell_turnover = exit_turnover if direction == "LONG" else entry_turnover

        brokerage = self.brokerage_for_leg(entry_turnover) + self.brokerage_for_leg(exit_turnover)
        stt = sell_turnover * cfg.stt_pct
        exchange_charges = total_turnover * cfg.exchange_pct
        sebi_fee = total_turnover / CRORE * cfg.sebi_per_crore
        stamp_duty = buy_turnover * cfg.stamp_duty_pct
        # One sell leg per round trip, regardless of direction or quantity.
        dp_charge = cfg.dp_charge_flat

        gst_base = brokerage + exchange_charges + sebi_fee
        gst = gst_base * cfg.gst_pct

        return DeliveryCostBreakdown(
            gross_pnl=ideal_gross,
            slippage=ideal_gross - filled_gross,
            brokerage=brokerage,
            stt=stt,
            exchange_charges=exchange_charges,
            sebi_fee=sebi_fee,
            stamp_duty=stamp_duty,
            dp_charge=dp_charge,
            gst=gst,
            effective_entry=fill_entry,
            effective_exit=fill_exit,
        )

    def calculate_trade_cost(
        self,
        entry_price: float,
        exit_price: float,
        quantity: int,
        direction: Direction,
        apply_slippage: bool = True,
    ) -> float:
        """Net P&L of a round-trip delivery trade after slippage and all charges."""
        result = self.breakdown(entry_price, exit_price, quantity, direction, apply_slippage)
        logger.debug(
            "Delivery cost | %s %s @ %.2f -> %.2f | gross=%.2f cost=%.2f net=%.2f",
            direction,
            quantity,
            entry_price,
            exit_price,
            result.gross_pnl,
            result.total_cost,
            result.net_pnl,
        )
        return result.net_pnl


#: Shared default delivery model, for callers that don't need a custom rate card.
DEFAULT_DELIVERY_COST_MODEL: Final[DeliveryCostModel] = DeliveryCostModel()


#: cost_viability_check verdicts.
VIABLE: Final[str] = "VIABLE"
MARGINAL: Final[str] = "MARGINAL"
DEAD: Final[str] = "DEAD"


def cost_viability_check(gross_edge_per_trade: float, cost_per_trade: float) -> dict[str, Any]:
    """Judge whether a strategy's gross edge can survive its own costs.

    This is the single most important check on a cost-sensitive intraday
    strategy: costs are a near-fixed tax per round trip, so an edge has to clear
    them by a comfortable margin before live slippage, fills worse than modeled,
    and plain bad luck are even considered. A ratio below 1.0 means the strategy
    loses money on its OWN backtest numbers before any of that.

    Args:
        gross_edge_per_trade: Average gross P&L per trade, as a fraction of
            notional (e.g. 0.0025 for +0.25%). Can be negative.
        cost_per_trade: Round-trip cost as a fraction of notional (e.g. 0.0018
            for the 0.18% retail intraday round trip).

    Returns:
        ``{"ratio": edge/cost (or -inf/inf at the zero-cost edges), "verdict":
        "VIABLE"/"MARGINAL"/"DEAD", "gross_edge_per_trade", "cost_per_trade"}``.
    """
    if cost_per_trade <= 0:
        # Costs are always positive in this project's model; a zero here means a
        # misconfigured call, not a real "free trading" scenario.
        ratio = float("inf") if gross_edge_per_trade > 0 else float("-inf")
    else:
        ratio = gross_edge_per_trade / cost_per_trade

    if ratio > 2.0:
        verdict = VIABLE
    elif ratio > 1.0:
        verdict = MARGINAL
    else:
        verdict = DEAD

    return {
        "gross_edge_per_trade": gross_edge_per_trade,
        "cost_per_trade": cost_per_trade,
        "ratio": ratio,
        "verdict": verdict,
    }


def format_cost_viability(result: dict[str, Any]) -> str:
    """Render a :func:`cost_viability_check` result as the standard report block.

    Args:
        result: Output of :func:`cost_viability_check`.

    Returns:
        The ``COST VIABILITY`` block, ready to print.
    """
    ratio = result["ratio"]
    ratio_text = f"{ratio:+.1f}x" if abs(ratio) != float("inf") else ("+inf" if ratio > 0 else "-inf")
    return (
        "COST VIABILITY\n"
        f"  Gross edge per trade: {result['gross_edge_per_trade']:+.3%}\n"
        f"  Cost per trade:        {result['cost_per_trade']:.3%}\n"
        f"  Edge/Cost ratio:       {ratio_text}\n"
        f"  Verdict:               {result['verdict']}"
    )


#: Shared default model, for callers that don't need a custom rate card.
DEFAULT_COST_MODEL: Final[CostModel] = CostModel()


def calculate_trade_cost(
    entry_price: float,
    exit_price: float,
    quantity: int,
    direction: Direction,
    apply_slippage: bool = True,
) -> float:
    """Net P&L of a round-trip trade using the default rate card.

    Convenience wrapper around :meth:`CostModel.calculate_trade_cost`.

    Args:
        entry_price: Intended entry price.
        exit_price: Intended exit price.
        quantity: Number of units traded.
        direction: ``"LONG"`` or ``"SHORT"``.
        apply_slippage: Model adverse fills on both legs.

    Returns:
        Net P&L in rupees (negative for a loss).
    """
    return DEFAULT_COST_MODEL.calculate_trade_cost(
        entry_price, exit_price, quantity, direction, apply_slippage
    )
