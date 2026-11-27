"""Adaptive engine: tighten filters and sizing based on what the journal shows.

Runs weekly. Reads recent trades, and when the evidence is strong enough,
adjusts the strategy's **filters and sizing** — never its logic. The
distinction is deliberate and enforced by :data:`ADJUSTABLE_PARAMS`: this engine
can make the strategy pickier or smaller, but it cannot invent a new strategy.
An overfitted filter loses money slowly; a rewritten strategy loses it fast.

The rules:

* **Win rate below 45%** over enough trades -> tighten entries: raise the body
  ratio floor and demand 5 consecutive candles instead of 4.
* **Losses concentrated in one regime** -> halve position size in that regime.
* **Recovery** (win rate back above the floor with a healthy sample) -> relax
  one notch back toward the defaults, so a bad fortnight doesn't permanently
  hobble the strategy.

Every change is written to the journal in plain English, e.g. *"Reduced position
size in ranging markets by 50% because 8/10 recent losses were in ranging
conditions"*.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Final

import pandas as pd

from analysis.trade_journal import TradeJournal
from config.settings import (
    ADAPT_MIN_TRADES,
    ADAPT_REGIME_LOSS_SHARE,
    ADAPT_WIN_RATE_FLOOR,
    CONSECUTIVE_CANDLES,
    MIN_BODY_RATIO,
)
from strategies.base_strategy import BaseStrategy

logger = logging.getLogger(__name__)

#: The only parameters this engine may touch. Anything else is strategy logic.
ADJUSTABLE_PARAMS: Final[frozenset[str]] = frozenset(
    {"min_body_ratio", "consecutive_candles", "size_multiplier", "regime_size_multipliers"}
)

#: Bounds, so repeated adaptations can't tighten the strategy into never trading.
MAX_BODY_RATIO: Final[float] = 0.60
MAX_CONSECUTIVE_CANDLES: Final[int] = 5
MIN_SIZE_MULTIPLIER: Final[float] = 0.25

BODY_RATIO_STEP: Final[float] = 0.10
REGIME_SIZE_CUT: Final[float] = 0.5


@dataclass
class Adaptation:
    """One proposed parameter change.

    Attributes:
        trigger: Machine-readable cause, e.g. ``"win_rate_below_floor"``.
        param: The parameter to change.
        old_value: Its current value.
        new_value: Its proposed value.
        explanation: Plain-English reasoning, shown to the user.
    """

    trigger: str
    param: str
    old_value: Any
    new_value: Any
    explanation: str

    @property
    def change_text(self) -> str:
        """Short ``param: old -> new`` description."""
        return f"{self.param}: {self.old_value} -> {self.new_value}"

    def as_dict(self) -> dict[str, Any]:
        """Return the adaptation as a plain dict."""
        return {
            "trigger": self.trigger,
            "param": self.param,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "explanation": self.explanation,
            "change": self.change_text,
        }


class AdaptiveEngine:
    """Proposes and applies filter/sizing adaptations from journal evidence.

    Args:
        journal: Source of trade history and the adaptation log.
        min_trades: Minimum trades before any adaptation is considered.
        win_rate_floor: Win rate (percent) below which entries are tightened.
        regime_loss_share: Share of losses in one regime that triggers a size cut.
    """

    def __init__(
        self,
        journal: TradeJournal,
        min_trades: int = ADAPT_MIN_TRADES,
        win_rate_floor: float = ADAPT_WIN_RATE_FLOOR,
        regime_loss_share: float = ADAPT_REGIME_LOSS_SHARE,
    ) -> None:
        self.journal = journal
        self.min_trades = min_trades
        self.win_rate_floor = win_rate_floor
        self.regime_loss_share = regime_loss_share

    # --- Analysis ------------------------------------------------------------

    def analyse(
        self, strategy: BaseStrategy, lookback_days: int = 7, as_of: date | None = None
    ) -> list[Adaptation]:
        """Work out what should change, without changing anything.

        Args:
            strategy: The strategy whose parameters would be adjusted.
            lookback_days: Days of history to judge on.
            as_of: End of the window. Defaults to today.

        Returns:
            The proposed adaptations, possibly empty.
        """
        as_of = as_of or date.today()
        since = as_of - timedelta(days=lookback_days - 1)
        trades = self.journal.fetch_trades(since=since, until=as_of)

        if len(trades) < self.min_trades:
            logger.info(
                "Adaptive | %s trades in the last %s days is below the %s-trade minimum; "
                "not adapting on a small sample.",
                len(trades),
                lookback_days,
                self.min_trades,
            )
            return []

        win_rate = float((trades["pnl"] > 0).mean() * 100)
        logger.info(
            "Adaptive | reviewing %s trades from %s to %s | win rate %.1f%%",
            len(trades),
            since,
            as_of,
            win_rate,
        )

        adaptations: list[Adaptation] = []
        if win_rate < self.win_rate_floor:
            adaptations += self._tighten_entries(strategy, trades, win_rate)
        else:
            adaptations += self._relax_entries(strategy, trades, win_rate)

        adaptations += self._regime_sizing(strategy, trades)

        # Only adapt parameters the strategy actually exposes. The tuning rules
        # here were written for the candle momentum filters; a strategy without
        # those params (e.g. ORB) is left untouched rather than adapted wrongly.
        applicable = [a for a in adaptations if a.param in strategy.params]
        skipped = {a.param for a in adaptations} - {a.param for a in applicable}
        if skipped:
            logger.info(
                "Adaptive | %s has no %s to tune; the current rules don't cover this strategy.",
                strategy.name,
                ", ".join(sorted(skipped)),
            )
        return [a for a in applicable if a.old_value != a.new_value]

    def _tighten_entries(
        self, strategy: BaseStrategy, trades: pd.DataFrame, win_rate: float
    ) -> list[Adaptation]:
        """Raise the bar for entries after a poor stretch."""
        proposals: list[Adaptation] = []
        count = len(trades)
        wins = int((trades["pnl"] > 0).sum())

        current_body = float(strategy.params.get("min_body_ratio", MIN_BODY_RATIO))
        new_body = round(min(current_body + BODY_RATIO_STEP, MAX_BODY_RATIO), 2)
        if new_body > current_body:
            proposals.append(
                Adaptation(
                    trigger="win_rate_below_floor",
                    param="min_body_ratio",
                    old_value=current_body,
                    new_value=new_body,
                    explanation=(
                        f"Raised the minimum candle body from {current_body:.0%} to {new_body:.0%} "
                        f"because the win rate fell to {win_rate:.0f}% ({wins}/{count} trades), "
                        f"below the {self.win_rate_floor:.0f}% floor. Demanding fuller candles "
                        f"filters out the indecisive setups that have been losing."
                    ),
                )
            )

        current_candles = int(strategy.params.get("consecutive_candles", CONSECUTIVE_CANDLES))
        new_candles = min(current_candles + 1, MAX_CONSECUTIVE_CANDLES)
        if new_candles > current_candles:
            proposals.append(
                Adaptation(
                    trigger="win_rate_below_floor",
                    param="consecutive_candles",
                    old_value=current_candles,
                    new_value=new_candles,
                    explanation=(
                        f"Now requiring {new_candles} consecutive candles instead of "
                        f"{current_candles}, because the win rate fell to {win_rate:.0f}% "
                        f"({wins}/{count} trades). A longer run is a stronger impulse, so we "
                        f"trade less often but on better evidence."
                    ),
                )
            )
        return proposals

    def _relax_entries(
        self, strategy: BaseStrategy, trades: pd.DataFrame, win_rate: float
    ) -> list[Adaptation]:
        """Step back toward the defaults once performance recovers.

        Only unwinds previous tightening — never loosens past the defaults.
        """
        # Require a healthy margin above the floor, so we don't oscillate.
        if win_rate < self.win_rate_floor + 10 or len(trades) < self.min_trades:
            return []

        proposals: list[Adaptation] = []
        count = len(trades)

        current_candles = int(strategy.params.get("consecutive_candles", CONSECUTIVE_CANDLES))
        if current_candles > CONSECUTIVE_CANDLES:
            proposals.append(
                Adaptation(
                    trigger="win_rate_recovered",
                    param="consecutive_candles",
                    old_value=current_candles,
                    new_value=current_candles - 1,
                    explanation=(
                        f"Win rate recovered to {win_rate:.0f}% over {count} trades, so the "
                        f"candle requirement goes back from {current_candles} to "
                        f"{current_candles - 1}. The extra filter has done its job."
                    ),
                )
            )

        current_body = float(strategy.params.get("min_body_ratio", MIN_BODY_RATIO))
        if current_body > MIN_BODY_RATIO:
            new_body = round(max(current_body - BODY_RATIO_STEP, MIN_BODY_RATIO), 2)
            proposals.append(
                Adaptation(
                    trigger="win_rate_recovered",
                    param="min_body_ratio",
                    old_value=current_body,
                    new_value=new_body,
                    explanation=(
                        f"Win rate recovered to {win_rate:.0f}% over {count} trades, so the "
                        f"minimum candle body eases from {current_body:.0%} back to {new_body:.0%}."
                    ),
                )
            )
        return proposals

    def _regime_sizing(self, strategy: BaseStrategy, trades: pd.DataFrame) -> list[Adaptation]:
        """Cut size in a regime that is producing most of the losses."""
        losses = trades[trades["pnl"] <= 0]
        if len(losses) < 3 or "regime" not in losses.columns:
            return []

        counts = losses["regime"].value_counts()
        worst, count = str(counts.index[0]), int(counts.iloc[0])
        share = count / len(losses)
        if share < self.regime_loss_share:
            return []

        current: dict[str, float] = dict(strategy.params.get("regime_size_multipliers") or {})
        existing = float(current.get(worst, 1.0))
        proposed = round(max(existing * REGIME_SIZE_CUT, MIN_SIZE_MULTIPLIER), 3)
        if proposed >= existing:
            logger.info(
                "Adaptive | %s size already at the %.0f%% floor; not cutting further.",
                worst,
                MIN_SIZE_MULTIPLIER * 100,
            )
            return []

        regime_pnl = float(trades[trades["regime"] == worst]["pnl"].sum())
        updated = {**current, worst: proposed}

        return [
            Adaptation(
                trigger="regime_loss_concentration",
                param="regime_size_multipliers",
                old_value=current,
                new_value=updated,
                explanation=(
                    f"Reduced position size in {worst.lower()} markets to {proposed:.0%} of normal "
                    f"because {count}/{len(losses)} recent losses ({share:.0%}) came in "
                    f"{worst.lower()} conditions, costing ₹{abs(regime_pnl):,.0f}. Same strategy, "
                    f"less money on the table where it hasn't been working."
                ),
            )
        ]

    # --- Application ---------------------------------------------------------

    def apply(self, strategy: BaseStrategy, adaptations: list[Adaptation]) -> int:
        """Apply adaptations to a strategy and journal each one.

        Args:
            strategy: The strategy to adjust, in place.
            adaptations: Changes from :meth:`analyse`.

        Returns:
            How many were applied.

        Raises:
            ValueError: If an adaptation targets a parameter outside
                :data:`ADJUSTABLE_PARAMS` — the guard against this engine
                editing strategy logic.
        """
        applied = 0
        for adaptation in adaptations:
            if adaptation.param not in ADJUSTABLE_PARAMS:
                raise ValueError(
                    f"Refusing to adapt '{adaptation.param}': this engine may only adjust "
                    f"{sorted(ADJUSTABLE_PARAMS)}, never strategy logic."
                )

            strategy.update_params({adaptation.param: adaptation.new_value}, adaptation.explanation)
            self.journal.record_adaptation(
                trigger=adaptation.trigger,
                change=adaptation.change_text,
                explanation=adaptation.explanation,
                params={k: _jsonable(v) for k, v in strategy.params.items()},
            )
            applied += 1

        if applied:
            logger.info("Adaptive | applied %s adaptation(s) to %s.", applied, strategy.name)
        return applied

    def run_weekly(
        self, strategy: BaseStrategy, as_of: date | None = None, dry_run: bool = False
    ) -> list[Adaptation]:
        """Analyse the last week and apply whatever it implies.

        Args:
            strategy: The strategy to review and adjust.
            as_of: End of the review window. Defaults to today.
            dry_run: Report the proposals without applying them.

        Returns:
            The adaptations (applied, unless ``dry_run``).
        """
        adaptations = self.analyse(strategy, lookback_days=7, as_of=as_of)

        if not adaptations:
            logger.info("Adaptive | no changes warranted for %s this week.", strategy.name)
            return []

        if dry_run:
            logger.info("Adaptive | dry run, %s proposal(s) not applied:", len(adaptations))
            for adaptation in adaptations:
                logger.info("  - %s", adaptation.explanation)
            return adaptations

        self.apply(strategy, adaptations)
        return adaptations

    def format_report(self, adaptations: list[Adaptation]) -> str:
        """Render adaptations as human-readable text.

        Args:
            adaptations: The changes to describe.

        Returns:
            A formatted report.
        """
        if not adaptations:
            return "No adaptations this week - the strategy is performing within expectations."

        lines = ["Adaptations", "=" * 46]
        for index, adaptation in enumerate(adaptations, start=1):
            lines.append(f"{index}. {adaptation.explanation}")
            lines.append(f"   ({adaptation.change_text})")
        return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    """Coerce a param value into something json.dumps can handle."""
    if hasattr(value, "isoformat"):  # datetime.time from session windows
        return value.isoformat()
    return value
