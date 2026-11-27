"""Strategy registry and factory.

One place to map a strategy name to its class, so the CLI, scanner, and dashboard
all select strategies the same way and the default lives in config, not scattered
through call sites.

Add a new strategy by importing it and adding it to :data:`STRATEGY_REGISTRY`.
"""

from __future__ import annotations

import logging
from typing import Any, Final

from config.settings import DEFAULT_STRATEGY
from strategies.base_strategy import BaseStrategy
from strategies.candle_momentum import CandleMomentumStrategy
from strategies.crowded_oi_reversal import CrowdedOiReversalStrategy
from strategies.expiry_day_orb import ExpiryDayOrbStrategy
from strategies.fii_client_divergence import FiiClientDivergenceStrategy
from strategies.gap_fade import GapFadeStrategy
from strategies.nr7_breakout import NR7BreakoutStrategy
from strategies.opening_range_breakout import OpeningRangeBreakoutStrategy
from strategies.pairs_trading import PairsTradingStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.positioning_flow import PositioningFlowStrategy
from strategies.post_selloff_reversion import PostSelloffReversionStrategy
from strategies.swing_ema_crossover import SwingEmaCrossoverStrategy
from strategies.turn_of_month import TurnOfMonthStrategy
from strategies.volatility_squeeze import VolatilitySqueezeStrategy

logger = logging.getLogger(__name__)

#: Name (and aliases) -> strategy class. Names are matched case-insensitively.
STRATEGY_REGISTRY: Final[dict[str, type[BaseStrategy]]] = {
    "swing_ema": SwingEmaCrossoverStrategy,
    "swing_ema_crossover": SwingEmaCrossoverStrategy,
    "orb": OpeningRangeBreakoutStrategy,
    "opening_range_breakout": OpeningRangeBreakoutStrategy,
    "candle_momentum": CandleMomentumStrategy,
    "momentum": CandleMomentumStrategy,
    "pairs": PairsTradingStrategy,
    "pairs_trading": PairsTradingStrategy,
    "expiry_orb": ExpiryDayOrbStrategy,
    "expiry_day_orb": ExpiryDayOrbStrategy,
    "gap_fade": GapFadeStrategy,
    "nr7": NR7BreakoutStrategy,
    "nr7_breakout": NR7BreakoutStrategy,
    "post_selloff_reversion": PostSelloffReversionStrategy,
    "post_selloff": PostSelloffReversionStrategy,
    "mean_reversion": MeanReversionStrategy,
    "mean_rev": MeanReversionStrategy,
    "turn_of_month": TurnOfMonthStrategy,
    "totm": TurnOfMonthStrategy,
    "volatility_squeeze": VolatilitySqueezeStrategy,
    "vol_squeeze": VolatilitySqueezeStrategy,
    "crowded_oi_reversal": CrowdedOiReversalStrategy,
    "fii_client_divergence": FiiClientDivergenceStrategy,
    "positioning_flow": PositioningFlowStrategy,
}

#: Strategies that need a second daily-history series (regime/setup detection)
#: threaded in separately from the primary intraday df — see main.py's
#: dual-timeframe backtest command. Maps name -> which kwarg to pass it as.
#: crowded_oi_reversal / fii_client_divergence / positioning_flow reuse the
#: "daily_df" name (their actual payload is participant_positioning, not
#: price) rather than a new kwarg - the look-ahead probe's strategy builder
#: only recognises set_daily_df / set_vix_df, and that module is frozen this
#: session (CEO directive 2026-09-11).
DAILY_CONTEXT_KWARG: Final[dict[str, str]] = {
    "expiry_orb": "daily_df",
    "gap_fade": "vix_df",
    "nr7": "daily_df",
    "crowded_oi_reversal": "daily_df",
    "fii_client_divergence": "daily_df",
    "positioning_flow": "daily_df",
}

#: Human-facing short label per canonical strategy, for CLI help and reports.
STRATEGY_LABELS: Final[dict[str, str]] = {
    "swing_ema": "EMA Crossover Swing",
    "orb": "Opening Range Breakout",
    "candle_momentum": "Candle Momentum",
    "pairs": "Cointegration Pairs Trading",
    "expiry_orb": "Expiry-Day Short ORB",
    "gap_fade": "Failed-Gap Fade",
    "nr7": "NR7 Compression Breakout",
    "post_selloff_reversion": "Post-Selloff Mean Reversion",
    "mean_reversion": "Short-Term Mean Reversion",
    "turn_of_month": "Turn-of-Month Seasonality",
    "volatility_squeeze": "Volatility Squeeze / Expansion",
    "crowded_oi_reversal": "Crowded FII OI-Share Reversal",
    "fii_client_divergence": "FII/Client OI-Share Divergence",
    "positioning_flow": "FII OI-Share Positioning Flow",
}


def available_strategies() -> list[str]:
    """Return the canonical strategy names, in a stable order.

    Returns:
        The primary name for each registered strategy (no aliases).
    """
    seen: dict[type[BaseStrategy], str] = {}
    for name, cls in STRATEGY_REGISTRY.items():
        seen.setdefault(cls, name)
    return list(seen.values())


def create_strategy(
    name: str | None, symbol: str, params: dict[str, Any] | None = None
) -> BaseStrategy:
    """Build a strategy by name for a given symbol.

    Args:
        name: Strategy name or alias. Falls back to
            :data:`config.settings.DEFAULT_STRATEGY` when None or empty.
        symbol: The instrument the strategy will trade.
        params: Optional parameter overrides passed to the strategy.

    Returns:
        A ready-to-use strategy instance.

    Raises:
        ValueError: If the name is not registered.
    """
    key = (name or DEFAULT_STRATEGY).strip().lower()
    strategy_cls = STRATEGY_REGISTRY.get(key)
    if strategy_cls is None:
        raise ValueError(
            f"Unknown strategy '{name}'. Available: {sorted(set(STRATEGY_REGISTRY))}."
        )

    strategy = strategy_cls(symbol, params=params)
    logger.info("Built strategy %s for %s.", strategy.name, symbol)
    return strategy
