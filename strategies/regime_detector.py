"""Market regime detection: TRENDING, RANGING, or VOLATILE.

The regime answers "should we be pressing or sitting out?". Momentum breakouts
pay in trends and bleed in chop, so :class:`RegimeDetector` classifies conditions
and the strategy scales its aggression accordingly.

Signals used:

* **ADX** above 25 means a directional trend is present (Wilder's threshold).
* **Bollinger Band width**, ranked against its own recent history — a narrow band
  relative to the last N bars means compression, i.e. a range.
* **ATR percentile**, likewise ranked — an unusually wide range means volatility
  that will stop you out before the thesis plays out.

Percentiles are computed against a rolling window of the instrument's own
history, not absolute numbers, so the same code works on NIFTY and on Gold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
import pandas as pd

from config.settings import (
    ADX_TRENDING_THRESHOLD,
    ATR_VOLATILE_PERCENTILE,
    BB_SQUEEZE_PERCENTILE,
)

logger = logging.getLogger(__name__)

RegimeType = Literal["TRENDING", "RANGING", "VOLATILE", "UNKNOWN"]

TRENDING: Final[str] = "TRENDING"
RANGING: Final[str] = "RANGING"
VOLATILE: Final[str] = "VOLATILE"
UNKNOWN: Final[str] = "UNKNOWN"

#: Bars of history needed before percentile ranking means anything.
DEFAULT_PERCENTILE_WINDOW: Final[int] = 100


@dataclass
class RegimeResult:
    """The detected market regime and the evidence behind it.

    Attributes:
        regime: ``TRENDING``, ``RANGING``, ``VOLATILE``, or ``UNKNOWN``.
        confidence: 0.0-1.0 conviction in the classification.
        reason: Plain-English explanation.
        adx: Current ADX reading.
        bb_width_pct: Percentile rank (0-100) of current Bollinger width.
        atr_pct: Percentile rank (0-100) of current ATR.
        metrics: Raw indicator values, for the dashboard and journal.
    """

    regime: RegimeType
    confidence: float
    reason: str
    adx: float = 0.0
    bb_width_pct: float = 0.0
    atr_pct: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def is_tradeable(self) -> bool:
        """True in regimes where a momentum breakout is worth taking."""
        return self.regime == TRENDING

    def as_dict(self) -> dict[str, Any]:
        """Return the result as a plain dict."""
        return {
            "regime": self.regime,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
            "adx": round(self.adx, 2),
            "bb_width_pct": round(self.bb_width_pct, 1),
            "atr_pct": round(self.atr_pct, 1),
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
        }


def wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range using Wilder's smoothing.

    Args:
        df: OHLCV candles.
        period: Smoothing period.

    Returns:
        ATR series aligned to ``df``.
    """
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)

    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def wilder_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index using Wilder's smoothing.

    ADX measures trend *strength* regardless of direction: >25 conventionally
    means a trend is present, <20 means no trend.

    Args:
        df: OHLCV candles.
        period: Smoothing period.

    Returns:
        ADX series aligned to ``df``.
    """
    high, low = df["high"], df["low"]

    up_move = high.diff()
    down_move = -low.diff()

    # A directional move only counts if it exceeds the move the other way.
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index
    )

    atr = wilder_atr(df, period)
    smoothing = {"alpha": 1 / period, "adjust": False, "min_periods": period}

    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100 * plus_dm.ewm(**smoothing).mean() / atr
        minus_di = 100 * minus_dm.ewm(**smoothing).mean() / atr
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)

    return dx.replace([np.inf, -np.inf], np.nan).ewm(**smoothing).mean()


def bollinger_width(df: pd.DataFrame, period: int = 20, std_devs: float = 2.0) -> pd.Series:
    """Bollinger Band width normalised by the middle band.

    Dividing by the moving average makes the number comparable across
    instruments trading at very different prices.

    Args:
        df: OHLCV candles.
        period: Moving-average period.
        std_devs: Band width in standard deviations.

    Returns:
        Normalised width series aligned to ``df``.
    """
    middle = df["close"].rolling(period).mean()
    deviation = df["close"].rolling(period).std(ddof=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (2 * std_devs * deviation / middle).replace([np.inf, -np.inf], np.nan)


def percentile_rank(series: pd.Series, window: int) -> float:
    """Rank the latest value against the previous ``window`` values.

    Args:
        series: The series to rank.
        window: How many trailing observations to compare against.

    Returns:
        Percentile from 0-100, or ``nan`` if there isn't enough clean history.
    """
    clean = series.dropna()
    if len(clean) < 2:
        return float("nan")

    recent = clean.iloc[-window:] if len(clean) > window else clean
    current = clean.iloc[-1]
    return float((recent <= current).mean() * 100)


class RegimeDetector:
    """Classifies market conditions from price action.

    Args:
        adx_period: ADX smoothing period.
        atr_period: ATR smoothing period.
        bb_period: Bollinger moving-average period.
        percentile_window: Trailing bars used to rank width/ATR.
        adx_threshold: ADX above this means trending.
        bb_squeeze_pct: BB width percentile below this means ranging.
        atr_volatile_pct: ATR percentile above this means volatile.
    """

    def __init__(
        self,
        adx_period: int = 14,
        atr_period: int = 14,
        bb_period: int = 20,
        percentile_window: int = DEFAULT_PERCENTILE_WINDOW,
        adx_threshold: float = ADX_TRENDING_THRESHOLD,
        bb_squeeze_pct: float = BB_SQUEEZE_PERCENTILE,
        atr_volatile_pct: float = ATR_VOLATILE_PERCENTILE,
    ) -> None:
        self.adx_period = adx_period
        self.atr_period = atr_period
        self.bb_period = bb_period
        self.percentile_window = percentile_window
        self.adx_threshold = adx_threshold
        self.bb_squeeze_pct = bb_squeeze_pct
        self.atr_volatile_pct = atr_volatile_pct
        #: Set by precompute() — the full range's series, computed once, and
        #: the df they were computed from (for the cache-validity check).
        #: See _series_for()'s cache-hit guard for the equivalence argument.
        self._cached_series: tuple[pd.Series, pd.Series, pd.Series] | None = None
        self._cached_df: pd.DataFrame | None = None

    @property
    def min_bars(self) -> int:
        """Bars needed before a classification is meaningful."""
        return max(self.adx_period * 2, self.bb_period) + 5

    def precompute(self, full_df: pd.DataFrame) -> None:
        """Compute ADX/ATR/Bollinger-width once over the whole backtest range.

        Safe because every one of these is strictly causal — same argument as
        strategies/swing_ema_crossover.py's precompute(): ``.ewm(adjust=False)``
        is a pure forward recursion from row 0, ``.rolling(window)`` only
        looks back a fixed window already present in any slice ending at the
        same row. A value read from this full-range computation at row i is
        therefore mathematically identical to calling ``detect`` fresh on
        ``df.iloc[:i+1]`` alone — proven in
        tests/test_regime_detector.py::TestPrecomputeEquivalence, not just
        asserted here.
        """
        self._cached_series = (
            wilder_adx(full_df, self.adx_period),
            wilder_atr(full_df, self.atr_period),
            bollinger_width(full_df, self.bb_period),
        )
        self._cached_df = full_df

    def _series_for(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Return (adx, atr, width) series for ``df`` — the cached full-range
        prefix when the cache is valid for ``df``, otherwise a fresh
        computation exactly as before precompute() existed.

        The cache is trusted only when its boundary AND midpoint timestamps
        and close prices all match ``df`` exactly (proof this really is a
        prefix of what was cached, not just a same-length or same-boundary
        coincidence — checked at three points, since two different price
        series could in principle share both endpoints). Never trusts the
        cache without checking.
        """
        cache = self._cached_series
        if cache is not None:
            cached_df = self._cached_df
            adx_series, atr_series, width_series = cache
            if 0 < len(df) <= len(cached_df):
                mid = (len(df) - 1) // 2
                if (
                    df["timestamp"].iloc[0] == cached_df["timestamp"].iloc[0]
                    and df["timestamp"].iloc[mid] == cached_df["timestamp"].iloc[mid]
                    and df["timestamp"].iloc[-1] == cached_df["timestamp"].iloc[len(df) - 1]
                    and df["close"].iloc[0] == cached_df["close"].iloc[0]
                    and df["close"].iloc[mid] == cached_df["close"].iloc[mid]
                    and df["close"].iloc[-1] == cached_df["close"].iloc[len(df) - 1]
                ):
                    n = len(df)
                    return adx_series.iloc[:n], atr_series.iloc[:n], width_series.iloc[:n]
        return wilder_adx(df, self.adx_period), wilder_atr(df, self.atr_period), bollinger_width(df, self.bb_period)

    def detect(self, df: pd.DataFrame) -> RegimeResult:
        """Classify the market regime as of the last bar.

        Precedence is deliberate: volatility is checked first because a violently
        volatile market is untradeable even when ADX says it trends.

        Args:
            df: OHLCV candles, ascending by timestamp.

        Returns:
            The regime plus the evidence behind it. Returns ``UNKNOWN`` (rather
            than raising) when there isn't enough history.
        """
        if df is None or df.empty or len(df) < self.min_bars:
            have = 0 if df is None else len(df)
            return RegimeResult(
                regime=UNKNOWN,
                confidence=0.0,
                reason=f"Not enough history to classify regime ({have}/{self.min_bars} bars).",
            )

        adx_series, atr_series, width_series = self._series_for(df)

        adx = float(adx_series.iloc[-1]) if pd.notna(adx_series.iloc[-1]) else float("nan")
        atr = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else float("nan")
        width = float(width_series.iloc[-1]) if pd.notna(width_series.iloc[-1]) else float("nan")

        if np.isnan(adx) or np.isnan(atr) or np.isnan(width):
            return RegimeResult(
                regime=UNKNOWN,
                confidence=0.0,
                reason="Indicators not yet warmed up (insufficient clean history).",
            )

        atr_pct = percentile_rank(atr_series, self.percentile_window)
        bb_width_pct = percentile_rank(width_series, self.percentile_window)

        metrics = {
            "adx": adx,
            "atr": atr,
            "bb_width": width,
            "atr_percentile": atr_pct,
            "bb_width_percentile": bb_width_pct,
        }

        regime, confidence, reason = self._classify(adx, atr_pct, bb_width_pct)

        result = RegimeResult(
            regime=regime,
            confidence=confidence,
            reason=reason,
            adx=adx,
            bb_width_pct=bb_width_pct,
            atr_pct=atr_pct,
            metrics=metrics,
        )
        logger.debug("Regime | %s (%.0f%%) | %s", regime, confidence * 100, reason)
        return result

    def _classify(
        self, adx: float, atr_pct: float, bb_width_pct: float
    ) -> tuple[RegimeType, float, str]:
        """Turn indicator readings into a regime, a confidence, and an explanation."""
        # Volatile first: a market this wild is untradeable even if it "trends".
        if atr_pct >= self.atr_volatile_pct:
            # The further above the threshold, the more certain we are.
            headroom = (atr_pct - self.atr_volatile_pct) / max(100 - self.atr_volatile_pct, 1)
            confidence = min(0.5 + 0.5 * headroom, 1.0)
            return (
                VOLATILE,
                confidence,
                f"ATR is in the {atr_pct:.0f}th percentile of recent history — "
                f"ranges are unusually wide, stops get hit on noise.",
            )

        if adx >= self.adx_threshold:
            # ADX 25 -> just trending; ADX 50+ -> unambiguous.
            confidence = min(0.5 + (adx - self.adx_threshold) / 50, 1.0)
            return (
                TRENDING,
                confidence,
                f"ADX at {adx:.1f} (above {self.adx_threshold:.0f}) — a directional trend is in play.",
            )

        if bb_width_pct <= self.bb_squeeze_pct:
            tightness = (self.bb_squeeze_pct - bb_width_pct) / max(self.bb_squeeze_pct, 1)
            confidence = min(0.5 + 0.5 * tightness, 1.0)
            return (
                RANGING,
                confidence,
                f"Bollinger width in the {bb_width_pct:.0f}th percentile and ADX only {adx:.1f} — "
                f"price is compressed in a range.",
            )

        # No trend, no squeeze: still chop, just less obviously so.
        confidence = max(0.3, min(0.5, (self.adx_threshold - adx) / self.adx_threshold))
        return (
            RANGING,
            confidence,
            f"ADX at {adx:.1f} is below {self.adx_threshold:.0f} with no clear compression — "
            f"directionless, treat as chop.",
        )

    def detect_series(self, df: pd.DataFrame, step: int = 1) -> pd.Series:
        """Classify the regime at every bar, for backtesting.

        Walks forward bar by bar using only data available at that point, so a
        backtest never sees the future.

        Args:
            df: OHLCV candles, ascending by timestamp.
            step: Recompute every ``step`` bars and forward-fill between, which
                trades a little precision for a lot of speed on long histories.

        Returns:
            Regime labels indexed like ``df``.
        """
        regimes = pd.Series(UNKNOWN, index=df.index, dtype=object)
        for position in range(self.min_bars, len(df), max(step, 1)):
            window = df.iloc[: position + 1]
            regimes.iloc[position] = self.detect(window).regime

        if step > 1:
            regimes = regimes.replace(UNKNOWN, np.nan).ffill().fillna(UNKNOWN)
        return regimes
