"""Causal multi-horizon chart pattern and price-action feature extractor."""

import collections
from collections.abc import Sequence

from hybrid_agent.core.models import Bar
from hybrid_agent.features.pipeline import StatefulIncrementalFeatureEngine


class ChartFeatureExtractor:
    """Extracts causal chart patterns across short (candle), medium (20-bar), and long (100-bar) horizons.

    Features include:
    - Candle reversal/engulfing patterns: body_ratio, upper/lower_wick_ratio, engulfing, pin_bar
    - Multi-horizon returns: ret_1, ret_3, ret_6, ret_12, ret_24, ret_50, ret_100
    - Support/Resistance & breakouts: dist_high_20, dist_low_20, dist_high_100, dist_low_100
    - Volatility squeeze & trend regime: atr_pct, close_to_ema20, ema20_to_sma50, sma50_slope
    """

    def __init__(self) -> None:
        self._engine = StatefulIncrementalFeatureEngine()
        self._closes: collections.deque[float] = collections.deque(maxlen=105)
        self._highs: collections.deque[float] = collections.deque(maxlen=105)
        self._lows: collections.deque[float] = collections.deque(maxlen=105)
        self._sma50_hist: collections.deque[float] = collections.deque(maxlen=10)
        self._prev_open: float | None = None
        self._prev_close: float | None = None

    def reset(self) -> None:
        self._engine.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._sma50_hist.clear()
        self._prev_open = None
        self._prev_close = None

    def update(self, bar: Bar) -> dict[str, float]:
        """Update with a newly closed bar and return full causal multi-horizon chart features."""
        feats = dict(self._engine.update(bar))
        o = float(bar.open)
        h = float(bar.high)
        low_p = float(bar.low)
        c = float(bar.close)

        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(low_p)

        # 1. Candle geometry & candlestick patterns
        bar_range = h - low_p
        body = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - low_p
        if bar_range > 1e-12:
            feats["body_ratio"] = (c - o) / bar_range
            feats["upper_wick_ratio"] = upper_wick / bar_range
            feats["lower_wick_ratio"] = lower_wick / bar_range
            feats["is_pin_bar_bull"] = (
                1.0
                if (lower_wick > 2.0 * max(body, 1e-9) and upper_wick < 0.25 * bar_range)
                else 0.0
            )
            feats["is_pin_bar_bear"] = (
                1.0
                if (upper_wick > 2.0 * max(body, 1e-9) and lower_wick < 0.25 * bar_range)
                else 0.0
            )
        else:
            feats["body_ratio"] = 0.0
            feats["upper_wick_ratio"] = 0.0
            feats["lower_wick_ratio"] = 0.0
            feats["is_pin_bar_bull"] = 0.0
            feats["is_pin_bar_bear"] = 0.0

        # Bullish / Bearish engulfing patterns
        bull_engulf = 0.0
        bear_engulf = 0.0
        if self._prev_open is not None and self._prev_close is not None:
            if (
                self._prev_close < self._prev_open
                and c > o
                and c >= self._prev_open
                and o <= self._prev_close
            ):
                bull_engulf = 1.0
            if (
                self._prev_close > self._prev_open
                and c < o
                and c <= self._prev_open
                and o >= self._prev_close
            ):
                bear_engulf = 1.0
        feats["is_bullish_engulfing"] = bull_engulf
        feats["is_bearish_engulfing"] = bear_engulf

        # 2. Multi-horizon returns (short, medium, long)
        n = len(self._closes)
        for lag in (1, 3, 6, 12, 24, 50, 100):
            if n > lag and self._closes[-1 - lag] > 0.0:
                prev = self._closes[-1 - lag]
                feats[f"ret_{lag}"] = (c - prev) / prev
            elif f"ret_{lag}" not in feats:
                feats[f"ret_{lag}"] = 0.0

        # 3. Medium-term (20-bar) and Long-term (100-bar) Support/Resistance proximity
        if n >= 20:
            hi20 = max(list(self._highs)[-20:])
            lo20 = min(list(self._lows)[-20:])
            feats["dist_high_20"] = (c - hi20) / hi20 if hi20 > 0 else 0.0
            feats["dist_low_20"] = (c - lo20) / lo20 if lo20 > 0 else 0.0

        win_long = min(n, 100)
        hi_long = max(list(self._highs)[-win_long:])
        lo_long = min(list(self._lows)[-win_long:])
        feats["dist_high_100"] = (c - hi_long) / hi_long if hi_long > 0 else 0.0
        feats["dist_low_100"] = (c - lo_long) / lo_long if lo_long > 0 else 0.0

        # 4. Normalized ATR, EMA/SMA alignment & long-term trend slope
        if "atr_14" in feats and c > 0.0:
            feats["atr_pct"] = feats["atr_14"] / c
        if "ema_20" in feats and feats["ema_20"] > 0.0:
            feats["close_to_ema20"] = (c - feats["ema_20"]) / feats["ema_20"]
        if "ema_20" in feats and "sma_50" in feats and feats["sma_50"] > 0.0:
            feats["ema20_to_sma50"] = (feats["ema_20"] - feats["sma_50"]) / feats["sma_50"]
            self._sma50_hist.append(feats["sma_50"])
            if len(self._sma50_hist) >= 5 and self._sma50_hist[0] > 0.0:
                feats["sma50_slope"] = (
                    self._sma50_hist[-1] - self._sma50_hist[0]
                ) / self._sma50_hist[0]
            else:
                feats["sma50_slope"] = 0.0

        self._prev_open = o
        self._prev_close = c
        return feats

    @classmethod
    def extract_series(cls, bars: Sequence[Bar]) -> list[dict[str, float]]:
        """Extract causal multi-horizon chart features for every bar in chronological order."""
        extractor = cls()
        return [extractor.update(b) for b in bars]
