"""
Regime Detector - Market regime classification for strategy selection.

Detects: trending_up, trending_down, ranging, choppy
Uses ADX for trend strength and EMAs for direction.
"""

import logging
from typing import Dict, Optional
import pandas as pd
import numpy as np

from config.strategy_params import INDICATORS

logger = logging.getLogger(__name__)


class RegimeDetector:
    """
    Detects market regime for strategy selection.

    Regimes:
    - trending_up: ADX >= 25, price > EMA20 > EMA50
    - trending_down: ADX >= 25, price < EMA20 < EMA50
    - ranging: ADX <= 20, clear support/resistance
    - choppy: ADX 20-25, transitional (avoid trading)
    """

    def __init__(self, config: Optional[Dict] = None):
        """Initialize with optional config overrides."""
        self.ema_fast = INDICATORS.get('ema_fast', 20)
        self.ema_slow = INDICATORS.get('ema_slow', 50)
        self.adx_period = INDICATORS.get('adx_period', 14)
        self.adx_trending = INDICATORS.get('adx_trending', 25)
        self.adx_ranging = INDICATORS.get('adx_ranging', 20)

        if config:
            self.ema_fast = config.get('ema_fast', self.ema_fast)
            self.ema_slow = config.get('ema_slow', self.ema_slow)
            self.adx_period = config.get('adx_period', self.adx_period)

    def detect(self, df: pd.DataFrame) -> Dict:
        """
        Detect current market regime.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            Dict with regime info:
            {
                'regime': 'trending_up' | 'trending_down' | 'ranging' | 'choppy',
                'adx': float,
                'trend_strength': float (0-1),
                'ema_trend': 'bullish' | 'bearish' | 'neutral',
                'tradeable': bool
            }
        """
        if df is None or len(df) < self.ema_slow + 10:
            return {
                'regime': 'unknown',
                'adx': 0,
                'trend_strength': 0,
                'ema_trend': 'neutral',
                'tradeable': False
            }

        # Calculate indicators
        adx = self._calculate_adx(df)
        ema_fast = df['close'].ewm(span=self.ema_fast, adjust=False).mean().iloc[-1]
        ema_slow = df['close'].ewm(span=self.ema_slow, adjust=False).mean().iloc[-1]
        price = df['close'].iloc[-1]

        # Determine EMA trend
        if price > ema_fast > ema_slow:
            ema_trend = 'bullish'
        elif price < ema_fast < ema_slow:
            ema_trend = 'bearish'
        else:
            ema_trend = 'neutral'

        # Classify regime - AGGRESSIVE: allow trading in ALL regimes
        if adx >= self.adx_trending:
            # Strong trend
            if ema_trend == 'bullish':
                regime = 'trending_up'
            elif ema_trend == 'bearish':
                regime = 'trending_down'
            else:
                regime = 'choppy'  # Strong ADX but no clear direction
            tradeable = True
            strength = min(1.0, (adx - self.adx_trending) / 25)

        elif adx <= self.adx_ranging:
            # Clear ranging market
            regime = 'ranging'
            tradeable = True
            strength = 1.0 - (adx / self.adx_ranging)

        else:
            # Transitional - STILL TRADEABLE in aggressive mode
            regime = 'choppy'
            tradeable = True  # Was False - now allow trading
            strength = 0.5

        return {
            'regime': regime,
            'adx': round(adx, 2),
            'trend_strength': round(strength, 2),
            'ema_trend': ema_trend,
            'tradeable': tradeable,
            'ema_fast': round(ema_fast, 5),
            'ema_slow': round(ema_slow, 5),
            'price': round(price, 5),
        }

    def _calculate_adx(self, df: pd.DataFrame) -> float:
        """
        Calculate Average Directional Index (ADX).

        ADX measures trend strength regardless of direction.
        """
        period = self.adx_period

        if len(df) < period * 2:
            return 0.0

        high = df['high'].values
        low = df['low'].values
        close = df['close'].values

        # True Range
        tr1 = high[1:] - low[1:]
        tr2 = np.abs(high[1:] - close[:-1])
        tr3 = np.abs(low[1:] - close[:-1])
        tr = np.maximum(tr1, np.maximum(tr2, tr3))

        # Directional Movement
        up_move = high[1:] - high[:-1]
        down_move = low[:-1] - low[1:]

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

        # Smoothed averages (Wilder's smoothing)
        atr = self._wilder_smooth(tr, period)
        # Prevent divide-by-zero
        atr = np.maximum(atr, 1e-10)
        plus_di = 100 * self._wilder_smooth(plus_dm, period) / atr
        minus_di = 100 * self._wilder_smooth(minus_dm, period) / atr

        # ADX
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = self._wilder_smooth(dx, period)

        return adx[-1] if len(adx) > 0 else 0.0

    def _wilder_smooth(self, data: np.ndarray, period: int) -> np.ndarray:
        """Wilder's smoothing method (used in ADX/ATR)."""
        result = np.zeros_like(data)
        result[period - 1] = np.mean(data[:period])

        for i in range(period, len(data)):
            result[i] = (result[i - 1] * (period - 1) + data[i]) / period

        return result

    def get_regime_description(self, regime_info: Dict) -> str:
        """Get human-readable regime description."""
        regime = regime_info.get('regime', 'unknown')
        adx = regime_info.get('adx', 0)
        trend = regime_info.get('ema_trend', 'neutral')

        descriptions = {
            'trending_up': f"Strong uptrend (ADX={adx:.1f})",
            'trending_down': f"Strong downtrend (ADX={adx:.1f})",
            'ranging': f"Range-bound (ADX={adx:.1f})",
            'choppy': f"Choppy/transitional (ADX={adx:.1f})",
            'unknown': "Insufficient data",
        }

        return descriptions.get(regime, "Unknown regime")
