"""
Regime Detector - Market regime classification for strategy selection.

Detects: trending_up, trending_down, strong_trend_up, strong_trend_down, ranging, choppy
Uses ADX for trend strength, +DI/-DI for direction, and EMAs for confirmation.

Asset-class-specific thresholds:
- Crypto: ADX trending > 30
- Forex: ADX trending > 25
- Metals: ADX trending > 25, ADX ceiling 60 (filter late entries)
- Indices: ADX trending > 25
"""

import logging
from typing import Dict, Optional
import pandas as pd
import numpy as np

from config.trading_constants import (
    ADX_PERIOD, ADX_RANGING_MAX, ADX_TRENDING_MIN, ADX_STRONG_TREND,
    EMA_FAST, EMA_MEDIUM, EMA_SLOW
)
from config.asset_class_params import get_adx_params, has_adx_ceiling, get_asset_class

logger = logging.getLogger(__name__)


class RegimeDetector:
    """
    Detects market regime for strategy selection.

    Research-based thresholds (crypto needs higher due to baseline volatility):
    - ADX < 20: True ranging (safe for mean reversion)
    - ADX 20-30: Choppy/transitional (CAUTION - low confidence)
    - ADX 30-45: Confirmed trend (momentum strategies)
    - ADX > 45: Strong trend (aggressive trend following)

    Regimes returned:
    - strong_trend_up: ADX > 45, +DI > -DI, bullish EMAs
    - strong_trend_down: ADX > 45, -DI > +DI, bearish EMAs
    - trending_up: ADX 30-45, +DI > -DI
    - trending_down: ADX 30-45, -DI > +DI
    - ranging: ADX < 20 (safe for mean reversion)
    - choppy: ADX 20-30 (transitional, trade with caution)
    """

    def __init__(self, config: Optional[Dict] = None):
        """Initialize with optional config overrides."""
        # Use research-based constants
        self.ema_fast = EMA_FAST  # 8
        self.ema_medium = EMA_MEDIUM  # 21
        self.ema_slow = EMA_SLOW  # 55
        self.adx_period = ADX_PERIOD  # 10
        self.adx_ranging = ADX_RANGING_MAX  # 20
        self.adx_trending = ADX_TRENDING_MIN  # 30
        self.adx_strong = ADX_STRONG_TREND  # 45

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

        # Calculate indicators including +DI/-DI for direction
        adx, plus_di, minus_di = self._calculate_adx_with_di(df)
        ema_fast = df['close'].ewm(span=self.ema_fast, adjust=False).mean().iloc[-1]
        ema_medium = df['close'].ewm(span=self.ema_medium, adjust=False).mean().iloc[-1]
        ema_slow = df['close'].ewm(span=self.ema_slow, adjust=False).mean().iloc[-1]
        price = df['close'].iloc[-1]

        # Determine EMA trend (use 8/21/55 structure)
        if price > ema_fast > ema_medium > ema_slow:
            ema_trend = 'bullish'
        elif price < ema_fast < ema_medium < ema_slow:
            ema_trend = 'bearish'
        else:
            ema_trend = 'neutral'

        # Determine DI trend direction
        di_bullish = plus_di > minus_di
        di_bearish = minus_di > plus_di

        # Classify regime using research-based thresholds:
        # ADX < 20: True ranging (safe for mean reversion)
        # ADX 20-30: Choppy/transitional (CAUTION)
        # ADX 30-45: Confirmed trend
        # ADX > 45: Strong trend

        if adx >= self.adx_strong:
            # Very strong trend (ADX > 45)
            if di_bullish and ema_trend == 'bullish':
                regime = 'strong_trend_up'
            elif di_bearish and ema_trend == 'bearish':
                regime = 'strong_trend_down'
            elif di_bullish:
                regime = 'trending_up'
            elif di_bearish:
                regime = 'trending_down'
            else:
                regime = 'choppy'
            tradeable = True
            strength = min(1.0, (adx - self.adx_strong) / 20 + 0.8)

        elif adx >= self.adx_trending:
            # Confirmed trend (ADX 30-45)
            if di_bullish and ema_trend in ('bullish', 'neutral'):
                regime = 'trending_up'
            elif di_bearish and ema_trend in ('bearish', 'neutral'):
                regime = 'trending_down'
            else:
                regime = 'choppy'
            tradeable = True
            strength = min(0.8, (adx - self.adx_trending) / 15 + 0.5)

        elif adx <= self.adx_ranging:
            # True ranging market (ADX < 20)
            regime = 'ranging'
            tradeable = True
            strength = 1.0 - (adx / self.adx_ranging)

        else:
            # Choppy/transitional (ADX 20-30) - CAUTION zone
            regime = 'choppy'
            tradeable = True  # Allow but with caution
            strength = 0.3  # Low confidence

        return {
            'regime': regime,
            'adx': round(adx, 2),
            'plus_di': round(plus_di, 2),
            'minus_di': round(minus_di, 2),
            'trend_strength': round(strength, 2),
            'ema_trend': ema_trend,
            'tradeable': tradeable,
            'ema_fast': round(ema_fast, 5),
            'ema_medium': round(ema_medium, 5),
            'ema_slow': round(ema_slow, 5),
            'price': round(price, 5),
        }

    def _calculate_adx_with_di(self, df: pd.DataFrame) -> tuple:
        """
        Calculate ADX with +DI and -DI for trend direction.

        Returns:
            Tuple of (adx, plus_di, minus_di)
        """
        period = self.adx_period

        if len(df) < period * 2:
            return 0.0, 0.0, 0.0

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

        if len(adx) > 0:
            return adx[-1], plus_di[-1], minus_di[-1]
        return 0.0, 0.0, 0.0

    def _calculate_adx(self, df: pd.DataFrame) -> float:
        """
        Calculate Average Directional Index (ADX).

        ADX measures trend strength regardless of direction.
        """
        adx, _, _ = self._calculate_adx_with_di(df)
        return adx

    def _wilder_smooth(self, data: np.ndarray, period: int) -> np.ndarray:
        """Wilder's smoothing method (used in ADX/ATR)."""
        result = np.zeros_like(data)
        result[period - 1] = np.mean(data[:period])

        for i in range(period, len(data)):
            result[i] = (result[i - 1] * (period - 1) + data[i]) / period

        return result

    def detect_for_symbol(self, symbol: str, df: pd.DataFrame) -> Dict:
        """
        Detect market regime using asset-class-specific thresholds.

        Asset-class differences:
        - Crypto: ADX trending > 30 (higher volatility baseline)
        - Forex: ADX trending > 25
        - Metals: ADX trending > 25, ADX ceiling 60 (filter late entries)
        - Indices: ADX trending > 25

        Args:
            symbol: Trading symbol (determines asset class)
            df: DataFrame with OHLCV data

        Returns:
            Dict with regime info including asset-class-specific adjustments
        """
        if df is None or len(df) < self.ema_slow + 10:
            return {
                'regime': 'unknown',
                'adx': 0,
                'trend_strength': 0,
                'ema_trend': 'neutral',
                'tradeable': False,
                'asset_class': get_asset_class(symbol)
            }

        # Get asset-class-specific ADX thresholds
        adx_period, adx_ranging, adx_trending, adx_ceiling = get_adx_params(symbol)
        asset_class = get_asset_class(symbol)

        # Calculate indicators
        adx, plus_di, minus_di = self._calculate_adx_with_di(df)
        ema_fast = df['close'].ewm(span=self.ema_fast, adjust=False).mean().iloc[-1]
        ema_medium = df['close'].ewm(span=self.ema_medium, adjust=False).mean().iloc[-1]
        ema_slow = df['close'].ewm(span=self.ema_slow, adjust=False).mean().iloc[-1]
        price = df['close'].iloc[-1]

        # Check ADX ceiling (metals: filter when ADX > 60)
        adx_ceiling_exceeded = False
        if adx_ceiling and adx > adx_ceiling:
            adx_ceiling_exceeded = True
            logger.debug(f"[{symbol}] ADX ceiling exceeded: {adx:.1f} > {adx_ceiling}")

        # Determine EMA trend
        if price > ema_fast > ema_medium > ema_slow:
            ema_trend = 'bullish'
        elif price < ema_fast < ema_medium < ema_slow:
            ema_trend = 'bearish'
        else:
            ema_trend = 'neutral'

        # Determine DI trend direction
        di_bullish = plus_di > minus_di
        di_bearish = minus_di > plus_di

        # Strong trend threshold (45 for all asset classes)
        adx_strong = 45

        # Classify regime using ASSET-CLASS-SPECIFIC thresholds
        if adx >= adx_strong:
            # Very strong trend
            if di_bullish and ema_trend == 'bullish':
                regime = 'strong_trend_up'
            elif di_bearish and ema_trend == 'bearish':
                regime = 'strong_trend_down'
            elif di_bullish:
                regime = 'trending_up'
            elif di_bearish:
                regime = 'trending_down'
            else:
                regime = 'choppy'
            tradeable = not adx_ceiling_exceeded  # Don't trade if ceiling exceeded
            strength = min(1.0, (adx - adx_strong) / 20 + 0.8)

        elif adx >= adx_trending:
            # Confirmed trend (asset-class-specific threshold)
            if di_bullish and ema_trend in ('bullish', 'neutral'):
                regime = 'trending_up'
            elif di_bearish and ema_trend in ('bearish', 'neutral'):
                regime = 'trending_down'
            else:
                regime = 'choppy'
            tradeable = not adx_ceiling_exceeded
            strength = min(0.8, (adx - adx_trending) / 15 + 0.5)

        elif adx <= adx_ranging:
            # True ranging market
            regime = 'ranging'
            tradeable = True  # Ranging is always tradeable (mean reversion)
            strength = 1.0 - (adx / adx_ranging)

        else:
            # Choppy/transitional zone
            regime = 'choppy'
            tradeable = True  # Allow but with caution
            strength = 0.3

        return {
            'regime': regime,
            'adx': round(adx, 2),
            'plus_di': round(plus_di, 2),
            'minus_di': round(minus_di, 2),
            'trend_strength': round(strength, 2),
            'ema_trend': ema_trend,
            'tradeable': tradeable,
            'ema_fast': round(ema_fast, 5),
            'ema_medium': round(ema_medium, 5),
            'ema_slow': round(ema_slow, 5),
            'price': round(price, 5),
            'asset_class': asset_class,
            'adx_ceiling_exceeded': adx_ceiling_exceeded,
            'adx_thresholds': {
                'ranging': adx_ranging,
                'trending': adx_trending,
                'ceiling': adx_ceiling
            }
        }

    def get_regime_description(self, regime_info: Dict) -> str:
        """Get human-readable regime description."""
        regime = regime_info.get('regime', 'unknown')
        adx = regime_info.get('adx', 0)
        plus_di = regime_info.get('plus_di', 0)
        minus_di = regime_info.get('minus_di', 0)
        asset_class = regime_info.get('asset_class', '')

        descriptions = {
            'strong_trend_up': f"Strong uptrend (ADX={adx:.1f}, +DI={plus_di:.1f})",
            'strong_trend_down': f"Strong downtrend (ADX={adx:.1f}, -DI={minus_di:.1f})",
            'trending_up': f"Uptrend (ADX={adx:.1f}, +DI={plus_di:.1f})",
            'trending_down': f"Downtrend (ADX={adx:.1f}, -DI={minus_di:.1f})",
            'ranging': f"Range-bound (ADX={adx:.1f})",
            'choppy': f"Choppy/transitional (ADX={adx:.1f}) - CAUTION",
            'unknown': "Insufficient data",
        }

        desc = descriptions.get(regime, "Unknown regime")
        if regime_info.get('adx_ceiling_exceeded'):
            desc += " [ADX CEILING EXCEEDED - NO TRADE]"
        if asset_class:
            desc = f"[{asset_class}] {desc}"

        return desc
