"""
Commodity Strategy - Pure trend following for oil and energy.

Trading hours: 6:00 AM - 5:00 PM EST (with brief close 5:00-6:00 PM).
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import COMMODITY_PARAMS, LIMIT_ORDER

logger = logging.getLogger(__name__)


class CommodityStrategy(BaseStrategy):
    """
    Commodity strategy for BRENT, WTI oil.

    Pure EMA-based trend following:
    - Only trade when EMA20 > EMA50 (long) or EMA20 < EMA50 (short)
    - Wait for pullback to EMA20
    - Entry: Limit at EMA20 level
    - Skip choppy/ranging conditions (ADX < 20)

    Also handles metals (XAUUSD, XAGUSD) with similar approach
    but tighter risk parameters.
    """

    def __init__(self):
        super().__init__('commodity')
        self.params = COMMODITY_PARAMS

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Commodities trade most of the day.

        Oil: 6:00 AM - 5:00 PM EST
        Metals: Nearly 24 hours (skip 5:00-6:00 PM EST)
        """
        hour = current_time.hour + current_time.minute / 60

        # Skip weekends
        if current_time.weekday() >= 5:
            return False

        # Skip the brief close period (5:00-6:00 PM EST)
        if 17.0 <= hour < 18.0:
            return False

        # Oil: 6:00 AM - 5:00 PM
        if 'WTI' in symbol or 'BRENT' in symbol:
            return 6.0 <= hour <= 17.0

        # Metals: nearly 24 hours
        return True

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate commodity signal based on regime and EMA alignment."""
        if df is None or len(df) < 100:
            return None

        regime_type = regime.get('regime', 'unknown')

        # Only trade trending markets for commodities
        if regime_type not in ['trending_up', 'trending_down']:
            return None

        # Require decent trend strength
        if regime.get('trend_strength', 0) < 0.4:
            return None

        # Check if this is a metal or oil
        is_metal = 'XAU' in symbol or 'XAG' in symbol

        if is_metal:
            return self._metal_trend(symbol, df, regime)
        else:
            return self._oil_trend(symbol, df, regime)

    def _oil_trend(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Pure EMA trend following for oil.

        Entry: Pullback to EMA20 in aligned trend
        SL: Beyond EMA50
        TP: 3x ATR in trend direction
        """
        ema20 = self._calculate_ema(df, self.params.get('fast_ema', 20))
        ema50 = self._calculate_ema(df, self.params.get('slow_ema', 50))
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        pullback_threshold = self.params.get('pullback_threshold_pct', 0.8) / 100

        # Uptrend: EMA20 > EMA50, buy pullback
        if regime.get('regime') == 'trending_up':
            if ema20 <= ema50:
                return None  # EMAs not aligned

            # Check if price is near EMA20 (within threshold)
            distance_to_ema = (price - ema20) / ema20
            if not (-pullback_threshold <= distance_to_ema <= pullback_threshold):
                return None  # Not at EMA level

            entry = ema20 * 1.001
            sl = ema50 - (atr * 0.5)
            tp = price + (atr * self.params.get('atr_tp_multiplier', 3.0))

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('commodity_expiry_minutes', 90),
                strategy='commodity_trend',
                regime=regime.get('regime'),
                confidence=regime.get('trend_strength', 0.5),
                reason=f"Oil uptrend, pullback to EMA20"
            )

        # Downtrend: EMA20 < EMA50, sell pullback
        if regime.get('regime') == 'trending_down':
            if ema20 >= ema50:
                return None  # EMAs not aligned

            # Check if price is near EMA20 (within threshold)
            distance_to_ema = (price - ema20) / ema20
            if not (-pullback_threshold <= distance_to_ema <= pullback_threshold):
                return None  # Not at EMA level

            entry = ema20 * 0.999
            sl = ema50 + (atr * 0.5)
            tp = price - (atr * self.params.get('atr_tp_multiplier', 3.0))

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('commodity_expiry_minutes', 90),
                strategy='commodity_trend',
                regime=regime.get('regime'),
                confidence=regime.get('trend_strength', 0.5),
                reason=f"Oil downtrend, pullback to EMA20"
            )

        return None

    def _metal_trend(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Conservative trend following for metals (gold, silver).

        Similar to oil but with tighter parameters.
        Entry: Pullback to EMA20
        SL: Tighter than oil (1.2x ATR)
        TP: 2x ATR
        """
        ema20 = self._calculate_ema(df, self.params.get('fast_ema', 20))
        ema50 = self._calculate_ema(df, self.params.get('slow_ema', 50))
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        # Tighter pullback threshold for metals
        pullback_threshold = self.params.get('metal_pullback_pct', 0.5) / 100

        # Uptrend
        if regime.get('regime') == 'trending_up':
            if ema20 <= ema50:
                return None

            distance_to_ema = (price - ema20) / ema20
            if not (-pullback_threshold <= distance_to_ema <= pullback_threshold):
                return None

            entry = ema20 * 1.0005  # Tighter entry
            sl = ema20 - (atr * 1.2)  # Tighter SL
            tp = price + (atr * 2.0)  # More conservative TP

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('metal_expiry_minutes', 60),
                strategy='metal_trend',
                regime=regime.get('regime'),
                confidence=regime.get('trend_strength', 0.5) * 0.9,  # Slightly lower confidence
                reason=f"Metal uptrend, pullback to EMA20"
            )

        # Downtrend
        if regime.get('regime') == 'trending_down':
            if ema20 >= ema50:
                return None

            distance_to_ema = (price - ema20) / ema20
            if not (-pullback_threshold <= distance_to_ema <= pullback_threshold):
                return None

            entry = ema20 * 0.9995  # Tighter entry
            sl = ema20 + (atr * 1.2)  # Tighter SL
            tp = price - (atr * 2.0)  # More conservative TP

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('metal_expiry_minutes', 60),
                strategy='metal_trend',
                regime=regime.get('regime'),
                confidence=regime.get('trend_strength', 0.5) * 0.9,
                reason=f"Metal downtrend, pullback to EMA20"
            )

        return None
