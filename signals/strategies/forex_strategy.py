"""
Forex Strategy - Session breakouts + ranging RSI momentum.

Trading approaches:
1. London/NY kill zones: Session breakouts
2. Ranging markets (ADX < 20): RSI 50-level momentum crossover
   (Research shows RSI 30/70 mean reversion produces negative returns in forex)
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import FOREX_PARAMS, LIMIT_ORDER
from config.symbols import price_to_pips

logger = logging.getLogger(__name__)


class ForexStrategy(BaseStrategy):
    """
    Forex strategy optimized for major and cross pairs.

    Kill Zone Breakouts (London 03:00-05:00 EST, NY 09:30-11:30 EST):
    - Trade Asian range breakouts with momentum confirmation
    - Use limit orders just beyond range with buffer

    Ranging Markets (ADX < 20):
    - RSI 50-level momentum crossover
    - Catches directional swings within range
    - Research shows RSI 30/70 mean reversion is negative EV in forex
    """

    def __init__(self):
        super().__init__('forex')
        self.params = FOREX_PARAMS

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Forex trades during London, NY sessions, and off-hours for ranging.

        Forex hours: Sunday 5 PM ET to Friday 5 PM ET
        """
        # Use core market hours check for consistency
        from core.market_hours import is_market_open
        return is_market_open(symbol, current_time)

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate forex signal based on time and regime."""
        if df is None or len(df) < 100:
            return None

        current_time = datetime.now()
        hour = current_time.hour + current_time.minute / 60

        # AGGRESSIVE: Expanded session hours for breakouts
        # London: 02:00-07:00, NY: 08:00-15:00
        if 2.0 <= hour <= 7.0 or 8.0 <= hour <= 15.0:
            signal = self._breakout_signal(symbol, df, regime)
            if signal:
                return signal

        # RSI momentum only in RANGING markets (ADX < 20)
        # Research: Mean reversion at RSI 30/70 is negative EV in forex
        # Instead use RSI 50 crossover for momentum in ranges
        adx = regime.get('adx', 50)
        if adx < 20 and self.params.get('allow_off_hours', True):
            return self._rsi_momentum_signal(symbol, df, regime)

        return None

    def _breakout_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Generate Asian range breakout signal.

        Entry: Limit order just beyond Asian range
        SL: Opposite side of range + buffer
        TP: 1.5x range size
        """
        # Get Asian range (last 60 M5 candles = 5 hours)
        asian_high = df['high'].tail(60).max()
        asian_low = df['low'].tail(60).min()
        asian_range = asian_high - asian_low

        # Validate range (15-60 pips for major pairs)
        min_range = self.params.get('min_range_pips', 15) * 0.0001
        max_range = self.params.get('max_range_pips', 60) * 0.0001

        if not (min_range <= asian_range <= max_range):
            return None

        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        buffer = self.params.get('breakout_buffer_pips', 3) * 0.0001

        # Determine breakout direction based on recent momentum
        recent_close = df['close'].tail(6)  # Last 30 min
        momentum = (recent_close.iloc[-1] - recent_close.iloc[0]) / asian_range

        # AGGRESSIVE: Lower momentum threshold (was 0.3)
        if momentum > 0.15:  # Bullish momentum
            entry = asian_high + buffer
            sl = asian_low - (atr * 0.5)
            tp = entry + (asian_range * self.params.get('tp_multiplier', 1.2))
            direction = 'BUY'
            confidence = min(1.0, abs(momentum) * 2)  # Scale up confidence

        elif momentum < -0.15:  # Bearish momentum
            entry = asian_low - buffer
            sl = asian_high + (atr * 0.5)
            tp = entry - (asian_range * self.params.get('tp_multiplier', 1.2))
            direction = 'SELL'
            confidence = min(1.0, abs(momentum) * 2)

        else:
            return None  # No clear direction

        # Validate R:R
        if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
            return None

        return LimitOrderSignal(
            symbol=symbol,
            direction=direction,
            entry_price=round(entry, 5),
            stop_loss=round(sl, 5),
            take_profit=round(tp, 5),
            lot_size=0,  # Calculated by engine
            expiry_minutes=LIMIT_ORDER.get('forex_expiry_minutes', 45),
            strategy='forex_breakout',
            regime='breakout',
            confidence=confidence,
            reason=f"Asian range breakout {direction}, range={price_to_pips(symbol, asian_range):.1f}pips"
        )

    def _rsi_momentum_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Generate RSI 50-level momentum crossover signal.

        Only fires in ranging markets (ADX < 20).
        BUY: RSI crosses above 50 (bullish momentum)
        SELL: RSI crosses below 50 (bearish momentum)

        Research shows this outperforms RSI 30/70 mean reversion in forex.
        """
        if len(df) < 20:
            return None

        # Calculate RSI for last 2 bars to detect crossover
        rsi_current = self._calculate_rsi(df)
        rsi_prev = self._calculate_rsi(df.iloc[:-1])

        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        # Find range for S/R context
        recent_low = df['low'].tail(96).min()
        recent_high = df['high'].tail(96).max()
        range_size = recent_high - recent_low

        # RSI crosses above 50 - bullish momentum
        if rsi_prev < 50 and rsi_current >= 50:
            entry = price + (atr * 0.1)  # Slight buffer above current price
            sl = recent_low - (atr * 0.5)
            tp = entry + (range_size * 0.4)  # Target 40% of range

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            # Confidence based on strength of crossover
            confidence = min(0.6, (rsi_current - 50) / 20 + 0.3)

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 5),
                stop_loss=round(sl, 5),
                take_profit=round(tp, 5),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('forex_expiry_minutes', 45),
                strategy='forex_rsi_momentum',
                regime=regime.get('regime', 'ranging'),  # Use actual regime from detector
                confidence=confidence,
                reason=f"RSI crossed above 50 ({rsi_prev:.1f}->{rsi_current:.1f}), ADX={regime.get('adx', 0):.1f}"
            )

        # RSI crosses below 50 - bearish momentum
        if rsi_prev > 50 and rsi_current <= 50:
            entry = price - (atr * 0.1)  # Slight buffer below current price
            sl = recent_high + (atr * 0.5)
            tp = entry - (range_size * 0.4)  # Target 40% of range

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            # Confidence based on strength of crossover
            confidence = min(0.6, (50 - rsi_current) / 20 + 0.3)

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 5),
                stop_loss=round(sl, 5),
                take_profit=round(tp, 5),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('forex_expiry_minutes', 45),
                strategy='forex_rsi_momentum',
                regime=regime.get('regime', 'ranging'),  # Use actual regime from detector
                confidence=confidence,
                reason=f"RSI crossed below 50 ({rsi_prev:.1f}->{rsi_current:.1f}), ADX={regime.get('adx', 0):.1f}"
            )

        return None
