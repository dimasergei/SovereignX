"""
Forex Strategy - Session breakouts + off-hours mean reversion.

Trading approaches:
1. London/NY kill zones: Session breakouts
2. Off-hours (ranging): Mean reversion at support/resistance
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

    Off-Hours Mean Reversion:
    - Only when regime is 'ranging'
    - RSI extremes at support/resistance levels
    """

    def __init__(self):
        super().__init__('forex')
        self.params = FOREX_PARAMS

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Forex trades during London, NY sessions, and off-hours for ranging.

        Returns True during:
        - London: 03:00-05:00 EST
        - NY: 09:30-11:30 EST
        - Off-hours: For mean reversion only
        """
        hour = current_time.hour
        minute = current_time.minute
        time_decimal = hour + minute / 60

        # Skip weekends
        if current_time.weekday() >= 5:
            return False

        # Always allow - strategy selection is time-based
        return True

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

        # AGGRESSIVE: Mean reversion allowed in ALL regimes (not just ranging)
        # Also try if breakout didn't produce signal
        if self.params.get('allow_off_hours', True):
            return self._mean_reversion_signal(symbol, df, regime)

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

    def _mean_reversion_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Generate mean reversion signal at support/resistance.

        Entry: RSI extreme + price at S/R level
        SL: Beyond S/R
        TP: 50% of range
        """
        rsi = self._calculate_rsi(df)
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        # Find support/resistance (8-hour range)
        recent_low = df['low'].tail(96).min()
        recent_high = df['high'].tail(96).max()
        range_size = recent_high - recent_low

        rsi_oversold = self.params.get('rsi_oversold', 30)
        rsi_overbought = self.params.get('rsi_overbought', 70)

        # Oversold at support - BUY
        if rsi < rsi_oversold and price < recent_low + atr:
            entry = recent_low + (atr * 0.2)
            sl = recent_low - (atr * 1.0)
            tp = recent_low + (range_size * 0.5)

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            confidence = min(1.0, (rsi_oversold - rsi) / 15)

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 5),
                stop_loss=round(sl, 5),
                take_profit=round(tp, 5),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('forex_expiry_minutes', 45),
                strategy='forex_mean_reversion',
                regime='ranging',
                confidence=confidence,
                reason=f"RSI={rsi:.1f} oversold at support"
            )

        # Overbought at resistance - SELL
        if rsi > rsi_overbought and price > recent_high - atr:
            entry = recent_high - (atr * 0.2)
            sl = recent_high + (atr * 1.0)
            tp = recent_high - (range_size * 0.5)

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            confidence = min(1.0, (rsi - rsi_overbought) / 15)

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 5),
                stop_loss=round(sl, 5),
                take_profit=round(tp, 5),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('forex_expiry_minutes', 45),
                strategy='forex_mean_reversion',
                regime='ranging',
                confidence=confidence,
                reason=f"RSI={rsi:.1f} overbought at resistance"
            )

        return None
