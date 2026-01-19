"""
Forex Strategy - Session breakouts + ranging RSI momentum.

Research-based parameters:
- RSI(9) for momentum (Research: "RSI 7-9 provides sufficient responsiveness while filtering noise")
- 8/21 EMA for entry signals (Research: "8/21 EMA for signals")
- 200 EMA trend filter (only longs above, shorts below)
- ADX < 20 for ranging market RSI momentum
- RSI 50-level crossover (not 30/70 mean reversion - negative EV in forex)

Trading approaches:
1. London/NY kill zones: Session breakouts with 8/21 EMA alignment + 200 EMA filter
2. Ranging markets (ADX < 20): RSI 50-level momentum crossover with EMA confirmation
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import FOREX_PARAMS, LIMIT_ORDER
from config.symbols import price_to_pips

logger = logging.getLogger(__name__)


# Research-based RSI period for forex (7-9 is optimal)
FOREX_RSI_PERIOD = 9


class ForexStrategy(BaseStrategy):
    """
    Forex strategy optimized for major and cross pairs.

    Research-based parameters:
    - RSI(9): "RSI 7-9 provides sufficient responsiveness while filtering noise"
    - 8/21 EMA for entry signals: Short-term trend confirmation
    - 200 EMA trend filter: Only longs above, shorts below
    - ADX < 20: Safe for RSI momentum in ranging markets

    Kill Zone Breakouts (London 02:00-07:00 EST, NY 08:00-15:00 EST):
    - Trade Asian range breakouts with 8/21 EMA alignment
    - 200 EMA trend filter enforced
    - Use limit orders just beyond range with buffer

    Ranging Markets (ADX < 20):
    - RSI 50-level momentum crossover with 8/21 EMA confirmation
    - Catches directional swings within range
    - Research shows RSI 30/70 mean reversion is negative EV in forex
    """

    def __init__(self):
        super().__init__('forex')
        self.params = FOREX_PARAMS
        # Override RSI period to 9 for forex per research
        self.rsi_period = FOREX_RSI_PERIOD
        # EMA periods for entry signals (Research: 8/21)
        self.fast_ema_period = self.params.get('fast_ema', 8)
        self.slow_ema_period = self.params.get('slow_ema', 21)

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Forex trades during London, NY sessions, and off-hours for ranging.

        Forex hours: Sunday 5 PM ET to Friday 5 PM ET
        """
        from core.market_hours import is_market_open
        return is_market_open(symbol, current_time)

    def _calculate_rsi(self, df: pd.DataFrame, period: int = FOREX_RSI_PERIOD) -> float:
        """
        Calculate RSI with forex-optimized period (9).

        Research: "RSI 7-9 provides sufficient responsiveness while filtering noise"
        """
        close = df['close'].values
        if len(close) < period + 1:
            return 50.0

        delta = np.diff(close)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)

        # Wilder's smoothing
        avg_gain = np.mean(gains[:period])
        avg_loss = np.mean(losses[:period])
        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def _calculate_ema200(self, df: pd.DataFrame) -> float:
        """Calculate 200 EMA for trend filter."""
        if len(df) < 200:
            return df['close'].iloc[-1]
        return df['close'].ewm(span=200, adjust=False).mean().iloc[-1]

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate forex signal based on time and regime."""
        if df is None or len(df) < 200:  # Need 200 bars for EMA filter
            return None

        current_time = datetime.now()
        hour = current_time.hour + current_time.minute / 60

        # Calculate EMAs for entry signals (Research: 8/21 for signals)
        ema8 = self._calculate_ema(df, self.fast_ema_period)
        ema21 = self._calculate_ema(df, self.slow_ema_period)
        ema200 = self._calculate_ema200(df)
        price = df['close'].iloc[-1]

        # Expanded session hours for breakouts
        # London: 02:00-07:00, NY: 08:00-15:00
        if 2.0 <= hour <= 7.0 or 8.0 <= hour <= 15.0:
            signal = self._breakout_signal(symbol, df, regime, ema8, ema21, ema200)
            if signal:
                return signal

        # RSI momentum only in RANGING markets (ADX < 20)
        # Research: Mean reversion at RSI 30/70 is negative EV in forex
        # Instead use RSI 50 crossover for momentum in ranges
        adx = regime.get('adx', 50)
        if adx < 20 and self.params.get('allow_off_hours', True):
            return self._rsi_momentum_signal(symbol, df, regime, ema8, ema21, ema200)

        return None

    def _breakout_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict,
        ema8: float,
        ema21: float,
        ema200: float
    ) -> Optional[LimitOrderSignal]:
        """
        Generate Asian range breakout signal with 8/21 EMA alignment + 200 EMA filter.

        Entry: Limit order just beyond Asian range
        SL: Opposite side of range + buffer
        TP: 1.5x range size

        CRITICAL: EMA alignment enforced
        - BUY: EMA8 > EMA21 AND price > 200 EMA
        - SELL: EMA8 < EMA21 AND price < 200 EMA
        """
        # Get Asian range (last 60 M5 candles = 5 hours)
        asian_high = df['high'].tail(60).max()
        asian_low = df['low'].tail(60).min()
        asian_range = asian_high - asian_low

        # Validate range (8-100 pips for major pairs)
        min_range = self.params.get('min_range_pips', 8) * 0.0001
        max_range = self.params.get('max_range_pips', 100) * 0.0001

        if not (min_range <= asian_range <= max_range):
            return None

        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        buffer = self.params.get('breakout_buffer_pips', 2) * 0.0001

        # Determine breakout direction based on recent momentum
        recent_close = df['close'].tail(6)  # Last 30 min
        momentum = (recent_close.iloc[-1] - recent_close.iloc[0]) / asian_range

        # Lower momentum threshold (0.15)
        if momentum > 0.15:  # Bullish momentum
            # === 8/21 EMA ALIGNMENT + 200 EMA TREND FILTER ===
            # Research: "8/21 EMA for signals" + "only take longs when price > 200 EMA"
            if ema8 <= ema21:
                logger.debug(f"[{symbol}] Bullish breakout blocked - EMA8 {ema8:.5f} <= EMA21 {ema21:.5f}")
                return None
            if price < ema200:
                logger.debug(f"[{symbol}] Bullish breakout blocked - price {price:.5f} < 200 EMA {ema200:.5f}")
                return None

            entry = asian_high + buffer
            sl = asian_low - (atr * 0.5)
            tp = entry + (asian_range * self.params.get('tp_multiplier', 1.2))
            direction = 'BUY'
            confidence = min(1.0, abs(momentum) * 2)

        elif momentum < -0.15:  # Bearish momentum
            # === 8/21 EMA ALIGNMENT + 200 EMA TREND FILTER ===
            # Research: "8/21 EMA for signals" + "only take shorts when price < 200 EMA"
            if ema8 >= ema21:
                logger.debug(f"[{symbol}] Bearish breakout blocked - EMA8 {ema8:.5f} >= EMA21 {ema21:.5f}")
                return None
            if price > ema200:
                logger.debug(f"[{symbol}] Bearish breakout blocked - price {price:.5f} > 200 EMA {ema200:.5f}")
                return None

            entry = asian_low - buffer
            sl = asian_high + (atr * 0.5)
            tp = entry - (asian_range * self.params.get('tp_multiplier', 1.2))
            direction = 'SELL'
            confidence = min(1.0, abs(momentum) * 2)

        else:
            return None  # No clear direction

        # Validate R:R (Research: 1:2 minimum)
        if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 2.0)):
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
            reason=f"Asian range breakout {direction}, range={price_to_pips(symbol, asian_range):.1f}pips, 8/21+200 EMA aligned"
        )

    def _rsi_momentum_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict,
        ema8: float,
        ema21: float,
        ema200: float
    ) -> Optional[LimitOrderSignal]:
        """
        Generate RSI(9) 50-level momentum crossover signal with 8/21 EMA + 200 EMA filter.

        Only fires in ranging markets (ADX < 20).
        BUY: RSI crosses above 50 AND EMA8 > EMA21 AND price > 200 EMA
        SELL: RSI crosses below 50 AND EMA8 < EMA21 AND price < 200 EMA

        Research shows this outperforms RSI 30/70 mean reversion in forex.
        """
        if len(df) < 20:
            return None

        # Calculate RSI(9) for last 2 bars to detect crossover
        rsi_current = self._calculate_rsi(df, period=FOREX_RSI_PERIOD)
        rsi_prev = self._calculate_rsi(df.iloc[:-1], period=FOREX_RSI_PERIOD)

        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        # Find range for S/R context
        recent_low = df['low'].tail(96).min()
        recent_high = df['high'].tail(96).max()
        range_size = recent_high - recent_low

        # RSI crosses above 50 - bullish momentum
        if rsi_prev < 50 and rsi_current >= 50:
            # === 8/21 EMA ALIGNMENT + 200 EMA TREND FILTER ===
            if ema8 <= ema21:
                logger.debug(f"[{symbol}] RSI bullish crossover blocked - EMA8 {ema8:.5f} <= EMA21 {ema21:.5f}")
                return None
            if price < ema200:
                logger.debug(f"[{symbol}] RSI bullish crossover blocked - price {price:.5f} < 200 EMA {ema200:.5f}")
                return None

            entry = price + (atr * 0.1)  # Slight buffer above current price
            sl = recent_low - (atr * 0.5)
            tp = entry + (range_size * 0.4)  # Target 40% of range

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 2.0)):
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
                regime=regime.get('regime', 'ranging'),
                confidence=confidence,
                reason=f"RSI(9) crossed above 50 ({rsi_prev:.1f}->{rsi_current:.1f}), 8/21+200 EMA aligned, ADX={regime.get('adx', 0):.1f}"
            )

        # RSI crosses below 50 - bearish momentum
        if rsi_prev > 50 and rsi_current <= 50:
            # === 8/21 EMA ALIGNMENT + 200 EMA TREND FILTER ===
            if ema8 >= ema21:
                logger.debug(f"[{symbol}] RSI bearish crossover blocked - EMA8 {ema8:.5f} >= EMA21 {ema21:.5f}")
                return None
            if price > ema200:
                logger.debug(f"[{symbol}] RSI bearish crossover blocked - price {price:.5f} > 200 EMA {ema200:.5f}")
                return None

            entry = price - (atr * 0.1)  # Slight buffer below current price
            sl = recent_high + (atr * 0.5)
            tp = entry - (range_size * 0.4)  # Target 40% of range

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 2.0)):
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
                regime=regime.get('regime', 'ranging'),
                confidence=confidence,
                reason=f"RSI(9) crossed below 50 ({rsi_prev:.1f}->{rsi_current:.1f}), 8/21+200 EMA aligned, ADX={regime.get('adx', 0):.1f}"
            )

        return None
