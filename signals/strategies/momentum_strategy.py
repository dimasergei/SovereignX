"""
Momentum Strategy - RSI(5) momentum with volume confirmation.

Research-based parameters:
- RSI(5) > 50: Bullish momentum (BUY signal)
- RSI(5) < 50: Bearish momentum (SELL signal)
- Require 2x average volume for confirmation
- 2:1 R:R minimum, 2x ATR stop loss
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import pandas as pd
import numpy as np

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import LIMIT_ORDER
from config.trading_constants import (
    RSI_PERIOD, RSI_MOMENTUM_LEVEL,
    EMA_FAST, EMA_MEDIUM, EMA_SLOW,
    VOLUME_THRESHOLD_MULT, VOLUME_PERIOD,
    ATR_MULT_MOMENTUM, RR_RATIO_MOMENTUM,
    BB_PERIOD, BB_STD_DEV
)

logger = logging.getLogger(__name__)


class MomentumStrategy(BaseStrategy):
    """
    RSI(5) momentum strategy with volume confirmation.

    Research shows RSI(5) momentum achieved 122% CAGR vs 101% for buy-and-hold.
    Key insight: Use RSI as MOMENTUM indicator (>50 bullish), NOT mean reversion.

    Entry Criteria:
    - RSI(5) crosses above 50: BUY (bullish momentum)
    - RSI(5) crosses below 50: SELL (bearish momentum)
    - Volume >= 2x average volume (confirmation)
    - Price aligned with EMA structure

    Works best in:
    - Trending markets (ADX >= 30)
    - Strong trends (ADX >= 45)

    Avoid in:
    - Ranging markets (ADX < 20)
    - Choppy markets (ADX 20-30, lower confidence)
    """

    def __init__(self):
        super().__init__('momentum')
        # RSI settings
        self.rsi_period = RSI_PERIOD
        self.rsi_momentum = RSI_MOMENTUM_LEVEL
        self.prev_rsi: Dict[str, float] = {}  # Track previous RSI for crossover

        # EMA settings
        self.ema_fast = EMA_FAST
        self.ema_medium = EMA_MEDIUM
        self.ema_slow = EMA_SLOW

        # Volume settings
        self.volume_period = VOLUME_PERIOD
        self.volume_threshold = VOLUME_THRESHOLD_MULT

        # Bollinger settings for squeeze detection
        self.bb_period = BB_PERIOD
        self.bb_std = BB_STD_DEV

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """Momentum strategy trades during all hours."""
        return True

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate momentum signal based on RSI(5) crossover with volume confirmation."""
        if df is None or len(df) < 100:
            return None

        regime_type = regime.get('regime', 'unknown')
        adx = regime.get('adx', 0)

        # Best in trending markets (ADX >= 30)
        # Can work in choppy with lower confidence
        # Avoid in ranging markets
        if adx < 20 and regime_type == 'ranging':
            logger.debug(f"[{symbol}] Momentum skipped - ranging market (ADX={adx:.1f})")
            return None

        # Calculate indicators
        rsi = self._calculate_rsi(df, self.rsi_period)
        prev_rsi = self.prev_rsi.get(symbol, rsi)  # Previous RSI for crossover
        self.prev_rsi[symbol] = rsi  # Store for next iteration

        # Check for RSI crossover
        bullish_cross = prev_rsi < self.rsi_momentum <= rsi
        bearish_cross = prev_rsi > self.rsi_momentum >= rsi

        if not (bullish_cross or bearish_cross):
            return None

        # Volume confirmation
        if not self._check_volume_confirmation(df):
            logger.debug(f"[{symbol}] Momentum signal skipped - low volume")
            return None

        # Check EMA alignment
        ema_fast = self._calculate_ema(df, self.ema_fast)
        ema_medium = self._calculate_ema(df, self.ema_medium)
        ema_slow = self._calculate_ema(df, self.ema_slow)
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        # Get bid/ask from regime
        current_bid = regime.get('current_bid', price)
        current_ask = regime.get('current_ask', price)
        current_spread = regime.get('current_spread', 0)

        # Confidence based on ADX
        if adx >= 45:
            confidence = 0.8  # Strong trend
        elif adx >= 30:
            confidence = 0.6  # Confirmed trend
        else:
            confidence = 0.4  # Choppy (lower confidence)

        # Bullish momentum: RSI crosses above 50
        if bullish_cross:
            # EMA alignment check
            if not (price > ema_fast and ema_fast > ema_medium):
                logger.debug(f"[{symbol}] Bullish momentum - EMA not aligned")
                return None

            # Entry below bid for BUY LIMIT
            entry = min(price * 0.999, current_bid - (current_spread * 0.1))
            sl = entry - (atr * ATR_MULT_MOMENTUM)
            tp = entry + (atr * ATR_MULT_MOMENTUM * RR_RATIO_MOMENTUM)

            if not self._validate_rr(entry, sl, tp, RR_RATIO_MOMENTUM):
                return None

            # Final check: entry must be below bid
            if entry >= current_bid:
                logger.debug(f"[{symbol}] Momentum BUY entry {entry:.2f} >= bid {current_bid:.2f} - skipping")
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('default_expiry_minutes', 120),
                strategy='momentum_rsi',
                regime=regime_type,
                confidence=confidence,
                reason=f"RSI({self.rsi_period}) cross above 50: {prev_rsi:.1f} -> {rsi:.1f}, ADX={adx:.1f}"
            )

        # Bearish momentum: RSI crosses below 50
        if bearish_cross:
            # EMA alignment check
            if not (price < ema_fast and ema_fast < ema_medium):
                logger.debug(f"[{symbol}] Bearish momentum - EMA not aligned")
                return None

            # Entry above ask for SELL LIMIT
            entry = max(price * 1.001, current_ask + (current_spread * 0.1))
            sl = entry + (atr * ATR_MULT_MOMENTUM)
            tp = entry - (atr * ATR_MULT_MOMENTUM * RR_RATIO_MOMENTUM)

            if not self._validate_rr(entry, sl, tp, RR_RATIO_MOMENTUM):
                return None

            # Final check: entry must be above ask
            if entry <= current_ask:
                logger.debug(f"[{symbol}] Momentum SELL entry {entry:.2f} <= ask {current_ask:.2f} - skipping")
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('default_expiry_minutes', 120),
                strategy='momentum_rsi',
                regime=regime_type,
                confidence=confidence,
                reason=f"RSI({self.rsi_period}) cross below 50: {prev_rsi:.1f} -> {rsi:.1f}, ADX={adx:.1f}"
            )

        return None

    def _calculate_rsi(self, df: pd.DataFrame, period: int = 5) -> float:
        """Calculate RSI for momentum detection."""
        close = df['close'].values
        if len(close) < period + 1:
            return 50.0  # Neutral if insufficient data

        delta = np.diff(close)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)

        # Use exponential moving average (more responsive)
        alpha = 1.0 / period
        avg_gain = self._ema(gains[-period * 3:], period)[-1] if len(gains) >= period else np.mean(gains[-period:])
        avg_loss = self._ema(losses[-period * 3:], period)[-1] if len(losses) >= period else np.mean(losses[-period:])

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def _ema(self, data: np.ndarray, period: int) -> np.ndarray:
        """Calculate EMA array."""
        alpha = 2.0 / (period + 1)
        result = np.zeros_like(data, dtype=float)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
        return result

    def _check_volume_confirmation(self, df: pd.DataFrame) -> bool:
        """Check if current volume is >= 2x average volume."""
        if 'volume' not in df.columns:
            return True  # Skip volume check if not available

        volumes = df['volume'].values
        if len(volumes) < self.volume_period + 1:
            return True

        current_volume = volumes[-1]
        avg_volume = np.mean(volumes[-self.volume_period - 1:-1])

        if avg_volume == 0:
            return True

        return current_volume >= avg_volume * self.volume_threshold

    def detect_bb_squeeze(self, df: pd.DataFrame) -> bool:
        """
        Detect Bollinger Band squeeze (volatility contraction).

        A squeeze often precedes a significant price move.
        Returns True if bands are narrower than usual.
        """
        if len(df) < self.bb_period * 2:
            return False

        close = df['close'].values

        # Calculate Bollinger Bands
        sma = np.convolve(close, np.ones(self.bb_period) / self.bb_period, mode='valid')
        if len(sma) < self.bb_period:
            return False

        # Calculate standard deviation for each window
        std = np.array([
            np.std(close[i:i + self.bb_period])
            for i in range(len(close) - self.bb_period + 1)
        ])

        if len(std) < 2:
            return False

        # Current band width vs average
        current_width = std[-1] * 2 * self.bb_std
        avg_width = np.mean(std[-self.bb_period:]) * 2 * self.bb_std

        # Squeeze detected if current width is less than 75% of average
        return current_width < avg_width * 0.75
