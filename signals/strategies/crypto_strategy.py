"""
Crypto Strategy - 24/7 momentum pullbacks + range trading.

Research-based parameters:
- Momentum: RSI(5) > 50 with 8/21/55 EMA alignment, 2:1 R:R
- Range: Validated with 3+ S/R touches, 1.5x ATR minimum width
- Stop losses: 2x ATR for momentum, 1.5x ATR for range
- Execution: 09:00-13:00 UTC preferred (42% liquidity advantage)
- Range trades: 72-hour max hold to prevent consolidation traps
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import pandas as pd
import numpy as np

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import CRYPTO_PARAMS, LIMIT_ORDER
from config.trading_constants import (
    RSI_PERIOD, RSI_MOMENTUM_LEVEL,
    RANGE_MIN_TOUCHES, RANGE_MIN_WIDTH_ATR_MULT, RANGE_ENTRY_PERCENTILE,
    ATR_MULT_MOMENTUM, ATR_MULT_RANGE, RR_RATIO_MOMENTUM, RR_RATIO_RANGE,
    RANGE_MAX_HOLD_HOURS,
    PREFERRED_HOURS_START_UTC, PREFERRED_HOURS_END_UTC,
    EMA_FAST, EMA_MEDIUM, EMA_SLOW
)

logger = logging.getLogger(__name__)


class CryptoStrategy(BaseStrategy):
    """
    Crypto strategy for BTC, ETH, etc.

    Research-based regime detection:
    - ADX < 20: True ranging (mean reversion)
    - ADX 20-30: Choppy (low confidence)
    - ADX 30-45: Confirmed trend (momentum pullbacks)
    - ADX > 45: Strong trend (aggressive momentum)

    Trending Markets (ADX >= 30):
    - Buy pullbacks to EMA21 in uptrends with RSI(5) > 50
    - Sell pullbacks to EMA21 in downtrends with RSI(5) < 50
    - 2x ATR stop loss, 2:1 R:R minimum

    Ranging Markets (ADX < 20):
    - Requires 3+ S/R touches to validate range
    - Range width must be >= 1.5x ATR
    - Buy at range bottom (lower 15%)
    - Sell at range top (upper 15%)
    - 1.5x ATR stop loss, 1.5:1 R:R minimum
    """

    def __init__(self):
        super().__init__('crypto')
        self.params = CRYPTO_PARAMS
        # RSI settings from research
        self.rsi_period = RSI_PERIOD
        self.rsi_momentum = RSI_MOMENTUM_LEVEL

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """Crypto trades 24/7 but prefers optimal liquidity window."""
        return True

    def _is_optimal_trading_window(self, current_time: datetime) -> bool:
        """
        Check if current time is in optimal trading window.

        Research: 09:00-13:00 UTC provides 42% liquidity advantage
        with tighter spreads and better fill rates.
        """
        hour_utc = current_time.hour
        return PREFERRED_HOURS_START_UTC <= hour_utc < PREFERRED_HOURS_END_UTC

    def _get_timing_confidence_multiplier(self, current_time: datetime) -> float:
        """
        Get confidence multiplier based on execution timing.

        Research: 42% liquidity advantage during 09:00-13:00 UTC.
        - Optimal window: 1.0x (no penalty)
        - Outside window: 0.85x (15% confidence reduction)
        """
        if self._is_optimal_trading_window(current_time):
            return 1.0
        return 0.85  # Reduce confidence outside optimal window

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate crypto signal based on regime."""
        if df is None or len(df) < 100:
            return None

        # === VOLUME CONFIRMATION (Research: 22% accuracy improvement) ===
        if not self._check_volume_confirmation(df, period=10, multiplier=2.0):
            logger.debug(f"[{symbol}] Crypto signal skipped - volume not confirmed (need 2x avg)")
            return None

        # Volatility guard: Skip if 4-hour range exceeds threshold
        recent_high = df['high'].tail(48).max()  # Last 4 hours
        recent_low = df['low'].tail(48).min()
        range_pct = (recent_high - recent_low) / recent_low if recent_low > 0 else 0

        max_range_pct = self.params.get('max_range_pct', 5.0) / 100
        if range_pct > max_range_pct:
            logger.debug(f"[{symbol}] Range too volatile: {range_pct*100:.1f}% > {max_range_pct*100:.0f}%")
            return None

        regime_type = regime.get('regime', 'unknown')
        adx = regime.get('adx', 0)

        # Get timing confidence multiplier (09:00-13:00 UTC = optimal)
        current_time = datetime.utcnow()
        timing_mult = self._get_timing_confidence_multiplier(current_time)

        # Research-based thresholds:
        # ADX >= 30: Confirmed trend - momentum pullbacks
        # ADX < 20: True ranging - mean reversion
        # ADX 20-30: Choppy - trade with caution (lower confidence)

        signal = None

        # Strong/confirmed trends (ADX >= 30): Momentum pullbacks WITH the trend
        if regime_type in ['trending_up', 'trending_down', 'strong_trend_up', 'strong_trend_down'] and adx >= 30:
            signal = self._momentum_pullback(symbol, df, regime)
            if signal:
                # Apply timing adjustment
                signal.confidence = signal.confidence * timing_mult
                if timing_mult < 1.0:
                    signal.reason += " (outside optimal window)"
                return signal
            # Don't fall through to range trading when clearly trending
            return None

        # True ranging market (ADX < 20): Range trading with validation
        if adx < 20 and regime_type == 'ranging':
            signal = self._range_trade(symbol, df, regime)
            if signal:
                signal.confidence = signal.confidence * timing_mult
                if timing_mult < 1.0:
                    signal.reason += " (outside optimal window)"
            return signal

        # Choppy market (ADX 20-30): Can try range trading with lower confidence
        if 20 <= adx < 30 and regime_type in ['choppy', 'ranging']:
            signal = self._range_trade(symbol, df, regime)
            if signal:
                # Reduce confidence for choppy markets + timing adjustment
                signal.confidence = min(signal.confidence, 0.4) * timing_mult
                signal.reason = f"Choppy market: {signal.reason}"
                if timing_mult < 1.0:
                    signal.reason += " (outside optimal window)"
            return signal

        return None

    def _momentum_pullback(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Trade pullbacks to EMA21 in trending markets.

        Research-based entry criteria (8/21/55 EMA structure):
        - RSI(5) > 50 for long (momentum confirmation)
        - RSI(5) < 50 for short (momentum confirmation)
        - Price pulling back to EMA21
        - EMA8 > EMA21 > EMA55 for uptrend (or inverse for downtrend)

        Entry: Limit at EMA21 level
        SL: 2x ATR beyond EMA (research: wider stops for trends)
        TP: 4x ATR (2:1 R:R minimum)
        """
        # 8/21/55 EMA structure per research
        ema8 = self._calculate_ema(df, EMA_FAST)    # 8 EMA
        ema21 = self._calculate_ema(df, EMA_MEDIUM)  # 21 EMA
        ema55 = self._calculate_ema(df, EMA_SLOW)    # 55 EMA
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        # Calculate RSI for momentum confirmation
        rsi = self._calculate_rsi(df, self.rsi_period)

        min_pullback = self.params.get('min_pullback_pct', 0.3) / 100
        max_pullback = self.params.get('max_pullback_pct', 2.5) / 100

        # ATR multipliers from research
        atr_sl = self.params.get('atr_sl_multiplier', ATR_MULT_MOMENTUM)
        atr_tp = self.params.get('atr_tp_multiplier', ATR_MULT_MOMENTUM * 2)
        min_rr = self.params.get('min_rr_momentum', RR_RATIO_MOMENTUM)

        regime_type = regime.get('regime', '')

        # Uptrend: buy pullback to EMA21
        if regime_type in ['trending_up', 'strong_trend_up']:
            # EMA alignment check: 8 > 21 > 55 for bullish structure
            if not (ema8 > ema21 > ema55):
                logger.debug(f"[{symbol}] Uptrend pullback skipped - EMA not aligned (8:{ema8:.2f} > 21:{ema21:.2f} > 55:{ema55:.2f})")
                return None

            distance_to_ema = (price - ema21) / ema21

            # RSI momentum confirmation: must be above 50
            if rsi < self.rsi_momentum:
                logger.debug(f"[{symbol}] Uptrend pullback skipped - RSI {rsi:.1f} < {self.rsi_momentum}")
                return None

            # Price within pullback zone (near EMA)
            if -max_pullback <= distance_to_ema <= -min_pullback:
                entry = ema21 * 1.001  # Just above EMA
                sl = ema21 - (atr * atr_sl)
                tp = price + (atr * atr_tp)

                if not self._validate_rr(entry, sl, tp, min_rr):
                    return None

                return LimitOrderSignal(
                    symbol=symbol,
                    direction='BUY',
                    entry_price=round(entry, 2),
                    stop_loss=round(sl, 2),
                    take_profit=round(tp, 2),
                    lot_size=0,
                    expiry_minutes=LIMIT_ORDER.get('crypto_expiry_minutes', 120),
                    strategy='crypto_momentum_pullback',
                    regime=regime_type,
                    confidence=regime.get('trend_strength', 0.5),
                    reason=f"Uptrend pullback to EMA21 (8/21/55 aligned), RSI={rsi:.0f}, ADX={regime.get('adx', 0):.1f}"
                )

        # Downtrend: sell pullback to EMA21
        if regime_type in ['trending_down', 'strong_trend_down']:
            # EMA alignment check: 8 < 21 < 55 for bearish structure
            if not (ema8 < ema21 < ema55):
                logger.debug(f"[{symbol}] Downtrend pullback skipped - EMA not aligned (8:{ema8:.2f} < 21:{ema21:.2f} < 55:{ema55:.2f})")
                return None

            distance_to_ema = (price - ema21) / ema21

            # RSI momentum confirmation: must be below 50
            if rsi > self.rsi_momentum:
                logger.debug(f"[{symbol}] Downtrend pullback skipped - RSI {rsi:.1f} > {self.rsi_momentum}")
                return None

            # Price within pullback zone (above EMA)
            if min_pullback <= distance_to_ema <= max_pullback:
                entry = ema21 * 0.999  # Just below EMA
                sl = ema21 + (atr * atr_sl)
                tp = price - (atr * atr_tp)

                if not self._validate_rr(entry, sl, tp, min_rr):
                    return None

                return LimitOrderSignal(
                    symbol=symbol,
                    direction='SELL',
                    entry_price=round(entry, 2),
                    stop_loss=round(sl, 2),
                    take_profit=round(tp, 2),
                    lot_size=0,
                    expiry_minutes=LIMIT_ORDER.get('crypto_expiry_minutes', 120),
                    strategy='crypto_momentum_pullback',
                    regime=regime_type,
                    confidence=regime.get('trend_strength', 0.5),
                    reason=f"Downtrend pullback to EMA21 (8/21/55 aligned), RSI={rsi:.0f}, ADX={regime.get('adx', 0):.1f}"
                )

        return None

    def _calculate_rsi(self, df: pd.DataFrame, period: int = 5) -> float:
        """Calculate RSI for momentum confirmation."""
        close = df['close'].values
        if len(close) < period + 1:
            return 50.0  # Neutral if insufficient data

        delta = np.diff(close)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)

        # Wilder's smoothing (same as ATR/ADX)
        avg_gain = np.mean(gains[-period:])
        avg_loss = np.mean(losses[-period:])

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def _range_trade(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Trade range extremes in ranging markets.

        Research-based validation:
        - Require 3+ S/R touches to validate range
        - Range width must be >= 1.5x ATR
        - Entry in lower/upper 15% of range

        SAFETY: Don't trade against strong trends (ADX >= 30)
        CRITICAL: Entry prices must be valid for limit orders:
                  - SELL LIMIT >= current ask
                  - BUY LIMIT <= current bid
        """
        regime_type = regime.get('regime', 'unknown')
        adx = regime.get('adx', 0)

        # Get current bid/ask from regime (passed by strategy_engine)
        current_bid = regime.get('current_bid')
        current_ask = regime.get('current_ask')
        current_spread = regime.get('current_spread', 0)

        lookback = self.params.get('range_lookback_candles', 576)  # 48 hours of M5

        # Always recalculate range fresh from recent data
        recent = df.tail(lookback)
        high = recent['high'].max()
        low = recent['low'].min()
        range_size = high - low
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        # Use current price if bid/ask not available
        if current_bid is None:
            current_bid = price - (current_spread / 2) if current_spread else price
        if current_ask is None:
            current_ask = price + (current_spread / 2) if current_spread else price

        # ===== RESEARCH-BASED RANGE VALIDATION =====

        # 1. Range width must be >= 1.5x ATR
        min_width = atr * RANGE_MIN_WIDTH_ATR_MULT
        if range_size < min_width:
            logger.debug(f"[{symbol}] Range too narrow: {range_size:.2f} < {min_width:.2f} (1.5x ATR)")
            return None

        # 2. Count S/R touches (require 3+ to validate range)
        support_touches = self._count_support_touches(recent, low, atr)
        resistance_touches = self._count_resistance_touches(recent, high, atr)

        # Entry percentile from research
        entry_pct = RANGE_ENTRY_PERCENTILE / 100  # 0.15

        # Range trading parameters
        atr_sl = self.params.get('atr_sl_range', ATR_MULT_RANGE)
        min_rr = self.params.get('min_rr_range', RR_RATIO_RANGE)

        # Buy at range bottom (lower 15%)
        if price < low + (range_size * (entry_pct * 2)):  # In lower 30% to check
            # SAFETY: Don't buy in downtrend with strong ADX
            if regime_type in ['trending_down', 'strong_trend_down'] and adx >= 30:
                logger.debug(f"[{symbol}] Skipping range BUY - trending down (ADX={adx:.1f})")
                return None

            # Validate support level (need 3+ touches)
            if support_touches < RANGE_MIN_TOUCHES:
                logger.debug(f"[{symbol}] Range BUY skipped - only {support_touches} support touches (need {RANGE_MIN_TOUCHES}+)")
                return None

            # Calculate entry: must be BELOW current bid for BUY LIMIT
            entry_target = low + (range_size * entry_pct)
            entry = min(entry_target, current_bid - (current_spread * 0.1))

            sl = low - (atr * atr_sl)
            tp = low + (range_size * 0.5)  # Target middle of range

            if not self._validate_rr(entry, sl, tp, min_rr):
                logger.debug(f"[{symbol}] Range BUY R:R too low")
                return None

            # Final check: entry must be below bid
            if entry >= current_bid:
                logger.debug(f"[{symbol}] Range BUY entry {entry:.2f} >= bid {current_bid:.2f} - skipping")
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('crypto_expiry_minutes', 120),
                strategy='crypto_range',
                regime='ranging',
                confidence=min(0.7, 0.4 + (support_touches * 0.1)),
                reason=f"Range bottom ({support_touches} touches), entry={entry:.2f} < bid={current_bid:.2f}, max_hold={RANGE_MAX_HOLD_HOURS}h"
            )

        # Sell at range top (upper 15%)
        if price > high - (range_size * (entry_pct * 2)):  # In upper 30% to check
            # SAFETY: Don't sell in uptrend with strong ADX
            if regime_type in ['trending_up', 'strong_trend_up'] and adx >= 30:
                logger.debug(f"[{symbol}] Skipping range SELL - trending up (ADX={adx:.1f})")
                return None

            # Validate resistance level (need 3+ touches)
            if resistance_touches < RANGE_MIN_TOUCHES:
                logger.debug(f"[{symbol}] Range SELL skipped - only {resistance_touches} resistance touches (need {RANGE_MIN_TOUCHES}+)")
                return None

            # Calculate entry: must be ABOVE current ask for SELL LIMIT
            entry_target = high - (range_size * entry_pct)
            entry = max(entry_target, current_ask + (current_spread * 0.1))

            sl = high + (atr * atr_sl)
            tp = high - (range_size * 0.5)  # Target middle of range

            if not self._validate_rr(entry, sl, tp, min_rr):
                logger.debug(f"[{symbol}] Range SELL R:R too low")
                return None

            # Final check: entry must be above ask
            if entry <= current_ask:
                logger.debug(f"[{symbol}] Range SELL entry {entry:.2f} <= ask {current_ask:.2f} - skipping")
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('crypto_expiry_minutes', 120),
                strategy='crypto_range',
                regime='ranging',
                confidence=min(0.7, 0.4 + (resistance_touches * 0.1)),
                reason=f"Range top ({resistance_touches} touches), entry={entry:.2f} > ask={current_ask:.2f}, max_hold={RANGE_MAX_HOLD_HOURS}h"
            )

        return None

    def _count_support_touches(self, df: pd.DataFrame, support: float, atr: float) -> int:
        """Count how many times price touched support level (within 0.5 ATR)."""
        tolerance = atr * 0.5
        lows = df['low'].values
        touches = 0
        last_touch_idx = -10  # Avoid counting consecutive candles

        for i, low in enumerate(lows):
            if abs(low - support) <= tolerance and i - last_touch_idx >= 5:
                touches += 1
                last_touch_idx = i

        return touches

    def _count_resistance_touches(self, df: pd.DataFrame, resistance: float, atr: float) -> int:
        """Count how many times price touched resistance level (within 0.5 ATR)."""
        tolerance = atr * 0.5
        highs = df['high'].values
        touches = 0
        last_touch_idx = -10  # Avoid counting consecutive candles

        for i, high in enumerate(highs):
            if abs(high - resistance) <= tolerance and i - last_touch_idx >= 5:
                touches += 1
                last_touch_idx = i

        return touches
