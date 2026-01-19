"""
Commodity Strategy - Gold/Silver trend following with research-based parameters.

Research-based settings:
- Gold: 2x ATR stops, 4-6x ATR targets
- Silver: 3x ATR stops, 6-9x ATR targets, 50% position size
- Session: 13:00-17:00 UTC primary (London-NY overlap)
- ADX ceiling: Block trades when ADX > 60 (late entry filter)
- RSI(14) with 35/65 thresholds (tighter than standard 30/70)

P2 Enhancements:
- Multi-Timeframe Alignment: Daily 200 EMA, H4 50 EMA, H1 21 EMA must align
- Volume Confirmation: Require 2x average volume (10-period)
"""

import logging
from datetime import datetime, timezone
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import COMMODITY_PARAMS, METAL_PARAMS, LIMIT_ORDER

logger = logging.getLogger(__name__)


class CommodityStrategy(BaseStrategy):
    """
    Commodity strategy for gold (XAUUSD) and silver (XAGUSD).

    Research-based regime detection:
    - ADX < 20: Ranging (mean reversion possible, but risky for metals)
    - ADX 20-60: Trending (optimal for trend following)
    - ADX > 60: FILTER OUT - trend exhaustion, late entry risk

    Gold vs Silver differentiation:
    - Gold: 2x ATR stops, 4-6x ATR targets, standard position size
    - Silver: 3x ATR stops, 6-9x ATR targets, 50% position size

    Session filtering:
    - PRIMARY: 13:00-17:00 UTC (London-NY overlap - highest liquidity)
    - SECONDARY: 07:00-10:00 UTC (London open)
    - BLACKOUT: 21:00-23:00 UTC (dead zone - avoid)
    """

    def __init__(self):
        super().__init__('commodity')
        self.params = COMMODITY_PARAMS
        self.metal_params = METAL_PARAMS

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Check if within optimal trading sessions for metals.

        Research shows:
        - Primary: 13:00-17:00 UTC (London-NY overlap)
        - Secondary: 07:00-10:00 UTC (London open)
        - Blackout: 21:00-23:00 UTC (dead zone)
        """
        from core.market_hours import is_market_open
        if not is_market_open(symbol, current_time):
            return False

        # Convert to UTC for session checking
        if current_time.tzinfo is None:
            # Assume local time, convert to UTC
            utc_time = current_time
        else:
            utc_time = current_time.astimezone(timezone.utc)

        hour = utc_time.hour

        # BLACKOUT: 21:00-23:00 UTC (dead zone)
        blackout_start = self.params.get('session_blackout_start_utc', 21)
        blackout_end = self.params.get('session_blackout_end_utc', 23)
        if blackout_start <= hour < blackout_end:
            logger.debug(f"[{symbol}] Metal blackout period ({blackout_start}:00-{blackout_end}:00 UTC)")
            return False

        # PRIMARY: 13:00-17:00 UTC (London-NY overlap)
        primary_start = self.params.get('session_primary_start_utc', 13)
        primary_end = self.params.get('session_primary_end_utc', 17)
        if primary_start <= hour < primary_end:
            return True

        # SECONDARY: 07:00-10:00 UTC (London open)
        secondary_start = self.params.get('session_secondary_start_utc', 7)
        secondary_end = self.params.get('session_secondary_end_utc', 10)
        if secondary_start <= hour < secondary_end:
            return True

        # Outside optimal sessions
        logger.debug(f"[{symbol}] Outside metal trading sessions (hour={hour} UTC)")
        return False

    def _check_mtf_alignment(
        self,
        symbol: str,
        direction: str,
        regime: Dict
    ) -> bool:
        """
        Check Multi-Timeframe EMA Alignment for metals.

        Research: Only take trades when all timeframes align:
        - Daily 200 EMA trend aligned
        - H4 50 EMA trend aligned
        - H1 21 EMA trend aligned

        The MTF data is expected in regime dict:
        - mtf_d1_ema200_trend: 'up', 'down', or 'flat'
        - mtf_h4_ema50_trend: 'up', 'down', or 'flat'
        - mtf_h1_ema21_trend: 'up', 'down', or 'flat'

        Args:
            symbol: Trading symbol
            direction: 'BUY' or 'SELL'
            regime: Regime dict containing MTF data

        Returns:
            True if all timeframes align with direction
        """
        d1_trend = regime.get('mtf_d1_ema200_trend', 'unknown')
        h4_trend = regime.get('mtf_h4_ema50_trend', 'unknown')
        h1_trend = regime.get('mtf_h1_ema21_trend', 'unknown')

        # If MTF data not available, check if we have prices to calculate
        d1_ema200 = regime.get('mtf_d1_ema200')
        h4_ema50 = regime.get('mtf_h4_ema50')
        h1_ema21 = regime.get('mtf_h1_ema21')
        current_price = regime.get('current_price', 0)

        # If we have the EMA values, determine trend from price position
        if d1_ema200 and current_price:
            d1_trend = 'up' if current_price > d1_ema200 else 'down'
        if h4_ema50 and current_price:
            h4_trend = 'up' if current_price > h4_ema50 else 'down'
        if h1_ema21 and current_price:
            h1_trend = 'up' if current_price > h1_ema21 else 'down'

        # If no MTF data available at all, allow trade (can't verify)
        if d1_trend == 'unknown' and h4_trend == 'unknown' and h1_trend == 'unknown':
            logger.debug(f"[{symbol}] MTF data not available - allowing trade")
            return True

        # Check alignment
        if direction == 'BUY':
            # All must be 'up' for long
            aligned = (d1_trend in ['up', 'unknown']) and \
                      (h4_trend in ['up', 'unknown']) and \
                      (h1_trend in ['up', 'unknown'])
            if not aligned:
                logger.debug(
                    f"[{symbol}] MTF not aligned for BUY: "
                    f"D1={d1_trend}, H4={h4_trend}, H1={h1_trend}"
                )
                return False
        else:  # SELL
            # All must be 'down' for short
            aligned = (d1_trend in ['down', 'unknown']) and \
                      (h4_trend in ['down', 'unknown']) and \
                      (h1_trend in ['down', 'unknown'])
            if not aligned:
                logger.debug(
                    f"[{symbol}] MTF not aligned for SELL: "
                    f"D1={d1_trend}, H4={h4_trend}, H1={h1_trend}"
                )
                return False

        logger.debug(f"[{symbol}] MTF aligned for {direction}: D1={d1_trend}, H4={h4_trend}, H1={h1_trend}")
        return True

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate metal signal based on regime and asset type."""
        if df is None or len(df) < 100:
            return None

        symbol_upper = symbol.upper()
        regime_type = regime.get('regime', 'unknown')
        adx = regime.get('adx', 0)

        # === ADX CEILING FILTER ===
        # Research: "Filter OUT trades when ADX > 60" (late entry risk)
        adx_ceiling = self.metal_params.get('adx_ceiling', 60)
        if adx > adx_ceiling:
            logger.info(f"[{symbol}] ADX ceiling exceeded: {adx:.1f} > {adx_ceiling} - blocking trade")
            return None

        # === VOLUME CONFIRMATION ===
        # Research: 22% accuracy improvement with volume confirmation
        if not self._check_volume_confirmation(df, period=10, multiplier=2.0):
            logger.debug(f"[{symbol}] Metal skipped - volume not confirmed")
            return None

        # Only trade trending markets for metals (ADX >= 25)
        if regime_type not in ['trending_up', 'trending_down', 'strong_trend_up', 'strong_trend_down']:
            logger.debug(f"[{symbol}] Metal skipped - not trending ({regime_type})")
            return None

        # Require decent trend strength (ADX >= 25)
        if adx < 25:
            logger.debug(f"[{symbol}] Metal skipped - ADX {adx:.1f} < 25")
            return None

        # Store current price in regime for MTF check
        regime['current_price'] = df['close'].iloc[-1]

        # Route to appropriate strategy
        if 'XAG' in symbol_upper:
            return self._silver_trend(symbol, df, regime)
        elif 'XAU' in symbol_upper:
            return self._gold_trend(symbol, df, regime)
        else:
            # Oil or other commodities - use generic approach
            return self._oil_trend(symbol, df, regime)

    def _calculate_rsi(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate RSI for given period."""
        close = df['close'].values
        if len(close) < period + 1:
            return 50.0

        delta = np.diff(close)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)

        avg_gain = np.mean(gains[:period])
        avg_loss = np.mean(losses[:period])
        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def _gold_trend(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Gold (XAUUSD) trend following.

        Research parameters:
        - 2x ATR stop loss
        - 4-6x ATR take profit (1:2-3 R:R)
        - RSI(14) with 35/65 thresholds
        - EMA 9/21 for entry signals

        P2 Enhancement:
        - Multi-Timeframe Alignment: D1 200 EMA, H4 50 EMA, H1 21 EMA must align
        """
        ema9 = self._calculate_ema(df, self.metal_params.get('fast_ema', 9))
        ema21 = self._calculate_ema(df, self.metal_params.get('slow_ema', 21))
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        rsi = self._calculate_rsi(df, self.metal_params.get('rsi_period', 14))

        # ATR multipliers for gold
        atr_sl = self.metal_params.get('gold_atr_sl_multiplier', 2.0)
        atr_tp = self.metal_params.get('gold_atr_tp_multiplier', 4.0)
        min_rr = self.metal_params.get('min_rr', 2.0)

        # RSI thresholds (tighter than standard)
        rsi_oversold = self.metal_params.get('rsi_oversold', 35)
        rsi_overbought = self.metal_params.get('rsi_overbought', 65)

        pullback_threshold = self.params.get('metal_pullback_pct', 0.5) / 100

        regime_type = regime.get('regime', '')

        # === UPTREND: Buy pullback to EMA21 ===
        if regime_type in ['trending_up', 'strong_trend_up']:
            # EMAs must be aligned (9 > 21)
            if ema9 <= ema21:
                return None

            distance_to_ema = (price - ema21) / ema21

            # Price within pullback zone AND RSI not overbought
            if -pullback_threshold <= distance_to_ema <= pullback_threshold:
                if rsi > rsi_overbought:
                    logger.debug(f"[{symbol}] Gold uptrend skipped - RSI {rsi:.1f} > {rsi_overbought}")
                    return None

                # === MTF ALIGNMENT CHECK ===
                if not self._check_mtf_alignment(symbol, 'BUY', regime):
                    return None

                entry = ema21 * 1.0005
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
                    expiry_minutes=LIMIT_ORDER.get('metal_expiry_minutes', 60),
                    strategy='gold_trend',
                    regime=regime_type,
                    confidence=regime.get('trend_strength', 0.5),
                    reason=f"Gold uptrend pullback, RSI={rsi:.0f}, ADX={regime.get('adx', 0):.1f}, MTF aligned"
                )

        # === DOWNTREND: Sell pullback to EMA21 ===
        if regime_type in ['trending_down', 'strong_trend_down']:
            if ema9 >= ema21:
                return None

            distance_to_ema = (price - ema21) / ema21

            if -pullback_threshold <= distance_to_ema <= pullback_threshold:
                if rsi < rsi_oversold:
                    logger.debug(f"[{symbol}] Gold downtrend skipped - RSI {rsi:.1f} < {rsi_oversold}")
                    return None

                # === MTF ALIGNMENT CHECK ===
                if not self._check_mtf_alignment(symbol, 'SELL', regime):
                    return None

                entry = ema21 * 0.9995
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
                    expiry_minutes=LIMIT_ORDER.get('metal_expiry_minutes', 60),
                    strategy='gold_trend',
                    regime=regime_type,
                    confidence=regime.get('trend_strength', 0.5),
                    reason=f"Gold downtrend pullback, RSI={rsi:.0f}, ADX={regime.get('adx', 0):.1f}, MTF aligned"
                )

        return None

    def _silver_trend(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Silver (XAGUSD) trend following.

        Research: Silver is MUCH more volatile than gold.
        - 3x ATR stop loss (vs 2x for gold)
        - 6-9x ATR take profit
        - 50% position size (handled in strategy_engine)

        P2 Enhancement:
        - Multi-Timeframe Alignment: D1 200 EMA, H4 50 EMA, H1 21 EMA must align
        """
        ema9 = self._calculate_ema(df, self.metal_params.get('fast_ema', 9))
        ema21 = self._calculate_ema(df, self.metal_params.get('slow_ema', 21))
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        rsi = self._calculate_rsi(df, self.metal_params.get('rsi_period', 14))

        # ATR multipliers for silver - WIDER than gold
        atr_sl = self.metal_params.get('silver_atr_sl_multiplier', 3.0)
        atr_tp = self.metal_params.get('silver_atr_tp_multiplier', 6.0)
        min_rr = self.metal_params.get('min_rr', 2.0)

        rsi_oversold = self.metal_params.get('rsi_oversold', 35)
        rsi_overbought = self.metal_params.get('rsi_overbought', 65)

        pullback_threshold = self.params.get('metal_pullback_pct', 0.5) / 100

        regime_type = regime.get('regime', '')

        # === UPTREND: Buy pullback ===
        if regime_type in ['trending_up', 'strong_trend_up']:
            if ema9 <= ema21:
                return None

            distance_to_ema = (price - ema21) / ema21

            if -pullback_threshold <= distance_to_ema <= pullback_threshold:
                if rsi > rsi_overbought:
                    return None

                # === MTF ALIGNMENT CHECK ===
                if not self._check_mtf_alignment(symbol, 'BUY', regime):
                    return None

                entry = ema21 * 1.001  # Slightly wider buffer for silver
                sl = ema21 - (atr * atr_sl)
                tp = price + (atr * atr_tp)

                if not self._validate_rr(entry, sl, tp, min_rr):
                    return None

                return LimitOrderSignal(
                    symbol=symbol,
                    direction='BUY',
                    entry_price=round(entry, 3),  # 3 decimals for silver
                    stop_loss=round(sl, 3),
                    take_profit=round(tp, 3),
                    lot_size=0,
                    expiry_minutes=LIMIT_ORDER.get('metal_expiry_minutes', 60),
                    strategy='silver_trend',
                    regime=regime_type,
                    confidence=regime.get('trend_strength', 0.5) * 0.9,  # Slightly lower for volatile silver
                    reason=f"Silver uptrend pullback, RSI={rsi:.0f}, ADX={regime.get('adx', 0):.1f}, MTF aligned"
                )

        # === DOWNTREND: Sell pullback ===
        if regime_type in ['trending_down', 'strong_trend_down']:
            if ema9 >= ema21:
                return None

            distance_to_ema = (price - ema21) / ema21

            if -pullback_threshold <= distance_to_ema <= pullback_threshold:
                if rsi < rsi_oversold:
                    return None

                # === MTF ALIGNMENT CHECK ===
                if not self._check_mtf_alignment(symbol, 'SELL', regime):
                    return None

                entry = ema21 * 0.999
                sl = ema21 + (atr * atr_sl)
                tp = price - (atr * atr_tp)

                if not self._validate_rr(entry, sl, tp, min_rr):
                    return None

                return LimitOrderSignal(
                    symbol=symbol,
                    direction='SELL',
                    entry_price=round(entry, 3),
                    stop_loss=round(sl, 3),
                    take_profit=round(tp, 3),
                    lot_size=0,
                    expiry_minutes=LIMIT_ORDER.get('metal_expiry_minutes', 60),
                    strategy='silver_trend',
                    regime=regime_type,
                    confidence=regime.get('trend_strength', 0.5) * 0.9,
                    reason=f"Silver downtrend pullback, RSI={rsi:.0f}, ADX={regime.get('adx', 0):.1f}, MTF aligned"
                )

        return None

    def _oil_trend(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Oil (WTI, BRENT) trend following - generic EMA approach.
        """
        ema20 = self._calculate_ema(df, 20)
        ema50 = self._calculate_ema(df, 50)
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        pullback_threshold = self.params.get('pullback_threshold_pct', 0.8) / 100

        regime_type = regime.get('regime', '')

        # Uptrend: EMA20 > EMA50, buy pullback
        if regime_type in ['trending_up', 'strong_trend_up']:
            if ema20 <= ema50:
                return None

            distance_to_ema = (price - ema20) / ema20
            if not (-pullback_threshold <= distance_to_ema <= pullback_threshold):
                return None

            entry = ema20 * 1.001
            sl = ema50 - (atr * 0.5)
            tp = price + (atr * self.params.get('atr_tp_multiplier', 4.0))

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 2.0)):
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
                regime=regime_type,
                confidence=regime.get('trend_strength', 0.5),
                reason=f"Oil uptrend, pullback to EMA20"
            )

        # Downtrend: EMA20 < EMA50, sell pullback
        if regime_type in ['trending_down', 'strong_trend_down']:
            if ema20 >= ema50:
                return None

            distance_to_ema = (price - ema20) / ema20
            if not (-pullback_threshold <= distance_to_ema <= pullback_threshold):
                return None

            entry = ema20 * 0.999
            sl = ema50 + (atr * 0.5)
            tp = price - (atr * self.params.get('atr_tp_multiplier', 4.0))

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 2.0)):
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
                regime=regime_type,
                confidence=regime.get('trend_strength', 0.5),
                reason=f"Oil downtrend, pullback to EMA20"
            )

        return None
