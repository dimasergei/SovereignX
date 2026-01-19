"""
Index Strategy - RSI(2) Mean Reversion for US500/US30 + Trend Following for NAS100.

Research-based parameters (Connors/Quantified Strategies):
- US500/US30: RSI(2) mean reversion with 200 SMA filter, 75-91% win rate
- NAS100: Trend following with RSI(14), 1.5x ATR stops

Critical session rules:
- Active: 9:30-11:30 AM EST + 2:00-4:00 PM EST
- AVOID: 11:30 AM - 1:00 PM EST (midday lull)

P2 Enhancements:
- IBS Filter: Buy when IBS < 0.2 (closed near low), Sell when IBS > 0.8
- VIX-Based Adjustment: When VIX > 25, widen stops 50%, reduce size 50%
- Volume Confirmation: Require 2x average volume (10-period)
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import INDEX_PARAMS, LIMIT_ORDER

logger = logging.getLogger(__name__)


class IndexStrategy(BaseStrategy):
    """
    Index strategy differentiated by symbol type.

    US500/US30 - Mean Reversion (Research: 75-91% win rate):
    - RSI(2) < 10 AND price > 200 SMA = BUY
    - RSI(2) > 65 OR 5 bars = EXIT
    - No stop loss (mean reversion needs time to work)

    NAS100 - Trend Following:
    - Higher volatility requires different approach
    - RSI(14) momentum with 1.5x ATR stops
    - 75-80% position size due to volatility
    """

    def __init__(self):
        super().__init__('index')
        self.params = INDEX_PARAMS
        # Track positions for time-based exit (5 bars max)
        self._position_bars: Dict[str, int] = {}

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Index trading hours with midday lull avoidance.

        Active windows (EST):
        - 9:30 AM - 11:30 AM (opening momentum)
        - 2:00 PM - 4:00 PM (power hour)

        AVOID: 11:30 AM - 1:00 PM (midday lull - research shows losses)
        """
        from core.market_hours import is_market_open
        if not is_market_open(symbol, current_time):
            return False

        hour = current_time.hour + current_time.minute / 60

        # CRITICAL: Block midday lull (11:30 AM - 1:00 PM EST)
        # Research: "62% of daily highs/lows occur in first or last hour"
        # Midday is where gains get eroded
        if 11.5 <= hour < 13.0:
            logger.debug(f"[{symbol}] Midday lull (11:30-13:00 EST) - no trading")
            return False

        # Active windows: 9:30-11:30 AM or 2:00-4:00 PM
        morning_window = 9.5 <= hour < 11.5
        afternoon_window = 14.0 <= hour <= 16.0

        return morning_window or afternoon_window

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate index signal based on symbol type."""
        if df is None or len(df) < 200:
            return None

        symbol_upper = symbol.upper()

        # Route to appropriate strategy based on index type
        if 'NAS100' in symbol_upper or 'US100' in symbol_upper:
            return self._nas100_trend_following(symbol, df, regime)
        elif 'US500' in symbol_upper or 'SPX' in symbol_upper or 'US30' in symbol_upper or 'DJ30' in symbol_upper:
            return self._mean_reversion_rsi2(symbol, df, regime)
        else:
            # Default to mean reversion for unknown indices
            return self._mean_reversion_rsi2(symbol, df, regime)

    def _calculate_rsi(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate RSI for given period."""
        close = df['close'].values
        if len(close) < period + 1:
            return 50.0

        delta = np.diff(close)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)

        # Use simple average for RSI(2) as per Connors research
        if period <= 3:
            avg_gain = np.mean(gains[-period:])
            avg_loss = np.mean(losses[-period:])
        else:
            # Wilder's smoothing for longer periods
            avg_gain = np.mean(gains[:period])
            avg_loss = np.mean(losses[:period])
            for i in range(period, len(gains)):
                avg_gain = (avg_gain * (period - 1) + gains[i]) / period
                avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def _calculate_sma(self, df: pd.DataFrame, period: int) -> float:
        """Calculate Simple Moving Average."""
        if len(df) < period:
            return df['close'].iloc[-1]
        return df['close'].tail(period).mean()

    def _mean_reversion_rsi2(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        RSI(2) Mean Reversion for US500/US30.

        Research (Connors/Quantified Strategies):
        - 77,000+ trades backtested 1995-2007
        - 75-91% win rate documented
        - RSI(2) < 10 with price > 200 SMA = highest probability

        Entry: RSI(2) < 10 AND price > 200 SMA AND IBS < 0.2
        Exit: RSI(2) > 65 OR close above 5-day SMA OR 5 bars max
        Stop: None (research shows stops hurt mean reversion) OR 3x ATR for safety

        P2 Enhancements:
        - IBS Filter: Buy when IBS < 0.2, Sell when IBS > 0.8
        - VIX Adjustment: When VIX > 25, widen stops 50%, reduce confidence
        - Volume Confirmation: Require 2x average volume

        CRITICAL: Only trade LONG above 200 SMA (trend filter)
        """
        price = df['close'].iloc[-1]
        rsi2 = self._calculate_rsi(df, period=2)
        sma200 = self._calculate_sma(df, 200)
        sma5 = self._calculate_sma(df, 5)
        atr = self._calculate_atr(df)

        # Calculate IBS for additional filter
        ibs = self._calculate_ibs(df)

        # Previous RSI for crossover detection
        rsi2_prev = self._calculate_rsi(df.iloc[:-1], period=2) if len(df) > 3 else 50

        # === VIX-BASED ADJUSTMENT ===
        # When VIX > 25: widen stops by 50%, reduce position size by 50%
        vix = regime.get('vix', 0)
        high_vix = vix > 25
        stop_multiplier = 1.5 if high_vix else 1.0
        vix_confidence_adj = 0.5 if high_vix else 1.0

        if high_vix:
            logger.info(f"[{symbol}] VIX elevated ({vix:.1f} > 25): widening stops 50%")

        # === VOLUME CONFIRMATION ===
        # Research: 22% accuracy improvement with volume confirmation
        if not self._check_volume_confirmation(df, period=10, multiplier=2.0):
            logger.debug(f"[{symbol}] RSI(2) skipped - volume not confirmed")
            return None

        # === TREND FILTER: Only trade LONG when price > 200 SMA ===
        # Research: "adds value - total return is lower because of fewer trades,
        # but you get much lower drawdown"
        if price <= sma200:
            logger.debug(f"[{symbol}] RSI(2) skipped - price {price:.2f} below 200 SMA {sma200:.2f}")
            return None

        # === ENTRY: RSI(2) < 10 AND IBS < 0.2 ===
        # Research: "Lower readings = higher subsequent returns"
        # IBS < 0.2 means bar closed near its low (oversold confirmation)
        if rsi2 < 10 and rsi2_prev >= 10:
            # IBS filter for long: must have closed near the low
            if ibs >= 0.2:
                logger.debug(f"[{symbol}] RSI(2) long skipped - IBS {ibs:.2f} >= 0.2 (not near low)")
                return None

            # Entry at current price (market is already oversold)
            entry = price * 0.999  # Slight buffer below for limit order

            # NO STOP LOSS per research: "stop-losses when added to short-term
            # trading strategies generally reduce their performance"
            # But for safety, use wide 3x ATR stop (widened by VIX if elevated)
            sl = price - (atr * 3.0 * stop_multiplier)

            # Target: RSI(2) > 65 typically means price recovered to 5-day SMA area
            # Use 5-day SMA as target
            tp = sma5 if sma5 > price else price + (atr * 2.0)

            # Confidence based on how oversold (lower RSI = higher confidence)
            # Reduced if VIX is elevated
            confidence = min(0.9, 0.6 + (10 - rsi2) * 0.03) * vix_confidence_adj

            reason = f"RSI(2)={rsi2:.1f} < 10, IBS={ibs:.2f}, price > 200 SMA"
            if high_vix:
                reason += f", VIX={vix:.1f} (stops widened)"

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                strategy='index_rsi2_mean_reversion',
                regime='oversold',
                confidence=confidence,
                reason=reason
            )

        # === SHORT SIGNAL: RSI(2) > 90 and price < 200 SMA AND IBS > 0.8 ===
        # Research supports shorting when RSI(2) > 90-95 below 200 SMA
        # IBS > 0.8 means bar closed near its high (overbought confirmation)
        if price < sma200 and rsi2 > 90 and rsi2_prev <= 90:
            # IBS filter for short: must have closed near the high
            if ibs <= 0.8:
                logger.debug(f"[{symbol}] RSI(2) short skipped - IBS {ibs:.2f} <= 0.8 (not near high)")
                return None

            entry = price * 1.001
            sl = price + (atr * 3.0 * stop_multiplier)
            tp = sma5 if sma5 < price else price - (atr * 2.0)

            confidence = min(0.8, 0.5 + (rsi2 - 90) * 0.03) * vix_confidence_adj

            reason = f"RSI(2)={rsi2:.1f} > 90, IBS={ibs:.2f}, price < 200 SMA"
            if high_vix:
                reason += f", VIX={vix:.1f} (stops widened)"

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                strategy='index_rsi2_mean_reversion',
                regime='overbought',
                confidence=confidence,
                reason=reason
            )

        return None

    def _nas100_trend_following(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Trend Following for NAS100.

        NAS100 has 2.8% higher annualized volatility than S&P 500.
        Mean reversion less effective - use trend following instead.

        Research parameters:
        - RSI(14) for momentum confirmation
        - 1.5x ATR stops (tighter for volatile NAS)
        - 75-80% position size (handled in strategy_engine)
        - 50 EMA for trend confirmation (faster than 200)

        P2 Enhancements:
        - VIX Adjustment: When VIX > 25, widen stops 50%
        - Volume Confirmation: Require 2x average volume
        """
        price = df['close'].iloc[-1]
        rsi14 = self._calculate_rsi(df, period=14)
        ema50 = self._calculate_ema(df, 50)
        ema20 = self._calculate_ema(df, 20)
        atr = self._calculate_atr(df)

        regime_type = regime.get('regime', 'unknown')
        adx = regime.get('adx', 0)

        # === VIX-BASED ADJUSTMENT ===
        vix = regime.get('vix', 0)
        high_vix = vix > 25
        stop_multiplier = 1.5 if high_vix else 1.0
        vix_confidence_adj = 0.5 if high_vix else 1.0

        if high_vix:
            logger.info(f"[{symbol}] VIX elevated ({vix:.1f} > 25): widening stops 50%")

        # === VOLUME CONFIRMATION ===
        if not self._check_volume_confirmation(df, period=10, multiplier=2.0):
            logger.debug(f"[{symbol}] NAS100 skipped - volume not confirmed")
            return None

        # Only trade in trending conditions (ADX > 25)
        if adx < 25:
            logger.debug(f"[{symbol}] NAS100 skipped - ADX {adx:.1f} < 25 (not trending)")
            return None

        # === UPTREND: Buy pullback ===
        if regime_type in ['trending_up', 'strong_trend_up']:
            # Price above 50 EMA, pulling back near 20 EMA
            if price > ema50 and ema20 > ema50:
                distance_to_ema20 = abs(price - ema20) / ema20

                # Within 0.5% of EMA20 = pullback zone
                if distance_to_ema20 <= 0.005:
                    # RSI confirmation: should be recovering (40-60 zone)
                    if 40 <= rsi14 <= 65:
                        entry = ema20 * 1.001
                        sl = ema20 - (atr * 1.5 * stop_multiplier)  # Research: 1.5x ATR, VIX-adjusted
                        tp = price + (atr * 3.0)  # 2:1 R:R

                        if not self._validate_rr(entry, sl, tp, 1.5):
                            return None

                        confidence = regime.get('trend_strength', 0.5) * vix_confidence_adj
                        reason = f"NAS100 uptrend pullback, RSI(14)={rsi14:.1f}, ADX={adx:.1f}"
                        if high_vix:
                            reason += f", VIX={vix:.1f}"

                        return LimitOrderSignal(
                            symbol=symbol,
                            direction='BUY',
                            entry_price=round(entry, 2),
                            stop_loss=round(sl, 2),
                            take_profit=round(tp, 2),
                            lot_size=0,
                            expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                            strategy='nas100_trend',
                            regime=regime_type,
                            confidence=confidence,
                            reason=reason
                        )

        # === DOWNTREND: Sell pullback ===
        if regime_type in ['trending_down', 'strong_trend_down']:
            if price < ema50 and ema20 < ema50:
                distance_to_ema20 = abs(price - ema20) / ema20

                if distance_to_ema20 <= 0.005:
                    if 35 <= rsi14 <= 60:
                        entry = ema20 * 0.999
                        sl = ema20 + (atr * 1.5 * stop_multiplier)
                        tp = price - (atr * 3.0)

                        if not self._validate_rr(entry, sl, tp, 1.5):
                            return None

                        confidence = regime.get('trend_strength', 0.5) * vix_confidence_adj
                        reason = f"NAS100 downtrend pullback, RSI(14)={rsi14:.1f}, ADX={adx:.1f}"
                        if high_vix:
                            reason += f", VIX={vix:.1f}"

                        return LimitOrderSignal(
                            symbol=symbol,
                            direction='SELL',
                            entry_price=round(entry, 2),
                            stop_loss=round(sl, 2),
                            take_profit=round(tp, 2),
                            lot_size=0,
                            expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                            strategy='nas100_trend',
                            regime=regime_type,
                            confidence=confidence,
                            reason=reason
                        )

        return None
