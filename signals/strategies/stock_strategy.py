"""
Stock Strategy - Research-based stock-specific strategies.

Stock categories with distinct strategies:
- High-vol tech (NVDA, PLTR, NFLX, META): MOMENTUM, RSI(9), 80/20, 3x ATR stops, 10-15% trailing
- Stable tech (AAPL, MSFT, ORCL): MEAN REVERSION, RSI(14), 70/30, 2.25x ATR stops, 5-8% trailing
- Industrial (BA): TREND FOLLOWING, RSI(14), 65/35, 2.75x ATR stops, news filter
- Defensive (KO): MEAN REVERSION, RSI(21), 65/35, 1.5x ATR stops, 1.5x position multiplier

Research-based filters:
- Trading windows: 9:30-11:30 AM + 2:00-4:00 PM EST (avoid midday lull)
- ADX ceiling: 50 (avoid exhausted trends)
- VIX filter: 50% size when VIX > 25, stop trading when VIX > 30
- Earnings blackout: 14 days before to 2 days after
"""

import logging
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import STOCK_PARAMS, LIMIT_ORDER

logger = logging.getLogger(__name__)


# =============================================================================
# STOCK CATEGORY DEFINITIONS
# =============================================================================

# High-volatility tech - MOMENTUM strategy
HIGH_VOL_TECH = {'NVDA', 'PLTR', 'NFLX', 'META'}
HIGH_VOL_TECH_PARAMS = {
    'strategy': 'momentum',
    'rsi_period': 9,
    'rsi_overbought': 80,
    'rsi_oversold': 20,
    'atr_multiplier': 3.0,
    'trailing_pct': 0.125,  # 12.5% (middle of 10-15%)
    'min_rr': 2.0,
}

# Stable tech - MEAN REVERSION strategy
STABLE_TECH = {'AAPL', 'MSFT', 'ORCL'}
STABLE_TECH_PARAMS = {
    'strategy': 'mean_reversion',
    'rsi_period': 14,
    'rsi_overbought': 70,
    'rsi_oversold': 30,
    'atr_multiplier': 2.25,
    'trailing_pct': 0.065,  # 6.5% (middle of 5-8%)
    'min_rr': 1.5,
}

# Industrial - TREND FOLLOWING strategy
INDUSTRIAL = {'BA'}
INDUSTRIAL_PARAMS = {
    'strategy': 'trend_following',
    'rsi_period': 14,
    'rsi_overbought': 65,
    'rsi_oversold': 35,
    'atr_multiplier': 2.75,
    'trailing_pct': 0.08,  # 8%
    'min_rr': 2.0,
    'requires_news_filter': True,
}

# Defensive - MEAN REVERSION strategy with larger size
DEFENSIVE = {'KO'}
DEFENSIVE_PARAMS = {
    'strategy': 'mean_reversion',
    'rsi_period': 21,
    'rsi_overbought': 65,
    'rsi_oversold': 35,
    'atr_multiplier': 1.5,
    'trailing_pct': 0.05,  # 5%
    'min_rr': 1.5,
    'position_multiplier': 1.5,  # 1.5x normal size
}

# ADX ceiling for stocks
ADX_CEILING = 50

# VIX thresholds
VIX_REDUCE_SIZE_THRESHOLD = 25
VIX_STOP_TRADING_THRESHOLD = 30
VIX_SIZE_REDUCTION = 0.5  # 50% size reduction


class StockStrategy(BaseStrategy):
    """
    Stock strategy with category-specific parameters.

    Categories:
    - High-vol tech (NVDA, PLTR, NFLX, META): Momentum trading
    - Stable tech (AAPL, MSFT, ORCL): Mean reversion
    - Industrial (BA): Trend following with news awareness
    - Defensive (KO): Mean reversion with larger positions

    Research-based filters:
    - Trading windows: 9:30-11:30 AM + 2:00-4:00 PM EST
    - Midday lull avoided: 11:30 AM - 1:00 PM EST
    - ADX ceiling at 50
    - VIX filter for risk management
    - Earnings blackout periods
    """

    def __init__(self):
        super().__init__('stock')
        self.params = STOCK_PARAMS

    def _get_stock_category(self, symbol: str) -> Tuple[str, Dict]:
        """
        Get the category and parameters for a stock symbol.

        Returns:
            Tuple of (category_name, params_dict)
        """
        # Extract base symbol (remove suffix like .US, .x, etc.)
        base_symbol = symbol.upper().split('.')[0]

        if base_symbol in HIGH_VOL_TECH:
            return 'high_vol_tech', HIGH_VOL_TECH_PARAMS
        elif base_symbol in STABLE_TECH:
            return 'stable_tech', STABLE_TECH_PARAMS
        elif base_symbol in INDUSTRIAL:
            return 'industrial', INDUSTRIAL_PARAMS
        elif base_symbol in DEFENSIVE:
            return 'defensive', DEFENSIVE_PARAMS
        else:
            # Default to stable tech parameters for unknown stocks
            logger.warning(f"[{symbol}] Unknown stock category, using stable tech defaults")
            return 'unknown', STABLE_TECH_PARAMS

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Check if within valid trading windows.

        Research-based windows (EST):
        - Morning: 9:30 AM - 11:30 AM (opening momentum)
        - Afternoon: 2:00 PM - 4:00 PM (power hour)

        AVOID: 11:30 AM - 1:00 PM EST (midday lull)
        """
        hour = current_time.hour + current_time.minute / 60

        # Skip weekends
        if current_time.weekday() >= 5:
            return False

        # CRITICAL: Block midday lull (11:30 AM - 1:00 PM EST)
        # Research: "62% of daily highs/lows occur in first or last hour"
        if 11.5 <= hour < 13.0:
            logger.debug(f"[{symbol}] Midday lull (11:30-13:00 EST) - no trading")
            return False

        # Active windows: 9:30-11:30 AM or 2:00-4:00 PM
        morning_window = 9.5 <= hour < 11.5
        afternoon_window = 14.0 <= hour <= 16.0

        return morning_window or afternoon_window

    def _check_vix_filter(self, regime: Dict) -> Tuple[bool, float]:
        """
        Check VIX filter for trading permission and position sizing.

        Returns:
            Tuple of (should_trade, size_multiplier)
        """
        vix = regime.get('vix', 0)

        # VIX > 30: Stop trading entirely
        if vix > VIX_STOP_TRADING_THRESHOLD:
            logger.info(f"VIX too high ({vix:.1f} > {VIX_STOP_TRADING_THRESHOLD}): stopping stock trades")
            return False, 0.0

        # VIX > 25: Reduce position size by 50%
        if vix > VIX_REDUCE_SIZE_THRESHOLD:
            logger.info(f"VIX elevated ({vix:.1f} > {VIX_REDUCE_SIZE_THRESHOLD}): reducing size 50%")
            return True, VIX_SIZE_REDUCTION

        return True, 1.0

    def _check_adx_ceiling(self, adx: float) -> bool:
        """
        Check if ADX is below the ceiling (exhaustion filter).

        ADX > 50 indicates potential trend exhaustion.
        """
        if adx > ADX_CEILING:
            logger.debug(f"ADX {adx:.1f} > {ADX_CEILING} ceiling - trend exhaustion risk")
            return False
        return True

    def _check_earnings_blackout(self, symbol: str, regime: Dict) -> bool:
        """
        Check if stock is in earnings blackout period.

        Blackout: 14 days before to 2 days after earnings.

        Note: Requires earnings date from regime dict.
        """
        # Check if earnings info is available in regime
        days_to_earnings = regime.get('days_to_earnings')
        days_since_earnings = regime.get('days_since_earnings')

        # If no earnings data, allow trading (assume outside blackout)
        if days_to_earnings is None and days_since_earnings is None:
            return True

        # 14 days before earnings
        if days_to_earnings is not None and days_to_earnings <= 14:
            logger.info(f"[{symbol}] In earnings blackout - {days_to_earnings} days to earnings")
            return False

        # 2 days after earnings
        if days_since_earnings is not None and days_since_earnings <= 2:
            logger.info(f"[{symbol}] In earnings blackout - {days_since_earnings} days since earnings")
            return False

        return True

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate stock signal based on category-specific strategy."""
        if df is None or len(df) < 50:
            return None

        # Get stock category and parameters
        category, params = self._get_stock_category(symbol)
        strategy_type = params['strategy']

        # === VIX FILTER ===
        can_trade, vix_size_mult = self._check_vix_filter(regime)
        if not can_trade:
            return None

        # === ADX CEILING ===
        adx = regime.get('adx', 0)
        if not self._check_adx_ceiling(adx):
            logger.debug(f"[{symbol}] ADX ceiling exceeded ({adx:.1f} > {ADX_CEILING})")
            return None

        # === EARNINGS BLACKOUT ===
        if not self._check_earnings_blackout(symbol, regime):
            return None

        # === VOLUME CONFIRMATION ===
        if not self._check_volume_confirmation(df, period=10, multiplier=2.0):
            logger.debug(f"[{symbol}] Stock signal skipped - volume not confirmed")
            return None

        # Route to appropriate strategy
        signal = None
        if strategy_type == 'momentum':
            signal = self._momentum_strategy(symbol, df, regime, params)
        elif strategy_type == 'mean_reversion':
            signal = self._mean_reversion_strategy(symbol, df, regime, params)
        elif strategy_type == 'trend_following':
            signal = self._trend_following_strategy(symbol, df, regime, params)

        # Apply VIX size adjustment to confidence (position sizing uses confidence)
        if signal and vix_size_mult < 1.0:
            signal.confidence = signal.confidence * vix_size_mult
            signal.reason += f" (VIX={regime.get('vix', 0):.1f}, size reduced)"

        # Apply position multiplier for defensive stocks
        if signal and params.get('position_multiplier', 1.0) != 1.0:
            mult = params['position_multiplier']
            signal.confidence = min(1.0, signal.confidence * mult)
            signal.reason += f" (pos_mult={mult}x)"

        return signal

    def _calculate_rsi(self, df: pd.DataFrame, period: int) -> float:
        """Calculate RSI for given period."""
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

    def _momentum_strategy(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict,
        params: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Momentum strategy for high-volatility tech stocks.

        Uses RSI(9) with 80/20 thresholds.
        Entry on RSI pullbacks in trending markets.
        """
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        rsi = self._calculate_rsi(df, params['rsi_period'])
        ema20 = self._calculate_ema(df, 20)
        ema50 = self._calculate_ema(df, 50)

        regime_type = regime.get('regime', 'unknown')
        atr_mult = params['atr_multiplier']
        min_rr = params['min_rr']

        # Only trade in trending conditions
        if regime_type not in ['trending_up', 'trending_down', 'strong_trend_up', 'strong_trend_down']:
            return None

        # UPTREND: RSI pulling back from overbought or recovering above 50
        if regime_type in ['trending_up', 'strong_trend_up']:
            if price > ema20 > ema50:  # EMA alignment
                # RSI between 50-70 (pullback zone for momentum)
                if 50 <= rsi <= 70:
                    entry = ema20 * 1.002
                    sl = ema20 - (atr * atr_mult)
                    tp = price + (atr * atr_mult * min_rr)

                    if not self._validate_rr(entry, sl, tp, min_rr):
                        return None

                    return LimitOrderSignal(
                        symbol=symbol,
                        direction='BUY',
                        entry_price=round(entry, 2),
                        stop_loss=round(sl, 2),
                        take_profit=round(tp, 2),
                        lot_size=0,
                        expiry_minutes=LIMIT_ORDER.get('stock_expiry_minutes', 30),
                        strategy='stock_momentum',
                        regime=regime_type,
                        confidence=regime.get('trend_strength', 0.5),
                        reason=f"High-vol momentum BUY, RSI({params['rsi_period']})={rsi:.0f}"
                    )

        # DOWNTREND: RSI recovering from oversold or falling below 50
        if regime_type in ['trending_down', 'strong_trend_down']:
            if price < ema20 < ema50:  # EMA alignment
                # RSI between 30-50 (pullback zone for bearish momentum)
                if 30 <= rsi <= 50:
                    entry = ema20 * 0.998
                    sl = ema20 + (atr * atr_mult)
                    tp = price - (atr * atr_mult * min_rr)

                    if not self._validate_rr(entry, sl, tp, min_rr):
                        return None

                    return LimitOrderSignal(
                        symbol=symbol,
                        direction='SELL',
                        entry_price=round(entry, 2),
                        stop_loss=round(sl, 2),
                        take_profit=round(tp, 2),
                        lot_size=0,
                        expiry_minutes=LIMIT_ORDER.get('stock_expiry_minutes', 30),
                        strategy='stock_momentum',
                        regime=regime_type,
                        confidence=regime.get('trend_strength', 0.5),
                        reason=f"High-vol momentum SELL, RSI({params['rsi_period']})={rsi:.0f}"
                    )

        return None

    def _mean_reversion_strategy(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict,
        params: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Mean reversion strategy for stable tech and defensive stocks.

        Uses RSI extremes to identify reversal opportunities.
        Better suited for ranging or choppy markets.
        """
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        rsi = self._calculate_rsi(df, params['rsi_period'])
        sma20 = df['close'].tail(20).mean()
        sma50 = df['close'].tail(50).mean()

        regime_type = regime.get('regime', 'unknown')
        adx = regime.get('adx', 0)
        atr_mult = params['atr_multiplier']
        min_rr = params['min_rr']
        rsi_oversold = params['rsi_oversold']
        rsi_overbought = params['rsi_overbought']

        # Mean reversion works best in ranging/choppy markets
        # Also works in weak trends (ADX < 30)
        if adx > 30 and regime_type in ['strong_trend_up', 'strong_trend_down']:
            logger.debug(f"[{symbol}] Mean reversion skipped - strong trend (ADX={adx:.1f})")
            return None

        # BUY: RSI oversold
        if rsi < rsi_oversold:
            # Need price near or below SMA for mean reversion buy
            if price <= sma20 * 1.01:
                entry = price * 0.998  # Slight buffer below current
                sl = price - (atr * atr_mult)
                tp = sma20  # Target mean

                # Ensure TP is above entry
                if tp <= entry:
                    tp = entry + (atr * atr_mult * min_rr)

                if not self._validate_rr(entry, sl, tp, min_rr):
                    return None

                return LimitOrderSignal(
                    symbol=symbol,
                    direction='BUY',
                    entry_price=round(entry, 2),
                    stop_loss=round(sl, 2),
                    take_profit=round(tp, 2),
                    lot_size=0,
                    expiry_minutes=LIMIT_ORDER.get('stock_expiry_minutes', 30),
                    strategy='stock_mean_reversion',
                    regime='oversold',
                    confidence=min(0.8, 0.5 + (rsi_oversold - rsi) * 0.02),
                    reason=f"Mean reversion BUY, RSI({params['rsi_period']})={rsi:.0f} < {rsi_oversold}"
                )

        # SELL: RSI overbought
        if rsi > rsi_overbought:
            # Need price near or above SMA for mean reversion sell
            if price >= sma20 * 0.99:
                entry = price * 1.002  # Slight buffer above current
                sl = price + (atr * atr_mult)
                tp = sma20  # Target mean

                # Ensure TP is below entry
                if tp >= entry:
                    tp = entry - (atr * atr_mult * min_rr)

                if not self._validate_rr(entry, sl, tp, min_rr):
                    return None

                return LimitOrderSignal(
                    symbol=symbol,
                    direction='SELL',
                    entry_price=round(entry, 2),
                    stop_loss=round(sl, 2),
                    take_profit=round(tp, 2),
                    lot_size=0,
                    expiry_minutes=LIMIT_ORDER.get('stock_expiry_minutes', 30),
                    strategy='stock_mean_reversion',
                    regime='overbought',
                    confidence=min(0.8, 0.5 + (rsi - rsi_overbought) * 0.02),
                    reason=f"Mean reversion SELL, RSI({params['rsi_period']})={rsi:.0f} > {rsi_overbought}"
                )

        return None

    def _trend_following_strategy(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict,
        params: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Trend following strategy for industrial stocks (e.g., BA).

        Uses RSI(14) with 65/35 thresholds.
        Wider stops (2.75x ATR) for industrial volatility.
        """
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        rsi = self._calculate_rsi(df, params['rsi_period'])
        ema50 = self._calculate_ema(df, 50)
        ema200 = self._calculate_ema(df, 200)

        regime_type = regime.get('regime', 'unknown')
        adx = regime.get('adx', 0)
        atr_mult = params['atr_multiplier']
        min_rr = params['min_rr']

        # Trend following needs confirmed trend (ADX > 25)
        if adx < 25:
            logger.debug(f"[{symbol}] Trend following skipped - ADX {adx:.1f} < 25")
            return None

        # Only trade with clear trend direction
        if regime_type not in ['trending_up', 'trending_down', 'strong_trend_up', 'strong_trend_down']:
            return None

        # UPTREND: Buy on pullback with RSI in 35-65 zone
        if regime_type in ['trending_up', 'strong_trend_up']:
            if price > ema50 > ema200:  # Long-term uptrend confirmed
                if params['rsi_oversold'] <= rsi <= params['rsi_overbought']:
                    # Entry at EMA50 pullback
                    distance_to_ema = (price - ema50) / ema50
                    if -0.02 <= distance_to_ema <= 0.01:  # Near EMA50
                        entry = ema50 * 1.002
                        sl = ema50 - (atr * atr_mult)
                        tp = price + (atr * atr_mult * min_rr)

                        if not self._validate_rr(entry, sl, tp, min_rr):
                            return None

                        return LimitOrderSignal(
                            symbol=symbol,
                            direction='BUY',
                            entry_price=round(entry, 2),
                            stop_loss=round(sl, 2),
                            take_profit=round(tp, 2),
                            lot_size=0,
                            expiry_minutes=LIMIT_ORDER.get('stock_expiry_minutes', 30),
                            strategy='stock_trend_following',
                            regime=regime_type,
                            confidence=regime.get('trend_strength', 0.5),
                            reason=f"Industrial trend BUY, RSI({params['rsi_period']})={rsi:.0f}, ADX={adx:.1f}"
                        )

        # DOWNTREND: Sell on pullback with RSI in 35-65 zone
        if regime_type in ['trending_down', 'strong_trend_down']:
            if price < ema50 < ema200:  # Long-term downtrend confirmed
                if params['rsi_oversold'] <= rsi <= params['rsi_overbought']:
                    distance_to_ema = (price - ema50) / ema50
                    if -0.01 <= distance_to_ema <= 0.02:  # Near EMA50
                        entry = ema50 * 0.998
                        sl = ema50 + (atr * atr_mult)
                        tp = price - (atr * atr_mult * min_rr)

                        if not self._validate_rr(entry, sl, tp, min_rr):
                            return None

                        return LimitOrderSignal(
                            symbol=symbol,
                            direction='SELL',
                            entry_price=round(entry, 2),
                            stop_loss=round(sl, 2),
                            take_profit=round(tp, 2),
                            lot_size=0,
                            expiry_minutes=LIMIT_ORDER.get('stock_expiry_minutes', 30),
                            strategy='stock_trend_following',
                            regime=regime_type,
                            confidence=regime.get('trend_strength', 0.5),
                            reason=f"Industrial trend SELL, RSI({params['rsi_period']})={rsi:.0f}, ADX={adx:.1f}"
                        )

        return None
