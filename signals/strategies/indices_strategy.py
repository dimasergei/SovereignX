"""
Indices Strategy - Asset-class-specific strategies for US indices.

Research-based parameters:
- US500/US30: RSI(2) mean reversion with 200 SMA filter (Connors strategy)
  - Buy when RSI(2) < 10 AND price above 200 SMA
  - Exit when RSI(2) > 65 or after 5 bars
  - 3x ATR stops (wider for mean reversion)

- NAS100: Trend following/momentum (more volatile)
  - Standard RSI(14) momentum with 50 EMA filter
  - 1.5x ATR stops (tighter for trend following)
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import pandas as pd
import numpy as np

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import LIMIT_ORDER
from config.asset_class_params import (
    get_params, get_rsi_params, get_atr_multiplier,
    should_use_mean_reversion, should_use_trend_filter,
    get_max_holding_bars, is_in_trading_session
)

logger = logging.getLogger(__name__)


class IndicesStrategy(BaseStrategy):
    """
    Indices strategy with split approach:
    - US500/US30: RSI(2) mean reversion (Connors research: 75% win rate)
    - NAS100: Momentum/trend following (higher volatility suits momentum)

    Session windows (UTC):
    - Primary: 14:30-16:00 (US market open)
    - Secondary: 20:00-21:00 (power hour)
    - Blackout: 16:30-19:00 (midday lull)
    """

    def __init__(self):
        super().__init__('indices')

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """Check if within trading session for indices."""
        return is_in_trading_session(symbol, current_time)

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate indices signal based on asset class strategy."""
        if df is None or len(df) < 200:  # Need 200 bars for SMA filter
            return None

        # Check if ADX ceiling exceeded (shouldn't apply to indices, but check)
        if regime.get('adx_ceiling_exceeded'):
            logger.debug(f"[{symbol}] ADX ceiling exceeded - skipping")
            return None

        # Route to appropriate strategy
        if should_use_mean_reversion(symbol):
            return self._mean_reversion_signal(symbol, df, regime)
        else:
            return self._momentum_signal(symbol, df, regime)

    def _mean_reversion_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        RSI(2) Mean Reversion for US500/US30.

        Connors RSI(2) Strategy:
        - Buy when RSI(2) < 10 AND price > 200 SMA
        - Exit when RSI(2) > 65 OR after 5 bars
        - Wider stops (3x ATR) because tight stops hurt mean reversion

        This strategy works because extreme RSI(2) readings indicate
        short-term oversold conditions in an overall uptrend.
        """
        rsi_params = get_rsi_params(symbol)
        rsi_period = rsi_params['period']  # Should be 2
        entry_threshold = rsi_params.get('entry_threshold', 10)
        exit_threshold = rsi_params.get('exit_threshold', 65)

        # Calculate RSI(2)
        rsi = self._calculate_rsi(df, rsi_period)

        # Check trend filter (200 SMA)
        use_filter, filter_period = should_use_trend_filter(symbol)
        if use_filter:
            sma = df['close'].rolling(filter_period).mean().iloc[-1]
            price = df['close'].iloc[-1]

            # Only take LONG signals above 200 SMA
            if price < sma:
                logger.debug(f"[{symbol}] Below 200 SMA - mean reversion long only above trend")
                return None

        # Get current price and ATR
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        atr_mult = get_atr_multiplier(symbol)  # Should be 3.0 for mean reversion

        # Get bid/ask from regime
        current_bid = regime.get('current_bid', price)
        current_ask = regime.get('current_ask', price)
        current_spread = regime.get('current_spread', 0)

        # BUY signal: RSI(2) < 10 (extremely oversold short-term)
        if rsi < entry_threshold:
            # Entry just below current bid
            entry = current_bid - (current_spread * 0.1)
            sl = entry - (atr * atr_mult)  # 3x ATR stop
            tp = entry + (atr * atr_mult * 1.5)  # 1.5:1 R:R (lower for mean reversion)

            if entry <= 0 or sl <= 0:
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                strategy='indices_mean_reversion',
                regime=regime.get('regime', 'unknown'),
                confidence=0.75,  # High win rate historically
                reason=f"RSI(2)={rsi:.1f} < {entry_threshold}, above 200 SMA"
            )

        # EXIT signal: RSI(2) > 65 (but this is for position management, not entry)
        # Time-based exit after 5 bars is handled by position management
        # We don't generate SELL signals for mean reversion (only exit longs)

        return None

    def _momentum_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Momentum/Trend Following for NAS100.

        Standard momentum strategy:
        - RSI(14) with 50 EMA trend filter
        - Tighter stops (1.5x ATR) for volatile NAS100
        - Trade with the trend only
        """
        rsi_params = get_rsi_params(symbol)
        rsi_period = rsi_params['period']  # Should be 14
        rsi_oversold = rsi_params.get('oversold', 30)
        rsi_overbought = rsi_params.get('overbought', 70)

        # Calculate RSI
        rsi = self._calculate_rsi(df, rsi_period)

        # Check trend filter (50 EMA)
        use_filter, filter_period = should_use_trend_filter(symbol)
        ema = df['close'].ewm(span=filter_period if filter_period else 50, adjust=False).mean().iloc[-1]
        price = df['close'].iloc[-1]

        # Only trade with trend
        above_ema = price > ema
        below_ema = price < ema

        # Get ATR and multiplier
        atr = self._calculate_atr(df)
        atr_mult = get_atr_multiplier(symbol)  # Should be 1.5 for NAS100

        # Get bid/ask from regime
        current_bid = regime.get('current_bid', price)
        current_ask = regime.get('current_ask', price)
        current_spread = regime.get('current_spread', 0)

        regime_type = regime.get('regime', 'unknown')

        # BUY: RSI not overbought AND above EMA AND uptrend regime
        if rsi < rsi_overbought and above_ema and regime_type in ('trending_up', 'strong_trend_up'):
            entry = current_bid - (current_spread * 0.1)
            sl = entry - (atr * atr_mult)
            tp = entry + (atr * atr_mult * 2.0)  # 2:1 R:R

            if entry <= 0 or sl <= 0:
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                strategy='indices_momentum',
                regime=regime_type,
                confidence=regime.get('trend_strength', 0.5),
                reason=f"RSI={rsi:.1f}, above EMA{filter_period}, {regime_type}"
            )

        # SELL: RSI not oversold AND below EMA AND downtrend regime
        if rsi > rsi_oversold and below_ema and regime_type in ('trending_down', 'strong_trend_down'):
            entry = current_ask + (current_spread * 0.1)
            sl = entry + (atr * atr_mult)
            tp = entry - (atr * atr_mult * 2.0)  # 2:1 R:R

            if entry <= 0 or tp <= 0:
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                strategy='indices_momentum',
                regime=regime_type,
                confidence=regime.get('trend_strength', 0.5),
                reason=f"RSI={rsi:.1f}, below EMA{filter_period}, {regime_type}"
            )

        return None

    def _calculate_rsi(self, df: pd.DataFrame, period: int) -> float:
        """Calculate RSI."""
        close = df['close'].values
        if len(close) < period + 1:
            return 50.0

        delta = np.diff(close)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)

        # Use Wilder's smoothing for RSI
        avg_gain = self._wilder_smooth(gains, period)
        avg_loss = self._wilder_smooth(losses, period)

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def _wilder_smooth(self, data: np.ndarray, period: int) -> float:
        """Wilder's smoothing for RSI calculation."""
        if len(data) < period:
            return np.mean(data) if len(data) > 0 else 0.0

        # Initial average
        avg = np.mean(data[:period])

        # Apply Wilder's smoothing
        for i in range(period, len(data)):
            avg = (avg * (period - 1) + data[i]) / period

        return avg
