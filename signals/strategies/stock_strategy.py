"""
Stock Strategy - Gap trading + momentum continuation.

US market hours only (9:30 AM - 4:00 PM EST).
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import STOCK_PARAMS, LIMIT_ORDER

logger = logging.getLogger(__name__)


class StockStrategy(BaseStrategy):
    """
    Stock strategy for US equities.

    Opening Bell (9:30-10:00):
    - Gap continuation trades
    - Wait for pullback, enter in gap direction

    Regular Hours (10:00-15:30):
    - Momentum continuation in trending markets
    - Skip ranging/choppy conditions
    """

    def __init__(self):
        super().__init__('stock')
        self.params = STOCK_PARAMS

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Stocks trade during US market hours only.

        9:30 AM - 3:30 PM EST (stop 30 min before close)
        """
        hour = current_time.hour + current_time.minute / 60

        # Skip weekends
        if current_time.weekday() >= 5:
            return False

        # 9:30 AM - 3:30 PM EST
        return 9.5 <= hour <= 15.5

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate stock signal based on time of day and regime."""
        if df is None or len(df) < 50:
            return None

        current_time = datetime.now()
        hour = current_time.hour + current_time.minute / 60

        # First 30 minutes: gap trading
        if 9.5 <= hour <= 10.0:
            return self._gap_trade(symbol, df, regime)

        # Rest of day: momentum continuation (trending only)
        if regime.get('regime') in ['trending_up', 'trending_down']:
            return self._momentum_continuation(symbol, df, regime)

        return None

    def _gap_trade(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Trade gap continuation after opening pullback.

        Gap up > 1%: Buy pullback
        Gap down > 1%: Sell pullback
        """
        if len(df) < 3:
            return None

        # Compare today's open to yesterday's close
        today_open = df['open'].iloc[-1]
        yesterday_close = df['close'].iloc[-2]
        gap_pct = (today_open - yesterday_close) / yesterday_close
        atr = self._calculate_atr(df)

        gap_threshold = self.params.get('gap_threshold_pct', 1.0) / 100
        pullback_pct = self.params.get('gap_pullback_pct', 0.5) / 100

        if abs(gap_pct) < gap_threshold:
            return None  # Gap too small

        # Gap up > 1%: buy pullback
        if gap_pct > gap_threshold:
            entry = today_open * (1 - pullback_pct)  # 0.5% below open
            sl = yesterday_close - (atr * 0.5)
            tp = today_open + (today_open - yesterday_close)  # Gap extension

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('stock_expiry_minutes', 30),
                strategy='stock_gap_continuation',
                regime='gap_up',
                confidence=min(1.0, gap_pct * 20),
                reason=f"Gap up {gap_pct*100:.1f}%, buy pullback"
            )

        # Gap down > 1%: sell pullback
        if gap_pct < -gap_threshold:
            entry = today_open * (1 + pullback_pct)  # 0.5% above open
            sl = yesterday_close + (atr * 0.5)
            tp = today_open - (yesterday_close - today_open)  # Gap extension

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('stock_expiry_minutes', 30),
                strategy='stock_gap_continuation',
                regime='gap_down',
                confidence=min(1.0, abs(gap_pct) * 20),
                reason=f"Gap down {gap_pct*100:.1f}%, sell pullback"
            )

        return None

    def _momentum_continuation(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Trade momentum continuation after pullback.

        Wait for 3-candle pullback, enter in trend direction.
        """
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)
        ema20 = self._calculate_ema(df, 20)

        pullback_candles = self.params.get('pullback_candles', 3)

        # Check for pullback (price moved against trend for N candles)
        recent_closes = df['close'].tail(pullback_candles + 1)

        # Uptrend: look for pullback (lower closes)
        if regime.get('regime') == 'trending_up':
            pullback_count = sum(1 for i in range(1, len(recent_closes))
                                if recent_closes.iloc[i] < recent_closes.iloc[i-1])

            if pullback_count >= pullback_candles - 1 and price > ema20:
                entry = ema20 * 1.002  # Just above EMA
                sl = ema20 - (atr * 1.5)
                tp = price + (atr * 3.0)

                if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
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
                    regime=regime.get('regime'),
                    confidence=regime.get('trend_strength', 0.5),
                    reason=f"Uptrend pullback, {pullback_candles} red candles"
                )

        # Downtrend: look for pullback (higher closes)
        if regime.get('regime') == 'trending_down':
            pullback_count = sum(1 for i in range(1, len(recent_closes))
                                if recent_closes.iloc[i] > recent_closes.iloc[i-1])

            if pullback_count >= pullback_candles - 1 and price < ema20:
                entry = ema20 * 0.998  # Just below EMA
                sl = ema20 + (atr * 1.5)
                tp = price - (atr * 3.0)

                if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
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
                    regime=regime.get('regime'),
                    confidence=regime.get('trend_strength', 0.5),
                    reason=f"Downtrend pullback, {pullback_candles} green candles"
                )

        return None
