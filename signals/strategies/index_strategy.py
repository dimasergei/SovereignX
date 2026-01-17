"""
Index Strategy - Gap fade at open + trend following.

Extended hours: 4:00 AM - 8:00 PM EST.
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import INDEX_PARAMS, LIMIT_ORDER

logger = logging.getLogger(__name__)


class IndexStrategy(BaseStrategy):
    """
    Index strategy for US30, SPX500, NAS100, etc.

    Cash Open (9:30-10:30 EST):
    - Gap fade: Fade overnight gaps > 0.3%
    - Wait for gap fill or continuation confirmation

    Regular Hours (10:30-16:00 EST):
    - Trend following in trending markets
    - Skip ranging conditions

    Extended Hours (4:00-9:30, 16:00-20:00):
    - Reduced activity, only strong setups
    """

    def __init__(self):
        super().__init__('index')
        self.params = INDEX_PARAMS

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Indices trade extended hours.

        4:00 AM - 8:00 PM EST
        """
        hour = current_time.hour + current_time.minute / 60

        # Skip weekends
        if current_time.weekday() >= 5:
            return False

        # 4:00 AM - 8:00 PM EST
        return 4.0 <= hour <= 20.0

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate index signal based on time of day and regime."""
        if df is None or len(df) < 50:
            return None

        current_time = datetime.now()
        hour = current_time.hour + current_time.minute / 60

        # Cash open: gap fade (9:30-10:30)
        if 9.5 <= hour <= 10.5:
            return self._gap_fade(symbol, df, regime)

        # Regular hours: trend following (10:30-16:00)
        if 10.5 <= hour <= 16.0:
            if regime.get('regime') in ['trending_up', 'trending_down']:
                return self._trend_following(symbol, df, regime)

        # Extended hours: only strong momentum setups
        if (4.0 <= hour < 9.5) or (16.0 < hour <= 20.0):
            if regime.get('trend_strength', 0) > 0.7:
                return self._trend_following(symbol, df, regime)

        return None

    def _gap_fade(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Fade overnight gaps at cash open.

        Gap up > 0.3%: Sell expecting partial retracement
        Gap down > 0.3%: Buy expecting partial retracement
        """
        if len(df) < 20:
            return None

        # Get overnight gap (compare current open to yesterday's close)
        # Use the candle at 9:30 vs close from previous day
        today_open = df['open'].iloc[-1]
        yesterday_close = df['close'].iloc[-2]
        gap_pct = (today_open - yesterday_close) / yesterday_close
        atr = self._calculate_atr(df)

        gap_threshold = self.params.get('gap_fade_threshold_pct', 0.3) / 100
        gap_fill_target = self.params.get('gap_fill_target_pct', 50) / 100

        if abs(gap_pct) < gap_threshold:
            return None  # Gap too small

        price = df['close'].iloc[-1]
        gap_size = today_open - yesterday_close

        # Gap up > 0.3%: SELL (fade the gap)
        if gap_pct > gap_threshold:
            # Only fade if price hasn't already filled much
            filled_pct = (today_open - price) / gap_size if gap_size != 0 else 0
            if filled_pct > 0.3:  # Already 30% filled, skip
                return None

            entry = price * 1.001  # Slightly above current
            sl = today_open + (atr * 1.0)  # Above the gap high
            tp = yesterday_close + (gap_size * (1 - gap_fill_target))  # 50% fill

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                strategy='index_gap_fade',
                regime='gap_up',
                confidence=min(1.0, abs(gap_pct) * 100),
                reason=f"Gap up {gap_pct*100:.2f}%, fading to {gap_fill_target*100:.0f}% fill"
            )

        # Gap down > 0.3%: BUY (fade the gap)
        if gap_pct < -gap_threshold:
            # Only fade if price hasn't already filled much
            filled_pct = (price - today_open) / abs(gap_size) if gap_size != 0 else 0
            if filled_pct > 0.3:  # Already 30% filled, skip
                return None

            entry = price * 0.999  # Slightly below current
            sl = today_open - (atr * 1.0)  # Below the gap low
            tp = yesterday_close - (gap_size * (1 - gap_fill_target))  # 50% fill

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                strategy='index_gap_fade',
                regime='gap_down',
                confidence=min(1.0, abs(gap_pct) * 100),
                reason=f"Gap down {gap_pct*100:.2f}%, fading to {gap_fill_target*100:.0f}% fill"
            )

        return None

    def _trend_following(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Trend following during regular hours.

        Entry: Pullback to EMA20 in trending market
        SL: Beyond EMA50
        TP: 2.5x ATR in trend direction
        """
        ema20 = self._calculate_ema(df, self.params.get('fast_ema', 20))
        ema50 = self._calculate_ema(df, self.params.get('slow_ema', 50))
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        # Uptrend: buy pullback
        if regime.get('regime') == 'trending_up':
            # Price near EMA20 (within 0.5% of EMA)
            distance_to_ema = abs(price - ema20) / ema20
            if distance_to_ema > 0.005:  # Too far from EMA
                return None

            # EMA alignment: 20 > 50 for uptrend
            if ema20 <= ema50:
                return None

            entry = ema20 * 1.001  # Just above EMA20
            sl = ema50 - (atr * 0.5)  # Below EMA50
            tp = price + (atr * self.params.get('atr_tp_multiplier', 2.5))

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='BUY',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                strategy='index_trend',
                regime=regime.get('regime'),
                confidence=regime.get('trend_strength', 0.5),
                reason=f"Uptrend pullback to EMA20, ADX={regime.get('adx', 0):.1f}"
            )

        # Downtrend: sell pullback
        if regime.get('regime') == 'trending_down':
            # Price near EMA20 (within 0.5% of EMA)
            distance_to_ema = abs(price - ema20) / ema20
            if distance_to_ema > 0.005:  # Too far from EMA
                return None

            # EMA alignment: 20 < 50 for downtrend
            if ema20 >= ema50:
                return None

            entry = ema20 * 0.999  # Just below EMA20
            sl = ema50 + (atr * 0.5)  # Above EMA50
            tp = price - (atr * self.params.get('atr_tp_multiplier', 2.5))

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.5)):
                return None

            return LimitOrderSignal(
                symbol=symbol,
                direction='SELL',
                entry_price=round(entry, 2),
                stop_loss=round(sl, 2),
                take_profit=round(tp, 2),
                lot_size=0,
                expiry_minutes=LIMIT_ORDER.get('index_expiry_minutes', 60),
                strategy='index_trend',
                regime=regime.get('regime'),
                confidence=regime.get('trend_strength', 0.5),
                reason=f"Downtrend pullback to EMA20, ADX={regime.get('adx', 0):.1f}"
            )

        return None
