"""
Crypto Strategy - 24/7 momentum pullbacks + range trading.

Reduced position size due to higher volatility.
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import pandas as pd

from .base_strategy import BaseStrategy, LimitOrderSignal
from config.strategy_params import CRYPTO_PARAMS, LIMIT_ORDER

logger = logging.getLogger(__name__)


class CryptoStrategy(BaseStrategy):
    """
    Crypto strategy for BTC, ETH, etc.

    Trending Markets (ADX >= 25):
    - Buy pullbacks to EMA20 in uptrends
    - Sell pullbacks to EMA20 in downtrends

    Ranging Markets (ADX <= 20):
    - Buy at range bottom (lower 20%)
    - Sell at range top (upper 20%)
    """

    def __init__(self):
        super().__init__('crypto')
        self.params = CRYPTO_PARAMS

    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """Crypto trades 24/7."""
        return True

    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """Generate crypto signal based on regime."""
        if df is None or len(df) < 100:
            return None

        # Volatility guard: Skip if 4-hour range exceeds 5%
        recent_high = df['high'].tail(48).max()  # Last 4 hours
        recent_low = df['low'].tail(48).min()
        range_pct = (recent_high - recent_low) / recent_low if recent_low > 0 else 0

        max_range_pct = self.params.get('max_range_pct', 5.0) / 100
        if range_pct > max_range_pct:
            logger.debug(f"[{symbol}] Range too volatile: {range_pct*100:.1f}% > {max_range_pct*100:.0f}%")
            return None

        regime_type = regime.get('regime', 'unknown')
        adx = regime.get('adx', 0)

        # Trending markets (ADX >= 25): Only momentum pullbacks WITH the trend
        if regime_type in ['trending_up', 'trending_down'] and adx >= 25:
            signal = self._momentum_pullback(symbol, df, regime)
            if signal:
                return signal
            # Don't fall through to range trading when clearly trending
            return None

        # Ranging/choppy markets (ADX < 25): Range trading allowed
        if adx < 25 or regime_type in ['ranging', 'choppy', 'unknown']:
            return self._range_trade(symbol, df, regime)

        return None

    def _momentum_pullback(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Trade pullbacks to EMA20 in trending markets.

        Entry: Limit at EMA20 level
        SL: 1.5x ATR beyond EMA
        TP: 3x ATR in trend direction
        """
        ema20 = self._calculate_ema(df, self.params.get('pullback_ema', 20))
        ema50 = self._calculate_ema(df, self.params.get('trend_ema', 50))
        price = df['close'].iloc[-1]
        atr = self._calculate_atr(df)

        min_pullback = self.params.get('min_pullback_pct', 0.5) / 100
        max_pullback = self.params.get('max_pullback_pct', 2.0) / 100

        # Uptrend: buy pullback to EMA20
        if regime.get('regime') == 'trending_up':
            distance_to_ema = (price - ema20) / ema20

            # Price within pullback zone (0.5-2% below current, near EMA)
            if -max_pullback <= distance_to_ema <= -min_pullback:
                entry = ema20 * 1.001  # Just above EMA
                sl = ema20 - (atr * self.params.get('atr_sl_multiplier', 1.5))
                tp = price + (atr * self.params.get('atr_tp_multiplier', 3.0))

                if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 2.0)):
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
                    regime=regime.get('regime'),
                    confidence=regime.get('trend_strength', 0.5),
                    reason=f"Uptrend pullback to EMA20, ADX={regime.get('adx', 0):.1f}"
                )

        # Downtrend: sell pullback to EMA20
        if regime.get('regime') == 'trending_down':
            distance_to_ema = (price - ema20) / ema20

            # Price within pullback zone (0.5-2% above EMA)
            if min_pullback <= distance_to_ema <= max_pullback:
                entry = ema20 * 0.999  # Just below EMA
                sl = ema20 + (atr * self.params.get('atr_sl_multiplier', 1.5))
                tp = price - (atr * self.params.get('atr_tp_multiplier', 3.0))

                if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 2.0)):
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
                    regime=regime.get('regime'),
                    confidence=regime.get('trend_strength', 0.5),
                    reason=f"Downtrend pullback to EMA20, ADX={regime.get('adx', 0):.1f}"
                )

        return None

    def _range_trade(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Trade range extremes in ranging markets.

        Buy at lower 20% of 48-hour range
        Sell at upper 20% of 48-hour range

        SAFETY: Don't trade against strong trends (ADX >= 25)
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

        # AGGRESSIVE: Buy at range bottom (lower 30%)
        # SAFETY: Don't buy in downtrend with strong ADX
        if price < low + (range_size * 0.3):
            if regime_type == 'trending_down' and adx >= 25:
                logger.debug(f"[{symbol}] Skipping range BUY - trending down (ADX={adx:.1f})")
                return None

            # Calculate entry: must be BELOW current bid for BUY LIMIT
            entry_target = low + (range_size * 0.15)
            # Entry must be at or below bid
            entry = min(entry_target, current_bid - (current_spread * 0.1))

            sl = low - (atr * 0.8)
            tp = low + (range_size * 0.4)

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.2)):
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
                confidence=0.6,
                reason=f"Range bottom, entry={entry:.2f} < bid={current_bid:.2f}"
            )

        # AGGRESSIVE: Sell at range top (upper 30%)
        # SAFETY: Don't sell in uptrend with strong ADX
        if price > high - (range_size * 0.3):
            if regime_type == 'trending_up' and adx >= 25:
                logger.debug(f"[{symbol}] Skipping range SELL - trending up (ADX={adx:.1f})")
                return None

            # Calculate entry: must be ABOVE current ask for SELL LIMIT
            entry_target = high - (range_size * 0.15)
            # Entry must be at or above ask
            entry = max(entry_target, current_ask + (current_spread * 0.1))

            sl = high + (atr * 0.8)
            tp = high - (range_size * 0.4)

            if not self._validate_rr(entry, sl, tp, self.params.get('min_rr', 1.2)):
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
                confidence=0.6,
                reason=f"Range top, entry={entry:.2f} > ask={current_ask:.2f}"
            )

        return None
