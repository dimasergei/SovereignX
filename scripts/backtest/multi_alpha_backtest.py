"""
V5 Multi-Alpha Strategy Backtesting Implementation

CRITICAL: This must match the live system EXACTLY.
Logic copied from strategies/multi_alpha_engine.py and signals/regime_detector.py

TIMEFRAME: M5 (5-minute bars) - matching live production.
Live system: bots/gft_bot.py line 698 fetches 500 M5 bars for multi-strategy analysis.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum
from datetime import datetime
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.asset_class_params import (
    get_asset_class, get_params, get_atr_multiplier,
    get_position_size_multiplier, PAIR_ATR_MULTIPLIERS,
    ASSET_CLASS_PARAMS
)

logger = logging.getLogger(__name__)


class StrategyType(Enum):
    TREND = "trend"
    MEAN_REVERSION = "mean_reversion"
    BREAKOUT = "breakout"
    LEAD_LAG = "lead_lag"


class Regime(Enum):
    STRONG_TREND_UP = "strong_trend_up"
    STRONG_TREND_DOWN = "strong_trend_down"
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGING = "ranging"
    CHOPPY = "choppy"
    UNKNOWN = "unknown"


# Crypto assets - NEVER SHORT these
CRYPTO_PATTERNS = ['BTC', 'ETH', 'SOL', 'XRP', 'ADA', 'DOT', 'AVAX', 'MATIC', 'LTC', 'BNB']


@dataclass
class Signal:
    """Backtest signal matching V5 structure."""
    timestamp: datetime
    symbol: str
    direction: int  # 1 = long, -1 = short
    strategy: StrategyType
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float
    regime: Regime
    reason: str
    position_size: float = 1.0
    expected_holding: int = 5
    asset_class: str = ""


class MultiAlphaBacktest:
    """
    Backtest implementation of V5 multi-alpha strategy.

    VERIFIED VALUES FROM CONFIG FILES (Jan 19, 2026)
    """

    # Strategy weights (from multi_alpha_engine.py)
    STRATEGY_WEIGHTS = {
        StrategyType.TREND: 0.30,
        StrategyType.MEAN_REVERSION: 0.35,
        StrategyType.BREAKOUT: 0.15,
        StrategyType.LEAD_LAG: 0.20
    }

    # Risk per trade by asset class
    RISK_CONFIG = {
        'forex_major': 0.0050,   # 0.50%
        'forex_cross': 0.0040,   # 0.40%
        'forex': 0.0050,         # Default forex
        'crypto': 0.0025,        # 0.25%
        'stock': 0.0050,         # 0.50%
        'index': 0.0050,         # 0.50%
        'commodity': 0.0040,     # 0.40%
        'metal': 0.0030,         # 0.30%
        'metals': 0.0030,
        'indices_mean_reversion': 0.0050,
        'indices_trend': 0.0050,
        'stocks_high_vol_tech': 0.0040,
        'stocks_stable_tech': 0.0050,
        'stocks_industrial': 0.0040,
        'stocks_defensive': 0.0050,
    }

    # ADX thresholds
    ADX_RANGING = 20
    ADX_TRENDING = 30
    ADX_STRONG_TREND = 45

    # Trend strategy thresholds
    SLOPE_THRESHOLD = 0.0005  # 0.05% - realistic for forex
    PULLBACK_ZONE = 0.005    # 0.5% from EMA20

    def __init__(self, enable_all_strategies: bool = True):
        """
        Initialize backtest engine.

        Args:
            enable_all_strategies: If True, enable all 4 strategies.
                                   If False, only enable mean reversion (like live).
        """
        self.enable_all_strategies = enable_all_strategies
        self.signals: List[Signal] = []
        self.signal_counts = {s: 0 for s in StrategyType}

    def _is_crypto(self, symbol: str) -> bool:
        """Check if symbol is cryptocurrency - NEVER SHORT CRYPTO."""
        if not symbol:
            return False
        upper = symbol.upper()
        return any(pattern in upper for pattern in CRYPTO_PATTERNS)

    def detect_regime(self, row: pd.Series, symbol: str) -> Tuple[Regime, Dict]:
        """
        Detect market regime using ADX.
        MATCHES: signals/regime_detector.py detect_for_symbol()

        Returns:
            Tuple of (Regime enum, regime info dict)
        """
        adx = row.get('adx', 0)
        plus_di = row.get('plus_di', 0)
        minus_di = row.get('minus_di', 0)
        close = row['close']
        ema8 = row.get('ema8', close)
        ema21 = row.get('ema21', close)
        ema55 = row.get('ema55', close)

        # Get asset-class specific thresholds
        params = get_params(symbol)
        adx_ranging = params.get('adx_ranging_threshold', self.ADX_RANGING)
        adx_trending = params.get('adx_trending_threshold', self.ADX_TRENDING)
        adx_ceiling = params.get('adx_ceiling', None)

        # Check ADX ceiling
        adx_ceiling_exceeded = False
        if adx_ceiling and adx > adx_ceiling:
            adx_ceiling_exceeded = True

        # EMA trend
        if close > ema8 > ema21 > ema55:
            ema_trend = 'bullish'
        elif close < ema8 < ema21 < ema55:
            ema_trend = 'bearish'
        else:
            ema_trend = 'neutral'

        # DI direction
        di_bullish = plus_di > minus_di
        di_bearish = minus_di > plus_di

        # Classify regime
        regime = Regime.UNKNOWN
        strength = 0.0
        tradeable = True

        if adx >= self.ADX_STRONG_TREND:
            if di_bullish and ema_trend == 'bullish':
                regime = Regime.STRONG_TREND_UP
            elif di_bearish and ema_trend == 'bearish':
                regime = Regime.STRONG_TREND_DOWN
            elif di_bullish:
                regime = Regime.TRENDING_UP
            elif di_bearish:
                regime = Regime.TRENDING_DOWN
            else:
                regime = Regime.CHOPPY
            tradeable = not adx_ceiling_exceeded
            strength = min(1.0, (adx - self.ADX_STRONG_TREND) / 20 + 0.8)

        elif adx >= adx_trending:
            if di_bullish and ema_trend in ('bullish', 'neutral'):
                regime = Regime.TRENDING_UP
            elif di_bearish and ema_trend in ('bearish', 'neutral'):
                regime = Regime.TRENDING_DOWN
            else:
                regime = Regime.CHOPPY
            tradeable = not adx_ceiling_exceeded
            strength = min(0.8, (adx - adx_trending) / 15 + 0.5)

        elif adx <= adx_ranging:
            regime = Regime.RANGING
            tradeable = True
            strength = 1.0 - (adx / adx_ranging) if adx_ranging > 0 else 0

        else:
            regime = Regime.CHOPPY
            tradeable = True
            strength = 0.3

        regime_info = {
            'regime': regime,
            'adx': adx,
            'plus_di': plus_di,
            'minus_di': minus_di,
            'ema_trend': ema_trend,
            'strength': strength,
            'tradeable': tradeable,
            'adx_ceiling_exceeded': adx_ceiling_exceeded,
        }

        return regime, regime_info

    def check_trend_signal(self, row: pd.Series, prev_row: pd.Series,
                           symbol: str, regime: Regime) -> Optional[Signal]:
        """
        TREND strategy: Trade with momentum in trending markets.
        MATCHES: strategies/multi_alpha_engine.py _trend_strategy()
        """
        close = row['close']
        prev_close = prev_row['close']
        atr = row.get('atr', 0)

        if atr == 0:
            return None

        is_crypto = self._is_crypto(symbol)

        ema20 = row.get('ema20', close)
        ema50 = row.get('ema50', close)
        ema50_slope = row.get('ema50_slope', 0)
        rsi = row.get('rsi', 50)
        volume_spike = row.get('volume_spike', False)

        # Macro trend detection
        macro_bullish = close > ema50 and ema50_slope > 0
        macro_bearish = close < ema50 and ema50_slope < 0

        # LONG: Price above EMA50 with positive slope
        if macro_bullish and ema50_slope > self.SLOPE_THRESHOLD:
            near_ema20 = abs(close - ema20) / ema20 < self.PULLBACK_ZONE
            above_ema50 = close > ema50

            # Entry conditions
            pullback_entry = near_ema20 or close < ema20
            momentum_entry = row.get('momentum_5', 0) > 0  # 2 green candles approx

            if above_ema50 and (pullback_entry or momentum_entry):
                confirmations = 0
                confirm_reasons = []

                if momentum_entry:
                    confirmations += 1
                    confirm_reasons.append("momentum")

                if rsi < 70:
                    confirmations += 1
                    confirm_reasons.append(f"rsi_{rsi:.0f}")

                if volume_spike:
                    confirmations += 1
                    confirm_reasons.append("vol_spike")

                if confirmations >= 1:
                    confidence = min(0.85, 0.50 + confirmations * 0.15)
                    sl = close - atr * 1.5
                    tp = close + atr * 1.5 * 2.5

                    return Signal(
                        timestamp=row.name if hasattr(row, 'name') else datetime.now(),
                        symbol=symbol,
                        direction=1,
                        strategy=StrategyType.TREND,
                        entry_price=close,
                        stop_loss=sl,
                        take_profit=tp,
                        confidence=confidence,
                        regime=regime,
                        reason=f"trend_long_{'+'.join(confirm_reasons)}",
                        expected_holding=5,
                        asset_class=get_asset_class(symbol)
                    )

        # SHORT: Price below EMA50 with negative slope (not for crypto)
        elif macro_bearish and ema50_slope < -self.SLOPE_THRESHOLD and not is_crypto:
            near_ema20 = abs(close - ema20) / ema20 < self.PULLBACK_ZONE
            below_ema50 = close < ema50

            pullback_entry = near_ema20 or close > ema20
            momentum_entry = row.get('momentum_5', 0) < 0

            if below_ema50 and (pullback_entry or momentum_entry):
                confirmations = 0
                confirm_reasons = []

                if momentum_entry:
                    confirmations += 1
                    confirm_reasons.append("momentum")

                if rsi > 30:
                    confirmations += 1
                    confirm_reasons.append(f"rsi_{rsi:.0f}")

                if volume_spike:
                    confirmations += 1
                    confirm_reasons.append("vol_spike")

                if confirmations >= 1:
                    confidence = min(0.85, 0.50 + confirmations * 0.15)
                    sl = close + atr * 1.5
                    tp = close - atr * 1.5 * 2.5

                    return Signal(
                        timestamp=row.name if hasattr(row, 'name') else datetime.now(),
                        symbol=symbol,
                        direction=-1,
                        strategy=StrategyType.TREND,
                        entry_price=close,
                        stop_loss=sl,
                        take_profit=tp,
                        confidence=confidence,
                        regime=regime,
                        reason=f"trend_short_{'+'.join(confirm_reasons)}",
                        expected_holding=5,
                        asset_class=get_asset_class(symbol)
                    )

        return None

    def check_mean_reversion_signal(self, row: pd.Series, prev_row: pd.Series,
                                     symbol: str, regime: Regime) -> Optional[Signal]:
        """
        MEAN REVERSION strategy: Fade extremes in ranging markets.
        MATCHES: strategies/multi_alpha_engine.py _mean_reversion_strategy()
        """
        close = row['close']
        atr = row.get('atr', 0)
        rsi = row.get('rsi', 50)
        zscore = row.get('zscore', 0)
        momentum_5 = row.get('momentum_5', 0)
        bullish_reversal = row.get('bullish_reversal', False)
        bearish_reversal = row.get('bearish_reversal', False)

        if atr == 0:
            return None

        is_crypto = self._is_crypto(symbol)

        # Momentum filter - don't catch falling knives
        falling_fast = momentum_5 < -0.5
        rising_fast = momentum_5 > 0.5

        # Get asset-class specific stop multiplier
        atr_mult = get_atr_multiplier(symbol)

        # CRYPTO: Only long on extreme oversold with reversal
        if is_crypto:
            if zscore < -1.5 and rsi < 30 and bullish_reversal and not falling_fast:
                confidence = min(0.75, 0.50 + abs(zscore) * 0.10)
                sl = close - atr * 1.5
                tp = close + atr * 1.5 * 2.0

                return Signal(
                    timestamp=row.name if hasattr(row, 'name') else datetime.now(),
                    symbol=symbol,
                    direction=1,
                    strategy=StrategyType.MEAN_REVERSION,
                    entry_price=close,
                    stop_loss=sl,
                    take_profit=tp,
                    confidence=confidence,
                    regime=regime,
                    reason="crypto_oversold_reversal",
                    expected_holding=5,
                    asset_class=get_asset_class(symbol)
                )
            return None  # No shorts for crypto

        # FOREX: Mean reversion on extreme RSI with reversal confirmation
        # LONG: Oversold bounce
        if rsi < 30 and zscore < -1.0 and bullish_reversal and not falling_fast:
            confidence = min(0.75, 0.50 + (30 - rsi) * 0.02 + abs(zscore) * 0.05)
            sl = close - atr * atr_mult
            tp = close + atr * atr_mult * 2.0

            return Signal(
                timestamp=row.name if hasattr(row, 'name') else datetime.now(),
                symbol=symbol,
                direction=1,
                strategy=StrategyType.MEAN_REVERSION,
                entry_price=close,
                stop_loss=sl,
                take_profit=tp,
                confidence=confidence,
                regime=regime,
                reason=f"oversold_bounce_rsi{rsi:.0f}",
                expected_holding=5,
                asset_class=get_asset_class(symbol)
            )

        # SHORT: Overbought fade
        if rsi > 70 and zscore > 1.0 and bearish_reversal and not rising_fast:
            confidence = min(0.75, 0.50 + (rsi - 70) * 0.02 + abs(zscore) * 0.05)
            sl = close + atr * atr_mult
            tp = close - atr * atr_mult * 2.0

            return Signal(
                timestamp=row.name if hasattr(row, 'name') else datetime.now(),
                symbol=symbol,
                direction=-1,
                strategy=StrategyType.MEAN_REVERSION,
                entry_price=close,
                stop_loss=sl,
                take_profit=tp,
                confidence=confidence,
                regime=regime,
                reason=f"overbought_fade_rsi{rsi:.0f}",
                expected_holding=5,
                asset_class=get_asset_class(symbol)
            )

        return None

    def check_breakout_signal(self, row: pd.Series, prev_row: pd.Series,
                               symbol: str, regime: Regime) -> Optional[Signal]:
        """
        BREAKOUT strategy: Enter on range expansion.
        MATCHES: strategies/multi_alpha_engine.py _breakout_strategy()
        """
        close = row['close']
        prev_close = prev_row['close']
        atr = row.get('atr', 0)

        if atr == 0:
            return None

        is_crypto = self._is_crypto(symbol)

        # Range high/low (10-bar)
        range_high = row.get('range_high_10', close)
        range_low = row.get('range_low_10', close)
        range_size = (range_high - range_low) / range_low * 100 if range_low > 0 else 0

        # Macro trend
        ema50 = row.get('ema50', close)
        ema50_slope = row.get('ema50_slope', 0)
        macro_bullish = close > ema50 and ema50_slope > 0
        macro_bearish = close < ema50 and ema50_slope < 0

        momentum_5 = row.get('momentum_5', 0)

        # Get asset-class specific stop multiplier
        atr_mult = get_atr_multiplier(symbol)

        # LONG breakout
        if close > range_high and prev_close <= range_high:
            if macro_bearish:
                return None  # Don't buy breakouts in downtrend

            confidence = 0.55
            if momentum_5 > 1.0:
                confidence += 0.08
            if macro_bullish:
                confidence += 0.05

            confidence = min(0.80, confidence)
            sl = close - atr * 1.5
            tp = close + atr * 1.5 * 2.0

            return Signal(
                timestamp=row.name if hasattr(row, 'name') else datetime.now(),
                symbol=symbol,
                direction=1,
                strategy=StrategyType.BREAKOUT,
                entry_price=close,
                stop_loss=sl,
                take_profit=tp,
                confidence=confidence,
                regime=regime,
                reason="range_breakout_long",
                expected_holding=12,
                asset_class=get_asset_class(symbol)
            )

        # SHORT breakdown
        if close < range_low and prev_close >= range_low:
            if is_crypto:
                return None  # Never short crypto
            if macro_bullish:
                return None  # Don't short breakdowns in uptrend

            confidence = 0.55
            if momentum_5 < -1.0:
                confidence += 0.08
            if macro_bearish:
                confidence += 0.05

            confidence = min(0.80, confidence)
            sl = close + atr * 1.5
            tp = close - atr * 1.5 * 2.0

            return Signal(
                timestamp=row.name if hasattr(row, 'name') else datetime.now(),
                symbol=symbol,
                direction=-1,
                strategy=StrategyType.BREAKOUT,
                entry_price=close,
                stop_loss=sl,
                take_profit=tp,
                confidence=confidence,
                regime=regime,
                reason="range_breakdown_short",
                expected_holding=12,
                asset_class=get_asset_class(symbol)
            )

        return None

    def check_lead_lag_signal(self, row: pd.Series, symbol: str,
                               related_data: Dict[str, pd.DataFrame],
                               regime: Regime) -> Optional[Signal]:
        """
        LEAD-LAG strategy: Trade correlation divergences.
        MATCHES: strategies/multi_alpha_engine.py _lead_lag_strategy()
        """
        # Define lead-lag relationships
        relationships = {
            'BTCUSD': ['ETHUSD'],
            'EURUSD': ['GBPUSD'],
            'NAS100': ['SPX500', 'US30'],
        }

        clean_symbol = symbol.upper().replace('.X', '').replace('.x', '').replace('.R', '').replace('.r', '')

        # Get leaders for this symbol
        leaders = []
        for leader, followers in relationships.items():
            if clean_symbol in followers:
                leaders.append(leader)

        if not leaders:
            return None

        close = row['close']
        timestamp = row.name if hasattr(row, 'name') else datetime.now()
        atr = row.get('atr', 0)

        if atr == 0:
            return None

        is_crypto = self._is_crypto(symbol)

        for leader in leaders:
            # Try to get leader data
            leader_df = None
            for key in [leader, leader + '.x', leader.lower()]:
                if key in related_data:
                    leader_df = related_data[key]
                    break

            if leader_df is None:
                continue

            # Get leader price at same timestamp
            try:
                leader_row = leader_df.loc[timestamp]
                leader_close = leader_row['close']
            except (KeyError, TypeError):
                continue

            # Calculate returns (approximate 5-bar look-back)
            try:
                leader_close_5 = leader_df.iloc[-6]['close'] if len(leader_df) > 6 else leader_close
                follower_close_5 = row.get('close', close)  # Would need historical
            except:
                continue

            # This is simplified - in real backtest we'd need proper historical lookback
            # For now, use momentum_5 as proxy
            leader_ret_5 = (leader_close - leader_close_5) / leader_close_5 * 100 if leader_close_5 > 0 else 0
            follower_ret_5 = row.get('momentum_5', 0)

            lag = leader_ret_5 - follower_ret_5

            # LONG: Leader up more than follower
            if lag > 1.0:
                confidence = min(0.65, 0.5 + lag * 0.05)
                sl = close - atr * 1.0
                tp = close + atr * 1.0 * 2.0

                return Signal(
                    timestamp=timestamp,
                    symbol=symbol,
                    direction=1,
                    strategy=StrategyType.LEAD_LAG,
                    entry_price=close,
                    stop_loss=sl,
                    take_profit=tp,
                    confidence=confidence,
                    regime=regime,
                    reason=f"lead_lag_catch_up_{leader}",
                    expected_holding=5,
                    asset_class=get_asset_class(symbol)
                )

            # SHORT: Leader down more than follower
            if lag < -1.0 and not is_crypto:
                confidence = min(0.65, 0.5 + abs(lag) * 0.05)
                sl = close + atr * 1.0
                tp = close - atr * 1.0 * 2.0

                return Signal(
                    timestamp=timestamp,
                    symbol=symbol,
                    direction=-1,
                    strategy=StrategyType.LEAD_LAG,
                    entry_price=close,
                    stop_loss=sl,
                    take_profit=tp,
                    confidence=confidence,
                    regime=regime,
                    reason=f"lead_lag_catch_down_{leader}",
                    expected_holding=5,
                    asset_class=get_asset_class(symbol)
                )

        return None

    def is_valid_session(self, row: pd.Series, symbol: str) -> Tuple[bool, str, float]:
        """
        Check if current bar is in valid trading session.
        Returns (is_valid, session_type, confidence_multiplier)
        """
        is_tradeable = row.get('is_tradeable_session', True)
        session_type = row.get('session_type', 'unknown')
        conf_mult = row.get('session_confidence_multiplier', 1.0)

        return is_tradeable, session_type, conf_mult

    def generate_signals_for_symbol(self, df: pd.DataFrame, symbol: str,
                                     related_data: Optional[Dict[str, pd.DataFrame]] = None) -> List[Signal]:
        """
        Generate all signals for a single symbol.

        Args:
            df: DataFrame with OHLCV + indicators
            symbol: Trading symbol
            related_data: Data for related symbols (for lead-lag)

        Returns:
            List of Signal objects
        """
        signals = []

        if len(df) < 60:  # Need minimum warmup
            return signals

        for i in range(55, len(df)):
            row = df.iloc[i]
            prev_row = df.iloc[i - 1]

            # Check session filter
            is_valid, session, conf_mult = self.is_valid_session(row, symbol)
            if not is_valid:
                continue

            # Detect regime
            regime, regime_info = self.detect_regime(row, symbol)

            if not regime_info['tradeable']:
                continue

            # Check each strategy based on regime
            signal = None

            # Mean reversion - always active (matching live)
            if regime == Regime.RANGING:
                signal = self.check_mean_reversion_signal(row, prev_row, symbol, regime)

            # Other strategies only if enabled
            if self.enable_all_strategies and signal is None:
                # Trend in trending markets
                if regime in [Regime.STRONG_TREND_UP, Regime.STRONG_TREND_DOWN,
                             Regime.TRENDING_UP, Regime.TRENDING_DOWN]:
                    signal = self.check_trend_signal(row, prev_row, symbol, regime)

                # Breakout in any regime
                if signal is None:
                    signal = self.check_breakout_signal(row, prev_row, symbol, regime)

                # Lead-lag if data available
                if signal is None and related_data:
                    signal = self.check_lead_lag_signal(row, symbol, related_data, regime)

            if signal:
                # Apply session confidence multiplier
                signal.confidence *= conf_mult
                if signal.confidence >= 0.40:  # Minimum threshold
                    signals.append(signal)
                    self.signal_counts[signal.strategy] += 1

        return signals

    def generate_signals(self, data: Dict[str, pd.DataFrame],
                          related_data: Optional[Dict[str, pd.DataFrame]] = None) -> List[Signal]:
        """
        Generate all signals for backtest period across all symbols.

        Args:
            data: Dictionary mapping symbol to DataFrame
            related_data: Optional related data for lead-lag

        Returns:
            List of all Signal objects, sorted by timestamp
        """
        all_signals = []

        for symbol, df in data.items():
            logger.info(f"Generating signals for {symbol}...")
            signals = self.generate_signals_for_symbol(df, symbol, related_data or data)
            all_signals.extend(signals)
            logger.info(f"  {symbol}: {len(signals)} signals")

        # Sort by timestamp
        all_signals.sort(key=lambda s: s.timestamp)

        logger.info(f"Total signals generated: {len(all_signals)}")
        logger.info(f"Signal counts by strategy: {self.get_signal_stats()}")

        return all_signals

    def get_signal_stats(self) -> Dict[str, int]:
        """Get signal counts by strategy."""
        return {s.value: self.signal_counts[s] for s in StrategyType}

    def reset_counts(self):
        """Reset signal counts."""
        self.signal_counts = {s: 0 for s in StrategyType}


if __name__ == "__main__":
    # Test the backtest engine
    logging.basicConfig(level=logging.INFO)

    from data_loader import BacktestDataLoader

    loader = BacktestDataLoader("../../data/m5")
    data = loader.load_all(start_date="2024-01-01", end_date="2024-06-30")

    if data:
        engine = MultiAlphaBacktest(enable_all_strategies=True)
        signals = engine.generate_signals(data)

        print(f"\nGenerated {len(signals)} total signals")
        print(f"By strategy: {engine.get_signal_stats()}")

        # Show sample signals
        if signals:
            print("\nSample signals:")
            for sig in signals[:5]:
                print(f"  {sig.timestamp} {sig.symbol} {sig.direction} "
                      f"({sig.strategy.value}) conf={sig.confidence:.2f}")
    else:
        print("No data loaded")
