# signals/generator.py
"""
High-Frequency Multi-Alpha Signal Generator.

Key insight: Generate MORE signals, not fewer.
Each signal is smaller, but many compound to high returns.

Uses MultiAlphaEngine with 4 strategies:
- Trend Following
- Mean Reversion
- Breakout
- Lead-Lag

Target: 150-200 trades/year per symbol with 52% win rate and 2:1 R:R
"""

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd

from strategies.multi_alpha_engine import MultiAlphaEngine, CombinedSignal
from config.trading_params import get_params

# Debug mode - check dynamically since env var may be set after import
import sys
def _is_debug_signals():
    return os.environ.get('DEBUG_SIGNALS', '0') == '1'

# ML Signal Adapter - optional, gracefully degrades if models not trained
try:
    from signals.ml_signal_adapter import MLSignalAdapter
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

# Enhanced Feature Engineering - optional, gracefully degrades
try:
    from data.enhanced_feature_engineer import EnhancedFeatureEngineer
    ENHANCED_FEATURES_AVAILABLE = True
except ImportError:
    ENHANCED_FEATURES_AVAILABLE = False


logger = logging.getLogger(__name__)


@dataclass
class TradingSignal:
    """Complete trading signal with all relevant information."""
    symbol: str = ""
    action: str = "neutral"  # "long", "short", "neutral"
    direction: float = 0.0  # -1 to 1
    confidence: float = 0.0  # 0 to 1
    position_scalar: float = 1.0  # 0 to 1 (from multi-alpha)

    # Risk parameters - FAST SCALPING (0.5 TP / 1.5 SL + trailing protection)
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    stop_loss_atr_mult: float = 1.5
    take_profit_atr_mult: float = 0.5

    # Context
    regime: str = "multi_alpha"
    entry_reason: str = ""
    model_agreement: float = 1.0

    # Strategy info
    strategies_agreeing: List[str] = field(default_factory=list)
    primary_strategy: str = "none"
    expected_holding: int = 0

    # Metadata
    timestamp: datetime = field(default_factory=datetime.now)
    contributing_models: List[str] = field(default_factory=list)

    # Market data
    current_price: float = 0.0
    atr: float = 0.0

    # Trend info (for trend filtering)
    trend_direction: str = "neutral"  # "bullish", "bearish", "neutral"
    trend_strength: float = 0.0  # 0 to 1
    higher_tf_aligned: bool = True  # Whether signal aligns with higher timeframe trend

    # Filtering info (for tracking blocked signals)
    filter_reason: str = ""  # Why signal was filtered/blocked (if any)

    def get_stop_loss(self, entry_price: float, is_long: bool = True) -> float:
        """
        Calculate stop loss price.

        Args:
            entry_price: Entry price for the trade
            is_long: True for long position, False for short

        Returns:
            Stop loss price
        """
        # Use pre-calculated SL if available
        if self.stop_loss is not None:
            return self.stop_loss

        # Calculate from ATR multiplier
        atr_value = self.atr if self.atr > 0 else entry_price * 0.01  # Default 1% if no ATR
        sl_distance = atr_value * self.stop_loss_atr_mult

        if is_long:
            return entry_price - sl_distance
        else:
            return entry_price + sl_distance

    def get_take_profit(self, entry_price: float, is_long: bool = True) -> float:
        """
        Calculate take profit price.

        Args:
            entry_price: Entry price for the trade
            is_long: True for long position, False for short

        Returns:
            Take profit price
        """
        # Use pre-calculated TP if available
        if self.take_profit is not None:
            return self.take_profit

        # Calculate from ATR multiplier
        atr_value = self.atr if self.atr > 0 else entry_price * 0.01  # Default 1% if no ATR
        tp_distance = atr_value * self.take_profit_atr_mult

        if is_long:
            return entry_price + tp_distance
        else:
            return entry_price - tp_distance


class SignalGenerator:
    """
    High-frequency multi-alpha signal generator.

    Key change: Generate MORE signals, not fewer.
    Each signal is smaller, but many compound to high returns.
    """

    def __init__(
        self,
        min_confidence: float = 0.40,
        use_ml: bool = True,
        ml_mode: str = 'filter',
        ml_confidence_threshold: float = 0.5,
        use_enhanced_features: bool = True
    ):
        """
        Initialize signal generator.

        Args:
            min_confidence: Minimum confidence for a signal (default 0.40)
            use_ml: Whether to use ML models if available
            ml_mode: ML operating mode ('filter', 'confirm', 'replace')
            ml_confidence_threshold: Minimum ML confidence to act
            use_enhanced_features: Whether to use wavelet-enhanced features
        """
        self.multi_alpha = MultiAlphaEngine()
        self.related_data_cache: Dict[str, pd.DataFrame] = {}
        self.min_confidence = min_confidence

        # Track signal counts for monitoring
        self.signal_counts = {
            "long": 0,
            "short": 0,
            "neutral": 0
        }

        # Debug tracking - detailed breakdown of why signals are neutral
        self._debug_total_evals = 0
        self._debug_neutral_reasons = {
            "multi_alpha_neutral": 0,
            "multi_alpha_low_direction": 0,
            "multi_alpha_low_confidence": 0,
            "ml_veto": 0,
            "actionable": 0,
        }
        self._debug_direction_history = []
        self._debug_confidence_history = []

        # Enhanced Feature Engineer - optional, uses wavelet decomposition
        self.feature_engineer = None
        self.use_enhanced_features = use_enhanced_features

        if use_enhanced_features and ENHANCED_FEATURES_AVAILABLE:
            try:
                self.feature_engineer = EnhancedFeatureEngineer()
                logger.info("Enhanced feature engineering enabled (wavelet decomposition)")
            except Exception as e:
                logger.warning(f"Failed to initialize enhanced features: {e}")
                self.feature_engineer = None

        # ML Signal Adapter - optional enhancement
        self.ml_adapter = None
        self.use_ml = use_ml

        if use_ml and ML_AVAILABLE:
            try:
                self.ml_adapter = MLSignalAdapter()
                if hasattr(self.ml_adapter, 'mamba') and self.ml_adapter.mamba is not None:
                    logger.info("ML adapter initialized")
                else:
                    logger.info("ML adapter loaded but models not available")
            except Exception as e:
                logger.warning(f"Failed to initialize ML adapter: {e}")
                self.ml_adapter = None

    def generate_signal(
        self,
        df: pd.DataFrame,
        symbol: str,
        related_data: Dict[str, pd.DataFrame] = None,
        calibration: Any = None
    ) -> TradingSignal:
        """
        Generate multi-alpha signal.

        Args:
            df: OHLCV DataFrame
            symbol: Trading symbol
            related_data: Data for related symbols (for lead-lag strategy)
            calibration: Optional calibration (ignored, for compatibility)

        Returns:
            TradingSignal with action, confidence, and risk parameters
        """
        # Get asset-specific parameters
        params = get_params(symbol)
        self._debug_total_evals += 1

        logger.debug(f"[{symbol}] Generating signal...")

        if len(df) < 50:
            logger.debug(f"[{symbol}] SKIPPED: Insufficient data ({len(df)} bars, need 50)")
            return TradingSignal(
                symbol=symbol,
                action="neutral",
                entry_reason="insufficient_data"
            )

        # Use cached related data if none provided
        data_for_leadlag = related_data or self.related_data_cache

        # Generate combined signal from all strategies (used as backup/confirmation)
        combined = self.multi_alpha.generate_signals(
            df,
            symbol,
            data_for_leadlag
        )

        # Calculate ATR and current price for the signal
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        current_price = close[-1]
        atr = self._calculate_atr(high, low, close, 14)

        # Debug tracking: store direction and confidence for analysis
        self._debug_direction_history.append(combined.direction)
        self._debug_confidence_history.append(combined.confidence)
        if len(self._debug_direction_history) > 200:
            self._debug_direction_history = self._debug_direction_history[-200:]
            self._debug_confidence_history = self._debug_confidence_history[-200:]

        # Track signal counts
        self.signal_counts[combined.action] += 1

        # =========================================================================
        # SCALPING MODE: ML is the PRIMARY signal source
        # =========================================================================
        # Try ML prediction first - it's the primary signal generator for scalping
        ml_signal = None
        if self.ml_adapter is not None and hasattr(self.ml_adapter, 'mamba') and self.ml_adapter.mamba is not None:
            try:
                # Prepare multi-timeframe data for ML
                features = self._prepare_ml_features(df)
                if features is not None:
                    logger.debug(f"[{symbol}] Getting ML prediction...")
                    ml_prediction = self.ml_adapter.get_prediction(symbol, features, timeframe='M5')

                    # ML signal with confidence >= 0.55 becomes primary signal
                    if ml_prediction.confidence >= 0.55 and ml_prediction.direction != 0:
                        action = "long" if ml_prediction.direction > 0 else "short"
                        ml_signal = TradingSignal(
                            symbol=symbol,
                            action=action,
                            direction=float(ml_prediction.direction),
                            confidence=ml_prediction.confidence,
                            position_scalar=1.0,
                            entry_reason=f"ml_scalp_{self.ml_adapter.get_regime_name(ml_prediction.regime)}",
                            current_price=current_price,
                            atr=atr,
                            regime=ml_prediction.regime,
                            ml_confidence=ml_prediction.confidence,
                            ml_direction=ml_prediction.direction,
                            ml_regime=ml_prediction.regime
                        )
                        self._debug_neutral_reasons["actionable"] += 1
                        logger.info(f"[{symbol}] SIGNAL: {action.upper()} @ conf={ml_prediction.confidence:.2f}, regime={ml_prediction.regime}")
                        return ml_signal
                    else:
                        # ML confidence too low or neutral
                        if ml_prediction.direction == 0:
                            logger.debug(f"[{symbol}] SKIPPED: ML neutral prediction")
                            self._debug_neutral_reasons["ml_neutral"] += 1
                        else:
                            logger.debug(f"[{symbol}] SKIPPED: ML confidence too low ({ml_prediction.confidence:.2f} < 0.55)")
                            self._debug_neutral_reasons["ml_low_confidence"] += 1
            except Exception as e:
                logger.warning(f"[{symbol}] ML prediction failed, falling back to rule-based: {e}")

        # =========================================================================
        # FALLBACK: Use rule-based signals if ML unavailable or no signal
        # =========================================================================
        if combined.action == "neutral":
            # Debug: determine WHY it's neutral
            if abs(combined.direction) < 0.15:
                self._debug_neutral_reasons["multi_alpha_low_direction"] += 1
                logger.debug(f"[{symbol}] SKIPPED: Direction too weak ({combined.direction:+.3f}, need ±0.15)")
            elif combined.confidence < 0.40:
                self._debug_neutral_reasons["multi_alpha_low_confidence"] += 1
                logger.debug(f"[{symbol}] SKIPPED: Confidence too low ({combined.confidence:.2f} < 0.40)")
            else:
                self._debug_neutral_reasons["multi_alpha_neutral"] += 1
                logger.debug(f"[{symbol}] SKIPPED: Neutral prediction")

            # Debug logging every 50 evaluations (and first eval)
            if _is_debug_signals() and (self._debug_total_evals == 1 or self._debug_total_evals % 50 == 0):
                self._print_debug_summary(symbol, combined, None)

            return TradingSignal(
                symbol=symbol,
                action="neutral",
                confidence=0.0,
                entry_reason="no_signal",
                current_price=current_price,
                atr=atr
            )

        # Create base signal from rule-based strategies (fallback)
        signal = TradingSignal(
            symbol=symbol,
            action=combined.action,
            direction=combined.direction,
            confidence=combined.confidence,
            position_scalar=combined.position_size,
            stop_loss=combined.stop_loss,
            take_profit=combined.take_profit,
            entry_reason=combined.entry_reason,
            strategies_agreeing=combined.strategies_agreeing,
            primary_strategy=combined.primary_strategy,
            expected_holding=combined.expected_holding,
            current_price=current_price,
            atr=atr,
            contributing_models=combined.strategies_agreeing
        )

        # Track actionable signals
        if signal.action != "neutral":
            self._debug_neutral_reasons["actionable"] += 1
            logger.info(f"[{symbol}] SIGNAL: {signal.action.upper()} with confidence {signal.confidence:.2f}")

        # Debug logging every 50 evaluations, first eval, or on actionable signals
        if _is_debug_signals():
            if self._debug_total_evals == 1 or self._debug_total_evals % 50 == 0 or signal.action != "neutral":
                self._print_debug_summary(symbol, combined, signal)

        return signal

    def _print_debug_summary(self, symbol: str, combined: CombinedSignal, signal: Optional[TradingSignal]):
        """Print debug summary of signal generation."""
        print("\n" + "=" * 70)
        print(f"SIGNAL DEBUG - Eval #{self._debug_total_evals} - {symbol}")
        print("=" * 70)

        # Multi-alpha output
        print(f"\nMulti-Alpha Output:")
        print(f"  Action:     {combined.action}")
        print(f"  Direction:  {combined.direction:+.4f} (threshold: ±0.15)")
        print(f"  Confidence: {combined.confidence:.4f} (threshold: 0.40)")
        print(f"  Strategies: {combined.strategies_agreeing}")
        print(f"  Entry:      {combined.entry_reason}")

        # ML adapter info
        if signal is not None and hasattr(signal, 'ml_confidence'):
            print(f"\nML Adapter Output:")
            print(f"  ML Direction:   {getattr(signal, 'ml_direction', 'N/A')}")
            print(f"  ML Confidence:  {getattr(signal, 'ml_confidence', 'N/A')}")
            print(f"  ML Regime:      {getattr(signal, 'ml_regime', 'N/A')}")
            print(f"  ML Agreement:   {getattr(signal, 'ml_agreement', 'N/A')}")

        # Final result
        final_action = signal.action if signal else combined.action
        print(f"\nFinal Result: {final_action.upper()}")

        # Summary statistics
        print(f"\n--- Cumulative Stats (last {len(self._debug_direction_history)} evals) ---")
        if self._debug_direction_history:
            dirs = np.array(self._debug_direction_history)
            confs = np.array(self._debug_confidence_history)
            print(f"  Direction:  min={dirs.min():+.3f}, max={dirs.max():+.3f}, mean={dirs.mean():+.3f}")
            print(f"  Confidence: min={confs.min():.3f}, max={confs.max():.3f}, mean={confs.mean():.3f}")
            print(f"  |Dir| >= 0.15: {(np.abs(dirs) >= 0.15).sum()}/{len(dirs)} ({100*(np.abs(dirs) >= 0.15).mean():.1f}%)")
            print(f"  Conf >= 0.40:  {(confs >= 0.40).sum()}/{len(confs)} ({100*(confs >= 0.40).mean():.1f}%)")

        print(f"\n--- Neutral Reason Breakdown ---")
        total = sum(self._debug_neutral_reasons.values())
        for reason, count in self._debug_neutral_reasons.items():
            pct = (count / total * 100) if total > 0 else 0
            print(f"  {reason:<30}: {count:>5} ({pct:>5.1f}%)")

        print("=" * 70 + "\n")
        sys.stdout.flush()  # Ensure output appears immediately

    def get_debug_stats(self) -> Dict[str, Any]:
        """Get debug statistics for signal generation."""
        stats = {
            "total_evaluations": self._debug_total_evals,
            "neutral_reasons": self._debug_neutral_reasons.copy(),
            "signal_counts": self.signal_counts.copy(),
        }

        if self._debug_direction_history:
            dirs = np.array(self._debug_direction_history)
            confs = np.array(self._debug_confidence_history)
            stats["direction_stats"] = {
                "min": float(dirs.min()),
                "max": float(dirs.max()),
                "mean": float(dirs.mean()),
                "std": float(dirs.std()),
                "pct_above_threshold": float((np.abs(dirs) >= 0.15).mean() * 100),
            }
            stats["confidence_stats"] = {
                "min": float(confs.min()),
                "max": float(confs.max()),
                "mean": float(confs.mean()),
                "std": float(confs.std()),
                "pct_above_threshold": float((confs >= 0.40).mean() * 100),
            }

        return stats

    def _prepare_ml_features(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Prepare features for ML models from OHLCV data.

        Uses EnhancedFeatureEngineer with wavelet decomposition when available,
        otherwise falls back to basic features.

        Returns:
            Feature array suitable for LSTM/Transformer (sequence_length, n_features)
        """
        if len(df) < 50:
            return None

        try:
            # Use EnhancedFeatureEngineer if available (includes wavelet decomposition)
            if self.feature_engineer is not None:
                df_features = self.feature_engineer.engineer_features(df.copy())
                if len(df_features) >= 50:
                    # Get feature columns only
                    feature_names = self.feature_engineer.get_feature_names()
                    feature_matrix = df_features[feature_names].tail(50).values
                    # Handle NaN/Inf
                    feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=0.0, neginf=0.0)
                    return feature_matrix

            # Fallback: Basic features if enhanced not available
            return self._prepare_basic_features(df)

        except Exception as e:
            logger.debug(f"Enhanced feature preparation failed: {e}, falling back to basic")
            return self._prepare_basic_features(df)

    def _prepare_basic_features(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Prepare basic features for ML models (fallback when enhanced not available).

        Returns:
            Feature array with 5 basic features
        """
        try:
            # Use last 50 bars
            df_recent = df.tail(50).copy()

            # Calculate features
            close = df_recent['close'].values
            high = df_recent['high'].values
            low = df_recent['low'].values

            features = []

            # Returns
            returns = np.diff(close) / close[:-1]
            returns = np.concatenate([[0], returns])
            features.append(returns)

            # Volatility (rolling std of returns)
            vol = pd.Series(returns).rolling(10, min_periods=1).std().values
            features.append(vol)

            # RSI
            delta = np.diff(close)
            gain = np.where(delta > 0, delta, 0)
            loss = np.where(delta < 0, -delta, 0)
            avg_gain = pd.Series(gain).rolling(14, min_periods=1).mean().values
            avg_loss = pd.Series(loss).rolling(14, min_periods=1).mean().values
            rs = avg_gain / (avg_loss + 1e-10)
            rsi = 100 - (100 / (1 + rs))
            rsi = np.concatenate([[50], rsi])  # Pad first value
            features.append(rsi / 100)  # Normalize to 0-1

            # Price momentum
            mom_10 = close / np.roll(close, 10) - 1
            mom_10[:10] = 0
            features.append(mom_10)

            # ATR percentage
            tr = np.maximum(high - low, np.abs(high - np.roll(close, 1)))
            tr = np.maximum(tr, np.abs(low - np.roll(close, 1)))
            atr = pd.Series(tr).rolling(14, min_periods=1).mean().values
            atr_pct = atr / close
            features.append(atr_pct)

            # Stack features
            feature_matrix = np.column_stack(features)

            # Handle NaN/Inf
            feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=0.0, neginf=0.0)

            return feature_matrix

        except Exception as e:
            logger.debug(f"Basic feature preparation failed: {e}")
            return None

    def update_related_data(self, symbol: str, df: pd.DataFrame):
        """Cache related symbol data for lead-lag strategy."""
        self.related_data_cache[symbol] = df

    def get_signal_stats(self) -> Dict[str, Any]:
        """Get signal generation statistics."""
        strategy_stats = self.multi_alpha.get_signal_stats()
        return {
            "signal_counts": self.signal_counts.copy(),
            "strategy_signals": strategy_stats
        }

    def reset_stats(self):
        """Reset all statistics."""
        self.signal_counts = {
            "long": 0,
            "short": 0,
            "neutral": 0
        }
        self.multi_alpha.reset_counts()

    def _calculate_atr(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        period: int = 14
    ) -> float:
        """Calculate Average True Range."""
        if len(high) < period + 1:
            return high[-1] - low[-1] if len(high) > 0 else 0.0

        tr_list = []
        for i in range(-period, 0):
            h_l = high[i] - low[i]
            h_pc = abs(high[i] - close[i-1]) if i > -period else h_l
            l_pc = abs(low[i] - close[i-1]) if i > -period else h_l
            tr_list.append(max(h_l, h_pc, l_pc))

        return np.mean(tr_list)

    # Legacy compatibility methods
    def get_blocked_stats(self) -> Dict[str, int]:
        """Get statistics on blocked signals (legacy compatibility)."""
        return {"no_signal": self.signal_counts["neutral"]}

    # Additional property for compatibility with old code
    @property
    def blocked_signals(self) -> Dict[str, int]:
        """Legacy compatibility for blocked_signals dict."""
        return {"no_signal": self.signal_counts["neutral"]}
