"""
Enhanced Multi-Timeframe Feature Engineering
============================================

133 total features across 7 timeframes for production ML training.

Tradeable TFs (M5, M15, H1, H4, D1): 25 features each = 125 features
Context TFs (M1, W1): 4 features each = 8 features
Total: 133 features

All features are bounded for stable ML training.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict

logger = logging.getLogger(__name__)

TRADEABLE_TIMEFRAMES = ['M5', 'M15', 'H1', 'H4', 'D1']  # Full features (25 each)
CONTEXT_TIMEFRAMES = ['M1', 'W1']  # Light features (4 each)

CORE_FEATURES = [
    # Trend (5)
    'ema_fast',        # EMA8 distance from price (%)
    'ema_slow',        # EMA21 distance from price (%)
    'ema_trend',       # EMA50 distance from price (%)
    'ema_cross',       # EMA8 vs EMA21 (1=bull, 0=bear)
    'trend_strength',  # (EMA8-EMA21)/price * 100

    # MACD (3)
    'macd',            # MACD line (normalized)
    'macd_signal',     # Signal line (normalized)
    'macd_hist',       # Histogram (normalized)

    # Oscillators (4)
    'rsi',             # RSI 0-1
    'stoch_k',         # Stochastic %K 0-1
    'stoch_d',         # Stochastic %D 0-1
    'cci',             # CCI normalized

    # Bollinger (4)
    'bb_upper',        # Distance to upper band (ATR units)
    'bb_middle',       # Distance to middle band (ATR units)
    'bb_lower',        # Distance to lower band (ATR units)
    'bb_width',        # Band width (% of price)

    # Volatility (3)
    'atr',             # ATR as % of price
    'volatility',      # Rolling std as % of price
    'vol_regime',      # Current vol / avg vol

    # Volume (2)
    'obv',             # OBV pct change
    'volume_ratio',    # Volume / Volume SMA

    # Momentum (3)
    'momentum_5',      # 5-period ROC
    'momentum_10',     # 10-period ROC
    'momentum_20',     # 20-period ROC

    # Price Position (1)
    'bar_position',    # Where is price in recent range (0-1)
]
# 25 features per tradeable timeframe


class EnhancedFeatureEngineer:
    """Multi-timeframe feature engineering for ML models."""

    def engineer_features_mtf(
        self,
        data: dict,  # {'M1': df, 'M5': df, 'M15': df, 'H1': df, 'H4': df, 'D1': df, 'W1': df}
        primary_tf: str = 'H1',  # Timeframe to align all features to
    ) -> pd.DataFrame:
        """
        Generate 133 features across all timeframes.

        Tradeable TFs (M5, M15, H1, H4, D1): 25 features each = 125
        Context TFs (M1, W1): 4 features each = 8
        Total: 133 features
        """
        try:
            primary_df = data[primary_tf].copy()

            # Ensure time column exists and set as index for proper alignment
            if 'time' not in primary_df.columns:
                raise ValueError("primary_df must have 'time' column")

            primary_times = primary_df['time']
            primary_df = primary_df.set_index('time')

            features = pd.DataFrame(index=primary_df.index)

            # Full features for tradeable timeframes
            for tf in ['M5', 'M15', 'H1', 'H4', 'D1']:
                if tf not in data or data[tf] is None or len(data[tf]) < 50:
                    # Fill with zeros if missing
                    for feat in CORE_FEATURES:
                        features[f'{tf.lower()}_{feat}'] = 0.0
                    continue

                try:
                    tf_df = data[tf].copy()
                    tf_df = tf_df.set_index('time')
                    prefix = tf.lower()

                    # Compute all 25 features for this timeframe
                    tf_features = self._compute_core_features(tf_df)

                    # Align to primary timeframe by time index
                    for feat_name, feat_values in tf_features.items():
                        # Reindex to primary timeframe, forward fill, then fill remaining NaN with 0
                        aligned = feat_values.reindex(primary_df.index, method='ffill').fillna(0)
                        features[f'{prefix}_{feat_name}'] = aligned.values
                except Exception as e:
                    logger.warning(f"Feature computation failed for {tf}: {e}")
                    for feat in CORE_FEATURES:
                        features[f'{tf.lower()}_{feat}'] = 0.0

            # Light features for context timeframes
            for tf in ['M1', 'W1']:
                if tf not in data or data[tf] is None or len(data[tf]) < 20:
                    for feat in ['momentum', 'volatility', 'trend', 'rsi']:
                        features[f'{tf.lower()}_{feat}'] = 0.0
                    continue

                try:
                    tf_df = data[tf].copy()
                    tf_df = tf_df.set_index('time')
                    prefix = tf.lower()

                    # 4 context features
                    features[f'{prefix}_momentum'] = self._compute_context_momentum(tf_df, primary_df.index)
                    features[f'{prefix}_volatility'] = self._compute_context_volatility(tf_df, primary_df.index)
                    features[f'{prefix}_trend'] = self._compute_context_trend(tf_df, primary_df.index)
                    features[f'{prefix}_rsi'] = self._compute_context_rsi(tf_df, primary_df.index)
                except Exception as e:
                    logger.warning(f"Context feature computation failed for {tf}: {e}")
                    for feat in ['momentum', 'volatility', 'trend', 'rsi']:
                        features[f'{tf.lower()}_{feat}'] = 0.0

            # Reset index and add time back
            features = features.reset_index(drop=True)  # Drop the datetime index
            features['time'] = primary_times.values

            n_features = len([c for c in features.columns if c != 'time'])
            logger.debug(f"Feature engineering complete: {n_features} features")

            return features

        except Exception as e:
            logger.error(f"Feature engineering failed: {e}", exc_info=True)
            raise

    def _compute_context_momentum(self, tf_df: pd.DataFrame, target_index) -> np.ndarray:
        """Compute momentum for context timeframe."""
        momentum = (tf_df['close'].pct_change(5) * 100).clip(-5, 5)
        return momentum.reindex(target_index, method='ffill').fillna(0).values

    def _compute_context_volatility(self, tf_df: pd.DataFrame, target_index) -> np.ndarray:
        """Compute volatility for context timeframe."""
        vol = (tf_df['close'].pct_change().rolling(20).std() * 100).clip(0, 5)
        return vol.reindex(target_index, method='ffill').fillna(0.5).values

    def _compute_context_trend(self, tf_df: pd.DataFrame, target_index) -> np.ndarray:
        """Compute trend for context timeframe."""
        ema8 = tf_df['close'].ewm(span=8).mean()
        ema21 = tf_df['close'].ewm(span=21).mean()
        trend = ((ema8 - ema21) / tf_df['close'] * 100).clip(-5, 5)
        return trend.reindex(target_index, method='ffill').fillna(0).values

    def _compute_context_rsi(self, tf_df: pd.DataFrame, target_index) -> np.ndarray:
        """Compute RSI for context timeframe."""
        delta = tf_df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, 1e-10)
        rsi = (100 - (100 / (1 + rs))) / 100  # Normalize to 0-1
        return rsi.reindex(target_index, method='ffill').fillna(0.5).values

    def _compute_core_features(self, df: pd.DataFrame) -> dict:
        """Compute all 25 core features for a single timeframe."""
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['tick_volume'] if 'tick_volume' in df.columns else df.get('volume', pd.Series(1, index=df.index))

        features = {}

        # EMAs
        ema8 = close.ewm(span=8).mean()
        ema21 = close.ewm(span=21).mean()
        ema50 = close.ewm(span=50).mean()

        features['ema_fast'] = ((close - ema8) / close * 100).clip(-5, 5)
        features['ema_slow'] = ((close - ema21) / close * 100).clip(-5, 5)
        features['ema_trend'] = ((close - ema50) / close * 100).clip(-10, 10)
        features['ema_cross'] = (ema8 > ema21).astype(float)
        features['trend_strength'] = ((ema8 - ema21) / close * 100).clip(-5, 5)

        # MACD
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        macd_line = ((ema12 - ema26) / close * 100).clip(-3, 3)
        macd_signal = macd_line.ewm(span=9).mean().clip(-3, 3)
        features['macd'] = macd_line
        features['macd_signal'] = macd_signal
        features['macd_hist'] = (macd_line - macd_signal).clip(-2, 2)

        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, 1e-10)
        features['rsi'] = (100 - (100 / (1 + rs))) / 100  # 0-1

        # Stochastic
        low14 = low.rolling(14).min()
        high14 = high.rolling(14).max()
        features['stoch_k'] = ((close - low14) / (high14 - low14 + 1e-10)).clip(0, 1)
        features['stoch_d'] = features['stoch_k'].rolling(3).mean()

        # CCI
        tp = (high + low + close) / 3
        tp_sma = tp.rolling(20).mean()
        tp_mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean())
        features['cci'] = ((tp - tp_sma) / (0.015 * tp_mad + 1e-10) / 100).clip(-3, 3)

        # ATR
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        atr_safe = atr.replace(0, 1e-10).fillna(1e-10)  # Prevent division by zero
        features['atr'] = (atr / close * 100).clip(0, 10)

        # Bollinger Bands
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        features['bb_upper'] = ((close - (bb_mid + 2*bb_std)) / atr_safe).clip(-5, 5)
        features['bb_middle'] = ((close - bb_mid) / atr_safe).clip(-5, 5)
        features['bb_lower'] = ((close - (bb_mid - 2*bb_std)) / atr_safe).clip(-5, 5)
        features['bb_width'] = (4 * bb_std / close * 100).clip(0, 10)

        # Volatility
        features['volatility'] = (close.pct_change().rolling(20).std() * 100).clip(0, 5)
        atr_rolling_mean = atr.rolling(50).mean().replace(0, 1e-10).fillna(atr)
        features['vol_regime'] = (atr / atr_rolling_mean).clip(0.2, 3).fillna(1.0)

        # OBV
        obv_raw = (volume * np.sign(close.diff())).cumsum()
        features['obv'] = (obv_raw.pct_change(20).fillna(0) * 100).clip(-5, 5)

        # Volume ratio
        features['volume_ratio'] = (volume / volume.rolling(50).mean().replace(0, 1e-10)).clip(0, 5)

        # Momentum
        features['momentum_5'] = (close.pct_change(5) * 100).clip(-5, 5)
        features['momentum_10'] = (close.pct_change(10) * 100).clip(-5, 5)
        features['momentum_20'] = (close.pct_change(20) * 100).clip(-5, 5)

        # Bar position
        high20 = high.rolling(20).max()
        low20 = low.rolling(20).min()
        features['bar_position'] = ((close - low20) / (high20 - low20 + 1e-10)).clip(0, 1)

        return features
