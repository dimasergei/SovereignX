"""
Enhanced Feature Engineering with Wavelet Decomposition
Upgrades from 35 handcrafted features to ~80 features including multi-resolution analysis.

This is Phase 1 of the cutting-edge ML upgrade path:
- Wavelet decomposition captures patterns at multiple time scales
- Statistical features for regime detection
- Microstructure features for order flow analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# Check for pywt availability
try:
    import pywt
    PYWT_AVAILABLE = True
except ImportError:
    PYWT_AVAILABLE = False
    logger.warning("pywt not installed - wavelet features disabled. Install with: pip install PyWavelets")


class EnhancedFeatureEngineer:
    """
    State-of-the-art feature engineering combining:
    1. Traditional technical indicators (35 features)
    2. Wavelet decomposition (30 features) - multi-resolution analysis
    3. Microstructure features (spread, volume profile)
    4. Statistical features (skew, kurtosis, hurst proxy)
    """

    def __init__(
        self,
        fast_period: int = 8,
        slow_period: int = 21,
        signal_period: int = 9,
        atr_period: int = 14,
        wavelet: str = 'db4',
        wavelet_levels: int = 5,  # 5 levels for 69 features (ML model compatibility)
    ):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.atr_period = atr_period
        self.wavelet = wavelet
        self.wavelet_levels = wavelet_levels
        self._feature_names = []

        logger.info(f"EnhancedFeatureEngineer initialized: wavelet={wavelet}, levels={wavelet_levels}")

    def engineer_features(self, df: pd.DataFrame, include_wavelet: bool = True) -> pd.DataFrame:
        """Generate all features from OHLCV data."""
        df = df.copy()

        # Ensure required columns exist
        required = ['open', 'high', 'low', 'close']
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        # 1. Price-based features
        df = self._add_price_features(df)

        # 2. Momentum indicators
        df = self._add_momentum_features(df)

        # 3. Volatility indicators
        df = self._add_volatility_features(df)

        # 4. Volume indicators
        df = self._add_volume_features(df)

        # 5. Wavelet decomposition features
        if include_wavelet and PYWT_AVAILABLE and len(df) >= 256:  # Need 256+ bars for 5-level decomposition
            df = self._add_wavelet_features(df)
        elif include_wavelet and not PYWT_AVAILABLE:
            logger.debug("Skipping wavelet features - pywt not available")

        # 6. Microstructure features
        df = self._add_microstructure_features(df)

        # 7. Statistical features
        df = self._add_statistical_features(df)

        # Drop NaN rows
        df = df.dropna()

        # Store feature names
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'tick_volume', 'time', 'spread', 'real_volume']
        self._feature_names = [c for c in df.columns if c not in exclude_cols]

        logger.debug(f"Generated {len(self._feature_names)} features, {len(df)} rows")

        return df

    def _add_wavelet_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Multi-resolution wavelet decomposition using Daubechies wavelets."""
        if not PYWT_AVAILABLE:
            return df

        close = df['close'].values
        original_len = len(close)

        # Pad to power of 2
        padded_len = 2 ** int(np.ceil(np.log2(original_len)))
        padded = np.pad(close, (0, padded_len - original_len), mode='edge')

        # Wavelet decomposition
        try:
            coeffs = pywt.wavedec(padded, self.wavelet, level=self.wavelet_levels)
        except Exception as e:
            logger.warning(f"Wavelet decomposition failed: {e}")
            return df

        wavelet_features = {}

        # Approximation coefficients (trend)
        cA = self._upsample_coeffs(coeffs[0], original_len)
        wavelet_features['wl_approx_mean'] = self._rolling_stat(cA, np.mean, original_len)
        wavelet_features['wl_approx_std'] = self._rolling_stat(cA, np.std, original_len)
        wavelet_features['wl_approx_energy'] = self._rolling_stat(cA, lambda x: np.sum(x**2), original_len)

        # Detail coefficients (D1=highest freq noise, D5=lowest freq cycles)
        for i, cD in enumerate(coeffs[1:], 1):
            upsampled = self._upsample_coeffs(cD, original_len)
            prefix = f'wl_d{i}'

            wavelet_features[f'{prefix}_mean'] = self._rolling_stat(upsampled, np.mean, original_len)
            wavelet_features[f'{prefix}_std'] = self._rolling_stat(upsampled, np.std, original_len)
            wavelet_features[f'{prefix}_energy'] = self._rolling_stat(upsampled, lambda x: np.sum(x**2), original_len)
            wavelet_features[f'{prefix}_zcr'] = self._zero_crossing_rate(upsampled, original_len)

        for name, values in wavelet_features.items():
            df[name] = values

        return df

    def _upsample_coeffs(self, coeffs: np.ndarray, target_len: int) -> np.ndarray:
        """Upsample wavelet coefficients to original length."""
        if len(coeffs) >= target_len:
            return coeffs[:target_len]
        ratio = target_len // len(coeffs)
        upsampled = np.repeat(coeffs, ratio)
        if len(upsampled) < target_len:
            upsampled = np.pad(upsampled, (0, target_len - len(upsampled)), mode='edge')
        return upsampled[:target_len]

    def _rolling_stat(self, arr: np.ndarray, func, length: int, window: int = 20) -> np.ndarray:
        """Calculate rolling statistic."""
        result = np.full(length, np.nan)
        for i in range(window, length):
            result[i] = func(arr[i-window:i])
        if window < length:
            result[:window] = result[window]
        return result

    def _zero_crossing_rate(self, arr: np.ndarray, length: int, window: int = 20) -> np.ndarray:
        """Calculate zero-crossing rate."""
        result = np.full(length, np.nan)
        for i in range(window, length):
            segment = arr[i-window:i]
            zc = np.sum(np.abs(np.diff(np.sign(segment + 1e-10))) > 0)
            result[i] = zc / window
        if window < length:
            result[:window] = result[window]
        return result

    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic price-derived features."""
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['high_low_range'] = (df['high'] - df['low']) / df['close']
        df['close_open_range'] = (df['close'] - df['open']) / (df['open'] + 1e-10)
        df['upper_shadow'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['close'] + 1e-10)
        df['lower_shadow'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['close'] + 1e-10)
        df['body_size'] = abs(df['close'] - df['open']) / (df['close'] + 1e-10)
        df['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)
        return df

    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Momentum indicators."""
        # EMAs
        df['ema_fast'] = df['close'].ewm(span=self.fast_period).mean()
        df['ema_slow'] = df['close'].ewm(span=self.slow_period).mean()
        df['ema_ratio'] = df['ema_fast'] / (df['ema_slow'] + 1e-10)

        # MACD - normalized by price to be asset-agnostic
        macd_raw = df['ema_fast'] - df['ema_slow']
        df['macd'] = macd_raw / (df['close'] + 1e-10) * 100  # Percentage of price
        df['macd_signal'] = df['macd'].ewm(span=self.signal_period).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        df['rsi_normalized'] = (df['rsi'] - 50) / 50

        # ROC (already percentage-based - good!)
        for period in [5, 10, 20]:
            df[f'roc_{period}'] = df['close'].pct_change(period) * 100  # Percentage

        # Momentum - FIXED: use percentage instead of raw price difference
        # This makes features asset-agnostic (works for $100 BTC or $18000 NAS100)
        df['momentum_10'] = df['close'].pct_change(10) * 100  # Percentage change
        df['momentum_20'] = df['close'].pct_change(20) * 100  # Percentage change

        return df

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volatility indicators."""
        # ATR
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift(1))
        low_close = abs(df['low'] - df['close'].shift(1))
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = true_range.rolling(self.atr_period).mean()
        df['atr_normalized'] = df['atr'] / (df['close'] + 1e-10)

        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(20).mean()
        df['bb_std'] = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_middle'] + 2 * df['bb_std']
        df['bb_lower'] = df['bb_middle'] - 2 * df['bb_std']
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (df['bb_middle'] + 1e-10)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

        # Historical volatility
        for window in [10, 20, 50]:
            df[f'volatility_{window}'] = df['log_returns'].rolling(window).std() * np.sqrt(252)

        df['vol_ratio'] = df['volatility_10'] / (df['volatility_50'] + 1e-10)

        return df

    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume indicators."""
        vol_col = 'tick_volume' if 'tick_volume' in df.columns else 'volume'

        if vol_col in df.columns and df[vol_col].sum() > 0:
            df['volume_sma'] = df[vol_col].rolling(20).mean()
            df['volume_ratio'] = df[vol_col] / (df['volume_sma'] + 1e-10)
            df['volume_change'] = df[vol_col].pct_change()

            # OBV - FIXED: Use percentage-based rolling OBV instead of unbounded cumsum
            # Raw OBV grows without bound, breaking normalization for long sessions
            obv_raw = (np.sign(df['close'].diff()) * df[vol_col]).cumsum()
            obv_sma = obv_raw.rolling(50).mean()
            # Clip denominator to avoid division by very small values
            df['obv'] = obv_raw / obv_sma.clip(lower=1) - 1  # Normalized: 0 = average, >0 = above avg

            df['obv_ema'] = df['obv'].ewm(span=20).mean()
            df['vpt'] = df['volume_ratio'] * df['returns']
        else:
            df['volume_sma'] = 1.0
            df['volume_ratio'] = 1.0
            df['volume_change'] = 0.0
            df['obv'] = 0.0
            df['obv_ema'] = 0.0
            df['vpt'] = 0.0

        return df

    def _add_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Market microstructure features."""
        if 'spread' in df.columns:
            df['spread_normalized'] = df['spread'] / (df['close'] + 1e-10)
        else:
            df['spread_normalized'] = 0.0

        # Garman-Klass volatility
        log_hl = np.log(df['high'] / (df['low'] + 1e-10))
        log_co = np.log(df['close'] / (df['open'] + 1e-10))
        df['gk_vol'] = np.sqrt(0.5 * log_hl**2 - (2*np.log(2) - 1) * log_co**2)

        # Parkinson volatility
        df['parkinson_vol'] = log_hl / (2 * np.sqrt(np.log(2)))

        return df

    def _add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Statistical features for regime detection."""
        # Skewness and Kurtosis
        df['returns_skew'] = df['returns'].rolling(50).skew()
        df['returns_kurt'] = df['returns'].rolling(50).kurt()

        # Autocorrelation - use numpy correlation instead of pandas autocorr
        def safe_autocorr(x, lag):
            if len(x) <= lag:
                return 0.0
            return np.corrcoef(x[:-lag], x[lag:])[0, 1] if np.std(x) > 0 else 0.0

        df['autocorr_1'] = df['returns'].rolling(50).apply(lambda x: safe_autocorr(x, 1), raw=True)
        df['autocorr_5'] = df['returns'].rolling(50).apply(lambda x: safe_autocorr(x, 5), raw=True)

        return df

    def get_feature_names(self) -> List[str]:
        """Return list of feature names."""
        return self._feature_names.copy()

    def get_feature_count(self) -> int:
        """Return number of features."""
        return len(self._feature_names)
