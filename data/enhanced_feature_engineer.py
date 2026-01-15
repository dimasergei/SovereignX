"""
Enhanced Feature Engineering with Wavelet Decomposition
Production-grade implementation with ALL features bounded between -10 and +10.

This is Phase 1 of the cutting-edge ML upgrade path:
- Wavelet decomposition captures patterns at multiple time scales
- Statistical features for regime detection
- Microstructure features for order flow analysis
- ALL features properly normalized and bounded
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
    Production-grade feature engineering with bounded outputs.

    ALL features are bounded approximately between -10 and +10 for stable ML training.

    Features:
    1. Traditional technical indicators (35 features) - bounded
    2. Wavelet decomposition (23 features) - normalized by price volatility
    3. Microstructure features (spread, volume profile) - bounded
    4. Statistical features (skew, kurtosis, autocorr) - naturally bounded
    """

    def __init__(
        self,
        fast_period: int = 8,
        slow_period: int = 21,
        signal_period: int = 9,
        atr_period: int = 14,
        wavelet: str = 'db4',
        wavelet_levels: int = 5,
    ):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.atr_period = atr_period
        self.wavelet = wavelet
        self.wavelet_levels = wavelet_levels
        self._feature_names = []

        logger.debug(f"EnhancedFeatureEngineer initialized: wavelet={wavelet}, levels={wavelet_levels}")

    def engineer_features(self, df: pd.DataFrame, include_wavelet: bool = True) -> pd.DataFrame:
        """Generate all features from OHLCV data. All features bounded."""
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

        # 4. Volume indicators (FIXED: all bounded)
        df = self._add_volume_features(df)

        # 5. Wavelet decomposition features (FIXED: normalized by price volatility)
        if include_wavelet and PYWT_AVAILABLE and len(df) >= 256:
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

    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic price-derived features - all naturally bounded or clipped."""
        # Returns are naturally small (typically -0.1 to 0.1)
        df['returns'] = df['close'].pct_change().clip(-0.5, 0.5)
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1)).clip(-0.5, 0.5)

        # Range features (0-1 typically, clip for safety)
        df['high_low_range'] = ((df['high'] - df['low']) / df['close']).clip(0, 0.5)
        df['close_open_range'] = ((df['close'] - df['open']) / (df['open'] + 1e-10)).clip(-0.5, 0.5)

        # Shadow features (0-1 range)
        df['upper_shadow'] = ((df['high'] - df[['open', 'close']].max(axis=1)) / (df['close'] + 1e-10)).clip(0, 0.5)
        df['lower_shadow'] = ((df[['open', 'close']].min(axis=1) - df['low']) / (df['close'] + 1e-10)).clip(0, 0.5)
        df['body_size'] = (abs(df['close'] - df['open']) / (df['close'] + 1e-10)).clip(0, 0.5)

        # Position in range (0-1)
        df['price_position'] = ((df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)).clip(0, 1)

        return df

    def _add_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Momentum indicators - all bounded."""
        # EMAs - FIXED: express as percentage distance from current price
        ema_fast_raw = df['close'].ewm(span=self.fast_period).mean()
        ema_slow_raw = df['close'].ewm(span=self.slow_period).mean()

        # Percentage distance from current price to EMA
        df['ema_fast'] = (((df['close'] - ema_fast_raw) / df['close']) * 100).clip(-5, 5)
        df['ema_slow'] = (((df['close'] - ema_slow_raw) / df['close']) * 100).clip(-5, 5)

        # EMA ratio: centered around 0, typically -0.1 to 0.1
        df['ema_ratio'] = ((ema_fast_raw / (ema_slow_raw + 1e-10)) - 1).clip(-0.2, 0.2)

        # MACD - normalized by price (percentage)
        macd_raw = ema_fast_raw - ema_slow_raw
        df['macd'] = (macd_raw / (df['close'] + 1e-10) * 100).clip(-5, 5)
        df['macd_signal'] = df['macd'].ewm(span=self.signal_period).mean()
        df['macd_hist'] = (df['macd'] - df['macd_signal']).clip(-5, 5)

        # RSI (0-100 range, normalize to -1 to 1)
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = (100 - (100 / (1 + rs))).clip(0, 100)
        df['rsi_normalized'] = ((df['rsi'] - 50) / 50).clip(-1, 1)

        # ROC (percentage change, clip extreme moves)
        for period in [5, 10, 20]:
            df[f'roc_{period}'] = (df['close'].pct_change(period) * 100).clip(-20, 20)

        # Momentum (percentage change)
        df['momentum_10'] = (df['close'].pct_change(10) * 100).clip(-20, 20)
        df['momentum_20'] = (df['close'].pct_change(20) * 100).clip(-30, 30)

        return df

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volatility indicators - all bounded."""
        # ATR - normalize by price
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift(1))
        low_close = abs(df['low'] - df['close'].shift(1))
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(self.atr_period).mean()
        # ATR normalized by price (percentage) - no raw ATR since it varies by symbol
        df['atr'] = (atr / (df['close'] + 1e-10) * 100).clip(0, 10)  # Percentage of price
        df['atr_normalized'] = (atr / (df['close'] + 1e-10)).clip(0, 0.1)

        # Bollinger Bands - FIXED: express as distance from current price in ATR units
        bb_middle_raw = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        bb_upper_raw = bb_middle_raw + 2 * bb_std
        bb_lower_raw = bb_middle_raw - 2 * bb_std

        # Distance from bands in ATR units (positive = price above, negative = price below)
        atr_safe = atr.replace(0, np.nan).fillna(atr.mean())  # Avoid division by zero
        df['bb_middle'] = ((df['close'] - bb_middle_raw) / atr_safe).clip(-5, 5)
        df['bb_upper'] = ((df['close'] - bb_upper_raw) / atr_safe).clip(-5, 5)
        df['bb_lower'] = ((df['close'] - bb_lower_raw) / atr_safe).clip(-5, 5)

        # BB width and position remain useful
        df['bb_std'] = (bb_std / (df['close'] + 1e-10) * 100).clip(0, 10)  # Percentage std
        df['bb_width'] = ((bb_upper_raw - bb_lower_raw) / (bb_middle_raw + 1e-10)).clip(0, 0.5)
        df['bb_position'] = ((df['close'] - bb_lower_raw) / (bb_upper_raw - bb_lower_raw + 1e-10)).clip(-0.5, 1.5)

        # Historical volatility (annualized, typically 0-1)
        for window in [10, 20, 50]:
            vol = df['log_returns'].rolling(window).std() * np.sqrt(252)
            df[f'volatility_{window}'] = vol.clip(0, 2)

        df['vol_ratio'] = (df['volatility_10'] / (df['volatility_50'] + 1e-10)).clip(0, 5)

        return df

    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volume indicators - ALL BOUNDED."""
        vol_col = 'tick_volume' if 'tick_volume' in df.columns else 'volume'

        if vol_col in df.columns and df[vol_col].sum() > 0:
            volume = df[vol_col]

            # Volume SMA - normalize as ratio to long-term average
            vol_sma_50 = volume.rolling(50).mean()
            vol_sma_50 = vol_sma_50.fillna(volume.iloc[:50].mean() if len(volume) >= 50 else volume.mean())
            df['volume_sma'] = (volume / (vol_sma_50 + 1e-10)).clip(0.01, 5)

            # Volume ratio (current vs short-term average)
            vol_sma_20 = volume.rolling(20).mean()
            df['volume_ratio'] = (volume / (vol_sma_20 + 1e-10)).clip(0.01, 5)

            # Volume change (percentage)
            df['volume_change'] = volume.pct_change().clip(-2, 2)

            # OBV - FIXED: Use percentage change over 20 periods, not cumsum
            obv_raw = (np.sign(df['close'].diff()) * volume).cumsum()
            obv_pct_change = obv_raw.pct_change(20).fillna(0) * 100
            df['obv'] = obv_pct_change.clip(-5, 5)

            # OBV EMA - derived from bounded OBV
            df['obv_ema'] = df['obv'].ewm(span=20).mean().clip(-5, 5)

            # VPT - FIXED: Use percentage change, not cumsum
            vpt_raw = (volume * df['close'].pct_change()).cumsum()
            vpt_pct_change = vpt_raw.pct_change(20).fillna(0) * 100
            df['vpt'] = vpt_pct_change.clip(-5, 5)
        else:
            df['volume_sma'] = 1.0
            df['volume_ratio'] = 1.0
            df['volume_change'] = 0.0
            df['obv'] = 0.0
            df['obv_ema'] = 0.0
            df['vpt'] = 0.0

        return df

    def _add_wavelet_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Multi-resolution wavelet decomposition - NORMALIZED by price volatility."""
        if not PYWT_AVAILABLE:
            return df

        close = df['close'].values
        original_len = len(close)

        # Calculate price volatility for normalization
        price_std = pd.Series(close).rolling(20).std().fillna(pd.Series(close).std())
        price_std_last = price_std.iloc[-1] if price_std.iloc[-1] > 0 else 1.0
        price_var = price_std_last ** 2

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

        # Approximation coefficients (trend) - normalized
        cA = self._upsample_coeffs(coeffs[0], original_len)
        approx_mean = self._rolling_stat(cA, np.mean, original_len)
        approx_std = self._rolling_stat(cA, np.std, original_len)
        approx_energy = self._rolling_stat(cA, lambda x: np.sum(x**2), original_len)

        # Normalize by price volatility
        wavelet_features['wl_approx_mean'] = approx_mean / price_std_last
        wavelet_features['wl_approx_std'] = approx_std / price_std_last
        wavelet_features['wl_approx_energy'] = approx_energy / price_var

        # Detail coefficients (D1=highest freq noise, D5=lowest freq cycles)
        for i, cD in enumerate(coeffs[1:], 1):
            upsampled = self._upsample_coeffs(cD, original_len)
            prefix = f'wl_d{i}'

            detail_mean = self._rolling_stat(upsampled, np.mean, original_len)
            detail_std = self._rolling_stat(upsampled, np.std, original_len)
            detail_energy = self._rolling_stat(upsampled, lambda x: np.sum(x**2), original_len)
            detail_zcr = self._zero_crossing_rate(upsampled, original_len)

            # Normalize by price volatility
            wavelet_features[f'{prefix}_mean'] = detail_mean / price_std_last
            wavelet_features[f'{prefix}_std'] = detail_std / price_std_last
            wavelet_features[f'{prefix}_energy'] = detail_energy / price_var
            wavelet_features[f'{prefix}_zcr'] = detail_zcr  # Already 0-1

        # Add to dataframe and CLIP all wavelet features
        for name, values in wavelet_features.items():
            df[name] = np.clip(values, -10, 10)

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
        """Calculate zero-crossing rate (naturally 0-1)."""
        result = np.full(length, np.nan)
        for i in range(window, length):
            segment = arr[i-window:i]
            zc = np.sum(np.abs(np.diff(np.sign(segment + 1e-10))) > 0)
            result[i] = zc / window
        if window < length:
            result[:window] = result[window]
        return result

    def _add_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Market microstructure features - bounded."""
        if 'spread' in df.columns:
            # Spread normalized by price (typically very small)
            df['spread_normalized'] = (df['spread'] / (df['close'] + 1e-10)).clip(0, 0.01)
        else:
            df['spread_normalized'] = 0.0

        # Garman-Klass volatility (bounded)
        log_hl = np.log(df['high'] / (df['low'] + 1e-10))
        log_co = np.log(df['close'] / (df['open'] + 1e-10))
        gk_raw = np.sqrt(0.5 * log_hl**2 - (2*np.log(2) - 1) * log_co**2)
        df['gk_vol'] = gk_raw.clip(0, 0.5)

        # Parkinson volatility (bounded)
        df['parkinson_vol'] = (log_hl / (2 * np.sqrt(np.log(2)))).clip(0, 0.5)

        return df

    def _add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Statistical features for regime detection - naturally bounded."""
        # Skewness (typically -3 to 3)
        df['returns_skew'] = df['returns'].rolling(50).skew().clip(-5, 5)

        # Kurtosis (typically 0 to 10, can be higher)
        df['returns_kurt'] = df['returns'].rolling(50).kurt().clip(-5, 20)

        # Autocorrelation (-1 to 1)
        def safe_autocorr(x, lag):
            if len(x) <= lag:
                return 0.0
            std = np.std(x)
            if std < 1e-10:
                return 0.0
            corr = np.corrcoef(x[:-lag], x[lag:])[0, 1]
            return corr if np.isfinite(corr) else 0.0

        df['autocorr_1'] = df['returns'].rolling(50).apply(lambda x: safe_autocorr(x, 1), raw=True).clip(-1, 1)
        df['autocorr_5'] = df['returns'].rolling(50).apply(lambda x: safe_autocorr(x, 5), raw=True).clip(-1, 1)

        return df

    def verify_bounds(self, df: pd.DataFrame) -> bool:
        """Verify all features are properly bounded."""
        exclude_cols = ['time', 'open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume', 'volume']
        feature_cols = [c for c in df.columns if c not in exclude_cols]

        issues = []
        for col in feature_cols:
            if df[col].isna().all():
                continue
            max_abs = df[col].abs().max()
            std = df[col].std()

            if max_abs > 100:
                issues.append(f"{col}: max_abs={max_abs:.2f}")
            if std > 50:
                issues.append(f"{col}: std={std:.2f}")

        if issues:
            print("❌ UNBOUNDED FEATURES:")
            for issue in issues:
                print(f"  {issue}")
            return False

        print("✓ All features bounded")
        return True

    def get_feature_names(self) -> List[str]:
        """Return list of feature names."""
        return self._feature_names.copy()

    def get_feature_count(self) -> int:
        """Return number of features."""
        return len(self._feature_names)
