#!/usr/bin/env python3
"""
Diagnose feature distribution mismatch between training and live data.

This script:
1. Loads normalization files (.npz) and shows mean/std for each feature
2. Maps feature indices to names
3. Identifies which features have extreme values
4. Compares live data to training distribution
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / 'models'

# Feature name mapping based on train_gpu.py feature generation
# Total: 69 features (based on the CONFIG in train_gpu.py)
FEATURE_NAMES = {
    # Price-based features (0-7)
    0: 'returns',
    1: 'log_returns',
    2: 'high_low_range',
    3: 'close_open_range',
    4: 'upper_shadow',
    5: 'lower_shadow',
    6: 'body_size',
    7: 'price_position',

    # Momentum (8-20)
    8: 'ema_fast',
    9: 'ema_slow',
    10: 'ema_ratio',
    11: 'macd',
    12: 'macd_signal',
    13: 'macd_hist',
    14: 'rsi',
    15: 'rsi_normalized',
    16: 'roc_5',
    17: 'roc_10',
    18: 'roc_20',
    19: 'momentum_10',
    20: 'momentum_20',

    # Volatility (21-31)
    21: 'atr',
    22: 'atr_normalized',
    23: 'bb_middle',
    24: 'bb_std',
    25: 'bb_upper',
    26: 'bb_lower',
    27: 'bb_width',
    28: 'bb_position',
    29: 'volatility_10',
    30: 'volatility_20',
    31: 'volatility_50',

    # Volume (32-37)
    32: 'vol_ratio',
    33: 'volume_sma',
    34: 'volume_ratio',
    35: 'volume_change',
    36: 'obv',
    37: 'obv_ema',

    # Statistical (38-41)
    38: 'vpt',
    39: 'returns_skew',
    40: 'returns_kurt',
    41: 'autocorr_1',

    # Wavelet features (42-68)
    42: 'wl_approx_mean',
    43: 'wl_approx_std',
    44: 'wl_approx_energy',
    45: 'wl_d1_mean',
    46: 'wl_d1_std',
    47: 'wl_d1_energy',
    48: 'wl_d1_zcr',
    49: 'wl_d2_mean',
    50: 'wl_d2_std',
    51: 'wl_d2_energy',
    52: 'wl_d2_zcr',
    53: 'wl_d3_mean',
    54: 'wl_d3_std',
    55: 'wl_d3_energy',
    56: 'wl_d3_zcr',
    57: 'wl_d4_mean',
    58: 'wl_d4_std',
    59: 'wl_d4_energy',
    60: 'wl_d4_zcr',
    61: 'wl_d5_mean',
    62: 'wl_d5_std',
    63: 'wl_d5_energy',
    64: 'wl_d5_zcr',

    # Microstructure (65-67)
    65: 'spread_normalized',
    66: 'gk_vol',
    67: 'parkinson_vol',

    # Autocorr (68)
    68: 'autocorr_5',
}

# Alternative mapping based on train_gpu.py synthetic features (52 features)
TRAIN_GPU_FEATURES = {
    # Returns (0-5)
    0: 'returns',
    1: 'high_low_pct',
    2: 'close_open_pct',
    3: 'upper_shadow',
    4: 'lower_shadow',
    5: 'body_size',

    # Momentum (6-13)
    6: 'sma5_ratio',
    7: 'sma10_ratio',
    8: 'sma20_ratio',
    9: 'ema_fast_ratio',
    10: 'ema_slow_ratio',
    11: 'macd',
    12: 'macd_signal',
    13: 'macd_hist',

    # RSI & Oscillators (14-17)
    14: 'rsi',
    15: 'stoch_k',
    16: 'stoch_d',
    17: 'williams_r',

    # ROC (18-21)
    18: 'roc_5',
    19: 'roc_10',
    20: 'roc_20',
    21: 'momentum',

    # Bollinger (22-25)
    22: 'bb_upper_dist',
    23: 'bb_middle_dist',
    24: 'bb_lower_dist',
    25: 'bb_width',

    # Volatility (26-29)
    26: 'volatility_10',
    27: 'volatility_20',
    28: 'volatility_50',
    29: 'vol_ratio',

    # Volume (30-31)
    30: 'volume_ma_norm',
    31: 'volume_ratio',

    # Statistical (32-33)
    32: 'skewness',
    33: 'kurtosis',

    # Wavelet detail std (34-39)
    34: 'wavelet_d1_std',
    35: 'wavelet_d2_std',
    36: 'wavelet_d3_std',
    37: 'wavelet_d4_std',
    38: 'wavelet_d5_std',
    39: 'wavelet_d6_std',

    # Wavelet detail mean (40-45)
    40: 'wavelet_d1_mean',
    41: 'wavelet_d2_mean',
    42: 'wavelet_d3_mean',
    43: 'wavelet_d4_mean',
    44: 'wavelet_d5_mean',
    45: 'wavelet_d6_mean',

    # Energy (46-51)
    46: 'total_energy',
    47: 'energy_ratio_1',
    48: 'energy_ratio_2',
    49: 'entropy',
    50: 'cross_scale_corr',
    51: 'hurst_proxy',
}


def analyze_normalization_files():
    """Load and analyze normalization files."""
    print("=" * 70)
    print("NORMALIZATION FILE ANALYSIS")
    print("=" * 70)

    for norm_file in ['hirevae_norm.npz', 'meta_norm.npz']:
        path = MODELS_DIR / norm_file
        if not path.exists():
            print(f"\n[WARNING] {norm_file} not found!")
            continue

        print(f"\n{'='*70}")
        print(f"FILE: {norm_file}")
        print(f"{'='*70}")

        data = np.load(path)
        mean = data['mean']
        std = data['std']

        print(f"Number of features: {len(mean)}")
        print(f"\n{'Idx':<5} {'Feature Name':<25} {'Mean':>15} {'Std':>15} {'|Mean/Std|':>12}")
        print("-" * 75)

        # Use appropriate feature map
        feature_map = TRAIN_GPU_FEATURES if len(mean) == 52 else FEATURE_NAMES

        # Sort by absolute mean value to find outliers
        sorted_indices = np.argsort(np.abs(mean))[::-1]

        for idx in sorted_indices:
            name = feature_map.get(idx, f'feature_{idx}')
            ratio = abs(mean[idx] / std[idx]) if std[idx] > 1e-10 else 0

            # Flag extreme values
            flag = ""
            if abs(mean[idx]) > 1000:
                flag = " *** EXTREME MEAN ***"
            elif std[idx] > 1000:
                flag = " *** EXTREME STD ***"
            elif std[idx] < 1e-6:
                flag = " *** ZERO STD ***"

            print(f"{idx:<5} {name:<25} {mean[idx]:>15.4f} {std[idx]:>15.4f} {ratio:>12.2f}{flag}")

        # Summary statistics
        print(f"\n{'='*70}")
        print("SUMMARY STATISTICS")
        print(f"{'='*70}")
        print(f"Mean values: min={mean.min():.4f}, max={mean.max():.4f}, avg={mean.mean():.4f}")
        print(f"Std values:  min={std.min():.6f}, max={std.max():.4f}, avg={std.mean():.4f}")

        # Find features with extreme values
        extreme_mean = np.where(np.abs(mean) > 100)[0]
        extreme_std = np.where(std > 100)[0]
        zero_std = np.where(std < 1e-6)[0]

        if len(extreme_mean) > 0:
            print(f"\nFeatures with |mean| > 100: {list(extreme_mean)}")
            for idx in extreme_mean:
                name = feature_map.get(idx, f'feature_{idx}')
                print(f"  {idx}: {name} (mean={mean[idx]:.4f})")

        if len(extreme_std) > 0:
            print(f"\nFeatures with std > 100: {list(extreme_std)}")
            for idx in extreme_std:
                name = feature_map.get(idx, f'feature_{idx}')
                print(f"  {idx}: {name} (std={std[idx]:.4f})")

        if len(zero_std) > 0:
            print(f"\nFeatures with near-zero std: {list(zero_std)}")
            for idx in zero_std:
                name = feature_map.get(idx, f'feature_{idx}')
                print(f"  {idx}: {name} (std={std[idx]:.10f})")


def identify_outlier_12522():
    """
    Identify which feature could have max=12522 in live data.

    Likely candidates:
    - momentum_10/20: raw price difference (e.g., XAUUSD moved 12522 pips)
    - obv: cumulative, can grow unbounded
    - wavelet energy: sum of squared values
    """
    print("\n" + "=" * 70)
    print("OUTLIER ANALYSIS: max=12522")
    print("=" * 70)

    print("""
The value 12522 is likely one of these features:

1. momentum_10 or momentum_20 (indices 19-20 in EnhancedFeatureEngineer)
   - Raw price difference: close - close.shift(10/20)
   - For XAUUSD at ~2000, a 12522 value is impossible
   - For NAS100 at ~18000, a 12522 move is possible but extreme

2. obv (On-Balance Volume, index 36)
   - Cumulative sum of volume * sign(returns)
   - Can grow to very large values over time
   - Training data may have been from shorter window

3. wavelet energy features (wl_*_energy)
   - Sum of squared wavelet coefficients
   - Energy = sum(coeffs^2), can be very large
   - e.g., wl_approx_energy (index 44) or wl_d5_energy (index 63)

4. If features are 52 (train_gpu synthetic):
   - total_energy (index 46): sum of squared wavelet details
   - cross_scale_corr (index 50): correlation can be unstable

Let's check the normalization to confirm...
""")

    # Check if we can identify the feature from normalization
    path = MODELS_DIR / 'hirevae_norm.npz'
    if path.exists():
        data = np.load(path)
        mean = data['mean']
        std = data['std']

        # A feature with max=12522 would normalize to:
        # (12522 - mean) / std
        # If this is huge (>100), it's outside training distribution

        print(f"\nNormalization check for value=12522:")
        print(f"{'Idx':<5} {'Feature':<25} {'Normalized Value':>20}")
        print("-" * 55)

        feature_map = TRAIN_GPU_FEATURES if len(mean) == 52 else FEATURE_NAMES

        for idx in range(len(mean)):
            normalized = (12522 - mean[idx]) / (std[idx] + 1e-10)
            if abs(normalized) < 1000:  # Skip if normalized value is reasonable
                continue
            name = feature_map.get(idx, f'feature_{idx}')
            print(f"{idx:<5} {name:<25} {normalized:>20.2f}")


def main():
    analyze_normalization_files()
    identify_outlier_12522()

    print("\n" + "=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)
    print("""
1. Check feature indices 19-20 (momentum) or 36 (obv) in live data
2. These features may need:
   - Clipping to training range
   - Percentage normalization instead of raw values
   - Rolling window reset for cumulative features like OBV

3. Run with DEBUG_ML_PREDICTIONS=1 to see live feature stats:
   export DEBUG_ML_PREDICTIONS=1
   python scripts/start_paper_trading.py
""")


if __name__ == "__main__":
    main()
