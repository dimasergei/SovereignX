#!/usr/bin/env python3
"""
Debug Feature Mismatch: Find the 5 extra features (74 vs 69)

Run this on Windows with MT5 data to identify which features are extra.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path

# Expected 69 features (from training)
EXPECTED_FEATURES = [
    # Price (8)
    'returns', 'log_returns', 'high_low_range', 'close_open_range',
    'upper_shadow', 'lower_shadow', 'body_size', 'price_position',

    # Momentum (13)
    'ema_fast', 'ema_slow', 'ema_ratio', 'macd', 'macd_signal', 'macd_hist',
    'rsi', 'rsi_normalized', 'roc_5', 'roc_10', 'roc_20',
    'momentum_10', 'momentum_20',

    # Volatility (12)
    'atr', 'atr_normalized', 'bb_middle', 'bb_std', 'bb_upper', 'bb_lower',
    'bb_width', 'bb_position', 'volatility_10', 'volatility_20', 'volatility_50', 'vol_ratio',

    # Volume (6)
    'volume_sma', 'volume_ratio', 'volume_change', 'obv', 'obv_ema', 'vpt',

    # Wavelet (23)
    'wl_approx_mean', 'wl_approx_std', 'wl_approx_energy',
    'wl_d1_mean', 'wl_d1_std', 'wl_d1_energy', 'wl_d1_zcr',
    'wl_d2_mean', 'wl_d2_std', 'wl_d2_energy', 'wl_d2_zcr',
    'wl_d3_mean', 'wl_d3_std', 'wl_d3_energy', 'wl_d3_zcr',
    'wl_d4_mean', 'wl_d4_std', 'wl_d4_energy', 'wl_d4_zcr',
    'wl_d5_mean', 'wl_d5_std', 'wl_d5_energy', 'wl_d5_zcr',

    # Microstructure (3)
    'spread_normalized', 'gk_vol', 'parkinson_vol',

    # Statistical (4)
    'returns_skew', 'returns_kurt', 'autocorr_1', 'autocorr_5',
]

def main():
    print("=" * 70)
    print("FEATURE MISMATCH DIAGNOSTIC")
    print("=" * 70)
    print(f"\nExpected features (trained on): {len(EXPECTED_FEATURES)}")

    # Generate features from current EnhancedFeatureEngineer
    from data.enhanced_feature_engineer import EnhancedFeatureEngineer

    # Create realistic test data (300 bars for wavelet)
    np.random.seed(42)
    n = 300
    price = 100 + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame({
        'open': price + np.random.randn(n) * 0.1,
        'high': price + abs(np.random.randn(n)) * 0.5,
        'low': price - abs(np.random.randn(n)) * 0.5,
        'close': price,
        'tick_volume': np.random.randint(1000, 10000, n),
        'spread': np.random.randint(1, 10, n),
    })

    engineer = EnhancedFeatureEngineer()
    features_df = engineer.engineer_features(df)
    actual_features = engineer.get_feature_names()

    print(f"Actual features (current):      {len(actual_features)}")
    print(f"Difference:                     {len(actual_features) - len(EXPECTED_FEATURES)}")

    # Find differences
    expected_set = set(EXPECTED_FEATURES)
    actual_set = set(actual_features)

    extra = actual_set - expected_set
    missing = expected_set - actual_set

    print("\n" + "=" * 70)
    print("EXTRA FEATURES (in current, not in training):")
    print("=" * 70)
    if extra:
        for i, f in enumerate(sorted(extra), 1):
            print(f"  {i}. {f}")
    else:
        print("  None")

    print("\n" + "=" * 70)
    print("MISSING FEATURES (in training, not in current):")
    print("=" * 70)
    if missing:
        for i, f in enumerate(sorted(missing), 1):
            print(f"  {i}. {f}")
    else:
        print("  None")

    print("\n" + "=" * 70)
    print("ALL CURRENT FEATURES (sorted):")
    print("=" * 70)
    for i, f in enumerate(sorted(actual_features), 1):
        marker = " [EXTRA]" if f in extra else ""
        print(f"  {i:3d}. {f}{marker}")

    # Check normalization file
    print("\n" + "=" * 70)
    print("NORMALIZATION FILE CHECK:")
    print("=" * 70)
    norm_path = Path(__file__).parent.parent / 'models' / 'hirevae_norm.npz'
    if norm_path.exists():
        try:
            data = np.load(norm_path)
            mean = data['mean']
            std = data['std']
            print(f"  hirevae_norm.npz features: {len(mean)}")
            if len(mean) != len(actual_features):
                print(f"  ⚠️  MISMATCH: norm has {len(mean)}, current has {len(actual_features)}")
            else:
                print(f"  ✓ Feature counts match")
        except Exception as e:
            print(f"  Error loading: {e}")
    else:
        print(f"  File not found: {norm_path}")

    print("\n" + "=" * 70)
    print("RECOMMENDATION:")
    print("=" * 70)
    if extra:
        print(f"""
The {len(extra)} extra features need to be removed from EnhancedFeatureEngineer
or the models need to be retrained with {len(actual_features)} features.

Extra features to remove:
{chr(10).join(f'  - {f}' for f in sorted(extra))}
""")
    elif missing:
        print(f"""
The {len(missing)} missing features need to be added back or
padding will be used (zeros), which may degrade model accuracy.
""")
    else:
        print("  ✓ Feature sets match perfectly!")


if __name__ == "__main__":
    main()
