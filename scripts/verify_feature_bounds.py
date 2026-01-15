#!/usr/bin/env python3
"""
Verify Feature Bounds - Ensure all features are properly bounded.

This script validates that EnhancedFeatureEngineer produces bounded features:
- All features should have |value| < 100 (reasonable range)
- No unbounded cumulative features (OBV, VPT should be percentage-based)
- Wavelet features normalized by price volatility
- All features clipped to [-10, 10] where applicable

Run this BEFORE training and AFTER any changes to feature engineering.

Usage:
    python scripts/verify_feature_bounds.py
    python scripts/verify_feature_bounds.py --samples 1000
    python scripts/verify_feature_bounds.py --verbose
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple

from data.enhanced_feature_engineer import EnhancedFeatureEngineer


def generate_test_data(n_samples: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing."""
    np.random.seed(seed)

    # Random walk price
    returns = np.random.randn(n_samples) * 0.01  # 1% daily volatility
    price = 100 * np.exp(np.cumsum(returns))

    # Add some trend
    trend = np.linspace(0, np.random.randn() * 0.1, n_samples)
    price = price * (1 + trend)

    df = pd.DataFrame({
        'open': price * (1 + np.random.randn(n_samples) * 0.001),
        'high': price * (1 + np.abs(np.random.randn(n_samples)) * 0.005),
        'low': price * (1 - np.abs(np.random.randn(n_samples)) * 0.005),
        'close': price,
        'tick_volume': np.random.randint(1000, 100000, n_samples),
        'spread': np.random.randint(1, 20, n_samples),
    })

    # Ensure high >= max(open, close) and low <= min(open, close)
    df['high'] = df[['high', 'open', 'close']].max(axis=1)
    df['low'] = df[['low', 'open', 'close']].min(axis=1)

    return df


def analyze_feature_bounds(features_df: pd.DataFrame, feature_names: List[str]) -> Dict[str, Dict]:
    """Analyze bounds of each feature."""
    results = {}

    for name in feature_names:
        if name not in features_df.columns:
            continue

        values = features_df[name].dropna()
        if len(values) == 0:
            continue

        results[name] = {
            'min': float(values.min()),
            'max': float(values.max()),
            'mean': float(values.mean()),
            'std': float(values.std()),
            'max_abs': float(values.abs().max()),
            'count': len(values),
            'nan_count': features_df[name].isna().sum(),
            'inf_count': np.isinf(features_df[name]).sum(),
        }

    return results


def check_bounds(results: Dict[str, Dict], max_abs_threshold: float = 100, std_threshold: float = 50) -> Tuple[List[str], List[str]]:
    """Check which features are out of bounds."""
    issues = []
    warnings = []

    for name, stats in results.items():
        # Check for extreme values
        if stats['max_abs'] > max_abs_threshold:
            issues.append(f"{name}: max_abs={stats['max_abs']:.2f} > {max_abs_threshold}")

        # Check for high variance
        if stats['std'] > std_threshold:
            warnings.append(f"{name}: std={stats['std']:.2f} > {std_threshold}")

        # Check for NaN/Inf
        if stats['nan_count'] > 0:
            warnings.append(f"{name}: {stats['nan_count']} NaN values")
        if stats['inf_count'] > 0:
            issues.append(f"{name}: {stats['inf_count']} Inf values")

    return issues, warnings


def print_feature_stats(results: Dict[str, Dict], verbose: bool = False):
    """Print feature statistics in a formatted table."""
    print(f"\n{'='*80}")
    print(f"{'Feature':<30} {'Min':>10} {'Max':>10} {'Mean':>10} {'Std':>10} {'MaxAbs':>10}")
    print(f"{'='*80}")

    # Group features by category
    categories = {
        'Price': ['returns', 'log_returns', 'high_low_range', 'close_open_range',
                  'upper_shadow', 'lower_shadow', 'body_size', 'price_position'],
        'Momentum': ['ema_fast', 'ema_slow', 'ema_ratio', 'macd', 'macd_signal', 'macd_hist',
                     'rsi', 'rsi_normalized', 'roc_5', 'roc_10', 'roc_20', 'momentum_10', 'momentum_20'],
        'Volatility': ['atr', 'atr_normalized', 'bb_middle', 'bb_std', 'bb_upper', 'bb_lower',
                       'bb_width', 'bb_position', 'volatility_10', 'volatility_20', 'volatility_50', 'vol_ratio'],
        'Volume': ['volume_sma', 'volume_ratio', 'volume_change', 'obv', 'obv_ema', 'vpt'],
        'Wavelet': [f'wl_{level}_{stat}' for level in ['approx', 'd1', 'd2', 'd3', 'd4', 'd5']
                    for stat in ['mean', 'std', 'energy'] + (['zcr'] if level != 'approx' else [])],
        'Microstructure': ['spread_normalized', 'gk_vol', 'parkinson_vol'],
        'Statistical': ['returns_skew', 'returns_kurt', 'autocorr_1', 'autocorr_5'],
    }

    for category, features in categories.items():
        category_has_features = False
        for name in features:
            if name in results:
                if not category_has_features:
                    print(f"\n--- {category} ---")
                    category_has_features = True

                stats = results[name]
                flag = ""
                if stats['max_abs'] > 10:
                    flag = " *"
                elif stats['max_abs'] > 5:
                    flag = " +"

                print(f"{name:<30} {stats['min']:>10.4f} {stats['max']:>10.4f} "
                      f"{stats['mean']:>10.4f} {stats['std']:>10.4f} {stats['max_abs']:>10.4f}{flag}")

    # Print any features not in categories
    categorized = set()
    for features in categories.values():
        categorized.update(features)

    uncategorized = [name for name in results.keys() if name not in categorized]
    if uncategorized:
        print(f"\n--- Uncategorized ---")
        for name in sorted(uncategorized):
            stats = results[name]
            print(f"{name:<30} {stats['min']:>10.4f} {stats['max']:>10.4f} "
                  f"{stats['mean']:>10.4f} {stats['std']:>10.4f} {stats['max_abs']:>10.4f}")


def main():
    parser = argparse.ArgumentParser(description='Verify feature bounds')
    parser.add_argument('--samples', type=int, default=500, help='Number of samples to generate')
    parser.add_argument('--seeds', type=int, default=5, help='Number of random seeds to test')
    parser.add_argument('--verbose', '-v', action='store_true', help='Print detailed statistics')
    parser.add_argument('--max-abs', type=float, default=100, help='Maximum absolute value threshold')
    parser.add_argument('--max-std', type=float, default=50, help='Maximum std threshold')
    args = parser.parse_args()

    print("="*80)
    print("  FEATURE BOUNDS VERIFICATION")
    print("="*80)
    print(f"\nSettings:")
    print(f"  Samples per seed: {args.samples}")
    print(f"  Number of seeds: {args.seeds}")
    print(f"  Max abs threshold: {args.max_abs}")
    print(f"  Max std threshold: {args.max_std}")

    engineer = EnhancedFeatureEngineer()

    all_results = {}
    all_issues = []
    all_warnings = []

    for seed in range(args.seeds):
        print(f"\n--- Testing seed {seed} ---")

        # Generate test data
        df = generate_test_data(n_samples=args.samples, seed=seed)

        # Engineer features
        try:
            features_df = engineer.engineer_features(df, include_wavelet=True)
            feature_names = engineer.get_feature_names()

            print(f"  Generated {len(features_df)} samples with {len(feature_names)} features")

            # Analyze bounds
            results = analyze_feature_bounds(features_df, feature_names)

            # Merge results (take max of max_abs, etc.)
            for name, stats in results.items():
                if name not in all_results:
                    all_results[name] = stats.copy()
                else:
                    all_results[name]['min'] = min(all_results[name]['min'], stats['min'])
                    all_results[name]['max'] = max(all_results[name]['max'], stats['max'])
                    all_results[name]['max_abs'] = max(all_results[name]['max_abs'], stats['max_abs'])
                    all_results[name]['std'] = max(all_results[name]['std'], stats['std'])

            # Check bounds
            issues, warnings = check_bounds(results, args.max_abs, args.max_std)
            all_issues.extend(issues)
            all_warnings.extend(warnings)

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Print aggregated statistics
    if args.verbose:
        print_feature_stats(all_results, verbose=True)

    # Summary
    print(f"\n{'='*80}")
    print("  SUMMARY")
    print(f"{'='*80}")

    unique_issues = list(set(all_issues))
    unique_warnings = list(set(all_warnings))

    if unique_issues:
        print(f"\n ISSUES ({len(unique_issues)}):")
        for issue in sorted(unique_issues):
            print(f"  {issue}")
    else:
        print(f"\n All features within bounds (max_abs < {args.max_abs})")

    if unique_warnings:
        print(f"\n WARNINGS ({len(unique_warnings)}):")
        for warning in sorted(unique_warnings)[:20]:  # Limit to 20
            print(f"  {warning}")
        if len(unique_warnings) > 20:
            print(f"  ... and {len(unique_warnings) - 20} more")

    # Final verdict
    print(f"\n{'='*80}")
    if not unique_issues:
        print("  PASS: All features are properly bounded")
        print("  Ready for training!")

        # Run verify_bounds from EnhancedFeatureEngineer
        print(f"\n  Running EnhancedFeatureEngineer.verify_bounds()...")
        df = generate_test_data(n_samples=500, seed=0)
        features_df = engineer.engineer_features(df, include_wavelet=True)
        engineer.verify_bounds(features_df)

        return 0
    else:
        print("  FAIL: Some features have unbounded values")
        print("  Please fix EnhancedFeatureEngineer before training!")
        return 1


if __name__ == '__main__':
    sys.exit(main())
