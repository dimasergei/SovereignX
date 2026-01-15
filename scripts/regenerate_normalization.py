#!/usr/bin/env python3
"""
Regenerate normalization statistics from current feature engineering.

The OLD normalization was computed from training data BEFORE the feature fixes:
- OBV was cumulative (unbounded)
- momentum_10/20 were raw price diffs
- MACD was not normalized

The NEW feature engineering has bounded features, so we need new normalization.

This script:
1. Generates features from sample data using current EnhancedFeatureEngineer
2. Computes mean/std across the features
3. Saves new normalization files
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / 'models'


def generate_sample_features(n_samples: int = 10000, seq_len: int = 300) -> np.ndarray:
    """Generate features from synthetic data to compute normalization stats."""
    from data.enhanced_feature_engineer import EnhancedFeatureEngineer

    print(f"Generating {n_samples} feature samples...")

    engineer = EnhancedFeatureEngineer()
    all_features = []

    # Generate multiple random price series
    n_series = n_samples // (seq_len - 100)  # Account for NaN rows dropped

    for i in range(n_series):
        if i % 10 == 0:
            print(f"  Processing series {i+1}/{n_series}...")

        # Random walk price series
        np.random.seed(i)
        returns = np.random.randn(seq_len) * 0.01  # 1% daily volatility
        price = 100 * np.exp(np.cumsum(returns))

        # Add some trend
        trend = np.linspace(0, np.random.randn() * 0.1, seq_len)
        price = price * (1 + trend)

        df = pd.DataFrame({
            'open': price * (1 + np.random.randn(seq_len) * 0.001),
            'high': price * (1 + np.abs(np.random.randn(seq_len)) * 0.005),
            'low': price * (1 - np.abs(np.random.randn(seq_len)) * 0.005),
            'close': price,
            'tick_volume': np.random.randint(1000, 100000, seq_len),
            'spread': np.random.randint(1, 20, seq_len),
        })

        try:
            features_df = engineer.engineer_features(df)
            if len(features_df) > 0:
                # Get numeric feature columns only
                feature_names = engineer.get_feature_names()
                features = features_df[feature_names].values
                all_features.append(features)
        except Exception as e:
            print(f"  Warning: Series {i} failed: {e}")
            continue

    # Concatenate all features
    all_features = np.vstack(all_features)
    print(f"Generated {len(all_features)} total samples with {all_features.shape[1]} features")

    return all_features


def compute_normalization(features: np.ndarray) -> tuple:
    """Compute mean and std from features."""
    # Use nanmean/nanstd to handle any NaN values
    mean = np.nanmean(features, axis=0)
    std = np.nanstd(features, axis=0)

    # Ensure std is never zero
    std = np.maximum(std, 1e-8)

    return mean, std


def save_normalization(mean: np.ndarray, std: np.ndarray):
    """Save normalization to model files."""
    # Save for HireVAE
    hirevae_path = MODELS_DIR / 'hirevae_norm.npz'
    np.savez(hirevae_path, mean=mean, std=std)
    print(f"Saved: {hirevae_path}")

    # Save for Meta (same normalization)
    meta_path = MODELS_DIR / 'meta_norm.npz'
    np.savez(meta_path, mean=mean, std=std)
    print(f"Saved: {meta_path}")


def main():
    print("=" * 60)
    print("  REGENERATE NORMALIZATION STATISTICS")
    print("=" * 60)

    # Backup old files
    for name in ['hirevae_norm.npz', 'meta_norm.npz']:
        path = MODELS_DIR / name
        if path.exists():
            backup = MODELS_DIR / f'{name}.backup'
            import shutil
            shutil.copy(path, backup)
            print(f"Backed up: {path} -> {backup}")

    # Generate features
    features = generate_sample_features(n_samples=5000)

    # Compute normalization
    mean, std = compute_normalization(features)

    # Show stats
    print(f"\nNew normalization statistics:")
    print(f"  Mean: min={mean.min():.4f}, max={mean.max():.4f}, avg={mean.mean():.4f}")
    print(f"  Std:  min={std.min():.6f}, max={std.max():.4f}, avg={std.mean():.4f}")

    # Check for issues
    extreme_mean = np.sum(np.abs(mean) > 100)
    extreme_std = np.sum(std > 100)

    if extreme_mean > 0 or extreme_std > 0:
        print(f"\n⚠️  Warning: {extreme_mean} features with |mean|>100, {extreme_std} with std>100")
        print("   This may indicate feature engineering still has unbounded values")
    else:
        print(f"\n✓ All features have reasonable mean/std ranges")

    # Show feature stats
    print(f"\nFeature statistics (first 20):")
    print(f"{'Idx':<5} {'Mean':>12} {'Std':>12}")
    print("-" * 32)
    for i in range(min(20, len(mean))):
        print(f"{i:<5} {mean[i]:>12.4f} {std[i]:>12.4f}")

    # Save
    print(f"\nSaving new normalization files...")
    save_normalization(mean, std)

    print(f"\n✓ Done! Run debug_model_outputs.py again to verify.")


if __name__ == "__main__":
    main()
