#!/usr/bin/env python3
"""
Export Training Data with EnhancedFeatureEngineer (69 features)
================================================================

Exports training data using the EXACT same feature pipeline as live trading.
This ensures model training matches production inference.

Usage:
    python scripts/export_training_data.py

Outputs:
    training_data_69f.pkl - Dict with structure:
        {
            'train': {'features': np.array, 'labels': np.array},
            'test': {'features': np.array, 'labels': np.array},
            'feature_names': List[str],
            'metadata': {...}
        }
"""

import sys
import pickle
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('ExportData')

# Import EnhancedFeatureEngineer - SAME as live trading
from data.enhanced_feature_engineer import EnhancedFeatureEngineer

# Configuration - All 9 forex pairs for live trading
SYMBOLS = ['EURUSD', 'GBPUSD', 'USDJPY', 'GBPJPY', 'AUDUSD', 'USDCAD', 'USDCHF', 'EURJPY', 'NZDUSD']
TIMEFRAME = 'M15'  # 15-min for scalping - 4x more data than H1
YEARS_OF_DATA = 2
BARS_NEEDED = 4 * 24 * 365 * YEARS_OF_DATA  # ~70,080 bars for 2 years of M15


def verify_feature_bounds(X: np.ndarray, feature_names: List[str], max_abs: float = 100, max_std: float = 50) -> bool:
    """
    Verify that all features are properly bounded.

    Args:
        X: Feature matrix (n_samples, n_features)
        feature_names: List of feature names
        max_abs: Maximum absolute value threshold
        max_std: Maximum standard deviation threshold

    Returns:
        True if all features are within bounds, False otherwise
    """
    issues = []
    warnings = []

    for i, name in enumerate(feature_names):
        values = X[:, i]
        max_abs_val = np.abs(values).max()
        std_val = np.std(values)
        nan_count = np.isnan(values).sum()
        inf_count = np.isinf(values).sum()

        if max_abs_val > max_abs:
            issues.append(f"  {name}: max_abs={max_abs_val:.2f} > {max_abs}")
        if std_val > max_std:
            warnings.append(f"  {name}: std={std_val:.2f} > {max_std}")
        if nan_count > 0:
            warnings.append(f"  {name}: {nan_count} NaN values")
        if inf_count > 0:
            issues.append(f"  {name}: {inf_count} Inf values")

    if issues:
        logger.error("FEATURE BOUND ISSUES:")
        for issue in issues:
            logger.error(issue)
    else:
        logger.info("  All features within bounds (max_abs < 100)")

    if warnings:
        logger.warning("FEATURE WARNINGS:")
        for warning in warnings[:10]:
            logger.warning(warning)
        if len(warnings) > 10:
            logger.warning(f"  ... and {len(warnings) - 10} more warnings")

    return len(issues) == 0


def fetch_mt5_data(symbols: List[str], bars: int) -> Optional[Dict[str, pd.DataFrame]]:
    """
    Fetch real OHLCV data from MetaTrader 5.
    Uses .x suffix for GFT MT5 instance.
    """
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 package not installed. Run: pip install MetaTrader5")
        return None

    if not mt5.initialize():
        logger.error(f"MT5 initialization failed: {mt5.last_error()}")
        return None

    logger.info(f"Connected to MT5: {mt5.terminal_info().name}")

    # Timeframe mapping
    tf_map = {
        'M1': mt5.TIMEFRAME_M1,
        'M5': mt5.TIMEFRAME_M5,
        'M15': mt5.TIMEFRAME_M15,
        'M30': mt5.TIMEFRAME_M30,
        'H1': mt5.TIMEFRAME_H1,
        'H4': mt5.TIMEFRAME_H4,
        'D1': mt5.TIMEFRAME_D1,
    }
    tf = tf_map.get(TIMEFRAME, mt5.TIMEFRAME_M15)

    data = {}

    for symbol in symbols:
        # Try different suffixes: .x (GFT), . (FOREX.com), none
        mt5_symbol = None
        for suffix in ['.x', '.', '']:
            try_symbol = f"{symbol}{suffix}" if suffix else symbol
            if mt5.symbol_select(try_symbol, True):
                mt5_symbol = try_symbol
                break
            else:
                logger.debug(f"  {try_symbol}: Failed to select")

        if mt5_symbol is None:
            logger.warning(f"  {symbol}: Symbol not available (tried .x, ., no suffix)")
            continue

        # Fetch OHLCV data
        rates = mt5.copy_rates_from_pos(mt5_symbol, tf, 0, bars)

        if rates is None or len(rates) == 0:
            logger.warning(f"  {symbol}: No data returned, skipping")
            continue

        # Convert to DataFrame
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')

        # Rename columns to standard format
        df = df.rename(columns={'tick_volume': 'volume'})

        # Keep required columns (spread needed for microstructure features)
        cols_to_keep = ['time', 'open', 'high', 'low', 'close', 'volume']
        if 'spread' in df.columns:
            cols_to_keep.append('spread')
        df = df[[c for c in cols_to_keep if c in df.columns]]

        data[symbol] = df
        logger.info(f"  {symbol}: {len(df)} bars fetched ({df['time'].min()} to {df['time'].max()})")

    mt5.shutdown()

    if not data:
        logger.error("No data fetched from MT5")
        return None

    return data


def generate_returns(prices: np.ndarray) -> np.ndarray:
    """
    Generate forward returns from price series.

    Returns raw percentage returns - train_gpu.py will convert to labels.
    This allows training to experiment with different thresholds.

    Returns:
        np.ndarray of forward returns (next bar's close vs current close)
    """
    # Calculate forward returns (next bar's close vs current close)
    returns = np.zeros(len(prices), dtype=np.float32)
    returns[:-1] = (prices[1:] - prices[:-1]) / prices[:-1]

    # Last bar has no forward return, set to 0
    returns[-1] = 0.0

    return returns


def export_training_data():
    """Main export function."""

    logger.info("=" * 60)
    logger.info("SOVEREIGN V5 - TRAINING DATA EXPORT")
    logger.info("Using EnhancedFeatureEngineer (69 features)")
    logger.info("=" * 60)

    # Step 1: Fetch data from MT5
    logger.info(f"\n[1/4] Fetching {YEARS_OF_DATA} years of {TIMEFRAME} data from MT5...")
    logger.info(f"Symbols: {SYMBOLS}")

    raw_data = fetch_mt5_data(SYMBOLS, BARS_NEEDED)

    if raw_data is None:
        logger.error("Failed to fetch data from MT5. Exiting.")
        return False

    logger.info(f"Successfully fetched data for {len(raw_data)} symbols")

    # Step 2: Initialize EnhancedFeatureEngineer (SAME as live trading)
    logger.info("\n[2/4] Initializing EnhancedFeatureEngineer...")
    feature_engineer = EnhancedFeatureEngineer(
        fast_period=8,
        slow_period=21,
        signal_period=9,
        atr_period=14,
        wavelet='db4',
        wavelet_levels=5,
    )

    # Step 3: Generate features for each symbol
    logger.info("\n[3/4] Generating features...")

    all_features = []
    all_labels = []
    feature_names = None

    for symbol, df in raw_data.items():
        logger.info(f"\n  Processing {symbol}...")

        try:
            # Apply EnhancedFeatureEngineer (exact same as live)
            df_features = feature_engineer.engineer_features(df.copy(), include_wavelet=True)

            # Get feature names (should be same for all symbols)
            current_feature_names = feature_engineer.get_feature_names()

            if feature_names is None:
                feature_names = current_feature_names
                logger.info(f"    Feature count: {len(feature_names)}")
            else:
                # Verify feature alignment
                if current_feature_names != feature_names:
                    logger.warning(f"    Feature mismatch! Expected {len(feature_names)}, got {len(current_feature_names)}")

            # Extract feature matrix
            features = df_features[feature_names].values

            # Get close prices for return calculation
            prices = df_features['close'].values

            # Generate forward returns (train_gpu.py will convert to labels)
            returns = generate_returns(prices)

            # Handle NaN/Inf
            nan_mask = np.isnan(features).any(axis=1) | np.isinf(features).any(axis=1)
            valid_mask = ~nan_mask

            features = features[valid_mask]
            returns = returns[valid_mask]

            all_features.append(features.astype(np.float32))
            all_labels.append(returns)  # Raw returns, not direction labels

            # Stats
            logger.info(f"    Samples: {len(features)}")
            logger.info(f"    Returns: min={returns.min():.6f}, max={returns.max():.6f}, mean={returns.mean():.6f}")

        except Exception as e:
            logger.error(f"    Failed to process {symbol}: {e}")
            import traceback
            traceback.print_exc()
            continue

    if not all_features:
        logger.error("No training data generated!")
        return False

    # Concatenate all data
    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)

    # Verify feature bounds before saving
    logger.info("\n[3.5/4] Verifying feature bounds...")
    bounds_ok = verify_feature_bounds(X, feature_names)
    if not bounds_ok:
        logger.warning("Some features may have unbounded values!")
        logger.warning("Consider running: python scripts/verify_feature_bounds.py")

    logger.info(f"\nTotal samples: {len(X)}")
    logger.info(f"Feature shape: {X.shape}")

    # Train/test split (80/20, temporal)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Create output dict (same format as original training_data.pkl)
    training_data = {
        'train': {
            'features': X_train,
            'labels': y_train,
        },
        'test': {
            'features': X_test,
            'labels': y_test,
        },
        'feature_names': feature_names,
        'metadata': {
            'created_at': datetime.now().isoformat(),
            'symbols': list(raw_data.keys()),
            'timeframe': TIMEFRAME,
            'years_of_data': YEARS_OF_DATA,
            'feature_count': len(feature_names),
            'label_type': 'raw_returns',  # train_gpu.py converts to direction labels
            'feature_engineer': 'EnhancedFeatureEngineer',
            'wavelet': 'db4',
            'wavelet_levels': 5,
            'total_samples': len(X),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
        }
    }

    # Step 4: Save to pickle
    logger.info("\n[4/4] Saving training data...")

    output_path = PROJECT_ROOT / 'training_data_69f.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(training_data, f)

    file_size = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"Saved to: {output_path}")
    logger.info(f"File size: {file_size:.2f} MB")

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("EXPORT COMPLETE")
    logger.info("=" * 60)

    logger.info(f"\nFeature names ({len(feature_names)} total):")
    for i, name in enumerate(feature_names):
        logger.info(f"  {i+1:2d}. {name}")

    # Print return statistics (labels are raw returns, train_gpu.py will convert)
    logger.info(f"\nReturn statistics (raw forward returns):")
    logger.info(f"  Train - min: {y_train.min():.6f}, max: {y_train.max():.6f}, mean: {y_train.mean():.6f}, std: {y_train.std():.6f}")
    logger.info(f"  Test  - min: {y_test.min():.6f}, max: {y_test.max():.6f}, mean: {y_test.mean():.6f}, std: {y_test.std():.6f}")

    logger.info(f"\n" + "=" * 60)
    logger.info("NEXT STEPS:")
    logger.info("=" * 60)
    logger.info("1. Upload training_data_69f.pkl to RunPod")
    logger.info("2. Run: python train_gpu.py --data training_data_69f.pkl")
    logger.info("   Or:  python train_gpu_mamba_ssm.py --data training_data_69f.pkl")
    logger.info("3. Download trained models from models/ folder")

    return True


if __name__ == '__main__':
    success = export_training_data()
    sys.exit(0 if success else 1)
