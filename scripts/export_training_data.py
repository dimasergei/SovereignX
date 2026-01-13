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

# Label generation threshold (same as train_gpu.py)
LABEL_THRESHOLD = 0.001  # 0.1% move threshold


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


def generate_labels(prices: np.ndarray, threshold: float = LABEL_THRESHOLD) -> np.ndarray:
    """
    Generate classification labels from price series.

    Labels:
        0 = Sell (next return < -threshold)
        1 = Hold (next return within threshold)
        2 = Buy (next return > threshold)
    """
    # Calculate forward returns (next bar's close vs current close)
    returns = np.zeros(len(prices))
    returns[:-1] = (prices[1:] - prices[:-1]) / prices[:-1]

    # Generate labels
    labels = np.ones(len(prices), dtype=np.int64)  # Default: Hold
    labels[returns > threshold] = 2   # Buy
    labels[returns < -threshold] = 0  # Sell

    # Last bar has no forward return, set to Hold
    labels[-1] = 1

    return labels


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

            # Get close prices for label generation
            prices = df_features['close'].values

            # Generate labels
            labels = generate_labels(prices, LABEL_THRESHOLD)

            # Handle NaN/Inf
            nan_mask = np.isnan(features).any(axis=1) | np.isinf(features).any(axis=1)
            valid_mask = ~nan_mask

            features = features[valid_mask]
            labels = labels[valid_mask]

            all_features.append(features.astype(np.float32))
            all_labels.append(labels)

            # Stats
            label_counts = np.bincount(labels, minlength=3)
            logger.info(f"    Samples: {len(features)}")
            logger.info(f"    Labels: Sell={label_counts[0]}, Hold={label_counts[1]}, Buy={label_counts[2]}")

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
            'label_threshold': LABEL_THRESHOLD,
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

    # Print label distribution
    train_counts = np.bincount(y_train, minlength=3)
    test_counts = np.bincount(y_test, minlength=3)
    logger.info(f"\nLabel distribution:")
    logger.info(f"  Train - Sell: {train_counts[0]}, Hold: {train_counts[1]}, Buy: {train_counts[2]}")
    logger.info(f"  Test  - Sell: {test_counts[0]}, Hold: {test_counts[1]}, Buy: {test_counts[2]}")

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
