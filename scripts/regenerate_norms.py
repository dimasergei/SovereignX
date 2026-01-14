#!/usr/bin/env python3
"""
Regenerate Normalization Files for 69 Features

This script regenerates the .npz normalization files that the ML models
use during inference. Run this after updating from 52 to 69 features.

Usage:
    python scripts/regenerate_norms.py [--data path/to/training_data.pkl]

Output Files:
    models/hirevae_norm.npz  - Mean/std for HireVAE (69 features)
    models/meta_norm.npz     - Mean/std for MetaLearner (69 features)

Requirements:
    - numpy
    - pandas (optional, for loading from CSV)
"""

import sys
import pickle
import logging
from pathlib import Path
from typing import Tuple, Optional

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('RegenerateNorms')

# Import numpy
try:
    import numpy as np
except ImportError:
    logger.error("numpy is required. Install with: pip install numpy")
    sys.exit(1)

# Paths
MODELS_DIR = PROJECT_ROOT / 'models'
DEFAULT_DATA_PATH = PROJECT_ROOT / 'training_data_69f.pkl'

# Expected feature count
EXPECTED_FEATURES = 69


def load_training_data(data_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load training data from pickle file."""
    logger.info(f"Loading training data from {data_path}")

    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    if isinstance(data, dict):
        if 'train' in data:
            X_train = data['train']['features']
            X_test = data.get('test', {}).get('features', X_train[:1000])
        elif 'features' in data:
            X = data['features']
            split = int(len(X) * 0.8)
            X_train = X[:split]
            X_test = X[split:]
        else:
            raise ValueError(f"Unknown data format. Keys: {data.keys()}")
    else:
        raise ValueError(f"Expected dict, got {type(data)}")

    logger.info(f"Loaded: X_train shape = {X_train.shape}")
    return X_train, X_test


def generate_synthetic_features(n_samples: int = 100000) -> np.ndarray:
    """Generate synthetic feature data if no training data available."""
    logger.warning("Generating synthetic training data (69 features)")
    logger.warning("For best results, use actual training data!")

    np.random.seed(42)

    # Generate realistic distributions for each feature category
    features = np.zeros((n_samples, EXPECTED_FEATURES), dtype=np.float32)

    # Price features (0-7): small returns, normalized ranges
    features[:, 0:2] = np.random.randn(n_samples, 2) * 0.01  # returns
    features[:, 2:8] = np.random.randn(n_samples, 6) * 0.02  # ranges, shadows

    # Momentum features (8-20): normalized indicators
    features[:, 8:13] = np.random.randn(n_samples, 5) * 0.02  # EMA ratios
    features[:, 13:21] = np.random.randn(n_samples, 8) * 0.5   # MACD, RSI, ROC

    # Volatility features (21-32): positive values
    features[:, 21:33] = np.abs(np.random.randn(n_samples, 12)) * 0.02

    # Volume features (33-38): ratio around 1.0
    features[:, 33:39] = 1.0 + np.random.randn(n_samples, 6) * 0.3

    # Wavelet features (39-61): decomposition coefficients
    features[:, 39:62] = np.random.randn(n_samples, 23) * 0.01

    # Microstructure features (62-64): spreads, volatility
    features[:, 62:65] = np.abs(np.random.randn(n_samples, 3)) * 0.001

    # Statistical features (65-68): skew, kurtosis, autocorr
    features[:, 65] = np.random.randn(n_samples) * 0.5  # skewness
    features[:, 66] = 3.0 + np.random.randn(n_samples) * 1.0  # kurtosis (centered at 3)
    features[:, 67:69] = np.random.randn(n_samples, 2) * 0.3  # autocorrelation

    return features


def compute_normalization_params(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean and std for normalization."""
    # Compute along axis 0 (across samples)
    if len(X.shape) == 3:
        # (batch, seq, features) -> flatten to (batch*seq, features)
        X_flat = X.reshape(-1, X.shape[-1])
    else:
        X_flat = X

    mean = np.nanmean(X_flat, axis=0)
    std = np.nanstd(X_flat, axis=0)

    # Prevent division by zero
    std = np.where(std < 1e-8, 1.0, std)

    return mean.astype(np.float32), std.astype(np.float32)


def save_normalization_files(mean: np.ndarray, std: np.ndarray):
    """Save normalization files for both HireVAE and MetaLearner."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # HireVAE normalization
    hirevae_path = MODELS_DIR / 'hirevae_norm.npz'
    np.savez(hirevae_path, mean=mean, std=std)
    logger.info(f"Saved: {hirevae_path} ({len(mean)} features)")

    # MetaLearner normalization (same features)
    meta_path = MODELS_DIR / 'meta_norm.npz'
    np.savez(meta_path, mean=mean, std=std)
    logger.info(f"Saved: {meta_path} ({len(mean)} features)")


def verify_normalization_files():
    """Verify the saved normalization files."""
    logger.info("\nVerifying saved files:")

    for name in ['hirevae_norm.npz', 'meta_norm.npz']:
        path = MODELS_DIR / name
        if path.exists():
            data = np.load(path)
            mean_len = len(data['mean'])
            std_len = len(data['std'])

            if mean_len == EXPECTED_FEATURES and std_len == EXPECTED_FEATURES:
                logger.info(f"  ✓ {name}: {mean_len} features (correct)")
            else:
                logger.warning(f"  ✗ {name}: {mean_len} features (expected {EXPECTED_FEATURES})")
        else:
            logger.error(f"  ✗ {name}: NOT FOUND")


def main(data_path: Optional[Path] = None):
    """Main function to regenerate normalization files."""
    logger.info("="*60)
    logger.info("REGENERATE NORMALIZATION FILES FOR 69 FEATURES")
    logger.info("="*60)

    # Determine data source
    if data_path and data_path.exists():
        X_train, _ = load_training_data(data_path)
    elif DEFAULT_DATA_PATH.exists():
        X_train, _ = load_training_data(DEFAULT_DATA_PATH)
    else:
        logger.warning(f"No training data found at {DEFAULT_DATA_PATH}")
        logger.warning("Using synthetic data for normalization parameters")
        X_train = generate_synthetic_features(n_samples=100000)

    # Validate feature count
    if len(X_train.shape) == 3:
        n_features = X_train.shape[2]
    else:
        n_features = X_train.shape[1]

    logger.info(f"Feature count: {n_features}")

    if n_features != EXPECTED_FEATURES:
        logger.warning(f"Expected {EXPECTED_FEATURES} features, got {n_features}")
        if n_features < EXPECTED_FEATURES:
            logger.error("Cannot generate normalization for fewer features than expected!")
            logger.error("Please regenerate training data with EnhancedFeatureEngineer")
            return 1

    # Compute normalization parameters
    logger.info("Computing mean and std...")
    mean, std = compute_normalization_params(X_train)

    logger.info(f"Mean range: [{mean.min():.6f}, {mean.max():.6f}]")
    logger.info(f"Std range:  [{std.min():.6f}, {std.max():.6f}]")

    # Check for suspicious values
    zero_std_count = np.sum(std < 1e-6)
    if zero_std_count > 0:
        logger.warning(f"Found {zero_std_count} features with near-zero std (set to 1.0)")

    # Save files
    save_normalization_files(mean, std)

    # Verify
    verify_normalization_files()

    logger.info("\n" + "="*60)
    logger.info("NORMALIZATION FILES REGENERATED SUCCESSFULLY")
    logger.info("="*60)
    logger.info(f"Files saved to: {MODELS_DIR}")
    logger.info("The ML models will now use 69 features during inference.")

    return 0


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Regenerate normalization files for 69 features',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Use default training data (training_data_69f.pkl)
    python scripts/regenerate_norms.py

    # Use specific training data file
    python scripts/regenerate_norms.py --data path/to/training_data.pkl

    # Generate synthetic data if no training data available
    python scripts/regenerate_norms.py --synthetic

Note:
    For best results, use actual training data that was generated
    with EnhancedFeatureEngineer (69 features).
        """
    )
    parser.add_argument('--data', type=str, default=None,
                        help='Path to training data pickle file')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic data (if no training data available)')

    args = parser.parse_args()

    data_path = None
    if args.data:
        data_path = Path(args.data)
        if not data_path.is_absolute():
            data_path = PROJECT_ROOT / args.data

    sys.exit(main(data_path))
