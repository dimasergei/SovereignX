#!/usr/bin/env python3
"""
Train all cutting-edge ML models in the correct order.

Order matters:
1. Pre-train (MAE) - learns general representations without labels
2. HireVAE (regime) - no dependencies, replaces HMM
3. Mamba (temporal) - can use pre-trained weights, replaces LSTM/Transformer
4. Decision Transformer - needs trajectory data, complements PPO
5. Meta-Learner - needs other models' outputs, combines all predictions

Usage:
    python scripts/train_cutting_edge.py                    # Train all
    python scripts/train_cutting_edge.py --skip-pretrain    # Skip MAE
    python scripts/train_cutting_edge.py --skip-existing    # Skip if model exists
    python scripts/train_cutting_edge.py --symbols XAUUSD   # Single symbol
    python scripts/train_cutting_edge.py --fast             # Quick training (10 epochs)
"""

import argparse
import logging
import sys
import os
from pathlib import Path
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
)
logger = logging.getLogger('CuttingEdgeTrainer')


def check_dependencies() -> bool:
    """Check all required dependencies are installed."""
    missing = []

    try:
        import torch
        logger.info(f"  PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            logger.info(f"  CUDA: {torch.version.cuda} ({torch.cuda.get_device_name(0)})")
        else:
            logger.info("  CUDA: Not available (CPU mode)")
    except ImportError:
        missing.append("torch (pip install torch)")

    try:
        import numpy
        logger.info(f"  NumPy: {numpy.__version__}")
    except ImportError:
        missing.append("numpy (pip install numpy)")

    try:
        import pandas
        logger.info(f"  Pandas: {pandas.__version__}")
    except ImportError:
        missing.append("pandas (pip install pandas)")

    try:
        from einops import rearrange
        logger.info("  einops: Available")
    except ImportError:
        missing.append("einops (pip install einops)")

    try:
        import pywt
        logger.info("  PyWavelets: Available")
    except ImportError:
        logger.warning("  PyWavelets: Not installed (wavelet features disabled)")

    if missing:
        logger.error(f"\nMissing dependencies: {', '.join(missing)}")
        return False

    return True


def ensure_directories():
    """Ensure all model storage directories exist."""
    dirs = [
        'storage/models/pretrained',
        'storage/models/regime',
        'storage/models/mamba',
        'storage/models/decision_transformer',
        'storage/models/meta_learner',
        'storage/models/ensemble',
    ]

    for d in dirs:
        path = PROJECT_ROOT / d
        path.mkdir(parents=True, exist_ok=True)

    logger.info("Storage directories verified")


def load_and_prepare_data(symbols: list, years: int):
    """Load market data and apply feature engineering."""
    from scripts.train_models import generate_synthetic_data, fetch_mt5_data, add_features

    logger.info(f"Loading data for {symbols}, {years} years...")

    # Calculate bars needed
    bars_needed = int(24 * 365 * years)

    # Try MT5 first, fall back to synthetic
    data = fetch_mt5_data(symbols, 'H1', bars_needed)

    if data is None:
        logger.info("MT5 unavailable, using synthetic data")
        data = generate_synthetic_data(symbols, bars_needed)
    else:
        logger.info(f"Loaded real MT5 data for {len(data)} symbols")

    if not data:
        return None, None

    # Add features
    logger.info("Engineering features...")
    for symbol in list(data.keys()):
        try:
            data[symbol] = add_features(data[symbol])
            # Clean NaN/Inf
            import numpy as np
            df = data[symbol]
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.dropna()
            data[symbol] = df
            logger.info(f"  {symbol}: {len(df)} rows, {df.shape[1]} features")
        except Exception as e:
            logger.warning(f"  {symbol}: Failed - {e}")
            del data[symbol]

    if not data:
        return None, None

    # Split train/test (80/20 temporal)
    train_data = {}
    test_data = {}

    for symbol, df in data.items():
        split_idx = int(len(df) * 0.8)
        train_data[symbol] = df.iloc[:split_idx].copy()
        test_data[symbol] = df.iloc[split_idx:].copy()

    return train_data, test_data


def train_step(name: str, train_func, train_data, config: dict, model_path: Path, skip_existing: bool):
    """Execute a single training step with error handling."""
    if skip_existing and model_path.exists():
        size = model_path.stat().st_size / 1024
        logger.info(f"  Skipping (exists): {model_path.name} ({size:.1f} KB)")
        return True

    try:
        model = train_func(train_data, config)
        if model is not None:
            logger.info(f"  Success: Model saved")
            return True
        else:
            logger.warning(f"  Warning: Training returned None")
            return False
    except Exception as e:
        logger.error(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Train all cutting-edge ML models in correct order',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/train_cutting_edge.py                      # Train all models
    python scripts/train_cutting_edge.py --fast               # Quick training (10 epochs)
    python scripts/train_cutting_edge.py --skip-pretrain      # Skip MAE pre-training
    python scripts/train_cutting_edge.py --skip-existing      # Skip already-trained models
    python scripts/train_cutting_edge.py --symbols XAUUSD     # Single symbol
    python scripts/train_cutting_edge.py --only hirevae,mamba # Train specific models
        """
    )

    parser.add_argument(
        '--symbols', type=str, default='XAUUSD,EURUSD,NAS100,BTCUSD',
        help='Comma-separated symbols to train on'
    )
    parser.add_argument(
        '--years', type=int, default=2,
        help='Years of historical data'
    )
    parser.add_argument(
        '--skip-pretrain', action='store_true',
        help='Skip MAE pre-training step'
    )
    parser.add_argument(
        '--skip-existing', action='store_true',
        help='Skip training if model file already exists'
    )
    parser.add_argument(
        '--fast', action='store_true',
        help='Quick training mode (10 epochs instead of 50-100)'
    )
    parser.add_argument(
        '--only', type=str, default=None,
        help='Train only specific models (comma-separated: pretrain,hirevae,mamba,dt,meta)'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Check setup without training'
    )

    args = parser.parse_args()

    symbols = [s.strip() for s in args.symbols.split(',')]
    only_models = set(args.only.split(',')) if args.only else None

    # Header
    logger.info("=" * 70)
    logger.info("SOVEREIGN V5 - CUTTING-EDGE ML TRAINING PIPELINE")
    logger.info("=" * 70)
    logger.info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Symbols: {symbols}")
    logger.info(f"Years: {args.years}")
    logger.info(f"Fast mode: {args.fast}")
    if only_models:
        logger.info(f"Only training: {only_models}")

    # Check dependencies
    logger.info("\nChecking dependencies...")
    if not check_dependencies():
        return 1

    # Ensure directories
    ensure_directories()

    if args.dry_run:
        logger.info("\nDry run - skipping actual training")
        return 0

    # Load data
    logger.info("\n" + "=" * 70)
    logger.info("STEP 0: Loading and Preparing Data")
    logger.info("=" * 70)

    train_data, test_data = load_and_prepare_data(symbols, args.years)

    if not train_data:
        logger.error("Failed to load training data!")
        return 1

    total_rows = sum(len(df) for df in train_data.values())
    logger.info(f"Total training samples: {total_rows:,}")

    # Training configs
    base_epochs = 10 if args.fast else 50
    pretrain_epochs = 20 if args.fast else 100

    results = {}

    # 1. Pre-train (MAE)
    if not args.skip_pretrain and (only_models is None or 'pretrain' in only_models):
        logger.info("\n" + "=" * 70)
        logger.info("STEP 1: Self-Supervised Pre-training (MAE)")
        logger.info("=" * 70)
        logger.info("Learning robust market representations without labels...")

        from scripts.train_models import train_pretrain, TRAINING_CONFIG

        config = TRAINING_CONFIG['pretrain'].copy()
        config['epochs'] = pretrain_epochs

        results['pretrain'] = train_step(
            'MAE Pre-training',
            train_pretrain,
            train_data,
            config,
            PROJECT_ROOT / 'storage/models/pretrained/mae_encoder.pt',
            args.skip_existing
        )

    # 2. HireVAE (regime detection)
    if only_models is None or 'hirevae' in only_models:
        logger.info("\n" + "=" * 70)
        logger.info("STEP 2: HireVAE Regime Detection")
        logger.info("=" * 70)
        logger.info("Neural regime detection (replaces HMM)...")

        from scripts.train_models import train_hirevae, TRAINING_CONFIG

        config = TRAINING_CONFIG['hirevae'].copy()
        config['epochs'] = pretrain_epochs

        results['hirevae'] = train_step(
            'HireVAE',
            train_hirevae,
            train_data,
            config,
            PROJECT_ROOT / 'storage/models/regime/hirevae.pt',
            args.skip_existing
        )

    # 3. Mamba (temporal modeling)
    if only_models is None or 'mamba' in only_models:
        logger.info("\n" + "=" * 70)
        logger.info("STEP 3: Mamba (Selective State Space)")
        logger.info("=" * 70)
        logger.info("O(n) temporal modeling (replaces LSTM/Transformer)...")

        from scripts.train_models import train_mamba, TRAINING_CONFIG

        config = TRAINING_CONFIG['mamba'].copy()
        config['epochs'] = base_epochs

        results['mamba'] = train_step(
            'Mamba',
            train_mamba,
            train_data,
            config,
            PROJECT_ROOT / 'storage/models/mamba/financial_mamba.pt',
            args.skip_existing
        )

    # 4. Decision Transformer (offline RL)
    if only_models is None or 'dt' in only_models:
        logger.info("\n" + "=" * 70)
        logger.info("STEP 4: Decision Transformer (Offline RL)")
        logger.info("=" * 70)
        logger.info("Sequence modeling for trading (complements PPO)...")

        from scripts.train_models import train_decision_transformer, TRAINING_CONFIG

        config = TRAINING_CONFIG['dt'].copy()
        config['epochs'] = base_epochs

        results['dt'] = train_step(
            'Decision Transformer',
            train_decision_transformer,
            train_data,
            config,
            PROJECT_ROOT / 'storage/models/decision_transformer/dt_trader.pt',
            args.skip_existing
        )

    # 5. Attention Meta-Learner
    if only_models is None or 'meta' in only_models:
        logger.info("\n" + "=" * 70)
        logger.info("STEP 5: Attention Meta-Learner")
        logger.info("=" * 70)
        logger.info("Dynamic model weighting based on market context...")

        from scripts.train_models import train_attention_meta_learner, TRAINING_CONFIG

        config = TRAINING_CONFIG['meta'].copy()
        config['epochs'] = base_epochs

        results['meta'] = train_step(
            'Meta-Learner',
            train_attention_meta_learner,
            train_data,
            config,
            PROJECT_ROOT / 'storage/models/meta_learner/attention_meta.pt',
            args.skip_existing
        )

    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE - MODEL STATUS")
    logger.info("=" * 70)

    models = [
        ('MAE Pre-trained', 'storage/models/pretrained/mae_encoder.pt', 'pretrain'),
        ('HireVAE', 'storage/models/regime/hirevae.pt', 'hirevae'),
        ('Mamba', 'storage/models/mamba/financial_mamba.pt', 'mamba'),
        ('Decision Transformer', 'storage/models/decision_transformer/dt_trader.pt', 'dt'),
        ('Meta-Learner', 'storage/models/meta_learner/attention_meta.pt', 'meta'),
    ]

    success_count = 0
    for name, path, key in models:
        p = PROJECT_ROOT / path
        if p.exists():
            size = p.stat().st_size / 1024
            status = results.get(key, 'skipped')
            if status is True:
                logger.info(f"  [OK] {name}: {size:.1f} KB (trained)")
                success_count += 1
            else:
                logger.info(f"  [OK] {name}: {size:.1f} KB (existed)")
                success_count += 1
        else:
            status = results.get(key, 'not trained')
            if status is False:
                logger.info(f"  [FAIL] {name}: Training failed")
            else:
                logger.info(f"  [--] {name}: Not trained")

    logger.info(f"\nModels ready: {success_count}/{len(models)}")
    logger.info(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Next steps
    logger.info("\n" + "=" * 70)
    logger.info("NEXT STEPS")
    logger.info("=" * 70)
    logger.info("1. Update signals/ml_signal_adapter.py to use new models")
    logger.info("2. Test with: python -c \"from models import *; print('OK')\"")
    logger.info("3. Run live: python main.py --mode live")

    return 0 if success_count > 0 else 1


if __name__ == '__main__':
    sys.exit(main())
