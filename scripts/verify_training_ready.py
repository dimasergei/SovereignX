#!/usr/bin/env python3
"""
Verify Training Environment is Ready
=====================================

Run before training to check:
1. Data file exists and has correct structure
2. All required packages are installed
3. GPU is available (optional but recommended)
4. Models can be imported

Usage:
    python scripts/verify_training_ready.py --data mt5_ohlcv_mtf.pkl
"""

import argparse
import pickle
import sys
from pathlib import Path


def check_data(data_path: str) -> bool:
    """Verify data file structure."""
    print(f'\n[1] Checking data file: {data_path}')

    if not Path(data_path).exists():
        print(f'   ERROR: Data file not found: {data_path}')
        return False

    with open(data_path, 'rb') as f:
        data = pickle.load(f)

    symbols = list(data.keys())
    print(f'   Symbols: {len(symbols)}')

    # Check structure
    sample_symbol = symbols[0]
    timeframes = list(data[sample_symbol].keys())
    print(f'   Timeframes in {sample_symbol}: {timeframes}')

    required_tfs = ['M5', 'M15', 'H1', 'H4', 'D1']
    missing = [tf for tf in required_tfs if tf not in timeframes]
    if missing:
        print(f'   WARNING: Missing timeframes: {missing}')

    # Count total bars
    total_bars = 0
    for symbol, tf_data in data.items():
        for tf, df in tf_data.items():
            if df is not None:
                total_bars += len(df)
    print(f'   Total bars: {total_bars:,}')

    if total_bars < 100000:
        print('   WARNING: Less than 100K bars - may not be enough for training')

    print('   OK')
    return True


def check_packages() -> bool:
    """Verify required packages are installed."""
    print('\n[2] Checking required packages')

    required = [
        ('torch', 'PyTorch'),
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'scikit-learn'),
    ]

    optional = [
        ('mamba_ssm', 'Mamba2 SSM'),
        ('causal_conv1d', 'Causal Conv1D'),
    ]

    all_ok = True

    for pkg, name in required:
        try:
            __import__(pkg)
            print(f'   {name}: OK')
        except ImportError:
            print(f'   {name}: MISSING (required)')
            all_ok = False

    for pkg, name in optional:
        try:
            __import__(pkg)
            print(f'   {name}: OK (optional)')
        except ImportError:
            print(f'   {name}: Not installed (optional - LSTM fallback will be used)')

    return all_ok


def check_gpu() -> bool:
    """Check GPU availability."""
    print('\n[3] Checking GPU')

    try:
        import torch
        if torch.cuda.is_available():
            print(f'   CUDA available: Yes')
            print(f'   GPU count: {torch.cuda.device_count()}')
            for i in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(i)
                mem = torch.cuda.get_device_properties(i).total_memory / 1e9
                print(f'   GPU {i}: {name} ({mem:.1f} GB)')
            return True
        else:
            print('   CUDA available: No (CPU training will be slow)')
            return False
    except ImportError:
        print('   PyTorch not installed')
        return False


def check_models() -> bool:
    """Verify model imports work."""
    print('\n[4] Checking model imports')

    try:
        from data.enhanced_feature_engineer import EnhancedFeatureEngineer
        print('   EnhancedFeatureEngineer: OK')
    except Exception as e:
        print(f'   EnhancedFeatureEngineer: FAILED ({e})')
        return False

    try:
        from models.temporal.mamba_ssm_financial import FinancialMamba2
        print('   FinancialMamba2: OK')
    except Exception as e:
        print(f'   FinancialMamba2: FAILED ({e})')
        return False

    try:
        from models.regime.hirevae import HireVAE
        print('   HireVAE: OK')
    except Exception as e:
        print(f'   HireVAE: FAILED ({e})')
        return False

    try:
        from models.ensemble_attention import AttentionMetaLearner
        print('   AttentionMetaLearner: OK')
    except Exception as e:
        print(f'   AttentionMetaLearner: FAILED ({e})')
        return False

    return True


def check_feature_generation(data_path: str) -> bool:
    """Test feature generation on sample data."""
    print('\n[5] Testing feature generation')

    try:
        from data.enhanced_feature_engineer import EnhancedFeatureEngineer

        with open(data_path, 'rb') as f:
            data = pickle.load(f)

        # Get first symbol with H1 data
        sample_symbol = None
        for symbol, tf_data in data.items():
            if 'H1' in tf_data and tf_data['H1'] is not None and len(tf_data['H1']) > 100:
                sample_symbol = symbol
                break

        if sample_symbol is None:
            print('   No symbol with H1 data found')
            return False

        print(f'   Testing with {sample_symbol}...')

        engineer = EnhancedFeatureEngineer()
        features = engineer.engineer_features_mtf(data[sample_symbol], primary_tf='H1')

        feature_cols = [c for c in features.columns if c != 'time']
        print(f'   Features generated: {len(feature_cols)}')

        if len(feature_cols) != 133:
            print(f'   WARNING: Expected 133 features, got {len(feature_cols)}')

        print('   OK')
        return True

    except Exception as e:
        print(f'   FAILED: {e}')
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='mt5_ohlcv_mtf.pkl',
                        help='Path to data file')
    args = parser.parse_args()

    print('=' * 60)
    print('SOVEREIGN V5 - PRE-TRAINING VERIFICATION')
    print('=' * 60)

    results = []
    results.append(('Data file', check_data(args.data)))
    results.append(('Packages', check_packages()))
    results.append(('GPU', check_gpu()))
    results.append(('Model imports', check_models()))
    results.append(('Feature generation', check_feature_generation(args.data)))

    print('\n' + '=' * 60)
    print('SUMMARY')
    print('=' * 60)

    all_ok = True
    for name, ok in results:
        status = 'PASS' if ok else 'FAIL'
        print(f'   {name}: {status}')
        if not ok and name not in ['GPU']:  # GPU is optional
            all_ok = False

    if all_ok:
        print('\nReady to train!')
        print('Run: torchrun --nproc_per_node=2 train_gpu.py --raw-data ' + args.data)
        return 0
    else:
        print('\nFix issues above before training.')
        return 1


if __name__ == '__main__':
    sys.exit(main())
