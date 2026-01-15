#!/usr/bin/env python3
"""
Pre-training verification - catches mismatches BEFORE wasting GPU hours.
Run this on RunPod before train_gpu.py
"""

import sys
import torch
import numpy as np
import pandas as pd
import pickle
from pathlib import Path


def verify_all():
    errors = []
    warnings = []

    print('=' * 70)
    print('PRE-TRAINING VERIFICATION')
    print('=' * 70)

    # 1. Check data file exists
    print('\n[1/8] Checking data file...')
    data_path = Path('mt5_ohlcv_mtf.pkl')
    if not data_path.exists():
        errors.append('mt5_ohlcv_mtf.pkl not found')
    else:
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        print(f'  ✓ Loaded {len(data)} symbols')

        # Check timeframes
        sample_symbol = list(data.keys())[0]
        tfs = list(data[sample_symbol].keys())
        print(f'  ✓ Timeframes: {tfs}')

        required_tfs = ['M5', 'M15', 'H1', 'H4', 'D1']
        missing_tfs = [tf for tf in required_tfs if tf not in tfs]
        if missing_tfs:
            errors.append(f'Missing required timeframes: {missing_tfs}')

    # 2. Check feature engineering
    print('\n[2/8] Checking feature engineering...')
    try:
        from data.enhanced_feature_engineer import EnhancedFeatureEngineer
        engineer = EnhancedFeatureEngineer()

        # Test with sample data
        sample_data = data[sample_symbol]
        features = engineer.engineer_features_mtf(sample_data, primary_tf='H1')

        feature_cols = [c for c in features.columns if c != 'time']
        n_features = len(feature_cols)
        print(f'  ✓ Feature count: {n_features}')

        if n_features != 133:
            errors.append(f'Expected 133 features, got {n_features}')

        # Check for NaN
        nan_count = features[feature_cols].isna().sum().sum()
        if nan_count > 0:
            warnings.append(f'{nan_count} NaN values in features (will be filled with 0)')

        # Check bounds
        max_abs = features[feature_cols].abs().max().max()
        if max_abs > 100:
            errors.append(f'Unbounded features detected: max_abs={max_abs:.2f}')
        else:
            print(f'  ✓ All features bounded (max_abs={max_abs:.2f})')

        # Save feature column order
        Path('models').mkdir(exist_ok=True)
        with open('models/feature_columns.txt', 'w') as f:
            f.write('\n'.join(feature_cols))
        print(f'  ✓ Saved feature column order to models/feature_columns.txt')

    except Exception as e:
        errors.append(f'Feature engineering failed: {e}')

    # 3. Check model architecture
    print('\n[3/8] Checking model architecture...')
    try:
        from models.temporal.mamba_ssm_financial import FinancialMamba2, MAMBA2_AVAILABLE

        if not MAMBA2_AVAILABLE:
            errors.append('Mamba2 not installed. Run: pip install mamba-ssm>=2.0.0')
        else:
            model = FinancialMamba2(input_size=133)
            print(f'  ✓ FinancialMamba2 initialized')
            print(f'  ✓ Input size: {model.input_size}')
            print(f'  ✓ Timeframe heads: {model.tf_names}')

            # Test forward pass
            dummy_input = torch.randn(2, 100, 133)
            output = model(dummy_input, timeframe='H1')
            print(f'  ✓ Forward pass successful')
            print(f'    Direction shape: {output["direction"].shape}')
            print(f'    Magnitude shape: {output["magnitude"].shape}')
            print(f'    Confidence shape: {output["confidence"].shape}')

            del model
            torch.cuda.empty_cache()

    except Exception as e:
        errors.append(f'Model architecture failed: {e}')

    # 4. Check HireVAE
    print('\n[4/8] Checking HireVAE...')
    try:
        from models.regime.hirevae import HireVAE
        hirevae = HireVAE(input_size=133, num_regimes=8)
        print(f'  ✓ HireVAE initialized with 8 regimes')

        dummy = torch.randn(2, 100, 133)
        recon, mu, logvar, regime_probs = hirevae(dummy)
        print(f'  ✓ Forward pass successful')
        print(f'    Regime probs shape: {regime_probs.shape}')
        print(f'    Reconstruction shape: {recon.shape}')

    except Exception as e:
        errors.append(f'HireVAE failed: {e}')

    # 5. Check GPU
    print('\n[5/8] Checking GPU...')
    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        print(f'  ✓ CUDA available: {n_gpus} GPU(s)')
        for i in range(n_gpus):
            props = torch.cuda.get_device_properties(i)
            print(f'    GPU {i}: {props.name}, {props.total_memory / 1e9:.1f} GB')
    else:
        errors.append('CUDA not available')

    # 6. Check training config
    print('\n[6/8] Checking training config...')
    try:
        from train_gpu import CONFIG
        print(f'  ✓ CONFIG loaded')
        print(f'    input_size: {CONFIG.get("input_size", "NOT SET")}')
        print(f'    seq_len: {CONFIG.get("seq_len", "NOT SET")}')
        print(f'    epochs: {CONFIG.get("epochs", "NOT SET")}')
        print(f'    batch_size: {CONFIG.get("batch_size", "NOT SET")}')

        if CONFIG.get('input_size') != 133:
            errors.append(f'CONFIG input_size={CONFIG.get("input_size")}, expected 133')

    except Exception as e:
        errors.append(f'Could not load CONFIG: {e}')

    # 7. Check dependencies
    print('\n[7/8] Checking dependencies...')
    deps = {
        'torch': '2.1.0',
        'mamba_ssm': '2.0.0',
        'einops': '0.7.0',
        'pandas': '2.0.0',
        'numpy': '1.24.0',
        'pywt': '1.4.0',
    }
    for pkg, min_ver in deps.items():
        try:
            mod = __import__(pkg)
            ver = getattr(mod, '__version__', 'unknown')
            print(f'  ✓ {pkg}: {ver}')
        except ImportError:
            errors.append(f'{pkg} not installed')

    # 8. Estimate training size
    print('\n[8/8] Estimating training size...')
    total_bars = 0
    for symbol, tf_data in data.items():
        for tf, df in tf_data.items():
            if df is not None:
                total_bars += len(df)

    est_samples = total_bars * 0.8  # ~80% usable after sequence creation
    est_time_h100 = est_samples / 1_000_000 * 0.5  # ~0.5 hr per 1M samples on H100
    est_time_b200 = est_time_h100 * 0.6  # B200 ~40% faster

    print(f'  Total bars: {total_bars:,}')
    print(f'  Estimated samples: {est_samples:,.0f}')
    print(f'  Estimated time (1x H100): {est_time_h100:.1f} hours')
    print(f'  Estimated time (1x B200): {est_time_b200:.1f} hours')
    print(f'  Estimated time (2x B200): {est_time_b200/1.8:.1f} hours')

    # Summary
    print('\n' + '=' * 70)
    if errors:
        print('❌ VERIFICATION FAILED')
        print('=' * 70)
        print('\nErrors (must fix):')
        for e in errors:
            print(f'  ❌ {e}')
    else:
        print('✅ VERIFICATION PASSED')
        print('=' * 70)

    if warnings:
        print('\nWarnings (non-blocking):')
        for w in warnings:
            print(f'  ⚠️ {w}')

    if not errors:
        print('\n✅ Ready to train!')
        print('   Run: python train_gpu.py --raw-data mt5_ohlcv_mtf.pkl')

    return len(errors) == 0


if __name__ == '__main__':
    success = verify_all()
    sys.exit(0 if success else 1)
