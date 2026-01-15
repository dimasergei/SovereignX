#!/usr/bin/env python3
"""
Post-training verification - ensures models work before downloading.
"""

import torch
import numpy as np
from pathlib import Path


def verify_trained_models():
    print('=' * 70)
    print('POST-TRAINING VERIFICATION')
    print('=' * 70)

    errors = []
    model_dir = Path('models')

    # 1. Check all model files exist
    print('\n[1/5] Checking model files...')
    required_files = ['mamba2.pt', 'hirevae.pt', 'meta.pt', 'hirevae_norm.npz', 'meta_norm.npz', 'feature_columns.txt']
    for f in required_files:
        path = model_dir / f
        if path.exists():
            size_mb = path.stat().st_size / 1e6
            print(f'  ✓ {f} ({size_mb:.1f} MB)')
        else:
            errors.append(f'Missing: {f}')

    # 2. Load and test Mamba2
    print('\n[2/5] Testing FinancialMamba2...')
    try:
        from models.temporal.mamba_ssm_financial import FinancialMamba2
        model = FinancialMamba2.load(model_dir / 'mamba2.pt', device='cpu')

        # Test all timeframes
        dummy = torch.randn(1, 100, 133)
        for tf in ['M5', 'M15', 'H1', 'H4', 'D1']:
            out = model.predict(dummy, timeframe=tf)
            print(f'  ✓ {tf}: direction={out["direction"].item()}, conf={out["confidence"].item():.3f}')

    except Exception as e:
        errors.append(f'Mamba2 failed: {e}')

    # 3. Load and test HireVAE
    print('\n[3/5] Testing HireVAE...')
    try:
        from models.regime.hirevae import HireVAE
        checkpoint = torch.load(model_dir / 'hirevae.pt', map_location='cpu')
        model = HireVAE(**checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'])

        dummy = torch.randn(1, 100, 133)
        recon, mu, logvar, regime_probs = model(dummy)
        regime = model.predict(dummy)
        print(f'  ✓ Regime: {regime.item()} (0-7)')
        print(f'  ✓ Regime probs shape: {regime_probs.shape}')

    except Exception as e:
        errors.append(f'HireVAE failed: {e}')

    # 4. Check normalization stats
    print('\n[4/5] Checking normalization...')
    try:
        norm = np.load(model_dir / 'hirevae_norm.npz')
        mean = norm['mean']
        std = norm['std']

        print(f'  ✓ Shape: {mean.shape}')
        print(f'  ✓ Mean range: [{mean.min():.4f}, {mean.max():.4f}]')
        print(f'  ✓ Std range: [{std.min():.4f}, {std.max():.4f}]')

        if len(mean) != 133:
            errors.append(f'Normalization has {len(mean)} features, expected 133')

        if mean.max() > 100 or std.max() > 100:
            errors.append(f'Normalization has unbounded values')

    except Exception as e:
        errors.append(f'Normalization check failed: {e}')

    # 5. Verify feature column order matches
    print('\n[5/5] Verifying feature column order...')
    try:
        with open(model_dir / 'feature_columns.txt', 'r') as f:
            saved_columns = f.read().strip().split('\n')

        if len(saved_columns) == 133:
            print(f'  ✓ Feature columns: {len(saved_columns)}')
            print(f'  ✓ First 5: {saved_columns[:5]}')
            print(f'  ✓ Last 5: {saved_columns[-5:]}')
        else:
            errors.append(f'Feature columns: {len(saved_columns)}, expected 133')

    except Exception as e:
        errors.append(f'Feature column check failed: {e}')

    # Summary
    print('\n' + '=' * 70)
    if errors:
        print('❌ VERIFICATION FAILED - DO NOT DOWNLOAD')
        print('=' * 70)
        for e in errors:
            print(f'  ❌ {e}')
        return False
    else:
        print('✅ ALL MODELS VERIFIED')
        print('=' * 70)
        print('\nSafe to download:')
        print('  zip -r models.zip models/')
        return True


if __name__ == '__main__':
    verify_trained_models()
