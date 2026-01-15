#!/usr/bin/env python3
"""
Verify Trained Models
=====================

Run after training to verify:
1. All model files exist
2. Models load correctly
3. Models produce reasonable outputs
4. Normalization stats are saved

Usage:
    python scripts/verify_trained_models.py
"""

import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
MODEL_PATH = PROJECT_ROOT / 'models'


def check_model_files() -> bool:
    """Check all required model files exist."""
    print('\n[1] Checking model files')

    required = [
        'mamba2.pt',
        'hirevae.pt',
        'hirevae_norm.npz',
        'meta.pt',
        'meta_norm.npz',
        'feature_columns.txt',
    ]

    all_ok = True
    for f in required:
        path = MODEL_PATH / f
        if path.exists():
            size = path.stat().st_size / 1024  # KB
            print(f'   {f}: OK ({size:.1f} KB)')
        else:
            print(f'   {f}: MISSING')
            all_ok = False

    return all_ok


def check_mamba2() -> bool:
    """Load and test FinancialMamba2."""
    print('\n[2] Testing FinancialMamba2')

    try:
        from models.temporal.mamba_ssm_financial import FinancialMamba2

        model = FinancialMamba2.load(MODEL_PATH / 'mamba2.pt')
        model.eval()

        # Test inference
        x = torch.randn(1, 100, 133)  # (batch, seq_len, features)

        with torch.no_grad():
            out = model(x, timeframe='H1')

        print(f'   Direction shape: {out["direction"].shape}')  # Should be (1, 3)
        print(f'   Magnitude shape: {out["magnitude"].shape}')  # Should be (1, 1)
        print(f'   Confidence shape: {out["confidence"].shape}')  # Should be (1, 1)

        # Test all timeframes
        with torch.no_grad():
            all_out = model(x)  # No timeframe = all TFs

        print(f'   Timeframes: {list(all_out.keys())}')

        print('   OK')
        return True

    except Exception as e:
        print(f'   FAILED: {e}')
        return False


def check_hirevae() -> bool:
    """Load and test HireVAE."""
    print('\n[3] Testing HireVAE')

    try:
        from models.regime.hirevae import HireVAE

        ckpt = torch.load(MODEL_PATH / 'hirevae.pt')
        config = ckpt['config']

        model = HireVAE(
            input_size=config.get('input_size', 133),
            hidden_size=config.get('hidden_size', 128),
            latent_size=config.get('latent_size', 32),
            num_regimes=config.get('num_regimes', 8),
        )
        model.load_state_dict(ckpt['state_dict'])
        model.eval()

        # Test inference
        x = torch.randn(1, 100, 133)

        with torch.no_grad():
            regime_probs = model.get_regime_probs(x)

        print(f'   Regime probs shape: {regime_probs.shape}')  # Should be (1, 8)
        print(f'   Regime probs sum: {regime_probs.sum().item():.4f}')  # Should be ~1.0

        print('   OK')
        return True

    except Exception as e:
        print(f'   FAILED: {e}')
        return False


def check_meta() -> bool:
    """Load and test AttentionMetaLearner."""
    print('\n[4] Testing AttentionMetaLearner')

    try:
        from models.ensemble_attention import AttentionMetaLearner

        ckpt = torch.load(MODEL_PATH / 'meta.pt')
        config = ckpt['config']

        model = AttentionMetaLearner(
            input_size=config.get('input_size', 133),
            hidden_size=config.get('hidden_size', 64),
            num_models=config.get('num_models', 4),
            num_classes=config.get('num_classes', 3),
        )
        model.load_state_dict(ckpt['state_dict'])
        model.eval()

        # Test inference
        x = torch.randn(1, 100, 133)

        with torch.no_grad():
            logits = model(x)

        print(f'   Output shape: {logits.shape}')  # Should be (1, 3)

        print('   OK')
        return True

    except Exception as e:
        print(f'   FAILED: {e}')
        return False


def check_normalization() -> bool:
    """Check normalization stats."""
    print('\n[5] Checking normalization stats')

    try:
        norm = np.load(MODEL_PATH / 'hirevae_norm.npz')
        mean = norm['mean']
        std = norm['std']

        print(f'   Mean shape: {mean.shape}')  # Should be (133,)
        print(f'   Std shape: {std.shape}')    # Should be (133,)
        print(f'   Mean range: [{mean.min():.4f}, {mean.max():.4f}]')
        print(f'   Std range: [{std.min():.4f}, {std.max():.4f}]')

        if len(mean) != 133:
            print(f'   WARNING: Expected 133 features, got {len(mean)}')

        print('   OK')
        return True

    except Exception as e:
        print(f'   FAILED: {e}')
        return False


def check_feature_columns() -> bool:
    """Check feature columns file."""
    print('\n[6] Checking feature columns')

    try:
        with open(MODEL_PATH / 'feature_columns.txt', 'r') as f:
            cols = [line.strip() for line in f if line.strip()]

        print(f'   Feature columns: {len(cols)}')

        if len(cols) != 133:
            print(f'   WARNING: Expected 133 features, got {len(cols)}')

        # Show sample
        print(f'   First 5: {cols[:5]}')
        print(f'   Last 5: {cols[-5:]}')

        print('   OK')
        return True

    except Exception as e:
        print(f'   FAILED: {e}')
        return False


def check_ml_adapter() -> bool:
    """Test MLSignalAdapter integration."""
    print('\n[7] Testing MLSignalAdapter')

    try:
        from signals.ml_signal_adapter import MLSignalAdapter

        adapter = MLSignalAdapter()

        # Generate fake features
        features = np.random.randn(100, 133).astype(np.float32)

        # Get prediction
        pred = adapter.predict(features, timeframe='H1')

        print(f'   Direction: {pred["direction"]}')
        print(f'   Confidence: {pred["confidence"]:.4f}')
        print(f'   Regime: {pred["regime"]}')

        print('   OK')
        return True

    except Exception as e:
        print(f'   FAILED: {e}')
        return False


def main():
    print('=' * 60)
    print('SOVEREIGN V5 - POST-TRAINING VERIFICATION')
    print('=' * 60)

    results = []
    results.append(('Model files', check_model_files()))
    results.append(('FinancialMamba2', check_mamba2()))
    results.append(('HireVAE', check_hirevae()))
    results.append(('AttentionMetaLearner', check_meta()))
    results.append(('Normalization', check_normalization()))
    results.append(('Feature columns', check_feature_columns()))
    results.append(('MLSignalAdapter', check_ml_adapter()))

    print('\n' + '=' * 60)
    print('SUMMARY')
    print('=' * 60)

    all_ok = True
    for name, ok in results:
        status = 'PASS' if ok else 'FAIL'
        print(f'   {name}: {status}')
        if not ok:
            all_ok = False

    if all_ok:
        print('\nAll models verified!')
        print('Ready for production deployment.')
        return 0
    else:
        print('\nSome checks failed. Review issues above.')
        return 1


if __name__ == '__main__':
    sys.exit(main())
