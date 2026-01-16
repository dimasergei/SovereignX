#!/usr/bin/env python3
"""
Post-Training Model Validation
==============================

Run AFTER training, BEFORE deploying to production.
MUST PASS on both RunPod and VPS before live trading.

Usage:
    python scripts/validate_models.py
    python scripts/validate_models.py --models-dir models/
"""

import argparse
import torch
import numpy as np
from pathlib import Path


def validate_models(models_dir: str = "models/") -> bool:
    """
    Validate trained models before deployment.

    Checks:
    1. All required files exist
    2. Normalization stats are reasonable
    3. Model outputs are within expected ranges
    4. Feature column count matches

    Returns:
        True if all validation passes, False otherwise
    """
    models_dir = Path(models_dir)
    issues = []

    print("=" * 60)
    print("POST-TRAINING MODEL VALIDATION")
    print("=" * 60)
    print(f"Models directory: {models_dir}")
    print()

    # 1. Check all required files exist
    print("1. Checking required files...")
    required_files = {
        'mamba2.pt': 'FinancialMamba2 model',
        'hirevae.pt': 'HireVAE regime model',
        'meta.pt': 'Meta learner model',
        'hirevae_norm.npz': 'Normalization stats',
        'feature_columns.txt': 'Feature column order',
    }

    for filename, description in required_files.items():
        filepath = models_dir / filename
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            print(f"   ✓ {filename} ({size_mb:.2f} MB)")
        else:
            issues.append(f"Missing: {filename} ({description})")
            print(f"   ✗ {filename} - MISSING")

    print()

    # 2. Check normalization stats
    print("2. Checking normalization stats...")
    norm_path = models_dir / 'hirevae_norm.npz'
    if norm_path.exists():
        norm = np.load(norm_path)

        if 'mean' not in norm or 'std' not in norm:
            issues.append("Normalization file missing 'mean' or 'std' keys")
        else:
            mean = norm['mean']
            std = norm['std']

            print(f"   Features: {len(mean)}")
            print(f"   Mean range: [{mean.min():.4f}, {mean.max():.4f}]")
            print(f"   Std range: [{std.min():.4f}, {std.max():.4f}]")

            # Check for unbounded features
            if np.any(np.abs(mean) > 1e6):
                issues.append("Normalization mean > 1M — features unbounded!")
            if np.any(std > 1e6):
                issues.append("Normalization std > 1M — features unbounded!")
            if np.any(std < 1e-10):
                issues.append("Normalization std near zero — constant feature detected")
            if len(mean) != 133:
                issues.append(f"Expected 133 features, got {len(mean)}")

            if not issues:
                print("   ✓ Normalization stats are reasonable")
    else:
        print("   ✗ Normalization file not found")

    print()

    # 3. Check feature columns
    print("3. Checking feature columns...")
    cols_path = models_dir / 'feature_columns.txt'
    if cols_path.exists():
        with open(cols_path, 'r') as f:
            columns = f.read().strip().split('\n')
        print(f"   Feature columns: {len(columns)}")

        if len(columns) != 133:
            issues.append(f"Expected 133 feature columns, got {len(columns)}")
        else:
            print("   ✓ Feature column count matches (133)")
    else:
        print("   ✗ Feature columns file not found")

    print()

    # 4. Test model inference
    print("4. Testing model inference...")

    # Test Mamba2
    mamba_path = models_dir / 'mamba2.pt'
    if mamba_path.exists():
        try:
            from models.temporal.mamba_ssm_financial import FinancialMamba2
            model = FinancialMamba2.load(mamba_path, device='cpu')
            model.eval()

            # Create dummy input
            dummy_input = torch.randn(1, 64, 133)  # batch=1, seq=64, features=133
            with torch.no_grad():
                output = model(dummy_input, timeframe='H1')

            # Check output shape and values
            if 'direction' not in output:
                issues.append("Mamba2 output missing 'direction' key")
            else:
                direction = output['direction']
                if direction.shape != (1, 3):
                    issues.append(f"Mamba2 direction shape {direction.shape}, expected (1, 3)")
                elif torch.isnan(direction).any():
                    issues.append("Mamba2 output contains NaN")
                elif torch.isinf(direction).any():
                    issues.append("Mamba2 output contains Inf")
                else:
                    print("   ✓ Mamba2 inference OK")

        except Exception as e:
            issues.append(f"Mamba2 inference failed: {e}")
            print(f"   ✗ Mamba2 inference failed: {e}")
    else:
        print("   ✗ Mamba2 model not found")

    # Test HireVAE
    hirevae_path = models_dir / 'hirevae.pt'
    if hirevae_path.exists():
        try:
            from models.regime.hirevae import HireVAE
            checkpoint = torch.load(hirevae_path, map_location='cpu')
            model = HireVAE(**checkpoint['config'])
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()

            # Create dummy input
            dummy_input = torch.randn(1, 64, 133)
            with torch.no_grad():
                recon, mu, logvar, regime_probs = model(dummy_input)

            # Check outputs
            if regime_probs.shape != (1, 8):
                issues.append(f"HireVAE regime_probs shape {regime_probs.shape}, expected (1, 8)")
            elif torch.isnan(regime_probs).any():
                issues.append("HireVAE output contains NaN")
            else:
                print("   ✓ HireVAE inference OK")

        except Exception as e:
            issues.append(f"HireVAE inference failed: {e}")
            print(f"   ✗ HireVAE inference failed: {e}")
    else:
        print("   ✗ HireVAE model not found")

    # Test Meta learner
    meta_path = models_dir / 'meta.pt'
    if meta_path.exists():
        try:
            from models.ensemble_attention import AttentionMetaLearner
            checkpoint = torch.load(meta_path, map_location='cpu')
            model = AttentionMetaLearner(**checkpoint['config'])
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()

            # Create dummy input
            dummy_input = torch.randn(1, 64, 133)
            with torch.no_grad():
                output = model(dummy_input)

            # Check output
            if output.shape != (1, 3):
                issues.append(f"Meta learner output shape {output.shape}, expected (1, 3)")
            elif torch.isnan(output).any():
                issues.append("Meta learner output contains NaN")
            else:
                print("   ✓ Meta learner inference OK")

        except Exception as e:
            issues.append(f"Meta learner inference failed: {e}")
            print(f"   ✗ Meta learner inference failed: {e}")
    else:
        print("   ✗ Meta learner model not found")

    print()
    print("=" * 60)

    if issues:
        print("⚠️  MODEL VALIDATION FAILED:")
        for issue in issues:
            print(f"  - {issue}")
        print()
        print("❌ DO NOT DEPLOY - Fix issues before going live")
        return False
    else:
        print("✅ ALL MODEL VALIDATION PASSED")
        print()
        print("Ready for deployment:")
        print("1. Paper trade for 1-2 weeks")
        print("2. Monitor prediction quality")
        print("3. Go live (one account first)")
        return True


def main():
    parser = argparse.ArgumentParser(description='Validate trained models')
    parser.add_argument(
        '--models-dir',
        type=str,
        default='models/',
        help='Path to models directory'
    )
    args = parser.parse_args()

    if not Path(args.models_dir).exists():
        print(f"ERROR: Models directory not found: {args.models_dir}")
        return 1

    success = validate_models(args.models_dir)
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
