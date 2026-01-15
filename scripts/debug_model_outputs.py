#!/usr/bin/env python3
"""
Debug Model Outputs - Test if models are stuck on constants.

This script:
1. Loads each model separately
2. Feeds identical input, prints output
3. Feeds random noise, prints output
4. Feeds all-zeros, prints output
5. Compares outputs — if all identical, model is broken
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pathlib import Path

# Check torch
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    print("ERROR: PyTorch not available")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).parent.parent
MODEL_PATH = PROJECT_ROOT / 'models'

# Import model classes from ml_signal_adapter
from signals.ml_signal_adapter import (
    HireVAE, TransformerMamba, DecisionTransformer, AttentionMetaLearner,
    MLSignalAdapter
)


def print_header(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_subheader(title: str):
    print(f"\n--- {title} ---")


def test_hirevae(model, device):
    """Test HireVAE with various inputs."""
    print_header("HIREVAE (Regime Detection)")

    model.eval()

    # Test inputs - HireVAE expects (batch, 69) = last timestep features
    inputs = {
        'zeros': torch.zeros(1, 69).to(device),
        'ones': torch.ones(1, 69).to(device),
        'random_1': torch.randn(1, 69).to(device),
        'random_2': torch.randn(1, 69).to(device),
        'random_3': torch.randn(1, 69).to(device),
        'large_positive': torch.ones(1, 69).to(device) * 5.0,
        'large_negative': torch.ones(1, 69).to(device) * -5.0,
    }

    results = {}
    with torch.no_grad():
        for name, x in inputs.items():
            out = model(x)
            regime_idx = out['regime'][0].item()
            regime_probs = out['regime_probs'][0].cpu().numpy()
            regime_name = model.regime_names[regime_idx]
            results[name] = {
                'regime_idx': regime_idx,
                'regime_name': regime_name,
                'probs': regime_probs,
            }

    # Print results
    print(f"\n{'Input':<20} {'Regime':<20} {'Probs (bull_vol, bull_qt, bear_vol, bear_qt)'}")
    print("-" * 80)
    for name, r in results.items():
        probs_str = f"[{r['probs'][0]:.3f}, {r['probs'][1]:.3f}, {r['probs'][2]:.3f}, {r['probs'][3]:.3f}]"
        print(f"{name:<20} {r['regime_name']:<20} {probs_str}")

    # Check if outputs are constant
    regimes = [r['regime_idx'] for r in results.values()]
    if len(set(regimes)) == 1:
        print(f"\n⚠️  WARNING: HireVAE outputs CONSTANT regime={regimes[0]} for all inputs!")
        print("    Model may be broken or not properly trained.")
    else:
        print(f"\n✓ HireVAE outputs vary: {set(regimes)}")

    return results


def test_mamba(model, device):
    """Test TransformerMamba with various inputs."""
    print_header("MAMBA (TransformerMamba Direction Prediction)")

    model.eval()

    # Test inputs - Mamba expects (batch, seq_len, 69)
    seq_len = 50
    inputs = {
        'zeros': torch.zeros(1, seq_len, 69).to(device),
        'ones': torch.ones(1, seq_len, 69).to(device),
        'random_1': torch.randn(1, seq_len, 69).to(device),
        'random_2': torch.randn(1, seq_len, 69).to(device),
        'random_3': torch.randn(1, seq_len, 69).to(device),
        'trend_up': torch.linspace(0, 1, seq_len).unsqueeze(0).unsqueeze(-1).expand(1, seq_len, 69).to(device),
        'trend_down': torch.linspace(1, 0, seq_len).unsqueeze(0).unsqueeze(-1).expand(1, seq_len, 69).to(device),
    }

    regime = torch.tensor([0], device=device)  # Default regime

    results = {}
    with torch.no_grad():
        for name, x in inputs.items():
            logits, conf = model(x, regime)
            probs = F.softmax(logits, dim=-1)
            pred_class = torch.argmax(probs, dim=-1).item()
            direction = pred_class - 1  # 0->-1 (sell), 1->0 (hold), 2->1 (buy)

            results[name] = {
                'logits': logits[0].cpu().numpy(),
                'probs': probs[0].cpu().numpy(),
                'pred_class': pred_class,
                'direction': direction,
                'confidence': conf[0].item(),
            }

    # Print results
    print(f"\n{'Input':<15} {'Dir':<6} {'Conf':<8} {'Logits (sell, hold, buy)':<35} {'Probs'}")
    print("-" * 100)
    for name, r in results.items():
        logits_str = f"[{r['logits'][0]:.3f}, {r['logits'][1]:.3f}, {r['logits'][2]:.3f}]"
        probs_str = f"[{r['probs'][0]:.3f}, {r['probs'][1]:.3f}, {r['probs'][2]:.3f}]"
        dir_str = {-1: 'SELL', 0: 'HOLD', 1: 'BUY'}[r['direction']]
        print(f"{name:<15} {dir_str:<6} {r['confidence']:.4f}  {logits_str:<35} {probs_str}")

    # Check if outputs are constant
    directions = [r['direction'] for r in results.values()]
    if len(set(directions)) == 1:
        print(f"\n⚠️  WARNING: Mamba outputs CONSTANT direction={directions[0]} for all inputs!")
        print("    Model may be broken or not properly trained.")
    else:
        print(f"\n✓ Mamba outputs vary: {set(directions)}")

    # Check if logits are nearly identical
    logits_list = [tuple(r['logits'].round(2)) for r in results.values()]
    if len(set(logits_list)) <= 2:
        print(f"⚠️  WARNING: Mamba logits are nearly identical across inputs!")

    return results


def test_dt(model, device):
    """Test Decision Transformer with various inputs."""
    print_header("DECISION TRANSFORMER (Offline RL)")

    model.eval()

    # DT expects: states (B, T, 69), actions (B, T), returns_to_go (B, T, 1), timesteps (B, T)
    seq_len = 20

    # Create test inputs
    inputs = {
        'zeros': torch.zeros(1, seq_len, 69).to(device),
        'ones': torch.ones(1, seq_len, 69).to(device),
        'random_1': torch.randn(1, seq_len, 69).to(device),
        'random_2': torch.randn(1, seq_len, 69).to(device),
        'random_3': torch.randn(1, seq_len, 69).to(device),
    }

    # Fixed actions, returns, timesteps
    actions = torch.ones(1, seq_len, dtype=torch.long, device=device)  # Hold actions
    returns_to_go = torch.ones(1, seq_len, 1, device=device) * 0.1  # Target return
    timesteps = torch.arange(seq_len, device=device).unsqueeze(0)

    results = {}
    with torch.no_grad():
        for name, states in inputs.items():
            action_logits = model(states, actions, returns_to_go, timesteps)
            probs = F.softmax(action_logits[:, -1, :], dim=-1)
            pred_action = torch.argmax(probs, dim=-1).item()
            direction = pred_action - 1

            results[name] = {
                'logits': action_logits[0, -1].cpu().numpy(),
                'probs': probs[0].cpu().numpy(),
                'pred_action': pred_action,
                'direction': direction,
            }

    # Print results
    print(f"\n{'Input':<15} {'Dir':<6} {'Logits (sell, hold, buy)':<35} {'Probs'}")
    print("-" * 90)
    for name, r in results.items():
        logits_str = f"[{r['logits'][0]:.3f}, {r['logits'][1]:.3f}, {r['logits'][2]:.3f}]"
        probs_str = f"[{r['probs'][0]:.3f}, {r['probs'][1]:.3f}, {r['probs'][2]:.3f}]"
        dir_str = {-1: 'SELL', 0: 'HOLD', 1: 'BUY'}[r['direction']]
        print(f"{name:<15} {dir_str:<6} {logits_str:<35} {probs_str}")

    # Check if outputs are constant
    directions = [r['direction'] for r in results.values()]
    if len(set(directions)) == 1:
        print(f"\n⚠️  WARNING: DT outputs CONSTANT direction={directions[0]} for all inputs!")
    else:
        print(f"\n✓ DT outputs vary: {set(directions)}")

    return results


def test_meta(model, device):
    """Test AttentionMetaLearner with various inputs."""
    print_header("META LEARNER (AttentionMetaLearner)")

    model.eval()

    # AttentionMetaLearner expects:
    # - market_state: (batch, 69) - market features
    # - model_predictions: (batch, 4, 2) - [direction, confidence] for each model
    # - regime: (batch,) - regime index

    market_states = {
        'zeros': torch.zeros(1, 69).to(device),
        'ones': torch.ones(1, 69).to(device),
        'random_1': torch.randn(1, 69).to(device),
        'random_2': torch.randn(1, 69).to(device),
    }

    # Fixed model predictions: [direction, confidence] for hirevae, mamba, dt, ppo
    model_preds = torch.tensor([
        [[0.5, 0.7],   # hirevae: bullish, 70% conf
         [-1.0, 0.6],  # mamba: sell, 60% conf
         [0.0, 0.5],   # dt: hold, 50% conf
         [0.0, 0.5]],  # ppo: hold, 50% conf
    ], device=device)

    regime = torch.tensor([0], device=device)

    results = {}
    with torch.no_grad():
        for name, market_state in market_states.items():
            out = model(market_state, model_preds, regime)

            # Output format: {'direction': tensor, 'confidence': tensor, 'weights': tensor}
            direction = out['direction'][0].item()
            confidence = out['confidence'][0].item()
            weights = out['weights'][0].cpu().numpy()

            results[name] = {
                'direction': direction,
                'confidence': confidence,
                'weights': weights,
            }

    print(f"\n{'Input':<15} {'Direction':<12} {'Conf':<8} {'Model Weights (hire,mamba,dt,ppo)'}")
    print("-" * 80)
    for name, r in results.items():
        weights_str = f"[{r['weights'][0]:.3f}, {r['weights'][1]:.3f}, {r['weights'][2]:.3f}, {r['weights'][3]:.3f}]"
        print(f"{name:<15} {r['direction']:>+.4f}     {r['confidence']:.4f}  {weights_str}")

    # Check if outputs are constant
    directions = [r['direction'] for r in results.values()]
    if len(set([round(d, 2) for d in directions])) == 1:
        print(f"\n⚠️  WARNING: Meta outputs CONSTANT direction for all market states!")
    else:
        print(f"\n✓ Meta outputs vary with market state")

    return results


def check_normalization():
    """Check if normalization parameters are loaded correctly."""
    print_header("NORMALIZATION CHECK")

    norm_path = MODEL_PATH / 'hirevae_norm.npz'
    if not norm_path.exists():
        print(f"  ❌ {norm_path} not found!")
        return None

    try:
        data = np.load(norm_path)
        mean = data['mean']
        std = data['std']

        print(f"\n  File: {norm_path}")
        print(f"  Mean shape: {mean.shape}")
        print(f"  Std shape: {std.shape}")
        print(f"\n  Mean stats: min={mean.min():.4f}, max={mean.max():.4f}, avg={mean.mean():.4f}")
        print(f"  Std stats:  min={std.min():.6f}, max={std.max():.4f}, avg={std.mean():.4f}")

        # Check for problematic values
        zero_std = np.sum(std < 1e-6)
        extreme_mean = np.sum(np.abs(mean) > 1000)
        extreme_std = np.sum(std > 1000)

        if zero_std > 0:
            print(f"\n  ⚠️  WARNING: {zero_std} features have near-zero std!")
        if extreme_mean > 0:
            print(f"  ⚠️  WARNING: {extreme_mean} features have |mean| > 1000!")
        if extreme_std > 0:
            print(f"  ⚠️  WARNING: {extreme_std} features have std > 1000!")

        if extreme_mean > 0 or extreme_std > 0:
            print(f"\n  ❌ NORMALIZATION IS BROKEN!")
            print(f"     These values were saved from OLD feature engineering")
            print(f"     (before OBV/momentum/MACD fixes)")
            print(f"     Solution: Regenerate normalization with current features")
            print(f"     Run: python scripts/regenerate_normalization.py")

        # Show first 10 features
        print(f"\n  First 10 features (mean, std):")
        for i in range(min(10, len(mean))):
            flag = " ⚠️" if abs(mean[i]) > 1000 or std[i] > 1000 else ""
            print(f"    [{i:2d}] mean={mean[i]:>12.2f}, std={std[i]:>12.2f}{flag}")

        # Show worst features
        print(f"\n  Worst features (by |mean|):")
        worst_idx = np.argsort(np.abs(mean))[-5:][::-1]
        for i in worst_idx:
            print(f"    [{i:2d}] mean={mean[i]:>12.2f}, std={std[i]:>12.2f}")

        return {'mean': mean, 'std': std}

    except Exception as e:
        print(f"  ❌ Error loading: {e}")
        return None


def test_normalization_effect():
    """Test how normalization affects model outputs."""
    print_header("NORMALIZATION EFFECT TEST")

    adapter = MLSignalAdapter()
    if not adapter.models_loaded:
        print("  ❌ Models not loaded!")
        return

    if adapter.hirevae_mean is None:
        print("  ❌ Normalization not loaded!")
        return

    print(f"\n  Testing with and without normalization...")

    # Create test input
    raw_input = np.random.randn(50, 69).astype(np.float32)

    # Normalized
    normalized = (raw_input - adapter.hirevae_mean) / (adapter.hirevae_std + 1e-8)
    normalized = np.clip(normalized, -5.0, 5.0)

    print(f"\n  Raw input stats:")
    print(f"    min={raw_input.min():.4f}, max={raw_input.max():.4f}, mean={raw_input.mean():.4f}")
    print(f"\n  Normalized stats:")
    print(f"    min={normalized.min():.4f}, max={normalized.max():.4f}, mean={normalized.mean():.4f}")

    # Test HireVAE with both
    if adapter.hirevae_model is not None:
        device = adapter.device
        with torch.no_grad():
            # Raw
            raw_tensor = torch.FloatTensor(raw_input[-1:]).to(device)
            raw_out = adapter.hirevae_model(raw_tensor)
            raw_regime = raw_out['regime'][0].item()

            # Normalized
            norm_tensor = torch.FloatTensor(normalized[-1:]).to(device)
            norm_out = adapter.hirevae_model(norm_tensor)
            norm_regime = norm_out['regime'][0].item()

            print(f"\n  HireVAE outputs:")
            print(f"    Raw input    -> regime={raw_regime} ({adapter.hirevae_model.regime_names[raw_regime]})")
            print(f"    Normalized   -> regime={norm_regime} ({adapter.hirevae_model.regime_names[norm_regime]})")

            if raw_regime == norm_regime:
                print(f"    ⚠️  Same output with/without normalization!")


def load_and_test_all():
    """Load all models and run comprehensive tests."""
    print_header("LOADING MODELS")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    models = {}

    # Load HireVAE
    hirevae_path = MODEL_PATH / 'hirevae.pt'
    if hirevae_path.exists():
        try:
            checkpoint = torch.load(hirevae_path, map_location=device, weights_only=False)
            config = checkpoint.get('config', {})
            model = HireVAE(
                input_size=config.get('input_size', 69),
                hidden_size=config.get('hidden_size', 128),
                latent_size=config.get('latent_size', 32),
                num_regimes=config.get('num_regimes', 4),
            ).to(device)
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            models['hirevae'] = model
            print(f"  ✓ HireVAE loaded from {hirevae_path}")
        except Exception as e:
            print(f"  ❌ HireVAE failed: {e}")
    else:
        print(f"  ❌ HireVAE not found at {hirevae_path}")

    # Load Mamba
    mamba_path = MODEL_PATH / 'mamba.pt'
    if mamba_path.exists():
        try:
            checkpoint = torch.load(mamba_path, map_location=device, weights_only=False)
            config = checkpoint.get('config', {})
            model = TransformerMamba(
                input_size=config.get('input_size', 69),
                d_model=config.get('d_model', 128),
                n_heads=config.get('n_heads', 4),
                n_layers=config.get('n_layers', 4),
                seq_len=config.get('seq_len', 50),
            ).to(device)
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            models['mamba'] = model
            print(f"  ✓ Mamba loaded from {mamba_path}")
        except Exception as e:
            print(f"  ❌ Mamba failed: {e}")
    else:
        print(f"  ❌ Mamba not found at {mamba_path}")

    # Load DT
    dt_path = MODEL_PATH / 'dt.pt'
    if dt_path.exists():
        try:
            checkpoint = torch.load(dt_path, map_location=device, weights_only=False)
            config = checkpoint.get('config', {})
            model = DecisionTransformer(
                state_dim=config.get('state_dim', 69),
                action_dim=config.get('action_dim', 3),
                d_model=config.get('d_model', 128),
                n_heads=config.get('n_heads', 4),
                n_layers=config.get('n_layers', 4),
                max_length=config.get('max_length', 20),
            ).to(device)
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            models['dt'] = model
            print(f"  ✓ DT loaded from {dt_path}")
        except Exception as e:
            print(f"  ❌ DT failed: {e}")
    else:
        print(f"  ❌ DT not found at {dt_path}")

    # Load Meta
    meta_path = MODEL_PATH / 'meta.pt'
    if meta_path.exists():
        try:
            checkpoint = torch.load(meta_path, map_location=device, weights_only=False)
            config = checkpoint.get('config', {})
            model = AttentionMetaLearner(
                market_dim=config.get('market_dim', 69),
                d_model=config.get('d_model', 64),
                n_heads=config.get('n_heads', 4),
            ).to(device)
            model.load_state_dict(checkpoint['state_dict'])
            model.eval()
            models['meta'] = model
            print(f"  ✓ Meta loaded from {meta_path}")
        except Exception as e:
            print(f"  ❌ Meta failed: {e}")
    else:
        print(f"  ❌ Meta not found at {meta_path}")

    # Run tests
    if 'hirevae' in models:
        test_hirevae(models['hirevae'], device)

    if 'mamba' in models:
        test_mamba(models['mamba'], device)

    if 'dt' in models:
        test_dt(models['dt'], device)

    if 'meta' in models:
        test_meta(models['meta'], device)

    # Check normalization
    check_normalization()
    test_normalization_effect()

    # Final summary
    print_header("SUMMARY")
    print("\nModel output analysis:")
    print("  - If all inputs produce same output -> model is BROKEN/UNDERTRAINED")
    print("  - If logits are nearly identical -> model collapsed to constant")
    print("  - If random inputs vary but structured don't -> normalization issue")
    print("\nCommon causes of constant outputs:")
    print("  1. Model weights not properly loaded (check for random init)")
    print("  2. Training collapsed (vanishing gradients, mode collapse)")
    print("  3. Wrong normalization applied (scaling destroys variance)")
    print("  4. Input preprocessing bug (all inputs become same)")


if __name__ == "__main__":
    load_and_test_all()
