#!/usr/bin/env python3
"""
ML Model Validation Script
==========================
Tests trained models against historical data to measure quality
BEFORE enabling them in live trading.

Usage:
    python3 scripts/validate_models.py

Outputs:
    - Model load status
    - Prediction accuracy metrics
    - Comparison vs rule-based signals
    - Recommendation: enable or retrain
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('ValidateML')

def check_model_files():
    """Check if trained model files exist."""
    models_dir = PROJECT_ROOT / 'models'

    required_models = {
        'hirevae.pt': 'Regime Detection (HireVAE)',
        'mamba.pt': 'Temporal Predictions (TransformerMamba)',
        'dt.pt': 'Decision Transformer',
        'meta.pt': 'Meta Ensemble'
    }

    print("\n" + "="*60)
    print("  MODEL FILE CHECK")
    print("="*60)

    found = 0
    missing = []

    for filename, description in required_models.items():
        filepath = models_dir / filename
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024*1024)
            print(f"  ✅ {filename:<15} ({size_mb:.2f} MB) - {description}")
            found += 1
        else:
            print(f"  ❌ {filename:<15} MISSING - {description}")
            missing.append(filename)

    # Check for normalization files
    norm_files = ['hirevae_norm.npz', 'meta_norm.npz']
    for nf in norm_files:
        nf_path = models_dir / nf
        if nf_path.exists():
            print(f"  ✅ {nf:<15} (normalization params)")
        else:
            print(f"  ⚠️  {nf:<15} missing (will use defaults)")

    print("-"*60)
    print(f"  Models found: {found}/4")

    if found == 0:
        print("\n  ⚠️  NO MODELS FOUND - Need to train first!")
        print("  Run: python3 train_gpu.py (on GPU machine)")
        return False
    elif found < 4:
        print(f"\n  ⚠️  PARTIAL: {missing} missing")
        print("  System will work with available models")
    else:
        print("\n  ✅ All models present!")

    return found > 0


def test_model_loading():
    """Try to load models and check they work."""
    print("\n" + "="*60)
    print("  MODEL LOADING TEST")
    print("="*60)

    try:
        from signals.ml_signal_adapter import MLSignalAdapter

        adapter = MLSignalAdapter(
            load_models=True
        )

        status = adapter.get_model_status()

        print(f"  Models loaded: {status.get('models_loaded', 0)}/4")
        print(f"  HireVAE:  {'✅ Loaded' if status.get('hirevae_loaded') else '❌ Not loaded'}")
        print(f"  Mamba:    {'✅ Loaded' if status.get('mamba_loaded') else '❌ Not loaded'}")
        print(f"  DT:       {'✅ Loaded' if status.get('dt_loaded') else '❌ Not loaded'}")
        print(f"  Meta:     {'✅ Loaded' if status.get('meta_loaded') else '❌ Not loaded'}")
        print(f"  Ready:    {'✅ Yes' if adapter.is_ready() else '❌ No'}")

        return adapter if adapter.is_ready() else None

    except Exception as e:
        print(f"  ❌ Failed to load: {e}")
        return None


def fetch_test_data():
    """Fetch recent data from MT5 for testing."""
    print("\n" + "="*60)
    print("  FETCHING TEST DATA")
    print("="*60)

    try:
        import MetaTrader5 as mt5

        if not mt5.initialize():
            print(f"  ❌ MT5 init failed: {mt5.last_error()}")
            return None

        print(f"  ✅ Connected to MT5")

        # Fetch 1000 bars of M15 data for testing (matching training timeframe)
        # Use the 9 forex pairs from training
        symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'GBPJPY', 'AUDUSD', 'USDCAD', 'USDCHF', 'EURJPY', 'NZDUSD']
        data = {}

        for symbol in symbols:
            # Try with and without suffix
            for sym in [f"{symbol}.", f"{symbol}.x", symbol]:
                rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M15, 0, 1000)
                if rates is not None and len(rates) > 0:
                    df = pd.DataFrame(rates)
                    df['time'] = pd.to_datetime(df['time'], unit='s')
                    df.set_index('time', inplace=True)
                    data[symbol] = df
                    print(f"  ✅ {symbol}: {len(df)} bars")
                    break
            else:
                print(f"  ⚠️  {symbol}: Not available")

        mt5.shutdown()
        return data if data else None

    except ImportError:
        print("  ❌ MetaTrader5 not installed")
        return None
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return None


def run_prediction_test(adapter, data):
    """Test model predictions on historical data."""
    print("\n" + "="*60)
    print("  PREDICTION ACCURACY TEST")
    print("="*60)

    if not data:
        print("  ❌ No test data available")
        return

    try:
        from data.enhanced_feature_engineer import EnhancedFeatureEngineer
        from signals.generator import SignalGenerator

        feature_eng = EnhancedFeatureEngineer()
        signal_gen = SignalGenerator(use_ml=False, min_confidence=0.5)

        results = {
            'total_signals': 0,
            'ml_agreed': 0,
            'ml_disagreed': 0,
            'ml_correct': 0,
            'ml_wrong': 0,
            'rules_correct': 0,
            'rules_wrong': 0
        }

        for symbol, df in data.items():
            if len(df) < 200:
                continue

            print(f"\n  Testing {symbol}...")

            # Test on last 500 bars, predict next bar direction
            # Need 300+ bars for wavelet features (256 min + buffer)
            for i in range(300, min(800, len(df)-1)):
                test_df = df.iloc[i-300:i].copy()
                actual_next = df.iloc[i]['close']
                actual_current = df.iloc[i-1]['close']
                actual_direction = 1 if actual_next > actual_current else -1

                # Get rule-based signal
                rule_signal = signal_gen.generate_signal(test_df, symbol)

                if rule_signal.action == 'neutral':
                    continue

                results['total_signals'] += 1
                rule_direction = 1 if rule_signal.action == 'long' else -1

                # Check if rules were correct
                if rule_direction == actual_direction:
                    results['rules_correct'] += 1
                else:
                    results['rules_wrong'] += 1

                # Get ML prediction
                try:
                    features = feature_eng.engineer_features(test_df)
                    if features is not None and len(features) > 0:
                        feature_array = features.iloc[-50:].values if len(features) >= 50 else None

                        if feature_array is not None:
                            ml_signal = adapter.filter_signal(rule_signal, feature_array, symbol)

                            if ml_signal.action == rule_signal.action:
                                results['ml_agreed'] += 1
                                ml_direction = rule_direction
                            else:
                                results['ml_disagreed'] += 1
                                ml_direction = -rule_direction if ml_signal.action == 'neutral' else (1 if ml_signal.action == 'long' else -1)

                            # Check if ML was correct
                            if ml_signal.action != 'neutral':
                                final_direction = 1 if ml_signal.action == 'long' else -1
                                if final_direction == actual_direction:
                                    results['ml_correct'] += 1
                                else:
                                    results['ml_wrong'] += 1
                except Exception as e:
                    pass  # Skip on errors

            # Progress
            if results['total_signals'] > 0:
                rule_acc = results['rules_correct'] / results['total_signals'] * 100
                print(f"    Signals tested: {results['total_signals']}, Rules accuracy: {rule_acc:.1f}%")

        # Final results
        print("\n" + "-"*60)
        print("  RESULTS SUMMARY")
        print("-"*60)

        if results['total_signals'] > 0:
            rule_accuracy = results['rules_correct'] / results['total_signals'] * 100
            print(f"  Total signals tested: {results['total_signals']}")
            print(f"  Rule-based accuracy:  {rule_accuracy:.1f}%")

            if results['ml_agreed'] + results['ml_disagreed'] > 0:
                ml_agreement = results['ml_agreed'] / (results['ml_agreed'] + results['ml_disagreed']) * 100
                print(f"  ML agreement rate:    {ml_agreement:.1f}%")

            if results['ml_correct'] + results['ml_wrong'] > 0:
                ml_accuracy = results['ml_correct'] / (results['ml_correct'] + results['ml_wrong']) * 100
                print(f"  ML accuracy:          {ml_accuracy:.1f}%")

                # Recommendation
                print("\n" + "-"*60)
                print("  RECOMMENDATION")
                print("-"*60)

                if ml_accuracy > rule_accuracy + 3:
                    print("  ✅ ML IMPROVES signals - ENABLE with ml_mode='confirm'")
                elif ml_accuracy > rule_accuracy - 3:
                    print("  ⚠️  ML similar to rules - Enable with caution")
                else:
                    print("  ❌ ML WORSE than rules - RETRAIN before enabling")
                    print("     Keep use_ml=False until retrained")
        else:
            print("  ❌ No signals generated for testing")

    except Exception as e:
        print(f"  ❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


def main():
    print("\n" + "="*60)
    print("  SOVEREIGN V5 - ML MODEL VALIDATION")
    print("="*60)
    print(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Step 1: Check model files exist
    if not check_model_files():
        print("\n❌ Cannot validate - no models found")
        print("   Train models first with: python3 train_gpu.py")
        return

    # Step 2: Try loading models
    adapter = test_model_loading()

    if not adapter:
        print("\n❌ Cannot validate - models failed to load")
        return

    # Step 3: Fetch test data
    data = fetch_test_data()

    # Step 4: Run prediction tests
    run_prediction_test(adapter, data)

    print("\n" + "="*60)
    print("  VALIDATION COMPLETE")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
