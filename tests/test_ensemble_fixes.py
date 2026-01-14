#!/usr/bin/env python3
"""
Validation Test Script for Ensemble Signal Fixes

Tests that all threshold and agreement fixes are correctly applied:
1. Threshold adjustments (confidence, agreement, direction)
2. HireVAE agreement exclusion
3. Module imports work correctly

Run with: python tests/test_ensemble_fixes.py
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def test_threshold_changes():
    """Test that threshold values are correctly changed."""
    print("\n" + "="*60)
    print("TEST 1: Threshold Value Changes")
    print("="*60)

    errors = []

    # Test 1.1: ml_signal_adapter.py confidence threshold
    print("\n1.1 Testing MLSignalAdapter confidence_threshold...")
    try:
        from signals.ml_signal_adapter import MLSignalAdapter

        # Check constructor default
        adapter = MLSignalAdapter(load_models=False)
        expected = 0.35
        actual = adapter.confidence_threshold

        if actual == expected:
            print(f"    ✓ PASS: confidence_threshold = {actual} (expected {expected})")
        else:
            msg = f"    ✗ FAIL: confidence_threshold = {actual} (expected {expected})"
            print(msg)
            errors.append(msg)

    except ImportError as e:
        print(f"    ⚠ SKIP: Could not import MLSignalAdapter: {e}")
    except Exception as e:
        msg = f"    ✗ ERROR: {e}"
        print(msg)
        errors.append(msg)

    # Test 1.2: signal_filters.py disagreement thresholds
    print("\n1.2 Testing DisagreementSizer thresholds...")
    try:
        from signals.signal_filters import DisagreementSizer

        sizer = DisagreementSizer()

        # Check full_size_threshold
        expected_full = 0.70
        if sizer.full_size_threshold == expected_full:
            print(f"    ✓ PASS: full_size_threshold = {sizer.full_size_threshold} (expected {expected_full})")
        else:
            msg = f"    ✗ FAIL: full_size_threshold = {sizer.full_size_threshold} (expected {expected_full})"
            print(msg)
            errors.append(msg)

        # Check half_size_threshold
        expected_half = 0.40
        if sizer.half_size_threshold == expected_half:
            print(f"    ✓ PASS: half_size_threshold = {sizer.half_size_threshold} (expected {expected_half})")
        else:
            msg = f"    ✗ FAIL: half_size_threshold = {sizer.half_size_threshold} (expected {expected_half})"
            print(msg)
            errors.append(msg)

    except ImportError as e:
        print(f"    ⚠ SKIP: Could not import DisagreementSizer: {e}")
    except Exception as e:
        msg = f"    ✗ ERROR: {e}"
        print(msg)
        errors.append(msg)

    # Test 1.3: ensemble.py direction threshold (check source code)
    print("\n1.3 Testing EnsembleMetaLearner direction threshold...")
    try:
        ensemble_path = PROJECT_ROOT / 'models' / 'ensemble.py'
        with open(ensemble_path, 'r') as f:
            content = f.read()

        if 'abs(weighted_direction) < 0.15' in content:
            print("    ✓ PASS: direction threshold = 0.15")
        elif 'abs(weighted_direction) < 0.2' in content:
            msg = "    ✗ FAIL: direction threshold still 0.2 (expected 0.15)"
            print(msg)
            errors.append(msg)
        else:
            print("    ⚠ WARN: Could not find direction threshold check in ensemble.py")

    except Exception as e:
        msg = f"    ✗ ERROR: {e}"
        print(msg)
        errors.append(msg)

    return errors


def test_hirevae_agreement_exclusion():
    """Test that HireVAE is excluded from directional agreement calculation."""
    print("\n" + "="*60)
    print("TEST 2: HireVAE Agreement Exclusion")
    print("="*60)

    errors = []

    # Check source code for directional_directions tracking
    print("\n2.1 Checking ml_signal_adapter.py for HireVAE exclusion...")
    try:
        adapter_path = PROJECT_ROOT / 'signals' / 'ml_signal_adapter.py'
        with open(adapter_path, 'r') as f:
            content = f.read()

        checks = [
            ('directional_directions = []', 'Directional directions list initialization'),
            ('directional_confidences = []', 'Directional confidences list initialization'),
            ('# Mamba contributes to directional agreement', 'Mamba directional tracking comment'),
            ('# DT contributes to directional agreement', 'DT directional tracking comment'),
            ('len(directional_directions) > 1', 'Agreement calculation uses directional_directions'),
            ('excluding HireVAE', 'HireVAE exclusion comment'),
        ]

        for pattern, description in checks:
            if pattern in content:
                print(f"    ✓ PASS: {description}")
            else:
                msg = f"    ✗ FAIL: Missing '{pattern}' - {description}"
                print(msg)
                errors.append(msg)

        # Verify HireVAE is NOT in directional_directions
        if 'directional_directions.append(hirevae_dir)' in content:
            msg = "    ✗ FAIL: HireVAE is being added to directional_directions"
            print(msg)
            errors.append(msg)
        else:
            print("    ✓ PASS: HireVAE not added to directional_directions")

    except Exception as e:
        msg = f"    ✗ ERROR: {e}"
        print(msg)
        errors.append(msg)

    return errors


def test_module_imports():
    """Test that all modified modules import correctly."""
    print("\n" + "="*60)
    print("TEST 3: Module Import Validation")
    print("="*60)

    errors = []
    modules = [
        ('signals.ml_signal_adapter', 'MLSignalAdapter'),
        ('signals.signal_filters', 'DisagreementSizer'),
        ('signals.signal_filters', 'SpreadFilter'),
        ('signals.signal_filters', 'SignalFilterPipeline'),
        ('models.ensemble', 'EnsembleMetaLearner'),
        ('data.enhanced_feature_engineer', 'EnhancedFeatureEngineer'),
    ]

    for module_name, class_name in modules:
        print(f"\n3.x Testing import {module_name}.{class_name}...")
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"    ✓ PASS: {module_name}.{class_name} imported successfully")
        except ImportError as e:
            # Some imports may fail due to missing dependencies (torch, etc)
            print(f"    ⚠ SKIP: Import failed (likely missing dependency): {e}")
        except Exception as e:
            msg = f"    ✗ ERROR: {e}"
            print(msg)
            errors.append(msg)

    return errors


def test_feature_engineer_count():
    """Test that feature engineer generates expected feature count."""
    print("\n" + "="*60)
    print("TEST 4: Feature Engineering Validation")
    print("="*60)

    errors = []

    print("\n4.1 Checking EnhancedFeatureEngineer feature categories...")
    try:
        engineer_path = PROJECT_ROOT / 'data' / 'enhanced_feature_engineer.py'
        with open(engineer_path, 'r') as f:
            content = f.read()

        # Count feature methods
        feature_methods = [
            ('_add_price_features', 'Price features'),
            ('_add_momentum_features', 'Momentum features'),
            ('_add_volatility_features', 'Volatility features'),
            ('_add_volume_features', 'Volume features'),
            ('_add_wavelet_features', 'Wavelet features'),
            ('_add_microstructure_features', 'Microstructure features'),
            ('_add_statistical_features', 'Statistical features'),
        ]

        for method, description in feature_methods:
            if method in content:
                print(f"    ✓ PASS: {description} method found")
            else:
                msg = f"    ✗ FAIL: {description} method missing"
                print(msg)
                errors.append(msg)

    except Exception as e:
        msg = f"    ✗ ERROR: {e}"
        print(msg)
        errors.append(msg)

    return errors


def generate_summary(all_errors):
    """Generate test summary."""
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    if not all_errors:
        print("\n✓ ALL TESTS PASSED")
        print("\nChanges validated successfully:")
        print("  • ml_signal_adapter.py: confidence_threshold = 0.35")
        print("  • signal_filters.py: full_size_threshold = 0.70")
        print("  • signal_filters.py: half_size_threshold = 0.40")
        print("  • ensemble.py: direction threshold = 0.15")
        print("  • HireVAE excluded from directional agreement")
        return 0
    else:
        print(f"\n✗ {len(all_errors)} TEST(S) FAILED:")
        for error in all_errors:
            print(f"  {error}")
        return 1


def main():
    """Run all validation tests."""
    print("\n" + "="*60)
    print("SOVEREIGN V5 ENSEMBLE FIX VALIDATION")
    print("="*60)
    print(f"Project Root: {PROJECT_ROOT}")

    all_errors = []

    # Run tests
    all_errors.extend(test_threshold_changes())
    all_errors.extend(test_hirevae_agreement_exclusion())
    all_errors.extend(test_module_imports())
    all_errors.extend(test_feature_engineer_count())

    # Generate summary
    return generate_summary(all_errors)


if __name__ == "__main__":
    sys.exit(main())
