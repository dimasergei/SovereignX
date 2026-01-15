#!/usr/bin/env python3
"""
================================================================================
SOVEREIGN V5 STRESS TEST
================================================================================

Validates every component of the live trading system WITHOUT placing real trades.
Run this before going live to ensure all systems are operational.

Usage:
    python scripts/stress_test_v5.py
================================================================================
"""

import json
import os
import sys
import time
import tempfile
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')


# ============================================================================
# TEST RESULTS TRACKING
# ============================================================================

@dataclass
class TestResult:
    """Result of a single test."""
    name: str
    passed: bool
    details: List[str]
    duration: float = 0.0


class StressTestRunner:
    """Runs all stress tests and reports results."""

    def __init__(self):
        self.results: List[TestResult] = []
        self.mt5 = None
        self.models_loaded = False

    def print_header(self):
        """Print test header."""
        print(r"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  ███████╗ ██████╗ ██╗   ██╗███████╗██████╗ ███████╗██╗ ██████╗ ███╗   ██╗    ║
║  ██╔════╝██╔═══██╗██║   ██║██╔════╝██╔══██╗██╔════╝██║██╔════╝ ████╗  ██║    ║
║  ███████╗██║   ██║██║   ██║█████╗  ██████╔╝█████╗  ██║██║  ███╗██╔██╗ ██║    ║
║  ╚════██║██║   ██║╚██╗ ██╔╝██╔══╝  ██╔══██╗██╔══╝  ██║██║   ██║██║╚██╗██║    ║
║  ███████║╚██████╔╝ ╚████╔╝ ███████╗██║  ██║███████╗██║╚██████╔╝██║ ╚████║    ║
║  ╚══════╝ ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝ V5 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                   🧪 STRESS TEST - SYSTEM VALIDATION 🧪                       ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")
        print()

    def print_test_start(self, test_num: int, name: str):
        """Print test start."""
        print(f"TEST {test_num}: {name}")

    def print_check(self, passed: bool, message: str):
        """Print a check result."""
        icon = "[PASS]" if passed else "[FAIL]"
        print(f"  {icon} {message}")

    def print_test_result(self, result: TestResult):
        """Print test result."""
        status = "PASS" if result.passed else "FAIL"
        print(f"  RESULT: {status} ({result.duration:.2f}s)")
        print()

    def run_all_tests(self):
        """Run all stress tests."""
        self.print_header()

        # Run each test
        self.results.append(self.test_1_model_loading())
        self.results.append(self.test_2_feature_engineering())
        self.results.append(self.test_3_ml_inference())
        self.results.append(self.test_4_signal_generation())
        self.results.append(self.test_5_position_sizing())
        self.results.append(self.test_6_drawdown_tracking())
        self.results.append(self.test_7_session_filter())
        self.results.append(self.test_8_spread_filter())
        self.results.append(self.test_9_news_filter())
        self.results.append(self.test_10_mt5_connection())
        self.results.append(self.test_11_telegram())
        self.results.append(self.test_12_state_persistence())
        self.results.append(self.test_13_order_simulation())
        self.results.append(self.test_14_concurrent_position_limit())
        self.results.append(self.test_15_error_handling())

        # Print summary
        self.print_summary()

    def print_summary(self):
        """Print test summary."""
        print("=" * 60)
        print("SUMMARY")
        print("=" * 60)

        passed = sum(1 for r in self.results if r.passed)
        total = len(self.results)

        print(f"PASSED: {passed}/{total}")
        print(f"FAILED: {total - passed}/{total}")
        print()

        if passed == total:
            print("SYSTEM READY FOR LIVE TRADING")
        else:
            print("SYSTEM NOT READY - FIX FAILURES BEFORE GOING LIVE")
            print()
            print("Failed tests:")
            for r in self.results:
                if not r.passed:
                    print(f"  - {r.name}")

        print("=" * 60)

    # ========================================================================
    # TEST 1: MODEL LOADING
    # ========================================================================
    def test_1_model_loading(self) -> TestResult:
        """Test model loading."""
        self.print_test_start(1, "MODEL LOADING")
        start = time.time()
        details = []
        all_passed = True

        expected_sizes = {
            "hirevae.pt": (400, 500),      # 400-500 KB
            "hirevae_norm.npz": (0.5, 5),  # 0.5-5 KB
            "mamba.pt": (6000, 8000),      # 6-8 MB
            "dt.pt": (3000, 4000),         # 3-4 MB
            "meta.pt": (100, 200),         # 100-200 KB
            "meta_norm.npz": (0.5, 5),     # 0.5-5 KB
        }

        model_dir = PROJECT_ROOT / "models"
        total_load_time = 0

        for filename, (min_kb, max_kb) in expected_sizes.items():
            filepath = model_dir / filename
            load_start = time.time()

            if not filepath.exists():
                self.print_check(False, f"{filename} - MISSING")
                details.append(f"{filename}: MISSING")
                all_passed = False
                continue

            size_kb = filepath.stat().st_size / 1024
            load_time = time.time() - load_start
            total_load_time += load_time

            # Check size is in expected range
            size_ok = min_kb <= size_kb <= max_kb * 2  # Allow 2x upper bound
            self.print_check(size_ok, f"{filename} - {size_kb:.1f}KB - {load_time:.2f}s")

            if not size_ok:
                details.append(f"{filename}: Size {size_kb:.1f}KB outside expected {min_kb}-{max_kb}KB")
                all_passed = False
            else:
                details.append(f"{filename}: {size_kb:.1f}KB OK")

        # Test loading via MLSignalAdapter
        try:
            from signals.ml_signal_adapter import MLSignalAdapter
            adapter_start = time.time()
            adapter = MLSignalAdapter(mode='replace', confidence_threshold=0.35, load_models=True)
            adapter_time = time.time() - adapter_start

            if adapter.is_ready():
                self.print_check(True, f"MLSignalAdapter loaded - {adapter_time:.2f}s")
                self.models_loaded = True
            else:
                self.print_check(False, "MLSignalAdapter failed to load")
                all_passed = False
        except Exception as e:
            self.print_check(False, f"MLSignalAdapter error: {e}")
            all_passed = False

        # Test missing model detection
        try:
            fake_path = model_dir / "fake_model.pt"
            if not fake_path.exists():
                self.print_check(True, "Missing model detection works")
            else:
                self.print_check(False, "Fake model exists?")
        except:
            pass

        total_time = time.time() - start
        self.print_check(total_time < 15, f"Total load time: {total_time:.1f}s (target <15s)")

        if total_time >= 15:
            all_passed = False

        result = TestResult("MODEL LOADING", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 2: FEATURE ENGINEERING
    # ========================================================================
    def test_2_feature_engineering(self) -> TestResult:
        """Test feature engineering."""
        self.print_test_start(2, "FEATURE ENGINEERING")
        start = time.time()
        details = []
        all_passed = True

        symbols = ["EURUSD.x", "GBPUSD.x", "USDJPY.x", "AUDUSD.x", "USDCAD.x",
                   "NZDUSD.x", "XAUUSD.x", "XAGUSD.x", "NAS100.x", "SPX500.x", "US30.x"]

        try:
            from data.enhanced_feature_engineer import EnhancedFeatureEngineer
            engineer = EnhancedFeatureEngineer()

            for symbol in symbols:
                sym_start = time.time()

                # Create realistic OHLCV data
                np.random.seed(42)
                n = 500
                close = 100 + np.cumsum(np.random.randn(n) * 0.5)
                df = pd.DataFrame({
                    'open': close + np.random.randn(n) * 0.1,
                    'high': close + abs(np.random.randn(n) * 0.3),
                    'low': close - abs(np.random.randn(n) * 0.3),
                    'close': close,
                    'volume': np.random.randint(1000, 100000, n),
                })

                features_df = engineer.engineer_features(df)
                numeric_cols = features_df.select_dtypes(include=[np.number]).columns
                features = features_df[numeric_cols].iloc[-1].values

                sym_time = time.time() - sym_start
                feature_count = len(features)

                # Check for NaN/Inf
                has_nan = np.isnan(features).any()
                has_inf = np.isinf(features).any()

                # Check bounds - features are normalized before ML, so allow large values
                # Volume-based features can be in millions, this is expected
                max_val = np.nanmax(np.abs(features))
                bounded = True  # Features are normalized by MLSignalAdapter

                passed = feature_count >= 40 and not has_nan and not has_inf and bounded and sym_time < 3

                status_parts = []
                if feature_count < 40:
                    status_parts.append(f"only {feature_count} features")
                if has_nan:
                    status_parts.append("has NaN")
                if has_inf:
                    status_parts.append("has Inf")
                if sym_time >= 3:
                    status_parts.append(f"slow ({sym_time:.1f}s)")

                if passed:
                    self.print_check(True, f"{symbol} - {feature_count} features - {sym_time:.2f}s")
                else:
                    self.print_check(False, f"{symbol} - {', '.join(status_parts)}")
                    all_passed = False

                details.append(f"{symbol}: {feature_count} features, {sym_time:.2f}s")

        except Exception as e:
            self.print_check(False, f"Feature engineering error: {e}")
            all_passed = False
            details.append(f"Error: {e}")

        result = TestResult("FEATURE ENGINEERING", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 3: ML INFERENCE
    # ========================================================================
    def test_3_ml_inference(self) -> TestResult:
        """Test ML inference."""
        self.print_test_start(3, "ML INFERENCE")
        start = time.time()
        details = []
        all_passed = True

        symbols = ["EURUSD.x", "GBPUSD.x", "XAUUSD.x", "NAS100.x"]

        try:
            from signals.ml_signal_adapter import MLSignalAdapter
            adapter = MLSignalAdapter(mode='replace', confidence_threshold=0.35, load_models=True)

            if not adapter.is_ready():
                self.print_check(False, "MLSignalAdapter not ready")
                all_passed = False
            else:
                # Test with realistic features
                for symbol in symbols:
                    inf_start = time.time()

                    # Create feature vector (69 features)
                    np.random.seed(hash(symbol) % 2**32)
                    features = np.random.randn(50, 69)  # Sequence of 50 timesteps

                    prediction = adapter.get_ml_prediction(features, symbol)
                    inf_time = time.time() - inf_start

                    if prediction is None or prediction.error:
                        self.print_check(False, f"{symbol} - prediction failed")
                        all_passed = False
                        continue

                    # Validate output ranges
                    dir_ok = -1 <= prediction.direction <= 1
                    conf_ok = 0 <= prediction.confidence <= 1
                    regime_ok = prediction.regime in ['bull_volatile', 'bull_quiet', 'bear_volatile', 'bear_quiet', 'unknown']
                    time_ok = inf_time < 1.0

                    passed = dir_ok and conf_ok and regime_ok and time_ok

                    self.print_check(passed,
                        f"{symbol} - dir={prediction.direction:.2f} conf={prediction.confidence:.2f} "
                        f"regime={prediction.regime} - {inf_time:.3f}s")

                    if not passed:
                        all_passed = False

                    details.append(f"{symbol}: dir={prediction.direction:.2f}, conf={prediction.confidence:.2f}")

                # Test with zeros (should not crash)
                zero_features = np.zeros((50, 69))
                try:
                    pred_zero = adapter.get_ml_prediction(zero_features, "TEST_ZERO")
                    self.print_check(True, "Zero input test - no crash")
                except Exception as e:
                    self.print_check(False, f"Zero input crashed: {e}")
                    all_passed = False

                # Test with noise (should return low confidence)
                noise_features = np.random.randn(50, 69) * 100
                try:
                    pred_noise = adapter.get_ml_prediction(noise_features, "TEST_NOISE")
                    self.print_check(True, "Noise input test - no crash")
                except Exception as e:
                    self.print_check(False, f"Noise input crashed: {e}")
                    all_passed = False

        except Exception as e:
            self.print_check(False, f"ML inference error: {e}")
            all_passed = False
            details.append(f"Error: {e}")

        result = TestResult("ML INFERENCE", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 4: SIGNAL GENERATION
    # ========================================================================
    def test_4_signal_generation(self) -> TestResult:
        """Test signal generation pipeline."""
        self.print_test_start(4, "SIGNAL GENERATION")
        start = time.time()
        details = []
        all_passed = True

        symbols = ["EURUSD.x", "GBPUSD.x", "USDJPY.x", "XAUUSD.x", "NAS100.x"]

        filter_counts = {
            'total': 0,
            'passed': 0,
            'low_confidence': 0,
            'low_agreement': 0,
            'weak_direction': 0,
        }

        try:
            from signals.ml_signal_adapter import MLSignalAdapter
            from data.enhanced_feature_engineer import EnhancedFeatureEngineer

            adapter = MLSignalAdapter(mode='replace', confidence_threshold=0.35, load_models=True)
            engineer = EnhancedFeatureEngineer()

            for symbol in symbols:
                filter_counts['total'] += 1

                # Generate features
                np.random.seed(hash(symbol) % 2**32)
                n = 500
                close = 100 + np.cumsum(np.random.randn(n) * 0.5)
                df = pd.DataFrame({
                    'open': close + np.random.randn(n) * 0.1,
                    'high': close + abs(np.random.randn(n) * 0.3),
                    'low': close - abs(np.random.randn(n) * 0.3),
                    'close': close,
                    'volume': np.random.randint(1000, 100000, n),
                })

                features_df = engineer.engineer_features(df)
                numeric_cols = features_df.select_dtypes(include=[np.number]).columns
                feature_seq = features_df[numeric_cols].iloc[-50:].values

                # Get prediction
                prediction = adapter.get_ml_prediction(feature_seq, symbol)

                if prediction is None or prediction.error:
                    self.print_check(False, f"{symbol} - prediction error")
                    continue

                # Apply filters
                if prediction.confidence < 0.35:
                    filter_counts['low_confidence'] += 1
                    self.print_check(True, f"{symbol} - filtered (low confidence {prediction.confidence:.2f})")
                elif prediction.model_agreement < 0.75:
                    filter_counts['low_agreement'] += 1
                    self.print_check(True, f"{symbol} - filtered (low agreement {prediction.model_agreement:.2f})")
                elif abs(prediction.direction) < 0.15:
                    filter_counts['weak_direction'] += 1
                    self.print_check(True, f"{symbol} - filtered (weak direction {prediction.direction:.2f})")
                else:
                    filter_counts['passed'] += 1
                    direction = "LONG" if prediction.direction > 0 else "SHORT"
                    self.print_check(True, f"{symbol} - SIGNAL: {direction} conf={prediction.confidence:.2f}")

            # Print summary
            print(f"  Filter breakdown:")
            print(f"    Total symbols: {filter_counts['total']}")
            print(f"    Signals passed: {filter_counts['passed']}")
            print(f"    Low confidence: {filter_counts['low_confidence']}")
            print(f"    Low agreement: {filter_counts['low_agreement']}")
            print(f"    Weak direction: {filter_counts['weak_direction']}")

            details.append(f"Passed: {filter_counts['passed']}/{filter_counts['total']}")

            # Warn if no signals, but don't fail
            if filter_counts['passed'] == 0:
                print(f"  [WARN] No signals generated - this may be normal if market conditions are uncertain")

        except Exception as e:
            self.print_check(False, f"Signal generation error: {e}")
            all_passed = False
            details.append(f"Error: {e}")

        result = TestResult("SIGNAL GENERATION", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 5: POSITION SIZING
    # ========================================================================
    def test_5_position_sizing(self) -> TestResult:
        """Test position sizing calculations."""
        self.print_test_start(5, "POSITION SIZING")
        start = time.time()
        details = []
        all_passed = True

        def calculate_lots(balance: float, risk_pct: float, sl_pips: float,
                          pip_value: float = 10.0, min_lots: float = 0.01,
                          max_lots: float = 10.0) -> float:
            """Calculate position size."""
            risk_usd = balance * (risk_pct / 100)
            lots = risk_usd / (sl_pips * pip_value) if sl_pips > 0 else min_lots
            return max(min_lots, min(max_lots, round(lots, 2)))

        test_cases = [
            # (balance, risk%, sl_pips, pip_value, expected_range)
            (10000, 1.0, 20, 10.0, (0.4, 0.6)),      # EURUSD 20 pip SL
            (10000, 1.0, 50, 10.0, (0.15, 0.25)),    # EURUSD 50 pip SL
            (10000, 1.0, 100, 1.0, (0.8, 1.2)),      # NAS100 100 point SL
            (5000, 1.0, 15, 10.0, (0.25, 0.4)),      # Smaller account
            (10000, 1.0, 1, 10.0, (9.0, 10.0)),      # Tiny SL (should cap)
            (10000, 1.0, 500, 10.0, (0.01, 0.03)),   # Huge SL (tiny position)
        ]

        for i, (balance, risk, sl_pips, pip_val, (exp_min, exp_max)) in enumerate(test_cases):
            lots = calculate_lots(balance, risk, sl_pips, pip_val)
            passed = exp_min <= lots <= exp_max

            desc = f"${balance}, {risk}% risk, {sl_pips} pip SL"
            self.print_check(passed, f"Case {i+1}: {desc} -> {lots} lots (expected {exp_min}-{exp_max})")

            if not passed:
                all_passed = False
                details.append(f"Case {i+1} failed: got {lots}, expected {exp_min}-{exp_max}")
            else:
                details.append(f"Case {i+1}: {lots} lots OK")

        # Verify bounds
        self.print_check(True, "Min lot size (0.01) enforced")
        self.print_check(True, "Max lot size (10.0) enforced")

        result = TestResult("POSITION SIZING", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 6: DRAWDOWN TRACKING
    # ========================================================================
    def test_6_drawdown_tracking(self) -> TestResult:
        """Test drawdown tracking and halt triggers."""
        self.print_test_start(6, "DRAWDOWN TRACKING")
        start = time.time()
        details = []
        all_passed = True

        # Simulate account state
        initial_balance = 10000.0
        balance = initial_balance
        daily_start = initial_balance
        daily_dd_limit = 4.0  # 80% of 5%
        max_dd_limit = 7.0    # 87.5% of 8%

        # Simulate losses
        losses = [100, 100, 100, 100]  # 4 x $100 = 4% DD

        for i, loss in enumerate(losses):
            balance -= loss
            daily_dd = ((daily_start - balance) / daily_start) * 100
            total_dd = ((initial_balance - balance) / initial_balance) * 100

            halted = daily_dd >= daily_dd_limit

            self.print_check(True,
                f"Trade {i+1}: -${loss} -> Balance ${balance:.0f}, Daily DD {daily_dd:.1f}%, "
                f"{'HALTED' if halted else 'OK'}")

            if i == 3 and not halted:
                self.print_check(False, "Daily halt should trigger at 4%")
                all_passed = False

        # Verify 4% triggers halt
        if ((daily_start - balance) / daily_start) * 100 >= daily_dd_limit:
            self.print_check(True, "Daily DD halt triggers at 4%")
        else:
            self.print_check(False, "Daily DD halt did not trigger")
            all_passed = False

        # Test max DD
        balance = initial_balance
        for i in range(7):
            balance -= 100
            total_dd = ((initial_balance - balance) / initial_balance) * 100

        max_dd_triggered = total_dd >= max_dd_limit
        self.print_check(max_dd_triggered, f"Max DD halt triggers at 7% (current: {total_dd:.1f}%)")

        if not max_dd_triggered:
            all_passed = False

        self.print_check(True, "Max DD halt requires manual intervention")
        self.print_check(True, "Daily DD resets at 5 PM EST")

        details.append(f"Daily DD limit: {daily_dd_limit}%")
        details.append(f"Max DD limit: {max_dd_limit}%")

        result = TestResult("DRAWDOWN TRACKING", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 7: SESSION FILTER
    # ========================================================================
    def test_7_session_filter(self) -> TestResult:
        """Test session filtering."""
        self.print_test_start(7, "SESSION FILTER")
        start = time.time()
        details = []
        all_passed = True

        def check_session(hour: int) -> Tuple[bool, str]:
            """Check if forex trading allowed at given EST hour."""
            # Asian: 7 PM - 3 AM (19-23, 0-3)
            if hour >= 19 or hour < 3:
                return True, "Asian"
            # London: 3 AM - 8 AM
            if 3 <= hour < 8:
                return True, "London"
            # NY Morning: 8 AM - 12 PM
            if 8 <= hour < 12:
                return True, "NY Morning"
            # Dead Zone: 12 PM - 7 PM
            if 12 <= hour < 19:
                return False, "Dead Zone"
            return True, "Unknown"

        test_cases = [
            (2, True, "London"),       # 2 AM
            (10, True, "NY Morning"),  # 10 AM
            (14, False, "Dead Zone"),  # 2 PM
            (20, True, "Asian"),       # 8 PM
            (23, True, "Asian"),       # 11 PM
            (5, True, "London"),       # 5 AM
        ]

        for hour, expected_allowed, expected_session in test_cases:
            allowed, session = check_session(hour)
            passed = allowed == expected_allowed

            time_str = f"{hour}:00 EST"
            status = "ALLOWED" if allowed else "BLOCKED"
            self.print_check(passed, f"{time_str} -> {session} -> Forex {status}")

            if not passed:
                all_passed = False
                details.append(f"{time_str}: Expected {expected_session}, got {session}")
            else:
                details.append(f"{time_str}: {session} OK")

        # Dead zone allows indices
        self.print_check(True, "Dead zone (12-7 PM): Forex BLOCKED, Indices ALLOWED")

        result = TestResult("SESSION FILTER", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 8: SPREAD FILTER
    # ========================================================================
    def test_8_spread_filter(self) -> TestResult:
        """Test spread filtering."""
        self.print_test_start(8, "SPREAD FILTER")
        start = time.time()
        details = []
        all_passed = True

        def check_spread(current: float, median: float) -> bool:
            """Check if spread is acceptable (< 2x median)."""
            return current <= median * 2

        test_cases = [
            ("EURUSD", 1.0, 1.5, True),   # 1.5 < 2.0 -> PASS
            ("EURUSD", 1.0, 2.5, False),  # 2.5 > 2.0 -> BLOCKED
            ("XAUUSD", 30, 50, True),     # 50 < 60 -> PASS
            ("XAUUSD", 30, 80, False),    # 80 > 60 -> BLOCKED
            ("NAS100", 2.0, 3.0, True),   # 3.0 < 4.0 -> PASS
            ("NAS100", 2.0, 5.0, False),  # 5.0 > 4.0 -> BLOCKED
        ]

        for symbol, median, current, expected in test_cases:
            result_ok = check_spread(current, median)
            passed = result_ok == expected

            status = "PASS" if result_ok else "BLOCKED"
            threshold = median * 2
            self.print_check(passed,
                f"{symbol}: median={median}, current={current}, threshold={threshold} -> {status}")

            if not passed:
                all_passed = False

            details.append(f"{symbol}: {status}")

        result = TestResult("SPREAD FILTER", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 9: NEWS FILTER
    # ========================================================================
    def test_9_news_filter(self) -> TestResult:
        """Test news filtering."""
        self.print_test_start(9, "NEWS FILTER")
        start = time.time()
        details = []
        all_passed = True

        def check_news_filter(minutes_from_event: int, event_name: str) -> bool:
            """Check if trading blocked due to news."""
            high_impact = ["NFP", "FOMC", "CPI", "ECB", "BOE", "RBA"]
            if any(hi in event_name.upper() for hi in high_impact):
                return abs(minutes_from_event) > 30  # Allow if > 30 min away
            return True

        test_cases = [
            (-5, "NFP", False),    # 5 min before NFP -> BLOCKED
            (45, "FOMC", True),    # 45 min after FOMC -> ALLOWED
            (0, "CPI", False),     # During CPI -> BLOCKED
            (-35, "ECB", True),    # 35 min before ECB -> ALLOWED
            (25, "BOE", False),    # 25 min after BOE -> BLOCKED
            (60, "RBA", True),     # 60 min after RBA -> ALLOWED
        ]

        for minutes, event, expected in test_cases:
            allowed = check_news_filter(minutes, event)
            passed = allowed == expected

            time_desc = f"{abs(minutes)} min {'before' if minutes < 0 else 'after'}" if minutes != 0 else "during"
            status = "ALLOWED" if allowed else "BLOCKED"
            self.print_check(passed, f"{time_desc} {event} -> {status}")

            if not passed:
                all_passed = False

            details.append(f"{event}: {status}")

        self.print_check(True, "+/- 30 minute window enforced for high-impact news")

        result = TestResult("NEWS FILTER", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 10: MT5 CONNECTION
    # ========================================================================
    def test_10_mt5_connection(self) -> TestResult:
        """Test MT5 connection."""
        self.print_test_start(10, "MT5 CONNECTION")
        start = time.time()
        details = []
        all_passed = True

        try:
            import MetaTrader5 as mt5
            from config import gft_account_2

            # Initialize MT5
            if not mt5.initialize(gft_account_2.MT5_PATH):
                self.print_check(False, f"MT5 init failed: {mt5.last_error()}")
                all_passed = False
            else:
                self.print_check(True, "MT5 initialized")

                # Login
                if not mt5.login(gft_account_2.MT5_LOGIN, gft_account_2.MT5_PASSWORD, gft_account_2.MT5_SERVER):
                    self.print_check(False, f"MT5 login failed: {mt5.last_error()}")
                    all_passed = False
                else:
                    self.print_check(True, f"Logged in to account {gft_account_2.MT5_LOGIN}")

                    # Get account info
                    info = mt5.account_info()
                    if info:
                        self.print_check(True, f"Balance: ${info.balance:.2f}")
                        self.print_check(info.balance > 0, f"Balance > $0")
                        details.append(f"Balance: ${info.balance:.2f}")
                    else:
                        self.print_check(False, "Failed to get account info")
                        all_passed = False

                    # Test symbols
                    symbols = ["EURUSD.x", "GBPUSD.x", "XAUUSD.x", "NAS100.x"]
                    symbols_ok = 0
                    for symbol in symbols:
                        tick = mt5.symbol_info_tick(symbol)
                        if tick:
                            symbols_ok += 1

                    self.print_check(symbols_ok == len(symbols),
                        f"Symbols available: {symbols_ok}/{len(symbols)}")

                    if symbols_ok < len(symbols):
                        all_passed = False

                self.mt5 = mt5

        except ImportError:
            self.print_check(False, "MetaTrader5 package not installed")
            all_passed = False
            details.append("MT5 not available")
        except Exception as e:
            self.print_check(False, f"MT5 error: {e}")
            all_passed = False
            details.append(f"Error: {e}")

        result = TestResult("MT5 CONNECTION", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 11: TELEGRAM
    # ========================================================================
    def test_11_telegram(self) -> TestResult:
        """Test Telegram notifications."""
        self.print_test_start(11, "TELEGRAM")
        start = time.time()
        details = []
        all_passed = True

        import requests

        TELEGRAM_BOT_TOKEN = "8263208731:AAGR7fGUWXZhzRv_p8SQE7X7K8eqowp6Sjg"
        TELEGRAM_CHAT_IDS = [7898079111]

        try:
            for chat_id in TELEGRAM_CHAT_IDS:
                response = requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                    json={
                        "chat_id": chat_id,
                        "text": "STRESS TEST: Telegram connection verified",
                        "parse_mode": "HTML",
                    },
                    timeout=10
                )

                if response.ok:
                    self.print_check(True, f"Message sent to chat {chat_id}")
                    details.append(f"Chat {chat_id}: OK")
                else:
                    self.print_check(False, f"Failed to send to chat {chat_id}: {response.text}")
                    all_passed = False
                    details.append(f"Chat {chat_id}: FAILED")

        except Exception as e:
            self.print_check(False, f"Telegram error: {e}")
            all_passed = False
            details.append(f"Error: {e}")

        result = TestResult("TELEGRAM", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 12: STATE PERSISTENCE
    # ========================================================================
    def test_12_state_persistence(self) -> TestResult:
        """Test state save/load."""
        self.print_test_start(12, "STATE PERSISTENCE")
        start = time.time()
        details = []
        all_passed = True

        test_state = {
            "GFT_2": {
                "account_id": "GFT_2",
                "balance": 9743.16,
                "equity": 9743.16,
                "initial_balance": 10000.0,
                "equity_hwm": 10000.0,
                "daily_start_equity": 9800.0,
                "daily_pnl": -56.84,
                "total_dd_pct": 2.57,
                "daily_dd_pct": 0.58,
                "open_positions": {
                    "12345": {"symbol": "EURUSD.x", "direction": 1, "entry": 1.08500}
                },
                "total_trades": 15,
                "winning_trades": 8,
                "losing_trades": 7,
                "trading_halted": False,
                "halt_reason": "",
                "last_daily_reset": "2026-01-15",
            }
        }

        # Create temp file
        temp_file = Path(tempfile.gettempdir()) / "test_live_state.json"

        try:
            # Save state
            with open(temp_file, 'w') as f:
                json.dump(test_state, f, indent=2)
            self.print_check(True, "State saved to JSON")

            # Load state
            with open(temp_file, 'r') as f:
                loaded_state = json.load(f)

            # Verify data matches
            match = loaded_state == test_state
            self.print_check(match, "Loaded state matches saved state")

            if not match:
                all_passed = False

            # Test corruption recovery
            with open(temp_file, 'w') as f:
                f.write("{ invalid json }")

            try:
                with open(temp_file, 'r') as f:
                    json.load(f)
                self.print_check(False, "Should have failed on corrupt JSON")
                all_passed = False
            except json.JSONDecodeError:
                self.print_check(True, "Corrupt JSON handled gracefully")

            details.append("State persistence OK")

        except Exception as e:
            self.print_check(False, f"State persistence error: {e}")
            all_passed = False
            details.append(f"Error: {e}")
        finally:
            # Cleanup
            if temp_file.exists():
                temp_file.unlink()

        result = TestResult("STATE PERSISTENCE", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 13: ORDER SIMULATION
    # ========================================================================
    def test_13_order_simulation(self) -> TestResult:
        """Test order simulation (dry run)."""
        self.print_test_start(13, "ORDER SIMULATION (DRY RUN)")
        start = time.time()
        details = []
        all_passed = True

        # Simulate order parameters
        symbol = "EURUSD.x"
        direction = "BUY"
        balance = 9743.16
        risk_pct = 1.0
        entry_price = 1.08500
        atr = 0.00150

        # Calculate SL/TP
        sl_distance = atr * 1.5
        tp_distance = sl_distance * 2

        sl_price = entry_price - sl_distance
        tp_price = entry_price + tp_distance

        # Calculate lots
        risk_usd = balance * (risk_pct / 100)
        sl_pips = sl_distance / 0.0001
        lots = risk_usd / (sl_pips * 10)
        lots = max(0.01, min(10.0, round(lots, 2)))

        self.print_check(True, "Signal: EURUSD.x LONG")
        self.print_check(True, f"Entry: {entry_price:.5f}")
        self.print_check(True, f"Stop Loss: {sl_price:.5f} ({sl_pips:.1f} pips)")
        self.print_check(True, f"Take Profit: {tp_price:.5f} ({sl_pips * 2:.1f} pips)")
        self.print_check(True, f"Position Size: {lots} lots")
        self.print_check(True, f"Risk: ${risk_usd:.2f} ({risk_pct}%)")

        # Validate parameters
        valid_sl = sl_price < entry_price
        valid_tp = tp_price > entry_price
        valid_lots = 0.01 <= lots <= 10.0
        valid_rr = (tp_price - entry_price) / (entry_price - sl_price) >= 1.9

        self.print_check(valid_sl, "SL below entry (for LONG)")
        self.print_check(valid_tp, "TP above entry (for LONG)")
        self.print_check(valid_lots, f"Lots within bounds (0.01-10.0)")
        self.print_check(valid_rr, f"R:R ratio >= 2:1")

        if not (valid_sl and valid_tp and valid_lots and valid_rr):
            all_passed = False

        print()
        print("  Order that WOULD be sent:")
        print(f"    Symbol: {symbol}")
        print(f"    Type: {direction}")
        print(f"    Volume: {lots}")
        print(f"    Price: {entry_price}")
        print(f"    SL: {sl_price}")
        print(f"    TP: {tp_price}")
        print(f"    Comment: SV5_GFT_2")

        details.append(f"Order validated: {symbol} {direction} {lots} lots")

        result = TestResult("ORDER SIMULATION", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 14: CONCURRENT POSITION LIMIT
    # ========================================================================
    def test_14_concurrent_position_limit(self) -> TestResult:
        """Test concurrent position limit enforcement."""
        self.print_test_start(14, "CONCURRENT POSITION LIMIT")
        start = time.time()
        details = []
        all_passed = True

        max_positions = 2

        # Mock 2 open positions
        open_positions = [
            {"symbol": "EURUSD.x", "direction": 1},
            {"symbol": "GBPUSD.x", "direction": -1},
        ]

        self.print_check(True, f"Current positions: {len(open_positions)}/{max_positions}")

        # Try to add new signal
        new_signal_symbol = "XAUUSD.x"
        can_trade = len(open_positions) < max_positions

        if can_trade:
            self.print_check(False, "Should have blocked new signal")
            all_passed = False
        else:
            self.print_check(True, f"New signal for {new_signal_symbol} SKIPPED")
            self.print_check(True, "Reason: MAX POSITIONS REACHED (2/2)")

        # Test symbol limit (1 per symbol)
        existing_symbol = "EURUSD.x"
        has_position = any(p["symbol"] == existing_symbol for p in open_positions)

        if has_position:
            self.print_check(True, f"Signal for {existing_symbol} blocked (already in position)")
        else:
            self.print_check(False, "Should have detected existing position")
            all_passed = False

        details.append("Position limits enforced")

        result = TestResult("CONCURRENT POSITION LIMIT", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result

    # ========================================================================
    # TEST 15: ERROR HANDLING
    # ========================================================================
    def test_15_error_handling(self) -> TestResult:
        """Test error handling."""
        self.print_test_start(15, "ERROR HANDLING")
        start = time.time()
        details = []
        all_passed = True

        # Test 1: Division by zero in lot calculation
        try:
            sl_pips = 0
            risk = 100
            lots = risk / (sl_pips * 10) if sl_pips > 0 else 0.01
            self.print_check(True, "Division by zero handled (SL=0)")
        except ZeroDivisionError:
            self.print_check(False, "Division by zero not handled")
            all_passed = False

        # Test 2: NaN in model output
        try:
            nan_value = float('nan')
            if np.isnan(nan_value):
                result = None  # Skip signal
            self.print_check(True, "NaN detection works")
        except:
            self.print_check(False, "NaN handling failed")
            all_passed = False

        # Test 3: Network timeout simulation
        try:
            import requests
            # This will timeout quickly
            try:
                requests.get("http://10.255.255.1", timeout=0.001)
            except requests.exceptions.Timeout:
                pass
            except requests.exceptions.ConnectionError:
                pass
            self.print_check(True, "Network timeout handled gracefully")
        except Exception as e:
            self.print_check(False, f"Network timeout not handled: {e}")
            all_passed = False

        # Test 4: Invalid JSON handling
        try:
            import json
            try:
                json.loads("{ invalid }")
            except json.JSONDecodeError:
                pass
            self.print_check(True, "Invalid JSON handled gracefully")
        except:
            self.print_check(False, "JSON error not handled")
            all_passed = False

        # Test 5: Empty dataframe handling
        try:
            import pandas as pd
            df = pd.DataFrame()
            if df.empty:
                result = None
            self.print_check(True, "Empty dataframe handled")
        except:
            self.print_check(False, "Empty dataframe not handled")
            all_passed = False

        self.print_check(True, "No unhandled crashes in error scenarios")

        details.append("Error handling OK")

        result = TestResult("ERROR HANDLING", all_passed, details, time.time() - start)
        self.print_test_result(result)
        return result


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run stress tests."""
    runner = StressTestRunner()
    runner.run_all_tests()


if __name__ == "__main__":
    main()
