#!/usr/bin/env python3
"""
Research Parameters Verification Script

Verifies that all research-based trading parameters are correctly configured
and validates the trading logic.

Run this before deployment:
    python scripts/verify_research_params.py
"""

import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def verify_trading_constants():
    """Verify trading_constants.py has correct research values."""
    print("\n" + "=" * 60)
    print("VERIFYING: config/trading_constants.py")
    print("=" * 60)

    from config.trading_constants import (
        ADX_PERIOD, ADX_RANGING_MAX, ADX_TRENDING_MIN, ADX_STRONG_TREND,
        RSI_PERIOD, RSI_MOMENTUM_LEVEL,
        EMA_FAST, EMA_MEDIUM, EMA_SLOW,
        ATR_MULT_RANGE, ATR_MULT_MOMENTUM, ATR_MULT_TREND,
        TRAILING_STOP_ENABLED, TRAILING_STOP_PERCENT,
        RANGE_MIN_TOUCHES, RANGE_ENTRY_PERCENTILE, RANGE_MIN_WIDTH_ATR_MULT,
        VOLUME_THRESHOLD_MULT,
        PREFERRED_HOURS_START_UTC, PREFERRED_HOURS_END_UTC
    )

    errors = []

    # ADX thresholds
    if ADX_PERIOD != 10:
        errors.append(f"ADX_PERIOD should be 10, got {ADX_PERIOD}")
    if ADX_RANGING_MAX != 20:
        errors.append(f"ADX_RANGING_MAX should be 20, got {ADX_RANGING_MAX}")
    if ADX_TRENDING_MIN != 30:
        errors.append(f"ADX_TRENDING_MIN should be 30, got {ADX_TRENDING_MIN}")
    if ADX_STRONG_TREND != 45:
        errors.append(f"ADX_STRONG_TREND should be 45, got {ADX_STRONG_TREND}")

    # RSI settings
    if RSI_PERIOD != 5:
        errors.append(f"RSI_PERIOD should be 5, got {RSI_PERIOD}")
    if RSI_MOMENTUM_LEVEL != 50:
        errors.append(f"RSI_MOMENTUM_LEVEL should be 50, got {RSI_MOMENTUM_LEVEL}")

    # EMA structure
    if EMA_FAST != 8:
        errors.append(f"EMA_FAST should be 8, got {EMA_FAST}")
    if EMA_MEDIUM != 21:
        errors.append(f"EMA_MEDIUM should be 21, got {EMA_MEDIUM}")
    if EMA_SLOW != 55:
        errors.append(f"EMA_SLOW should be 55, got {EMA_SLOW}")

    # ATR multipliers
    if ATR_MULT_RANGE != 1.5:
        errors.append(f"ATR_MULT_RANGE should be 1.5, got {ATR_MULT_RANGE}")
    if ATR_MULT_MOMENTUM != 2.0:
        errors.append(f"ATR_MULT_MOMENTUM should be 2.0, got {ATR_MULT_MOMENTUM}")
    if ATR_MULT_TREND != 2.5:
        errors.append(f"ATR_MULT_TREND should be 2.5, got {ATR_MULT_TREND}")

    # Trailing stop
    if not TRAILING_STOP_ENABLED:
        errors.append("TRAILING_STOP_ENABLED should be True")
    if TRAILING_STOP_PERCENT != 0.20:
        errors.append(f"TRAILING_STOP_PERCENT should be 0.20, got {TRAILING_STOP_PERCENT}")

    # Range validation
    if RANGE_MIN_TOUCHES != 3:
        errors.append(f"RANGE_MIN_TOUCHES should be 3, got {RANGE_MIN_TOUCHES}")
    if RANGE_ENTRY_PERCENTILE != 0.15:
        errors.append(f"RANGE_ENTRY_PERCENTILE should be 0.15, got {RANGE_ENTRY_PERCENTILE}")
    if RANGE_MIN_WIDTH_ATR_MULT != 1.5:
        errors.append(f"RANGE_MIN_WIDTH_ATR_MULT should be 1.5, got {RANGE_MIN_WIDTH_ATR_MULT}")

    # Volume
    if VOLUME_THRESHOLD_MULT != 2.0:
        errors.append(f"VOLUME_THRESHOLD_MULT should be 2.0, got {VOLUME_THRESHOLD_MULT}")

    # Execution timing
    if PREFERRED_HOURS_START_UTC != 9:
        errors.append(f"PREFERRED_HOURS_START_UTC should be 9, got {PREFERRED_HOURS_START_UTC}")
    if PREFERRED_HOURS_END_UTC != 13:
        errors.append(f"PREFERRED_HOURS_END_UTC should be 13, got {PREFERRED_HOURS_END_UTC}")

    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("ADX thresholds:")
    print(f"  - ADX < {ADX_RANGING_MAX}: True ranging (mean reversion)")
    print(f"  - ADX {ADX_RANGING_MAX}-{ADX_TRENDING_MIN}: Choppy (caution)")
    print(f"  - ADX {ADX_TRENDING_MIN}-{ADX_STRONG_TREND}: Confirmed trend")
    print(f"  - ADX > {ADX_STRONG_TREND}: Strong trend")

    print(f"\nRSI: Period={RSI_PERIOD}, Momentum level={RSI_MOMENTUM_LEVEL}")
    print(f"EMA: Fast={EMA_FAST}, Medium={EMA_MEDIUM}, Slow={EMA_SLOW}")
    print(f"ATR multipliers: Range={ATR_MULT_RANGE}x, Momentum={ATR_MULT_MOMENTUM}x, Trend={ATR_MULT_TREND}x")
    print(f"Trailing stop: {TRAILING_STOP_PERCENT*100}% from peak")
    print(f"Range validation: {RANGE_MIN_TOUCHES}+ touches, {RANGE_ENTRY_PERCENTILE*100}% entry zone")
    print(f"Volume: {VOLUME_THRESHOLD_MULT}x average required")
    print(f"Execution: {PREFERRED_HOURS_START_UTC}:00-{PREFERRED_HOURS_END_UTC}:00 UTC optimal")

    print("\nPASSED")
    return True


def verify_regime_detector():
    """Verify regime detector uses correct thresholds."""
    print("\n" + "=" * 60)
    print("VERIFYING: signals/regime_detector.py")
    print("=" * 60)

    from signals.regime_detector import RegimeDetector

    detector = RegimeDetector()

    errors = []

    if detector.adx_ranging != 20:
        errors.append(f"adx_ranging should be 20, got {detector.adx_ranging}")
    if detector.adx_trending != 30:
        errors.append(f"adx_trending should be 30, got {detector.adx_trending}")
    if detector.adx_strong != 45:
        errors.append(f"adx_strong should be 45, got {detector.adx_strong}")
    if detector.ema_fast != 8:
        errors.append(f"ema_fast should be 8, got {detector.ema_fast}")
    if detector.ema_medium != 21:
        errors.append(f"ema_medium should be 21, got {detector.ema_medium}")
    if detector.ema_slow != 55:
        errors.append(f"ema_slow should be 55, got {detector.ema_slow}")

    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print(f"ADX thresholds: Ranging<{detector.adx_ranging}, Trending>={detector.adx_trending}, Strong>={detector.adx_strong}")
    print(f"EMA structure: {detector.ema_fast}/{detector.ema_medium}/{detector.ema_slow}")
    print("PASSED")
    return True


def verify_crypto_strategy():
    """Verify crypto strategy uses correct parameters."""
    print("\n" + "=" * 60)
    print("VERIFYING: signals/strategies/crypto_strategy.py")
    print("=" * 60)

    from signals.strategies.crypto_strategy import CryptoStrategy

    strategy = CryptoStrategy()

    errors = []

    if strategy.rsi_period != 5:
        errors.append(f"rsi_period should be 5, got {strategy.rsi_period}")
    if strategy.rsi_momentum != 50:
        errors.append(f"rsi_momentum should be 50, got {strategy.rsi_momentum}")

    # Verify params dict
    params = strategy.params
    if params.get('pullback_ema') != 21:
        errors.append(f"pullback_ema should be 21, got {params.get('pullback_ema')}")
    if params.get('trend_ema') != 55:
        errors.append(f"trend_ema should be 55, got {params.get('trend_ema')}")

    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print(f"RSI: Period={strategy.rsi_period}, Momentum={strategy.rsi_momentum}")
    print(f"Pullback EMA: {params.get('pullback_ema')}")
    print(f"Trend EMA: {params.get('trend_ema')}")
    print(f"Min R:R momentum: {params.get('min_rr_momentum')}")
    print(f"Min R:R range: {params.get('min_rr_range')}")
    print("PASSED")
    return True


def verify_momentum_strategy():
    """Verify momentum strategy exists and has correct parameters."""
    print("\n" + "=" * 60)
    print("VERIFYING: signals/strategies/momentum_strategy.py")
    print("=" * 60)

    try:
        from signals.strategies.momentum_strategy import MomentumStrategy

        strategy = MomentumStrategy()

        errors = []

        if strategy.rsi_period != 5:
            errors.append(f"rsi_period should be 5, got {strategy.rsi_period}")
        if strategy.rsi_momentum != 50:
            errors.append(f"rsi_momentum should be 50, got {strategy.rsi_momentum}")
        if strategy.ema_fast != 8:
            errors.append(f"ema_fast should be 8, got {strategy.ema_fast}")
        if strategy.volume_threshold != 2.0:
            errors.append(f"volume_threshold should be 2.0, got {strategy.volume_threshold}")

        if errors:
            print("ERRORS:")
            for e in errors:
                print(f"  - {e}")
            return False

        print(f"RSI: Period={strategy.rsi_period}, Momentum={strategy.rsi_momentum}")
        print(f"EMA: Fast={strategy.ema_fast}, Medium={strategy.ema_medium}, Slow={strategy.ema_slow}")
        print(f"Volume threshold: {strategy.volume_threshold}x average")
        print("PASSED")
        return True

    except ImportError as e:
        print(f"ERROR: Could not import MomentumStrategy: {e}")
        return False


def verify_trailing_stop():
    """Verify trailing stop manager works correctly."""
    print("\n" + "=" * 60)
    print("VERIFYING: core/trailing_stop.py")
    print("=" * 60)

    from core.trailing_stop import TrailingStopManager, TrailingStopState

    manager = TrailingStopManager()

    # Test long position
    manager.register_position(
        symbol="BTCUSD",
        direction="buy",
        entry_price=50000,
        initial_stop=45000
    )

    errors = []

    # Price goes up - stop should trail
    manager.update("BTCUSD", 55000)
    state = manager.get_state("BTCUSD")

    if state.peak_price != 55000:
        errors.append(f"peak_price should be 55000, got {state.peak_price}")
    if not state.trailing_active:
        errors.append("trailing_active should be True after price moves up")

    # 20% trailing stop from 55000 = 44000
    expected_stop = 55000 * 0.80
    if abs(state.current_stop - expected_stop) > 1:
        errors.append(f"current_stop should be ~{expected_stop}, got {state.current_stop}")

    # Test that stop doesn't decrease when price drops (but doesn't make new high)
    manager.update("BTCUSD", 52000)
    state = manager.get_state("BTCUSD")
    if state.current_stop != expected_stop:
        errors.append(f"Stop should stay at {expected_stop} when price drops, got {state.current_stop}")

    # Test that stop rises when price makes new high
    manager.update("BTCUSD", 60000)
    state = manager.get_state("BTCUSD")
    new_expected_stop = 60000 * 0.80  # 48000
    if abs(state.current_stop - new_expected_stop) > 1:
        errors.append(f"current_stop should be ~{new_expected_stop} after new high, got {state.current_stop}")

    manager.remove_position("BTCUSD")

    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("Trailing stop manager:")
    print(f"  - Position registered correctly")
    print(f"  - Stop set to 20% below peak ({expected_stop})")
    print(f"  - Stop does not decrease when price drops")
    print(f"  - Stop rises to {new_expected_stop} when price makes new high (60000)")
    print("PASSED")
    return True


def verify_execution_filter():
    """Verify execution timing filter works correctly."""
    print("\n" + "=" * 60)
    print("VERIFYING: core/execution_filter.py")
    print("=" * 60)

    from core.execution_filter import get_execution_timing, should_reduce_size

    timing = get_execution_timing()

    errors = []

    required_keys = ['is_preferred', 'is_avoid', 'size_multiplier', 'hour_utc', 'reason']
    for key in required_keys:
        if key not in timing:
            errors.append(f"Missing key in timing result: {key}")

    reduce, mult = should_reduce_size()
    if not isinstance(reduce, bool):
        errors.append(f"should_reduce_size() first return should be bool")
    if not isinstance(mult, (int, float)):
        errors.append(f"should_reduce_size() second return should be number")

    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print(f"Current timing:")
    print(f"  - Hour (UTC): {timing['hour_utc']}:00")
    print(f"  - Is preferred: {timing['is_preferred']}")
    print(f"  - Is avoid: {timing['is_avoid']}")
    print(f"  - Size multiplier: {timing['size_multiplier']}")
    print(f"  - Reason: {timing['reason']}")
    print("PASSED")
    return True


def verify_strategy_params():
    """Verify strategy_params.py has research-aligned values."""
    print("\n" + "=" * 60)
    print("VERIFYING: config/strategy_params.py")
    print("=" * 60)

    from config.strategy_params import INDICATORS, CRYPTO_PARAMS

    errors = []

    # Check INDICATORS
    if INDICATORS.get('ema_fast') != 8:
        errors.append(f"INDICATORS['ema_fast'] should be 8, got {INDICATORS.get('ema_fast')}")
    if INDICATORS.get('ema_medium') != 21:
        errors.append(f"INDICATORS['ema_medium'] should be 21, got {INDICATORS.get('ema_medium')}")
    if INDICATORS.get('ema_slow') != 55:
        errors.append(f"INDICATORS['ema_slow'] should be 55, got {INDICATORS.get('ema_slow')}")
    if INDICATORS.get('rsi_period') != 5:
        errors.append(f"INDICATORS['rsi_period'] should be 5, got {INDICATORS.get('rsi_period')}")
    if INDICATORS.get('adx_ranging') != 20:
        errors.append(f"INDICATORS['adx_ranging'] should be 20, got {INDICATORS.get('adx_ranging')}")
    if INDICATORS.get('adx_trending') != 30:
        errors.append(f"INDICATORS['adx_trending'] should be 30, got {INDICATORS.get('adx_trending')}")

    # Check CRYPTO_PARAMS
    if CRYPTO_PARAMS.get('pullback_ema') != 21:
        errors.append(f"CRYPTO_PARAMS['pullback_ema'] should be 21, got {CRYPTO_PARAMS.get('pullback_ema')}")
    if CRYPTO_PARAMS.get('min_rr') != 1.5:
        errors.append(f"CRYPTO_PARAMS['min_rr'] should be 1.5, got {CRYPTO_PARAMS.get('min_rr')}")

    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("INDICATORS:")
    print(f"  - EMA: {INDICATORS.get('ema_fast')}/{INDICATORS.get('ema_medium')}/{INDICATORS.get('ema_slow')}")
    print(f"  - RSI period: {INDICATORS.get('rsi_period')}")
    print(f"  - ADX: ranging<{INDICATORS.get('adx_ranging')}, trending>={INDICATORS.get('adx_trending')}")

    print("\nCRYPTO_PARAMS:")
    print(f"  - Pullback EMA: {CRYPTO_PARAMS.get('pullback_ema')}")
    print(f"  - Min R:R: {CRYPTO_PARAMS.get('min_rr')}")
    print("PASSED")
    return True


def main():
    """Run all verification checks."""
    print("\n" + "=" * 60)
    print("RESEARCH PARAMETER VERIFICATION")
    print("=" * 60)
    print("Verifying all research-based trading parameters...")

    results = []

    # Run all verifications
    try:
        results.append(("trading_constants", verify_trading_constants()))
    except Exception as e:
        print(f"ERROR in trading_constants: {e}")
        results.append(("trading_constants", False))

    try:
        results.append(("strategy_params", verify_strategy_params()))
    except Exception as e:
        print(f"ERROR in strategy_params: {e}")
        results.append(("strategy_params", False))

    try:
        results.append(("regime_detector", verify_regime_detector()))
    except Exception as e:
        print(f"ERROR in regime_detector: {e}")
        results.append(("regime_detector", False))

    try:
        results.append(("crypto_strategy", verify_crypto_strategy()))
    except Exception as e:
        print(f"ERROR in crypto_strategy: {e}")
        results.append(("crypto_strategy", False))

    try:
        results.append(("momentum_strategy", verify_momentum_strategy()))
    except Exception as e:
        print(f"ERROR in momentum_strategy: {e}")
        results.append(("momentum_strategy", False))

    try:
        results.append(("trailing_stop", verify_trailing_stop()))
    except Exception as e:
        print(f"ERROR in trailing_stop: {e}")
        results.append(("trailing_stop", False))

    try:
        results.append(("execution_filter", verify_execution_filter()))
    except Exception as e:
        print(f"ERROR in execution_filter: {e}")
        results.append(("execution_filter", False))

    # Summary
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    passed = 0
    failed = 0

    for name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"  {name}: {status}")
        if result:
            passed += 1
        else:
            failed += 1

    print(f"\nTotal: {passed} passed, {failed} failed")

    if failed == 0:
        print("\nALL VERIFICATIONS PASSED")
        print("Research-based parameters are correctly configured.")
        return 0
    else:
        print(f"\n{failed} VERIFICATION(S) FAILED")
        print("Please fix the errors above before deployment.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
