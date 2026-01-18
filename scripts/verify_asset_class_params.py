#!/usr/bin/env python3
"""
Asset Class Parameters Verification Script

Verifies that all asset-class-specific parameters are correctly configured.

Run this before deployment:
    python scripts/verify_asset_class_params.py
"""

import sys
from pathlib import Path
from datetime import datetime

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_parameter_loading():
    """Test that parameters load correctly for each asset class."""
    print("\n" + "=" * 60)
    print("TEST: Parameter Loading")
    print("=" * 60)

    from config.asset_class_params import (
        get_asset_class, get_rsi_params, get_trailing_stop_pct,
        get_atr_multiplier, get_position_size_multiplier
    )

    test_cases = [
        # (symbol, expected_class, expected_rsi_period, expected_trail_pct, expected_atr_mult)
        ('BTCUSD', 'crypto', 5, 0.20, 2.0),
        ('ETHUSD', 'crypto', 5, 0.20, 2.0),
        ('EURUSD', 'forex', 9, 0.05, 2.0),
        ('GBPUSD', 'forex', 9, 0.05, 2.0),
        ('GBPJPY', 'forex', 9, 0.05, 2.5),       # GBP/JPY has wider ATR
        ('XAUUSD', 'metals', 14, 0.08, 2.0),
        ('XAGUSD', 'metals', 14, 0.08, 3.0),     # Silver has wider ATR
        ('US500', 'indices_mean_reversion', 2, 0.035, 3.0),   # Mean reversion with wider stops
        ('US30', 'indices_mean_reversion', 2, 0.035, 3.0),    # Mean reversion with wider stops
        ('NAS100', 'indices_trend', 14, 0.035, 1.5),          # Trend following with tighter stops
    ]

    errors = []

    for symbol, expected_class, expected_rsi, expected_trail, expected_atr in test_cases:
        asset_class = get_asset_class(symbol)
        rsi_params = get_rsi_params(symbol)
        trailing = get_trailing_stop_pct(symbol)
        atr_mult = get_atr_multiplier(symbol)

        if asset_class != expected_class:
            errors.append(f"{symbol}: Expected class {expected_class}, got {asset_class}")
        if rsi_params['period'] != expected_rsi:
            errors.append(f"{symbol}: Expected RSI {expected_rsi}, got {rsi_params['period']}")
        if abs(trailing - expected_trail) > 0.001:
            errors.append(f"{symbol}: Expected trail {expected_trail}, got {trailing}")
        if abs(atr_mult - expected_atr) > 0.001:
            errors.append(f"{symbol}: Expected ATR {expected_atr}, got {atr_mult}")

        print(f"  {symbol}: class={asset_class}, RSI={rsi_params['period']}, "
              f"trail={trailing*100:.1f}%, ATR={atr_mult}x")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def test_position_size_multipliers():
    """Test position size adjustments for volatile pairs."""
    print("\n" + "=" * 60)
    print("TEST: Position Size Multipliers")
    print("=" * 60)

    from config.asset_class_params import get_position_size_multiplier

    test_cases = [
        ('EURUSD', 1.0),
        ('GBPJPY', 0.5),    # High volatility - 50%
        ('EURJPY', 0.8),    # Moderate volatility - 80%
        ('XAGUSD', 0.5),    # Silver - 50%
        ('NAS100', 0.75),   # Built into indices_trend config
        ('US500', 1.0),
        ('BTCUSD', 1.0),
    ]

    errors = []

    for symbol, expected in test_cases:
        mult = get_position_size_multiplier(symbol)
        if abs(mult - expected) > 0.001:
            errors.append(f"{symbol}: Expected {expected}, got {mult}")
        print(f"  {symbol}: {mult*100:.0f}%")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def test_session_filters():
    """Test session filter logic."""
    print("\n" + "=" * 60)
    print("TEST: Session Filters")
    print("=" * 60)

    from config.asset_class_params import is_in_trading_session

    test_cases = [
        # (symbol, datetime, expected_result, description)
        ('BTCUSD', datetime(2024, 1, 15, 10, 0), True, "Crypto 10:00 UTC"),
        ('BTCUSD', datetime(2024, 1, 15, 14, 0), False, "Crypto 14:00 UTC (outside session)"),
        ('EURUSD', datetime(2024, 1, 15, 12, 0), True, "Forex 12:00 UTC (London)"),
        ('EURUSD', datetime(2024, 1, 15, 22, 0), False, "Forex 22:00 UTC (blackout)"),
        ('XAUUSD', datetime(2024, 1, 15, 14, 0), True, "Metals 14:00 UTC (overlap)"),
        ('XAUUSD', datetime(2024, 1, 15, 22, 0), False, "Metals 22:00 UTC (blackout)"),
        ('US500', datetime(2024, 1, 15, 14, 45), True, "Indices 14:45 UTC (open)"),
        ('US500', datetime(2024, 1, 15, 17, 0), False, "Indices 17:00 UTC (lull)"),
        ('NAS100', datetime(2024, 1, 15, 20, 30), True, "Indices 20:30 UTC (power hour)"),
    ]

    errors = []

    for symbol, test_time, expected, desc in test_cases:
        result = is_in_trading_session(symbol, test_time)
        status = "PASS" if result == expected else "FAIL"
        print(f"  {status}: {desc} -> {result}")
        if result != expected:
            errors.append(f"{desc}: Expected {expected}, got {result}")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def test_strategy_selection():
    """Test correct strategy is selected per asset class."""
    print("\n" + "=" * 60)
    print("TEST: Strategy Selection")
    print("=" * 60)

    from config.asset_class_params import should_use_mean_reversion, get_rsi_params

    test_cases = [
        ('US500', True, 'mean_reversion'),
        ('US30', True, 'mean_reversion'),
        ('NAS100', False, 'momentum'),
        ('BTCUSD', False, 'momentum'),
        ('EURUSD', False, 'momentum_50'),
        ('XAUUSD', False, 'contextual'),
    ]

    errors = []

    for symbol, expected_mr, expected_strategy in test_cases:
        is_mr = should_use_mean_reversion(symbol)
        rsi_params = get_rsi_params(symbol)
        strategy = rsi_params['strategy']

        if is_mr != expected_mr:
            errors.append(f"{symbol}: Expected MR={expected_mr}, got {is_mr}")
        if strategy != expected_strategy:
            errors.append(f"{symbol}: Expected strategy={expected_strategy}, got {strategy}")

        print(f"  {symbol}: mean_reversion={is_mr}, strategy={strategy}")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def test_indices_differentiation():
    """Test that NAS100 uses different strategy than US500/US30."""
    print("\n" + "=" * 60)
    print("TEST: Indices Differentiation")
    print("=" * 60)

    from config.asset_class_params import get_params, get_atr_multiplier

    us500_params = get_params('US500')
    nas100_params = get_params('NAS100')
    us30_params = get_params('US30')

    errors = []

    # US500 and US30 should use mean reversion with RSI(2)
    if us500_params['rsi_strategy'] != 'mean_reversion':
        errors.append(f"US500 should use mean_reversion, got {us500_params['rsi_strategy']}")
    if us500_params['rsi_period'] != 2:
        errors.append(f"US500 RSI period should be 2, got {us500_params['rsi_period']}")
    if us30_params['rsi_strategy'] != 'mean_reversion':
        errors.append(f"US30 should use mean_reversion, got {us30_params['rsi_strategy']}")

    # NAS100 should use momentum/trend following with RSI(14)
    if nas100_params['rsi_strategy'] != 'momentum':
        errors.append(f"NAS100 should use momentum, got {nas100_params['rsi_strategy']}")
    if nas100_params['rsi_period'] != 14:
        errors.append(f"NAS100 RSI period should be 14, got {nas100_params['rsi_period']}")

    # NAS100 should have tighter stops (1.5x vs 3.0x for mean reversion)
    nas_atr = get_atr_multiplier('NAS100')
    us500_atr = get_atr_multiplier('US500')
    if nas_atr != 1.5:
        errors.append(f"NAS100 ATR should be 1.5, got {nas_atr}")
    if us500_atr != 3.0:
        errors.append(f"US500 ATR should be 3.0, got {us500_atr}")

    print(f"  US500: strategy={us500_params['rsi_strategy']}, RSI={us500_params['rsi_period']}, ATR={us500_atr}x")
    print(f"  US30: strategy={us30_params['rsi_strategy']}, RSI={us30_params['rsi_period']}")
    print(f"  NAS100: strategy={nas100_params['rsi_strategy']}, RSI={nas100_params['rsi_period']}, ATR={nas_atr}x")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def test_adx_ceiling():
    """Test ADX ceiling filter for metals."""
    print("\n" + "=" * 60)
    print("TEST: ADX Ceiling (Metals)")
    print("=" * 60)

    from config.asset_class_params import has_adx_ceiling, get_adx_params

    test_cases = [
        ('XAUUSD', True, 60),
        ('XAGUSD', True, 60),
        ('BTCUSD', False, None),
        ('EURUSD', False, None),
        ('US500', False, None),
    ]

    errors = []

    for symbol, expected_has_ceiling, expected_ceiling in test_cases:
        has_ceiling, ceiling = has_adx_ceiling(symbol)
        adx_params = get_adx_params(symbol)

        if has_ceiling != expected_has_ceiling:
            errors.append(f"{symbol}: Expected has_ceiling={expected_has_ceiling}, got {has_ceiling}")
        if ceiling != expected_ceiling:
            errors.append(f"{symbol}: Expected ceiling={expected_ceiling}, got {ceiling}")

        print(f"  {symbol}: has_ceiling={has_ceiling}, ceiling={ceiling}")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def test_trailing_stop_asset_class():
    """Test trailing stop uses asset-class-specific percentages."""
    print("\n" + "=" * 60)
    print("TEST: Trailing Stop Asset Class Integration")
    print("=" * 60)

    # Test the get_trailing_stop_pct function directly (doesn't require numpy)
    from config.asset_class_params import get_trailing_stop_pct

    test_cases = [
        ('BTCUSD', 0.20),   # Crypto: 20%
        ('EURUSD', 0.05),   # Forex: 5%
        ('XAUUSD', 0.08),   # Metals: 8%
        ('US500', 0.035),   # Indices: 3.5%
        ('NAS100', 0.035),  # Indices: 3.5%
    ]

    errors = []

    for symbol, expected_pct in test_cases:
        actual_pct = get_trailing_stop_pct(symbol)

        if abs(actual_pct - expected_pct) > 0.001:
            errors.append(f"{symbol}: Expected trailing {expected_pct*100}%, got {actual_pct*100}%")

        print(f"  {symbol}: trailing_pct={actual_pct*100:.1f}%")

    # Also verify the trailing_stop module can be syntax-checked
    import subprocess
    result = subprocess.run(
        ['python', '-m', 'py_compile', 'core/trailing_stop.py'],
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        errors.append(f"trailing_stop.py syntax error: {result.stderr}")
        print(f"  Syntax check: FAILED")
    else:
        print(f"  Syntax check: PASSED")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def test_stock_parameters():
    """Test that stock parameters load correctly for all 9 stocks."""
    print("\n" + "=" * 60)
    print("TEST: Stock Parameters")
    print("=" * 60)

    from config.asset_class_params import (
        get_asset_class, get_rsi_params, get_trailing_stop_pct,
        get_atr_multiplier, get_position_size_multiplier, get_stock_strategy
    )

    test_cases = [
        # (symbol, expected_class, expected_rsi, expected_trailing, expected_atr, expected_strategy)
        ('NVDA.x', 'stocks_high_vol_tech', 9, 0.12, 3.0, 'MOMENTUM'),
        ('PLTR.x', 'stocks_high_vol_tech', 9, 0.12, 3.0, 'MOMENTUM'),
        ('NFLX.x', 'stocks_high_vol_tech', 9, 0.12, 3.0, 'MOMENTUM'),
        ('META.x', 'stocks_high_vol_tech', 9, 0.12, 3.0, 'MOMENTUM'),
        ('AAPL.x', 'stocks_stable_tech', 14, 0.06, 2.25, 'MEAN_REVERSION'),
        ('MSFT.x', 'stocks_stable_tech', 14, 0.06, 2.25, 'MEAN_REVERSION'),
        ('ORCL.x', 'stocks_stable_tech', 14, 0.06, 2.25, 'MEAN_REVERSION'),
        ('BA.x', 'stocks_industrial', 14, 0.09, 2.75, 'TREND_FOLLOWING'),
        ('KO.x', 'stocks_defensive', 21, 0.04, 1.5, 'MEAN_REVERSION'),
    ]

    errors = []

    for symbol, exp_class, exp_rsi, exp_trail, exp_atr, exp_strategy in test_cases:
        asset_class = get_asset_class(symbol)
        rsi_params = get_rsi_params(symbol)
        trailing = get_trailing_stop_pct(symbol)
        atr = get_atr_multiplier(symbol)
        strategy = get_stock_strategy(symbol)

        if asset_class != exp_class:
            errors.append(f"{symbol}: class got {asset_class}, expected {exp_class}")
        if rsi_params['period'] != exp_rsi:
            errors.append(f"{symbol}: RSI got {rsi_params['period']}, expected {exp_rsi}")
        if abs(trailing - exp_trail) > 0.001:
            errors.append(f"{symbol}: trailing got {trailing}, expected {exp_trail}")
        if abs(atr - exp_atr) > 0.001:
            errors.append(f"{symbol}: ATR got {atr}, expected {exp_atr}")
        if strategy != exp_strategy:
            errors.append(f"{symbol}: strategy got {strategy}, expected {exp_strategy}")

        print(f"  {symbol}: class={asset_class}, RSI={rsi_params['period']}, "
              f"trail={trailing*100:.0f}%, ATR={atr}x, strategy={strategy}")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def test_stock_market_hours():
    """Test stock market hours detection."""
    print("\n" + "=" * 60)
    print("TEST: Stock Market Hours")
    print("=" * 60)

    from config.asset_class_params import (
        is_stock_symbol, is_stock_market_open, should_force_close_stock
    )

    errors = []

    # Test is_stock_symbol
    stock_tests = [
        ('NVDA.x', True),
        ('AAPL.x', True),
        ('BA.x', True),
        ('BTCUSD', False),
        ('EURUSD', False),
        ('US500', False),
    ]

    for symbol, expected in stock_tests:
        result = is_stock_symbol(symbol)
        if result != expected:
            errors.append(f"is_stock_symbol({symbol}): Expected {expected}, got {result}")
        print(f"  is_stock_symbol({symbol}): {result}")

    # Test market hours (Monday at different times)
    market_tests = [
        # (symbol, datetime, expected_open, description)
        ('NVDA.x', datetime(2024, 1, 15, 15, 0), True, "Stock 15:00 UTC Mon (market open)"),
        ('NVDA.x', datetime(2024, 1, 15, 13, 0), False, "Stock 13:00 UTC Mon (pre-market)"),
        ('NVDA.x', datetime(2024, 1, 15, 22, 0), False, "Stock 22:00 UTC Mon (after hours)"),
        ('NVDA.x', datetime(2024, 1, 13, 15, 0), False, "Stock 15:00 UTC Sat (weekend)"),
        ('BTCUSD', datetime(2024, 1, 15, 13, 0), True, "Non-stock always returns True"),
    ]

    for symbol, test_time, expected, desc in market_tests:
        result = is_stock_market_open(symbol, test_time)
        status = "PASS" if result == expected else "FAIL"
        print(f"  {status}: {desc} -> {result}")
        if result != expected:
            errors.append(f"{desc}: Expected {expected}, got {result}")

    # Test force close
    force_close_tests = [
        # (symbol, datetime, expected, description)
        ('NVDA.x', datetime(2024, 1, 15, 20, 30), False, "Stock 20:30 UTC (before force close)"),
        ('NVDA.x', datetime(2024, 1, 15, 20, 50), True, "Stock 20:50 UTC (after 20:45 force close)"),
        ('BTCUSD', datetime(2024, 1, 15, 20, 50), False, "Non-stock always returns False"),
    ]

    for symbol, test_time, expected, desc in force_close_tests:
        result = should_force_close_stock(symbol, test_time)
        status = "PASS" if result == expected else "FAIL"
        print(f"  {status}: {desc} -> {result}")
        if result != expected:
            errors.append(f"{desc}: Expected {expected}, got {result}")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def test_existing_params_unchanged():
    """CRITICAL: Verify existing asset class params were NOT modified."""
    print("\n" + "=" * 60)
    print("TEST: Existing Parameters Unchanged")
    print("=" * 60)

    from config.asset_class_params import (
        get_asset_class, get_rsi_params, get_trailing_stop_pct, get_atr_multiplier
    )

    # These are the EXACT values from before stock implementation
    expected = {
        'BTCUSD': ('crypto', 5, 0.20, 2.0),
        'EURUSD': ('forex', 9, 0.05, 2.0),
        'GBPJPY': ('forex', 9, 0.05, 2.5),  # Note: GBPJPY has special ATR
        'XAUUSD': ('metals', 14, 0.08, 2.0),
        'US500': ('indices_mean_reversion', 2, 0.035, 3.0),
        'NAS100': ('indices_trend', 14, 0.035, 1.5),
    }

    errors = []

    for symbol, (exp_class, exp_rsi, exp_trail, exp_atr) in expected.items():
        asset_class = get_asset_class(symbol)
        rsi_params = get_rsi_params(symbol)
        trailing = get_trailing_stop_pct(symbol)
        atr = get_atr_multiplier(symbol)

        passed = True
        if asset_class != exp_class:
            passed = False
            errors.append(f"{symbol}: class changed from {exp_class} to {asset_class}")
        if rsi_params['period'] != exp_rsi:
            passed = False
            errors.append(f"{symbol}: RSI changed from {exp_rsi} to {rsi_params['period']}")
        if abs(trailing - exp_trail) > 0.001:
            passed = False
            errors.append(f"{symbol}: trailing changed from {exp_trail} to {trailing}")
        if abs(atr - exp_atr) > 0.001:
            passed = False
            errors.append(f"{symbol}: ATR changed from {exp_atr} to {atr}")

        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {symbol} unchanged")

    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("\nPASSED")
    return True


def print_summary_table():
    """Print summary table of all asset class parameters."""
    print("\n" + "=" * 60)
    print("ASSET CLASS PARAMETER SUMMARY")
    print("=" * 60)

    from config.asset_class_params import (
        get_asset_class, get_rsi_params, get_trailing_stop_pct,
        get_atr_multiplier, get_position_size_multiplier, get_adx_params
    )

    # Include stocks in the summary
    symbols = [
        'BTCUSD', 'EURUSD', 'GBPJPY', 'XAUUSD', 'XAGUSD', 'US500', 'US30', 'NAS100',
        'NVDA.x', 'AAPL.x', 'BA.x', 'KO.x'
    ]

    print(f"\n{'Symbol':<10} {'Class':<22} {'RSI':<8} {'Trail':<8} {'ATR':<6} {'Size':<6} {'ADX':<10}")
    print("-" * 80)

    for symbol in symbols:
        asset_class = get_asset_class(symbol)
        rsi_params = get_rsi_params(symbol)
        trailing = get_trailing_stop_pct(symbol)
        atr_mult = get_atr_multiplier(symbol)
        size_mult = get_position_size_multiplier(symbol)
        adx_period, adx_ranging, adx_trending, adx_ceiling = get_adx_params(symbol)

        adx_str = f">{adx_trending}"
        if adx_ceiling:
            adx_str += f" <{adx_ceiling}"

        print(f"{symbol:<10} {asset_class:<22} {rsi_params['period']:<8} "
              f"{trailing*100:.1f}%{'':<4} {atr_mult}x{'':<3} {size_mult*100:.0f}%{'':<3} {adx_str:<10}")


def main():
    """Run all verification tests."""
    print("\n" + "=" * 60)
    print("ASSET CLASS PARAMETER VERIFICATION")
    print("=" * 60)
    print("Verifying all asset-class-specific parameters...")

    results = []

    try:
        results.append(("parameter_loading", test_parameter_loading()))
    except Exception as e:
        print(f"ERROR in parameter_loading: {e}")
        results.append(("parameter_loading", False))

    try:
        results.append(("position_size_multipliers", test_position_size_multipliers()))
    except Exception as e:
        print(f"ERROR in position_size_multipliers: {e}")
        results.append(("position_size_multipliers", False))

    try:
        results.append(("session_filters", test_session_filters()))
    except Exception as e:
        print(f"ERROR in session_filters: {e}")
        results.append(("session_filters", False))

    try:
        results.append(("strategy_selection", test_strategy_selection()))
    except Exception as e:
        print(f"ERROR in strategy_selection: {e}")
        results.append(("strategy_selection", False))

    try:
        results.append(("indices_differentiation", test_indices_differentiation()))
    except Exception as e:
        print(f"ERROR in indices_differentiation: {e}")
        results.append(("indices_differentiation", False))

    try:
        results.append(("adx_ceiling", test_adx_ceiling()))
    except Exception as e:
        print(f"ERROR in adx_ceiling: {e}")
        results.append(("adx_ceiling", False))

    try:
        results.append(("trailing_stop_asset_class", test_trailing_stop_asset_class()))
    except Exception as e:
        print(f"ERROR in trailing_stop_asset_class: {e}")
        results.append(("trailing_stop_asset_class", False))

    # Stock-specific tests
    try:
        results.append(("stock_parameters", test_stock_parameters()))
    except Exception as e:
        print(f"ERROR in stock_parameters: {e}")
        results.append(("stock_parameters", False))

    try:
        results.append(("stock_market_hours", test_stock_market_hours()))
    except Exception as e:
        print(f"ERROR in stock_market_hours: {e}")
        results.append(("stock_market_hours", False))

    try:
        results.append(("existing_params_unchanged", test_existing_params_unchanged()))
    except Exception as e:
        print(f"ERROR in existing_params_unchanged: {e}")
        results.append(("existing_params_unchanged", False))

    # Print summary table
    try:
        print_summary_table()
    except Exception as e:
        print(f"ERROR printing summary: {e}")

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
        print("Asset-class-specific parameters are correctly configured.")
        return 0
    else:
        print(f"\n{failed} VERIFICATION(S) FAILED")
        print("Please fix the errors above before deployment.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
