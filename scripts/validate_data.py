#!/usr/bin/env python3
"""
Pre-Training Data Validation
=============================

Run BEFORE training to ensure data quality.
MUST PASS before proceeding to training.

Usage:
    python scripts/validate_data.py
    python scripts/validate_data.py --data data/dukascopy/ohlcv/ohlcv_all.pkl
"""

import pickle
import argparse
import pandas as pd
import numpy as np
from pathlib import Path


# Minimum bars expected per timeframe (10 years of data)
MIN_BARS = {
    'M1': 1000000,   # ~2.6M bars for 10 years (trading hours only)
    'M5': 200000,    # ~520K bars for 10 years
    'M15': 100000,   # ~173K bars for 10 years
    'H1': 50000,     # ~26K bars for 10 years
    'H4': 15000,     # ~6.5K bars for 10 years
    'D1': 2000,      # ~2.6K bars for 10 years
}


def validate_ohlcv(pkl_path: str) -> bool:
    """
    Validate OHLCV data quality before training.

    Checks:
    1. Suspicious gaps in time series
    2. Price outliers (>20% single bar moves)
    3. Zero/negative prices
    4. High < Low violations
    5. Minimum bar counts

    Returns:
        True if all validation passes, False otherwise
    """
    print("=" * 60)
    print("PRE-TRAINING DATA VALIDATION")
    print("=" * 60)
    print(f"Loading: {pkl_path}")
    print()

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    issues = []
    total_bars = 0

    # Expected time gaps per timeframe
    expected_gaps = {
        'M1': pd.Timedelta(minutes=1),
        'M5': pd.Timedelta(minutes=5),
        'M15': pd.Timedelta(minutes=15),
        'H1': pd.Timedelta(hours=1),
        'H4': pd.Timedelta(hours=4),
        'D1': pd.Timedelta(days=1),
    }

    for symbol in sorted(data.keys()):
        timeframes = data[symbol]
        symbol_bars = 0

        for tf in sorted(timeframes.keys()):
            df = timeframes[tf]

            if df is None or len(df) == 0:
                issues.append(f"{symbol} {tf}: Empty or None")
                continue

            # Ensure time column is datetime
            if 'time' in df.columns:
                df['time'] = pd.to_datetime(df['time'])
            else:
                issues.append(f"{symbol} {tf}: Missing 'time' column")
                continue

            # 1. Check for suspicious gaps
            if tf in expected_gaps:
                gaps = df['time'].diff()
                expected_gap = expected_gaps[tf]
                # Allow up to 50x expected gap (weekends, holidays)
                large_gaps = gaps[gaps > expected_gap * 50]
                if len(large_gaps) > 10:
                    issues.append(f"{symbol} {tf}: {len(large_gaps)} suspicious gaps (>50x expected)")

            # 2. Check for price outliers (>20% single bar move)
            if 'close' in df.columns:
                returns = df['close'].pct_change().abs()
                outliers = returns[returns > 0.20]
                if len(outliers) > 0:
                    issues.append(f"{symbol} {tf}: {len(outliers)} price outliers >20%")

            # 3. Check for zero/negative prices
            price_cols = ['close', 'high', 'low', 'open']
            for col in price_cols:
                if col in df.columns:
                    bad_prices = df[df[col] <= 0]
                    if len(bad_prices) > 0:
                        issues.append(f"{symbol} {tf}: {len(bad_prices)} zero/negative {col} prices")

            # 4. Check for high < low violation
            if 'high' in df.columns and 'low' in df.columns:
                invalid_hl = df[df['high'] < df['low']]
                if len(invalid_hl) > 0:
                    issues.append(f"{symbol} {tf}: {len(invalid_hl)} high < low violations")

            # 5. Check minimum bars
            min_expected = MIN_BARS.get(tf, 1000)
            if len(df) < min_expected:
                issues.append(f"{symbol} {tf}: only {len(df):,} bars (expected {min_expected:,}+)")

            # 6. Check for NaN values in critical columns
            for col in ['open', 'high', 'low', 'close']:
                if col in df.columns:
                    nan_count = df[col].isna().sum()
                    if nan_count > 0:
                        issues.append(f"{symbol} {tf}: {nan_count} NaN values in {col}")

            print(f"  {symbol} {tf}: {len(df):,} bars")
            symbol_bars += len(df)

        total_bars += symbol_bars
        print(f"  {symbol} TOTAL: {symbol_bars:,} bars")
        print()

    print("=" * 60)
    print(f"TOTAL BARS: {total_bars:,}")
    print("=" * 60)

    if issues:
        print()
        print("⚠️  ISSUES FOUND:")
        for issue in issues:
            print(f"  - {issue}")
        print()
        print("❌ VALIDATION FAILED - Fix issues before training")
        return False
    else:
        print()
        print("✅ ALL VALIDATION PASSED - Ready for training")
        return True


def main():
    parser = argparse.ArgumentParser(description='Validate OHLCV data before training')
    parser.add_argument(
        '--data',
        type=str,
        default='data/dukascopy/ohlcv/ohlcv_all.pkl',
        help='Path to OHLCV pickle file'
    )
    args = parser.parse_args()

    if not Path(args.data).exists():
        print(f"ERROR: File not found: {args.data}")
        print("Run scripts/resample_ticks.py first to generate OHLCV data")
        return 1

    success = validate_ohlcv(args.data)
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
