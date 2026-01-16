#!/usr/bin/env python3
"""
Resample Dukascopy Tick Data to OHLCV
=====================================

Converts tick-level CSV data from Dukascopy to OHLCV bars at multiple timeframes.

Input:  data/dukascopy/*_ticks.csv (time, ask, bid, ask_vol, bid_vol)
Output: data/dukascopy/ohlcv/ohlcv_all.pkl + individual CSVs

Usage:
    python scripts/resample_ticks.py
"""

import pandas as pd
from pathlib import Path
import pickle

TIMEFRAMES = {
    'M1': '1min',
    'M5': '5min',
    'M15': '15min',
    'H1': '1h',
    'H4': '4h',
    'D1': '1D'
}


def resample_ticks():
    tick_dir = Path("data/dukascopy")
    ohlcv_dir = Path("data/dukascopy/ohlcv")
    ohlcv_dir.mkdir(parents=True, exist_ok=True)

    all_data = {}
    total_bars = 0

    tick_files = list(tick_dir.glob("*_ticks.csv"))
    if not tick_files:
        print("ERROR: No tick files found in data/dukascopy/")
        print("Expected files like: EURUSD_ticks.csv, USDJPY_ticks.csv, etc.")
        return

    print(f"Found {len(tick_files)} tick files")
    print("=" * 60)

    for tick_file in sorted(tick_files):
        symbol = tick_file.stem.replace('_ticks', '')
        print(f"\nResampling {symbol}...")

        # Read tick data
        df = pd.read_csv(tick_file, parse_dates=['time'])
        df.set_index('time', inplace=True)

        # Calculate mid price and total volume
        df['price'] = (df['ask'] + df['bid']) / 2
        df['volume'] = df['ask_vol'] + df['bid_vol']

        print(f"  Raw ticks: {len(df):,}")

        all_data[symbol] = {}
        symbol_bars = 0

        for tf_name, tf_rule in TIMEFRAMES.items():
            # Resample to OHLCV
            ohlcv = df['price'].resample(tf_rule).ohlc()
            ohlcv['volume'] = df['volume'].resample(tf_rule).sum()
            ohlcv.dropna(inplace=True)
            ohlcv.reset_index(inplace=True)
            ohlcv.columns = ['time', 'open', 'high', 'low', 'close', 'volume']

            # Save individual CSV
            outfile = ohlcv_dir / f"{symbol}_{tf_name}.csv"
            ohlcv.to_csv(outfile, index=False)
            print(f"  {tf_name}: {len(ohlcv):,} bars")

            # Store for pickle
            all_data[symbol][tf_name] = ohlcv
            symbol_bars += len(ohlcv)

        total_bars += symbol_bars
        print(f"  Total: {symbol_bars:,} bars")

    # Save combined pickle for training
    pkl_file = ohlcv_dir / "ohlcv_all.pkl"
    with open(pkl_file, 'wb') as f:
        pickle.dump(all_data, f)

    file_size = pkl_file.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 60)
    print("RESAMPLE COMPLETE")
    print("=" * 60)
    print(f"Symbols: {len(all_data)}")
    print(f"Timeframes: {len(TIMEFRAMES)}")
    print(f"Total bars: {total_bars:,}")
    print(f"Output: {pkl_file}")
    print(f"Size: {file_size:.1f} MB")
    print("\nNEXT STEPS:")
    print("1. Transfer ohlcv_all.pkl to RunPod")
    print("2. Run: torchrun --nproc_per_node=4 train_gpu.py --raw-data data/dukascopy/ohlcv/ohlcv_all.pkl")


if __name__ == "__main__":
    resample_ticks()
