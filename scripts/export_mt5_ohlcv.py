#!/usr/bin/env python3
"""
Export Raw MT5 OHLCV Data for Training
======================================

Exports raw OHLCV data from MetaTrader 5 to a pickle file.
train_gpu.py will handle feature engineering using EnhancedFeatureEngineer.

Usage:
    python scripts/export_mt5_ohlcv.py

Outputs:
    mt5_ohlcv_raw.pkl - Dict with structure:
        {
            'EURUSD': pd.DataFrame with OHLCV columns,
            'GBPUSD': pd.DataFrame,
            ...
            'metadata': {...}
        }
"""

import sys
import pickle
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('ExportMT5')

# Configuration
SYMBOLS = [
    # Major Forex (28)
    'AUDCAD', 'AUDCHF', 'AUDJPY', 'AUDNZD', 'AUDUSD',
    'CADCHF', 'CADJPY', 'CHFJPY',
    'EURAUD', 'EURCAD', 'EURCHF', 'EURGBP', 'EURJPY', 'EURNZD', 'EURUSD',
    'GBPAUD', 'GBPCAD', 'GBPCHF', 'GBPJPY', 'GBPNZD', 'GBPUSD',
    'NZDCAD', 'NZDCHF', 'NZDJPY', 'NZDUSD',
    'USDCAD', 'USDCHF', 'USDJPY',

    # Metals (2)
    'XAUUSD', 'XAGUSD',

    # Indices (7)
    'AUS200', 'GER40', 'JAP225', 'NAS100', 'SPX500', 'UK100', 'US30',

    # Crypto (6)
    'BTCUSD', 'ETHUSD', 'BNBUSD', 'SOLUSD', 'LTCUSD', 'BCHUSD',

    # Oil (2)
    'BRENT', 'WTI',
]
# Total: 45 symbols
SYMBOL_SUFFIX = '.x'  # Suffix for GFT MT5 broker (EURUSD.x, GBPUSD.x, etc.)
MT5_PATH = r'C:\MT5_GFT\terminal64.exe'  # GFT MT5 terminal path
TIMEFRAME = 'H1'
YEARS_OF_DATA = 2
BARS_PER_YEAR = 24 * 365  # H1 bars per year (8760)
BARS_NEEDED = BARS_PER_YEAR * YEARS_OF_DATA + 500  # Extra buffer

OUTPUT_FILE = PROJECT_ROOT / 'mt5_ohlcv_raw.pkl'


def fetch_mt5_data(symbols: List[str], bars: int, suffix: str = '.') -> Optional[Dict[str, pd.DataFrame]]:
    """
    Fetch raw OHLCV data from MetaTrader 5.

    Args:
        symbols: List of symbol base names (e.g., ['EURUSD', 'GBPUSD'])
        bars: Number of bars to fetch per symbol
        suffix: Broker-specific suffix (e.g., '.', '.x', '')

    Returns:
        Dict mapping symbol -> DataFrame with OHLCV data
    """
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 package not installed. Run: pip install MetaTrader5")
        logger.error("Note: MT5 only works on Windows")
        return None

    if not mt5.initialize(path=MT5_PATH):
        logger.error(f"Failed to initialize MT5 at {MT5_PATH}: {mt5.last_error()}")
        return None

    terminal_info = mt5.terminal_info()
    logger.info(f"Connected to MT5: {terminal_info.name}")
    logger.info(f"Data path: {terminal_info.data_path}")

    # Timeframe mapping
    tf_map = {
        'M1': mt5.TIMEFRAME_M1,
        'M5': mt5.TIMEFRAME_M5,
        'M15': mt5.TIMEFRAME_M15,
        'M30': mt5.TIMEFRAME_M30,
        'H1': mt5.TIMEFRAME_H1,
        'H4': mt5.TIMEFRAME_H4,
        'D1': mt5.TIMEFRAME_D1,
    }
    tf = tf_map.get(TIMEFRAME, mt5.TIMEFRAME_H1)

    data = {}

    for symbol in symbols:
        mt5_symbol = f"{symbol}{suffix}"

        logger.info(f"Fetching {mt5_symbol}...")

        # Select symbol
        if not mt5.symbol_select(mt5_symbol, True):
            # Try without suffix
            if suffix and mt5.symbol_select(symbol, True):
                mt5_symbol = symbol
                logger.info(f"  Using {symbol} (no suffix)")
            else:
                logger.warning(f"  {mt5_symbol}: Symbol not available, skipping")
                continue

        # Fetch OHLCV data
        rates = mt5.copy_rates_from_pos(mt5_symbol, tf, 0, bars)

        if rates is None or len(rates) == 0:
            logger.warning(f"  {mt5_symbol}: No data returned, skipping")
            continue

        # Convert to DataFrame
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')

        # Standardize column names
        df = df.rename(columns={'tick_volume': 'volume'})

        # Keep required OHLCV columns + spread if available
        cols_to_keep = ['time', 'open', 'high', 'low', 'close', 'volume']
        if 'spread' in df.columns:
            cols_to_keep.append('spread')

        df = df[[c for c in cols_to_keep if c in df.columns]]

        # Store with base symbol name (no suffix)
        data[symbol] = df

        # Log stats
        time_range = f"{df['time'].min()} to {df['time'].max()}"
        price_range = f"${df['close'].min():.5f} - ${df['close'].max():.5f}"
        logger.info(f"  {symbol}: {len(df)} bars")
        logger.info(f"    Time: {time_range}")
        logger.info(f"    Price: {price_range}")

    mt5.shutdown()

    if not data:
        logger.error("No data fetched from MT5")
        return None

    return data


def main():
    """Main export function."""

    logger.info("=" * 60)
    logger.info("MT5 RAW OHLCV DATA EXPORT")
    logger.info("=" * 60)
    logger.info(f"Symbols: {SYMBOLS}")
    logger.info(f"Suffix: '{SYMBOL_SUFFIX}'")
    logger.info(f"Timeframe: {TIMEFRAME}")
    logger.info(f"Years: {YEARS_OF_DATA}")
    logger.info(f"Bars requested: {BARS_NEEDED}")
    logger.info("=" * 60)

    # Fetch data from MT5
    logger.info("\n[1/2] Fetching data from MT5...")

    raw_data = fetch_mt5_data(SYMBOLS, BARS_NEEDED, SYMBOL_SUFFIX)

    if raw_data is None:
        logger.error("Failed to fetch data from MT5. Exiting.")
        return 1

    logger.info(f"\nSuccessfully fetched data for {len(raw_data)} symbols")

    # Add metadata
    total_bars = sum(len(df) for df in raw_data.values())

    metadata = {
        'created_at': datetime.now().isoformat(),
        'symbols': list(raw_data.keys()),
        'timeframe': TIMEFRAME,
        'years_of_data': YEARS_OF_DATA,
        'total_bars': total_bars,
        'format': 'raw_ohlcv',
        'note': 'Use train_gpu.py to generate features from this data',
    }

    export_data = raw_data.copy()
    export_data['metadata'] = metadata

    # Save to pickle
    logger.info(f"\n[2/2] Saving to {OUTPUT_FILE}...")

    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump(export_data, f)

    file_size = OUTPUT_FILE.stat().st_size / (1024 * 1024)
    logger.info(f"Saved: {OUTPUT_FILE}")
    logger.info(f"Size: {file_size:.2f} MB")

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("EXPORT COMPLETE")
    logger.info("=" * 60)

    logger.info(f"\nData summary:")
    for symbol, df in raw_data.items():
        if symbol == 'metadata':
            continue
        logger.info(f"  {symbol}: {len(df)} bars, {df['time'].min().date()} to {df['time'].max().date()}")

    logger.info(f"\nTotal: {total_bars} bars across {len(raw_data)} symbols")

    logger.info("\n" + "=" * 60)
    logger.info("NEXT STEPS:")
    logger.info("=" * 60)
    logger.info("1. Copy mt5_ohlcv_raw.pkl to your training environment (RunPod)")
    logger.info("2. Run: python train_gpu.py --raw-data mt5_ohlcv_raw.pkl")
    logger.info("   This will generate features and train models")

    return 0


if __name__ == '__main__':
    sys.exit(main())
