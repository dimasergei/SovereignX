#!/usr/bin/env python3
"""
Export Multi-Timeframe IC Markets MT5 OHLCV Data for Training
=============================================================

Exports raw OHLCV data from IC Markets MetaTrader 5 across ALL timeframes for ALL symbols.
Uses chunked download logic to maximize history retrieved.

Usage:
    python scripts/export_ic_markets.py              # Full export
    python scripts/export_ic_markets.py --test       # Test EURUSD M1/M5/M15 only

Outputs:
    mt5_ohlcv_mtf.pkl - Dict with structure:
        {
            'EURUSD': {'M1': df, 'M5': df, 'M15': df, 'H1': df, 'H4': df, 'D1': df, 'W1': df},
            'GBPUSD': {...},
            ...
        }

Note: Output uses our STANDARD symbol names (not IC Markets names).
"""

import sys
import pickle
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration - IC Markets
MT5_PATH = r'C:\Program Files\MetaTrader 5 IC Markets Global\terminal64.exe'
SUFFIX = ''  # IC Markets has no suffix

# Symbol mapping: Our standard name -> IC Markets name
SYMBOLS = {
    # Forex (28) - no changes needed
    'AUDCAD': 'AUDCAD', 'AUDCHF': 'AUDCHF', 'AUDJPY': 'AUDJPY', 'AUDNZD': 'AUDNZD', 'AUDUSD': 'AUDUSD',
    'CADCHF': 'CADCHF', 'CADJPY': 'CADJPY', 'CHFJPY': 'CHFJPY',
    'EURAUD': 'EURAUD', 'EURCAD': 'EURCAD', 'EURCHF': 'EURCHF', 'EURGBP': 'EURGBP', 'EURJPY': 'EURJPY', 'EURNZD': 'EURNZD', 'EURUSD': 'EURUSD',
    'GBPAUD': 'GBPAUD', 'GBPCAD': 'GBPCAD', 'GBPCHF': 'GBPCHF', 'GBPJPY': 'GBPJPY', 'GBPNZD': 'GBPNZD', 'GBPUSD': 'GBPUSD',
    'NZDCAD': 'NZDCAD', 'NZDCHF': 'NZDCHF', 'NZDJPY': 'NZDJPY', 'NZDUSD': 'NZDUSD',
    'USDCAD': 'USDCAD', 'USDCHF': 'USDCHF', 'USDJPY': 'USDJPY',
    # Metals (2)
    'XAUUSD': 'XAUUSD', 'XAGUSD': 'XAGUSD',
    # Indices (7) - mapped to IC Markets names
    'AUS200': 'AUS200', 'GER40': 'DE40', 'JAP225': 'JP225', 'NAS100': 'USTEC', 'SPX500': 'US500', 'UK100': 'UK100', 'US30': 'US30',
    # Crypto (6)
    'BTCUSD': 'BTCUSD', 'ETHUSD': 'ETHUSD', 'BNBUSD': 'BNBUSD', 'SOLUSD': 'SOLUSD', 'LTCUSD': 'LTCUSD', 'BCHUSD': 'BCHUSD',
    # Oil (2) - mapped to IC Markets names
    'BRENT': 'XBRUSD', 'WTI': 'XTIUSD',
}

# Days of history per timeframe
HISTORY_DAYS = {
    'M1': 90,        # 90 days = ~130K bars per symbol
    'M5': 365 * 2,   # 2 years = ~210K bars per symbol
    'M15': 365 * 3,  # 3 years = ~105K bars per symbol
    'H1': 365 * 3,   # 3 years = ~26K bars per symbol
    'H4': 365 * 5,   # 5 years = ~11K bars per symbol
    'D1': 365 * 10,  # 10 years = ~2.5K bars per symbol
    'W1': 365 * 10,  # 10 years = ~520 bars per symbol
}

# Chunk sizes for retry (in days)
CHUNK_SIZES = [365, 180, 90, 30, 7]


def request_data_chunked(
    mt5,
    ic_symbol: str,
    tf_enum,
    tf_name: str,
    total_days: int
) -> Tuple[Optional[pd.DataFrame], int]:
    """
    Request data in chunks if needed. Stacks multiple chunks to get full history.

    Returns:
        (dataframe, total_bars)
    """
    end_date = datetime.now()
    target_start = end_date - timedelta(days=total_days)

    # Try full request first
    rates = mt5.copy_rates_range(ic_symbol, tf_enum, target_start, end_date)

    if rates is not None and len(rates) > 100:
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df, len(df)

    # Full request failed - find a working chunk size first
    logger.info(f"    Full request failed for {ic_symbol} {tf_name}, finding working chunk size...")

    working_chunk = None
    for chunk_days in CHUNK_SIZES:
        test_end = end_date
        test_start = test_end - timedelta(days=chunk_days)
        rates = mt5.copy_rates_range(ic_symbol, tf_enum, test_start, test_end)
        if rates is not None and len(rates) > 100:
            working_chunk = chunk_days
            logger.info(f"    Found working chunk size: {chunk_days}d")
            break

    if working_chunk is None:
        logger.warning(f"    No working chunk size found for {ic_symbol} {tf_name}")
        return None, 0

    # Calculate number of chunks needed
    num_chunks = (total_days + working_chunk - 1) // working_chunk
    logger.info(f"    Fetching {num_chunks} chunks to cover {total_days} days...")

    # Now get ALL chunks covering the full date range
    all_dfs = []
    current_end = end_date
    chunk_num = 0

    while current_end > target_start:
        chunk_num += 1
        current_start = current_end - timedelta(days=working_chunk)
        if current_start < target_start:
            current_start = target_start

        rates = mt5.copy_rates_range(ic_symbol, tf_enum, current_start, current_end)

        if rates is not None and len(rates) > 0:
            all_dfs.append(pd.DataFrame(rates))
            logger.info(f"    Chunk {chunk_num}/{num_chunks}: {len(rates):,} bars")

        current_end = current_start  # Move window back

    # Concatenate all chunks
    if all_dfs:
        df = pd.concat(all_dfs, ignore_index=True)
        # Remove duplicates and sort (handle overlap between chunks)
        df = df.drop_duplicates(subset=['time']).sort_values('time').reset_index(drop=True)
        # Convert time AFTER dedup
        df['time'] = pd.to_datetime(df['time'], unit='s')
        logger.info(f"    Total after dedup: {len(df):,} bars")
        return df, len(df)

    return None, 0


def export_mtf_data(test_mode: bool = False):
    """Export multi-timeframe data for all symbols."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 package not installed. Run: pip install MetaTrader5")
        logger.error("Note: MT5 only works on Windows")
        return None

    # Timeframe mapping
    TIMEFRAMES = {
        'M1': mt5.TIMEFRAME_M1,
        'M5': mt5.TIMEFRAME_M5,
        'M15': mt5.TIMEFRAME_M15,
        'H1': mt5.TIMEFRAME_H1,
        'H4': mt5.TIMEFRAME_H4,
        'D1': mt5.TIMEFRAME_D1,
        'W1': mt5.TIMEFRAME_W1,
    }

    # Test mode: only EURUSD with M1/M5/M15
    if test_mode:
        symbols_to_export = {'EURUSD': 'EURUSD'}
        timeframes_to_export = {k: v for k, v in TIMEFRAMES.items() if k in ['M1', 'M5', 'M15']}
        logger.info("=" * 60)
        logger.info("TEST MODE - EURUSD M1/M5/M15 ONLY")
        logger.info("=" * 60)
    else:
        symbols_to_export = SYMBOLS
        timeframes_to_export = TIMEFRAMES
        logger.info("=" * 60)
        logger.info("IC MARKETS - FULL MTF DATA EXPORT")
        logger.info("=" * 60)
        logger.info(f"Symbols: {len(symbols_to_export)}")
        logger.info(f"Timeframes: {len(timeframes_to_export)}")
        logger.info("=" * 60)

    if not mt5.initialize(path=MT5_PATH):
        logger.error(f'Failed to initialize MT5 at {MT5_PATH}: {mt5.last_error()}')
        return None

    logger.info(f'Connected to MT5: {mt5.terminal_info().name}')
    logger.info(f'Data path: {mt5.terminal_info().data_path}')
    logger.info('')

    data = {}
    total_bars = 0
    symbols_with_data = 0
    failed_symbols = []

    for std_symbol, ic_symbol in symbols_to_export.items():
        full_symbol = f'{ic_symbol}{SUFFIX}'

        # Check symbol exists and enable in Market Watch
        if not mt5.symbol_info(full_symbol):
            logger.warning(f'{std_symbol} ({full_symbol}): Symbol not found')
            failed_symbols.append(std_symbol)
            continue

        if not mt5.symbol_select(full_symbol, True):
            logger.warning(f'{std_symbol} ({full_symbol}): Cannot select symbol')
            failed_symbols.append(std_symbol)
            continue

        data[std_symbol] = {}
        symbol_bars = 0

        for tf_name, tf_enum in timeframes_to_export.items():
            days = HISTORY_DAYS[tf_name]

            df, bars = request_data_chunked(mt5, full_symbol, tf_enum, tf_name, days)

            if df is not None and bars > 0:
                data[std_symbol][tf_name] = df
                total_bars += bars
                symbol_bars += bars
                logger.info(f'{std_symbol} ({full_symbol}) {tf_name}: {bars:,} bars')
            else:
                logger.warning(f'{std_symbol} ({full_symbol}) {tf_name}: No data')

        if symbol_bars > 0:
            symbols_with_data += 1
            logger.info(f'{std_symbol}: {symbol_bars:,} total bars')
        logger.info('')

    mt5.shutdown()

    # Test mode: just report results
    if test_mode:
        logger.info("=" * 60)
        logger.info("TEST COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Total bars: {total_bars:,}")

        if total_bars > 1000:
            logger.info("")
            logger.info("TEST PASSED - Ready for full export")
            logger.info("Run without --test flag for full export")
            return True
        else:
            logger.error("TEST FAILED - Insufficient data")
            return False

    # Full export: save pickle
    output_path = 'mt5_ohlcv_mtf.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(data, f)

    file_size = Path(output_path).stat().st_size / (1024 * 1024)

    logger.info('')
    logger.info('=' * 60)
    logger.info('EXPORT COMPLETE')
    logger.info('=' * 60)
    logger.info(f'Total bars: {total_bars:,}')
    logger.info(f'Symbols with data: {symbols_with_data}/{len(symbols_to_export)}')
    logger.info(f'Output: {output_path}')
    logger.info(f'Size: {file_size:.1f} MB')

    if failed_symbols:
        logger.info('')
        logger.info(f'Failed symbols ({len(failed_symbols)}):')
        for sym in failed_symbols:
            logger.info(f'  {sym}')

    logger.info('')
    logger.info('NEXT STEPS:')
    logger.info('1. Copy mt5_ohlcv_mtf.pkl to your training environment (RunPod)')
    logger.info('2. Run: python scripts/verify_training_ready.py')
    logger.info('3. Run: torchrun --nproc_per_node=2 train_gpu.py --raw-data mt5_ohlcv_mtf.pkl')

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Export IC Markets MT5 historical data'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Test with EURUSD M1/M5/M15 only'
    )

    args = parser.parse_args()

    result = export_mtf_data(test_mode=args.test)

    if args.test:
        sys.exit(0 if result else 1)


if __name__ == '__main__':
    main()
