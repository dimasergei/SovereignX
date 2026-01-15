#!/usr/bin/env python3
"""
Force Download MT5 Historical Data
===================================

Python script to force-download historical data from MT5 for all symbols and timeframes.
Uses chunked requests if large requests fail.

Usage:
    python scripts/force_download_history.py              # Full download
    python scripts/force_download_history.py --test       # Test with EURUSD M1 only
    python scripts/force_download_history.py --symbol GBPUSD  # Single symbol

Requirements:
    - Windows with MetaTrader 5 installed
    - pip install MetaTrader5
"""

import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
MT5_PATH = r'C:\MT5_GFT\terminal64.exe'
SUFFIX = '.x'

# All 45 symbols
SYMBOLS = [
    # 28 Forex pairs
    'AUDCAD', 'AUDCHF', 'AUDJPY', 'AUDNZD', 'AUDUSD',
    'CADCHF', 'CADJPY', 'CHFJPY',
    'EURAUD', 'EURCAD', 'EURCHF', 'EURGBP', 'EURJPY', 'EURNZD', 'EURUSD',
    'GBPAUD', 'GBPCAD', 'GBPCHF', 'GBPJPY', 'GBPNZD', 'GBPUSD',
    'NZDCAD', 'NZDCHF', 'NZDJPY', 'NZDUSD',
    'USDCAD', 'USDCHF', 'USDJPY',
    # 2 Metals
    'XAUUSD', 'XAGUSD',
    # 7 Indices
    'AUS200', 'GER40', 'JAP225', 'NAS100', 'SPX500', 'UK100', 'US30',
    # 6 Crypto
    'BTCUSD', 'ETHUSD', 'BNBUSD', 'SOLUSD', 'LTCUSD', 'BCHUSD',
    # 2 Oil
    'BRENT', 'WTI',
]

# Days of history per timeframe
HISTORY_DAYS = {
    'M1': 90,        # 90 days
    'M5': 730,       # 2 years
    'M15': 1095,     # 3 years
    'H1': 1095,      # 3 years
    'H4': 1825,      # 5 years
    'D1': 3650,      # 10 years
    'W1': 3650,      # 10 years
}

# Chunk sizes for retry (in days)
CHUNK_SIZES = [365, 180, 90, 30, 7]


def get_timeframe_enum(tf_name: str):
    """Convert timeframe name to MT5 enum."""
    import MetaTrader5 as mt5
    mapping = {
        'M1': mt5.TIMEFRAME_M1,
        'M5': mt5.TIMEFRAME_M5,
        'M15': mt5.TIMEFRAME_M15,
        'H1': mt5.TIMEFRAME_H1,
        'H4': mt5.TIMEFRAME_H4,
        'D1': mt5.TIMEFRAME_D1,
        'W1': mt5.TIMEFRAME_W1,
    }
    return mapping.get(tf_name)


def request_data_chunked(
    mt5,
    symbol: str,
    tf_enum,
    tf_name: str,
    total_days: int
) -> Tuple[int, List[int]]:
    """
    Request data in chunks if needed.

    Returns:
        (total_bars, chunk_bars_list)
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=total_days)

    # Try full request first
    rates = mt5.copy_rates_range(symbol, tf_enum, start_date, end_date)

    if rates is not None and len(rates) > 0:
        return len(rates), [len(rates)]

    # Full request failed - try chunks
    logger.info(f"    Full request failed, trying chunks...")

    total_bars = 0
    chunk_results = []

    for chunk_days in CHUNK_SIZES:
        if chunk_days >= total_days:
            continue

        chunk_bars = 0
        current_end = end_date

        while current_end > start_date:
            current_start = max(current_end - timedelta(days=chunk_days), start_date)

            rates = mt5.copy_rates_range(symbol, tf_enum, current_start, current_end)

            if rates is not None and len(rates) > 0:
                chunk_bars += len(rates)

            current_end = current_start

        if chunk_bars > 0:
            logger.info(f"    Chunk size {chunk_days}d: {chunk_bars:,} bars")
            total_bars = max(total_bars, chunk_bars)
            chunk_results.append(chunk_bars)
            break  # Success with this chunk size

    return total_bars, chunk_results


def download_symbol_data(
    mt5,
    symbol: str,
    timeframes: Optional[List[str]] = None
) -> Dict[str, int]:
    """
    Download all timeframe data for a symbol.

    Returns:
        Dict mapping timeframe -> bars received
    """
    full_symbol = f"{symbol}{SUFFIX}"

    # Check symbol exists
    if not mt5.symbol_info(full_symbol):
        logger.warning(f"Symbol not found: {full_symbol}")
        return {}

    # Enable symbol in Market Watch
    if not mt5.symbol_select(full_symbol, True):
        logger.warning(f"Cannot select symbol: {full_symbol}")
        return {}

    results = {}
    tfs = timeframes or list(HISTORY_DAYS.keys())

    for tf_name in tfs:
        tf_enum = get_timeframe_enum(tf_name)
        days = HISTORY_DAYS[tf_name]

        bars, chunks = request_data_chunked(mt5, full_symbol, tf_enum, tf_name, days)

        if bars > 0:
            results[tf_name] = bars
            logger.info(f"  {tf_name}: {bars:,} bars")
        else:
            results[tf_name] = 0
            logger.warning(f"  {tf_name}: No data")

    return results


def run_test():
    """Test with EURUSD M1 only."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 package not installed. Run: pip install MetaTrader5")
        logger.error("Note: MT5 only works on Windows")
        return False

    logger.info("=" * 60)
    logger.info("TEST MODE - EURUSD M1 ONLY")
    logger.info("=" * 60)

    if not mt5.initialize(path=MT5_PATH):
        logger.error(f"Failed to initialize MT5: {mt5.last_error()}")
        return False

    logger.info(f"Connected to MT5: {mt5.terminal_info().name}")

    results = download_symbol_data(mt5, 'EURUSD', ['M1'])

    mt5.shutdown()

    if results.get('M1', 0) > 0:
        logger.info("")
        logger.info("TEST PASSED - Ready for full download")
        logger.info("Run without --test flag for full download")
        return True
    else:
        logger.error("TEST FAILED - No data received")
        return False


def run_full_download(symbols: Optional[List[str]] = None):
    """Run full download for all symbols and timeframes."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 package not installed. Run: pip install MetaTrader5")
        logger.error("Note: MT5 only works on Windows")
        return

    target_symbols = symbols or SYMBOLS

    logger.info("=" * 60)
    logger.info("SOVEREIGN V5 - FORCE DOWNLOAD HISTORICAL DATA")
    logger.info("=" * 60)
    logger.info(f"Symbols: {len(target_symbols)}")
    logger.info(f"Timeframes: {len(HISTORY_DAYS)}")
    logger.info(f"Total combinations: {len(target_symbols) * len(HISTORY_DAYS)}")
    logger.info("=" * 60)

    if not mt5.initialize(path=MT5_PATH):
        logger.error(f"Failed to initialize MT5: {mt5.last_error()}")
        return

    logger.info(f"Connected: {mt5.terminal_info().name}")
    logger.info(f"Data path: {mt5.terminal_info().data_path}")
    logger.info("")

    all_results = {}
    success_count = 0
    fail_count = 0

    for i, symbol in enumerate(target_symbols):
        logger.info(f"[{i+1}/{len(target_symbols)}] {symbol}")

        results = download_symbol_data(mt5, symbol)
        all_results[symbol] = results

        for tf, bars in results.items():
            if bars > 0:
                success_count += 1
            else:
                fail_count += 1

        logger.info("")

    mt5.shutdown()

    # Save results
    results_file = 'download_results.json'
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Summary
    logger.info("=" * 60)
    logger.info("DOWNLOAD COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Successful: {success_count}")
    logger.info(f"Failed: {fail_count}")
    logger.info(f"Results saved to: {results_file}")
    logger.info("")

    # Show symbols with missing data
    missing = []
    for symbol, tfs in all_results.items():
        missing_tfs = [tf for tf, bars in tfs.items() if bars == 0]
        if missing_tfs:
            missing.append(f"{symbol}: {', '.join(missing_tfs)}")

    if missing:
        logger.info("Missing data:")
        for m in missing:
            logger.info(f"  {m}")
    else:
        logger.info("All symbols have data for all timeframes!")

    logger.info("")
    logger.info("NEXT STEPS:")
    logger.info("1. Run: python scripts/export_mt5_ohlcv.py")
    logger.info("2. Copy mt5_ohlcv_mtf.pkl to training environment")
    logger.info("3. Run: python scripts/verify_training_ready.py")


def main():
    parser = argparse.ArgumentParser(
        description='Force download MT5 historical data'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Test with EURUSD M1 only'
    )
    parser.add_argument(
        '--symbol',
        type=str,
        help='Download single symbol only'
    )

    args = parser.parse_args()

    if args.test:
        success = run_test()
        sys.exit(0 if success else 1)
    elif args.symbol:
        run_full_download([args.symbol.upper()])
    else:
        run_full_download()


if __name__ == '__main__':
    main()
