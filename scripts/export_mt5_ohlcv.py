#!/usr/bin/env python3
"""
Export Multi-Timeframe MT5 OHLCV Data for Training
===================================================

Exports raw OHLCV data from MetaTrader 5 across ALL timeframes for ALL symbols.
This creates the mt5_ohlcv_mtf.pkl file used by train_gpu.py.

Usage:
    python scripts/export_mt5_ohlcv.py

Outputs:
    mt5_ohlcv_mtf.pkl - Dict with structure:
        {
            'EURUSD': {'M1': df, 'M5': df, 'M15': df, 'H1': df, 'H4': df, 'D1': df, 'W1': df},
            'GBPUSD': {...},
            ...
        }

Expected output: ~200-300MB pickle file with ~20M+ bars total
"""

import sys
import pickle
import logging
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
MT5_PATH = r'C:\MT5_GFT\terminal64.exe'  # GFT MT5 terminal path
SUFFIX = '.x'  # Suffix for GFT MT5 broker

# All symbols to export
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
    'M1': 90,        # 90 days = ~130K bars per symbol
    'M5': 365 * 2,   # 2 years = ~210K bars per symbol
    'M15': 365 * 3,  # 3 years = ~105K bars per symbol
    'H1': 365 * 3,   # 3 years = ~26K bars per symbol
    'H4': 365 * 5,   # 5 years = ~11K bars per symbol
    'D1': 365 * 10,  # 10 years = ~2.5K bars per symbol
    'W1': 365 * 10,  # 10 years = ~520 bars per symbol
}


def export_mtf_data():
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

    if not mt5.initialize(path=MT5_PATH):
        logger.error(f'Failed to initialize MT5 at {MT5_PATH}: {mt5.last_error()}')
        return None

    logger.info(f'Connected to MT5: {mt5.terminal_info().name}')
    logger.info(f'Data path: {mt5.terminal_info().data_path}')

    data = {}
    total_bars = 0
    symbols_with_data = 0

    for symbol in SYMBOLS:
        full_symbol = f'{symbol}{SUFFIX}'
        data[symbol] = {}
        symbol_bars = 0

        for tf_name, tf_enum in TIMEFRAMES.items():
            days = HISTORY_DAYS[tf_name]
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)

            rates = mt5.copy_rates_range(full_symbol, tf_enum, start_date, end_date)

            if rates is not None and len(rates) > 100:
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                data[symbol][tf_name] = df
                total_bars += len(df)
                symbol_bars += len(df)
                logger.info(f'{full_symbol} {tf_name}: {len(df):,} bars')
            else:
                logger.warning(f'{full_symbol} {tf_name}: No data or insufficient bars')

        if symbol_bars > 0:
            symbols_with_data += 1
            logger.info(f'{symbol}: {symbol_bars:,} total bars')

    mt5.shutdown()

    # Save
    output_path = 'mt5_ohlcv_mtf.pkl'
    with open(output_path, 'wb') as f:
        pickle.dump(data, f)

    file_size = Path(output_path).stat().st_size / (1024 * 1024)

    logger.info('')
    logger.info('=' * 60)
    logger.info('EXPORT COMPLETE')
    logger.info('=' * 60)
    logger.info(f'Total bars: {total_bars:,}')
    logger.info(f'Symbols with data: {symbols_with_data}')
    logger.info(f'Output: {output_path}')
    logger.info(f'Size: {file_size:.1f} MB')
    logger.info('')
    logger.info('NEXT STEPS:')
    logger.info('1. Copy mt5_ohlcv_mtf.pkl to your training environment (RunPod)')
    logger.info('2. Run: python scripts/verify_training_ready.py')
    logger.info('3. Run: torchrun --nproc_per_node=2 train_gpu.py --raw-data mt5_ohlcv_mtf.pkl')

    return output_path


if __name__ == '__main__':
    export_mtf_data()
