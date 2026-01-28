#!/usr/bin/env python3
"""
Prepare M5 data for backtesting.

CRITICAL: Live production uses M5 as PRIMARY timeframe.
The backtest MUST use M5 to match live system exactly.

This script:
1. Loads data from MT5 pickle file or fetches from MT5 directly
2. Saves as individual CSV files per symbol in data/m5/
3. Also creates a combined pickle for faster loading

Usage:
    python scripts/backtest/prepare_data.py
    python scripts/backtest/prepare_data.py --from-mt5  # Fetch fresh M5 data from MT5
"""

import argparse
import logging
import sys
from pathlib import Path
import pickle
import pandas as pd
from datetime import datetime, timedelta

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

logger = logging.getLogger(__name__)

# V5 symbols to fetch
SYMBOLS = [
    # Forex majors
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF",
    # Forex crosses
    "EURJPY", "GBPJPY", "CADJPY", "AUDJPY", "EURGBP", "EURCHF",
    # Crypto
    "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD",
    # Indices
    "US30", "US500", "NAS100",
    # Metals
    "XAUUSD", "XAGUSD",
]


def load_from_pickle(pickle_path: str) -> dict:
    """Load data from existing pickle file."""
    logger.info(f"Loading from {pickle_path}")
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)
    return data


def fetch_from_mt5(symbols: list, start_date: str, end_date: str, config_module: str = None, bar_count: int = 75000) -> dict:
    """Fetch M5 data directly from MT5 (matching live production timeframe).

    Args:
        symbols: List of symbols to fetch
        start_date: Start date string (YYYY-MM-DD) - used for filtering
        end_date: End date string (YYYY-MM-DD) - used for filtering
        config_module: Config module name (e.g., 'config.gft_account_2')
        bar_count: Number of bars to fetch (default 75000 = ~1 year of M5 data)
    """
    try:
        from core import MT5Connector, MT5Credentials
        import MetaTrader5 as mt5
    except ImportError as e:
        logger.error(f"Could not import MT5 modules: {e}")
        return {}

    # Load config for credentials
    if config_module:
        try:
            import importlib
            config = importlib.import_module(config_module)
            credentials = MT5Credentials(
                login=config.MT5_LOGIN,
                password=config.MT5_PASSWORD,
                server=config.MT5_SERVER,
                path=config.MT5_PATH,
            )
        except Exception as e:
            logger.error(f"Failed to load config {config_module}: {e}")
            return {}
    else:
        # Try default config
        try:
            from config import gft_account_2 as config
            credentials = MT5Credentials(
                login=config.MT5_LOGIN,
                password=config.MT5_PASSWORD,
                server=config.MT5_SERVER,
                path=config.MT5_PATH,
            )
        except Exception as e:
            logger.error(f"Failed to load default config: {e}")
            logger.info("Specify a config with --config config.gft_account_2")
            return {}

    # Create connector and connect
    connector = MT5Connector(credentials)
    if not connector.connect():
        logger.error("Failed to connect to MT5")
        return {}

    logger.info(f"Connected to MT5: {credentials.server}")

    # Parse date filters
    filter_start = datetime.strptime(start_date, '%Y-%m-%d') if start_date else None
    filter_end = datetime.strptime(end_date, '%Y-%m-%d') if end_date else None

    data = {}

    for symbol in symbols:
        logger.info(f"Fetching {symbol} M5 data...")
        fetched = False
        # Try different symbol formats
        for sym_format in [symbol, symbol + '.x', symbol + '.r']:
            try:
                # Select symbol first
                if not mt5.symbol_select(sym_format, True):
                    continue

                # Use copy_rates_from_pos for reliable data retrieval
                # MT5 copy_rates_range can be unreliable for large date ranges
                rates = mt5.copy_rates_from_pos(sym_format, mt5.TIMEFRAME_M5, 0, bar_count)

                if rates is None or len(rates) == 0:
                    continue

                # Convert to DataFrame
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                df = df.rename(columns={'tick_volume': 'volume'})
                df = df[['time', 'open', 'high', 'low', 'close', 'volume']]
                df = df.set_index('time')

                # Apply date filter if specified
                if filter_start:
                    df = df[df.index >= filter_start]
                if filter_end:
                    df = df[df.index <= filter_end]

                if len(df) > 0:
                    data[symbol] = df
                    logger.info(f"  {symbol} ({sym_format}): {len(df)} M5 bars ({df.index.min()} to {df.index.max()})")
                    fetched = True
                    break
            except Exception as e:
                logger.debug(f"  {sym_format} not available: {e}")
                continue
        if not fetched:
            logger.warning(f"  Could not fetch {symbol} with any symbol format")

    # Disconnect from MT5
    try:
        connector.disconnect()
        logger.info("Disconnected from MT5")
    except Exception as e:
        logger.warning(f"Error disconnecting: {e}")

    return data


def save_to_csv(data: dict, output_dir: Path):
    """Save data as individual CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for symbol, df in data.items():
        # Standardize column names
        df = df.copy()
        if 'Time' in df.columns:
            df = df.rename(columns={'Time': 'time'})
        if 'DateTime' in df.columns:
            df = df.rename(columns={'DateTime': 'time'})

        # Ensure time column exists
        if 'time' not in df.columns and df.index.name == 'time':
            df = df.reset_index()

        # Save
        output_path = output_dir / f"{symbol}.csv"
        df.to_csv(output_path, index=False)
        logger.info(f"Saved {symbol} to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare M5 data for backtesting (matching live production)")
    parser.add_argument(
        "--pickle-file",
        default="mt5_ohlcv_raw.pkl",
        help="Path to existing MT5 pickle file"
    )
    parser.add_argument(
        "--from-mt5",
        action="store_true",
        help="Fetch fresh M5 data from MT5 instead of pickle"
    )
    parser.add_argument(
        "--output-dir",
        default="data/m5",
        help="Output directory for M5 CSV files"
    )
    parser.add_argument(
        "--start-date",
        default="2025-01-01",
        help="Start date for filtering (default: 2025-01-01, broker has ~1 year of M5 data)"
    )
    parser.add_argument(
        "--end-date",
        default="2026-01-31",
        help="End date for filtering (default: 2026-01-31)"
    )
    parser.add_argument(
        "--bar-count",
        type=int,
        default=75000,
        help="Number of M5 bars to fetch (default: 75000 = ~1 year)"
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Config module for MT5 credentials (e.g., config.gft_account_2)"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    output_dir = Path(args.output_dir)

    if args.from_mt5:
        logger.info("Fetching data from MT5...")
        data = fetch_from_mt5(SYMBOLS, args.start_date, args.end_date, args.config, args.bar_count)
    else:
        # Try to load from pickle
        pickle_path = Path(args.pickle_file)
        if not pickle_path.exists():
            # Try in project root
            pickle_path = project_root / args.pickle_file

        if pickle_path.exists():
            logger.info(f"Loading from pickle: {pickle_path}")
            raw_data = load_from_pickle(str(pickle_path))

            # Filter and process data
            data = {}
            for key, df in raw_data.items():
                # Extract symbol from key (might be like "EURUSD_H1" or just "EURUSD")
                symbol = key.upper().replace('.X', '').replace('.R', '')
                if '_' in symbol:
                    symbol = symbol.split('_')[0]

                # Check if it's one of our target symbols
                clean_symbol = symbol
                for s in SYMBOLS:
                    if s in symbol:
                        clean_symbol = s
                        break

                if clean_symbol not in data:
                    data[clean_symbol] = df
                    logger.info(f"  {clean_symbol}: {len(df)} bars")
        else:
            logger.error(f"Pickle file not found: {pickle_path}")
            logger.info("Try running with --from-mt5 to fetch from MT5 directly")
            return 1

    if not data:
        logger.error("No data loaded")
        return 1

    # Save to CSV
    save_to_csv(data, output_dir)
    logger.info(f"M5 data saved to {output_dir}")

    # Also save combined pickle for faster loading
    combined_pickle = output_dir / "combined_m5.pkl"
    with open(combined_pickle, 'wb') as f:
        pickle.dump(data, f)
    logger.info(f"Combined M5 pickle saved to {combined_pickle}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
