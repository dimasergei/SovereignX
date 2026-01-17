#!/usr/bin/env python3
"""
List MT5 Symbols - Display all available trading symbols grouped by category.

Usage:
    python scripts/list_symbols.py
    python scripts/list_symbols.py --filter forex
    python scripts/list_symbols.py --spreads-only

This script connects to an already-running MT5 terminal and lists all available
symbols with their spreads, grouped by category (Forex, Crypto, Indices, etc.).
"""

import sys
import os
import argparse
from typing import Optional, Dict, List
from collections import defaultdict

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Known MT5 terminal paths on this VPS
MT5_PATHS = [
    r'C:\MT5_GFT\terminal64.exe',
    r'C:\MT5_GFT2\terminal64.exe',
    r'C:\MT5_GFT3\terminal64.exe',
    r'C:\MT5_HS5K\terminal64.exe',
    r'C:\Program Files\MetaTrader 5\terminal64.exe',
    r'C:\Program Files\MetaTrader 5 IC Markets Global\terminal64.exe',
    r'C:\Program Files\FOREX.com CA MT5 Terminal\terminal64.exe',
]


def init_mt5() -> bool:
    """
    Initialize MT5 connection.

    Tries multiple known paths and connects to the first available terminal.
    Since MT5 should already be running on the VPS, we don't need credentials.

    Returns:
        True if connected successfully, False otherwise
    """
    try:
        import MetaTrader5 as mt5
    except ImportError:
        print("ERROR: MetaTrader5 package not installed.")
        print("Install with: pip install MetaTrader5")
        print("Note: MT5 only works on Windows")
        return False

    # First, try initializing without path (connects to running terminal)
    if mt5.initialize():
        info = mt5.terminal_info()
        if info is not None:
            print(f"Connected to MT5: {info.name}")
            print(f"Data path: {info.data_path}")
            print(f"Connected: {info.connected}")
            return True

    # If that fails, try known paths
    for path in MT5_PATHS:
        if os.path.exists(path):
            print(f"Trying MT5 path: {path}")
            if mt5.initialize(path=path):
                info = mt5.terminal_info()
                if info is not None:
                    print(f"Connected to MT5: {info.name}")
                    print(f"Data path: {info.data_path}")
                    return True
            else:
                error = mt5.last_error()
                print(f"  Failed: {error}")

    # Final error
    error = mt5.last_error()
    print(f"\nERROR: Could not initialize MT5")
    print(f"Last error: {error}")
    print("\nTroubleshooting:")
    print("1. Ensure MT5 terminal is running on this machine")
    print("2. Check that MT5 is logged into an account")
    print("3. Verify the terminal path is correct")
    return False


def categorize_symbol(symbol_name: str, description: str) -> str:
    """
    Categorize a symbol based on its name and description.

    Returns category name like 'Forex Major', 'Crypto', 'Indices', etc.
    """
    name_upper = symbol_name.upper()
    desc_lower = description.lower()

    # Crypto
    crypto_keywords = ['btc', 'eth', 'ltc', 'xrp', 'bnb', 'sol', 'ada', 'doge', 'dot', 'matic', 'bch', 'crypto']
    if any(kw in name_upper.lower() or kw in desc_lower for kw in crypto_keywords):
        return 'Crypto'

    # Indices
    indices_keywords = ['index', 'indices', '100', '500', '30', '40', '225', '200', 'dax', 'nasdaq', 'dow', 'spx', 'nikkei', 'ftse']
    index_symbols = ['NAS100', 'SPX500', 'US30', 'UK100', 'GER40', 'JAP225', 'AUS200', 'FRA40', 'ESP35', 'HK50']
    if any(kw in desc_lower for kw in indices_keywords) or any(idx in name_upper for idx in index_symbols):
        return 'Indices'

    # Commodities - Metals
    metals = ['XAUUSD', 'XAGUSD', 'GOLD', 'SILVER', 'XPTUSD', 'XPDUSD', 'PLATINUM', 'PALLADIUM']
    if any(m in name_upper for m in metals) or 'gold' in desc_lower or 'silver' in desc_lower:
        return 'Metals'

    # Commodities - Energy
    energy = ['WTI', 'BRENT', 'OIL', 'NGAS', 'NATGAS', 'UKOIL', 'USOIL', 'CRUDE']
    if any(e in name_upper for e in energy) or 'oil' in desc_lower or 'crude' in desc_lower or 'gas' in desc_lower:
        return 'Energy'

    # Forex - check if it's a currency pair
    major_currencies = ['USD', 'EUR', 'GBP', 'JPY', 'CHF', 'AUD', 'CAD', 'NZD']
    minor_currencies = ['SEK', 'NOK', 'DKK', 'PLN', 'HUF', 'CZK', 'ZAR', 'MXN', 'SGD', 'HKD', 'TRY', 'CNH', 'CNY']

    # Extract base symbol (remove suffixes like .x, .r, etc.)
    base_name = name_upper.split('.')[0]

    # Check if it looks like a forex pair (6 chars, two 3-char currency codes)
    if len(base_name) == 6:
        base_curr = base_name[:3]
        quote_curr = base_name[3:]

        is_major_base = base_curr in major_currencies
        is_major_quote = quote_curr in major_currencies
        is_minor_base = base_curr in minor_currencies
        is_minor_quote = quote_curr in minor_currencies

        if is_major_base and is_major_quote:
            # Major pair (USD on one side with EUR/GBP/JPY/CHF/AUD/CAD/NZD)
            if 'USD' in [base_curr, quote_curr]:
                return 'Forex Major'
            else:
                return 'Forex Cross'
        elif (is_major_base or is_major_quote) and (is_minor_base or is_minor_quote):
            return 'Forex Minor'
        elif is_major_base or is_major_quote:
            return 'Forex Cross'

    # Stocks / Shares
    if 'stock' in desc_lower or 'share' in desc_lower or 'equity' in desc_lower:
        return 'Stocks'

    # Bonds
    if 'bond' in desc_lower or 'treasury' in desc_lower or 'bund' in desc_lower:
        return 'Bonds'

    # Default
    return 'Other'


def get_all_symbols() -> Optional[List[Dict]]:
    """
    Get all available symbols with their info.

    Returns:
        List of symbol dictionaries or None if failed
    """
    try:
        import MetaTrader5 as mt5
    except ImportError:
        return None

    symbols = mt5.symbols_get()
    if symbols is None:
        error = mt5.last_error()
        print(f"ERROR: Failed to get symbols: {error}")
        return None

    result = []
    for sym in symbols:
        # Get tick data for spread calculation
        tick = mt5.symbol_info_tick(sym.name)

        # Calculate spread in pips
        if sym.digits == 3 or sym.digits == 5:
            pip_factor = 10  # 5-digit broker
        else:
            pip_factor = 1

        if tick is not None and tick.ask > 0 and tick.bid > 0:
            spread_points = sym.spread
            spread_pips = spread_points / pip_factor
            current_spread = (tick.ask - tick.bid) / sym.point / pip_factor
        else:
            spread_points = sym.spread
            spread_pips = spread_points / pip_factor if pip_factor > 0 else spread_points
            current_spread = spread_pips

        result.append({
            'name': sym.name,
            'description': sym.description,
            'digits': sym.digits,
            'spread_points': spread_points,
            'spread_pips': spread_pips,
            'current_spread_pips': current_spread,
            'bid': tick.bid if tick else 0,
            'ask': tick.ask if tick else 0,
            'trade_mode': sym.trade_mode,
            'visible': sym.visible,
            'category': categorize_symbol(sym.name, sym.description),
            'min_lot': sym.volume_min,
            'max_lot': sym.volume_max,
            'lot_step': sym.volume_step,
            'contract_size': sym.trade_contract_size,
        })

    return result


def print_symbols_by_category(symbols: List[Dict], filter_category: str = None, spreads_only: bool = False):
    """
    Print symbols grouped by category.
    """
    # Group by category
    by_category = defaultdict(list)
    for sym in symbols:
        if not sym['visible'] and not filter_category:
            continue  # Skip hidden symbols unless filtering
        by_category[sym['category']].append(sym)

    # Sort categories
    category_order = ['Forex Major', 'Forex Cross', 'Forex Minor', 'Crypto', 'Indices', 'Metals', 'Energy', 'Stocks', 'Bonds', 'Other']
    sorted_categories = sorted(by_category.keys(), key=lambda x: category_order.index(x) if x in category_order else 999)

    # Filter if requested
    if filter_category:
        filter_lower = filter_category.lower()
        sorted_categories = [c for c in sorted_categories if filter_lower in c.lower()]

    total_symbols = 0

    print("\n" + "=" * 90)
    print("  MT5 AVAILABLE SYMBOLS BY CATEGORY")
    print("=" * 90)

    for category in sorted_categories:
        cat_symbols = sorted(by_category[category], key=lambda x: x['name'])
        total_symbols += len(cat_symbols)

        print(f"\n{'─' * 90}")
        print(f"  {category.upper()} ({len(cat_symbols)} symbols)")
        print(f"{'─' * 90}")

        if spreads_only:
            # Compact view with just symbol and spread
            print(f"  {'Symbol':<20} {'Spread':>10} {'Bid':>15} {'Ask':>15}")
            print(f"  {'-'*20} {'-'*10} {'-'*15} {'-'*15}")
            for sym in cat_symbols:
                spread_str = f"{sym['current_spread_pips']:.1f} pips"
                bid_str = f"{sym['bid']:.{sym['digits']}f}" if sym['bid'] > 0 else "N/A"
                ask_str = f"{sym['ask']:.{sym['digits']}f}" if sym['ask'] > 0 else "N/A"
                print(f"  {sym['name']:<20} {spread_str:>10} {bid_str:>15} {ask_str:>15}")
        else:
            # Full view with all info
            print(f"  {'Symbol':<18} {'Description':<30} {'Spread':>8} {'Min Lot':>8} {'Contract':>12}")
            print(f"  {'-'*18} {'-'*30} {'-'*8} {'-'*8} {'-'*12}")
            for sym in cat_symbols:
                desc = sym['description'][:28] + '..' if len(sym['description']) > 30 else sym['description']
                spread_str = f"{sym['current_spread_pips']:.1f}"
                print(f"  {sym['name']:<18} {desc:<30} {spread_str:>8} {sym['min_lot']:>8.2f} {sym['contract_size']:>12,.0f}")

    print(f"\n{'=' * 90}")
    print(f"  TOTAL: {total_symbols} symbols across {len(sorted_categories)} categories")
    print("=" * 90 + "\n")


def main():
    parser = argparse.ArgumentParser(description='List all MT5 symbols grouped by category')
    parser.add_argument('--filter', '-f', type=str, help='Filter by category (e.g., forex, crypto, indices)')
    parser.add_argument('--spreads-only', '-s', action='store_true', help='Show compact view with spreads only')
    parser.add_argument('--all', '-a', action='store_true', help='Include hidden symbols')
    args = parser.parse_args()

    # Initialize MT5
    if not init_mt5():
        sys.exit(1)

    try:
        import MetaTrader5 as mt5

        # Get account info
        account = mt5.account_info()
        if account:
            print(f"\nAccount: {account.login} @ {account.server}")
            print(f"Balance: ${account.balance:,.2f} | Equity: ${account.equity:,.2f}")

        # Get all symbols
        symbols = get_all_symbols()
        if symbols is None:
            print("ERROR: Failed to retrieve symbols")
            sys.exit(1)

        # If --all flag, include hidden symbols
        if not args.all:
            symbols = [s for s in symbols if s['visible']]

        # Print symbols
        print_symbols_by_category(symbols, filter_category=args.filter, spreads_only=args.spreads_only)

    finally:
        # Always shutdown MT5
        import MetaTrader5 as mt5
        mt5.shutdown()
        print("MT5 connection closed.")


if __name__ == '__main__':
    main()
