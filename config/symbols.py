"""
Symbol Configuration - All trading symbols with metadata.

Production config for multi-asset strategy engine.
"""

from typing import Dict, List, Any


# Crypto patterns for symbol detection - use this consistently across codebase
CRYPTO_PATTERNS = ['BTC', 'ETH', 'LTC', 'SOL', 'BCH', 'BNB', 'XRP', 'DOGE', 'ADA', 'DOT', 'AVAX', 'LINK', 'MATIC']


# All tradeable symbols (also used for training)
SYMBOLS: List[str] = [
    # Forex Major - tight spreads, high liquidity
    'EURUSD.x', 'USDJPY.x', 'GBPUSD.x', 'USDCAD.x', 'AUDUSD.x', 'NZDUSD.x', 'USDCHF.x',
    # Forex Cross - acceptable spreads
    'EURJPY.x', 'EURCAD.x', 'EURGBP.x', 'CADJPY.x',
    # Crypto - 24/7, reduced size
    'BTCUSD.x', 'ETHUSD.x', 'LTCUSD.x', 'SOLUSD.x', 'BCHUSD.x', 'BNBUSD.x',
    # Indices
    'US30.x', 'SPX500.x', 'NAS100.x', 'AUS200.x', 'JAP225.x',
    # Commodities
    'BRENT.x', 'WTI.x',
    # Metals
    'XAUUSD.x', 'XAGUSD.x',
    # Stocks - US hours only
    'AAPL.x', 'MSFT.x', 'NVDA.x', 'META.x', 'AMZN.x', 'TSLA.x',
    'NFLX.x', 'BA.x', 'KO.x', 'ORCL.x', 'PLTR.x',
]

# Training symbols (same as trading symbols)
TRAINING_SYMBOLS: List[str] = SYMBOLS


# Symbol metadata for position sizing and spread filtering
# pip_multiplier: multiply price_diff by this to get pips
#   - 5-digit forex: 10000 (1 pip = 0.0001)
#   - 3-digit forex (JPY): 100 (1 pip = 0.01)
#   - Crypto/Indices: 1 (measure in points)
#   - Commodities/Stocks: 100 (measure in cents)
#   - Metals: 10-100 depending on instrument
SYMBOL_METADATA: Dict[str, Dict[str, Any]] = {
    # Forex Major (5-digit: pip = 0.0001)
    'EURUSD.x': {'class': 'forex_major', 'avg_spread': 1.5, 'pip_value': 10.0, 'min_sl_pips': 10, 'digits': 5, 'pip_multiplier': 10000},
    'USDJPY.x': {'class': 'forex_major', 'avg_spread': 1.5, 'pip_value': 9.0, 'min_sl_pips': 10, 'digits': 3, 'pip_multiplier': 100},
    'GBPUSD.x': {'class': 'forex_major', 'avg_spread': 2.0, 'pip_value': 10.0, 'min_sl_pips': 12, 'digits': 5, 'pip_multiplier': 10000},
    'USDCAD.x': {'class': 'forex_major', 'avg_spread': 2.0, 'pip_value': 7.5, 'min_sl_pips': 12, 'digits': 5, 'pip_multiplier': 10000},
    'AUDUSD.x': {'class': 'forex_major', 'avg_spread': 1.8, 'pip_value': 10.0, 'min_sl_pips': 10, 'digits': 5, 'pip_multiplier': 10000},
    'NZDUSD.x': {'class': 'forex_major', 'avg_spread': 2.0, 'pip_value': 10.0, 'min_sl_pips': 10, 'digits': 5, 'pip_multiplier': 10000},
    'USDCHF.x': {'class': 'forex_major', 'avg_spread': 2.0, 'pip_value': 11.0, 'min_sl_pips': 10, 'digits': 5, 'pip_multiplier': 10000},

    # Forex Cross
    'EURJPY.x': {'class': 'forex_cross', 'avg_spread': 2.5, 'pip_value': 9.0, 'min_sl_pips': 15, 'digits': 3, 'pip_multiplier': 100},
    'EURCAD.x': {'class': 'forex_cross', 'avg_spread': 3.0, 'pip_value': 7.5, 'min_sl_pips': 15, 'digits': 5, 'pip_multiplier': 10000},
    'EURGBP.x': {'class': 'forex_cross', 'avg_spread': 2.5, 'pip_value': 13.0, 'min_sl_pips': 12, 'digits': 5, 'pip_multiplier': 10000},
    'CADJPY.x': {'class': 'forex_cross', 'avg_spread': 3.0, 'pip_value': 9.0, 'min_sl_pips': 15, 'digits': 3, 'pip_multiplier': 100},

    # Crypto (measure in points/dollars)
    'BTCUSD.x': {'class': 'crypto', 'avg_spread': 120.0, 'pip_value': 1.0, 'min_sl_pips': 500, 'digits': 2, 'pip_multiplier': 1},
    'ETHUSD.x': {'class': 'crypto', 'avg_spread': 8.0, 'pip_value': 1.0, 'min_sl_pips': 50, 'digits': 2, 'pip_multiplier': 1},
    'LTCUSD.x': {'class': 'crypto', 'avg_spread': 1.5, 'pip_value': 1.0, 'min_sl_pips': 10, 'digits': 2, 'pip_multiplier': 1},
    'SOLUSD.x': {'class': 'crypto', 'avg_spread': 0.5, 'pip_value': 1.0, 'min_sl_pips': 5, 'digits': 2, 'pip_multiplier': 1},
    'BCHUSD.x': {'class': 'crypto', 'avg_spread': 3.0, 'pip_value': 1.0, 'min_sl_pips': 20, 'digits': 2, 'pip_multiplier': 1},
    'BNBUSD.x': {'class': 'crypto', 'avg_spread': 2.0, 'pip_value': 1.0, 'min_sl_pips': 15, 'digits': 2, 'pip_multiplier': 1},

    # Indices (measure in points)
    'US30.x': {'class': 'index', 'avg_spread': 3.0, 'pip_value': 1.0, 'min_sl_pips': 30, 'digits': 1, 'pip_multiplier': 1},
    'SPX500.x': {'class': 'index', 'avg_spread': 0.8, 'pip_value': 1.0, 'min_sl_pips': 10, 'digits': 2, 'pip_multiplier': 1},
    'NAS100.x': {'class': 'index', 'avg_spread': 2.0, 'pip_value': 1.0, 'min_sl_pips': 25, 'digits': 1, 'pip_multiplier': 1},
    'AUS200.x': {'class': 'index', 'avg_spread': 3.0, 'pip_value': 1.0, 'min_sl_pips': 20, 'digits': 1, 'pip_multiplier': 1},
    'JAP225.x': {'class': 'index', 'avg_spread': 15.0, 'pip_value': 0.01, 'min_sl_pips': 100, 'digits': 0, 'pip_multiplier': 1},

    # Commodities (measure in cents, pip = 0.01)
    'BRENT.x': {'class': 'commodity', 'avg_spread': 0.05, 'pip_value': 10.0, 'min_sl_pips': 30, 'digits': 2, 'pip_multiplier': 100},
    'WTI.x': {'class': 'commodity', 'avg_spread': 0.05, 'pip_value': 10.0, 'min_sl_pips': 30, 'digits': 2, 'pip_multiplier': 100},

    # Metals
    'XAUUSD.x': {'class': 'metal', 'avg_spread': 0.35, 'pip_value': 1.0, 'min_sl_pips': 100, 'digits': 2, 'pip_multiplier': 10},
    'XAGUSD.x': {'class': 'metal', 'avg_spread': 0.03, 'pip_value': 50.0, 'min_sl_pips': 20, 'digits': 3, 'pip_multiplier': 100},

    # Stocks (measure in cents, pip = 0.01)
    'AAPL.x': {'class': 'stock', 'avg_spread': 0.10, 'pip_value': 1.0, 'min_sl_pips': 200, 'digits': 2, 'pip_multiplier': 100},
    'MSFT.x': {'class': 'stock', 'avg_spread': 0.15, 'pip_value': 1.0, 'min_sl_pips': 300, 'digits': 2, 'pip_multiplier': 100},
    'NVDA.x': {'class': 'stock', 'avg_spread': 0.30, 'pip_value': 1.0, 'min_sl_pips': 500, 'digits': 2, 'pip_multiplier': 100},
    'META.x': {'class': 'stock', 'avg_spread': 0.20, 'pip_value': 1.0, 'min_sl_pips': 400, 'digits': 2, 'pip_multiplier': 100},
    'AMZN.x': {'class': 'stock', 'avg_spread': 0.25, 'pip_value': 1.0, 'min_sl_pips': 300, 'digits': 2, 'pip_multiplier': 100},
    'TSLA.x': {'class': 'stock', 'avg_spread': 0.30, 'pip_value': 1.0, 'min_sl_pips': 500, 'digits': 2, 'pip_multiplier': 100},
    'NFLX.x': {'class': 'stock', 'avg_spread': 0.30, 'pip_value': 1.0, 'min_sl_pips': 500, 'digits': 2, 'pip_multiplier': 100},
    'BA.x': {'class': 'stock', 'avg_spread': 0.15, 'pip_value': 1.0, 'min_sl_pips': 200, 'digits': 2, 'pip_multiplier': 100},
    'KO.x': {'class': 'stock', 'avg_spread': 0.05, 'pip_value': 1.0, 'min_sl_pips': 50, 'digits': 2, 'pip_multiplier': 100},
    'ORCL.x': {'class': 'stock', 'avg_spread': 0.10, 'pip_value': 1.0, 'min_sl_pips': 150, 'digits': 2, 'pip_multiplier': 100},
    'PLTR.x': {'class': 'stock', 'avg_spread': 0.05, 'pip_value': 1.0, 'min_sl_pips': 50, 'digits': 2, 'pip_multiplier': 100},
}


def get_symbol_metadata(symbol: str) -> Dict[str, Any]:
    """Get metadata for a symbol with defaults."""
    return SYMBOL_METADATA.get(symbol, {
        'class': 'unknown',
        'avg_spread': 10.0,
        'pip_value': 10.0,
        'min_sl_pips': 20,
        'digits': 5,
        'pip_multiplier': 10000,  # Default to forex
    })


def price_to_pips(symbol: str, price_diff: float) -> float:
    """
    Convert a price difference to pips for a given symbol.

    Args:
        symbol: Trading symbol (e.g., 'EURUSD.x', 'BTCUSD.x')
        price_diff: Price difference (can be negative)

    Returns:
        Pip value (always positive)
    """
    metadata = get_symbol_metadata(symbol)
    pip_multiplier = metadata.get('pip_multiplier', 10000)
    return abs(price_diff) * pip_multiplier


def get_pip_multiplier(symbol: str) -> float:
    """Get pip multiplier for a symbol."""
    return get_symbol_metadata(symbol).get('pip_multiplier', 10000)


def get_asset_class(symbol: str) -> str:
    """Get asset class for a symbol."""
    return get_symbol_metadata(symbol).get('class', 'unknown')


def get_symbols_by_class(asset_class: str) -> List[str]:
    """Get all symbols for a given asset class."""
    return [s for s, m in SYMBOL_METADATA.items() if m.get('class') == asset_class]


def get_mt5_symbols(broker: str = 'gft') -> List[str]:
    """Return all symbols (compatible with legacy API)."""
    return SYMBOLS


def get_canonical_symbol(mt5_symbol: str) -> str:
    """Strip broker suffix to get canonical name."""
    return mt5_symbol.replace(".x", "").replace(".r", "")


def is_valid_symbol(symbol: str) -> bool:
    """Check if symbol is in our configured set."""
    return symbol in SYMBOL_METADATA or symbol in SYMBOLS


def is_crypto_symbol(symbol: str) -> bool:
    """
    Check if a symbol is a cryptocurrency.

    Uses CRYPTO_PATTERNS for consistent detection across the codebase.
    Works with any suffix (.x, .r, etc.) and is case-insensitive.
    """
    if not symbol:
        return False
    upper = symbol.upper()
    return any(pattern in upper for pattern in CRYPTO_PATTERNS)
