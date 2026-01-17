"""
Symbol Configuration - All trading symbols with metadata.

Production config for multi-asset strategy engine.
"""

from typing import Dict, List, Any


# All tradeable symbols (also used for training)
SYMBOLS: List[str] = [
    # Forex Major - tight spreads, high liquidity
    'EURUSD.x', 'USDJPY.x', 'GBPUSD.x', 'USDCAD.x', 'AUDUSD.x', 'NZDUSD.x', 'USDCHF.x',
    # Forex Cross - acceptable spreads
    'EURJPY.x', 'EURCAD.x', 'EURGBP.x', 'CADJPY.x',
    # Crypto - 24/7, reduced size
    'BTCUSD.x', 'ETHUSD.x',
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
SYMBOL_METADATA: Dict[str, Dict[str, Any]] = {
    # Forex Major
    'EURUSD.x': {'class': 'forex_major', 'avg_spread': 1.5, 'pip_value': 10.0, 'min_sl_pips': 10, 'digits': 5},
    'USDJPY.x': {'class': 'forex_major', 'avg_spread': 1.5, 'pip_value': 9.0, 'min_sl_pips': 10, 'digits': 3},
    'GBPUSD.x': {'class': 'forex_major', 'avg_spread': 2.0, 'pip_value': 10.0, 'min_sl_pips': 12, 'digits': 5},
    'USDCAD.x': {'class': 'forex_major', 'avg_spread': 2.0, 'pip_value': 7.5, 'min_sl_pips': 12, 'digits': 5},
    'AUDUSD.x': {'class': 'forex_major', 'avg_spread': 1.8, 'pip_value': 10.0, 'min_sl_pips': 10, 'digits': 5},
    'NZDUSD.x': {'class': 'forex_major', 'avg_spread': 2.0, 'pip_value': 10.0, 'min_sl_pips': 10, 'digits': 5},
    'USDCHF.x': {'class': 'forex_major', 'avg_spread': 2.0, 'pip_value': 11.0, 'min_sl_pips': 10, 'digits': 5},

    # Forex Cross
    'EURJPY.x': {'class': 'forex_cross', 'avg_spread': 2.5, 'pip_value': 9.0, 'min_sl_pips': 15, 'digits': 3},
    'EURCAD.x': {'class': 'forex_cross', 'avg_spread': 3.0, 'pip_value': 7.5, 'min_sl_pips': 15, 'digits': 5},
    'EURGBP.x': {'class': 'forex_cross', 'avg_spread': 2.5, 'pip_value': 13.0, 'min_sl_pips': 12, 'digits': 5},
    'CADJPY.x': {'class': 'forex_cross', 'avg_spread': 3.0, 'pip_value': 9.0, 'min_sl_pips': 15, 'digits': 3},

    # Crypto
    'BTCUSD.x': {'class': 'crypto', 'avg_spread': 120.0, 'pip_value': 1.0, 'min_sl_pips': 500, 'digits': 2},
    'ETHUSD.x': {'class': 'crypto', 'avg_spread': 8.0, 'pip_value': 1.0, 'min_sl_pips': 50, 'digits': 2},

    # Indices
    'US30.x': {'class': 'index', 'avg_spread': 3.0, 'pip_value': 1.0, 'min_sl_pips': 30, 'digits': 1},
    'SPX500.x': {'class': 'index', 'avg_spread': 0.8, 'pip_value': 1.0, 'min_sl_pips': 10, 'digits': 2},
    'NAS100.x': {'class': 'index', 'avg_spread': 2.0, 'pip_value': 1.0, 'min_sl_pips': 25, 'digits': 1},
    'AUS200.x': {'class': 'index', 'avg_spread': 3.0, 'pip_value': 1.0, 'min_sl_pips': 20, 'digits': 1},
    'JAP225.x': {'class': 'index', 'avg_spread': 15.0, 'pip_value': 0.01, 'min_sl_pips': 100, 'digits': 0},

    # Commodities
    'BRENT.x': {'class': 'commodity', 'avg_spread': 0.05, 'pip_value': 10.0, 'min_sl_pips': 30, 'digits': 2},
    'WTI.x': {'class': 'commodity', 'avg_spread': 0.05, 'pip_value': 10.0, 'min_sl_pips': 30, 'digits': 2},

    # Metals
    'XAUUSD.x': {'class': 'metal', 'avg_spread': 0.35, 'pip_value': 1.0, 'min_sl_pips': 100, 'digits': 2},
    'XAGUSD.x': {'class': 'metal', 'avg_spread': 0.03, 'pip_value': 50.0, 'min_sl_pips': 20, 'digits': 3},

    # Stocks
    'AAPL.x': {'class': 'stock', 'avg_spread': 0.10, 'pip_value': 1.0, 'min_sl_pips': 200, 'digits': 2},
    'MSFT.x': {'class': 'stock', 'avg_spread': 0.15, 'pip_value': 1.0, 'min_sl_pips': 300, 'digits': 2},
    'NVDA.x': {'class': 'stock', 'avg_spread': 0.30, 'pip_value': 1.0, 'min_sl_pips': 500, 'digits': 2},
    'META.x': {'class': 'stock', 'avg_spread': 0.20, 'pip_value': 1.0, 'min_sl_pips': 400, 'digits': 2},
    'AMZN.x': {'class': 'stock', 'avg_spread': 0.25, 'pip_value': 1.0, 'min_sl_pips': 300, 'digits': 2},
    'TSLA.x': {'class': 'stock', 'avg_spread': 0.30, 'pip_value': 1.0, 'min_sl_pips': 500, 'digits': 2},
    'NFLX.x': {'class': 'stock', 'avg_spread': 0.30, 'pip_value': 1.0, 'min_sl_pips': 500, 'digits': 2},
    'BA.x': {'class': 'stock', 'avg_spread': 0.15, 'pip_value': 1.0, 'min_sl_pips': 200, 'digits': 2},
    'KO.x': {'class': 'stock', 'avg_spread': 0.05, 'pip_value': 1.0, 'min_sl_pips': 50, 'digits': 2},
    'ORCL.x': {'class': 'stock', 'avg_spread': 0.10, 'pip_value': 1.0, 'min_sl_pips': 150, 'digits': 2},
    'PLTR.x': {'class': 'stock', 'avg_spread': 0.05, 'pip_value': 1.0, 'min_sl_pips': 50, 'digits': 2},
}


def get_symbol_metadata(symbol: str) -> Dict[str, Any]:
    """Get metadata for a symbol with defaults."""
    return SYMBOL_METADATA.get(symbol, {
        'class': 'unknown',
        'avg_spread': 10.0,
        'pip_value': 10.0,
        'min_sl_pips': 20,
        'digits': 5,
    })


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
