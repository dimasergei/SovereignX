"""
Centralized Symbol Configuration
================================

Single source of truth for all trading symbols.
Training is done on 10 liquid symbols with long history from Dukascopy.
"""

# Canonical symbols (used in training)
TRAINING_SYMBOLS = [
    "EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD",
    "USDCAD", "EURJPY", "GBPJPY", "XAUUSD", "XAGUSD"
]

# Broker-specific mappings
MT5_SYMBOL_MAP = {
    "gft": {
        "EURUSD": "EURUSD.x",
        "USDJPY": "USDJPY.x",
        "GBPUSD": "GBPUSD.x",
        "USDCHF": "USDCHF.x",
        "AUDUSD": "AUDUSD.x",
        "USDCAD": "USDCAD.x",
        "EURJPY": "EURJPY.x",
        "GBPJPY": "GBPJPY.x",
        "XAUUSD": "XAUUSD.x",
        "XAGUSD": "XAGUSD.x",
    },
    "the5ers": {
        "EURUSD": "EURUSD",
        "USDJPY": "USDJPY",
        "GBPUSD": "GBPUSD",
        "USDCHF": "USDCHF",
        "AUDUSD": "AUDUSD",
        "USDCAD": "USDCAD",
        "EURJPY": "EURJPY",
        "GBPJPY": "GBPJPY",
        "XAUUSD": "XAUUSD",
        "XAGUSD": "XAGUSD",
    },
    "ic_markets": {
        "EURUSD": "EURUSD",
        "USDJPY": "USDJPY",
        "GBPUSD": "GBPUSD",
        "USDCHF": "USDCHF",
        "AUDUSD": "AUDUSD",
        "USDCAD": "USDCAD",
        "EURJPY": "EURJPY",
        "GBPJPY": "GBPJPY",
        "XAUUSD": "XAUUSD",
        "XAGUSD": "XAGUSD",
    }
}


def get_mt5_symbols(broker: str) -> list:
    """Get list of MT5 symbols for a broker."""
    if broker not in MT5_SYMBOL_MAP:
        raise ValueError(f"Unknown broker: {broker}. Valid: {list(MT5_SYMBOL_MAP.keys())}")
    return list(MT5_SYMBOL_MAP[broker].values())


def get_canonical_symbol(mt5_symbol: str) -> str:
    """Strip broker suffix to get canonical name."""
    return mt5_symbol.replace(".x", "")


def get_mt5_symbol(canonical: str, broker: str) -> str:
    """Get broker-specific symbol from canonical name."""
    if broker not in MT5_SYMBOL_MAP:
        raise ValueError(f"Unknown broker: {broker}")
    if canonical not in MT5_SYMBOL_MAP[broker]:
        raise ValueError(f"Symbol {canonical} not available for broker {broker}")
    return MT5_SYMBOL_MAP[broker][canonical]


def is_valid_symbol(symbol: str) -> bool:
    """Check if symbol is in our trained set."""
    canonical = get_canonical_symbol(symbol)
    return canonical in TRAINING_SYMBOLS
