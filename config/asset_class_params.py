"""
Asset-Class-Specific Trading Parameters

Research shows each asset class requires significantly different parameters:
- Crypto: 20% trailing, RSI(5) momentum, ADX >30 trending
- Forex: 5% trailing, RSI(9) 50-level momentum, ADX >25 trending
- Metals: 8% trailing, RSI(14) contextual, ADX ceiling at 60
- Indices (US500/US30): 3.5% trailing, RSI(2) mean reversion, 3x ATR stops
- Indices (NAS100): 3.5% trailing, RSI(14) momentum, 1.5x ATR stops
"""

from typing import Dict, Tuple, Optional
from datetime import datetime

# =============================================================================
# ASSET CLASS PARAMETERS
# =============================================================================

ASSET_CLASS_PARAMS = {
    'crypto': {
        # ADX Settings
        'adx_period': 14,
        'adx_ranging_threshold': 20,      # Below this = ranging market
        'adx_trending_threshold': 30,     # Above this = trending market
        'adx_ceiling': None,              # No ceiling for crypto

        # RSI Settings
        'rsi_period': 5,
        'rsi_strategy': 'momentum',       # Use momentum-based signals
        'rsi_oversold': 30,
        'rsi_overbought': 70,

        # ATR / Stop Loss
        'atr_period': 14,
        'atr_stop_multiplier': 2.0,
        'trailing_stop_pct': 0.20,        # 20%

        # Session Filter (UTC)
        'session_primary_start': (9, 0),   # 09:00 UTC
        'session_primary_end': (13, 0),    # 13:00 UTC
        'session_secondary_start': None,
        'session_secondary_end': None,
        'session_blackout_start': None,
        'session_blackout_end': None,

        # Position Sizing
        'position_size_multiplier': 1.0,
    },

    'forex': {
        # ADX Settings
        'adx_period': 14,
        'adx_ranging_threshold': 20,
        'adx_trending_threshold': 25,     # LOWER than crypto (25 vs 30)
        'adx_ceiling': None,

        # RSI Settings - CRITICAL CHANGE: Use 50-level momentum
        'rsi_period': 9,                  # Different from crypto
        'rsi_strategy': 'momentum_50',    # Cross above 50 = bullish, below = bearish
        'rsi_momentum_level': 50,         # The key level for momentum
        'rsi_oversold': 30,               # Still used for extreme readings
        'rsi_overbought': 70,

        # ATR / Stop Loss
        'atr_period': 14,
        'atr_stop_multiplier': 2.0,
        'trailing_stop_pct': 0.05,        # 5% - MUCH tighter than crypto

        # Session Filter (UTC) - London + NY
        'session_primary_start': (7, 0),   # 07:00 UTC
        'session_primary_end': (17, 0),    # 17:00 UTC
        'session_secondary_start': None,
        'session_secondary_end': None,
        'session_blackout_start': (21, 0), # Avoid 21:00-00:00 UTC
        'session_blackout_end': (0, 0),

        # Position Sizing
        'position_size_multiplier': 1.0,
    },

    'metals': {
        # ADX Settings - UNIQUE: Has ceiling filter
        'adx_period': 14,
        'adx_ranging_threshold': 20,
        'adx_trending_threshold': 25,
        'adx_ceiling': 60,                # FILTER OUT trades when ADX > 60

        # RSI Settings - Tighter thresholds
        'rsi_period': 14,                 # Standard period for metals
        'rsi_strategy': 'contextual',     # Momentum in trends, MR in ranges
        'rsi_oversold': 35,               # TIGHTER than standard 30
        'rsi_overbought': 65,             # TIGHTER than standard 70

        # ATR / Stop Loss - Gold vs Silver differ
        'atr_period': 14,
        'atr_stop_multiplier': 2.0,       # Gold default
        'trailing_stop_pct': 0.08,        # 8%

        # Session Filter (UTC) - London-NY overlap focus
        'session_primary_start': (13, 0),  # 13:00 UTC
        'session_primary_end': (17, 0),    # 17:00 UTC
        'session_secondary_start': (7, 0), # 07:00 UTC (London open)
        'session_secondary_end': (10, 0),  # 10:00 UTC
        'session_blackout_start': (21, 0), # Dead zone
        'session_blackout_end': (23, 0),

        # Position Sizing
        'position_size_multiplier': 1.0,
    },

    'indices_mean_reversion': {
        # FOR US500 AND US30 - Mean Reversion Strategy
        # ADX Settings
        'adx_period': 14,
        'adx_ranging_threshold': 20,
        'adx_trending_threshold': 25,
        'adx_ceiling': None,

        # RSI Settings - CRITICAL: RSI(2) Mean Reversion
        'rsi_period': 2,                  # RSI(2) - very short!
        'rsi_strategy': 'mean_reversion', # Buy oversold, sell overbought
        'rsi_entry_threshold': 10,        # Buy when RSI(2) < 10
        'rsi_exit_threshold': 65,         # Exit when RSI(2) > 65
        'trend_filter': True,             # Only trade above 200 SMA
        'trend_filter_period': 200,

        # ATR / Stop Loss - WIDER for mean reversion
        'atr_period': 14,
        'atr_stop_multiplier': 3.0,       # Wider stops for mean reversion
        'use_time_based_exit': True,      # Exit after N bars if no signal
        'max_holding_bars': 5,            # Connors research: exit after 5 bars
        'trailing_stop_pct': 0.035,       # 3.5%

        # Session Filter (UTC) - Two specific windows
        'session_primary_start': (14, 30),  # 14:30 UTC (US market open)
        'session_primary_end': (16, 0),     # 16:00 UTC
        'session_secondary_start': (20, 0), # 20:00 UTC (power hour)
        'session_secondary_end': (21, 0),   # 21:00 UTC
        'session_blackout_start': (16, 30), # Midday lull
        'session_blackout_end': (19, 0),

        # Position Sizing
        'position_size_multiplier': 1.0,
    },

    'indices_trend': {
        # FOR NAS100 - Trend Following Strategy
        # ADX Settings
        'adx_period': 14,
        'adx_ranging_threshold': 20,
        'adx_trending_threshold': 25,
        'adx_ceiling': None,

        # RSI Settings - Standard momentum for NAS100
        'rsi_period': 14,
        'rsi_strategy': 'momentum',
        'rsi_oversold': 30,
        'rsi_overbought': 70,
        'trend_filter': True,
        'trend_filter_period': 50,        # 50 EMA for faster trend detection

        # ATR / Stop Loss - Tighter for trend following
        'atr_period': 14,
        'atr_stop_multiplier': 1.5,       # Tighter for volatile NAS
        'trailing_stop_pct': 0.035,       # 3.5%

        # Session Filter (UTC) - Same windows as other indices
        'session_primary_start': (14, 30),
        'session_primary_end': (16, 0),
        'session_secondary_start': (20, 0),
        'session_secondary_end': (21, 0),
        'session_blackout_start': (16, 30),
        'session_blackout_end': (19, 0),

        # Position Sizing - Reduced due to higher volatility
        'position_size_multiplier': 0.75,  # NAS100 = 75%
    },
}

# =============================================================================
# SYMBOL TO ASSET CLASS MAPPING
# =============================================================================

SYMBOL_TO_ASSET_CLASS = {
    # Crypto
    'BTCUSD': 'crypto', 'BTCUSD.r': 'crypto', 'BTCUSD.x': 'crypto',
    'ETHUSD': 'crypto', 'ETHUSD.r': 'crypto', 'ETHUSD.x': 'crypto',
    'LTCUSD': 'crypto', 'LTCUSD.r': 'crypto', 'LTCUSD.x': 'crypto',
    'SOLUSD': 'crypto', 'SOLUSD.r': 'crypto', 'SOLUSD.x': 'crypto',
    'BCHUSD': 'crypto', 'BCHUSD.r': 'crypto', 'BCHUSD.x': 'crypto',
    'BNBUSD': 'crypto', 'BNBUSD.r': 'crypto', 'BNBUSD.x': 'crypto',

    # Forex Majors
    'EURUSD': 'forex', 'EURUSD.r': 'forex', 'EURUSD.x': 'forex',
    'GBPUSD': 'forex', 'GBPUSD.r': 'forex', 'GBPUSD.x': 'forex',
    'USDJPY': 'forex', 'USDJPY.r': 'forex', 'USDJPY.x': 'forex',
    'AUDUSD': 'forex', 'AUDUSD.r': 'forex', 'AUDUSD.x': 'forex',
    'NZDUSD': 'forex', 'NZDUSD.r': 'forex', 'NZDUSD.x': 'forex',
    'USDCAD': 'forex', 'USDCAD.r': 'forex', 'USDCAD.x': 'forex',
    'USDCHF': 'forex', 'USDCHF.r': 'forex', 'USDCHF.x': 'forex',

    # Forex Crosses
    'EURJPY': 'forex', 'EURJPY.r': 'forex', 'EURJPY.x': 'forex',
    'GBPJPY': 'forex', 'GBPJPY.r': 'forex', 'GBPJPY.x': 'forex',
    'EURGBP': 'forex', 'EURGBP.r': 'forex', 'EURGBP.x': 'forex',
    'AUDJPY': 'forex', 'AUDJPY.r': 'forex', 'AUDJPY.x': 'forex',

    # Metals
    'XAUUSD': 'metals', 'XAUUSD.r': 'metals', 'XAUUSD.x': 'metals',
    'XAGUSD': 'metals', 'XAGUSD.r': 'metals', 'XAGUSD.x': 'metals',

    # Indices - SPLIT BY STRATEGY TYPE
    'US500': 'indices_mean_reversion', 'US500.r': 'indices_mean_reversion', 'US500.x': 'indices_mean_reversion',
    'US30': 'indices_mean_reversion', 'US30.r': 'indices_mean_reversion', 'US30.x': 'indices_mean_reversion',
    'NAS100': 'indices_trend', 'NAS100.r': 'indices_trend', 'NAS100.x': 'indices_trend',
}

# =============================================================================
# PAIR-SPECIFIC OVERRIDES
# =============================================================================

# Pair-specific ATR multiplier overrides
PAIR_ATR_MULTIPLIERS = {
    'GBPJPY': 2.5, 'GBPJPY.r': 2.5, 'GBPJPY.x': 2.5,    # "The Beast" - needs wider stops
    'EURJPY': 2.0, 'EURJPY.r': 2.0, 'EURJPY.x': 2.0,    # Cross pair - slightly wider
    'XAGUSD': 3.0, 'XAGUSD.r': 3.0, 'XAGUSD.x': 3.0,    # Silver much more volatile than gold
}

# Pair-specific position size adjustments
PAIR_POSITION_MULTIPLIERS = {
    'GBPJPY': 0.5, 'GBPJPY.r': 0.5, 'GBPJPY.x': 0.5,    # High volatility - reduce 50%
    'EURJPY': 0.8, 'EURJPY.r': 0.8, 'EURJPY.x': 0.8,    # Moderate volatility - reduce 20%
    'XAGUSD': 0.5, 'XAGUSD.r': 0.5, 'XAGUSD.x': 0.5,    # Silver much more volatile than gold
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_asset_class(symbol: str) -> str:
    """Get asset class for a symbol."""
    base_symbol = symbol.upper()
    return SYMBOL_TO_ASSET_CLASS.get(base_symbol, 'forex')  # Default to forex if unknown


def get_params(symbol: str) -> dict:
    """Get all parameters for a symbol based on its asset class."""
    asset_class = get_asset_class(symbol)
    return ASSET_CLASS_PARAMS[asset_class].copy()


def get_adx_params(symbol: str) -> Tuple[int, int, int, Optional[int]]:
    """
    Get ADX parameters: (period, ranging_threshold, trending_threshold, ceiling)
    """
    params = get_params(symbol)
    return (
        params['adx_period'],
        params['adx_ranging_threshold'],
        params['adx_trending_threshold'],
        params.get('adx_ceiling')  # May be None
    )


def get_rsi_params(symbol: str) -> dict:
    """Get RSI parameters for a symbol."""
    params = get_params(symbol)
    return {
        'period': params['rsi_period'],
        'strategy': params['rsi_strategy'],
        'oversold': params.get('rsi_oversold', 30),
        'overbought': params.get('rsi_overbought', 70),
        'momentum_level': params.get('rsi_momentum_level', 50),
        'entry_threshold': params.get('rsi_entry_threshold'),
        'exit_threshold': params.get('rsi_exit_threshold'),
    }


def get_atr_multiplier(symbol: str) -> float:
    """Get ATR stop loss multiplier for a symbol."""
    base_symbol = symbol.upper()

    # Check for pair-specific override first
    if base_symbol in PAIR_ATR_MULTIPLIERS:
        return PAIR_ATR_MULTIPLIERS[base_symbol]

    # Fall back to asset class default
    params = get_params(symbol)
    return params.get('atr_stop_multiplier', 2.0)


def get_trailing_stop_pct(symbol: str) -> float:
    """Get trailing stop percentage for a symbol."""
    params = get_params(symbol)
    return params['trailing_stop_pct']


def get_position_size_multiplier(symbol: str) -> float:
    """Get position size multiplier for a symbol."""
    params = get_params(symbol)
    base_multiplier = params.get('position_size_multiplier', 1.0)

    # Apply pair-specific adjustment
    pair_multiplier = PAIR_POSITION_MULTIPLIERS.get(symbol.upper(), 1.0)

    return base_multiplier * pair_multiplier


def is_in_trading_session(symbol: str, current_time_utc: datetime) -> bool:
    """Check if current time is within allowed trading session for this symbol."""
    params = get_params(symbol)

    hour = current_time_utc.hour
    minute = current_time_utc.minute
    current_minutes = hour * 60 + minute

    # Check blackout first
    blackout_start = params.get('session_blackout_start')
    blackout_end = params.get('session_blackout_end')
    if blackout_start and blackout_end:
        blackout_start_mins = blackout_start[0] * 60 + blackout_start[1]
        blackout_end_mins = blackout_end[0] * 60 + blackout_end[1]

        # Handle overnight blackout (e.g., 21:00 - 00:00)
        if blackout_start_mins > blackout_end_mins:
            if current_minutes >= blackout_start_mins or current_minutes < blackout_end_mins:
                return False
        else:
            if blackout_start_mins <= current_minutes < blackout_end_mins:
                return False

    # Check primary session
    primary_start = params.get('session_primary_start')
    primary_end = params.get('session_primary_end')
    if primary_start and primary_end:
        start_mins = primary_start[0] * 60 + primary_start[1]
        end_mins = primary_end[0] * 60 + primary_end[1]
        if start_mins <= current_minutes < end_mins:
            return True

    # Check secondary session
    secondary_start = params.get('session_secondary_start')
    secondary_end = params.get('session_secondary_end')
    if secondary_start and secondary_end:
        start_mins = secondary_start[0] * 60 + secondary_start[1]
        end_mins = secondary_end[0] * 60 + secondary_end[1]
        if start_mins <= current_minutes < end_mins:
            return True

    # If no sessions defined, allow trading
    if not primary_start and not secondary_start:
        return True

    return False


def should_use_mean_reversion(symbol: str) -> bool:
    """Check if symbol should use mean reversion strategy."""
    params = get_params(symbol)
    return params.get('rsi_strategy') == 'mean_reversion'


def should_use_trend_filter(symbol: str) -> Tuple[bool, Optional[int]]:
    """Check if symbol needs trend filter (e.g., 200 SMA for indices)."""
    params = get_params(symbol)
    if params.get('trend_filter'):
        return True, params.get('trend_filter_period', 200)
    return False, None


def get_max_holding_bars(symbol: str) -> Optional[int]:
    """Get max holding bars for time-based exit (indices mean reversion)."""
    params = get_params(symbol)
    if params.get('use_time_based_exit'):
        return params.get('max_holding_bars', 5)
    return None


def has_adx_ceiling(symbol: str) -> Tuple[bool, Optional[int]]:
    """Check if symbol has ADX ceiling filter (metals)."""
    params = get_params(symbol)
    ceiling = params.get('adx_ceiling')
    return (ceiling is not None, ceiling)
