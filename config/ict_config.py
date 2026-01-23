"""
ICT Strategy Configuration - Clean, Minimal Settings.

Single strategy. Proven edge. No complexity.
"""

from datetime import time
from typing import Dict, List

# =============================================================================
# MT5 CONNECTION (Reuse GFT Account 2)
# =============================================================================

MT5_LOGIN = 314329148
MT5_PASSWORD = "4yWrZf#Chq"
MT5_SERVER = "GoatFunded-Server"
MT5_PATH = r"C:\MT5_GFT2\terminal64.exe"
ACCOUNT_NAME = "ICT_BOT"

# =============================================================================
# SYMBOLS - Only proven pairs from validation
# =============================================================================

SYMBOLS = ['EURUSD.x', 'GBPUSD.x', 'XAUUSD.x']

# Symbol-specific settings
SYMBOL_CONFIG = {
    'EURUSD.x': {
        'pip_value': 0.0001,
        'spread_pips': 1.0,
        'min_asian_range': 10,
        'max_asian_range': 50,
        'sweep_buffer': 3,
        'fvg_min_size': 2,
        'displacement_min': 10,
    },
    'GBPUSD.x': {
        'pip_value': 0.0001,
        'spread_pips': 1.5,
        'min_asian_range': 12,
        'max_asian_range': 60,
        'sweep_buffer': 4,
        'fvg_min_size': 2,
        'displacement_min': 12,
    },
    'XAUUSD.x': {
        'pip_value': 0.1,  # Gold: 1 pip = $0.10
        'spread_pips': 3.0,
        'min_asian_range': 50,
        'max_asian_range': 300,
        'sweep_buffer': 10,
        'fvg_min_size': 10,
        'displacement_min': 30,
    },
}

# =============================================================================
# TIMEFRAMES
# =============================================================================

ENTRY_TIMEFRAME = 'M15'  # Entry decisions
HTF_BIAS_TIMEFRAMES = ['H1', 'H4']  # Higher timeframe bias

# =============================================================================
# KILL ZONES (UTC)
# =============================================================================

ASIAN_SESSION = {
    'start': time(0, 0),   # 00:00 UTC
    'end': time(5, 0),     # 05:00 UTC
    'trading': False,      # Mark range, no trades
}

LONDON_KILLZONE = {
    'start': time(8, 0),   # 08:00 UTC
    'end': time(10, 0),    # 10:00 UTC
    'trading': True,
}

NY_KILLZONE = {
    'start': time(14, 30),  # 14:30 UTC
    'end': time(16, 30),    # 16:30 UTC
    'trading': True,
}

# Skip rules (disabled to match backtest)
SKIP_MONDAY_ASIAN = False  # Trade London after Monday Asian
SKIP_FRIDAY_NY = False     # Trade NY on Friday

# =============================================================================
# RISK MANAGEMENT
# =============================================================================

RISK_PER_TRADE = 0.5       # 0.5% account risk per trade
MAX_TRADES_PER_SESSION = 1 # One trade per symbol per kill zone
MIN_RR_RATIO = 2.0         # Minimum risk:reward ratio

# Prop firm limits
MAX_DAILY_DD_PCT = 4.0     # Stop trading if daily DD > 4%
MAX_TOTAL_DD_PCT = 8.0     # Stop trading if total DD > 8%

# =============================================================================
# ICT STRATEGY PARAMETERS
# =============================================================================

# Asian range filter
MIN_ASIAN_RANGE_PIPS = 10  # Default, overridden by symbol config
MAX_ASIAN_RANGE_PIPS = 50

# Swing detection
SWING_LOOKBACK = 5         # Bars to confirm swing high/low

# Displacement (strong move after sweep)
DISPLACEMENT_MIN_PIPS = 10
DISPLACEMENT_MIN_CANDLES = 2  # At least 2 candles in direction

# Entry zones
FVG_MIN_SIZE_PIPS = 2      # Minimum FVG gap size
FVG_LOOKBACK = 15          # Bars to search for FVG
OB_LOOKBACK = 10           # Bars to search for Order Block

# Order management
LIMIT_ORDER_EXPIRY_BARS = 48  # Cancel limit if not filled in 12 hours (M15)
MAX_HOLD_BARS = 200           # Max bars in trade before timeout

# =============================================================================
# TELEGRAM NOTIFICATIONS
# =============================================================================

TELEGRAM_ENABLED = True
TELEGRAM_TOKEN = "8263208731:AAGR7fGUWXZhzRv_p8SQE7X7K8eqowp6Sjg"
TELEGRAM_CHAT_IDS = [7898079111]

# Notification types
NOTIFY_SIGNALS = True      # New signal detected
NOTIFY_ORDERS = True       # Limit order placed/filled/cancelled
NOTIFY_TRADES = True       # Trade opened/closed
NOTIFY_DAILY_SUMMARY = True

# =============================================================================
# LOGGING
# =============================================================================

LOG_DIR = 'logs/ict_bot'
LOG_LEVEL = 'INFO'
LOG_TRADES = True
LOG_SIGNALS = True

# =============================================================================
# SCAN INTERVAL
# =============================================================================

SCAN_INTERVAL_SECONDS = 30  # Check for signals every 30 seconds during kill zones
SLEEP_OUTSIDE_KILLZONE = 60  # Sleep longer outside kill zones
