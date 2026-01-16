# GFT Account 2 Configuration
# GFT Instant GOAT Model - $10K Account

from config.symbols import get_mt5_symbols

# Account Enable/Disable Toggle
ENABLED = True  # Set to True to enable trading on this account
BROKER = "gft"

MT5_LOGIN = 314329148
MT5_PASSWORD = "4yWrZf#Chq"
MT5_SERVER = "GoatFunded-Server"
MT5_PATH = r"C:\MT5_GFT2\terminal64.exe"
ACCOUNT_NAME = "GFT_10K_2"
ACCOUNT_SIZE = 10000
INITIAL_BALANCE = 10000
FIRM = "GFT"
ACCOUNT_TYPE = "GFT"

# Telegram Alerts
TELEGRAM_TOKEN = "8263208731:AAGR7fGUWXZhzRv_p8SQE7X7K8eqowp6Sjg"
TELEGRAM_CHAT_IDS = [7898079111]

# London Breakout: Major forex pairs only (best for range breakout)
SYMBOLS = ['EURUSD.x', 'GBPUSD.x', 'USDJPY.x', 'EURJPY.x', 'GBPJPY.x']
TIMEFRAME = "M5"        # M5 bars for Asian range calculation
SCAN_INTERVAL = 30      # Scan every 30 seconds during entry window

# ============================================================================
# LONDON BREAKOUT STRATEGY
# ============================================================================
# Strategy: London Breakout (rule-based, no ML)
# - Asian session: 00:00-07:00 UTC (range calculation)
# - Entry window: 07:00-10:00 UTC (London open)
# - Time stop: 17:00 UTC (close all positions)
# - Skip Monday and Friday
STRATEGY = 'london_breakout'
RISK_PER_TRADE = 0.5        # 0.5% risk per trade
MAX_TRADES_PER_DAY = 5      # One per symbol (5 symbols)

# ============================================================================
# GFT COMPLIANCE LIMITS - DISABLED FOR CLEAN MODEL TESTING
# ============================================================================
# CLEAN TESTING MODE: All filters disabled except model confidence >= 60%
MAX_DAILY_DD_PCT = 100.0        # DISABLED
MAX_TOTAL_DD_PCT = 100.0        # DISABLED
MAX_FLOATING_LOSS_PCT = 100.0   # DISABLED
MAX_RISK_PER_TRADE_PCT = 100.0  # DISABLED
DAILY_PROFIT_CAP = 1000000      # DISABLED
GUARDIAN_DAILY_DD_PCT = 100.0   # DISABLED
GUARDIAN_TOTAL_DD_PCT = 100.0   # DISABLED
GUARDIAN_FLOATING_PCT = 100.0   # DISABLED
NEWS_BLACKOUT_MINUTES = 0       # DISABLED
LEVERAGE = {"forex": 30, "indices": 10, "commodities": 10}

# ============================================================================
# TRADING PARAMETERS - CLEAN TESTING MODE
# ============================================================================
MAX_DRAWDOWN_PERCENT = 100.0    # DISABLED
DAILY_LOSS_PERCENT = 100.0      # DISABLED
MAX_POSITIONS = 10              # Allow many positions
MAX_RISK_PER_TRADE = 0.1        # Fixed 0.1% per trade ($10)
DEFAULT_EXECUTION_STYLE = "MARKET"
SLIPPAGE_TOLERANCE = 0.001
MAX_RETRIES = 3