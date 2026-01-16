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

# Forex + Metals - Only symbols in training set (10 symbols from Dukascopy)
SYMBOLS = get_mt5_symbols("gft")
# Results in: ["EURUSD.x", "USDJPY.x", "GBPUSD.x", "USDCHF.x", "AUDUSD.x",
#              "USDCAD.x", "EURJPY.x", "GBPJPY.x", "XAUUSD.x", "XAGUSD.x"]
TIMEFRAME = "M5"        # Scalping: M5 signals
SCAN_INTERVAL = 15      # Scalping: scan every 15 seconds

# ============================================================================
# SCALPING PARAMETERS
# ============================================================================
SCALP_TP_PIPS = {
    'forex': 15,      # 15 pips for forex pairs
    'XAUUSD': 300,    # 300 points ($3.00) for gold
    'XAGUSD': 50,     # 50 points for silver
}
SCALP_SL_PIPS = {
    'forex': 10,      # 10 pips for forex pairs
    'XAUUSD': 200,    # 200 points ($2.00) for gold
    'XAGUSD': 30,     # 30 points for silver
}
MAX_HOLD_MINUTES = 60   # Close position after 60 minutes if still open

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