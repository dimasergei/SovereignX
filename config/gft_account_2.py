# GFT Account 2 Configuration
# GFT Instant GOAT Model - $10K Account

# Account Enable/Disable Toggle
ENABLED = True  # Set to True to enable trading on this account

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
TELEGRAM_TOKEN = "8318370597:AAEnDKHywGj28r63eoVhfJwsevDU1ldWnzk"
TELEGRAM_CHAT_IDS = [7898079111]

# Forex Only - Max leverage (30:1), tightest spreads, best liquidity
SYMBOLS = [
    "EURUSD.x",   # Most liquid, tightest spreads
    "GBPUSD.x",   # Good volatility
    "USDJPY.x",   # Session mover
    "GBPJPY.x",   # Biggest mover (high volatility)
    "AUDUSD.x",   # Commodity currency
    "USDCAD.x",   # Oil correlated
    "USDCHF.x",   # Safe haven
    "EURJPY.x",   # Good trending
    "EURGBP.x",   # Tight range
    "NZDUSD.x",   # Commodity currency
]
TIMEFRAME = "M15"
SCAN_INTERVAL = 60

# ============================================================================
# GFT COMPLIANCE LIMITS - DO NOT MODIFY
# ============================================================================
MAX_DAILY_DD_PCT = 3.0
MAX_TOTAL_DD_PCT = 6.0
MAX_FLOATING_LOSS_PCT = 2.0
MAX_RISK_PER_TRADE_PCT = 2.0
DAILY_PROFIT_CAP = 3000
GUARDIAN_DAILY_DD_PCT = 2.5
GUARDIAN_TOTAL_DD_PCT = 5.0
GUARDIAN_FLOATING_PCT = 1.8
NEWS_BLACKOUT_MINUTES = 5
LEVERAGE = {"forex": 30, "indices": 10, "commodities": 10}

# ============================================================================
# TRADING PARAMETERS
# ============================================================================
MAX_DRAWDOWN_PERCENT = 5.0
DAILY_LOSS_PERCENT = 2.5
MAX_POSITIONS = 3
MAX_RISK_PER_TRADE = 1.5
DEFAULT_EXECUTION_STYLE = "MARKET"
SLIPPAGE_TOLERANCE = 0.001
MAX_RETRIES = 3