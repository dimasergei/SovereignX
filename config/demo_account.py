# Demo Account Configuration
# Forex.com Canada MT5 Demo - Realistic paper trading with actual broker execution

# Account Enable/Disable Toggle
ENABLED = True  # Set to False to disable trading on this account

# =============================================================================
# MT5 CREDENTIALS - Forex.com Canada Demo
# =============================================================================
MT5_LOGIN = 22127300
MT5_PASSWORD = "04092124Dd$"
MT5_SERVER = "Forex.comCA-Demo 531"
MT5_PATH = r"C:\Program Files\FOREX.com CA MT5 Terminal\terminal64.exe"

ACCOUNT_NAME = "DEMO_1"
ACCOUNT_SIZE = 10000  # Demo account balance (adjust to match your demo balance)
INITIAL_BALANCE = 10000
FIRM = "DEMO"
ACCOUNT_TYPE = "DEMO"  # No prop firm rules - pure demo

# Telegram Alerts (use same bot as other accounts)
TELEGRAM_TOKEN = "8318370597:AAEnDKHywGj28r63eoVhfJwsevDU1ldWnzk"
TELEGRAM_CHAT_IDS = [7898079111]

# =============================================================================
# SYMBOLS - Forex Only (no suffix for Forex.com Canada)
# =============================================================================
# Forex.com Canada uses standard naming without suffixes

# Forex Only - Max leverage, tightest spreads, best liquidity
SYMBOLS = [
    "EURUSD",   # Most liquid, tightest spreads
    "GBPUSD",   # Good volatility
    "USDJPY",   # Session mover
    "GBPJPY",   # Biggest mover (high volatility)
    "AUDUSD",   # Commodity currency
    "USDCAD",   # Oil correlated
    "USDCHF",   # Safe haven
    "EURJPY",   # Good trending
    "EURGBP",   # Tight range
    "NZDUSD",   # Commodity currency
]

TIMEFRAME = "M15"
SCAN_INTERVAL = 60

# =============================================================================
# DEMO ACCOUNT COMPLIANCE - Relaxed for testing
# =============================================================================
MAX_DAILY_LOSS_PCT = 10.0     # 10% daily loss limit
MAX_TOTAL_DD_PCT = 20.0       # 20% total DD limit
PROFIT_TARGET_PCT = 100.0     # No profit target

# Guardian settings (emergency close)
GUARDIAN_FLOATING_PCT = 8.0   # Close all at -8% floating
GUARDIAN_DAILY_DD_PCT = 8.0   # Block trading at -8% daily

# =============================================================================
# RISK SETTINGS
# =============================================================================
RISK_PER_TRADE = 1.0          # 1% risk per trade
MAX_POSITIONS = 5             # Max concurrent positions
MAX_DAILY_TRADES = 20         # Max trades per day
MAX_CORRELATION = 0.70        # Max correlation between positions

# Position sizing
USE_KELLY = True              # Use Kelly criterion for position sizing
KELLY_FRACTION = 0.25         # Use 25% of Kelly (conservative)
