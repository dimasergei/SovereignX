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
MT5_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"

ACCOUNT_NAME = "DEMO_1"
ACCOUNT_SIZE = 10000  # Demo account balance (adjust to match your demo balance)
INITIAL_BALANCE = 10000
FIRM = "DEMO"
ACCOUNT_TYPE = "DEMO"  # No prop firm rules - pure demo

# Telegram Alerts (use same bot as other accounts)
TELEGRAM_TOKEN = "8318370597:AAEnDKHywGj28r63eoVhfJwsevDU1ldWnzk"
TELEGRAM_CHAT_IDS = [7898079111]

# =============================================================================
# SYMBOLS - Forex.com Canada naming conventions
# =============================================================================
# Forex.com typically uses standard naming without suffixes
# Verify in your MT5 Market Watch and adjust if needed

# METALS
METALS_SYMBOLS = ["XAUUSD", "XAGUSD"]

# FOREX - Major pairs
FOREX_SYMBOLS = [
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "GBPJPY",
    "AUDUSD",
    "USDCAD",
    "USDCHF",
]

# INDICES (Forex.com naming - verify in Market Watch)
# Common: US500, US30, USTEC, or SPX500, NAS100
INDICES_SYMBOLS = [
    "US500",    # S&P 500
    "US30",     # Dow Jones
    "USTEC",    # NASDAQ 100
]

# COMMODITIES
COMMODITIES_SYMBOLS = [
    "USOIL",    # WTI Crude oil (Forex.com may use USOIL or XTIUSD)
]

# CRYPTO (if available on Forex.com CA)
CRYPTO_SYMBOLS = ["BTCUSD", "ETHUSD"]

# Combined
SYMBOLS = METALS_SYMBOLS + FOREX_SYMBOLS + INDICES_SYMBOLS + COMMODITIES_SYMBOLS
ALL_SYMBOLS = SYMBOLS + CRYPTO_SYMBOLS

TIMEFRAME = "M15"
CRYPTO_TIMEFRAME = "H1"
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
