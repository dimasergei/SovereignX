# Demo Account Configuration
# MT5 Demo Account for realistic paper trading with actual broker execution

# Account Enable/Disable Toggle
ENABLED = True  # Set to False to disable trading on this account

# =============================================================================
# MT5 CREDENTIALS - FILL IN YOUR DEMO ACCOUNT DETAILS
# =============================================================================
MT5_LOGIN = 0  # Your demo account number (e.g., 51234567)
MT5_PASSWORD = ""  # Your demo account password
MT5_SERVER = ""  # Server name (e.g., "ICMarketsSC-Demo", "Pepperstone-Demo")
MT5_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"  # Path to MT5 terminal

ACCOUNT_NAME = "DEMO_1"
ACCOUNT_SIZE = 10000  # Demo account balance
INITIAL_BALANCE = 10000
FIRM = "DEMO"
ACCOUNT_TYPE = "DEMO"  # No prop firm rules - pure demo

# Telegram Alerts (use same bot as other accounts)
TELEGRAM_TOKEN = "8318370597:AAEnDKHywGj28r63eoVhfJwsevDU1ldWnzk"
TELEGRAM_CHAT_IDS = [7898079111]

# =============================================================================
# SYMBOLS - Adjust based on your broker's symbol naming
# =============================================================================
# Check your broker's Market Watch for exact symbol names
# Common variations: EURUSD, EURUSD.i, EURUSDm, EUR/USD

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

# INDICES (naming varies by broker)
# IC Markets: US500, US30, USTEC
# Others: SPX500, NAS100, US30
INDICES_SYMBOLS = [
    "US500",    # S&P 500
    "US30",     # Dow Jones
    "USTEC",    # NASDAQ
]

# COMMODITIES
COMMODITIES_SYMBOLS = [
    "XTIUSD",   # WTI Crude oil (some brokers: USOIL, WTI, CL)
]

# CRYPTO (if available)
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
# No real risk, so use relaxed limits for testing strategies
MAX_DAILY_LOSS_PCT = 10.0     # 10% daily loss limit
MAX_TOTAL_DD_PCT = 20.0       # 20% total DD limit
PROFIT_TARGET_PCT = 100.0     # No profit target

# Guardian settings (emergency close)
GUARDIAN_FLOATING_PCT = 8.0   # Close all at -8% floating
GUARDIAN_DAILY_DD_PCT = 8.0   # Block trading at -8% daily

# =============================================================================
# RISK SETTINGS - Adjust for testing
# =============================================================================
RISK_PER_TRADE = 1.0          # 1% risk per trade
MAX_POSITIONS = 5             # Max concurrent positions
MAX_DAILY_TRADES = 20         # Max trades per day
MAX_CORRELATION = 0.70        # Max correlation between positions

# Position sizing
USE_KELLY = True              # Use Kelly criterion for position sizing
KELLY_FRACTION = 0.25         # Use 25% of Kelly (conservative)
