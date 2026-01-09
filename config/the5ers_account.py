# The5ers Account Configuration
# The5ers High Stakes - $5K Account

# Account Enable/Disable Toggle
# BREACHED 2026-01-09 during London/NY overlap - DISABLED
ENABLED = False  # Set to False to disable trading on this account

MT5_LOGIN = 25858994
MT5_PASSWORD = "uylwRMPA~~11"
MT5_SERVER = "FivePercentOnline-Real"
MT5_PATH = r"C:\MT5_HS5K\terminal64.exe"
ACCOUNT_NAME = "The5ers_5K"
ACCOUNT_SIZE = 5000
INITIAL_BALANCE = 5000
FIRM = "THE5ERS"
ACCOUNT_TYPE = "THE5ERS"

# Telegram Alerts
TELEGRAM_TOKEN = "8318370597:AAEnDKHywGj28r63eoVhfJwsevDU1ldWnzk"
TELEGRAM_CHAT_IDS = [7898079111]

# Full Portfolio - All symbols from paper trading (THE5ERS naming conventions)
# ============================================================================

# METALS
METALS_SYMBOLS = ["XAUUSD", "XAGUSD"]

# FOREX - Major pairs and volatile crosses
FOREX_SYMBOLS = [
    "EURUSD",   # Major
    "GBPUSD",   # Volatile major
    "USDJPY",   # Session mover
    "GBPJPY",   # Biggest mover (GBP + JPY volatility)
    "AUDUSD",   # Commodity currency
    "USDCAD",   # Oil correlated
    "USDCHF",   # Safe haven
]

# INDICES
INDICES_SYMBOLS = [
    "NAS100",   # Tech index (NASDAQ)
    "SPX500",   # S&P 500
    "US30",     # Dow Jones
    "UK100",    # FTSE 100
]

# COMMODITIES (THE5ERS uses XTIUSD for WTI crude oil)
COMMODITIES_SYMBOLS = [
    "XTIUSD",   # WTI Crude oil (THE5ERS naming)
]

# US STOCKS (CFD) - check availability on THE5ERS MT5
STOCKS_SYMBOLS = [
    "AAPL",     # Apple
    "NVDA",     # NVIDIA
    "TSLA",     # Tesla
    "MSFT",     # Microsoft
    "AMZN",     # Amazon
    "META",     # Meta
    "JPM",      # JPMorgan
]

# CRYPTO - 24/7 trading
CRYPTO_SYMBOLS = ["BTCUSD", "ETHUSD"]

# Combined symbol lists
SYMBOLS = METALS_SYMBOLS + FOREX_SYMBOLS + INDICES_SYMBOLS + COMMODITIES_SYMBOLS + STOCKS_SYMBOLS
ALL_SYMBOLS = SYMBOLS + CRYPTO_SYMBOLS

TIMEFRAME = "M15"
CRYPTO_TIMEFRAME = "H1"  # Use 1H for crypto (less noise)
SCAN_INTERVAL = 60

# ============================================================================
# THE5ERS COMPLIANCE LIMITS - DO NOT MODIFY
# ============================================================================
# Actual limits (breach = account closure)
MAX_DAILY_LOSS_PCT = 5.0      # 5% daily loss from starting balance/equity (whichever HIGHER)
MAX_TOTAL_DD_PCT = 10.0       # 10% ABSOLUTE/STATIC DD from initial $5K (= $500 max loss EVER)
PROFIT_TARGET_PCT = 8.0       # 8% to pass evaluation

# Guardian limits (stop trading before breach)
GUARDIAN_DAILY_LOSS_PCT = 4.0 # Stop at 4.0% daily loss (1% buffer)
GUARDIAN_TOTAL_DD_PCT = 8.0   # Stop at 8.0% total DD (2% buffer)

# CRITICAL: THE5ERS uses ABSOLUTE/STATIC drawdown from initial balance
# This is DIFFERENT from GFT which uses TRAILING drawdown from equity HWM
DD_TYPE = "ABSOLUTE"  # Never changes reference point - always from initial $5K

# News blackout (stricter than GFT)
NEWS_BLACKOUT_MINUTES = 2     # Block ALL trades +/- 2 min of high-impact news

# Leverage limits by asset class
LEVERAGE = {
    "forex": 30,
    "crypto": 30,
    "indices": 20,
    "commodities": 20,
    "stocks": 5,  # Stock CFDs typically have lower leverage
}

# ============================================================================
# CRYPTO-SPECIFIC PARAMETERS
# ============================================================================
CRYPTO_CONFIG = {
    "max_risk_per_trade_pct": 0.5,    # 0.5% risk per trade (half of forex)
    "max_leverage_usage": 0.5,         # Use max 50% of available leverage
    "atr_stop_multiplier": 2.0,        # Wider stops for volatility
    "atr_target_multiplier": 4.0,      # Larger targets
    "min_confluence_score": 0.70,      # 70% of checks must pass
    "min_rr_ratio": 2.0,               # Minimum 2:1 reward:risk
    "regime_filter": True,             # Skip RANGING_VOLATILE regime
    "mtf_required": True,              # Require 4H + 1H alignment
}

# Prohibited strategies (The5ers rules)
PROHIBITED_STRATEGIES = [
    "martingale",
    "grid",
    "arbitrage",
    "hedging_cross_account"
]

# ============================================================================
# TRADING PARAMETERS
# ============================================================================
MAX_DRAWDOWN_PERCENT = 8.0    # Guardian total DD (same as GUARDIAN_TOTAL_DD_PCT)
DAILY_LOSS_PERCENT = 4.0      # Guardian daily loss (same as GUARDIAN_DAILY_LOSS_PCT)
MAX_POSITIONS = 10            # Match paper trading (22 symbols, need room for diversification)
MAX_CRYPTO_POSITIONS = 2      # Max 2 crypto positions at once
MAX_STOCK_POSITIONS = 3       # Max 3 stock positions at once
MAX_RISK_PER_TRADE = 1.0      # 1% max risk per trade
MAX_CRYPTO_RISK_PER_TRADE = 0.5  # 0.5% max risk for crypto
CONSISTENCY_RULE_PERCENT = 30.0  # No single day > 30% of total profits
DEFAULT_EXECUTION_STYLE = "MARKET"
SLIPPAGE_TOLERANCE = 0.0005
MAX_RETRIES = 3