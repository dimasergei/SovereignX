# GFT Account 1 Configuration
# GFT Instant GOAT Model - $10K Account

# Account Enable/Disable Toggle
ENABLED = True  # Set to True to enable trading on this account

MT5_LOGIN = 314329147
MT5_PASSWORD = "e#sBIdI0sV"
MT5_SERVER = "GoatFunded-Server"
MT5_PATH = r"C:\MT5_GFT\terminal64.exe"
ACCOUNT_NAME = "GFT_10K_1"
ACCOUNT_SIZE = 10000
INITIAL_BALANCE = 10000
FIRM = "GFT"
ACCOUNT_TYPE = "GFT"

# Telegram Alerts
TELEGRAM_TOKEN = "8263208731:AAGR7fGUWXZhzRv_p8SQE7X7K8eqowp6Sjg"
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
# Actual limits (breach = account closure)
MAX_DAILY_DD_PCT = 3.0        # 3% daily DD limit (from initial balance)
MAX_TOTAL_DD_PCT = 6.0        # 6% total DD limit (TRAILING from equity HWM)
MAX_FLOATING_LOSS_PCT = 2.0   # 2% per position (HARD BREACH - INSTANT CLOSURE!)
MAX_RISK_PER_TRADE_PCT = 2.0  # 2% max risk per trade
DAILY_PROFIT_CAP = 3000       # $3,000 daily profit cap

# Guardian limits (stop trading before breach)
GUARDIAN_DAILY_DD_PCT = 2.5   # Stop at 2.5% daily DD (0.5% buffer)
GUARDIAN_TOTAL_DD_PCT = 5.0   # Stop at 5% total DD (1% buffer)
GUARDIAN_FLOATING_PCT = 1.8   # Close position at 1.8% floating loss (0.2% buffer)

# CRITICAL: GFT uses TRAILING drawdown from equity high-water mark
# HWM moves UP when you profit, so your "cushion" grows with profits
DD_TYPE = "TRAILING"  # Reference point moves up with equity HWM

# News blackout
NEWS_BLACKOUT_MINUTES = 5     # Block trades +/- 5 min of high-impact news

# Trade duration
MIN_TRADE_DURATION_SECONDS = 120  # 2 min minimum - profits deducted if closed earlier!

# Leverage limits
LEVERAGE = {"forex": 30, "indices": 10, "commodities": 10}

# ============================================================================
# TRADING PARAMETERS
# ============================================================================
MAX_DRAWDOWN_PERCENT = 5.0    # Guardian total DD (same as GUARDIAN_TOTAL_DD_PCT)
DAILY_LOSS_PERCENT = 2.5      # Guardian daily DD (same as GUARDIAN_DAILY_DD_PCT)
MAX_POSITIONS = 3
MAX_RISK_PER_TRADE = 1.5      # Conservative (limit is 2%)
DEFAULT_EXECUTION_STYLE = "MARKET"
SLIPPAGE_TOLERANCE = 0.001
MAX_RETRIES = 3