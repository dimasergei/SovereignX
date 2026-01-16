# GFT Account 1 Configuration
# GFT Instant GOAT Model - $10K Account

from config.symbols import get_mt5_symbols

# Account Enable/Disable Toggle
ENABLED = True  # Set to True to enable trading on this account
BROKER = "gft"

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

# ICT Strategy: Major forex pairs (best liquidity for SMC)
SYMBOLS = ['EURUSD.x', 'GBPUSD.x', 'USDJPY.x', 'EURJPY.x', 'GBPJPY.x']
TIMEFRAMES = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1']  # Multi-timeframe analysis
SCAN_INTERVAL = 15  # Scan every 15 seconds during kill zones

# ============================================================================
# ICT SMART MONEY CONCEPTS STRATEGY
# ============================================================================
STRATEGY = 'ict'
RISK_PER_TRADE = 0.5            # 0.5% risk per trade
MAX_TRADES_PER_SESSION = 1      # One per symbol per kill zone

# ICT Parameters
MIN_ASIAN_RANGE_PIPS = 10
MAX_ASIAN_RANGE_PIPS = 50
MIN_RR_RATIO = 2.0              # Minimum risk:reward ratio
SWEEP_BUFFER_PIPS = 5           # Buffer beyond liquidity level
FVG_MIN_SIZE_PIPS = 3           # Minimum Fair Value Gap size
EQUAL_HL_TOLERANCE_PIPS = 3     # Tolerance for equal highs/lows detection

# Kill Zones (UTC) - reference only, hardcoded in strategy
# ASIAN_START = '00:00'
# ASIAN_END = '05:00'
# LONDON_START = '08:00'
# LONDON_END = '10:00'
# NY_START = '14:30'
# NY_END = '16:30'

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