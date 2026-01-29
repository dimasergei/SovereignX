# GFT Account 3 Configuration - Optimized ICT Strategy
# 15 Symbols - Backtested and Optimized Setup

from config.symbols import get_mt5_symbols

# Account Enable/Disable Toggle
ENABLED = True
BROKER = "gft"

MT5_LOGIN = 314329149
MT5_PASSWORD = "YpW2z0@PL#"
MT5_SERVER = "GoatFunded-Server"
MT5_PATH = r"C:\MT5_GFT3\terminal64.exe"
ACCOUNT_NAME = "GFT_10K_3_OPTIMIZED"
ACCOUNT_SIZE = 10000
INITIAL_BALANCE = 10000
FIRM = "GFT"
ACCOUNT_TYPE = "GFT"

# Telegram Alerts
TELEGRAM_TOKEN = "8263208731:AAGR7fGUWXZhzRv_p8SQE7X7K8eqowp6Sjg"
TELEGRAM_CHAT_IDS = [7898079111]

# OPTIMIZED 15-SYMBOL LIST (Backtested Configuration)
SYMBOLS = ['EURJPY.x', 'GBPJPY.x', 'USDJPY.x', 'USDCAD.x', 'US30.x', 'BTCUSD.x', 'SPX500.x', 'AUDUSD.x', 'EURGBP.x', 'CADJPY.x', 'EURCAD.x', 'GBPAUD.x', 'GBPCHF.x', 'GBPCAD.x', 'EURNZD.x']
TIMEFRAMES = ['M15']  # ICT Strategy uses M15 primarily
SCAN_INTERVAL = 15      # Scan every 15 seconds during kill zones

# ============================================================================
# ICT SMART MONEY CONCEPTS STRATEGY - OPTIMIZED
# ============================================================================
STRATEGY = 'ict'
RISK_PER_TRADE = 0.5            # 0.5% risk per trade
MAX_TRADES_PER_SESSION = 1      # One per symbol per kill zone

# ICT Strategy Parameters - Optimized
MIN_ASIAN_RANGE_PIPS = 10
MAX_ASIAN_RANGE_PIPS = 50
MIN_RR_RATIO = 2.0
SWEEP_BUFFER_PIPS = 5
FVG_MIN_SIZE_PIPS = 3
EQUAL_HL_TOLERANCE_PIPS = 3

# ============================================================================
# RISK MANAGEMENT - PROP FIRM COMPLIANT
# ============================================================================
MAX_DAILY_DD_PCT = 5.0          # 5% daily drawdown limit
MAX_TOTAL_DD_PCT = 8.0          # 8% total drawdown limit
MAX_FLOATING_LOSS_PCT = 2.0      # 2% floating loss guardian
MAX_RISK_PER_TRADE_PCT = 0.5     # 0.5% per trade
DAILY_PROFIT_CAP = 1000000       # No daily profit cap
GUARDIAN_DAILY_DD_PCT = 4.0      # 4% guardian trigger
GUARDIAN_TOTAL_DD_PCT = 7.0      # 7% guardian trigger
GUARDIAN_FLOATING_PCT = 1.8      # 1.8% floating loss guardian
NEWS_BLACKOUT_MINUTES = 30       # 30 min news blackout
LEVERAGE = {"forex": 50, "indices": 50, "commodities": 50, "crypto": 50, "metals": 50, "stocks": 50}

# ============================================================================
# TRADING PARAMETERS - OPTIMIZED
# ============================================================================
MAX_DRAWDOWN_PERCENT = 8.0
DAILY_LOSS_PERCENT = 5.0
MAX_POSITIONS = 5                 # Conservative position limit
MAX_RISK_PER_TRADE = 0.5         # 0.5% per trade
DEFAULT_EXECUTION_STYLE = "MARKET"
SLIPPAGE_TOLERANCE = 0.002
MAX_RETRIES = 3

# ============================================================================
# LOGGING AND MONITORING
# ============================================================================
LOG_DIR = "logs/gft3_optimized"
LOG_LEVEL = "INFO"
