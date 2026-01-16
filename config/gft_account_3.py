# GFT Account 3 Configuration
# GFT Instant GOAT Model - $10K Account

from config.symbols import get_mt5_symbols

# Account Enable/Disable Toggle
ENABLED = True  # Set to True to enable trading on this account
BROKER = "gft"

MT5_LOGIN = 314329149
MT5_PASSWORD = "YpW2z0@PL#"
MT5_SERVER = "GoatFunded-Server"
MT5_PATH = r"C:\MT5_GFT3\terminal64.exe"
ACCOUNT_NAME = "GFT_10K_3"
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