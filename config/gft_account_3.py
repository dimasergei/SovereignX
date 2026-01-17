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

# Expanded symbol list with asset categories
SYMBOLS = [
    # Tier 1 - Best spreads
    'EURUSD.x', 'US30.x', 'BRENT.x', 'WTI.x', 'USDCAD.x',
    'NZDUSD.x', 'USDJPY.x', 'EURCAD.x', 'AUS200.x',
    # Stocks - tight spreads
    'BA.x', 'NFLX.x', 'KO.x', 'ORCL.x', 'PLTR.x', 'META.x',
    # Tier 2 - acceptable
    'GBPUSD.x', 'AUDUSD.x', 'SPX500.x', 'JAP225.x', 'CADJPY.x',
    'EURGBP.x', 'EURJPY.x', 'MSFT.x', 'AAPL.x', 'NVDA.x',
    # Metals
    'XAGUSD.x', 'XAUUSD.x',
    # Crypto - 24/7 but wide spreads, test carefully
    'BTCUSD.x', 'ETHUSD.x', 'LTCUSD.x', 'SOLUSD.x', 'BCHUSD.x', 'BNBUSD.x',
]
TIMEFRAMES = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1']  # Multi-timeframe analysis
SCAN_INTERVAL = 15      # Scan every 15 seconds during kill zones

# ============================================================================
# ICT SMART MONEY CONCEPTS STRATEGY
# ============================================================================
# Strategy: ICT/TJR Smart Money Concepts (rule-based, no ML)
#
# CORE CONCEPTS:
# - Liquidity sweep (BSL/SSL) + MSS confirmation
# - Entry on FVG or Order Block retest
# - Premium/Discount zone alignment
# - Minimum R:R = 1:2
#
# KILL ZONES (UTC):
# - Asian: 00:00-05:00 (marks range, no trades)
# - London: 08:00-10:00 (primary)
# - NY: 14:30-16:30 (secondary)
#
# FILTERS:
# - Skip Monday Asian, Friday NY
# - Asian range 10-50 pips
# - One trade per symbol per kill zone
STRATEGY = 'multi'
RISK_PER_TRADE = 0.5        # 0.5% risk per trade
MAX_TRADES_PER_SESSION = 1  # One per symbol per kill zone

# ICT Strategy Parameters
MIN_ASIAN_RANGE_PIPS = 10
MAX_ASIAN_RANGE_PIPS = 50
MIN_RR_RATIO = 2.0          # Minimum risk:reward ratio
SWEEP_BUFFER_PIPS = 5       # Buffer beyond liquidity level
FVG_MIN_SIZE_PIPS = 3       # Minimum Fair Value Gap size
EQUAL_HL_TOLERANCE_PIPS = 3 # Tolerance for equal highs/lows detection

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
