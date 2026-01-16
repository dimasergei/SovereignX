# Demo Account Configuration
# Forex.com Canada MT5 Demo - Realistic paper trading with actual broker execution

# Account Enable/Disable Toggle
ENABLED = True  # Set to False to disable trading on this account

# =============================================================================
# MT5 CREDENTIALS - Forex.com Canada Demo
# =============================================================================
MT5_LOGIN = 22127300
MT5_PASSWORD = "04092124Dd$"
MT5_SERVER = "FOREX.comCA-Demo 531"
MT5_PATH = r"C:\Program Files\FOREX.com CA MT5 Terminal\terminal64.exe"

ACCOUNT_NAME = "DEMO_1"
ACCOUNT_SIZE = 50000  # Demo account balance (CAD)
INITIAL_BALANCE = 50000
FIRM = "DEMO"
ACCOUNT_TYPE = "DEMO"  # No prop firm rules - pure demo

# Telegram Alerts (use same bot as other accounts)
TELEGRAM_TOKEN = "8263208731:AAGR7fGUWXZhzRv_p8SQE7X7K8eqowp6Sjg"
TELEGRAM_CHAT_IDS = [7898079111]

# =============================================================================
# SYMBOLS - Forex Only (no suffix for Forex.com Canada)
# =============================================================================
# Forex.com Canada uses "." suffix (e.g., EURUSD.)

# ICT Strategy: Major forex pairs (best liquidity for SMC)
SYMBOLS = ['EURUSD.', 'GBPUSD.', 'USDJPY.', 'EURJPY.', 'GBPJPY.']
TIMEFRAMES = ['M1', 'M5', 'M15', 'H1', 'H4', 'D1']  # Multi-timeframe analysis
SCAN_INTERVAL = 15  # Scan every 15 seconds during kill zones

# ============================================================================
# ICT SMART MONEY CONCEPTS STRATEGY
# ============================================================================
STRATEGY = 'ict'
RISK_PER_TRADE = 1.0            # 1% risk per trade (demo - more aggressive)
MAX_TRADES_PER_SESSION = 1      # One per symbol per kill zone

# ICT Parameters
MIN_ASIAN_RANGE_PIPS = 10
MAX_ASIAN_RANGE_PIPS = 50
MIN_RR_RATIO = 2.0              # Minimum risk:reward ratio
SWEEP_BUFFER_PIPS = 5           # Buffer beyond liquidity level
FVG_MIN_SIZE_PIPS = 3           # Minimum Fair Value Gap size
EQUAL_HL_TOLERANCE_PIPS = 3     # Tolerance for equal highs/lows detection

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
