"""
Research-Based Trading Constants
Sources: QuantifiedStrategies, Kaiko Research, Amberdata, Gate.io 2025 Study
Last Updated: 2026-01-17
"""

# =============================================================================
# ADX SETTINGS (Research: crypto needs higher thresholds due to baseline volatility)
# =============================================================================
ADX_PERIOD = 10  # Shortened from 14 for faster response in crypto

# Regime thresholds
ADX_RANGING_MAX = 20      # Below this = true ranging market (safe for mean reversion)
ADX_TRENDING_MIN = 30     # Above this = confirmed trend (safe for momentum)
ADX_STRONG_TREND = 45     # Above this = very strong trend
# Note: 20-30 is "dead zone" - avoid trading, market is transitioning

# =============================================================================
# RSI SETTINGS (CRITICAL: Use as MOMENTUM indicator, NOT mean reversion)
# Research: RSI(5) momentum achieved 122% CAGR vs 101% for buy-and-hold
# =============================================================================
RSI_PERIOD = 5            # Shortened from 14 for crypto momentum
RSI_MOMENTUM_LEVEL = 50   # Buy above 50, sell below 50 (NOT 30/70)

# Legacy mean reversion thresholds (use only as secondary confirmation)
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70

# =============================================================================
# BOLLINGER BANDS (Research: 10-period SMA = 55% win rate vs 47% for 20-period)
# =============================================================================
BB_PERIOD = 10            # Shortened from 20
BB_STD_DEV = 2.0          # Keep standard

# =============================================================================
# EMA STRUCTURE (Research: 8/21/55 optimal for day trading)
# =============================================================================
EMA_FAST = 8
EMA_MEDIUM = 21
EMA_SLOW = 55
EMA_TREND = 200           # Long-term trend filter

# =============================================================================
# ATR & STOP LOSS (Research: 2-2.5x ATR with trailing stops)
# =============================================================================
ATR_PERIOD = 14

# ATR multipliers by strategy
ATR_MULT_RANGE = 1.5      # Tighter for mean reversion
ATR_MULT_MOMENTUM = 2.0   # Standard for day trading
ATR_MULT_TREND = 2.5      # Wider for trend following

# Trailing stop (Research: 20% trailing outperforms fixed by 27%)
TRAILING_STOP_ENABLED = True
TRAILING_STOP_PERCENT = 0.20  # 20% from peak

# =============================================================================
# RISK/REWARD RATIOS (Research-validated by strategy type)
# =============================================================================
RR_RATIO_RANGE = 1.5      # Mean reversion: 1:1.5 (needs 40%+ win rate)
RR_RATIO_MOMENTUM = 2.0   # Momentum: 1:2 (needs 33%+ win rate)
RR_RATIO_TREND = 2.5      # Trend following: 1:2.5 (needs 29%+ win rate)

# =============================================================================
# RANGE TRADING VALIDATION (Research: 3+ touches, proper width)
# =============================================================================
RANGE_LOOKBACK_BARS = 50          # Bars to calculate range
RANGE_TREND_FILTER_BARS = 200     # Long-term trend context
RANGE_MIN_TOUCHES = 3             # Minimum S/R touches to confirm valid range
RANGE_ENTRY_PERCENTILE = 0.15     # Enter in lower/upper 15% (tightened from 20%)
RANGE_MIN_WIDTH_ATR_MULT = 1.5    # Minimum range width = 1.5x ATR
RANGE_MAX_HOLD_HOURS = 72         # Exit after 3 days max (research optimal)

# =============================================================================
# VOLUME CONFIRMATION (Research: 22% accuracy improvement)
# =============================================================================
VOLUME_PERIOD = 10
VOLUME_THRESHOLD_MULT = 2.0       # Require 2x average volume for signals

# =============================================================================
# EXECUTION TIMING (Research: 42% liquidity advantage)
# =============================================================================
# Best trading hours (UTC) - highest liquidity
PREFERRED_HOURS_START_UTC = 9     # 09:00 UTC
PREFERRED_HOURS_END_UTC = 13      # 13:00 UTC

# Avoid these hours (UTC) - "twilight zone" lowest liquidity
AVOID_HOURS_START_UTC = 20        # 20:00 UTC
AVOID_HOURS_END_UTC = 22          # 22:00 UTC

# Reduce position size during low liquidity (not block entirely)
LOW_LIQUIDITY_SIZE_MULT = 0.5     # Half size during bad hours

# =============================================================================
# POSITION SIZING
# =============================================================================
RISK_PER_TRADE_PCT = 0.01         # 1% risk per trade (conservative)
MAX_PORTFOLIO_HEAT_PCT = 0.08     # 8% max total exposure
MAX_POSITION_VALUE_PCT = 0.05     # 5% max single position value

# =============================================================================
# PERFORMANCE BENCHMARKS (for session reports)
# =============================================================================
TARGET_WIN_RATE = 0.50            # 50%
TARGET_PROFIT_FACTOR = 1.5
TARGET_SHARPE_RATIO = 1.5
MAX_ACCEPTABLE_DRAWDOWN = 0.20    # 20%
