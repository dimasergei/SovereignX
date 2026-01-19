"""
Strategy Parameters - AGGRESSIVE mode for faster validation.

Loosened filters to maximize signal generation.
Risk management (position sizing, stops, drawdown limits) kept intact.
"""

# =============================================================================
# RISK CONFIGURATION (UNCHANGED - keep risk management intact)
# =============================================================================

# Risk per asset class (% of account per trade)
RISK_CONFIG = {
    'forex_major': 0.50,   # Standard 0.5% risk
    'forex_cross': 0.40,   # Slightly reduced for wider spreads
    'crypto': 0.25,        # Reduced due to volatility
    'stock': 0.50,         # Standard 0.5% risk
    'index': 0.50,         # Standard 0.5% risk
    'commodity': 0.40,     # Slightly reduced
    'metal': 0.30,         # Reduced for gold/silver volatility
    'unknown': 0.25,       # Conservative default
}

# =============================================================================
# POSITION LIMITS (INCREASED for more simultaneous trades)
# =============================================================================

POSITION_LIMITS = {
    'max_per_symbol': 1,       # Max 1 position per symbol
    'max_per_class': 5,        # Was 3 - allow more per asset class
    'max_total': 15,           # Was 8 - allow more total positions
    'max_pending_per_symbol': 1,
    'max_pending_total': 10,   # Was 5
}

# =============================================================================
# DRAWDOWN LIMITS (UNCHANGED - GFT Compliance)
# =============================================================================

DRAWDOWN_LIMITS = {
    'daily_max_pct': 3.0,      # 3% max daily drawdown
    'total_max_pct': 6.0,      # 6% max total drawdown
    'floating_max_pct': 4.0,   # 4% max floating loss
}

# =============================================================================
# INDICATOR PARAMETERS (Research-based - see trading_constants.py for details)
# =============================================================================

INDICATORS = {
    # EMA structure (Research: 8/21/55 optimal for day trading)
    'ema_fast': 8,
    'ema_medium': 21,
    'ema_slow': 55,

    # RSI (Research: RSI(5) as MOMENTUM indicator, not mean reversion)
    'rsi_period': 5,
    'rsi_momentum': 50,        # Buy above 50, sell below 50
    'rsi_oversold': 30,        # Secondary confirmation only
    'rsi_overbought': 70,      # Secondary confirmation only

    # ADX (Research: crypto needs higher thresholds)
    'adx_period': 10,          # Shortened for faster response
    'adx_ranging': 20,         # ADX < 20 = true ranging
    'adx_trending': 30,        # ADX >= 30 = confirmed trend
    'adx_strong': 45,          # ADX >= 45 = strong trend

    # ATR
    'atr_period': 14,
}

# =============================================================================
# FOREX STRATEGY PARAMETERS (EXPANDED hours and ranges)
# =============================================================================

FOREX_PARAMS = {
    # Session times (EST) - EXPANDED
    'asian_range_start': '19:00',
    'asian_range_end': '00:00',
    'london_start': '02:00',       # Was 03:00 - start earlier
    'london_end': '07:00',         # Was 05:00 - run longer
    'ny_start': '08:00',           # Was 09:30 - start earlier
    'ny_end': '15:00',             # Was 11:30 - run longer
    'allow_off_hours': True,       # Trade mean reversion 24/7

    # Breakout settings - LOOSENED
    'breakout_buffer_pips': 2,     # Was 3 - tighter entry
    'min_range_pips': 8,           # Was 15 - smaller ranges OK
    'max_range_pips': 100,         # Was 60 - bigger ranges OK
    'tp_multiplier': 1.2,          # Was 1.5 - take profits faster

    # Mean reversion settings - LOOSENED
    'rsi_oversold': 40,            # Was 30
    'rsi_overbought': 60,          # Was 70
    'min_rr': 2.0,                 # Research: 1:2 minimum R:R for forex

    # EMA settings (Research: 8/21 EMA for signals)
    'fast_ema': 8,
    'slow_ema': 21,
}

# =============================================================================
# CRYPTO STRATEGY PARAMETERS (Research-based)
# =============================================================================

CRYPTO_PARAMS = {
    # EMAs for pullback detection (Research: 8/21 optimal)
    'pullback_ema': 21,            # EMA for pullback entry
    'trend_ema': 55,               # EMA for trend confirmation

    # Pullback settings
    'min_pullback_pct': 0.3,       # Minimum pullback to EMA
    'max_pullback_pct': 2.5,       # Maximum pullback to EMA

    # Range trading validation (Research: require 3+ S/R touches)
    'range_lookback_hours': 48,    # 48 hours
    'range_lookback_candles': 576, # 48 hours of M5
    'range_entry_percentile': 15,  # Enter in lower/upper 15%
    'range_min_width_atr': 1.5,    # Min range width = 1.5x ATR
    'max_range_pct': 5.0,          # Max 5% volatility for range trading

    # Risk/Reward (Research: momentum 1:2, range 1:1.5)
    'min_rr_momentum': 2.0,        # R:R for momentum trades
    'min_rr_range': 1.5,           # R:R for range trades
    'min_rr': 1.5,                 # Default min R:R

    # ATR multipliers (Research: 2x for momentum, 1.5x for range)
    'atr_sl_multiplier': 2.0,      # 2x ATR for stop loss
    'atr_tp_multiplier': 4.0,      # 2:1 R:R minimum
    'atr_sl_range': 1.5,           # Tighter stops for range trading
}

# =============================================================================
# STOCK STRATEGY PARAMETERS (EXPANDED hours)
# =============================================================================

STOCK_PARAMS = {
    # Market hours (EST) - EXPANDED
    'market_open': '08:00',        # Was 09:30 - start pre-market
    'market_close': '16:00',       # Was 15:30 - run to close

    # Gap trading - LOOSENED
    'gap_threshold_pct': 0.5,      # Was 1.0 - smaller gaps OK
    'gap_pullback_pct': 0.3,       # Was 0.5 - earlier entry

    # Momentum continuation - FASTER
    'pullback_candles': 2,         # Was 3 - faster entry
    'min_rr': 1.2,                 # Was 1.5
}

# =============================================================================
# INDEX STRATEGY PARAMETERS (EXPANDED)
# =============================================================================

INDEX_PARAMS = {
    # Cash session - EXPANDED
    'cash_open': '08:00',          # Was 09:30
    'cash_open_end': '12:00',      # Was 10:30 - longer gap fade window

    # Gap fade settings - LOOSENED
    'gap_fade_threshold_pct': 0.2, # Was 0.3 - smaller gaps OK
    'gap_fill_target_pct': 60,     # Was 80 - take profits earlier

    # Momentum settings - FASTER
    'momentum_lookback': 3,        # Was 5 - faster
    'fast_ema': 10,                # Was 20
    'slow_ema': 30,                # Was 50
    'atr_tp_multiplier': 2.0,      # Was 2.5 - faster TP
    'min_rr': 1.2,                 # Was 1.5
}

# =============================================================================
# COMMODITY STRATEGY PARAMETERS (FASTER)
# =============================================================================

COMMODITY_PARAMS = {
    'fast_ema': 9,                 # Research: 9/21 EMA for entry signals
    'slow_ema': 21,                # Research: 21 EMA for trend confirmation
    'trend_ema': 50,               # Research: 50 EMA for medium-term trend
    'pullback_threshold_pct': 0.8, # Within 0.8% of EMA for pullback
    'atr_sl_multiplier': 2.0,      # Research: 2x ATR for gold (FIXED from 1.0)
    'atr_tp_multiplier': 4.0,      # Research: 4-6x ATR = 1:2-3 R:R
    'min_rr': 2.0,                 # Research: 1:2 minimum R:R
    'metal_pullback_pct': 0.5,     # Tighter pullback for metals

    # Trading hours - Research: London-NY overlap is optimal
    # PRIMARY: 13:00-17:00 UTC (London-NY overlap)
    # SECONDARY: 07:00-10:00 UTC (London open)
    # BLACKOUT: 21:00-23:00 UTC (dead zone)
    'session_primary_start_utc': 13,
    'session_primary_end_utc': 17,
    'session_secondary_start_utc': 7,
    'session_secondary_end_utc': 10,
    'session_blackout_start_utc': 21,
    'session_blackout_end_utc': 23,
}

# =============================================================================
# METAL STRATEGY PARAMETERS (same as commodity but tighter)
# =============================================================================

METAL_PARAMS = {
    # Gold (XAUUSD) settings
    'gold_atr_sl_multiplier': 2.0,    # Research: 2x ATR for gold
    'gold_atr_tp_multiplier': 4.0,    # Research: 4-6x ATR (1:2-3 R:R)

    # Silver (XAGUSD) settings - MORE VOLATILE
    # Research: "increase ATR multipliers by 40-60% compared to gold"
    # Research: "position size 50% of gold"
    'silver_atr_sl_multiplier': 3.0,  # Research: 2.5-3.5x ATR for silver
    'silver_atr_tp_multiplier': 6.0,  # Research: 6-9x ATR for silver

    # Common settings
    'fast_ema': 9,
    'slow_ema': 21,
    'min_rr': 2.0,                    # Research: 1:2 minimum R:R

    # RSI settings - Research: RSI(14) with 35/65 thresholds
    'rsi_period': 14,
    'rsi_oversold': 35,               # Research: tighter than 30
    'rsi_overbought': 65,             # Research: tighter than 70

    # ADX ceiling - Research: filter OUT trades when ADX > 60
    'adx_ceiling': 60,
}

# =============================================================================
# LIMIT ORDER SETTINGS (LONGER expiry for more fills)
# =============================================================================

LIMIT_ORDER = {
    'default_expiry_minutes': 120,    # Was 60
    'forex_expiry_minutes': 90,       # Was 45
    'crypto_expiry_minutes': 240,     # Was 120
    'stock_expiry_minutes': 60,       # Was 30
    'index_expiry_minutes': 90,       # Was 60
    'commodity_expiry_minutes': 120,  # Was 90
    'metal_expiry_minutes': 90,       # Was 60
}

# =============================================================================
# SPREAD FILTERING (MORE TOLERANT)
# =============================================================================

SPREAD_CONFIG = {
    'max_spread_multiplier': 3.0,  # Was 2.0 - more tolerant
    'min_spread_history': 5,       # Was 10 - faster to start trading
}
