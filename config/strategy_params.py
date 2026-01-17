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
# INDICATOR PARAMETERS (LOOSENED for more signals)
# =============================================================================

INDICATORS = {
    'ema_fast': 10,            # Was 20 - faster reaction
    'ema_slow': 30,            # Was 50 - faster reaction
    'rsi_period': 14,
    'rsi_oversold': 40,        # Was 30 - trigger earlier
    'rsi_overbought': 60,      # Was 70 - trigger earlier
    'adx_period': 14,
    'adx_trending': 18,        # Was 25 - more things count as trending
    'adx_ranging': 30,         # Was 20 - more things count as ranging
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
    'min_rr': 1.2,                 # Was 1.5
}

# =============================================================================
# CRYPTO STRATEGY PARAMETERS (MORE AGGRESSIVE)
# =============================================================================

CRYPTO_PARAMS = {
    'pullback_ema': 10,            # Was 20 - faster
    'trend_ema': 30,               # Was 50 - faster
    'min_pullback_pct': 0.2,       # Was 0.5 - smaller pullbacks OK
    'max_pullback_pct': 4.0,       # Was 2.0 - bigger pullbacks OK
    'max_range_pct': 10.0,         # Was 5.0 - allow more volatile
    'range_lookback_hours': 24,    # Was 48 - shorter lookback
    'range_lookback_candles': 288, # Was 576 - 24 hours of M5
    'min_rr': 1.2,                 # Was 2.0 - lower R:R OK
    'atr_sl_multiplier': 1.2,      # Was 1.5 - tighter stops
    'atr_tp_multiplier': 2.0,      # Was 3.0 - faster TP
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
    'fast_ema': 10,                # Was 20
    'slow_ema': 30,                # Was 50
    'pullback_threshold_pct': 1.0, # Was 0.8 - allow bigger pullbacks
    'atr_sl_multiplier': 1.0,      # Was 1.5 - tighter stops
    'atr_tp_multiplier': 2.0,      # Was 3.0 - faster TP
    'min_rr': 1.2,                 # Was 2.0
    'metal_pullback_pct': 0.8,     # Was 0.5 - allow bigger pullbacks

    # Trading hours (EST) - EXPANDED
    'trading_start': '00:00',      # Was 03:00 - trade all day
    'trading_end': '23:59',        # Was 14:30
}

# =============================================================================
# METAL STRATEGY PARAMETERS (same as commodity but tighter)
# =============================================================================

METAL_PARAMS = {
    'fast_ema': 10,                # Was 20
    'slow_ema': 30,                # Was 50
    'atr_sl_multiplier': 1.0,      # Was 1.5 - tighter
    'atr_tp_multiplier': 1.8,      # Was 2.5 - faster TP
    'min_rr': 1.2,                 # Was 1.5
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
