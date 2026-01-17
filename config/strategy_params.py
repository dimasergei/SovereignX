"""
Strategy Parameters - Tuned parameters for multi-strategy engine.

Production config - tested and optimized values.
"""

# =============================================================================
# RISK CONFIGURATION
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
# POSITION LIMITS
# =============================================================================

POSITION_LIMITS = {
    'max_per_symbol': 1,       # Max 1 position per symbol
    'max_per_class': 3,        # Max 3 positions per asset class
    'max_total': 8,            # Max 8 total positions
    'max_pending_per_symbol': 1,
    'max_pending_total': 5,
}

# =============================================================================
# DRAWDOWN LIMITS (GFT Compliance)
# =============================================================================

DRAWDOWN_LIMITS = {
    'daily_max_pct': 3.0,      # 3% max daily drawdown
    'total_max_pct': 6.0,      # 6% max total drawdown
    'floating_max_pct': 4.0,   # 4% max floating loss
}

# =============================================================================
# INDICATOR PARAMETERS
# =============================================================================

INDICATORS = {
    'ema_fast': 20,
    'ema_slow': 50,
    'rsi_period': 14,
    'rsi_oversold': 30,
    'rsi_overbought': 70,
    'adx_period': 14,
    'adx_trending': 25,        # Above this = trending
    'adx_ranging': 20,         # Below this = ranging
    'atr_period': 14,
}

# =============================================================================
# FOREX STRATEGY PARAMETERS
# =============================================================================

FOREX_PARAMS = {
    # Session times (EST)
    'asian_range_start': '19:00',
    'asian_range_end': '00:00',
    'london_start': '03:00',
    'london_end': '05:00',
    'ny_start': '09:30',
    'ny_end': '11:30',

    # Breakout settings
    'breakout_buffer_pips': 3,     # Place limit X pips beyond range
    'min_range_pips': 15,          # Skip if Asian range too small
    'max_range_pips': 60,          # Skip if range too large
    'tp_multiplier': 1.5,          # TP = 1.5x range size

    # Mean reversion settings
    'rsi_oversold': 30,
    'rsi_overbought': 70,
    'min_rr': 1.5,
}

# =============================================================================
# CRYPTO STRATEGY PARAMETERS
# =============================================================================

CRYPTO_PARAMS = {
    'pullback_ema': 20,
    'trend_ema': 50,
    'min_pullback_pct': 0.5,       # Price must pull back at least 0.5%
    'max_pullback_pct': 2.0,       # But not more than 2%
    'max_range_pct': 5.0,          # Skip if 4-hour range exceeds 5% (too volatile)
    'range_lookback_hours': 48,    # Hours for range detection
    'range_lookback_candles': 576, # M5 candles for 48 hours
    'min_rr': 2.0,
    'atr_sl_multiplier': 1.5,
    'atr_tp_multiplier': 3.0,
}

# =============================================================================
# STOCK STRATEGY PARAMETERS
# =============================================================================

STOCK_PARAMS = {
    # Market hours (EST)
    'market_open': '09:30',
    'market_close': '15:30',       # Stop trading 30min before close

    # Gap trading
    'gap_threshold_pct': 1.0,      # Min gap size to trade
    'gap_pullback_pct': 0.5,       # Entry at 0.5% pullback from open

    # Momentum continuation
    'pullback_candles': 3,         # Wait for 3-candle pullback
    'min_rr': 1.5,
}

# =============================================================================
# INDEX STRATEGY PARAMETERS
# =============================================================================

INDEX_PARAMS = {
    # Cash session
    'cash_open': '09:30',
    'cash_open_end': '10:30',

    # Gap fade settings
    'gap_fade_threshold_pct': 0.3,
    'gap_fill_target_pct': 80,     # Target 80% gap fill

    # Momentum settings
    'momentum_lookback': 5,        # 5 candles for momentum
    'min_rr': 1.5,
}

# =============================================================================
# COMMODITY STRATEGY PARAMETERS
# =============================================================================

COMMODITY_PARAMS = {
    'trend_ema': 50,
    'entry_ema': 20,
    'atr_sl_multiplier': 1.5,
    'atr_tp_multiplier': 3.0,
    'min_rr': 2.0,

    # Trading hours (best during London/NY overlap)
    'trading_start': '03:00',      # EST
    'trading_end': '14:30',        # EST
}

# =============================================================================
# METAL STRATEGY PARAMETERS (same as commodity but tighter)
# =============================================================================

METAL_PARAMS = {
    'trend_ema': 50,
    'entry_ema': 20,
    'atr_sl_multiplier': 1.5,
    'atr_tp_multiplier': 2.5,      # Tighter TP for gold
    'min_rr': 1.5,
}

# =============================================================================
# LIMIT ORDER SETTINGS
# =============================================================================

LIMIT_ORDER = {
    'default_expiry_minutes': 60,
    'forex_expiry_minutes': 45,    # Shorter for session-based
    'crypto_expiry_minutes': 120,  # Longer for 24/7
    'stock_expiry_minutes': 30,    # Tighter for day trading
    'index_expiry_minutes': 60,
    'commodity_expiry_minutes': 90,
    'metal_expiry_minutes': 60,
}

# =============================================================================
# SPREAD FILTERING
# =============================================================================

SPREAD_CONFIG = {
    'max_spread_multiplier': 2.0,  # Skip if spread > 2x normal
    'min_spread_history': 10,      # Min readings before filtering
}
