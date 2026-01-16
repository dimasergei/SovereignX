# config/trading_params.py
"""
Renaissance-style trading parameters for high-frequency multi-alpha trading.

Key principle: Generate MORE trades with slight edge.
Many small bets compound to large returns.

Target: 150-200 trades/year per symbol with 52% win rate and 2:1 R:R
"""

PARAMS = {
    # CLEAN TESTING MODE: Fixed 0.1% risk per trade
    'base_risk_pct': 0.1,   # Fixed $10 per trade on $10K
    'max_risk_pct': 0.1,    # Fixed
    'min_risk_pct': 0.1,    # Fixed

    # Position limits
    'max_positions': 10,        # Allow many positions
    'max_same_direction': 10,   # No direction limit

    # CLEAN TESTING: Only filter - model confidence >= 60%
    'min_confidence': 0.60,  # ONLY ACTIVE FILTER

    # Mean reversion triggers - keep for model reference
    'mr_zscore_entry': 1.5,
    'mr_rsi_oversold': 35,
    'mr_rsi_overbought': 65,

    # Trend thresholds
    'trend_roc_threshold': 0.5,
    'trend_ema_tolerance': 0.02,

    # Breakout parameters
    'breakout_lookback': 20,
    'vol_compression_ratio': 0.8,

    # Lead-lag parameters
    'lead_lag_threshold': 1.0,

    # R:R targets - DISABLED (allow any R:R)
    'min_rr_ratio': 1.0,        # Allow any R:R
    'target_rr_ratio': 2.5,     # Keep for reference
    'stop_atr_multiplier': 1.5,

    # Trailing stop configuration
    'trailing_enabled': True,
    'trailing_activation_r': 1.0,
    'trailing_distance_r': 0.5,
    'trailing_breakeven_buffer': 0.1,

    # Guardian and risk management - ALL DISABLED
    'guardian_dd_pct': 100.0,   # DISABLED
    'guardian_buffer': 0.0,     # DISABLED
    'max_daily_trades': 1000,   # DISABLED

    # Strategy weights
    'weight_trend': 0.30,
    'weight_mean_reversion': 0.35,
    'weight_breakout': 0.15,
    'weight_lead_lag': 0.20,
}

# =============================================================================
# ONLINE LEARNING CONFIG
# =============================================================================
# Enable with --online-learning flag or by setting enabled=True
# Works alongside periodic retraining from continuous_learning.py

ONLINE_LEARNING = {
    # Master switch (default OFF for safety)
    'enabled': False,

    # Learning rate (very conservative to prevent drift)
    'learning_rate': 1e-5,

    # Minimum trades before starting online updates
    # Need baseline performance to compare against
    'min_trades': 50,

    # Outlier filtering - skip trades with PnL > N * rolling_std
    'outlier_std': 5.0,

    # Accuracy drop threshold to pause learning
    # If rolling accuracy drops by >5%, pause for 24 hours
    'accuracy_drop_threshold': 0.05,

    # Duration to pause learning when degradation detected (hours)
    'pause_duration_hours': 24,

    # Weight drift threshold to trigger validation
    # If L2 norm of daily weight changes exceeds this, validate
    'weight_drift_threshold': 0.1,

    # Only update during stable regimes (HireVAE confidence > this)
    'regime_confidence_threshold': 0.7,

    # Rolling window for accuracy tracking
    'rolling_window': 20,

    # How often to run full validation (hours)
    'validation_interval_hours': 24,

    # EMA factor for meta-learner weight updates
    # new = ema_factor * old + (1-ema_factor) * update
    'meta_ema_factor': 0.999,

    # Mamba context buffer size per symbol
    'context_buffer_size': 50,
}


# Asset-specific overrides
ASSET_OVERRIDES = {
    'BTCUSD': {
        'base_risk_pct': 0.4,  # Slightly smaller for volatile crypto
        'mr_zscore_entry': 1.8,  # Crypto needs bigger move
        'stop_atr_multiplier': 2.0,  # Wider stops
    },
    'XAUUSD': {
        'base_risk_pct': 0.5,
        'mr_zscore_entry': 1.5,
        'stop_atr_multiplier': 1.8,
    },
    'NAS100': {
        'base_risk_pct': 0.5,
        'mr_zscore_entry': 1.4,  # Tech is fast
        'stop_atr_multiplier': 1.5,
    },
    'EURUSD': {
        'base_risk_pct': 0.6,  # Can size up for less volatile forex
        'mr_zscore_entry': 1.3,
        'stop_atr_multiplier': 1.2,
    },
}


def get_params(symbol: str = None) -> dict:
    """Get trading parameters, with optional asset-specific overrides."""
    params = PARAMS.copy()

    if symbol:
        clean_symbol = symbol.upper().replace('.X', '').replace('.x', '')
        if clean_symbol in ASSET_OVERRIDES:
            params.update(ASSET_OVERRIDES[clean_symbol])

    return params
