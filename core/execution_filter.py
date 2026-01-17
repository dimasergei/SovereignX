"""
Execution Timing Filter
Research: 42% liquidity advantage trading 09:00-13:00 UTC
"""

from datetime import datetime, timezone
from config.trading_constants import (
    PREFERRED_HOURS_START_UTC, PREFERRED_HOURS_END_UTC,
    AVOID_HOURS_START_UTC, AVOID_HOURS_END_UTC,
    LOW_LIQUIDITY_SIZE_MULT
)


def get_execution_timing() -> dict:
    """
    Get current execution timing context.

    Returns dict with:
    - is_preferred: True if in optimal liquidity window
    - is_avoid: True if in low liquidity window
    - size_multiplier: Position size adjustment (1.0 normal, 0.5 low liquidity)
    - reason: Human-readable explanation
    """
    now_utc = datetime.now(timezone.utc)
    hour_utc = now_utc.hour

    # Check preferred hours (09:00-13:00 UTC)
    is_preferred = PREFERRED_HOURS_START_UTC <= hour_utc < PREFERRED_HOURS_END_UTC

    # Check avoid hours (20:00-22:00 UTC)
    is_avoid = AVOID_HOURS_START_UTC <= hour_utc < AVOID_HOURS_END_UTC

    # Determine size multiplier
    if is_avoid:
        size_multiplier = LOW_LIQUIDITY_SIZE_MULT
        reason = f"Low liquidity window ({hour_utc}:00 UTC) - reducing size to {LOW_LIQUIDITY_SIZE_MULT*100:.0f}%"
    elif is_preferred:
        size_multiplier = 1.0
        reason = f"Optimal liquidity window ({hour_utc}:00 UTC)"
    else:
        size_multiplier = 0.8  # Slightly reduced outside preferred hours
        reason = f"Standard hours ({hour_utc}:00 UTC)"

    return {
        'is_preferred': is_preferred,
        'is_avoid': is_avoid,
        'size_multiplier': size_multiplier,
        'hour_utc': hour_utc,
        'reason': reason
    }


def should_reduce_size() -> tuple:
    """Quick check if position size should be reduced.

    Returns:
        Tuple of (should_reduce: bool, multiplier: float)
    """
    timing = get_execution_timing()
    return timing['is_avoid'], timing['size_multiplier']
