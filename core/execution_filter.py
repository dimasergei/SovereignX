"""
Execution Timing Filter - AGGRESSIVE MODE: No restrictions.
"""

from datetime import datetime, timezone


def get_execution_timing() -> dict:
    """Always return full size - no timing restrictions."""
    now_utc = datetime.now(timezone.utc)
    return {
        'is_preferred': True,
        'is_avoid': False,
        'size_multiplier': 1.0,
        'hour_utc': now_utc.hour,
        'reason': f"Aggressive mode - full size ({now_utc.hour}:00 UTC)"
    }


def should_reduce_size() -> tuple:
    """Never reduce size."""
    return False, 1.0
