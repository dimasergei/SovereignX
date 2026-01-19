"""
Trailing Stop Manager

Research-based asset-class-specific trailing percentages:
- Crypto: 20% from peak (percentage-based)
- Forex: 33-40% of daily ATR (ATR-based, NOT percentage)
- Metals: 8% from peak (percentage-based)
- Indices: 3.5% from peak (percentage-based)

Research shows trailing stops improve returns by 15-27%.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional

from config.trading_constants import TRAILING_STOP_ENABLED
from config.asset_class_params import get_trailing_stop_pct, get_asset_class

logger = logging.getLogger(__name__)


# Research-based forex ATR trailing percentage (33-40% of ATR)
FOREX_ATR_TRAIL_PCT = 0.35  # 35% of ATR


@dataclass
class TrailingStopState:
    """State for tracking a position's trailing stop."""
    symbol: str
    direction: str  # 'buy' or 'sell'
    entry_price: float
    initial_stop: float
    current_stop: float
    peak_price: float  # Highest (long) or lowest (short) since entry
    trailing_pct: float  # Asset-class-specific trailing percentage
    trailing_active: bool = False
    # For ATR-based trailing (forex)
    use_atr_trailing: bool = False
    atr_value: float = 0.0
    atr_trail_pct: float = FOREX_ATR_TRAIL_PCT  # 35% of ATR


class TrailingStopManager:
    """
    Manages trailing stops for all open positions.

    Research-based trailing types:
    - Crypto: 20% from peak (percentage-based)
    - Forex: 35% of ATR (ATR-based) - Research: "33-40% of daily ATR"
    - Metals: 8% from peak (percentage-based)
    - Indices: 3.5% from peak (percentage-based)

    Research shows 15-27% improvement with proper trailing stops.
    """

    def __init__(self):
        self.positions: Dict[str, TrailingStopState] = {}

    def register_position(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        initial_stop: float,
        atr: float = 0.0
    ):
        """
        Register a new position for trailing stop tracking.

        Args:
            symbol: Trading symbol
            direction: 'buy'/'sell' or 'long'/'short'
            entry_price: Entry price
            initial_stop: Initial stop loss
            atr: ATR value (required for forex ATR-based trailing)
        """
        # Get asset-class-specific trailing percentage
        trailing_pct = get_trailing_stop_pct(symbol)
        asset_class = get_asset_class(symbol)

        # Determine if this symbol uses ATR-based trailing (forex only)
        use_atr_trailing = asset_class == 'forex'

        self.positions[symbol] = TrailingStopState(
            symbol=symbol,
            direction=direction.lower(),
            entry_price=entry_price,
            initial_stop=initial_stop,
            current_stop=initial_stop,
            peak_price=entry_price,
            trailing_pct=trailing_pct,
            trailing_active=False,
            use_atr_trailing=use_atr_trailing,
            atr_value=atr,
            atr_trail_pct=FOREX_ATR_TRAIL_PCT
        )

        if use_atr_trailing:
            logger.debug(
                f"[{symbol}] Trailing stop registered (ATR-based): entry={entry_price:.5f}, "
                f"initial_stop={initial_stop:.5f}, ATR={atr:.5f}, trail={FOREX_ATR_TRAIL_PCT*100:.0f}% of ATR"
            )
        else:
            logger.debug(
                f"[{symbol}] Trailing stop registered: entry={entry_price:.5f}, "
                f"initial_stop={initial_stop:.5f}, trailing_pct={trailing_pct*100:.1f}%"
            )

    def update(self, symbol: str, current_price: float, atr: float = 0.0) -> Optional[float]:
        """
        Update trailing stop based on current price.

        Research-based trailing:
        - Crypto: 20% from peak (percentage-based)
        - Forex: 35% of ATR (ATR-based)
        - Metals: 8% from peak (percentage-based)
        - Indices: 3.5% from peak (percentage-based)

        Args:
            symbol: Trading symbol
            current_price: Current market price
            atr: Current ATR value (for forex ATR-based trailing)

        Returns:
            New stop level if changed, None otherwise
        """
        if not TRAILING_STOP_ENABLED:
            return None

        if symbol not in self.positions:
            return None

        pos = self.positions[symbol]

        # Update ATR if provided (for forex)
        if atr > 0 and pos.use_atr_trailing:
            pos.atr_value = atr

        new_stop = None

        if pos.direction in ('buy', 'long'):
            new_stop = self._update_long_trailing(pos, current_price)
        else:  # sell/short
            new_stop = self._update_short_trailing(pos, current_price)

        return new_stop

    def _update_long_trailing(self, pos: TrailingStopState, current_price: float) -> Optional[float]:
        """Update trailing stop for long position."""
        if current_price <= pos.peak_price:
            return None  # Price hasn't made new high

        pos.peak_price = current_price
        pos.trailing_active = True

        # Calculate trailing stop distance
        if pos.use_atr_trailing and pos.atr_value > 0:
            # Forex: ATR-based trailing (35% of ATR)
            trail_distance = pos.atr_value * pos.atr_trail_pct
            trailing_stop = pos.peak_price - trail_distance
            trail_desc = f"ATR={pos.atr_value:.5f}*{pos.atr_trail_pct*100:.0f}%"
        else:
            # Percentage-based trailing
            trailing_stop = pos.peak_price * (1 - pos.trailing_pct)
            trail_desc = f"{pos.trailing_pct*100:.1f}%"

        # Only move stop if it would be higher than current
        if trailing_stop > pos.current_stop:
            old_stop = pos.current_stop
            pos.current_stop = trailing_stop
            logger.info(
                f"[{pos.symbol}] Trailing stop updated: {old_stop:.5f} -> {trailing_stop:.5f} "
                f"(peak={pos.peak_price:.5f}, trail={trail_desc})"
            )
            return trailing_stop

        return None

    def _update_short_trailing(self, pos: TrailingStopState, current_price: float) -> Optional[float]:
        """Update trailing stop for short position."""
        if current_price >= pos.peak_price:
            return None  # Price hasn't made new low

        pos.peak_price = current_price  # For shorts, peak_price tracks the low
        pos.trailing_active = True

        # Calculate trailing stop distance
        if pos.use_atr_trailing and pos.atr_value > 0:
            # Forex: ATR-based trailing (35% of ATR)
            trail_distance = pos.atr_value * pos.atr_trail_pct
            trailing_stop = pos.peak_price + trail_distance
            trail_desc = f"ATR={pos.atr_value:.5f}*{pos.atr_trail_pct*100:.0f}%"
        else:
            # Percentage-based trailing
            trailing_stop = pos.peak_price * (1 + pos.trailing_pct)
            trail_desc = f"{pos.trailing_pct*100:.1f}%"

        # Only move stop if it would be lower than current
        if trailing_stop < pos.current_stop:
            old_stop = pos.current_stop
            pos.current_stop = trailing_stop
            logger.info(
                f"[{pos.symbol}] Trailing stop updated: {old_stop:.5f} -> {trailing_stop:.5f} "
                f"(trough={pos.peak_price:.5f}, trail={trail_desc})"
            )
            return trailing_stop

        return None

    def update_atr(self, symbol: str, atr: float):
        """
        Update ATR value for a position (for forex ATR-based trailing).

        Args:
            symbol: Trading symbol
            atr: New ATR value
        """
        if symbol in self.positions:
            self.positions[symbol].atr_value = atr

    def remove_position(self, symbol: str):
        """Remove position from tracking."""
        if symbol in self.positions:
            del self.positions[symbol]
            logger.debug(f"[{symbol}] Trailing stop tracking removed")

    def get_current_stop(self, symbol: str) -> Optional[float]:
        """Get current stop level for a position."""
        if symbol in self.positions:
            return self.positions[symbol].current_stop
        return None

    def get_state(self, symbol: str) -> Optional[TrailingStopState]:
        """Get full trailing stop state for a position."""
        return self.positions.get(symbol)

    def is_trailing_active(self, symbol: str) -> bool:
        """Check if trailing stop has been activated for a position."""
        if symbol in self.positions:
            return self.positions[symbol].trailing_active
        return False

    def get_trailing_pct(self, symbol: str) -> Optional[float]:
        """Get the trailing percentage for a position."""
        if symbol in self.positions:
            return self.positions[symbol].trailing_pct
        return None

    def is_atr_based(self, symbol: str) -> bool:
        """Check if a position uses ATR-based trailing (forex)."""
        if symbol in self.positions:
            return self.positions[symbol].use_atr_trailing
        return False
