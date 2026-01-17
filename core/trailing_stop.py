"""
Trailing Stop Manager

Asset-class-specific trailing percentages:
- Crypto: 20%
- Forex: 5%
- Metals: 8%
- Indices: 3.5%
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional

from config.trading_constants import TRAILING_STOP_ENABLED, TRAILING_STOP_PERCENT
from config.asset_class_params import get_trailing_stop_pct

logger = logging.getLogger(__name__)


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


class TrailingStopManager:
    """Manages trailing stops for all open positions with asset-class-specific percentages."""

    def __init__(self):
        self.positions: Dict[str, TrailingStopState] = {}

    def register_position(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        initial_stop: float
    ):
        """Register a new position for trailing stop tracking."""
        # Get asset-class-specific trailing percentage
        trailing_pct = get_trailing_stop_pct(symbol)

        self.positions[symbol] = TrailingStopState(
            symbol=symbol,
            direction=direction.lower(),
            entry_price=entry_price,
            initial_stop=initial_stop,
            current_stop=initial_stop,
            peak_price=entry_price,
            trailing_pct=trailing_pct,
            trailing_active=False
        )
        logger.debug(
            f"[{symbol}] Trailing stop registered: entry={entry_price:.5f}, "
            f"initial_stop={initial_stop:.5f}, trailing_pct={trailing_pct*100:.1f}%"
        )

    def update(self, symbol: str, current_price: float) -> Optional[float]:
        """
        Update trailing stop based on current price.

        Uses asset-class-specific trailing percentage:
        - Crypto: 20%
        - Forex: 5%
        - Metals: 8%
        - Indices: 3.5%

        Args:
            symbol: Trading symbol
            current_price: Current market price

        Returns:
            New stop level if changed, None otherwise
        """
        if not TRAILING_STOP_ENABLED:
            return None

        if symbol not in self.positions:
            return None

        pos = self.positions[symbol]
        new_stop = None

        if pos.direction in ('buy', 'long'):
            # Long position: trail upward
            if current_price > pos.peak_price:
                pos.peak_price = current_price
                pos.trailing_active = True

                # Calculate trailing stop using asset-class-specific percentage
                trailing_stop = pos.peak_price * (1 - pos.trailing_pct)

                # Update stop - trailing replaces initial once active
                if trailing_stop != pos.current_stop:
                    old_stop = pos.current_stop
                    pos.current_stop = trailing_stop
                    new_stop = trailing_stop
                    logger.info(
                        f"[{symbol}] Trailing stop updated: {old_stop:.5f} -> {new_stop:.5f} "
                        f"(peak={pos.peak_price:.5f}, trail={pos.trailing_pct*100:.1f}%)"
                    )

        else:  # sell/short
            # Short position: trail downward
            if current_price < pos.peak_price:
                pos.peak_price = current_price
                pos.trailing_active = True

                # Calculate trailing stop using asset-class-specific percentage
                trailing_stop = pos.peak_price * (1 + pos.trailing_pct)

                # Update stop - trailing replaces initial once active
                if trailing_stop != pos.current_stop:
                    old_stop = pos.current_stop
                    pos.current_stop = trailing_stop
                    new_stop = trailing_stop
                    logger.info(
                        f"[{symbol}] Trailing stop updated: {old_stop:.5f} -> {new_stop:.5f} "
                        f"(trough={pos.peak_price:.5f}, trail={pos.trailing_pct*100:.1f}%)"
                    )

        return new_stop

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
