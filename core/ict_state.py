"""
ICT State Management - Track Smart Money Concepts state per symbol.

Maintains state for:
- Asian session range
- Liquidity levels
- Swept levels
- Pending entries (FVG/OB zones)
- Session trade tracking
"""

from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple
import logging

from config.symbols import price_to_pips

logger = logging.getLogger(__name__)


@dataclass
class LiquidityLevel:
    """Represents a liquidity level (highs/lows where stops cluster)."""
    price: float
    level_type: str  # 'high' or 'low'
    strength: int  # 1-3 (higher = more significant)
    timestamp: datetime
    swept: bool = False
    sweep_time: Optional[datetime] = None


@dataclass
class FairValueGap:
    """Represents a Fair Value Gap (3-candle imbalance)."""
    top: float
    bottom: float
    direction: str  # 'bullish' or 'bearish'
    timestamp: datetime
    filled: bool = False
    symbol: str = 'EURUSD.x'

    @property
    def mid(self) -> float:
        """Middle of the FVG - optimal entry point."""
        return (self.top + self.bottom) / 2

    @property
    def size_pips(self) -> float:
        """Size of the gap in pips."""
        return price_to_pips(self.symbol, self.top - self.bottom)


@dataclass
class OrderBlock:
    """Represents an Order Block (last opposite candle before strong move)."""
    top: float
    bottom: float
    direction: str  # 'bullish' or 'bearish'
    timestamp: datetime
    mitigated: bool = False

    @property
    def mid(self) -> float:
        """Middle of the OB - optimal entry point."""
        return (self.top + self.bottom) / 2


@dataclass
class AsianRange:
    """Asian session range for a symbol."""
    high: float
    low: float
    timestamp: date
    symbol: str = 'EURUSD.x'

    @property
    def range_pips(self) -> float:
        """Range size in pips."""
        return price_to_pips(self.symbol, self.high - self.low)

    @property
    def mid(self) -> float:
        """Midpoint of the range."""
        return (self.high + self.low) / 2


@dataclass
class SweepEvent:
    """Records a liquidity sweep event."""
    level_price: float
    level_type: str  # 'high' or 'low'
    sweep_price: float  # How far price went beyond
    direction: str  # 'bullish' (swept low) or 'bearish' (swept high)
    timestamp: datetime
    confirmed: bool = False  # True once BOS confirms


@dataclass
class PendingEntry:
    """Pending entry waiting for price to return to zone."""
    symbol: str
    direction: str  # 'buy' or 'sell'
    entry_zone_top: float
    entry_zone_bottom: float
    entry_type: str  # 'fvg' or 'ob'
    stop_loss: float
    take_profit: float
    created_at: datetime
    kill_zone: str  # 'london' or 'ny'
    expires_at: datetime

    @property
    def entry_price(self) -> float:
        """Optimal entry at zone midpoint."""
        return (self.entry_zone_top + self.entry_zone_bottom) / 2


@dataclass
class PendingLimitOrder:
    """
    Tracks a pending limit order placed with the broker.

    Used to monitor order status and handle invalidation.
    """
    symbol: str
    order_ticket: int  # MT5 order ticket
    direction: str  # 'buy' or 'sell'
    limit_price: float
    stop_loss: float
    take_profit: float
    entry_zone_top: float
    entry_zone_bottom: float
    entry_type: str  # 'fvg' or 'ob'
    kill_zone: str  # 'london' or 'ny'
    created_at: datetime
    expires_at: datetime
    confluence: List[str] = field(default_factory=list)

    def is_expired(self) -> bool:
        """Check if order has expired."""
        return datetime.utcnow() > self.expires_at

    def should_invalidate(self, current_price: float) -> Tuple[bool, str]:
        """
        Check if setup is invalidated and order should be cancelled.

        Invalidation rules:
        1. Price breaks through SL level before filling
        2. Kill zone ends (expired)
        3. Price moves too far from entry zone

        Returns:
            Tuple of (should_cancel, reason)
        """
        # Check expiry first
        if self.is_expired():
            return True, "Kill zone ended"

        # Check if price broke through SL (setup invalidated)
        if self.direction == 'buy':
            # For buy limit, SL is below entry
            # Invalidate if price goes below SL
            if current_price < self.stop_loss:
                return True, "Price broke through SL level"
        else:
            # For sell limit, SL is above entry
            # Invalidate if price goes above SL
            if current_price > self.stop_loss:
                return True, "Price broke through SL level"

        return False, ""


class ICTState:
    """
    Track ICT-specific state per symbol.

    Manages:
    - Asian range (reset daily at 00:00 UTC)
    - Liquidity levels (session highs/lows, equal highs/lows)
    - Swept levels (tracks which levels have been taken)
    - Pending entries (FVG/OB zones waiting for retest)
    - Pending limit orders (orders placed with broker)
    - Session trades (one per symbol per kill zone)
    """

    def __init__(self):
        # Per-symbol state
        self.asian_range: Dict[str, AsianRange] = {}
        self.liquidity_levels: Dict[str, List[LiquidityLevel]] = {}
        self.sweep_events: Dict[str, List[SweepEvent]] = {}
        self.pending_entries: Dict[str, PendingEntry] = {}

        # Pending limit orders (orders placed with broker, awaiting fill)
        self.pending_limit_orders: Dict[str, PendingLimitOrder] = {}

        # Session trade tracking: {symbol: {'london': bool, 'ny': bool}}
        self.session_trades: Dict[str, Dict[str, bool]] = {}

        # Track current date for daily reset
        self._current_date: Optional[date] = None

    def check_daily_reset(self):
        """Check if we need to reset for a new day (at 00:00 UTC)."""
        today = date.today()
        if self._current_date != today:
            logger.info(f"ICT State: Daily reset - {today}")
            self.reset_daily()
            self._current_date = today

    def reset_daily(self):
        """Reset all daily state at 00:00 UTC."""
        self.asian_range = {}
        self.sweep_events = {}
        self.pending_entries = {}
        self.session_trades = {}
        # Keep liquidity levels - they carry over but mark old ones
        for symbol in self.liquidity_levels:
            # Mark all levels as potentially stale
            for level in self.liquidity_levels[symbol]:
                level.strength = max(1, level.strength - 1)

    def set_asian_range(self, symbol: str, high: float, low: float):
        """Set the Asian session range for a symbol."""
        self.asian_range[symbol] = AsianRange(
            high=high,
            low=low,
            timestamp=date.today()
        )
        logger.info(
            f"[{symbol}] Asian range set: {low:.5f}-{high:.5f} "
            f"({self.asian_range[symbol].range_pips:.1f} pips)"
        )

    def get_asian_range(self, symbol: str) -> Optional[AsianRange]:
        """Get the Asian range for a symbol if it exists for today."""
        ar = self.asian_range.get(symbol)
        if ar and ar.timestamp == date.today():
            return ar
        return None

    def add_liquidity_level(self, symbol: str, price: float, level_type: str, strength: int = 1):
        """Add a liquidity level for a symbol."""
        if symbol not in self.liquidity_levels:
            self.liquidity_levels[symbol] = []

        # Check if level already exists (within 3 pips)
        for existing in self.liquidity_levels[symbol]:
            if abs(existing.price - price) < 0.0003:  # 3 pips
                # Increase strength if same type
                if existing.level_type == level_type:
                    existing.strength = min(3, existing.strength + 1)
                return

        self.liquidity_levels[symbol].append(LiquidityLevel(
            price=price,
            level_type=level_type,
            strength=strength,
            timestamp=datetime.utcnow()
        ))

    def get_liquidity_levels(self, symbol: str) -> List[LiquidityLevel]:
        """Get all liquidity levels for a symbol."""
        return self.liquidity_levels.get(symbol, [])

    def get_unswept_levels(self, symbol: str) -> List[LiquidityLevel]:
        """Get only unswept liquidity levels."""
        return [l for l in self.get_liquidity_levels(symbol) if not l.swept]

    def mark_level_swept(self, symbol: str, price: float, sweep_price: float):
        """Mark a liquidity level as swept."""
        for level in self.liquidity_levels.get(symbol, []):
            if abs(level.price - price) < 0.0003:  # 3 pips tolerance
                level.swept = True
                level.sweep_time = datetime.utcnow()

                # Determine direction based on level type
                direction = 'bullish' if level.level_type == 'low' else 'bearish'

                # Record sweep event
                if symbol not in self.sweep_events:
                    self.sweep_events[symbol] = []

                self.sweep_events[symbol].append(SweepEvent(
                    level_price=price,
                    level_type=level.level_type,
                    sweep_price=sweep_price,
                    direction=direction,
                    timestamp=datetime.utcnow()
                ))

                logger.info(
                    f"[{symbol}] Liquidity sweep: {level.level_type} @ {price:.5f} "
                    f"(swept to {sweep_price:.5f}) -> {direction.upper()} bias"
                )
                return

    def get_latest_sweep(self, symbol: str) -> Optional[SweepEvent]:
        """Get the most recent sweep event for a symbol."""
        sweeps = self.sweep_events.get(symbol, [])
        if sweeps:
            return sweeps[-1]
        return None

    def confirm_sweep(self, symbol: str):
        """Confirm the latest sweep with Break of Structure."""
        sweep = self.get_latest_sweep(symbol)
        if sweep:
            sweep.confirmed = True
            logger.info(f"[{symbol}] Sweep confirmed with BOS: {sweep.direction.upper()}")

    def set_pending_entry(
        self,
        symbol: str,
        direction: str,
        entry_zone_top: float,
        entry_zone_bottom: float,
        entry_type: str,
        stop_loss: float,
        take_profit: float,
        kill_zone: str,
        expires_at: datetime
    ):
        """Set a pending entry for a symbol."""
        self.pending_entries[symbol] = PendingEntry(
            symbol=symbol,
            direction=direction,
            entry_zone_top=entry_zone_top,
            entry_zone_bottom=entry_zone_bottom,
            entry_type=entry_type,
            stop_loss=stop_loss,
            take_profit=take_profit,
            created_at=datetime.utcnow(),
            kill_zone=kill_zone,
            expires_at=expires_at
        )
        logger.info(
            f"[{symbol}] Pending {direction.upper()} entry set: "
            f"{entry_type.upper()} zone {entry_zone_bottom:.5f}-{entry_zone_top:.5f}, "
            f"SL={stop_loss:.5f}, TP={take_profit:.5f}"
        )

    def get_pending_entry(self, symbol: str) -> Optional[PendingEntry]:
        """Get pending entry for a symbol if not expired."""
        entry = self.pending_entries.get(symbol)
        if entry and datetime.utcnow() < entry.expires_at:
            return entry
        elif entry:
            # Expired - clean up
            logger.info(f"[{symbol}] Pending entry expired")
            del self.pending_entries[symbol]
        return None

    def clear_pending_entry(self, symbol: str):
        """Clear pending entry after execution or expiry."""
        if symbol in self.pending_entries:
            del self.pending_entries[symbol]

    def can_trade_session(self, symbol: str, kill_zone: str) -> bool:
        """Check if we can take a trade in this kill zone (one per symbol per session)."""
        if symbol not in self.session_trades:
            self.session_trades[symbol] = {'london': False, 'ny': False}
        return not self.session_trades[symbol].get(kill_zone, False)

    def mark_session_traded(self, symbol: str, kill_zone: str):
        """Mark that we've taken a trade in this session."""
        if symbol not in self.session_trades:
            self.session_trades[symbol] = {'london': False, 'ny': False}
        self.session_trades[symbol][kill_zone] = True
        logger.info(f"[{symbol}] Marked as traded for {kill_zone} session")

    # =========================================================================
    # PENDING LIMIT ORDER MANAGEMENT
    # =========================================================================

    def add_pending_limit_order(
        self,
        symbol: str,
        order_ticket: int,
        direction: str,
        limit_price: float,
        stop_loss: float,
        take_profit: float,
        entry_zone_top: float,
        entry_zone_bottom: float,
        entry_type: str,
        kill_zone: str,
        expires_at: datetime,
        confluence: List[str] = None
    ):
        """
        Track a pending limit order placed with the broker.

        Args:
            symbol: Trading symbol
            order_ticket: MT5 order ticket number
            direction: 'buy' or 'sell'
            limit_price: Limit order price
            stop_loss: Stop loss price
            take_profit: Take profit price
            entry_zone_top: Top of entry zone
            entry_zone_bottom: Bottom of entry zone
            entry_type: 'fvg' or 'ob'
            kill_zone: 'london' or 'ny'
            expires_at: When order expires
            confluence: List of confluence factors
        """
        self.pending_limit_orders[symbol] = PendingLimitOrder(
            symbol=symbol,
            order_ticket=order_ticket,
            direction=direction,
            limit_price=limit_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            entry_zone_top=entry_zone_top,
            entry_zone_bottom=entry_zone_bottom,
            entry_type=entry_type,
            kill_zone=kill_zone,
            created_at=datetime.utcnow(),
            expires_at=expires_at,
            confluence=confluence or []
        )
        logger.info(
            f"[{symbol}] Pending {direction.upper()} LIMIT order tracked: "
            f"ticket={order_ticket}, price={limit_price:.5f}, expires={expires_at.isoformat()}"
        )

    def get_pending_limit_order(self, symbol: str) -> Optional[PendingLimitOrder]:
        """Get pending limit order for a symbol if it exists and is not expired."""
        order = self.pending_limit_orders.get(symbol)
        if order and not order.is_expired():
            return order
        elif order:
            # Expired - will be cleaned up by invalidation check
            logger.info(f"[{symbol}] Pending limit order expired")
        return None

    def remove_pending_limit_order(self, symbol: str, reason: str = "filled"):
        """Remove pending limit order tracking after fill or cancellation."""
        if symbol in self.pending_limit_orders:
            order = self.pending_limit_orders[symbol]
            del self.pending_limit_orders[symbol]
            logger.info(
                f"[{symbol}] Pending limit order removed: "
                f"ticket={order.order_ticket}, reason={reason}"
            )

    def check_pending_order_invalidation(
        self, symbol: str, current_price: float
    ) -> Tuple[bool, Optional[int], str]:
        """
        Check if pending order should be invalidated (cancelled).

        Args:
            symbol: Trading symbol
            current_price: Current market price

        Returns:
            Tuple of (should_cancel, order_ticket, reason)
        """
        order = self.pending_limit_orders.get(symbol)
        if not order:
            return False, None, ""

        should_cancel, reason = order.should_invalidate(current_price)
        if should_cancel:
            return True, order.order_ticket, reason

        return False, None, ""

    def get_all_pending_limit_orders(self) -> Dict[str, PendingLimitOrder]:
        """Get all pending limit orders."""
        return self.pending_limit_orders.copy()

    def get_state_summary(self, symbol: str) -> dict:
        """Get a summary of the current state for a symbol."""
        ar = self.get_asian_range(symbol)
        sweep = self.get_latest_sweep(symbol)
        pending = self.get_pending_entry(symbol)
        limit_order = self.get_pending_limit_order(symbol)

        return {
            'asian_range': {
                'high': ar.high if ar else None,
                'low': ar.low if ar else None,
                'range_pips': ar.range_pips if ar else None
            },
            'liquidity_levels': len(self.get_unswept_levels(symbol)),
            'latest_sweep': {
                'direction': sweep.direction if sweep else None,
                'confirmed': sweep.confirmed if sweep else None
            },
            'pending_entry': {
                'direction': pending.direction if pending else None,
                'type': pending.entry_type if pending else None
            },
            'pending_limit_order': {
                'ticket': limit_order.order_ticket if limit_order else None,
                'direction': limit_order.direction if limit_order else None,
                'price': limit_order.limit_price if limit_order else None,
                'expires_at': limit_order.expires_at.isoformat() if limit_order else None
            },
            'session_trades': self.session_trades.get(symbol, {})
        }
