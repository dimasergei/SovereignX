# core/paper_executor.py
"""
Paper Trading Executor - Full simulation with position tracking and compliance.

Simulates real trading without executing on MT5:
- Tracks open positions with entry price, stop loss, take profit
- Monitors for stop/target hits using market data
- Calculates running P&L and drawdown
- Enforces prop firm compliance rules
- Logs all trades for analysis

Usage:
    executor = PaperExecutor(
        initial_balance=10000,
        account_type="GFT",
        config=config
    )

    # Open a position
    result = executor.open_position(
        symbol="XAUUSD.x",
        direction="buy",
        size=0.1,
        entry_price=2650.0,
        stop_loss=2640.0,
        take_profit=2680.0,
        signal_info={"strategy": "trend", "confidence": 0.75}
    )

    # Update with current prices (call every tick/bar)
    executor.update_positions(current_prices)

    # Get account state
    state = executor.get_account_state()
"""

import json
import logging
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, date
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
import uuid

# Timezone support for 5 PM EST daily reset
try:
    import pytz
    PYTZ_AVAILABLE = True
except ImportError:
    PYTZ_AVAILABLE = False

# Market simulation for realistic fills
try:
    from .market_simulation import (
        MarketSimulator,
        FillResult,
        get_default_simulator,
        TradingSession,
        MarketCondition
    )
    MARKET_SIM_AVAILABLE = True
except ImportError:
    MARKET_SIM_AVAILABLE = False

logger = logging.getLogger(__name__)


def get_price_decimals(symbol: str) -> int:
    """Get appropriate decimal places for price display based on symbol type."""
    symbol_upper = symbol.upper().replace('.X', '')
    # Forex pairs need 4-5 decimals (JPY pairs use 2-3)
    if 'JPY' in symbol_upper:
        return 3
    elif any(fx in symbol_upper for fx in ['EUR', 'GBP', 'AUD', 'NZD', 'CAD', 'CHF']):
        return 5
    # Metals
    elif 'XAU' in symbol_upper:
        return 2
    elif 'XAG' in symbol_upper:
        return 3
    # Indices
    elif any(idx in symbol_upper for idx in ['NAS', 'SPX', 'US500', 'US30', 'UK100']):
        return 2
    # Crypto (BTC, ETH, LTC, SOL, BCH, BNB, XRP, DOGE, ADA, DOT, AVAX, LINK, MATIC)
    elif any(c in symbol_upper for c in ['BTC', 'ETH', 'LTC', 'SOL', 'BCH', 'BNB', 'XRP', 'DOGE', 'ADA', 'DOT', 'AVAX', 'LINK', 'MATIC']):
        return 2
    # Default
    return 2


def get_contract_size(symbol: str) -> float:
    """
    Get contract size (units per lot) for P&L calculation.

    Standard contract sizes:
    - Forex pairs: 100,000 units (1 lot = 100,000 base currency)
    - Gold (XAU): 100 oz per lot
    - Silver (XAG): 5,000 oz per lot
    - Oil (USOIL/WTI): 100 barrels per lot (CFD)
    - Indices: typically 1 per point
    - Stocks: 1 share per lot (CFD)
    - Crypto: 1 unit per lot
    """
    symbol_upper = symbol.upper().replace('.X', '')

    # Metals
    if 'XAU' in symbol_upper:
        return 100.0  # 100 oz per lot
    elif 'XAG' in symbol_upper:
        return 5000.0  # 5000 oz per lot

    # Oil/Energy
    if any(oil in symbol_upper for oil in ['USOIL', 'WTI', 'BRENT', 'CRUDE', 'OIL', 'XTI', 'XBR']):
        return 100.0  # 100 barrels per lot (CFD standard) - includes XTIUSD/XBRUSD (THE5ERS)

    # US Stocks (CFD = 1 share per lot)
    stock_symbols = ['AAPL', 'NVDA', 'TSLA', 'JPM', 'MSFT', 'AMZN', 'META', 'NFLX',
                     'AMD', 'INTC', 'BA', 'DIS', 'V', 'MA', 'PYPL', 'SQ', 'COIN', 'HOOD']
    if any(stock in symbol_upper for stock in stock_symbols):
        return 1.0  # 1 share per lot

    # Forex pairs (standard lot = 100,000 units)
    # Check forex AFTER stocks to avoid false matches (e.g., USDJPY vs stock symbols)
    forex_pairs = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'NZDUSD', 'USDCAD',
                   'EURGBP', 'EURJPY', 'GBPJPY', 'AUDJPY', 'CADJPY', 'CHFJPY', 'NZDJPY',
                   'EURAUD', 'EURNZD', 'EURCAD', 'EURCHF', 'GBPAUD', 'GBPNZD', 'GBPCAD', 'GBPCHF',
                   'AUDNZD', 'AUDCAD', 'AUDCHF', 'NZDCAD', 'NZDCHF', 'CADCHF']
    if any(pair in symbol_upper for pair in forex_pairs):
        return 100000.0

    # Fallback forex check by currency
    forex_bases = ['EUR', 'GBP', 'AUD', 'NZD', 'CAD', 'CHF', 'JPY']
    if any(fx in symbol_upper for fx in forex_bases) and 'USD' in symbol_upper:
        return 100000.0

    # Indices (varies, but typically small multiplier)
    if any(idx in symbol_upper for idx in ['NAS', 'SPX', 'US500', 'US30', 'UK100', 'DAX', 'USTEC', 'DOW']):
        return 1.0  # Index points

    # Crypto (BTC, ETH, LTC, SOL, BCH, BNB, XRP, DOGE, ADA, DOT, AVAX, LINK, MATIC)
    if any(c in symbol_upper for c in ['BTC', 'ETH', 'LTC', 'SOL', 'BCH', 'BNB', 'XRP', 'DOGE', 'ADA', 'DOT', 'AVAX', 'LINK', 'MATIC']):
        return 1.0  # 1 coin per lot

    # Default for unknown symbols
    return 1.0


class PositionStatus(Enum):
    """Position status."""
    OPEN = "open"
    CLOSED_STOP = "closed_stop"
    CLOSED_TARGET = "closed_target"
    CLOSED_MANUAL = "closed_manual"
    CLOSED_GUARDIAN = "closed_guardian"
    PARTIAL_CLOSE = "partial_close"  # For partial take profits


# Profit-based trailing stop thresholds (in dollars)
# SCALED FOR STANDARD LOTS: With 0.1-1.0 lot positions, P&L swings are larger
# Lock in profit aggressively to protect gains
PROFIT_TRAIL_THRESHOLDS = [25, 50, 100, 150, 200, 300, 400, 500, 750, 1000]

# Pyramiding thresholds (add to winners)
# SCALED FOR STANDARD LOTS: Only pyramid on significant profit
PYRAMID_THRESHOLDS = [
    {"profit": 100, "add_pct": 0.25},  # At +$100: add 25% more
    {"profit": 250, "add_pct": 0.25},  # At +$250: add 25% more
]
MAX_PYRAMIDS = 2  # Max pyramid additions per trade

# Scale-in threshold (add on pullbacks)
SCALE_IN_PULLBACK_PCT = 0.003  # 0.3% pullback triggers scale-in
SCALE_IN_ADD_PCT = 0.50  # Add 50% more size on scale-in

# Fast re-entry after close
RE_ENTRY_COOLDOWN_SECONDS = 30  # Wait 30 seconds before re-entry
RE_ENTRY_WINDOW_SECONDS = 300   # Only re-enter within 5 min of close

# ============================================================================
# GFT INSTANT GOAT COMPLIANCE - MINIMAL
# ============================================================================
MAX_TRADE_IDEA_RISK_PCT = 2.0   # Max 2% per trade idea (base + pyramids + scale-ins)

# CRITICAL: GFT floating loss limits (account death prevention)
GFT_FLOATING_LOSS_BREACH_PCT = 2.0    # GFT closes account at -2% floating
GFT_FLOATING_LOSS_GUARDIAN_PCT = 1.8  # Close all positions at -1.8% (buffer)
GFT_FLOATING_LOSS_BLOCK_PCT = 1.5     # Block new trades at -1.5% floating


class TradeDirection(Enum):
    """Trade direction."""
    LONG = "long"
    SHORT = "short"


@dataclass
class PaperPosition:
    """Paper trading position."""
    id: str
    symbol: str
    direction: TradeDirection
    size: float
    entry_price: float
    entry_time: datetime
    stop_loss: float
    take_profit: float

    # Optional trailing stop
    trailing_stop: Optional[float] = None
    trailing_trigger: Optional[float] = None  # Price to start trailing

    # Current state
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    highest_price: float = 0.0  # For trailing stop
    lowest_price: float = 0.0   # For trailing stop

    # Profit-based trailing stop tracking
    highest_profit: float = 0.0  # Highest unrealized P&L reached (in $)
    locked_profit_level: int = 0  # Index into PROFIT_TRAIL_THRESHOLDS (0 = none)
    original_stop_loss: float = 0.0  # Store original SL before modifications

    # Partial take profit tracking
    original_size: float = 0.0  # Original position size before partials
    partial_closes: List = field(default_factory=list)  # List of {size, price, pnl, time}
    first_tp_taken: bool = False  # Whether 50% has been closed at first TP

    # Pyramiding tracking (add to winners)
    pyramid_count: int = 0  # Number of pyramid additions made
    pyramid_adds: List = field(default_factory=list)  # List of {size, price, time, profit_at_add}
    pyramid_breakeven_set: bool = False  # Whether SL moved to BE after first pyramid

    # Scale-in tracking (add on pullbacks)
    scale_in_done: bool = False  # Whether scale-in has been used
    scale_in_info: Optional[Dict] = None  # {size, price, time}
    best_price_after_entry: float = 0.0  # Best price seen (for detecting pullback)

    # GFT Trade Idea Risk Tracking (base + pyramids + scale-ins must stay ≤ 2%)
    trade_idea_risk_pct: float = 0.0  # Total risk % used by this trade idea

    # Closure info
    status: PositionStatus = PositionStatus.OPEN
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    realized_pnl: float = 0.0

    # Metadata
    signal_info: Dict = field(default_factory=dict)
    comment: str = ""

    def __post_init__(self):
        """Initialize tracking fields after creation."""
        if self.original_size == 0.0:
            self.original_size = self.size
        if self.original_stop_loss == 0.0:
            self.original_stop_loss = self.stop_loss

    def update_price(self, price: float) -> None:
        """Update position with current price."""
        self.current_price = price

        # Track extremes for trailing stop
        if price > self.highest_price:
            self.highest_price = price
        if price < self.lowest_price or self.lowest_price == 0:
            self.lowest_price = price

        # Calculate unrealized P&L with proper contract size
        contract_size = get_contract_size(self.symbol)
        if self.direction == TradeDirection.LONG:
            self.unrealized_pnl = (price - self.entry_price) * self.size * contract_size
        else:
            self.unrealized_pnl = (self.entry_price - price) * self.size * contract_size

        # Track highest profit reached (for profit-based trailing)
        if self.unrealized_pnl > self.highest_profit:
            self.highest_profit = self.unrealized_pnl

        # P&L percentage based on notional value
        notional = self.entry_price * self.size * contract_size
        self.unrealized_pnl_pct = (self.unrealized_pnl / notional * 100) if notional > 0 else 0

        # Update profit-based trailing stop
        self._update_profit_trailing_stop()

    def _update_profit_trailing_stop(self) -> None:
        """
        Update stop loss based on profit thresholds.

        Logic:
        - At +$100: move SL to breakeven
        - At +$200: move SL to +$100
        - At +$300: move SL to +$200
        - Continue stepping up, never step down
        """
        if self.status != PositionStatus.OPEN or self.highest_profit <= 0:
            return

        contract_size = get_contract_size(self.symbol)
        dec = get_price_decimals(self.symbol)

        # Find the highest threshold we've crossed
        new_level = 0
        for i, threshold in enumerate(PROFIT_TRAIL_THRESHOLDS):
            if self.highest_profit >= threshold:
                new_level = i + 1  # 1-indexed (0 = no threshold crossed)

        # Only update if we've crossed a new higher level
        if new_level > self.locked_profit_level:
            old_level = self.locked_profit_level
            self.locked_profit_level = new_level

            # Calculate new stop loss that locks in the previous threshold's profit
            if new_level == 1:
                # First threshold ($100): move to breakeven
                locked_profit_price = 0
            else:
                # Lock in previous threshold (e.g., at $200, lock in $100)
                locked_profit_price = PROFIT_TRAIL_THRESHOLDS[new_level - 2]

            # Calculate the price that gives us locked_profit_price profit
            price_diff = locked_profit_price / (self.size * contract_size) if (self.size * contract_size) > 0 else 0

            if self.direction == TradeDirection.LONG:
                new_stop = self.entry_price + price_diff
                if new_stop > self.stop_loss:  # Never move stop down
                    old_stop = self.stop_loss
                    self.stop_loss = new_stop
                    logger.info(
                        f"[PROFIT TRAIL] {self.symbol} SL moved: ${old_stop:.{dec}f} -> ${new_stop:.{dec}f} "
                        f"(locked ${locked_profit_price} at ${self.highest_profit:.0f} profit)"
                    )
            else:  # SHORT
                new_stop = self.entry_price - price_diff
                if new_stop < self.stop_loss:  # Never move stop up for shorts
                    old_stop = self.stop_loss
                    self.stop_loss = new_stop
                    logger.info(
                        f"[PROFIT TRAIL] {self.symbol} SL moved: ${old_stop:.{dec}f} -> ${new_stop:.{dec}f} "
                        f"(locked ${locked_profit_price} at ${self.highest_profit:.0f} profit)"
                    )

    def check_stop_target(self, high: float, low: float) -> Optional[PositionStatus]:
        """
        Check if stop or target hit using bar high/low.

        Returns PositionStatus if closed, None if still open.
        Note: Partial take profits are handled separately in executor.
        """
        if self.status != PositionStatus.OPEN:
            return None

        if self.direction == TradeDirection.LONG:
            # Update highest price
            if high > self.highest_price:
                self.highest_price = high

            # Check stop loss (may have been moved by profit trailing)
            if low <= self.stop_loss:
                return PositionStatus.CLOSED_STOP

            # Check take profit (full close if no partial taken, or runner TP)
            if high >= self.take_profit:
                return PositionStatus.CLOSED_TARGET

        else:  # SHORT position
            # Update lowest price
            if low < self.lowest_price or self.lowest_price == 0:
                self.lowest_price = low

            # Check stop loss
            if high >= self.stop_loss:
                return PositionStatus.CLOSED_STOP

            # Check take profit
            if low <= self.take_profit:
                return PositionStatus.CLOSED_TARGET

        return None

    def check_partial_tp(self, current_price: float) -> Optional[Dict]:
        """
        Check if first partial take profit should trigger.

        Returns dict with partial close info if triggered, None otherwise.
        At first TP (0.5 ATR): close 50%, move SL to breakeven.
        """
        if self.status != PositionStatus.OPEN or self.first_tp_taken:
            return None

        # Check if we've reached take profit level
        if self.direction == TradeDirection.LONG:
            if current_price >= self.take_profit:
                # Close 50% at TP
                close_size = self.size * 0.5
                contract_size = get_contract_size(self.symbol)
                partial_pnl = (current_price - self.entry_price) * close_size * contract_size

                # Mark first TP taken
                self.first_tp_taken = True

                # Reduce position size
                self.size -= close_size

                # Move SL to breakeven
                self.stop_loss = self.entry_price

                # Set new TP for runner (2x original distance)
                original_tp_dist = self.take_profit - self.entry_price
                self.take_profit = self.entry_price + (original_tp_dist * 2)

                # Record partial close
                partial_record = {
                    "size": close_size,
                    "price": current_price,
                    "pnl": partial_pnl,
                    "time": datetime.now().isoformat(),
                    "type": "first_tp_50pct"
                }
                self.partial_closes.append(partial_record)

                logger.info(
                    f"[PARTIAL TP] {self.symbol} closed 50% ({close_size:.4f} lots) @ {current_price:.{get_price_decimals(self.symbol)}f} "
                    f"P&L=${partial_pnl:.2f}, SL->BE, remaining {self.size:.4f} lots"
                )

                return partial_record

        else:  # SHORT
            if current_price <= self.take_profit:
                # Close 50% at TP
                close_size = self.size * 0.5
                contract_size = get_contract_size(self.symbol)
                partial_pnl = (self.entry_price - current_price) * close_size * contract_size

                # Mark first TP taken
                self.first_tp_taken = True

                # Reduce position size
                self.size -= close_size

                # Move SL to breakeven
                self.stop_loss = self.entry_price

                # Set new TP for runner (2x original distance)
                original_tp_dist = self.entry_price - self.take_profit
                self.take_profit = self.entry_price - (original_tp_dist * 2)

                # Record partial close
                partial_record = {
                    "size": close_size,
                    "price": current_price,
                    "pnl": partial_pnl,
                    "time": datetime.now().isoformat(),
                    "type": "first_tp_50pct"
                }
                self.partial_closes.append(partial_record)

                logger.info(
                    f"[PARTIAL TP] {self.symbol} closed 50% ({close_size:.4f} lots) @ {current_price:.{get_price_decimals(self.symbol)}f} "
                    f"P&L=${partial_pnl:.2f}, SL->BE, remaining {self.size:.4f} lots"
                )

                return partial_record

        return None

    def check_pyramid(self, current_price: float, account_equity: float = 0.0) -> Optional[Dict]:
        """
        Check if we should pyramid (add to winner).

        Returns dict with pyramid info if triggered, None otherwise.
        At +$100: add 50% more, move SL to breakeven
        At +$200: add 25% more

        GFT COMPLIANCE: Blocks pyramid if total trade idea risk would exceed 2%
        """
        if self.status != PositionStatus.OPEN:
            return None
        if self.pyramid_count >= MAX_PYRAMIDS:
            return None

        # Check if we've reached the next pyramid threshold
        for i, threshold in enumerate(PYRAMID_THRESHOLDS):
            if i < self.pyramid_count:
                continue  # Already pyramided at this level

            if self.unrealized_pnl >= threshold["profit"]:
                add_size = self.original_size * threshold["add_pct"]

                # GFT COMPLIANCE: Check if pyramid would exceed 2% trade idea risk
                if account_equity > 0:
                    contract_size = get_contract_size(self.symbol)
                    stop_dist = abs(current_price - self.stop_loss)
                    add_risk = (stop_dist * add_size * contract_size / account_equity) * 100
                    new_total_risk = self.trade_idea_risk_pct + add_risk

                    if new_total_risk > MAX_TRADE_IDEA_RISK_PCT:
                        logger.warning(
                            f"[PYRAMID BLOCKED] {self.symbol} - would exceed 2% trade idea cap "
                            f"(current {self.trade_idea_risk_pct:.2f}% + add {add_risk:.2f}% = {new_total_risk:.2f}%)"
                        )
                        return None

                    # Update risk tracking
                    self.trade_idea_risk_pct = new_total_risk

                self.pyramid_count += 1

                # Record pyramid
                pyramid_record = {
                    "size": add_size,
                    "price": current_price,
                    "time": datetime.now().isoformat(),
                    "profit_at_add": self.unrealized_pnl,
                    "threshold": threshold["profit"]
                }
                self.pyramid_adds.append(pyramid_record)

                # Move SL to breakeven on first pyramid
                if not self.pyramid_breakeven_set:
                    self.stop_loss = self.entry_price
                    self.pyramid_breakeven_set = True

                # Increase position size
                self.size += add_size

                logger.info(
                    f"[PYRAMID] {self.symbol} added {add_size:.4f} lots @ {current_price:.{get_price_decimals(self.symbol)}f} "
                    f"(+${self.unrealized_pnl:.0f} profit), total size now {self.size:.4f} lots, risk {self.trade_idea_risk_pct:.1f}%"
                )

                return pyramid_record

        return None

    def check_scale_in(self, current_price: float, signal_still_valid: bool, account_equity: float = 0.0) -> Optional[Dict]:
        """
        Check if we should scale-in on pullback.

        Returns dict with scale-in info if triggered, None otherwise.
        After entry, if price pulls back 0.3% against position but signal still valid,
        add 50% more at better price.

        GFT COMPLIANCE: Blocks scale-in if total trade idea risk would exceed 2%
        """
        if self.status != PositionStatus.OPEN:
            return None
        if self.scale_in_done:
            return None
        if not signal_still_valid:
            return None

        contract_size = get_contract_size(self.symbol)
        dec = get_price_decimals(self.symbol)

        # Pre-calculate add size and risk for compliance check
        add_size = self.original_size * SCALE_IN_ADD_PCT

        # GFT COMPLIANCE: Check if scale-in would exceed 2% trade idea risk
        if account_equity > 0:
            stop_dist = abs(current_price - self.stop_loss)
            add_risk = (stop_dist * add_size * contract_size / account_equity) * 100
            new_total_risk = self.trade_idea_risk_pct + add_risk

            if new_total_risk > MAX_TRADE_IDEA_RISK_PCT:
                logger.warning(
                    f"[SCALE-IN BLOCKED] {self.symbol} - would exceed 2% trade idea cap "
                    f"(current {self.trade_idea_risk_pct:.2f}% + add {add_risk:.2f}% = {new_total_risk:.2f}%)"
                )
                return None

        if self.direction == TradeDirection.LONG:
            # Track best price (highest for longs)
            if current_price > self.best_price_after_entry:
                self.best_price_after_entry = current_price

            # Check for pullback from best price
            if self.best_price_after_entry > 0:
                pullback_pct = (self.best_price_after_entry - current_price) / self.best_price_after_entry
                if pullback_pct >= SCALE_IN_PULLBACK_PCT and current_price < self.entry_price:
                    # Scale-in at better price
                    self.scale_in_done = True
                    self.size += add_size

                    # Update risk tracking
                    if account_equity > 0:
                        stop_dist = abs(current_price - self.stop_loss)
                        add_risk = (stop_dist * add_size * contract_size / account_equity) * 100
                        self.trade_idea_risk_pct += add_risk

                    # Calculate new average entry
                    old_cost = self.entry_price * (self.size - add_size)
                    new_cost = current_price * add_size
                    self.entry_price = (old_cost + new_cost) / self.size

                    scale_in_record = {
                        "size": add_size,
                        "price": current_price,
                        "time": datetime.now().isoformat(),
                        "pullback_pct": pullback_pct * 100
                    }
                    self.scale_in_info = scale_in_record

                    logger.info(
                        f"[SCALE-IN] {self.symbol} added {add_size:.4f} lots @ {current_price:.{dec}f} "
                        f"(pullback {pullback_pct*100:.2f}%), risk {self.trade_idea_risk_pct:.1f}%"
                    )

                    return scale_in_record

        else:  # SHORT
            # Track best price (lowest for shorts)
            if self.best_price_after_entry == 0 or current_price < self.best_price_after_entry:
                self.best_price_after_entry = current_price

            # Check for pullback from best price
            if self.best_price_after_entry > 0:
                pullback_pct = (current_price - self.best_price_after_entry) / self.best_price_after_entry
                if pullback_pct >= SCALE_IN_PULLBACK_PCT and current_price > self.entry_price:
                    # Scale-in at better price
                    self.scale_in_done = True
                    self.size += add_size

                    # Update risk tracking
                    if account_equity > 0:
                        stop_dist = abs(current_price - self.stop_loss)
                        add_risk = (stop_dist * add_size * contract_size / account_equity) * 100
                        self.trade_idea_risk_pct += add_risk

                    # Calculate new average entry
                    old_cost = self.entry_price * (self.size - add_size)
                    new_cost = current_price * add_size
                    self.entry_price = (old_cost + new_cost) / self.size

                    scale_in_record = {
                        "size": add_size,
                        "price": current_price,
                        "time": datetime.now().isoformat(),
                        "pullback_pct": pullback_pct * 100
                    }
                    self.scale_in_info = scale_in_record

                    logger.info(
                        f"[SCALE-IN] {self.symbol} added {add_size:.4f} lots @ {current_price:.{dec}f} "
                        f"(pullback {pullback_pct*100:.2f}%), risk {self.trade_idea_risk_pct:.1f}%"
                    )

                    return scale_in_record

        return None

    def close(self, exit_price: float, status: PositionStatus) -> float:
        """Close position and calculate realized P&L."""
        self.exit_price = exit_price
        self.exit_time = datetime.now()
        self.status = status

        # Calculate realized P&L with proper contract size
        contract_size = get_contract_size(self.symbol)
        if self.direction == TradeDirection.LONG:
            self.realized_pnl = (exit_price - self.entry_price) * self.size * contract_size
        else:
            self.realized_pnl = (self.entry_price - exit_price) * self.size * contract_size

        # Add any partial close P&L to realized
        partial_pnl = sum(p.get("pnl", 0) for p in self.partial_closes)
        self.realized_pnl += partial_pnl

        self.unrealized_pnl = 0.0
        return self.realized_pnl


@dataclass
class TradeRecord:
    """Record of a completed trade for logging."""
    id: str
    symbol: str
    direction: str
    size: float
    entry_price: float
    entry_time: str
    exit_price: float
    exit_time: str
    stop_loss: float
    take_profit: float
    realized_pnl: float
    realized_pnl_pct: float
    status: str
    duration_minutes: float
    signal_info: Dict
    comment: str


@dataclass
class AccountState:
    """Paper trading account state."""
    initial_balance: float
    balance: float
    equity: float
    open_positions: int
    unrealized_pnl: float
    realized_pnl: float

    # Drawdown tracking
    equity_hwm: float
    current_dd_pct: float
    max_dd_pct: float

    # Daily tracking
    daily_starting_equity: float
    daily_pnl: float
    daily_dd_pct: float

    # Statistics
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float


class PaperExecutor:
    """
    Paper trading executor with full position management and compliance.
    """

    def __init__(
        self,
        initial_balance: float = 10000.0,
        account_type: str = "GFT",
        account_name: str = "Paper",
        state_file: Optional[str] = None,
        config: Optional[Dict] = None,
        enable_realistic_fills: bool = True,
        fill_aggression: float = 1.0
    ):
        """
        Initialize paper executor.

        Args:
            initial_balance: Starting account balance
            account_type: "GFT" or "THE5ERS" for compliance rules
            account_name: Account identifier
            state_file: Path to save/load state (optional)
            config: Account configuration dict
            enable_realistic_fills: Enable spread/slippage simulation (default True)
            fill_aggression: Fill cost multiplier (1.0=realistic, 0.5=optimistic, 2.0=pessimistic)
        """
        self.initial_balance = initial_balance
        self.account_type = account_type.upper()
        self.account_name = account_name

        # Use absolute path for state file to avoid CWD issues
        if state_file:
            self.state_file = state_file
        else:
            # Get the repo root (parent of core/)
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.state_file = os.path.join(repo_root, "storage", "state", f"{account_name}_paper.json")

        self.config = config or {}

        # Realistic fill simulation
        self.enable_realistic_fills = enable_realistic_fills and MARKET_SIM_AVAILABLE
        self.fill_aggression = fill_aggression

        # Initialize market simulator if available
        self.market_simulator: Optional['MarketSimulator'] = None
        if self.enable_realistic_fills:
            try:
                self.market_simulator = MarketSimulator(
                    enable_slippage=True,
                    enable_dynamic_spreads=True,
                    enable_partial_fills=True,
                    enable_requotes=True,
                    aggression_factor=fill_aggression
                )
                logger.info(
                    f"[{account_name}] Realistic fill simulation ENABLED "
                    f"(aggression={fill_aggression})"
                )
            except Exception as e:
                logger.warning(f"[{account_name}] Market simulator init failed: {e}")
                self.enable_realistic_fills = False

        # Account state
        self.balance = initial_balance
        self.equity = initial_balance
        self.equity_hwm = initial_balance
        self.max_dd_pct = 0.0

        # Daily tracking (resets at 5PM EST for GFT)
        self.daily_starting_equity = initial_balance
        self.daily_pnl = 0.0
        self.daily_date = datetime.now().date()
        self.last_daily_reset: Optional[datetime] = None  # Track last reset time

        # Trading blocked flag (set when DD breaches guardian)
        self.trading_blocked = False
        self.trading_blocked_reason: Optional[str] = None
        self.trading_blocked_until: Optional[datetime] = None

        # Positions
        self.open_positions: Dict[str, PaperPosition] = {}
        self.closed_positions: List[PaperPosition] = []
        self.trade_history: List[TradeRecord] = []

        # Fast re-entry tracking {symbol: {close_time, direction, close_price, signal_info}}
        self.re_entry_candidates: Dict[str, Dict] = {}

        # Statistics
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_wins = 0.0
        self.total_losses = 0.0

        # Fill simulation statistics
        self.total_spread_cost = 0.0  # Total spread cost paid (USD estimate)
        self.total_slippage_cost = 0.0  # Total slippage cost (USD estimate)
        self.partial_fill_count = 0
        self.requote_count = 0

        # Compliance
        self._init_compliance()

        # Load saved state if exists
        self._load_state()

        logger.info(
            f"[{account_name}] Paper executor initialized: "
            f"${initial_balance:.2f}, type={account_type}, realistic_fills={self.enable_realistic_fills}"
        )

    def _init_compliance(self):
        """Initialize compliance limits based on account type."""
        if self.account_type == "GFT":
            self.max_floating_loss_pct = 2.0
            self.guardian_floating_pct = 1.8
            self.max_daily_dd_pct = 3.0
            self.guardian_daily_dd_pct = 2.5
            self.max_total_dd_pct = 6.0
            self.guardian_total_dd_pct = 5.0
            self.daily_profit_cap = 3000.0
            self.min_trade_duration_seconds = 120  # 2 min minimum for GFT
        else:  # THE5ERS
            self.max_floating_loss_pct = 10.0  # No per-trade limit
            self.guardian_floating_pct = 10.0
            self.max_daily_dd_pct = 5.0
            self.guardian_daily_dd_pct = 4.0
            self.max_total_dd_pct = 10.0
            self.guardian_total_dd_pct = 8.0
            self.daily_profit_cap = float('inf')
            self.min_trade_duration_seconds = 0  # No min for The5ers

    def _calculate_total_dd(self) -> float:
        """
        Calculate total drawdown based on account type.

        CRITICAL DIFFERENCE:
        - GFT: TRAILING drawdown from equity high-water mark (HWM moves up)
        - THE5ERS: ABSOLUTE/STATIC drawdown from initial balance (never changes)

        Returns:
            Total drawdown as percentage (0-100)
        """
        if self.account_type == "THE5ERS":
            # THE5ERS: STATIC DD from initial balance (10% max from $5K = $500 loss ever)
            if self.initial_balance <= 0:
                return 0.0
            dd = ((self.initial_balance - self.equity) / self.initial_balance) * 100
        else:
            # GFT: TRAILING DD from equity HWM (6% max, but HWM moves up with profits)
            if self.equity_hwm <= 0:
                return 0.0
            dd = ((self.equity_hwm - self.equity) / self.equity_hwm) * 100

        return max(0.0, dd)  # DD can't be negative

    def open_position(
        self,
        symbol: str,
        direction: str,
        size: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        signal_info: Optional[Dict] = None,
        comment: str = "",
        volatility: float = 0.0
    ) -> Tuple[bool, str, Optional[PaperPosition]]:
        """
        Open a new paper position with realistic fill simulation.

        Args:
            symbol: Trading symbol
            direction: "buy"/"long" or "sell"/"short"
            size: Position size
            entry_price: Requested entry price (mid price)
            stop_loss: Stop loss price
            take_profit: Take profit price
            signal_info: Signal metadata
            comment: Trade comment
            volatility: Current ATR% for spread/slippage calculation

        Returns:
            Tuple of (success, message, position)
        """
        # Normalize direction
        dir_enum = TradeDirection.LONG if direction.lower() in ("buy", "long") else TradeDirection.SHORT

        # Pre-trade compliance checks
        compliance_ok, compliance_msg = self._check_pre_trade_compliance(
            symbol, size, entry_price, stop_loss
        )
        if not compliance_ok:
            logger.warning(f"[{self.account_name}] Trade blocked: {compliance_msg}")
            return False, compliance_msg, None

        # =========================================================================
        # REALISTIC FILL SIMULATION
        # =========================================================================
        actual_entry_price = entry_price
        actual_size = size
        fill_info = {}

        if self.enable_realistic_fills and self.market_simulator:
            try:
                fill_result = self.market_simulator.get_fill_price(
                    symbol=symbol,
                    direction=direction,
                    size=size,
                    requested_price=entry_price,
                    volatility=volatility
                )

                if fill_result.success:
                    actual_entry_price = fill_result.fill_price
                    actual_size = fill_result.filled_size

                    # Track fill costs
                    fill_info = {
                        'spread_pips': fill_result.spread_pips,
                        'slippage_pips': fill_result.slippage_pips,
                        'total_cost_pips': fill_result.total_cost_pips,
                        'partial_fill': fill_result.partial_fill,
                        'requote': fill_result.requote,
                        'session': fill_result.session.value,
                        'condition': fill_result.condition.value,
                        'fill_latency_ms': fill_result.fill_latency_ms,
                    }

                    # Update statistics
                    if fill_result.partial_fill:
                        self.partial_fill_count += 1
                    if fill_result.requote:
                        self.requote_count += 1

                    # Estimate cost in USD (rough approximation)
                    pip_value = self._estimate_pip_value(symbol, actual_size)
                    self.total_spread_cost += fill_result.spread_pips * pip_value
                    self.total_slippage_cost += fill_result.slippage_pips * pip_value

                    dec = get_price_decimals(symbol)
                    logger.info(
                        f"[{self.account_name}] FILL: {symbol} {direction.upper()} "
                        f"requested={entry_price:.{dec}f} filled={actual_entry_price:.{dec}f} "
                        f"spread={fill_result.spread_pips:.1f}pips slip={fill_result.slippage_pips:.1f}pips "
                        f"session={fill_result.session.value}"
                    )

            except Exception as e:
                logger.debug(f"[{self.account_name}] Fill simulation error: {e}, using requested price")

        # Create position with actual fill price
        position = PaperPosition(
            id=str(uuid.uuid4())[:8],
            symbol=symbol,
            direction=dir_enum,
            size=actual_size,
            entry_price=actual_entry_price,
            entry_time=datetime.now(),
            stop_loss=stop_loss,
            take_profit=take_profit,
            current_price=actual_entry_price,
            highest_price=actual_entry_price,
            lowest_price=actual_entry_price,
            signal_info={**(signal_info or {}), **{'fill_info': fill_info}},
            comment=comment
        )

        # Calculate initial trade idea risk %
        contract_size = get_contract_size(symbol)
        stop_dist = abs(actual_entry_price - stop_loss)
        initial_risk = stop_dist * actual_size * contract_size
        position.trade_idea_risk_pct = (initial_risk / self.equity * 100) if self.equity > 0 else 0

        self.open_positions[position.id] = position
        self.total_trades += 1

        dec = get_price_decimals(symbol)
        logger.info(
            f"[{self.account_name}] PAPER OPEN: {dir_enum.value.upper()} {symbol} "
            f"size={actual_size:.4f} @ {actual_entry_price:.{dec}f} SL={stop_loss:.{dec}f} TP={take_profit:.{dec}f} "
            f"risk={position.trade_idea_risk_pct:.2f}%"
        )

        self._save_state()
        return True, "Position opened", position

    def _estimate_pip_value(self, symbol: str, size: float) -> float:
        """Estimate pip value in USD for cost tracking."""
        symbol_upper = symbol.upper().replace('.X', '')
        contract_size = get_contract_size(symbol)

        # Standard forex: pip value ≈ $10 per standard lot
        if any(fx in symbol_upper for fx in ['EUR', 'GBP', 'AUD', 'NZD', 'CAD', 'CHF', 'JPY']):
            return 10.0 * size  # $10 per pip per lot

        # Gold: pip value ≈ $10 per lot (0.10 = 1 pip)
        if 'XAU' in symbol_upper:
            return 10.0 * size

        # Silver: pip value ≈ $50 per lot
        if 'XAG' in symbol_upper:
            return 50.0 * size

        # Oil: pip value ≈ $1 per lot
        if any(oil in symbol_upper for oil in ['XTI', 'XBR', 'OIL', 'WTI']):
            return 1.0 * size

        # Default
        return 1.0 * size

    def update_positions(
        self,
        prices: Dict[str, Dict[str, float]]
    ) -> List[PaperPosition]:
        """
        Update all positions with current prices and check stops/targets.

        Args:
            prices: Dict of symbol -> {bid, ask, high, low} or just {price}

        Returns:
            List of positions that were closed
        """
        closed = []

        # Check for daily reset
        self._check_daily_reset()

        # STEP 1: Update ALL position prices first
        position_prices = {}  # Store {pos_id: (current, high, low)} for later checks
        for pos_id, pos in list(self.open_positions.items()):
            if pos.symbol not in prices:
                continue

            price_data = prices[pos.symbol]

            # Get current price (use bid for longs, ask for shorts)
            if isinstance(price_data, dict):
                if pos.direction == TradeDirection.LONG:
                    current = price_data.get('bid', price_data.get('price', price_data.get('close', 0)))
                else:
                    current = price_data.get('ask', price_data.get('price', price_data.get('close', 0)))
                high = price_data.get('high', current)
                low = price_data.get('low', current)
            else:
                current = high = low = price_data

            # Update position price (calculates unrealized P&L)
            pos.update_price(current)
            position_prices[pos_id] = (current, high, low)

        # Update equity after all position prices updated
        self._update_equity()

        # STEP 2: CRITICAL - Check TOTAL floating loss (GFT account death prevention)
        should_close, floating_pct, emergency_closed = self._check_total_floating_loss()
        if emergency_closed:
            closed.extend(emergency_closed)
            self._save_state()
            return closed  # All positions closed, nothing more to do

        # STEP 3: Process individual positions
        for pos_id, pos in list(self.open_positions.items()):
            if pos_id not in position_prices:
                continue

            current, high, low = position_prices[pos_id]

            # Check per-position floating loss (secondary check)
            if self._check_floating_loss_breach(pos):
                exit_price = pos.stop_loss  # Use stop as exit
                pnl = pos.close(exit_price, PositionStatus.CLOSED_GUARDIAN)
                self._record_trade(pos)
                del self.open_positions[pos_id]
                closed.append(pos)
                self._update_balance(pnl)
                logger.critical(
                    f"[{self.account_name}] GUARDIAN CLOSE: {pos.symbol} "
                    f"floating loss approaching -2% limit"
                )
                continue

            # Check partial take profit (50% at first TP)
            # GFT 2-MINUTE RULE: Don't take partial profits before 2 minutes
            time_since_entry = (datetime.now() - pos.entry_time).total_seconds()
            if self.min_trade_duration_seconds > 0 and time_since_entry < self.min_trade_duration_seconds:
                pass  # Skip partial TP check - too early
            else:
                partial_result = pos.check_partial_tp(current)
                if partial_result:
                    # Record partial P&L to balance
                    self._update_balance(partial_result["pnl"])
                    logger.info(
                        f"[{self.account_name}] PARTIAL CLOSE: {pos.symbol} "
                        f"50% @ {partial_result['price']:.{get_price_decimals(pos.symbol)}f} "
                        f"P&L=${partial_result['pnl']:.2f} (held {time_since_entry:.0f}s)"
                    )
                    # Don't delete position - still have 50% running

            # Check pyramiding (add to winners) - pass equity for 2% cap check
            pyramid_result = pos.check_pyramid(current, self.equity)
            if pyramid_result:
                logger.info(
                    f"[{self.account_name}] PYRAMID: {pos.symbol} "
                    f"added {pyramid_result['size']:.4f} lots at +${pyramid_result['profit_at_add']:.0f}"
                )
                # No balance update - just size increase

            # Check scale-in (add on pullback) - pass equity for 2% cap check
            time_since_entry = (datetime.now() - pos.entry_time).total_seconds()
            signal_still_valid = time_since_entry < 300  # Within 5 min of entry
            scale_in_result = pos.check_scale_in(current, signal_still_valid, self.equity)
            if scale_in_result:
                logger.info(
                    f"[{self.account_name}] SCALE-IN: {pos.symbol} "
                    f"added {scale_in_result['size']:.4f} lots on {scale_in_result['pullback_pct']:.1f}% pullback"
                )
                # No balance update - just size increase

            # Check stop/target
            close_status = pos.check_stop_target(high, low)

            if close_status:
                # GFT 2-MINUTE RULE: Don't close winners before 2 minutes
                # Profits from trades < 2 min are DEDUCTED by GFT
                # Losses still count regardless, so SL closes are allowed
                if close_status == PositionStatus.CLOSED_TARGET:
                    trade_duration = (datetime.now() - pos.entry_time).total_seconds()
                    if self.min_trade_duration_seconds > 0 and trade_duration < self.min_trade_duration_seconds:
                        remaining = self.min_trade_duration_seconds - trade_duration
                        logger.info(
                            f"[{self.account_name}] TP HIT but holding {pos.symbol} - "
                            f"only {trade_duration:.0f}s held, need {remaining:.0f}s more for GFT 2-min rule"
                        )
                        continue  # Don't close yet, let it run

                if close_status == PositionStatus.CLOSED_STOP:
                    exit_price = pos.stop_loss
                else:
                    exit_price = pos.take_profit

                # =========================================================================
                # REALISTIC STOP/TARGET EXIT SIMULATION
                # Stop losses often slip in real markets during fast moves
                # Take profits usually fill at or better than target
                # =========================================================================
                actual_exit_price = exit_price

                if self.enable_realistic_fills and self.market_simulator:
                    try:
                        # Closing LONG = SELL, closing SHORT = BUY
                        close_direction = "sell" if pos.direction == TradeDirection.LONG else "buy"

                        # For stops, increase aggression (more slippage during fast moves)
                        # For TPs, decrease aggression (limit orders fill better)
                        temp_aggression = self.fill_aggression
                        if close_status == PositionStatus.CLOSED_STOP:
                            # Stops slip more - simulate 1.5x aggression
                            self.market_simulator.aggression_factor = self.fill_aggression * 1.5
                        else:
                            # TPs fill better - simulate 0.5x aggression
                            self.market_simulator.aggression_factor = self.fill_aggression * 0.5

                        fill_result = self.market_simulator.get_fill_price(
                            symbol=pos.symbol,
                            direction=close_direction,
                            size=pos.size,
                            requested_price=exit_price,
                            volatility=0.002  # Assume moderate volatility at stop/target
                        )

                        # Restore original aggression
                        self.market_simulator.aggression_factor = temp_aggression

                        if fill_result.success:
                            actual_exit_price = fill_result.fill_price

                            # Track exit fill costs
                            pip_value = self._estimate_pip_value(pos.symbol, pos.size)
                            self.total_spread_cost += fill_result.spread_pips * pip_value
                            self.total_slippage_cost += fill_result.slippage_pips * pip_value

                    except Exception as e:
                        logger.debug(f"[{self.account_name}] Stop/target fill sim error: {e}")

                pnl = pos.close(actual_exit_price, close_status)
                self._record_trade(pos)
                del self.open_positions[pos_id]
                closed.append(pos)
                self._update_balance(pnl)

                dec = get_price_decimals(pos.symbol)
                trade_duration = (pos.exit_time - pos.entry_time).total_seconds()
                slip_info = ""
                if self.enable_realistic_fills and actual_exit_price != exit_price:
                    slip_info = f" (slipped from {exit_price:.{dec}f})"
                logger.info(
                    f"[{self.account_name}] PAPER CLOSE: {pos.symbol} "
                    f"{close_status.value} @ {actual_exit_price:.{dec}f}{slip_info} P&L=${pnl:.2f} "
                    f"(held {trade_duration:.0f}s)"
                )

                # Track for fast re-entry
                self.re_entry_candidates[pos.symbol] = {
                    "close_time": datetime.now(),
                    "direction": pos.direction.value,
                    "close_price": actual_exit_price,
                    "signal_info": pos.signal_info,
                    "original_size": pos.original_size
                }
                logger.debug(f"[{self.account_name}] RE-ENTRY: {pos.symbol} marked for potential re-entry")

        # Update equity
        self._update_equity()

        # Check account-level compliance - may force-close positions
        emergency_closed = self._check_account_compliance()
        if emergency_closed:
            closed.extend(emergency_closed)

        if closed:
            self._save_state()

        return closed

    def close_position(
        self,
        position_id: str,
        exit_price: float,
        reason: str = "manual",
        volatility: float = 0.0
    ) -> Tuple[bool, float]:
        """
        Manually close a position with realistic fill simulation.

        Args:
            position_id: Position ID to close
            exit_price: Requested exit price (mid price)
            reason: Close reason
            volatility: Current ATR% for spread/slippage calculation

        Returns:
            Tuple of (success, realized_pnl)
        """
        if position_id not in self.open_positions:
            return False, 0.0

        pos = self.open_positions[position_id]
        status = PositionStatus.CLOSED_MANUAL

        # =========================================================================
        # REALISTIC EXIT FILL SIMULATION
        # =========================================================================
        actual_exit_price = exit_price

        if self.enable_realistic_fills and self.market_simulator:
            try:
                # Closing a LONG = SELL, closing a SHORT = BUY
                close_direction = "sell" if pos.direction == TradeDirection.LONG else "buy"

                fill_result = self.market_simulator.get_fill_price(
                    symbol=pos.symbol,
                    direction=close_direction,
                    size=pos.size,
                    requested_price=exit_price,
                    volatility=volatility
                )

                if fill_result.success:
                    actual_exit_price = fill_result.fill_price

                    # Track exit fill costs
                    pip_value = self._estimate_pip_value(pos.symbol, pos.size)
                    self.total_spread_cost += fill_result.spread_pips * pip_value
                    self.total_slippage_cost += fill_result.slippage_pips * pip_value

                    dec = get_price_decimals(pos.symbol)
                    logger.debug(
                        f"[{self.account_name}] EXIT FILL: {pos.symbol} "
                        f"requested={exit_price:.{dec}f} filled={actual_exit_price:.{dec}f} "
                        f"spread={fill_result.spread_pips:.1f}pips slip={fill_result.slippage_pips:.1f}pips"
                    )

            except Exception as e:
                logger.debug(f"[{self.account_name}] Exit fill simulation error: {e}")

        pnl = pos.close(actual_exit_price, status)
        self._record_trade(pos)
        del self.open_positions[position_id]
        self._update_balance(pnl)

        dec = get_price_decimals(pos.symbol)
        logger.info(
            f"[{self.account_name}] PAPER CLOSE (manual): {pos.symbol} "
            f"@ {actual_exit_price:.{dec}f} P&L=${pnl:.2f} reason={reason}"
        )

        self._save_state()
        return True, pnl

    def close_all_positions(self, prices: Dict[str, float], reason: str = "close_all") -> float:
        """Close all open positions at current prices."""
        total_pnl = 0.0

        for pos_id in list(self.open_positions.keys()):
            pos = self.open_positions[pos_id]
            exit_price = prices.get(pos.symbol, pos.current_price)
            _, pnl = self.close_position(pos_id, exit_price, reason)
            total_pnl += pnl

        return total_pnl

    def check_re_entry(self, symbol: str, current_signal_direction: str) -> Optional[Dict]:
        """
        Check if fast re-entry should trigger for a symbol.

        Args:
            symbol: Trading symbol
            current_signal_direction: Current signal direction ("long" or "short")

        Returns:
            Re-entry info dict if should re-enter, None otherwise
        """
        if symbol not in self.re_entry_candidates:
            return None

        candidate = self.re_entry_candidates[symbol]
        now = datetime.now()
        close_time = candidate["close_time"]
        time_since_close = (now - close_time).total_seconds()

        # Check cooldown (minimum wait)
        if time_since_close < RE_ENTRY_COOLDOWN_SECONDS:
            return None

        # Check window (maximum wait)
        if time_since_close > RE_ENTRY_WINDOW_SECONDS:
            # Too old, remove candidate
            del self.re_entry_candidates[symbol]
            return None

        # Check if signal direction matches original trade direction
        if current_signal_direction != candidate["direction"]:
            # Signal reversed, no re-entry
            del self.re_entry_candidates[symbol]
            return None

        # Check if we already have a position in this symbol
        for pos in self.open_positions.values():
            if pos.symbol == symbol:
                # Already have position, no re-entry
                del self.re_entry_candidates[symbol]
                return None

        # All checks passed - re-entry is valid
        re_entry_info = {
            "symbol": symbol,
            "direction": candidate["direction"],
            "original_size": candidate["original_size"],
            "close_price": candidate["close_price"],
            "time_since_close": time_since_close,
            "signal_info": candidate["signal_info"]
        }

        # Remove from candidates (only re-enter once)
        del self.re_entry_candidates[symbol]

        logger.info(
            f"[{self.account_name}] RE-ENTRY TRIGGERED: {symbol} {candidate['direction']} "
            f"({time_since_close:.0f}s after close)"
        )

        return re_entry_info

    def get_account_state(self) -> AccountState:
        """Get current account state."""
        unrealized = sum(p.unrealized_pnl for p in self.open_positions.values())
        realized = self.balance - self.initial_balance

        # Calculate drawdown (uses account-type-specific calculation)
        current_dd = self._calculate_total_dd()
        daily_dd = ((self.daily_starting_equity - self.equity) / self.daily_starting_equity * 100) if self.daily_starting_equity > 0 else 0

        # Win/loss stats
        total = self.winning_trades + self.losing_trades
        win_rate = (self.winning_trades / total * 100) if total > 0 else 0
        avg_win = (self.total_wins / self.winning_trades) if self.winning_trades > 0 else 0
        avg_loss = (self.total_losses / self.losing_trades) if self.losing_trades > 0 else 0
        profit_factor = (self.total_wins / self.total_losses) if self.total_losses > 0 else float('inf')

        return AccountState(
            initial_balance=self.initial_balance,
            balance=self.balance,
            equity=self.equity,
            open_positions=len(self.open_positions),
            unrealized_pnl=unrealized,
            realized_pnl=realized,
            equity_hwm=self.equity_hwm,
            current_dd_pct=max(0, current_dd),
            max_dd_pct=self.max_dd_pct,
            daily_starting_equity=self.daily_starting_equity,
            daily_pnl=self.daily_pnl,
            daily_dd_pct=max(0, daily_dd),
            total_trades=self.total_trades,
            winning_trades=self.winning_trades,
            losing_trades=self.losing_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor
        )

    def get_fill_statistics(self) -> Dict[str, Any]:
        """
        Get fill simulation statistics.

        Returns statistics about spread/slippage costs incurred during paper trading.
        This helps understand what real trading costs would be.
        """
        stats = {
            'realistic_fills_enabled': self.enable_realistic_fills,
            'fill_aggression': self.fill_aggression,
            'total_spread_cost_usd': round(self.total_spread_cost, 2),
            'total_slippage_cost_usd': round(self.total_slippage_cost, 2),
            'total_fill_cost_usd': round(self.total_spread_cost + self.total_slippage_cost, 2),
            'partial_fill_count': self.partial_fill_count,
            'requote_count': self.requote_count,
        }

        # Add per-trade averages
        if self.total_trades > 0:
            # Each trade has entry + exit = 2 fills
            total_fills = self.total_trades * 2
            stats['avg_spread_cost_per_trade'] = round(self.total_spread_cost / self.total_trades, 2)
            stats['avg_slippage_cost_per_trade'] = round(self.total_slippage_cost / self.total_trades, 2)
            stats['avg_total_cost_per_trade'] = round(
                (self.total_spread_cost + self.total_slippage_cost) / self.total_trades, 2
            )

        # Add simulator stats if available
        if self.market_simulator:
            sim_stats = self.market_simulator.get_statistics()
            stats['simulator_stats'] = sim_stats

        return stats

    def get_open_positions(self) -> List[PaperPosition]:
        """Get list of open positions."""
        return list(self.open_positions.values())

    def get_trade_history(self) -> List[TradeRecord]:
        """Get completed trade history."""
        return self.trade_history

    def check_compliance(self) -> Tuple[bool, List[PaperPosition], Dict[str, Any]]:
        """
        Public method for active compliance monitoring.

        Call this on every scan cycle to:
        1. Check if daily reset is needed
        2. Update equity from current positions
        3. Check DD limits and force-close if breached
        4. Return compliance status

        Returns:
            Tuple of (is_compliant, emergency_closed_positions, dd_stats)
        """
        # Check for daily reset first
        self._check_daily_reset()

        # Update equity
        self._update_equity()

        # Calculate current stats (uses account-type-specific calculation)
        current_dd = self._calculate_total_dd()
        daily_dd = ((self.daily_starting_equity - self.equity) / self.daily_starting_equity * 100) if self.daily_starting_equity > 0 else 0

        dd_stats = {
            "current_dd_pct": current_dd,
            "daily_dd_pct": daily_dd,
            "guardian_total_dd_pct": self.guardian_total_dd_pct,
            "guardian_daily_dd_pct": self.guardian_daily_dd_pct,
            "max_total_dd_pct": self.max_total_dd_pct,
            "max_daily_dd_pct": self.max_daily_dd_pct,
            "trading_blocked": self.trading_blocked,
            "trading_blocked_reason": self.trading_blocked_reason,
            "open_positions": len(self.open_positions),
        }

        # Check compliance - this will force-close if needed
        emergency_closed = self._check_account_compliance()

        # Determine if compliant
        is_compliant = (
            current_dd < self.guardian_total_dd_pct and
            daily_dd < self.guardian_daily_dd_pct and
            not self.trading_blocked
        )

        return is_compliant, emergency_closed, dd_stats

    def _check_pre_trade_compliance(
        self,
        symbol: str,
        size: float,
        entry_price: float,
        stop_loss: float
    ) -> Tuple[bool, str]:
        """Check compliance before opening trade."""
        # Check if trading is blocked (DD breach earlier today)
        if self.trading_blocked:
            return False, f"Trading blocked: {self.trading_blocked_reason}"

        # CRITICAL: Block new trades if floating loss exceeds -1.5%
        if self.account_type == "GFT":
            floating_loss_pct = self.get_total_floating_loss_pct()
            if floating_loss_pct >= GFT_FLOATING_LOSS_BLOCK_PCT:
                return False, f"Floating loss {floating_loss_pct:.1f}% exceeds {GFT_FLOATING_LOSS_BLOCK_PCT}% - no new trades"

        # Check position limit
        max_positions = self.config.get('MAX_POSITIONS', 3)
        if len(self.open_positions) >= max_positions:
            return False, f"Max positions ({max_positions}) reached"

        # Check total DD guardian (uses account-type-specific calculation)
        current_dd = self._calculate_total_dd()
        if current_dd >= self.guardian_total_dd_pct:
            return False, f"Total DD guardian triggered ({current_dd:.1f}% >= {self.guardian_total_dd_pct}%)"

        # Check daily DD guardian
        daily_dd = ((self.daily_starting_equity - self.equity) / self.daily_starting_equity * 100) if self.daily_starting_equity > 0 else 0
        if daily_dd >= self.guardian_daily_dd_pct:
            return False, f"Daily DD guardian triggered ({daily_dd:.1f}% >= {self.guardian_daily_dd_pct}%)"

        # GFT: Check if stop would breach -2% floating loss
        if self.account_type == "GFT":
            stop_distance = abs(entry_price - stop_loss)
            potential_loss = stop_distance * size
            potential_loss_pct = (potential_loss / self.equity * 100) if self.equity > 0 else 100

            if potential_loss_pct > self.guardian_floating_pct:
                return False, f"Stop too wide for GFT ({potential_loss_pct:.1f}% > {self.guardian_floating_pct}%)"

        # Check daily profit cap (GFT)
        if self.daily_pnl >= self.daily_profit_cap * 0.9:
            return False, f"Approaching daily profit cap (${self.daily_pnl:.0f})"

        return True, "OK"

    def _check_floating_loss_breach(self, pos: PaperPosition) -> bool:
        """Check if position is approaching floating loss limit."""
        if self.account_type != "GFT":
            return False

        floating_pct = abs(pos.unrealized_pnl / self.equity * 100) if self.equity > 0 else 0

        # Only care about losses
        if pos.unrealized_pnl >= 0:
            return False

        return floating_pct >= self.guardian_floating_pct

    def _check_total_floating_loss(self) -> Tuple[bool, float, List[PaperPosition]]:
        """
        CRITICAL: Check TOTAL floating loss across ALL positions.

        GFT Instant Goat closes account IMMEDIATELY if floating loss hits -2%.
        This check runs on EVERY price update to prevent account death.

        Returns:
            Tuple of (should_emergency_close, floating_loss_pct, closed_positions)
        """
        if self.account_type != "GFT":
            return False, 0.0, []

        # Sum all unrealized P&L (negative = loss)
        total_unrealized = sum(pos.unrealized_pnl for pos in self.open_positions.values())

        # Calculate floating loss as % of equity (only care about losses)
        if total_unrealized >= 0 or self.equity <= 0:
            return False, 0.0, []

        floating_loss_pct = abs(total_unrealized / self.equity) * 100

        # GUARDIAN: Close ALL positions at -1.8% (buffer before -2% breach)
        if floating_loss_pct >= GFT_FLOATING_LOSS_GUARDIAN_PCT:
            logger.critical(
                f"[{self.account_name}] 🚨🚨🚨 FLOATING LOSS GUARDIAN: {floating_loss_pct:.2f}% "
                f"(total unrealized: ${total_unrealized:.2f}) - EMERGENCY CLOSE ALL!"
            )
            closed = self._emergency_close_all_positions("FLOATING_LOSS_GUARDIAN")
            self.trading_blocked = True
            self.trading_blocked_reason = f"Floating loss breach: {floating_loss_pct:.1f}%"
            return True, floating_loss_pct, closed

        # Warning at 1.5%
        if floating_loss_pct >= GFT_FLOATING_LOSS_BLOCK_PCT:
            logger.warning(
                f"[{self.account_name}] ⚠️ FLOATING LOSS WARNING: {floating_loss_pct:.2f}% "
                f"(total unrealized: ${total_unrealized:.2f}) - NEW TRADES BLOCKED"
            )

        return False, floating_loss_pct, []

    def get_total_floating_loss_pct(self) -> float:
        """Get current total floating loss as percentage of equity."""
        total_unrealized = sum(pos.unrealized_pnl for pos in self.open_positions.values())
        if total_unrealized >= 0 or self.equity <= 0:
            return 0.0
        return abs(total_unrealized / self.equity) * 100

    def _check_account_compliance(self) -> List[PaperPosition]:
        """
        Check account-level compliance and FORCE-CLOSE positions if DD breached.

        CRITICAL: This method now takes ACTION when limits are breached,
        not just logging warnings.

        Returns:
            List of positions that were emergency-closed
        """
        emergency_closed = []

        # Calculate current drawdowns (uses account-type-specific calculation for total DD)
        current_dd = self._calculate_total_dd()
        daily_dd = ((self.daily_starting_equity - self.equity) / self.daily_starting_equity * 100) if self.daily_starting_equity > 0 else 0

        # Check TOTAL DD guardian - FORCE CLOSE ALL
        if current_dd >= self.guardian_total_dd_pct and self.open_positions:
            logger.critical(
                f"[{self.account_name}] 🚨 TOTAL DD GUARDIAN BREACH: {current_dd:.1f}% >= {self.guardian_total_dd_pct}% "
                f"- FORCE CLOSING {len(self.open_positions)} POSITIONS"
            )
            emergency_closed.extend(self._emergency_close_all_positions("TOTAL_DD_GUARDIAN"))
            self.trading_blocked = True
            self.trading_blocked_reason = f"Total DD breach: {current_dd:.1f}%"
            self.trading_blocked_until = self._get_next_daily_reset()
            self._save_state()

        # Check DAILY DD guardian - FORCE CLOSE ALL
        elif daily_dd >= self.guardian_daily_dd_pct and self.open_positions:
            logger.critical(
                f"[{self.account_name}] 🚨 DAILY DD GUARDIAN BREACH: {daily_dd:.1f}% >= {self.guardian_daily_dd_pct}% "
                f"- FORCE CLOSING {len(self.open_positions)} POSITIONS"
            )
            emergency_closed.extend(self._emergency_close_all_positions("DAILY_DD_GUARDIAN"))
            self.trading_blocked = True
            self.trading_blocked_reason = f"Daily DD breach: {daily_dd:.1f}%"
            self.trading_blocked_until = self._get_next_daily_reset()
            self._save_state()

        # Log warning if approaching limits (even without positions)
        elif current_dd >= self.guardian_total_dd_pct * 0.8:
            logger.warning(
                f"[{self.account_name}] ⚠️ TOTAL DD WARNING: {current_dd:.1f}% approaching guardian {self.guardian_total_dd_pct}%"
            )
        elif daily_dd >= self.guardian_daily_dd_pct * 0.8:
            logger.warning(
                f"[{self.account_name}] ⚠️ DAILY DD WARNING: {daily_dd:.1f}% approaching guardian {self.guardian_daily_dd_pct}%"
            )

        return emergency_closed

    def _emergency_close_all_positions(self, reason: str) -> List[PaperPosition]:
        """
        Emergency close ALL open positions due to compliance breach.

        Args:
            reason: Reason for emergency closure (e.g., "DAILY_DD_GUARDIAN")

        Returns:
            List of closed positions
        """
        closed_positions = []

        for pos_id in list(self.open_positions.keys()):
            pos = self.open_positions[pos_id]

            # Use current price as exit (market close)
            exit_price = pos.current_price if pos.current_price > 0 else pos.entry_price

            # Close the position
            pnl = pos.close(exit_price, PositionStatus.CLOSED_GUARDIAN)
            pos.comment = f"EMERGENCY: {reason}"

            self._record_trade(pos)
            del self.open_positions[pos_id]
            closed_positions.append(pos)
            self._update_balance(pnl)

            dec = get_price_decimals(pos.symbol)
            logger.critical(
                f"[{self.account_name}] 🔴 EMERGENCY CLOSE: {pos.symbol} {pos.direction.value} "
                f"@ {exit_price:.{dec}f} P&L=${pnl:.2f} reason={reason}"
            )

        return closed_positions

    def _get_next_daily_reset(self) -> datetime:
        """Get the next 5 PM EST daily reset time."""
        if PYTZ_AVAILABLE:
            est = pytz.timezone('US/Eastern')
            now_est = datetime.now(est)

            # Next 5 PM EST
            reset_today = now_est.replace(hour=17, minute=0, second=0, microsecond=0)

            if now_est >= reset_today:
                # Already past 5 PM, next reset is tomorrow
                reset_today += timedelta(days=1)

            return reset_today.astimezone(pytz.UTC).replace(tzinfo=None)
        else:
            # Fallback: midnight local time
            tomorrow = datetime.now().date() + timedelta(days=1)
            return datetime.combine(tomorrow, datetime.min.time())

    def _update_balance(self, pnl: float):
        """Update balance after trade closes."""
        self.balance += pnl
        self.daily_pnl += pnl

        if pnl > 0:
            self.winning_trades += 1
            self.total_wins += pnl
        else:
            self.losing_trades += 1
            self.total_losses += abs(pnl)

        self._update_equity()

    def _update_equity(self):
        """Update equity and HWM."""
        unrealized = sum(p.unrealized_pnl for p in self.open_positions.values())
        self.equity = self.balance + unrealized

        # Update HWM (always tracked, but only used for GFT DD calculation)
        if self.equity > self.equity_hwm:
            self.equity_hwm = self.equity

        # Update max DD (uses account-type-specific calculation)
        current_dd = self._calculate_total_dd()
        if current_dd > self.max_dd_pct:
            self.max_dd_pct = current_dd

    def _check_daily_reset(self):
        """
        Check if daily stats should reset at 5 PM EST (GFT rule).

        GFT calculates daily drawdown from 5 PM EST to 5 PM EST,
        NOT midnight to midnight. This is critical for compliance.

        Weekend handling: Friday 5 PM to Sunday 5 PM is one "day"
        """
        now = datetime.now()

        if PYTZ_AVAILABLE and self.account_type == "GFT":
            # Use proper 5 PM EST reset for GFT accounts
            est = pytz.timezone('US/Eastern')
            now_est = datetime.now(est)

            # Calculate the current "trading day" based on 5 PM EST cutoff
            # If it's before 5 PM, we're in yesterday's trading day
            if now_est.hour < 17:
                trading_day = (now_est - timedelta(days=1)).date()
            else:
                trading_day = now_est.date()

            # Handle weekends: Friday 5 PM to Sunday 5 PM is same "day"
            # (Sunday is day 6, Saturday is day 5 in weekday())
            if trading_day.weekday() == 5:  # Saturday -> use Friday
                trading_day = trading_day - timedelta(days=1)
            elif trading_day.weekday() == 6:  # Sunday -> use Friday
                trading_day = trading_day - timedelta(days=2)

            # Check if we need to reset
            if self.last_daily_reset is None or trading_day != self.daily_date:
                old_pnl = self.daily_pnl
                old_date = self.daily_date

                self.daily_starting_equity = self.equity
                self.daily_pnl = 0.0
                self.daily_date = trading_day
                self.last_daily_reset = now

                # Clear trading block on daily reset
                if self.trading_blocked:
                    logger.info(
                        f"[{self.account_name}] ✅ Trading block cleared on daily reset"
                    )
                    self.trading_blocked = False
                    self.trading_blocked_reason = None
                    self.trading_blocked_until = None

                logger.info(
                    f"[{self.account_name}] 📅 DAILY RESET (5 PM EST): "
                    f"{old_date} -> {trading_day}, previous P&L ${old_pnl:.2f}, "
                    f"new starting equity ${self.daily_starting_equity:.2f}"
                )
                self._save_state()
        else:
            # Fallback: midnight reset for non-GFT or if pytz not available
            today = now.date()
            if today != self.daily_date:
                old_pnl = self.daily_pnl

                self.daily_starting_equity = self.equity
                self.daily_pnl = 0.0
                self.daily_date = today
                self.last_daily_reset = now

                # Clear trading block on daily reset
                if self.trading_blocked:
                    self.trading_blocked = False
                    self.trading_blocked_reason = None
                    self.trading_blocked_until = None

                logger.info(
                    f"[{self.account_name}] Daily reset: previous P&L ${old_pnl:.2f}"
                )

    def _record_trade(self, pos: PaperPosition):
        """Record completed trade to history."""
        duration = (pos.exit_time - pos.entry_time).total_seconds() / 60 if pos.exit_time else 0
        # P&L percentage based on notional value
        contract_size = get_contract_size(pos.symbol)
        notional = pos.entry_price * pos.size * contract_size
        pnl_pct = (pos.realized_pnl / notional * 100) if notional > 0 else 0

        record = TradeRecord(
            id=pos.id,
            symbol=pos.symbol,
            direction=pos.direction.value,
            size=pos.size,
            entry_price=pos.entry_price,
            entry_time=pos.entry_time.isoformat(),
            exit_price=pos.exit_price or 0,
            exit_time=pos.exit_time.isoformat() if pos.exit_time else "",
            stop_loss=pos.stop_loss,
            take_profit=pos.take_profit,
            realized_pnl=pos.realized_pnl,
            realized_pnl_pct=pnl_pct,
            status=pos.status.value,
            duration_minutes=duration,
            signal_info=pos.signal_info,
            comment=pos.comment
        )

        self.trade_history.append(record)
        self.closed_positions.append(pos)

    def _save_state(self):
        """Save current state to file."""
        try:
            os.makedirs(os.path.dirname(self.state_file), exist_ok=True)

            state = {
                "account_name": self.account_name,
                "account_type": self.account_type,
                "initial_balance": self.initial_balance,
                "balance": self.balance,
                "equity": self.equity,
                "equity_hwm": self.equity_hwm,
                "max_dd_pct": self.max_dd_pct,
                "daily_starting_equity": self.daily_starting_equity,
                "daily_pnl": self.daily_pnl,
                "daily_date": self.daily_date.isoformat() if isinstance(self.daily_date, date) else self.daily_date,
                "last_daily_reset": self.last_daily_reset.isoformat() if self.last_daily_reset else None,
                "trading_blocked": self.trading_blocked,
                "trading_blocked_reason": self.trading_blocked_reason,
                "trading_blocked_until": self.trading_blocked_until.isoformat() if self.trading_blocked_until else None,
                "total_trades": self.total_trades,
                "winning_trades": self.winning_trades,
                "losing_trades": self.losing_trades,
                "total_wins": self.total_wins,
                "total_losses": self.total_losses,
                "trade_history": [asdict(t) for t in self.trade_history[-100:]],  # Last 100
                "last_updated": datetime.now().isoformat(),
            }

            with open(self.state_file, 'w') as f:
                json.dump(state, f, indent=2, default=str)

        except Exception as e:
            logger.warning(f"Failed to save paper state: {e}")

    def _load_state(self):
        """Load state from file if exists."""
        try:
            if os.path.exists(self.state_file):
                with open(self.state_file, 'r') as f:
                    state = json.load(f)

                self.balance = state.get("balance", self.initial_balance)
                self.equity = state.get("equity", self.initial_balance)
                self.equity_hwm = state.get("equity_hwm", self.initial_balance)
                self.max_dd_pct = state.get("max_dd_pct", 0.0)
                self.daily_starting_equity = state.get("daily_starting_equity", self.initial_balance)
                self.daily_pnl = state.get("daily_pnl", 0.0)
                self.total_trades = state.get("total_trades", 0)
                self.winning_trades = state.get("winning_trades", 0)
                self.losing_trades = state.get("losing_trades", 0)
                self.total_wins = state.get("total_wins", 0.0)
                self.total_losses = state.get("total_losses", 0.0)

                # Load trading blocked state
                self.trading_blocked = state.get("trading_blocked", False)
                self.trading_blocked_reason = state.get("trading_blocked_reason")
                if state.get("trading_blocked_until"):
                    self.trading_blocked_until = datetime.fromisoformat(state["trading_blocked_until"])
                if state.get("last_daily_reset"):
                    self.last_daily_reset = datetime.fromisoformat(state["last_daily_reset"])

                # Log loaded state with DD info
                current_dd = ((self.equity_hwm - self.equity) / self.equity_hwm * 100) if self.equity_hwm > 0 else 0
                daily_dd = ((self.daily_starting_equity - self.equity) / self.daily_starting_equity * 100) if self.daily_starting_equity > 0 else 0

                logger.info(
                    f"[{self.account_name}] Loaded paper state: balance=${self.balance:.2f}, "
                    f"total_dd={current_dd:.1f}%, daily_dd={daily_dd:.1f}%, "
                    f"blocked={self.trading_blocked}"
                )

        except Exception as e:
            logger.warning(f"Failed to load paper state: {e}")

    def reset(self):
        """Reset account to initial state."""
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.equity_hwm = self.initial_balance
        self.max_dd_pct = 0.0
        self.daily_starting_equity = self.initial_balance
        self.daily_pnl = 0.0
        self.daily_date = datetime.now().date()
        self.open_positions.clear()
        self.closed_positions.clear()
        self.trade_history.clear()
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_wins = 0.0
        self.total_losses = 0.0

        self._save_state()
        logger.info(f"[{self.account_name}] Paper account reset to ${self.initial_balance:.2f}")

    def print_summary(self):
        """Print account summary."""
        state = self.get_account_state()

        print(f"\n{'='*60}")
        print(f"  PAPER TRADING SUMMARY: {self.account_name}")
        print(f"{'='*60}")
        print(f"  Account Type:     {self.account_type}")
        print(f"  Initial Balance:  ${state.initial_balance:,.2f}")
        print(f"  Current Balance:  ${state.balance:,.2f}")
        print(f"  Current Equity:   ${state.equity:,.2f}")
        print(f"  Realized P&L:     ${state.realized_pnl:+,.2f}")
        print(f"  Unrealized P&L:   ${state.unrealized_pnl:+,.2f}")
        print(f"  Open Positions:   {state.open_positions}")
        print(f"{'='*60}")
        print(f"  Current DD:       {state.current_dd_pct:.2f}%")
        print(f"  Max DD:           {state.max_dd_pct:.2f}%")
        print(f"  Daily P&L:        ${state.daily_pnl:+,.2f}")
        print(f"  Daily DD:         {state.daily_dd_pct:.2f}%")
        print(f"{'='*60}")
        print(f"  Total Trades:     {state.total_trades}")
        print(f"  Win Rate:         {state.win_rate:.1f}%")
        print(f"  Avg Win:          ${state.avg_win:.2f}")
        print(f"  Avg Loss:         ${state.avg_loss:.2f}")
        print(f"  Profit Factor:    {state.profit_factor:.2f}")
        print(f"{'='*60}\n")
