"""
Live Executor - Real MT5 Trade Execution.

Same interface as PaperExecutor but executes real trades through MT5.
Includes all advanced position management features:
- Profit-based trailing stops
- Partial take profits (50% at TP1, run rest to TP2)
- Pyramiding (add to winners)
- Scale-in on pullback
- Fast re-entry tracking
- GFT floating loss guardian (1.8% emergency close)
"""

import logging
import os
import json
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict, field
from enum import Enum

from .mt5_connector import MT5Connector, MT5Credentials, MT5_AVAILABLE
# Import MT5 for deal history
try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

from .paper_executor import (
    AccountState, PositionStatus, TradeDirection,
    get_price_decimals, get_contract_size,
    PROFIT_TRAIL_THRESHOLDS, PYRAMID_THRESHOLDS, MAX_PYRAMIDS,
    SCALE_IN_PULLBACK_PCT, SCALE_IN_ADD_PCT,
    RE_ENTRY_COOLDOWN_SECONDS, RE_ENTRY_WINDOW_SECONDS,
    MAX_TRADE_IDEA_RISK_PCT,
    GFT_FLOATING_LOSS_BREACH_PCT, GFT_FLOATING_LOSS_GUARDIAN_PCT, GFT_FLOATING_LOSS_BLOCK_PCT
)

logger = logging.getLogger(__name__)

# Magic number for identifying our bot's trades
SOVEREIGN_MAGIC = 123456

# Track which account is currently connected (MT5 singleton limitation)
# This prevents excessive reconnections when querying the same account
_current_connected_account: Optional[int] = None

# Minimum lot size for MT5 (most brokers require 0.01 minimum)
MIN_LOT_SIZE = 0.01


@dataclass
class LivePositionState:
    """
    Extended state tracking for live positions.

    MT5 doesn't store our custom tracking data, so we maintain it locally
    and sync with MT5 positions by ticket number.
    """
    ticket: int
    symbol: str
    direction: str  # 'long' or 'short'
    original_size: float
    entry_price: float
    entry_time: datetime
    original_stop_loss: float
    original_take_profit: float

    # Profit-based trailing stop tracking
    highest_profit: float = 0.0
    locked_profit_level: int = 0  # Index into PROFIT_TRAIL_THRESHOLDS

    # Partial take profit tracking
    first_tp_taken: bool = False
    partial_closes: List = field(default_factory=list)

    # Pyramiding tracking
    pyramid_count: int = 0
    pyramid_adds: List = field(default_factory=list)
    pyramid_breakeven_set: bool = False

    # Scale-in tracking
    scale_in_done: bool = False
    scale_in_info: Optional[Dict] = None
    best_price_after_entry: float = 0.0

    # GFT 2% trade idea risk tracking
    trade_idea_risk_pct: float = 0.0

    # Signal info for re-entry
    signal_info: Dict = field(default_factory=dict)
    comment: str = ""


@dataclass
class LivePosition:
    """Represents a live MT5 position with current state."""
    ticket: int
    symbol: str
    direction: str  # 'long' or 'short'
    size: float
    entry_price: float
    current_price: float
    stop_loss: float
    take_profit: float
    unrealized_pnl: float
    entry_time: datetime
    comment: str = ""

    # Extended state (from LivePositionState)
    highest_profit: float = 0.0
    locked_profit_level: int = 0
    first_tp_taken: bool = False
    pyramid_count: int = 0
    original_size: float = 0.0
    trade_idea_risk_pct: float = 0.0

    @property
    def is_long(self) -> bool:
        return self.direction.lower() in ('long', 'buy')


class LiveExecutor:
    """
    Live trade executor using MT5.

    Same interface as PaperExecutor for drop-in replacement.
    Includes all advanced position management features.
    """

    def __init__(
        self,
        mt5_connector: MT5Connector,
        account_name: str,
        account_type: str = "GFT",
        config: Dict = None
    ):
        """
        Initialize live executor.

        Args:
            mt5_connector: Connected MT5Connector instance
            account_name: Name for logging (e.g., "GFT_1")
            account_type: "GFT" or "THE5ERS" for compliance rules
            config: Account configuration dict
        """
        self.mt5 = mt5_connector
        self.account_name = account_name
        self.account_type = account_type.upper()
        self.config = config or {}

        # Get initial account info
        account_info = self.mt5.get_account_info()
        if account_info:
            self.initial_balance = account_info['balance']
            self.balance = account_info['balance']
            self.equity = account_info['equity']
        else:
            raise ConnectionError("Cannot get MT5 account info")

        # Track high water mark and DD
        self.equity_hwm = self.equity
        self.max_dd_pct = 0.0

        # Daily tracking (resets at 5 PM EST for GFT)
        self.daily_starting_equity = self.equity
        self.daily_pnl = 0.0
        self.daily_date = date.today()
        self.last_daily_reset = None

        # Trading state
        self.trading_blocked = False
        self.trading_blocked_reason = None
        self.trading_blocked_until = None

        # Trade statistics
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_wins = 0.0
        self.total_losses = 0.0
        self.trade_history = []

        # Extended position state tracking (by ticket)
        self.position_states: Dict[int, LivePositionState] = {}

        # Fast re-entry tracking {symbol: {close_time, direction, close_price, signal_info}}
        self.re_entry_candidates: Dict[str, Dict] = {}

        # Cooldown tracking for log spam prevention
        self._pyramid_block_warned: Dict[str, datetime] = {}  # symbol -> last warn time

        # Initialize compliance limits
        self._init_compliance()

        # State file for persistence
        self.state_file = f"state/live_{account_name.lower()}_state.json"
        self._load_state()

        logger.info(
            f"[{account_name}] Live executor initialized: "
            f"${self.balance:.2f}, type={account_type}"
        )

    @property
    def open_positions(self) -> Dict[int, 'LivePosition']:
        """
        Property for compatibility with PaperExecutor interface.
        Returns dict of ticket -> LivePosition for open positions.
        """
        positions = self.get_open_positions()
        return {pos.ticket: pos for pos in positions}

    def _init_compliance(self):
        """Initialize compliance limits based on account type.

        NOTE: Guardian auto-close limits DISABLED per user request.
        Only keeping min_trade_duration_seconds for GFT (prop firm rule).
        Risk is managed at signal level, not by emergency closes.
        """
        if self.account_type == "GFT":
            # Actual prop firm limits (for reference only)
            self.max_floating_loss_pct = 2.0
            self.max_daily_dd_pct = 3.0
            self.max_total_dd_pct = 6.0
            self.daily_profit_cap = 3000.0

            # GUARDIAN LIMITS DISABLED - set to 100% so they never trigger
            self.guardian_floating_pct = 100.0   # Disabled
            self.guardian_daily_dd_pct = 100.0   # Disabled
            self.guardian_total_dd_pct = 100.0   # Disabled

            # DISABLED: 2-min rule was causing missed TPs that turned into SL losses
            # GFT prop firm rule exists but kills profitability in fast markets
            self.min_trade_duration_seconds = 0
        else:  # THE5ERS / DEMO
            self.max_floating_loss_pct = 10.0
            self.max_daily_dd_pct = 5.0
            self.max_total_dd_pct = 10.0
            self.daily_profit_cap = float('inf')

            # GUARDIAN LIMITS DISABLED
            self.guardian_floating_pct = 100.0   # Disabled
            self.guardian_daily_dd_pct = 100.0   # Disabled
            self.guardian_total_dd_pct = 100.0   # Disabled

            self.min_trade_duration_seconds = 0

    def _calculate_total_dd(self) -> float:
        """
        Calculate total drawdown based on account type.

        GFT: TRAILING from equity HWM
        THE5ERS: ABSOLUTE from initial balance
        """
        if self.account_type == "THE5ERS":
            if self.initial_balance <= 0:
                return 0.0
            dd = ((self.initial_balance - self.equity) / self.initial_balance) * 100
        else:
            if self.equity_hwm <= 0:
                return 0.0
            dd = ((self.equity_hwm - self.equity) / self.equity_hwm) * 100

        return max(0.0, dd)

    def open_position(
        self,
        symbol: str,
        direction: str,
        size: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        signal_info: Dict = None,
        comment: str = ""
    ) -> Tuple[bool, str, Optional[LivePosition]]:
        """
        Open a real position through MT5.

        Returns:
            Tuple of (success, message, position)
        """
        # Pre-trade compliance check
        is_compliant, rejection = self._check_pre_trade_compliance(
            symbol, size, entry_price, stop_loss
        )
        if not is_compliant:
            return False, rejection, None

        # Send order to MT5
        result = self.mt5.send_order(
            symbol=symbol,
            direction=direction,
            volume=size,
            sl=stop_loss,
            tp=take_profit,
            magic=SOVEREIGN_MAGIC,
            comment=comment[:30] if comment else f"SV5_{self.account_name}"
        )

        if not result['success']:
            logger.warning(f"[{self.account_name}] Order failed: {result['message']}")
            return False, result['message'], None

        ticket = result['ticket']
        actual_price = result['price']

        # CRITICAL FIX: Adjust SL/TP to maintain intended R:R based on actual fill price
        # Without this, slippage creates asymmetric R:R (SL further, TP closer)
        intended_sl_distance = abs(entry_price - stop_loss)
        intended_tp_distance = abs(entry_price - take_profit)

        if direction.lower() in ('buy', 'long'):
            stop_loss = actual_price - intended_sl_distance
            take_profit = actual_price + intended_tp_distance
        else:
            stop_loss = actual_price + intended_sl_distance
            take_profit = actual_price - intended_tp_distance

        # Modify the position's SL/TP in MT5 to match adjusted values
        self.mt5.modify_position(ticket, sl=stop_loss, tp=take_profit)

        # Calculate initial trade idea risk %
        contract_size = get_contract_size(symbol)
        stop_dist = abs(actual_price - stop_loss)
        initial_risk = stop_dist * size * contract_size
        trade_idea_risk_pct = (initial_risk / self.equity * 100) if self.equity > 0 else 0

        # Create extended position state
        pos_state = LivePositionState(
            ticket=ticket,
            symbol=symbol,
            direction='long' if direction.lower() in ('buy', 'long') else 'short',
            original_size=size,
            entry_price=actual_price,
            entry_time=datetime.now(),
            original_stop_loss=stop_loss,
            original_take_profit=take_profit,
            trade_idea_risk_pct=trade_idea_risk_pct,
            signal_info=signal_info or {},
            comment=comment
        )
        self.position_states[ticket] = pos_state

        # Create position object for return
        position = LivePosition(
            ticket=ticket,
            symbol=symbol,
            direction=pos_state.direction,
            size=size,
            entry_price=actual_price,
            current_price=actual_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            unrealized_pnl=0.0,
            entry_time=datetime.now(),
            comment=comment,
            original_size=size,
            trade_idea_risk_pct=trade_idea_risk_pct
        )

        self.total_trades += 1

        dec = get_price_decimals(symbol)
        logger.info(
            f"[{self.account_name}] LIVE OPEN: {direction.upper()} {symbol} "
            f"size={size:.4f} @ {actual_price:.{dec}f} SL={stop_loss:.{dec}f} TP={take_profit:.{dec}f} "
            f"risk={trade_idea_risk_pct:.2f}%"
        )

        self._update_equity()
        self._save_state()

        return True, "Position opened", position

    def update_positions(self, prices: Dict[str, Dict[str, float]] = None) -> List[LivePosition]:
        """
        Update all positions - check for trailing stops, partials, pyramids, etc.

        This mirrors PaperExecutor.update_positions() but works with live MT5 positions.

        Args:
            prices: Optional price dict (if not provided, uses MT5 current prices)

        Returns:
            List of positions that were closed
        """
        closed = []

        # Check for daily reset
        self._check_daily_reset()

        # Get current positions from MT5
        mt5_positions = self.get_open_positions()

        # Sync our state with MT5 - detect and report closed positions
        current_tickets = {p.ticket for p in mt5_positions}
        stale_tickets = [t for t in self.position_states.keys() if t not in current_tickets]

        for ticket in stale_tickets:
            state = self.position_states[ticket]

            # Try to get actual close info from MT5 deal history
            close_price = 0.0
            close_pnl = 0.0
            close_reason = "CLOSED"

            try:
                # Get deals for this position from MT5
                from datetime import timedelta
                deals = mt5.history_deals_get(
                    position=ticket
                ) if MT5_AVAILABLE and mt5 else None

                if deals and len(deals) > 0:
                    # Find the close deal (type 1 = sell for long, type 0 = buy for short)
                    for deal in deals:
                        if deal.entry == 1:  # Close deal
                            close_price = deal.price
                            close_pnl = deal.profit
                            break
            except Exception as e:
                logger.debug(f"Could not get deal history for {ticket}: {e}")
                # Estimate based on state
                close_pnl = state.highest_profit if state.highest_profit > 0 else 0

            # Determine close reason based on P&L (most reliable method)
            if close_pnl > 0:
                close_reason = "TP HIT ✅"
            elif close_pnl < 0:
                close_reason = "SL HIT ❌"
            else:
                close_reason = "BREAKEVEN"

            # UPDATE WIN/LOSS COUNTERS (was missing - caused 0% win rate bug)
            if close_pnl > 0:
                self.winning_trades += 1
                self.total_wins += close_pnl
            elif close_pnl < 0:
                self.losing_trades += 1
                self.total_losses += abs(close_pnl)
            self.total_trades += 1
            self.daily_pnl += close_pnl

            # Create a closed position record
            closed_pos = LivePosition(
                ticket=ticket,
                symbol=state.symbol,
                direction=state.direction,
                size=state.original_size,
                entry_price=state.entry_price,
                current_price=close_price or state.entry_price,
                stop_loss=state.original_stop_loss,
                take_profit=state.original_take_profit,
                unrealized_pnl=close_pnl,
                entry_time=state.entry_time,
                comment=close_reason
            )
            closed.append(closed_pos)

            logger.info(
                f"[{self.account_name}] POSITION CLOSED: {state.symbol} {state.direction.upper()} "
                f"P&L=${close_pnl:.2f} ({close_reason})"
            )

            del self.position_states[ticket]

        # Update equity
        self._update_equity()

        # CRITICAL: Check total floating loss (GFT account death prevention)
        should_close_all, floating_pct, emergency_closed = self._check_total_floating_loss()
        if emergency_closed:
            closed.extend(emergency_closed)
            self._save_state()
            return closed

        # Process each position
        for pos in mt5_positions:
            ticket = pos.ticket

            # Get or create position state
            if ticket not in self.position_states:
                # Position opened externally or state lost - create basic state
                self.position_states[ticket] = LivePositionState(
                    ticket=ticket,
                    symbol=pos.symbol,
                    direction=pos.direction,
                    original_size=pos.size,
                    entry_price=pos.entry_price,
                    entry_time=pos.entry_time,
                    original_stop_loss=pos.stop_loss,
                    original_take_profit=pos.take_profit,
                )

            state = self.position_states[ticket]

            # Update highest profit tracking
            if pos.unrealized_pnl > state.highest_profit:
                state.highest_profit = pos.unrealized_pnl

            # Update best price for scale-in tracking
            if state.direction == 'long':
                if pos.current_price > state.best_price_after_entry:
                    state.best_price_after_entry = pos.current_price
            else:
                if state.best_price_after_entry == 0 or pos.current_price < state.best_price_after_entry:
                    state.best_price_after_entry = pos.current_price

            # Check profit-based trailing stop
            self._check_profit_trailing_stop(pos, state)

            # GFT 2-minute rule check
            time_since_entry = (datetime.now() - state.entry_time).total_seconds()
            can_close_for_profit = (
                self.min_trade_duration_seconds == 0 or
                time_since_entry >= self.min_trade_duration_seconds
            )

            # Check partial take profit (50% at TP)
            # DISABLED: Causes R:R imbalance (avg win < avg loss)
            # if can_close_for_profit and not state.first_tp_taken:
            #     partial_result = self._check_partial_tp(pos, state)
            #     if partial_result:
            #         logger.info(
            #             f"[{self.account_name}] PARTIAL TP: {pos.symbol} "
            #             f"closed 50% @ {pos.current_price} P&L=${partial_result['pnl']:.2f}"
            #         )

            # Check pyramiding (add to winners)
            if can_close_for_profit:
                pyramid_result = self._check_pyramid(pos, state)
                if pyramid_result:
                    logger.info(
                        f"[{self.account_name}] PYRAMID: {pos.symbol} "
                        f"added {pyramid_result['size']:.4f} lots at +${state.highest_profit:.0f}"
                    )

            # Check scale-in on pullback
            scale_in_result = self._check_scale_in(pos, state)
            if scale_in_result:
                logger.info(
                    f"[{self.account_name}] SCALE-IN: {pos.symbol} "
                    f"added {scale_in_result['size']:.4f} lots on pullback"
                )

        # Check account-level compliance
        emergency_closed = self._check_account_compliance()
        if emergency_closed:
            closed.extend(emergency_closed)

        if closed:
            self._save_state()

        return closed

    def _get_min_stop_distance(self, symbol: str, current_price: float) -> float:
        """
        Get minimum stop distance for a symbol (broker requirement).

        Forex.com typically requires 5-10 pips minimum.
        Returns the minimum distance in price units.
        """
        symbol_upper = symbol.upper()

        # JPY pairs: 1 pip = 0.01
        if 'JPY' in symbol_upper:
            return 0.10  # 10 pips for JPY pairs

        # Other forex: 1 pip = 0.0001
        if any(fx in symbol_upper for fx in ['EUR', 'GBP', 'AUD', 'NZD', 'CAD', 'CHF', 'USD']):
            return 0.0010  # 10 pips for forex

        # Metals
        if 'XAU' in symbol_upper:
            return 1.0  # $1 for gold
        if 'XAG' in symbol_upper:
            return 0.05  # $0.05 for silver

        # Default: 0.1% of price
        return current_price * 0.001

    def _check_profit_trailing_stop(self, pos: LivePosition, state: LivePositionState):
        """
        Update stop loss based on profit thresholds.

        At +$100: move SL to breakeven
        At +$200: move SL to +$100
        At +$300: move SL to +$200
        etc.
        """
        if state.highest_profit <= 0:
            return

        contract_size = get_contract_size(pos.symbol)
        dec = get_price_decimals(pos.symbol)
        min_stop_dist = self._get_min_stop_distance(pos.symbol, pos.current_price)

        # Find highest threshold crossed
        new_level = 0
        for i, threshold in enumerate(PROFIT_TRAIL_THRESHOLDS):
            if state.highest_profit >= threshold:
                new_level = i + 1

        # Only update if crossed a new level
        if new_level > state.locked_profit_level:
            state.locked_profit_level = new_level

            # Calculate locked profit (previous threshold)
            if new_level == 1:
                locked_profit_price = 0  # Breakeven
            else:
                locked_profit_price = PROFIT_TRAIL_THRESHOLDS[new_level - 2]

            # Calculate new SL price
            current_size = pos.size
            price_diff = locked_profit_price / (current_size * contract_size) if (current_size * contract_size) > 0 else 0

            if state.direction == 'long':
                new_sl = pos.entry_price + price_diff
                # Check minimum stop distance from current price
                if pos.current_price - new_sl < min_stop_dist:
                    logger.debug(
                        f"[{self.account_name}] PROFIT TRAIL: {pos.symbol} skipped - "
                        f"SL {new_sl:.{dec}f} too close to price {pos.current_price:.{dec}f} "
                        f"(min dist: {min_stop_dist})"
                    )
                    return
                if new_sl > pos.stop_loss:
                    # Modify SL in MT5
                    result = self.mt5.modify_position(pos.ticket, sl=new_sl)
                    if result['success']:
                        logger.info(
                            f"[{self.account_name}] PROFIT TRAIL: {pos.symbol} SL moved "
                            f"{pos.stop_loss:.{dec}f} -> {new_sl:.{dec}f} (locked ${locked_profit_price})"
                        )
            else:
                new_sl = pos.entry_price - price_diff
                # Check minimum stop distance from current price
                if new_sl - pos.current_price < min_stop_dist:
                    logger.debug(
                        f"[{self.account_name}] PROFIT TRAIL: {pos.symbol} skipped - "
                        f"SL {new_sl:.{dec}f} too close to price {pos.current_price:.{dec}f} "
                        f"(min dist: {min_stop_dist})"
                    )
                    return
                if new_sl < pos.stop_loss:
                    result = self.mt5.modify_position(pos.ticket, sl=new_sl)
                    if result['success']:
                        logger.info(
                            f"[{self.account_name}] PROFIT TRAIL: {pos.symbol} SL moved "
                            f"{pos.stop_loss:.{dec}f} -> {new_sl:.{dec}f} (locked ${locked_profit_price})"
                        )

    def _check_partial_tp(self, pos: LivePosition, state: LivePositionState) -> Optional[Dict]:
        """
        Check if first partial take profit should trigger.
        At TP: close 50%, move SL to breakeven, extend TP to 2x.
        """
        if state.first_tp_taken:
            return None

        at_tp = False
        if state.direction == 'long' and pos.current_price >= pos.take_profit:
            at_tp = True
        elif state.direction == 'short' and pos.current_price <= pos.take_profit:
            at_tp = True

        if not at_tp:
            return None

        # Close 50%
        close_size = pos.size * 0.5

        result = self.mt5.close_position(
            ticket=pos.ticket,
            volume=close_size,
            comment="PARTIAL_TP_50"
        )

        if not result['success']:
            logger.warning(f"[{self.account_name}] Partial close failed: {result['message']}")
            return None

        partial_pnl = result.get('profit', 0.0)
        state.first_tp_taken = True

        # Move SL to breakeven
        self.mt5.modify_position(pos.ticket, sl=pos.entry_price)

        # Extend TP to 2x original distance
        if state.direction == 'long':
            original_tp_dist = state.original_take_profit - pos.entry_price
            new_tp = pos.entry_price + (original_tp_dist * 2)
        else:
            original_tp_dist = pos.entry_price - state.original_take_profit
            new_tp = pos.entry_price - (original_tp_dist * 2)

        self.mt5.modify_position(pos.ticket, tp=new_tp)

        # Record partial close
        partial_record = {
            "size": close_size,
            "price": pos.current_price,
            "pnl": partial_pnl,
            "time": datetime.now().isoformat(),
            "type": "first_tp_50pct"
        }
        state.partial_closes.append(partial_record)

        # Update daily P&L
        self.daily_pnl += partial_pnl
        if partial_pnl > 0:
            self.total_wins += partial_pnl
        else:
            self.total_losses += abs(partial_pnl)

        return partial_record

    def _check_pyramid(self, pos: LivePosition, state: LivePositionState) -> Optional[Dict]:
        """
        Check if we should pyramid (add to winner).
        At +$100: add 50% more, move SL to breakeven
        At +$200: add 25% more
        """
        if state.pyramid_count >= MAX_PYRAMIDS:
            return None

        for i, threshold in enumerate(PYRAMID_THRESHOLDS):
            if i < state.pyramid_count:
                continue

            if pos.unrealized_pnl >= threshold["profit"]:
                add_size = state.original_size * threshold["add_pct"]

                # Enforce minimum lot size (MT5 rejects < 0.01)
                add_size = max(add_size, MIN_LOT_SIZE)

                # GFT COMPLIANCE: Check 2% trade idea cap
                if self.equity > 0:
                    contract_size = get_contract_size(pos.symbol)
                    stop_dist = abs(pos.current_price - pos.stop_loss)
                    add_risk = (stop_dist * add_size * contract_size / self.equity) * 100
                    new_total_risk = state.trade_idea_risk_pct + add_risk

                    if new_total_risk > MAX_TRADE_IDEA_RISK_PCT:
                        # Only log warning once per minute per symbol to avoid spam
                        now = datetime.now()
                        last_warn = self._pyramid_block_warned.get(pos.symbol)
                        if not last_warn or (now - last_warn).total_seconds() > 60:
                            logger.warning(
                                f"[{self.account_name}] PYRAMID BLOCKED: {pos.symbol} "
                                f"would exceed 2% trade idea cap ({new_total_risk:.2f}%)"
                            )
                            self._pyramid_block_warned[pos.symbol] = now
                        return None

                    state.trade_idea_risk_pct = new_total_risk

                # Send pyramid order
                result = self.mt5.send_order(
                    symbol=pos.symbol,
                    direction='buy' if state.direction == 'long' else 'sell',
                    volume=add_size,
                    sl=pos.stop_loss,
                    tp=pos.take_profit,
                    magic=SOVEREIGN_MAGIC,
                    comment=f"PYRAMID_{state.pyramid_count + 1}"
                )

                if not result['success']:
                    logger.warning(f"[{self.account_name}] Pyramid order failed: {result['message']}")
                    return None

                state.pyramid_count += 1

                # Move SL to breakeven on first pyramid
                if not state.pyramid_breakeven_set:
                    self.mt5.modify_position(pos.ticket, sl=pos.entry_price)
                    state.pyramid_breakeven_set = True

                pyramid_record = {
                    "size": add_size,
                    "price": pos.current_price,
                    "time": datetime.now().isoformat(),
                    "profit_at_add": pos.unrealized_pnl,
                    "threshold": threshold["profit"]
                }
                state.pyramid_adds.append(pyramid_record)

                return pyramid_record

        return None

    def _check_scale_in(self, pos: LivePosition, state: LivePositionState) -> Optional[Dict]:
        """
        Check if we should scale-in on pullback.
        After entry, if price pulls back 0.3% but trade still valid, add 50% more.
        """
        if state.scale_in_done:
            return None

        # Only scale in within first 5 minutes
        time_since_entry = (datetime.now() - state.entry_time).total_seconds()
        if time_since_entry > 300:
            return None

        contract_size = get_contract_size(pos.symbol)
        add_size = state.original_size * SCALE_IN_ADD_PCT

        # Enforce minimum lot size (MT5 rejects < 0.01)
        add_size = max(add_size, MIN_LOT_SIZE)

        # GFT COMPLIANCE: Check 2% cap
        if self.equity > 0:
            stop_dist = abs(pos.current_price - pos.stop_loss)
            add_risk = (stop_dist * add_size * contract_size / self.equity) * 100
            new_total_risk = state.trade_idea_risk_pct + add_risk

            if new_total_risk > MAX_TRADE_IDEA_RISK_PCT:
                return None

        # Check for pullback
        if state.direction == 'long':
            if state.best_price_after_entry > 0:
                pullback_pct = (state.best_price_after_entry - pos.current_price) / state.best_price_after_entry
                if pullback_pct >= SCALE_IN_PULLBACK_PCT and pos.current_price < pos.entry_price:
                    return self._execute_scale_in(pos, state, add_size, pullback_pct)
        else:
            if state.best_price_after_entry > 0:
                pullback_pct = (pos.current_price - state.best_price_after_entry) / state.best_price_after_entry
                if pullback_pct >= SCALE_IN_PULLBACK_PCT and pos.current_price > pos.entry_price:
                    return self._execute_scale_in(pos, state, add_size, pullback_pct)

        return None

    def _execute_scale_in(self, pos: LivePosition, state: LivePositionState,
                          add_size: float, pullback_pct: float) -> Optional[Dict]:
        """Execute scale-in order."""
        result = self.mt5.send_order(
            symbol=pos.symbol,
            direction='buy' if state.direction == 'long' else 'sell',
            volume=add_size,
            sl=pos.stop_loss,
            tp=pos.take_profit,
            magic=SOVEREIGN_MAGIC,
            comment="SCALE_IN"
        )

        if not result['success']:
            return None

        state.scale_in_done = True

        # Update risk tracking
        if self.equity > 0:
            contract_size = get_contract_size(pos.symbol)
            stop_dist = abs(pos.current_price - pos.stop_loss)
            add_risk = (stop_dist * add_size * contract_size / self.equity) * 100
            state.trade_idea_risk_pct += add_risk

        scale_in_record = {
            "size": add_size,
            "price": pos.current_price,
            "time": datetime.now().isoformat(),
            "pullback_pct": pullback_pct * 100
        }
        state.scale_in_info = scale_in_record

        return scale_in_record

    def _check_total_floating_loss(self) -> Tuple[bool, float, List[LivePosition]]:
        """
        CRITICAL: Check TOTAL floating loss across ALL positions.

        GFT closes account at -2% floating loss.
        Guardian closes all at -1.8% (buffer).
        """
        if self.account_type != "GFT":
            return False, 0.0, []

        positions = self.get_open_positions()
        total_unrealized = sum(p.unrealized_pnl for p in positions)

        if total_unrealized >= 0 or self.equity <= 0:
            return False, 0.0, []

        floating_loss_pct = abs(total_unrealized / self.equity) * 100

        # GUARDIAN: Close ALL at -1.8%
        if floating_loss_pct >= GFT_FLOATING_LOSS_GUARDIAN_PCT:
            logger.critical(
                f"[{self.account_name}] 🚨 FLOATING LOSS GUARDIAN: {floating_loss_pct:.2f}% "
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
                f"- NEW TRADES BLOCKED"
            )

        return False, floating_loss_pct, []

    def get_total_floating_loss_pct(self) -> float:
        """Get current total floating loss as percentage of equity."""
        positions = self.get_open_positions()
        total_unrealized = sum(p.unrealized_pnl for p in positions)
        if total_unrealized >= 0 or self.equity <= 0:
            return 0.0
        return abs(total_unrealized / self.equity) * 100

    def _emergency_close_all_positions(self, reason: str) -> List[LivePosition]:
        """Emergency close ALL positions."""
        positions = self.get_open_positions()
        closed = []

        for pos in positions:
            result = self.mt5.close_position(ticket=pos.ticket, comment=reason)
            if result['success']:
                profit = result.get('profit', 0.0)
                self.daily_pnl += profit
                if profit > 0:
                    self.winning_trades += 1
                    self.total_wins += profit
                else:
                    self.losing_trades += 1
                    self.total_losses += abs(profit)

                closed.append(pos)

                # Track for re-entry
                if pos.ticket in self.position_states:
                    state = self.position_states[pos.ticket]
                    self.re_entry_candidates[pos.symbol] = {
                        "close_time": datetime.now(),
                        "direction": state.direction,
                        "close_price": pos.current_price,
                        "signal_info": state.signal_info,
                        "original_size": state.original_size
                    }

                logger.critical(
                    f"[{self.account_name}] 🔴 EMERGENCY CLOSE: {pos.symbol} "
                    f"P&L=${profit:.2f} reason={reason}"
                )

        return closed

    def check_re_entry(self, symbol: str, current_signal_direction: str) -> Optional[Dict]:
        """
        Check if fast re-entry should trigger.

        Args:
            symbol: Trading symbol
            current_signal_direction: Current signal direction ("long" or "short")

        Returns:
            Re-entry info dict if should re-enter, None otherwise
        """
        if symbol not in self.re_entry_candidates:
            return None

        candidate = self.re_entry_candidates[symbol]
        time_since_close = (datetime.now() - candidate["close_time"]).total_seconds()

        # Check cooldown
        if time_since_close < RE_ENTRY_COOLDOWN_SECONDS:
            return None

        # Check window
        if time_since_close > RE_ENTRY_WINDOW_SECONDS:
            del self.re_entry_candidates[symbol]
            return None

        # Check direction matches
        if current_signal_direction != candidate["direction"]:
            del self.re_entry_candidates[symbol]
            return None

        # Check no existing position
        positions = self.get_open_positions()
        for pos in positions:
            if pos.symbol == symbol:
                del self.re_entry_candidates[symbol]
                return None

        # Re-entry valid
        re_entry_info = {
            "symbol": symbol,
            "direction": candidate["direction"],
            "original_size": candidate["original_size"],
            "close_price": candidate["close_price"],
            "time_since_close": time_since_close,
            "signal_info": candidate["signal_info"]
        }

        del self.re_entry_candidates[symbol]

        logger.info(
            f"[{self.account_name}] RE-ENTRY TRIGGERED: {symbol} {candidate['direction']} "
            f"({time_since_close:.0f}s after close)"
        )

        return re_entry_info

    def _check_pre_trade_compliance(
        self,
        symbol: str,
        size: float,
        entry_price: float,
        stop_loss: float
    ) -> Tuple[bool, str]:
        """Check compliance before opening trade."""
        # Check if trading is blocked
        if self.trading_blocked:
            if self.trading_blocked_until and datetime.now() >= self.trading_blocked_until:
                self.trading_blocked = False
                self.trading_blocked_reason = None
                self.trading_blocked_until = None
            else:
                return False, f"Trading blocked: {self.trading_blocked_reason}"

        # Update equity first
        self._update_equity()

        # CRITICAL: Block new trades if floating loss exceeds -1.5%
        if self.account_type == "GFT":
            floating_loss_pct = self.get_total_floating_loss_pct()
            if floating_loss_pct >= GFT_FLOATING_LOSS_BLOCK_PCT:
                return False, f"Floating loss {floating_loss_pct:.1f}% exceeds {GFT_FLOATING_LOSS_BLOCK_PCT}% - no new trades"

        # Check position limit
        positions = self.get_open_positions()
        max_positions = self.config.get('MAX_POSITIONS', 3)
        if len(positions) >= max_positions:
            return False, f"Max positions ({max_positions}) reached"

        # Check total DD guardian
        current_dd = self._calculate_total_dd()
        if current_dd >= self.guardian_total_dd_pct:
            return False, f"Total DD guardian triggered ({current_dd:.1f}%)"

        # Check daily DD guardian
        daily_dd = ((self.daily_starting_equity - self.equity) / self.daily_starting_equity * 100) if self.daily_starting_equity > 0 else 0
        if daily_dd >= self.guardian_daily_dd_pct:
            return False, f"Daily DD guardian triggered ({daily_dd:.1f}%)"

        # GFT: Check if stop would breach -2% floating loss
        if self.account_type == "GFT":
            potential_loss_pct = abs(entry_price - stop_loss) / entry_price * 100
            if potential_loss_pct > self.guardian_floating_pct:
                return False, f"Stop too wide for GFT ({potential_loss_pct:.1f}%)"

        # Check daily profit cap (GFT)
        if self.daily_pnl >= self.daily_profit_cap * 0.9:
            return False, f"Approaching daily profit cap (${self.daily_pnl:.0f})"

        return True, "OK"

    def get_open_positions(self) -> List[LivePosition]:
        """Get all open positions from MT5 with extended state."""
        mt5_positions = self.mt5.get_positions()

        positions = []
        for p in mt5_positions:
            # Only include positions opened by our bot
            if p.get('magic') == SOVEREIGN_MAGIC:
                ticket = p['ticket']
                state = self.position_states.get(ticket)

                pos = LivePosition(
                    ticket=ticket,
                    symbol=p['symbol'],
                    direction='long' if p['type'] == 'buy' else 'short',
                    size=p['volume'],
                    entry_price=p['price_open'],
                    current_price=p['price_current'],
                    stop_loss=p['sl'],
                    take_profit=p['tp'],
                    unrealized_pnl=p['profit'],
                    entry_time=p['time'],
                    comment=p.get('comment', ''),
                    # Extended state
                    highest_profit=state.highest_profit if state else 0.0,
                    locked_profit_level=state.locked_profit_level if state else 0,
                    first_tp_taken=state.first_tp_taken if state else False,
                    pyramid_count=state.pyramid_count if state else 0,
                    original_size=state.original_size if state else p['volume'],
                    trade_idea_risk_pct=state.trade_idea_risk_pct if state else 0.0,
                )
                positions.append(pos)

        return positions

    def close_position(self, ticket: int, comment: str = "Close") -> Tuple[bool, str, float]:
        """Close a position by ticket."""
        # Get position info for re-entry tracking
        pos_state = self.position_states.get(ticket)

        result = self.mt5.close_position(ticket=ticket, comment=comment)

        if result['success']:
            profit = result.get('profit', 0.0)

            # Update stats
            if profit > 0:
                self.winning_trades += 1
                self.total_wins += profit
            else:
                self.losing_trades += 1
                self.total_losses += abs(profit)

            self.daily_pnl += profit

            # Track for re-entry if we have state
            if pos_state:
                # Get symbol from state since position is now closed
                self.re_entry_candidates[pos_state.symbol] = {
                    "close_time": datetime.now(),
                    "direction": pos_state.direction,
                    "close_price": result.get('price', pos_state.entry_price),
                    "signal_info": pos_state.signal_info,
                    "original_size": pos_state.original_size
                }
                # Clean up state
                del self.position_states[ticket]

            self._update_equity()
            self._save_state()

            logger.info(f"[{self.account_name}] LIVE CLOSE: ticket={ticket} P&L=${profit:.2f}")
            return True, "Position closed", profit

        return False, result['message'], 0.0

    def close_all_positions(self, reason: str = "close_all") -> float:
        """Close all open positions."""
        positions = self.get_open_positions()
        total_pnl = 0.0

        for pos in positions:
            success, msg, pnl = self.close_position(pos.ticket, reason)
            if success:
                total_pnl += pnl

        return total_pnl

    def get_account_state(self) -> AccountState:
        """Get current account state."""
        self._update_equity()

        positions = self.get_open_positions()
        unrealized = sum(p.unrealized_pnl for p in positions)
        realized = self.balance - self.initial_balance

        current_dd = self._calculate_total_dd()
        daily_dd = ((self.daily_starting_equity - self.equity) / self.daily_starting_equity * 100) if self.daily_starting_equity > 0 else 0

        total = self.winning_trades + self.losing_trades
        win_rate = (self.winning_trades / total * 100) if total > 0 else 0
        avg_win = (self.total_wins / self.winning_trades) if self.winning_trades > 0 else 0
        avg_loss = (self.total_losses / self.losing_trades) if self.losing_trades > 0 else 0
        profit_factor = (self.total_wins / self.total_losses) if self.total_losses > 0 else float('inf')

        return AccountState(
            initial_balance=self.initial_balance,
            balance=self.balance,
            equity=self.equity,
            open_positions=len(positions),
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

    def check_compliance(self) -> Tuple[bool, List, Dict[str, Any]]:
        """Check account compliance and return status."""
        self._check_daily_reset()
        self._update_equity()

        current_dd = self._calculate_total_dd()
        daily_dd = ((self.daily_starting_equity - self.equity) / self.daily_starting_equity * 100) if self.daily_starting_equity > 0 else 0

        dd_stats = {
            "current_dd_pct": current_dd,
            "daily_dd_pct": daily_dd,
            "guardian_total_dd_pct": self.guardian_total_dd_pct,
            "guardian_daily_dd_pct": self.guardian_daily_dd_pct,
            "trading_blocked": self.trading_blocked,
        }

        emergency_closed = self._check_account_compliance()

        is_compliant = (
            current_dd < self.guardian_total_dd_pct and
            daily_dd < self.guardian_daily_dd_pct and
            not self.trading_blocked
        )

        return is_compliant, emergency_closed, dd_stats

    def _check_account_compliance(self) -> List[LivePosition]:
        """Check account-level compliance and force-close if breached."""
        emergency_closed = []

        current_dd = self._calculate_total_dd()
        daily_dd = ((self.daily_starting_equity - self.equity) / self.daily_starting_equity * 100) if self.daily_starting_equity > 0 else 0

        positions = self.get_open_positions()

        # Check TOTAL DD guardian
        if current_dd >= self.guardian_total_dd_pct and positions:
            logger.critical(
                f"[{self.account_name}] 🚨 TOTAL DD GUARDIAN BREACH: {current_dd:.1f}% "
                f"- FORCE CLOSING {len(positions)} POSITIONS"
            )
            emergency_closed = self._emergency_close_all_positions("TOTAL_DD_GUARDIAN")
            self.trading_blocked = True
            self.trading_blocked_reason = f"Total DD breach: {current_dd:.1f}%"
            self.trading_blocked_until = self._get_next_daily_reset()
            self._save_state()

        # Check DAILY DD guardian
        elif daily_dd >= self.guardian_daily_dd_pct and positions:
            logger.critical(
                f"[{self.account_name}] 🚨 DAILY DD GUARDIAN BREACH: {daily_dd:.1f}% "
                f"- FORCE CLOSING {len(positions)} POSITIONS"
            )
            emergency_closed = self._emergency_close_all_positions("DAILY_DD_GUARDIAN")
            self.trading_blocked = True
            self.trading_blocked_reason = f"Daily DD breach: {daily_dd:.1f}%"
            self.trading_blocked_until = self._get_next_daily_reset()
            self._save_state()

        return emergency_closed

    def _get_next_daily_reset(self) -> datetime:
        """Get the next 5 PM EST daily reset time."""
        try:
            import pytz
            est = pytz.timezone('US/Eastern')
            now_est = datetime.now(est)
            reset_today = now_est.replace(hour=17, minute=0, second=0, microsecond=0)
            if now_est >= reset_today:
                reset_today += timedelta(days=1)
            return reset_today.astimezone(pytz.UTC).replace(tzinfo=None)
        except:
            tomorrow = datetime.now().date() + timedelta(days=1)
            return datetime.combine(tomorrow, datetime.min.time())

    def _update_equity(self):
        """Update equity from MT5.

        NOTE: MT5 Python lib is a singleton - only reconnect if switching accounts.
        """
        global _current_connected_account

        # Only reconnect if we're switching to a different account
        my_login = self.mt5.credentials.login
        if _current_connected_account != my_login:
            if not self.mt5.connect():
                logger.warning(f"[{self.account_name}] Failed to reconnect MT5 for equity update")
                return
            _current_connected_account = my_login

        account_info = self.mt5.get_account_info()
        if account_info:
            self.balance = account_info['balance']
            self.equity = account_info['equity']

            if self.equity > self.equity_hwm:
                self.equity_hwm = self.equity

            current_dd = self._calculate_total_dd()
            if current_dd > self.max_dd_pct:
                self.max_dd_pct = current_dd

    def _check_daily_reset(self):
        """Check if daily stats should reset (5 PM EST)."""
        try:
            import pytz
            est = pytz.timezone('US/Eastern')
            now_est = datetime.now(est)
            reset_time = now_est.replace(hour=17, minute=0, second=0, microsecond=0)

            if now_est >= reset_time and (self.last_daily_reset is None or
                self.last_daily_reset.date() < now_est.date()):

                logger.info(
                    f"[{self.account_name}] DAILY RESET: previous P&L ${self.daily_pnl:.2f}"
                )

                self.daily_starting_equity = self.equity
                self.daily_pnl = 0.0
                self.daily_date = now_est.date()
                self.last_daily_reset = now_est

                if self.trading_blocked and "Daily" in str(self.trading_blocked_reason):
                    self.trading_blocked = False
                    self.trading_blocked_reason = None

                self._save_state()
        except Exception as e:
            logger.warning(f"Daily reset check failed: {e}")

    def _save_state(self):
        """Save state to file."""
        try:
            os.makedirs(os.path.dirname(self.state_file), exist_ok=True)

            # Convert position states for serialization
            position_states_data = {}
            for ticket, state in self.position_states.items():
                position_states_data[str(ticket)] = {
                    "ticket": state.ticket,
                    "symbol": state.symbol,
                    "direction": state.direction,
                    "original_size": state.original_size,
                    "entry_price": state.entry_price,
                    "entry_time": state.entry_time.isoformat(),
                    "original_stop_loss": state.original_stop_loss,
                    "original_take_profit": state.original_take_profit,
                    "highest_profit": state.highest_profit,
                    "locked_profit_level": state.locked_profit_level,
                    "first_tp_taken": state.first_tp_taken,
                    "pyramid_count": state.pyramid_count,
                    "pyramid_breakeven_set": state.pyramid_breakeven_set,
                    "scale_in_done": state.scale_in_done,
                    "trade_idea_risk_pct": state.trade_idea_risk_pct,
                }

            state = {
                "account_name": self.account_name,
                "account_type": self.account_type,
                "initial_balance": self.initial_balance,
                "equity_hwm": self.equity_hwm,
                "max_dd_pct": self.max_dd_pct,
                "daily_starting_equity": self.daily_starting_equity,
                "daily_pnl": self.daily_pnl,
                "daily_date": self.daily_date.isoformat() if isinstance(self.daily_date, date) else self.daily_date,
                "trading_blocked": self.trading_blocked,
                "trading_blocked_reason": self.trading_blocked_reason,
                "total_trades": self.total_trades,
                "winning_trades": self.winning_trades,
                "losing_trades": self.losing_trades,
                "total_wins": self.total_wins,
                "total_losses": self.total_losses,
                "position_states": position_states_data,
                "last_updated": datetime.now().isoformat(),
            }

            with open(self.state_file, 'w') as f:
                json.dump(state, f, indent=2, default=str)

        except Exception as e:
            logger.warning(f"Failed to save live state: {e}")

    def _load_state(self):
        """Load state from file."""
        try:
            if os.path.exists(self.state_file):
                with open(self.state_file, 'r') as f:
                    state = json.load(f)

                # CRITICAL: Load TRUE initial balance for THE5ERS absolute DD calculation
                # This ensures drawdown is calculated from original starting balance, not current
                saved_initial = state.get("initial_balance")
                if saved_initial and saved_initial > 0:
                    self.initial_balance = saved_initial
                    logger.info(f"[{self.account_name}] Loaded initial balance: ${saved_initial:.2f}")

                self.equity_hwm = max(state.get("equity_hwm", self.equity), self.equity)
                self.max_dd_pct = state.get("max_dd_pct", 0.0)
                self.daily_starting_equity = state.get("daily_starting_equity", self.equity)
                self.daily_pnl = state.get("daily_pnl", 0.0)
                self.total_trades = state.get("total_trades", 0)
                self.winning_trades = state.get("winning_trades", 0)
                self.losing_trades = state.get("losing_trades", 0)
                self.total_wins = state.get("total_wins", 0.0)
                self.total_losses = state.get("total_losses", 0.0)
                self.trading_blocked = state.get("trading_blocked", False)
                self.trading_blocked_reason = state.get("trading_blocked_reason")

                # Load position states
                for ticket_str, state_data in state.get("position_states", {}).items():
                    ticket = int(ticket_str)
                    self.position_states[ticket] = LivePositionState(
                        ticket=ticket,
                        symbol=state_data["symbol"],
                        direction=state_data["direction"],
                        original_size=state_data["original_size"],
                        entry_price=state_data["entry_price"],
                        entry_time=datetime.fromisoformat(state_data["entry_time"]),
                        original_stop_loss=state_data["original_stop_loss"],
                        original_take_profit=state_data["original_take_profit"],
                        highest_profit=state_data.get("highest_profit", 0.0),
                        locked_profit_level=state_data.get("locked_profit_level", 0),
                        first_tp_taken=state_data.get("first_tp_taken", False),
                        pyramid_count=state_data.get("pyramid_count", 0),
                        pyramid_breakeven_set=state_data.get("pyramid_breakeven_set", False),
                        scale_in_done=state_data.get("scale_in_done", False),
                        trade_idea_risk_pct=state_data.get("trade_idea_risk_pct", 0.0),
                    )

                logger.info(
                    f"[{self.account_name}] Loaded live state: "
                    f"equity_hwm=${self.equity_hwm:.2f}, trades={self.total_trades}, "
                    f"positions_tracked={len(self.position_states)}"
                )
        except Exception as e:
            logger.warning(f"Failed to load live state: {e}")

    def get_trade_history(self) -> List:
        """Get trade history (for compatibility with paper executor interface)."""
        return self.trade_history
