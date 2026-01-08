"""
Live Executor - Real MT5 Trade Execution.

Same interface as PaperExecutor but executes real trades through MT5.
Uses the same compliance checks, position sizing, and risk management.
"""

import logging
import os
import json
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict, field
from enum import Enum

from .mt5_connector import MT5Connector, MT5Credentials
from .paper_executor import AccountState, PositionStatus

logger = logging.getLogger(__name__)

# Magic number for identifying our bot's trades
SOVEREIGN_MAGIC = 123456


@dataclass
class LivePosition:
    """Represents a live MT5 position."""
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

    @property
    def is_long(self) -> bool:
        return self.direction.lower() in ('long', 'buy')


class LiveExecutor:
    """
    Live trade executor using MT5.

    Same interface as PaperExecutor for drop-in replacement.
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

        # Initialize compliance limits
        self._init_compliance()

        # State file for persistence
        self.state_file = f"state/live_{account_name.lower()}_state.json"
        self._load_state()

        logger.info(
            f"[{account_name}] Live executor initialized: "
            f"${self.balance:.2f}, type={account_type}"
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
            self.min_trade_duration_seconds = 120
        else:  # THE5ERS
            self.max_floating_loss_pct = 10.0
            self.guardian_floating_pct = 10.0
            self.max_daily_dd_pct = 5.0
            self.guardian_daily_dd_pct = 4.0
            self.max_total_dd_pct = 10.0
            self.guardian_total_dd_pct = 8.0
            self.daily_profit_cap = float('inf')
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

        # Create position object
        position = LivePosition(
            ticket=result['ticket'],
            symbol=symbol,
            direction='long' if direction.lower() in ('buy', 'long') else 'short',
            size=size,
            entry_price=result['price'],
            current_price=result['price'],
            stop_loss=stop_loss,
            take_profit=take_profit,
            unrealized_pnl=0.0,
            entry_time=datetime.now(),
            comment=comment
        )

        self.total_trades += 1

        # Calculate risk for logging
        risk_pct = abs(entry_price - stop_loss) / entry_price * 100

        logger.info(
            f"[{self.account_name}] LIVE OPEN: {direction.upper()} {symbol} "
            f"size={size:.4f} @ {result['price']:.5f} "
            f"SL={stop_loss:.5f} TP={take_profit:.5f} risk={risk_pct:.2f}%"
        )

        self._update_equity()
        self._save_state()

        return True, "Position opened", position

    def _check_pre_trade_compliance(
        self,
        symbol: str,
        size: float,
        entry_price: float,
        stop_loss: float
    ) -> Tuple[bool, str]:
        """Check pre-trade compliance rules."""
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

        # GFT: Check floating loss
        if self.account_type == "GFT":
            potential_loss_pct = abs(entry_price - stop_loss) / entry_price * 100
            if potential_loss_pct > self.guardian_floating_pct:
                return False, f"Stop too wide for GFT ({potential_loss_pct:.1f}%)"

        return True, "OK"

    def get_open_positions(self) -> List[LivePosition]:
        """Get all open positions from MT5."""
        mt5_positions = self.mt5.get_positions()

        positions = []
        for p in mt5_positions:
            # Only include positions opened by our bot
            if p.get('magic') == SOVEREIGN_MAGIC:
                positions.append(LivePosition(
                    ticket=p['ticket'],
                    symbol=p['symbol'],
                    direction='long' if p['type'] == 'buy' else 'short',
                    size=p['volume'],
                    entry_price=p['price_open'],
                    current_price=p['price_current'],
                    stop_loss=p['sl'],
                    take_profit=p['tp'],
                    unrealized_pnl=p['profit'],
                    entry_time=p['time'],
                    comment=p.get('comment', '')
                ))

        return positions

    def close_position(self, ticket: int, comment: str = "Close") -> Tuple[bool, str, float]:
        """
        Close a position by ticket.

        Returns:
            Tuple of (success, message, profit)
        """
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
            self._update_equity()
            self._save_state()

            logger.info(f"[{self.account_name}] LIVE CLOSE: ticket={ticket} P&L=${profit:.2f}")
            return True, "Position closed", profit

        return False, result['message'], 0.0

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
        """
        Check account compliance and return status.

        Returns:
            Tuple of (is_compliant, emergency_closed, dd_stats)
        """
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

        emergency_closed = []

        # Check total DD guardian - close all if breached
        if current_dd >= self.guardian_total_dd_pct:
            positions = self.get_open_positions()
            if positions:
                logger.critical(
                    f"[{self.account_name}] TOTAL DD GUARDIAN BREACH: {current_dd:.1f}% "
                    f"- CLOSING {len(positions)} POSITIONS"
                )
                for pos in positions:
                    self.close_position(pos.ticket, "DD_GUARDIAN")
                    emergency_closed.append(pos)

                self.trading_blocked = True
                self.trading_blocked_reason = f"Total DD breach: {current_dd:.1f}%"

        # Check daily DD guardian
        elif daily_dd >= self.guardian_daily_dd_pct:
            positions = self.get_open_positions()
            if positions:
                logger.critical(
                    f"[{self.account_name}] DAILY DD GUARDIAN BREACH: {daily_dd:.1f}%"
                )
                for pos in positions:
                    self.close_position(pos.ticket, "DAILY_DD")
                    emergency_closed.append(pos)

                self.trading_blocked = True
                self.trading_blocked_reason = f"Daily DD breach: {daily_dd:.1f}%"

        is_compliant = (
            current_dd < self.guardian_total_dd_pct and
            daily_dd < self.guardian_daily_dd_pct and
            not self.trading_blocked
        )

        return is_compliant, emergency_closed, dd_stats

    def _update_equity(self):
        """Update equity from MT5."""
        account_info = self.mt5.get_account_info()
        if account_info:
            self.balance = account_info['balance']
            self.equity = account_info['equity']

            # Update HWM
            if self.equity > self.equity_hwm:
                self.equity_hwm = self.equity

            # Update max DD
            current_dd = self._calculate_total_dd()
            if current_dd > self.max_dd_pct:
                self.max_dd_pct = current_dd

    def _check_daily_reset(self):
        """Check if daily stats should reset (5 PM EST)."""
        from datetime import timezone
        import pytz

        try:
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

                # Clear daily trading block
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

                logger.info(
                    f"[{self.account_name}] Loaded live state: "
                    f"equity_hwm=${self.equity_hwm:.2f}, trades={self.total_trades}"
                )
        except Exception as e:
            logger.warning(f"Failed to load live state: {e}")
