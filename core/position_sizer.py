# core/position_sizer.py
"""
Position Sizer for High-Frequency Multi-Alpha Trading.

Key insight: Many small positions, not few large ones.
Max risk per trade: 0.5% (allows for more positions simultaneously)

Target: 4-6 simultaneous positions with 0.5% risk each

COMPLIANCE INTEGRATION:
- GFT: Max 2% risk per trade, stop distance must not breach -2% floating loss
- The5ers: More flexible, but respects daily loss limits
"""

import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
import logging

from config.trading_params import get_params


logger = logging.getLogger(__name__)


# CLEAN TESTING MODE: All symbol multipliers set to 1.0 (no favorites)
SYMBOL_SIZE_MULTIPLIER = {
    'XAUUSD': 1.0,   # DISABLED - was 1.2
    'XAGUSD': 1.0,   # DISABLED - was 1.2
    'NAS100': 1.0,   # DISABLED - was 1.15
    'UK100': 1.0,    # DISABLED - was 1.1
    'SPX500': 1.0,   # DISABLED - was 1.1
    'EURUSD': 1.0,   # No change
}


def get_size_multiplier(symbol: str) -> float:
    """Get position size multiplier based on symbol's historical Sharpe."""
    if not symbol:
        return 1.0
    clean = symbol.upper().replace('.X', '').replace('-', '')
    for key, mult in SYMBOL_SIZE_MULTIPLIER.items():
        if key in clean:
            return mult
    return 1.0


@dataclass
class PositionSize:
    """Position sizing result."""
    size: float
    risk_amount: float
    risk_pct: float
    kelly_fraction: float
    regime_adjustment: float
    reason: str


class PositionSizer:
    """
    Position sizing for high-frequency multi-alpha trading.

    Key insight: Many small positions, not few large ones.
    This allows us to take more trades and let the edge compound.
    """

    def __init__(
        self,
        base_risk_pct: float = 0.1,   # CLEAN TESTING: Fixed 0.1% per trade
        max_risk_pct: float = 0.1,    # CLEAN TESTING: Fixed 0.1%
        min_risk_pct: float = 0.1,    # CLEAN TESTING: Fixed 0.1%
        max_positions: int = 10,      # Allow many positions
        max_total_risk: float = 100.0, # DISABLED
        max_trade_idea_risk_pct: float = 100.0  # DISABLED
    ):
        """
        Initialize position sizer.

        CLEAN TESTING MODE:
        - Fixed 0.1% risk per trade ($10 on $10K account)
        - All checks disabled
        - No scaling based on DD, confidence, or symbol

        Args:
            base_risk_pct: Base risk per trade (0.1% for clean testing)
            max_risk_pct: Maximum risk per trade
            min_risk_pct: Minimum risk per trade
            max_positions: Maximum simultaneous positions
            max_total_risk: Maximum total risk exposure (DISABLED)
        """
        self.base_risk_pct = base_risk_pct
        self.max_risk_pct = max_risk_pct
        self.min_risk_pct = min_risk_pct
        self.max_positions = max_positions
        self.max_total_risk = max_total_risk
        self.max_trade_idea_risk_pct = max_trade_idea_risk_pct

        # Performance tracking for Kelly calculation
        self.win_count = 0
        self.loss_count = 0
        self.total_wins = 0.0
        self.total_losses = 0.0

    def calculate(
        self,
        account_balance: float,
        current_drawdown_pct: float,
        max_drawdown_pct: float,
        stop_loss_pct: float,
        signal_confidence: float,
        signal_position_size: float = 1.0,  # From multi-alpha (0-1)
        open_positions_count: int = 0,
        current_total_risk: float = 0.0,
        regime: str = "multi_alpha",
        trend_strength: float = 0.5,
        symbol: str = None
    ) -> PositionSize:
        """
        Calculate safe position size.

        Args:
            account_balance: Current account balance
            current_drawdown_pct: Current drawdown from peak
            max_drawdown_pct: Maximum allowed drawdown
            stop_loss_pct: Stop loss distance as percentage
            signal_confidence: Signal confidence 0-1
            signal_position_size: Position size scalar from multi-alpha (0-1)
            open_positions_count: Number of currently open positions
            current_total_risk: Current total risk exposure
            regime: Market regime (ignored in multi-alpha mode)
            trend_strength: Trend strength (ignored in multi-alpha mode)
            symbol: Trading symbol for asset-specific params

        Returns:
            PositionSize with all sizing details
        """
        # CLEAN TESTING MODE: Only check max positions (10)
        if open_positions_count >= self.max_positions:
            return PositionSize(
                size=0,
                risk_amount=0,
                risk_pct=0,
                kelly_fraction=0,
                regime_adjustment=0,
                reason="max_positions_reached"
            )

        # CLEAN TESTING MODE: Fixed 0.1% risk - NO scaling, NO adjustments
        risk_pct = 0.1  # Fixed $10 per trade on $10K

        # Calculate dollar risk
        risk_amount = account_balance * (risk_pct / 100)

        # Calculate position size
        if stop_loss_pct > 0:
            position_size = risk_amount / (stop_loss_pct / 100)
        else:
            position_size = 0

        return PositionSize(
            size=position_size,
            risk_amount=risk_amount,
            risk_pct=risk_pct,
            kelly_fraction=0,
            regime_adjustment=1.0,
            reason="approved"
        )

    def calculate_simple(
        self,
        account_balance: float,
        current_dd_pct: float,
        max_dd_pct: float,
        stop_distance_pct: float,
        signal_confidence: float,
        signal_position_size: float,
        open_positions_count: int = 0
    ) -> dict:
        """
        Simplified calculation for backtest compatibility.

        CLEAN TESTING MODE: Fixed 0.1% risk, no checks except max positions.

        Args:
            account_balance: Current account balance
            current_dd_pct: Current drawdown percentage (IGNORED)
            max_dd_pct: Maximum drawdown limit (IGNORED)
            stop_distance_pct: Stop loss distance as percentage
            signal_confidence: Signal confidence 0-1 (IGNORED)
            signal_position_size: Position size from multi-alpha (IGNORED)
            open_positions_count: Number of open positions

        Returns:
            Dict with size, risk_amount, risk_pct, reason
        """
        # CLEAN TESTING MODE: Only check max positions
        if open_positions_count >= self.max_positions:
            return {"size": 0, "risk_amount": 0, "risk_pct": 0, "reason": "max_positions"}

        # Fixed 0.1% risk - no scaling
        risk_pct = 0.1

        # Calculate dollar risk
        risk_amount = account_balance * (risk_pct / 100)

        # Calculate position size
        if stop_distance_pct > 0:
            size = risk_amount / (stop_distance_pct / 100)
        else:
            size = 0

        return {
            "size": size,
            "risk_amount": risk_amount,
            "risk_pct": risk_pct,
            "reason": "approved"
        }

    def _calculate_kelly(self) -> float:
        """Calculate Kelly fraction from historical performance."""
        total_trades = self.win_count + self.loss_count

        if total_trades < 20:
            # Not enough data - use conservative default
            return 0.1

        win_rate = self.win_count / total_trades

        if self.loss_count > 0 and self.win_count > 0:
            avg_win = self.total_wins / self.win_count
            avg_loss = self.total_losses / self.loss_count

            if avg_loss > 0:
                win_loss_ratio = avg_win / avg_loss
                kelly = win_rate - ((1 - win_rate) / win_loss_ratio)
                return max(0.05, min(0.5, kelly))  # Cap between 5% and 50%

        return 0.1

    def update_performance(self, pnl: float):
        """Update performance stats for Kelly calculation."""
        if pnl > 0:
            self.win_count += 1
            self.total_wins += pnl
        else:
            self.loss_count += 1
            self.total_losses += abs(pnl)

    def reset_performance(self):
        """Reset performance tracking."""
        self.win_count = 0
        self.loss_count = 0
        self.total_wins = 0.0
        self.total_losses = 0.0

    def get_stats(self) -> Dict:
        """Get position sizing statistics."""
        total_trades = self.win_count + self.loss_count
        win_rate = self.win_count / total_trades if total_trades > 0 else 0

        return {
            "total_trades": total_trades,
            "win_rate": win_rate,
            "avg_win": self.total_wins / self.win_count if self.win_count > 0 else 0,
            "avg_loss": self.total_losses / self.loss_count if self.loss_count > 0 else 0,
            "kelly": self._calculate_kelly()
        }

    def calculate_with_compliance(
        self,
        account_balance: float,
        account_equity: float,
        stop_distance_pct: float,
        signal_confidence: float,
        account_type: str = "GFT",
        current_dd_pct: float = 0.0,
        symbol: str = None
    ) -> Tuple[Dict, str]:
        """
        Calculate position size with prop firm compliance checks.

        CLEAN TESTING MODE: All compliance checks DISABLED.
        Fixed 0.1% risk per trade.

        Args:
            account_balance: Current account balance
            account_equity: Current account equity
            stop_distance_pct: Stop loss distance as percentage of entry
            signal_confidence: Signal confidence 0-1 (IGNORED)
            account_type: "GFT" or "THE5ERS" (IGNORED)
            current_dd_pct: Current drawdown percentage (IGNORED)
            symbol: Trading symbol (IGNORED)

        Returns:
            Tuple of (position_dict, rejection_reason or None)
        """
        # CLEAN TESTING MODE: Fixed 0.1% risk, NO compliance checks
        risk_pct = 0.1

        # Calculate dollar risk and position size
        risk_amount = account_equity * (risk_pct / 100)

        if stop_distance_pct > 0:
            position_size = risk_amount / (stop_distance_pct / 100)
        else:
            position_size = 0

        return {
            "size": position_size,
            "risk_amount": risk_amount,
            "risk_pct": risk_pct,
            "reason": "approved",
            "compliance": {
                "account_type": "CLEAN_TESTING",
                "max_risk_pct": 100.0,
                "guardian_floating_pct": 100.0,
                "dd_room": 100.0,
            }
        }, None
