"""
Unit tests for PaperExecutor trailing stop functionality.

Tests verify that:
1. Trailing stop activates at 1R profit
2. Trailing stop updates as price moves favorably
3. Trailing stop locks in profit on reversal
4. Works correctly for both long and short positions
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.paper_executor import PaperExecutor, PaperPosition, TradeDirection, PositionStatus


class TestTrailingStopLong:
    """Test trailing stop for long positions."""

    def test_trailing_stop_activates_at_1r(self):
        """Test that trailing stop activates when profit reaches 1R."""
        executor = PaperExecutor(
            account_name="TEST",
            initial_balance=10000,
            account_type="GFT"
        )

        # Open long position: entry=2650, stop=2640, risk=10 points
        success, msg, pos = executor.open_position(
            symbol="XAUUSD.x",
            direction="buy",
            size=0.1,
            entry_price=2650.0,
            stop_loss=2640.0,  # 10 point risk (1R)
            take_profit=2680.0
        )
        assert success, f"Failed to open position: {msg}"

        # Price moves up but not yet 1R (only 5 points profit)
        executor.update_positions({"XAUUSD.x": {"high": 2655, "low": 2654, "price": 2655}})
        pos = list(executor.open_positions.values())[0]
        assert pos.trailing_stop is None, "Trailing should NOT activate below 1R"

        # Price reaches exactly 1R profit (10 points = 2660)
        executor.update_positions({"XAUUSD.x": {"high": 2660, "low": 2658, "price": 2659}})
        pos = list(executor.open_positions.values())[0]
        assert pos.trailing_stop is not None, "Trailing should activate at 1R"
        # Trail should be at breakeven + 0.1R = 2650 + 1 = 2651
        assert pos.trailing_stop == pytest.approx(2651.0, abs=0.1), \
            f"Initial trail should be ~2651, got {pos.trailing_stop}"

    def test_trailing_stop_updates_with_price(self):
        """Test that trailing stop moves up as price goes higher."""
        executor = PaperExecutor(
            account_name="TEST",
            initial_balance=10000,
            account_type="GFT"
        )

        success, _, _ = executor.open_position(
            symbol="XAUUSD.x",
            direction="buy",
            size=0.1,
            entry_price=2650.0,
            stop_loss=2640.0,  # 10 point risk
            take_profit=2700.0
        )
        assert success

        # Activate trailing at 1R
        executor.update_positions({"XAUUSD.x": {"high": 2660, "low": 2658, "price": 2659}})
        pos = list(executor.open_positions.values())[0]
        initial_trail = pos.trailing_stop

        # Price goes to 2R profit (2670)
        executor.update_positions({"XAUUSD.x": {"high": 2670, "low": 2668, "price": 2669}})
        pos = list(executor.open_positions.values())[0]
        # Trail should be 2670 - (0.5 * 10) = 2665
        assert pos.trailing_stop > initial_trail, "Trailing should have moved up"
        assert pos.trailing_stop == pytest.approx(2665.0, abs=0.1), \
            f"Trail at 2R should be ~2665, got {pos.trailing_stop}"

        # Price goes even higher to 3R (2680)
        executor.update_positions({"XAUUSD.x": {"high": 2680, "low": 2678, "price": 2679}})
        pos = list(executor.open_positions.values())[0]
        # Trail should be 2680 - (0.5 * 10) = 2675
        assert pos.trailing_stop == pytest.approx(2675.0, abs=0.1), \
            f"Trail at 3R should be ~2675, got {pos.trailing_stop}"

    def test_trailing_stop_locks_profit(self):
        """Test that trailing stop closes position with profit on reversal."""
        executor = PaperExecutor(
            account_name="TEST",
            initial_balance=10000,
            account_type="GFT"
        )

        success, _, _ = executor.open_position(
            symbol="XAUUSD.x",
            direction="buy",
            size=0.1,
            entry_price=2650.0,
            stop_loss=2640.0,  # 10 point risk
            take_profit=2700.0
        )
        assert success

        # Move to 2R profit, trail at 2665
        executor.update_positions({"XAUUSD.x": {"high": 2670, "low": 2668, "price": 2669}})

        # Price reverses and hits trailing stop
        closed = executor.update_positions({"XAUUSD.x": {"high": 2666, "low": 2664, "price": 2665}})
        assert len(closed) == 1, "Position should have closed on trailing stop"
        assert closed[0].status == PositionStatus.CLOSED_STOP
        assert closed[0].realized_pnl > 0, f"Should have profit, got {closed[0].realized_pnl}"
        # Profit should be ~1.5R (15 points * 0.1 = $1.5)
        assert closed[0].realized_pnl == pytest.approx(1.5, abs=0.5)

    def test_trailing_stop_doesnt_move_down(self):
        """Test that trailing stop never moves backward (down for longs)."""
        executor = PaperExecutor(
            account_name="TEST",
            initial_balance=10000,
            account_type="GFT"
        )

        success, _, _ = executor.open_position(
            symbol="XAUUSD.x",
            direction="buy",
            size=0.1,
            entry_price=2650.0,
            stop_loss=2640.0,
            take_profit=2700.0
        )
        assert success

        # Move to 3R, trail at 2675
        executor.update_positions({"XAUUSD.x": {"high": 2680, "low": 2678, "price": 2679}})
        pos = list(executor.open_positions.values())[0]
        high_trail = pos.trailing_stop

        # Price drops but doesn't hit trail
        executor.update_positions({"XAUUSD.x": {"high": 2677, "low": 2676, "price": 2676}})
        pos = list(executor.open_positions.values())[0]
        assert pos.trailing_stop == high_trail, "Trailing should NOT move down"


class TestTrailingStopShort:
    """Test trailing stop for short positions."""

    def test_trailing_stop_activates_short(self):
        """Test trailing stop activates for short at 1R profit."""
        executor = PaperExecutor(
            account_name="TEST",
            initial_balance=10000,
            account_type="GFT"
        )

        # Open short: entry=2650, stop=2660, risk=10 points
        success, msg, pos = executor.open_position(
            symbol="XAUUSD.x",
            direction="sell",
            size=0.1,
            entry_price=2650.0,
            stop_loss=2660.0,  # 10 point risk
            take_profit=2620.0
        )
        assert success, f"Failed to open position: {msg}"

        # Price drops to 1R profit (2640)
        executor.update_positions({"XAUUSD.x": {"high": 2642, "low": 2640, "price": 2641}})
        pos = list(executor.open_positions.values())[0]
        assert pos.trailing_stop is not None, "Trailing should activate at 1R for short"
        # Trail should be at breakeven - 0.1R = 2650 - 1 = 2649
        assert pos.trailing_stop == pytest.approx(2649.0, abs=0.1)

    def test_trailing_stop_updates_short(self):
        """Test trailing stop moves down for profitable short."""
        executor = PaperExecutor(
            account_name="TEST",
            initial_balance=10000,
            account_type="GFT"
        )

        success, _, _ = executor.open_position(
            symbol="XAUUSD.x",
            direction="sell",
            size=0.1,
            entry_price=2650.0,
            stop_loss=2660.0,  # 10 point risk
            take_profit=2600.0
        )
        assert success

        # Move to 2R profit (2630), trail should be 2630 + 5 = 2635
        executor.update_positions({"XAUUSD.x": {"high": 2632, "low": 2630, "price": 2631}})
        pos = list(executor.open_positions.values())[0]
        assert pos.trailing_stop == pytest.approx(2635.0, abs=0.1), \
            f"Trail at 2R short should be ~2635, got {pos.trailing_stop}"

    def test_trailing_stop_locks_profit_short(self):
        """Test trailing stop closes short with profit on reversal."""
        executor = PaperExecutor(
            account_name="TEST",
            initial_balance=10000,
            account_type="GFT"
        )

        success, _, _ = executor.open_position(
            symbol="XAUUSD.x",
            direction="sell",
            size=0.1,
            entry_price=2650.0,
            stop_loss=2660.0,
            take_profit=2600.0
        )
        assert success

        # Move to 2R profit, trail at 2635
        executor.update_positions({"XAUUSD.x": {"high": 2632, "low": 2630, "price": 2631}})

        # Price reverses up and hits trailing
        closed = executor.update_positions({"XAUUSD.x": {"high": 2636, "low": 2634, "price": 2635}})
        assert len(closed) == 1, "Position should have closed on trailing stop"
        assert closed[0].realized_pnl > 0, f"Should have profit, got {closed[0].realized_pnl}"


class TestTrailingStopEdgeCases:
    """Edge case tests for trailing stop."""

    def test_no_trailing_below_breakeven(self):
        """Test position still uses original stop if not at 1R profit."""
        executor = PaperExecutor(
            account_name="TEST",
            initial_balance=10000,
            account_type="GFT"
        )

        success, _, _ = executor.open_position(
            symbol="XAUUSD.x",
            direction="buy",
            size=0.1,
            entry_price=2650.0,
            stop_loss=2640.0,
            take_profit=2680.0
        )
        assert success

        # Price goes slightly up then hits original stop
        executor.update_positions({"XAUUSD.x": {"high": 2655, "low": 2654, "price": 2654}})
        closed = executor.update_positions({"XAUUSD.x": {"high": 2642, "low": 2638, "price": 2639}})

        assert len(closed) == 1, "Should close on original stop"
        assert closed[0].realized_pnl < 0, "Should be a loss"

    def test_take_profit_still_works(self):
        """Test that take profit still triggers even with trailing active."""
        executor = PaperExecutor(
            account_name="TEST",
            initial_balance=10000,
            account_type="GFT"
        )

        success, _, _ = executor.open_position(
            symbol="XAUUSD.x",
            direction="buy",
            size=0.1,
            entry_price=2650.0,
            stop_loss=2640.0,
            take_profit=2680.0
        )
        assert success

        # Activate trailing at 1R
        executor.update_positions({"XAUUSD.x": {"high": 2660, "low": 2658, "price": 2659}})

        # Price hits take profit
        closed = executor.update_positions({"XAUUSD.x": {"high": 2682, "low": 2678, "price": 2680}})
        assert len(closed) == 1
        assert closed[0].status == PositionStatus.CLOSED_TARGET, \
            f"Should close at TP, not trailing. Status: {closed[0].status}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
