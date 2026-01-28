"""
V5 Backtest Execution Simulator

Simulate trade execution with realistic costs:
- Spread (per symbol, per session)
- Slippage (0.5 pip estimate)
- Commission (if applicable)
- Swap/financing (for overnight holds)
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.asset_class_params import get_asset_class, get_position_size_multiplier
from scripts.backtest.multi_alpha_backtest import Signal, StrategyType

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """Executed trade record."""
    signal: Signal
    entry_time: datetime
    entry_price: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None  # "TP", "SL", "TIMEOUT", "FORCED"
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    pnl_r: Optional[float] = None  # P&L in R (risk units)
    costs: Optional[float] = None
    position_size: float = 1.0
    lots: float = 0.0
    duration_bars: int = 0


class ExecutionSimulator:
    """
    Simulate realistic trade execution for backtesting.

    Includes:
    - Spread costs
    - Slippage
    - Position sizing based on risk
    - Order-by-order execution
    """

    # Realistic spreads by symbol (in pips/points)
    SPREADS = {
        # Forex majors (pips)
        "EURUSD": 1.0, "GBPUSD": 1.2, "USDJPY": 1.0, "AUDUSD": 1.2,
        "USDCAD": 1.5, "USDCHF": 1.5,
        # Forex crosses (pips)
        "EURJPY": 1.5, "GBPJPY": 2.0, "CADJPY": 2.0, "AUDJPY": 2.0,
        "EURGBP": 1.5, "EURCHF": 2.0,
        # Crypto (USD)
        "BTCUSD": 50.0, "ETHUSD": 3.0, "SOLUSD": 0.5, "XRPUSD": 0.005,
        # Indices (points)
        "US30": 3.0, "US500": 0.5, "SPX500": 0.5, "NAS100": 1.5,
        # Metals (USD)
        "XAUUSD": 0.30, "XAGUSD": 0.03,
    }

    # Pip values for forex (standard lot = 100,000 units)
    PIP_VALUES = {
        "EURUSD": 10.0, "GBPUSD": 10.0, "AUDUSD": 10.0, "NZDUSD": 10.0,
        "USDCAD": 7.5, "USDCHF": 10.5, "USDJPY": 9.2,
        "EURJPY": 9.2, "GBPJPY": 9.2, "CADJPY": 9.2, "AUDJPY": 9.2,
        "EURGBP": 12.5, "EURCHF": 10.5,
    }

    # Point values for other instruments
    POINT_VALUES = {
        "BTCUSD": 1.0,   # $1 per point per lot
        "ETHUSD": 1.0,
        "SOLUSD": 100.0,  # Contract multiplier
        "XRPUSD": 10000.0,
        "US30": 1.0,
        "US500": 10.0,
        "SPX500": 10.0,
        "NAS100": 1.0,
        "XAUUSD": 100.0,  # 100 oz per lot
        "XAGUSD": 5000.0, # 5000 oz per lot
    }

    SLIPPAGE_PIPS = 0.5  # Average slippage in pips

    def __init__(self, initial_balance: float = 10000.0,
                 risk_per_trade: float = 0.005,
                 max_positions: int = 15):
        """
        Initialize execution simulator.

        Args:
            initial_balance: Starting account balance
            risk_per_trade: Risk percentage per trade (0.005 = 0.5%)
            max_positions: Maximum concurrent positions
        """
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.equity = initial_balance
        self.risk_per_trade = risk_per_trade
        self.max_positions = max_positions

        self.trades: List[Trade] = []
        self.open_positions: Dict[str, Trade] = {}  # symbol -> Trade
        self.equity_curve: List[Tuple[datetime, float]] = []
        self.balance_curve: List[Tuple[datetime, float]] = []

    def get_spread_cost(self, symbol: str) -> float:
        """
        Get spread in price terms.

        Args:
            symbol: Trading symbol

        Returns:
            Spread in price units
        """
        clean_symbol = symbol.upper().replace('.X', '').replace('.R', '')
        spread_pips = self.SPREADS.get(clean_symbol, 2.0)

        # Convert to price based on instrument type
        asset_class = get_asset_class(symbol)

        if asset_class in ['forex', 'forex_major', 'forex_cross']:
            # Forex: 1 pip = 0.0001 for most, 0.01 for JPY pairs
            if 'JPY' in clean_symbol:
                return spread_pips * 0.01
            else:
                return spread_pips * 0.0001
        elif asset_class == 'crypto':
            return spread_pips  # Already in USD
        elif 'metals' in asset_class:
            return spread_pips  # USD for gold, cents for silver
        else:
            return spread_pips  # Points for indices

    def get_slippage_cost(self, symbol: str, direction: int) -> float:
        """
        Get slippage in price terms.

        Args:
            symbol: Trading symbol
            direction: 1 for buy, -1 for sell

        Returns:
            Slippage cost (always adverse to trader)
        """
        clean_symbol = symbol.upper().replace('.X', '').replace('.R', '')
        asset_class = get_asset_class(symbol)

        if asset_class in ['forex', 'forex_major', 'forex_cross']:
            if 'JPY' in clean_symbol:
                slip = self.SLIPPAGE_PIPS * 0.01
            else:
                slip = self.SLIPPAGE_PIPS * 0.0001
        elif asset_class == 'crypto':
            slip = self.SLIPPAGE_PIPS * 10  # $5 slippage for BTC
        elif 'metals' in asset_class:
            slip = self.SLIPPAGE_PIPS * 0.10  # $0.05 for gold
        else:
            slip = self.SLIPPAGE_PIPS  # Points for indices

        # Adverse slippage: worse for trader
        return slip * direction  # Positive for buys, negative for sells

    def calculate_position_size(self, entry: float, sl: float,
                                symbol: str, signal: Signal) -> Tuple[float, float]:
        """
        Calculate position size based on risk.

        Args:
            entry: Entry price
            sl: Stop loss price
            symbol: Trading symbol
            signal: Signal object

        Returns:
            Tuple of (lots, position_size_multiplier)
        """
        risk_amount = self.balance * self.risk_per_trade
        sl_distance = abs(entry - sl)

        if sl_distance == 0:
            return 0.0, 0.0

        # Get position size multiplier from config
        pos_multiplier = get_position_size_multiplier(symbol)
        pos_multiplier *= signal.confidence  # Scale by confidence

        clean_symbol = symbol.upper().replace('.X', '').replace('.R', '')
        asset_class = get_asset_class(symbol)

        if asset_class in ['forex', 'forex_major', 'forex_cross']:
            # Forex: calculate lots
            pip_value = self.PIP_VALUES.get(clean_symbol, 10.0)
            if 'JPY' in clean_symbol:
                pips_risk = sl_distance / 0.01
            else:
                pips_risk = sl_distance / 0.0001

            # Risk = lots * pips * pip_value
            lots = risk_amount / (pips_risk * pip_value)
            lots = round(lots, 2)  # Round to 0.01 lots
            lots = min(lots, 10.0)  # Cap at 10 lots

        elif asset_class == 'crypto':
            # Crypto: calculate units
            point_value = self.POINT_VALUES.get(clean_symbol, 1.0)
            lots = risk_amount / (sl_distance * point_value)
            lots = round(lots, 4)

        elif 'metals' in asset_class:
            point_value = self.POINT_VALUES.get(clean_symbol, 100.0)
            lots = risk_amount / (sl_distance * point_value)
            lots = round(lots, 2)
            lots = min(lots, 5.0)  # Cap for metals

        else:  # Indices
            point_value = self.POINT_VALUES.get(clean_symbol, 1.0)
            lots = risk_amount / (sl_distance * point_value)
            lots = round(lots, 2)
            lots = min(lots, 20.0)

        # Apply multiplier
        lots *= pos_multiplier

        return max(0.01, lots), pos_multiplier

    def calculate_pnl(self, entry: float, exit_price: float,
                      direction: int, lots: float, symbol: str) -> float:
        """
        Calculate P&L for a trade.

        Args:
            entry: Entry price
            exit_price: Exit price
            direction: 1 for long, -1 for short
            lots: Position size in lots
            symbol: Trading symbol

        Returns:
            P&L in account currency
        """
        clean_symbol = symbol.upper().replace('.X', '').replace('.R', '')
        asset_class = get_asset_class(symbol)

        price_diff = (exit_price - entry) * direction

        if asset_class in ['forex', 'forex_major', 'forex_cross']:
            pip_value = self.PIP_VALUES.get(clean_symbol, 10.0)
            if 'JPY' in clean_symbol:
                pips = price_diff / 0.01
            else:
                pips = price_diff / 0.0001
            pnl = lots * pips * pip_value

        elif asset_class == 'crypto':
            point_value = self.POINT_VALUES.get(clean_symbol, 1.0)
            pnl = lots * price_diff * point_value

        elif 'metals' in asset_class:
            point_value = self.POINT_VALUES.get(clean_symbol, 100.0)
            pnl = lots * price_diff * point_value

        else:  # Indices
            point_value = self.POINT_VALUES.get(clean_symbol, 1.0)
            pnl = lots * price_diff * point_value

        return pnl

    def simulate_trade(self, signal: Signal,
                       future_data: pd.DataFrame) -> Optional[Trade]:
        """
        Simulate single trade execution.

        1. Apply spread to entry
        2. Apply slippage
        3. Walk forward through data
        4. Exit on TP, SL, or timeout
        5. Calculate P&L after costs

        Args:
            signal: Signal object with entry details
            future_data: DataFrame starting from signal timestamp

        Returns:
            Trade object or None if not executed
        """
        if len(future_data) < 2:
            return None

        symbol = signal.symbol
        direction = signal.direction

        # Get entry bar
        entry_bar = future_data.iloc[0]
        entry_price = signal.entry_price

        # Apply spread (adverse to trader)
        spread = self.get_spread_cost(symbol)
        if direction == 1:  # Buy
            entry_price += spread / 2  # Pay half spread on entry
        else:  # Sell
            entry_price -= spread / 2

        # Apply slippage
        slippage = self.get_slippage_cost(symbol, direction)
        entry_price += slippage

        # Calculate position size
        lots, pos_mult = self.calculate_position_size(
            entry_price, signal.stop_loss, symbol, signal
        )

        if lots <= 0:
            return None

        # Create trade record
        trade = Trade(
            signal=signal,
            entry_time=signal.timestamp,
            entry_price=entry_price,
            position_size=pos_mult,
            lots=lots,
        )

        # Track costs
        total_costs = abs(spread) * lots

        # Walk forward through bars to find exit
        exit_price = None
        exit_reason = None
        exit_time = None
        duration_bars = 0

        max_bars = min(len(future_data), signal.expected_holding * 3)  # Max 3x holding period

        for i in range(1, max_bars):
            bar = future_data.iloc[i]
            duration_bars += 1

            high = bar['high']
            low = bar['low']
            close = bar['close']

            # Check SL hit (use high/low based on direction)
            if direction == 1:  # Long
                if low <= signal.stop_loss:
                    exit_price = signal.stop_loss
                    exit_reason = "SL"
                    exit_time = bar.name if hasattr(bar, 'name') else signal.timestamp + timedelta(hours=i)
                    break
            else:  # Short
                if high >= signal.stop_loss:
                    exit_price = signal.stop_loss
                    exit_reason = "SL"
                    exit_time = bar.name if hasattr(bar, 'name') else signal.timestamp + timedelta(hours=i)
                    break

            # Check TP hit
            if direction == 1:  # Long
                if high >= signal.take_profit:
                    exit_price = signal.take_profit
                    exit_reason = "TP"
                    exit_time = bar.name if hasattr(bar, 'name') else signal.timestamp + timedelta(hours=i)
                    break
            else:  # Short
                if low <= signal.take_profit:
                    exit_price = signal.take_profit
                    exit_reason = "TP"
                    exit_time = bar.name if hasattr(bar, 'name') else signal.timestamp + timedelta(hours=i)
                    break

            # Check timeout
            if duration_bars >= signal.expected_holding:
                exit_price = close
                exit_reason = "TIMEOUT"
                exit_time = bar.name if hasattr(bar, 'name') else signal.timestamp + timedelta(hours=i)
                break

        # If no exit found, use last bar
        if exit_price is None:
            last_bar = future_data.iloc[-1]
            exit_price = last_bar['close']
            exit_reason = "END"
            exit_time = last_bar.name if hasattr(last_bar, 'name') else signal.timestamp + timedelta(hours=len(future_data))

        # Apply spread on exit
        if direction == 1:  # Long: sell at bid
            exit_price -= spread / 2
        else:  # Short: buy at ask
            exit_price += spread / 2

        # Calculate P&L
        pnl = self.calculate_pnl(entry_price, exit_price, direction, lots, symbol)

        # Subtract costs
        pnl -= total_costs

        # Calculate P&L percentage
        risk_amount = self.balance * self.risk_per_trade
        pnl_pct = pnl / self.balance * 100

        # Calculate R (risk units)
        pnl_r = pnl / risk_amount if risk_amount > 0 else 0

        # Update trade
        trade.exit_time = exit_time
        trade.exit_price = exit_price
        trade.exit_reason = exit_reason
        trade.pnl = pnl
        trade.pnl_pct = pnl_pct
        trade.pnl_r = pnl_r
        trade.costs = total_costs
        trade.duration_bars = duration_bars

        return trade

    def run_backtest(self, signals: List[Signal],
                     data: Dict[str, pd.DataFrame]) -> List[Trade]:
        """
        Run full backtest simulation.

        Args:
            signals: List of Signal objects (should be sorted by timestamp)
            data: Dictionary mapping symbol to DataFrame

        Returns:
            List of Trade objects
        """
        self.trades = []
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.equity_curve = [(datetime(2023, 1, 1), self.initial_balance)]
        self.balance_curve = [(datetime(2023, 1, 1), self.initial_balance)]
        self.open_positions = {}

        # Sort signals by timestamp
        signals = sorted(signals, key=lambda s: s.timestamp)

        logger.info(f"Running backtest on {len(signals)} signals...")

        for i, signal in enumerate(signals):
            # Check if we have data for this symbol
            if signal.symbol not in data:
                continue

            df = data[signal.symbol]

            # Skip if already have position in this symbol
            if signal.symbol in self.open_positions:
                continue

            # Check max positions
            if len(self.open_positions) >= self.max_positions:
                continue

            # Get future data from signal timestamp
            try:
                signal_idx = df.index.get_loc(signal.timestamp)
                if isinstance(signal_idx, slice):
                    signal_idx = signal_idx.start
                future_data = df.iloc[signal_idx:]
            except (KeyError, TypeError):
                # Try to find closest timestamp
                try:
                    future_data = df[df.index >= signal.timestamp]
                except:
                    continue

            if len(future_data) < 2:
                continue

            # Simulate trade
            trade = self.simulate_trade(signal, future_data)

            if trade is None:
                continue

            # Update balance
            self.balance += trade.pnl
            self.equity = self.balance

            # Record
            self.trades.append(trade)
            self.equity_curve.append((trade.exit_time, self.equity))
            self.balance_curve.append((trade.exit_time, self.balance))

            if (i + 1) % 100 == 0:
                logger.info(f"Processed {i + 1}/{len(signals)} signals, "
                           f"balance: ${self.balance:,.2f}")

        logger.info(f"Backtest complete: {len(self.trades)} trades executed")
        logger.info(f"Final balance: ${self.balance:,.2f} "
                   f"({(self.balance / self.initial_balance - 1) * 100:.1f}%)")

        return self.trades

    def get_summary(self) -> Dict:
        """Get backtest summary statistics."""
        if not self.trades:
            return {
                'total_trades': 0,
                'final_balance': self.balance,
                'total_return_pct': 0,
            }

        winners = [t for t in self.trades if t.pnl > 0]
        losers = [t for t in self.trades if t.pnl <= 0]

        gross_profit = sum(t.pnl for t in winners)
        gross_loss = abs(sum(t.pnl for t in losers))

        return {
            'total_trades': len(self.trades),
            'winners': len(winners),
            'losers': len(losers),
            'win_rate': len(winners) / len(self.trades) if self.trades else 0,
            'profit_factor': gross_profit / gross_loss if gross_loss > 0 else float('inf'),
            'total_pnl': self.balance - self.initial_balance,
            'total_return_pct': (self.balance / self.initial_balance - 1) * 100,
            'final_balance': self.balance,
            'avg_winner': gross_profit / len(winners) if winners else 0,
            'avg_loser': -gross_loss / len(losers) if losers else 0,
            'avg_r': np.mean([t.pnl_r for t in self.trades]) if self.trades else 0,
            'total_costs': sum(t.costs for t in self.trades if t.costs),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test with dummy signals
    from data_loader import BacktestDataLoader
    from multi_alpha_backtest import MultiAlphaBacktest

    loader = BacktestDataLoader("../../data/m5")
    data = loader.load_all(start_date="2024-01-01", end_date="2024-03-31")

    if data:
        engine = MultiAlphaBacktest(enable_all_strategies=True)
        signals = engine.generate_signals(data)

        if signals:
            simulator = ExecutionSimulator(initial_balance=10000, risk_per_trade=0.005)
            trades = simulator.run_backtest(signals, data)

            summary = simulator.get_summary()
            print("\n=== Backtest Summary ===")
            for key, value in summary.items():
                if isinstance(value, float):
                    print(f"{key}: {value:.2f}")
                else:
                    print(f"{key}: {value}")
    else:
        print("No data loaded")
