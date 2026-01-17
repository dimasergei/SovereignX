"""
Strategy Engine - Main orchestrator for multi-strategy trading.

Routes symbols to appropriate strategies, manages position limits,
checks spreads, and enforces drawdown limits.

All orders are LIMIT orders only.
"""

import logging
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

import pandas as pd

from config.symbols import SYMBOL_METADATA, price_to_pips
from config.strategy_params import (
    RISK_CONFIG,
    POSITION_LIMITS,
    DRAWDOWN_LIMITS,
    SPREAD_CONFIG,
)
from signals.regime_detector import RegimeDetector
from signals.strategies import (
    LimitOrderSignal,
    ForexStrategy,
    CryptoStrategy,
    StockStrategy,
    IndexStrategy,
    CommodityStrategy,
)

logger = logging.getLogger(__name__)


class StrategyEngine:
    """
    Main strategy orchestrator.

    Responsibilities:
    - Route symbols to appropriate strategy based on asset class
    - Check spread before generating signals
    - Enforce position limits (per symbol, per class, total)
    - Track and enforce daily/total drawdown limits
    - Calculate lot sizes based on risk parameters
    """

    def __init__(self, account_balance: float = 100000.0):
        """
        Initialize strategy engine.

        Args:
            account_balance: Starting account balance for risk calculations
        """
        self.account_balance = account_balance
        self.starting_balance = account_balance
        self.daily_starting_balance = account_balance
        self.current_date = date.today()

        # Initialize strategies
        self.strategies = {
            'forex_major': ForexStrategy(),
            'forex_cross': ForexStrategy(),
            'crypto': CryptoStrategy(),
            'stock': StockStrategy(),
            'index': IndexStrategy(),
            'commodity': CommodityStrategy(),
            'metal': CommodityStrategy(),
        }

        # Position tracking
        self.open_positions: Dict[str, Dict] = {}  # symbol -> position info
        self.pending_orders: Dict[str, Dict] = {}  # symbol -> pending order info
        self.positions_by_class: Dict[str, int] = defaultdict(int)

        # Spread tracking
        self.spread_history: Dict[str, List[float]] = defaultdict(list)

        # Logging state - only log when regime changes
        self._last_logged_state: Dict[str, str] = {}
        self.max_spread_samples = 100

        # Regime detector
        self.regime_detector = RegimeDetector()

        # Drawdown tracking
        self.daily_pnl = 0.0
        self.total_pnl = 0.0
        self._dd_warning_logged = False  # Only log DD warning once

        logger.info(f"StrategyEngine initialized with ${account_balance:.2f} balance")

    def update_balance(self, new_balance: float):
        """Update account balance (only logs on significant change)."""
        pnl = new_balance - self.account_balance

        # Only update and log if balance actually changed
        if abs(pnl) > 0.01:
            self.account_balance = new_balance
            self.daily_pnl += pnl
            self.total_pnl = new_balance - self.starting_balance
            logger.info(f"Balance updated: ${new_balance:.2f} (PnL: ${pnl:+.2f}, Daily: ${self.daily_pnl:+.2f})")
        else:
            # Silently update balance without logging
            self.account_balance = new_balance

    def _check_daily_reset(self):
        """Reset daily tracking at start of new day."""
        today = date.today()
        if today != self.current_date:
            logger.info(f"New trading day: {today}. Resetting daily tracking.")
            self.current_date = today
            self.daily_starting_balance = self.account_balance
            self.daily_pnl = 0.0

    def _check_drawdown_limits(self) -> Tuple[bool, str]:
        """
        Check if drawdown limits are breached.

        Returns:
            Tuple of (can_trade, reason)
        """
        # Daily drawdown check
        daily_dd_pct = abs(min(0, self.daily_pnl)) / self.daily_starting_balance * 100
        max_daily = DRAWDOWN_LIMITS.get('daily_max_pct', 3.0)

        if daily_dd_pct >= max_daily:
            return False, f"Daily drawdown limit reached: {daily_dd_pct:.2f}% >= {max_daily}%"

        # Total drawdown check
        total_dd_pct = abs(min(0, self.total_pnl)) / self.starting_balance * 100
        max_total = DRAWDOWN_LIMITS.get('total_max_pct', 6.0)

        if total_dd_pct >= max_total:
            return False, f"Total drawdown limit reached: {total_dd_pct:.2f}% >= {max_total}%"

        # Reset warning flag when DD drops back below limit
        self._dd_warning_logged = False
        return True, ""

    def _check_position_limits(self, symbol: str, asset_class: str) -> Tuple[bool, str]:
        """
        Check if position limits allow new trade.

        Args:
            symbol: Trading symbol
            asset_class: Asset class of symbol

        Returns:
            Tuple of (can_trade, reason)
        """
        # Check if already have position in this symbol
        if symbol in self.open_positions:
            return False, f"Already have position in {symbol}"

        # Check per-class limit
        max_per_class = POSITION_LIMITS.get('max_per_class', 3)
        if self.positions_by_class[asset_class] >= max_per_class:
            return False, f"Max positions for {asset_class}: {max_per_class}"

        # Check total positions
        max_total = POSITION_LIMITS.get('max_total', 8)
        if len(self.open_positions) >= max_total:
            return False, f"Max total positions reached: {max_total}"

        return True, ""

    def _check_spread(self, symbol: str, current_spread: float) -> Tuple[bool, str]:
        """
        Check if current spread is acceptable.

        Args:
            symbol: Trading symbol
            current_spread: Current spread in price terms

        Returns:
            Tuple of (acceptable, reason)
        """
        # Add to history
        self.spread_history[symbol].append(current_spread)
        if len(self.spread_history[symbol]) > self.max_spread_samples:
            self.spread_history[symbol].pop(0)

        # Get expected average spread from metadata
        metadata = SYMBOL_METADATA.get(symbol, {})
        avg_spread = metadata.get('avg_spread', current_spread)

        # Check against multiplier
        max_multiplier = SPREAD_CONFIG.get('max_spread_multiplier', 2.0)
        if current_spread > avg_spread * max_multiplier:
            return False, f"Spread too wide: {current_spread:.5f} > {avg_spread * max_multiplier:.5f}"

        return True, ""

    def _get_asset_class(self, symbol: str) -> str:
        """Get asset class for symbol from metadata."""
        metadata = SYMBOL_METADATA.get(symbol, {})
        return metadata.get('class', 'forex_major')

    def _calculate_lot_size(
        self,
        signal: LimitOrderSignal,
        asset_class: str
    ) -> float:
        """
        Calculate lot size based on risk parameters.

        Args:
            signal: Generated signal
            asset_class: Asset class of symbol

        Returns:
            Calculated lot size
        """
        # Get risk percentage for this asset class
        risk_pct = RISK_CONFIG.get(asset_class, 0.5)

        # Get symbol metadata
        metadata = SYMBOL_METADATA.get(signal.symbol, {})
        pip_value = metadata.get('pip_value', 10.0)
        min_lot = metadata.get('min_lot', 0.01)
        max_lot = metadata.get('max_lot', 100.0)

        # Calculate risk amount
        risk_amount = self.account_balance * (risk_pct / 100)
        sl_distance = abs(signal.entry_price - signal.stop_loss)

        if sl_distance == 0:
            return min_lot

        # Calculate lot size
        # For forex: lot_size = risk_amount / (sl_pips * pip_value)
        # Use price_to_pips for proper conversion across asset classes
        sl_pips = price_to_pips(signal.symbol, sl_distance)

        if asset_class in ['forex_major', 'forex_cross']:
            lot_size = risk_amount / (sl_pips * pip_value / 10)
        elif asset_class == 'crypto':
            # For crypto, lot_size = units where units * sl_distance = risk_amount
            lot_size = risk_amount / sl_distance

            # SAFETY: Cap position value at 5% of account (avoid massive exposure)
            # 1 lot = 1 unit of crypto at current price
            current_price = signal.entry_price
            max_position_value = self.account_balance * 0.05  # 5% max per position
            max_lots_by_value = max_position_value / current_price if current_price > 0 else lot_size

            if lot_size > max_lots_by_value:
                logger.info(
                    f"[{signal.symbol}] Crypto lot size capped: {lot_size:.2f} -> {max_lots_by_value:.2f} "
                    f"(max 5% position value = ${max_position_value:.0f})"
                )
                lot_size = max_lots_by_value
        else:
            # Stocks, indices, commodities
            lot_size = risk_amount / (sl_distance * pip_value)

        # Clamp to valid range
        lot_size = max(min_lot, min(max_lot, lot_size))

        return round(lot_size, 2)

    def register_pending_order(self, symbol: str, order_info: Dict):
        """
        Register a pending order for a symbol.

        Args:
            symbol: Trading symbol
            order_info: Order details (direction, price, sl, tp, etc.)
        """
        self.pending_orders[symbol] = order_info
        logger.debug(f"Pending order registered: {symbol}. Total pending: {len(self.pending_orders)}")

    def clear_pending_order(self, symbol: str):
        """
        Clear a pending order (filled, cancelled, or expired).

        Args:
            symbol: Trading symbol
        """
        if symbol in self.pending_orders:
            del self.pending_orders[symbol]
            logger.debug(f"Pending order cleared: {symbol}. Total pending: {len(self.pending_orders)}")

    def register_position(self, symbol: str, position_info: Dict):
        """
        Register a new open position.

        Args:
            symbol: Trading symbol
            position_info: Position details (direction, entry, sl, tp, lot_size, etc.)
        """
        # Clear any pending order for this symbol (it got filled)
        self.clear_pending_order(symbol)

        asset_class = self._get_asset_class(symbol)
        self.open_positions[symbol] = position_info
        self.positions_by_class[asset_class] += 1

        logger.info(f"Position registered: {symbol} ({asset_class}). "
                    f"Total positions: {len(self.open_positions)}")

    def close_position(self, symbol: str, pnl: float):
        """
        Close a position and update tracking.

        Args:
            symbol: Trading symbol
            pnl: Realized PnL
        """
        if symbol in self.open_positions:
            asset_class = self._get_asset_class(symbol)
            del self.open_positions[symbol]
            self.positions_by_class[asset_class] -= 1

            # Update balance
            self.update_balance(self.account_balance + pnl)

            logger.info(f"Position closed: {symbol}. PnL: ${pnl:.2f}")

    def process_symbol(
        self,
        symbol: str,
        df: pd.DataFrame,
        current_spread: float,
        current_time: Optional[datetime] = None
    ) -> Optional[LimitOrderSignal]:
        """
        Process a symbol and generate signal if conditions met.

        Args:
            symbol: Trading symbol
            df: OHLCV DataFrame (typically M5 timeframe)
            current_spread: Current spread in price terms
            current_time: Current datetime (defaults to now)

        Returns:
            LimitOrderSignal if valid setup found, None otherwise
        """
        logger.debug(f"[{symbol}] Starting scan...")

        try:
            if current_time is None:
                current_time = datetime.now()

            # Daily reset check
            self._check_daily_reset()

            # Get asset class
            asset_class = self._get_asset_class(symbol)

            # Get appropriate strategy
            strategy = self.strategies.get(asset_class)
            if strategy is None:
                logger.warning(f"No strategy for asset class: {asset_class}")
                return None

            # Check trading hours
            if not strategy.should_trade_now(symbol, current_time):
                logger.debug(f"[{symbol}] Outside trading hours")
                return None

            # Check drawdown limits
            can_trade, reason = self._check_drawdown_limits()
            if not can_trade:
                if not self._dd_warning_logged:
                    logger.warning(f"Drawdown limit prevents trading: {reason}")
                    self._dd_warning_logged = True
                return None

            # Check position limits
            can_trade, reason = self._check_position_limits(symbol, asset_class)
            if not can_trade:
                logger.debug(f"[{symbol}] Position limit: {reason}")
                return None

            # Check for existing pending order on this symbol
            if symbol in self.pending_orders:
                logger.debug(f"[{symbol}] Already has pending order - skipping")
                return None

            # Check spread (AGGRESSIVE: 3x tolerance)
            spread_ok, reason = self._check_spread(symbol, current_spread)
            if not spread_ok:
                logger.debug(f"[{symbol}] Spread wide: {reason}")
                return None

            # Detect regime
            regime = self.regime_detector.detect(df)

            # Log only when regime changes (reduce spam)
            state_key = f"{regime.get('regime')}_{int(regime.get('adx', 0))}"
            if symbol not in self._last_logged_state or self._last_logged_state[symbol] != state_key:
                logger.info(f"[{symbol}] {asset_class} | ADX={regime.get('adx', 0):.1f} | Regime={regime.get('regime')}")
                self._last_logged_state[symbol] = state_key

            # Generate signal
            signal = strategy.generate_signal(symbol, df, regime)

            if signal is None:
                return None

            # Calculate lot size
            signal.lot_size = self._calculate_lot_size(signal, asset_class)

            logger.info(f"Signal generated: {signal.symbol} {signal.direction} "
                        f"@ {signal.entry_price:.5f}, lot={signal.lot_size:.2f}")

            return signal

        except Exception as e:
            logger.error(f"[{symbol}] Scan failed: {e}", exc_info=True)
            return None

    def process_symbols(
        self,
        symbols_data: Dict[str, Tuple[pd.DataFrame, float]],
        current_time: Optional[datetime] = None
    ) -> List[LimitOrderSignal]:
        """
        Process multiple symbols and return all valid signals.

        Args:
            symbols_data: Dict of symbol -> (DataFrame, current_spread)
            current_time: Current datetime

        Returns:
            List of valid signals
        """
        symbols_list = list(symbols_data.keys())
        logger.info(f"Scanning {len(symbols_list)} symbols: {symbols_list}")

        signals = []

        for symbol, (df, spread) in symbols_data.items():
            try:
                signal = self.process_symbol(symbol, df, spread, current_time)
                if signal:
                    signals.append(signal)
            except Exception as e:
                logger.error(f"Error processing {symbol}: {e}", exc_info=True)

        # Sort by confidence (highest first)
        signals.sort(key=lambda s: s.confidence, reverse=True)

        return signals

    def get_status(self) -> Dict[str, Any]:
        """Get current engine status for monitoring."""
        daily_dd_pct = abs(min(0, self.daily_pnl)) / self.daily_starting_balance * 100
        total_dd_pct = abs(min(0, self.total_pnl)) / self.starting_balance * 100

        return {
            'account_balance': self.account_balance,
            'starting_balance': self.starting_balance,
            'daily_pnl': self.daily_pnl,
            'total_pnl': self.total_pnl,
            'daily_drawdown_pct': daily_dd_pct,
            'total_drawdown_pct': total_dd_pct,
            'open_positions': len(self.open_positions),
            'positions_by_class': dict(self.positions_by_class),
            'max_daily_dd': DRAWDOWN_LIMITS.get('daily_max_pct', 3.0),
            'max_total_dd': DRAWDOWN_LIMITS.get('total_max_pct', 6.0),
        }
