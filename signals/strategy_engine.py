"""
Strategy Engine - Main orchestrator for multi-strategy trading.

Routes symbols to appropriate strategies, manages position limits,
and checks spreads.

NOTE: Drawdown limits are enforced by risk_engine.py, not here.
All orders are LIMIT orders only.
"""

import logging
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

import pandas as pd

from config.symbols import SYMBOL_METADATA, price_to_pips
from config.strategy_params import (
    RISK_CONFIG,
    POSITION_LIMITS,
    SPREAD_CONFIG,
)
from config.asset_class_params import get_position_size_multiplier, get_atr_multiplier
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
    - Calculate lot sizes based on risk parameters

    NOTE: Drawdown limits are enforced by risk_engine.py, not here.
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

        # PnL tracking (informational only - DD enforcement is in risk_engine.py)
        self.daily_pnl = 0.0
        self.total_pnl = 0.0

        # Rejection cooldown - prevent spamming invalid signals
        self._rejection_cooldown: Dict[str, datetime] = {}
        self._rejection_cooldown_minutes = 5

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
            # Clear rejection cooldowns on new day
            self._rejection_cooldown.clear()

    def _is_in_rejection_cooldown(self, symbol: str) -> bool:
        """Check if symbol is in rejection cooldown."""
        if symbol not in self._rejection_cooldown:
            return False
        cooldown_until = self._rejection_cooldown[symbol]
        if datetime.now() < cooldown_until:
            return True
        # Cooldown expired, remove it
        del self._rejection_cooldown[symbol]
        return False

    def _mark_rejection_cooldown(self, symbol: str, reason: str):
        """Mark symbol as in rejection cooldown."""
        cooldown_until = datetime.now() + timedelta(minutes=self._rejection_cooldown_minutes)
        self._rejection_cooldown[symbol] = cooldown_until
        logger.debug(f"[{symbol}] Rejection cooldown until {cooldown_until.strftime('%H:%M:%S')}: {reason}")

    def clear_rejection_cooldown(self, symbol: str):
        """Clear rejection cooldown for a symbol (e.g., after successful fill)."""
        if symbol in self._rejection_cooldown:
            del self._rejection_cooldown[symbol]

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

        # CORRELATION FILTER - Block simultaneous positions in highly correlated pairs
        # Research: AUD/NZD correlate +0.85-0.95, EUR/GBP correlate +0.85-0.95
        # Simultaneous positions amplify drawdown risk
        correlated = self._check_correlation_block(symbol)
        if correlated:
            return False, f"Correlated pair already open: {correlated}"

        # Check per-class limit
        max_per_class = POSITION_LIMITS.get('max_per_class', 3)
        if self.positions_by_class[asset_class] >= max_per_class:
            return False, f"Max positions for {asset_class}: {max_per_class}"

        # Check total positions
        max_total = POSITION_LIMITS.get('max_total', 8)
        if len(self.open_positions) >= max_total:
            return False, f"Max total positions reached: {max_total}"

        return True, ""

    def _check_correlation_block(self, symbol: str) -> Optional[str]:
        """
        Check if a highly correlated pair is already open.

        Research shows these pairs correlate +0.85-0.95 and amplify drawdown risk:
        - AUD/USD + NZD/USD
        - EUR/USD + GBP/USD

        Args:
            symbol: Symbol to check

        Returns:
            Name of correlated open position, or None if OK to trade
        """
        symbol_upper = symbol.upper().replace('.X', '')

        # Define correlation groups - only one position allowed per group
        correlation_groups = [
            ['AUDUSD', 'NZDUSD'],           # Commodity currencies
            ['EURUSD', 'GBPUSD'],           # European majors
            ['EURJPY', 'GBPJPY', 'CADJPY'], # JPY crosses (high correlation)
            ['AUDCAD', 'NZDCAD'],           # CAD crosses
            ['AUDCHF', 'NZDCHF'],           # CHF crosses
        ]

        # Find which group this symbol belongs to
        for group in correlation_groups:
            if symbol_upper in group:
                # Check if any other symbol in this group has open position
                for open_sym in self.open_positions.keys():
                    open_upper = open_sym.upper().replace('.X', '')
                    if open_upper in group and open_upper != symbol_upper:
                        return open_sym

        return None

    def _is_rollover_period(self, current_time: datetime) -> bool:
        """
        Check if current time is in the rollover period.

        Research: "Avoid 21:00-00:00 UTC rollover/thin markets"
        During this period:
        - Liquidity is thin
        - Spreads widen significantly
        - Price gaps are common

        Args:
            current_time: Current datetime

        Returns:
            True if in rollover period (21:00-00:00 UTC)
        """
        import pytz

        # Convert to UTC if not already
        if current_time.tzinfo is None:
            # Assume local time, convert to UTC
            utc_time = current_time
        else:
            utc_time = current_time.astimezone(pytz.UTC)

        hour = utc_time.hour

        # Rollover period: 21:00-00:00 UTC (3 hours)
        return 21 <= hour <= 23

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
            Calculated lot size (0 if stop is too tight)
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
            return 0  # Invalid stop

        # Calculate stop in pips
        sl_pips = price_to_pips(signal.symbol, sl_distance)

        # MINIMUM STOP DISTANCE VALIDATION
        # Prevents unrealistic tight stops that get stopped out by spread/noise
        min_stop_pips = self._get_min_stop_pips(signal.symbol, asset_class)
        if sl_pips < min_stop_pips:
            logger.warning(
                f"[{signal.symbol}] Stop too tight: {sl_pips:.1f} pips < {min_stop_pips} min. Rejecting signal."
            )
            return 0  # Reject signal with too-tight stop

        # Calculate lot size
        # Formula: lot_size = risk_amount / (sl_pips * pip_value)
        # For forex: 1 pip = $10 per standard lot (for USD quote pairs)
        if asset_class in ['forex_major', 'forex_cross']:
            lot_size = risk_amount / (sl_pips * pip_value)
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

        # DYNAMIC POSITION SIZE MULTIPLIERS
        # Applies all PAIR_POSITION_MULTIPLIERS from asset_class_params.py:
        # - GBPJPY: 0.5 (50% reduction) - "The Beast"
        # - EURJPY: 0.8 (20% reduction) - Cross pair
        # - XAGUSD: 0.5 (50% reduction) - Silver more volatile than gold
        # - NVDA/PLTR/NFLX/META: 0.75 (25% reduction) - High-vol tech
        # - BA: 0.6 (40% reduction) - Industrial tail risk
        # - KO: 1.5 (50% increase) - Defensive can size up
        # Also applies asset class base multipliers (e.g., NAS100 = 0.75)
        position_multiplier = get_position_size_multiplier(signal.symbol)
        if position_multiplier != 1.0:
            original_lot = lot_size
            lot_size = lot_size * position_multiplier
            reduction_pct = (1.0 - position_multiplier) * 100
            if position_multiplier < 1.0:
                logger.info(
                    f"[{signal.symbol}] Position size reduced {reduction_pct:.0f}%: "
                    f"{original_lot:.2f} -> {lot_size:.2f} lots (multiplier={position_multiplier})"
                )
            else:
                logger.info(
                    f"[{signal.symbol}] Position size increased {-reduction_pct:.0f}%: "
                    f"{original_lot:.2f} -> {lot_size:.2f} lots (multiplier={position_multiplier})"
                )

        # Clamp to valid range
        lot_size = max(min_lot, min(max_lot, lot_size))

        return round(lot_size, 2)

    def _get_min_stop_pips(self, symbol: str, asset_class: str) -> float:
        """
        Get minimum stop distance in pips for a symbol.

        Prevents unrealistic tight stops that get stopped out by spread/noise.
        Research shows stops < 10 pips in forex have negative expectancy.

        Args:
            symbol: Trading symbol
            asset_class: Asset class

        Returns:
            Minimum stop distance in pips
        """
        symbol_upper = symbol.upper()

        # GBPJPY SPECIAL - Research: minimum 2.5x ATR, typically 25+ pips
        # "GBPJPY: reduce position 30-50%, widen stops to 2.5-3.0x ATR"
        if 'GBPJPY' in symbol_upper:
            return 25.0  # Enforces 25 pip minimum (typical 2.5x ATR for GBPJPY)

        # VOLATILE FOREX PAIRS - need wider stops (15+ pips)
        volatile_pairs = ['EURJPY', 'GBPNZD', 'GBPAUD', 'CADJPY', 'NZDJPY']
        if any(pair in symbol_upper for pair in volatile_pairs):
            return 15.0

        # STANDARD FOREX - minimum 10 pips
        if asset_class in ['forex_major', 'forex_cross']:
            return 10.0

        # METALS - wider stops due to volatility
        if 'XAU' in symbol_upper:  # Gold
            return 50.0  # ~$5 on gold
        if 'XAG' in symbol_upper:  # Silver
            return 20.0

        # INDICES - points not pips, need validation
        if asset_class in ['index', 'indices']:
            if 'NAS' in symbol_upper or 'US100' in symbol_upper:
                return 20.0  # 20 points minimum
            if 'SPX' in symbol_upper or 'US500' in symbol_upper:
                return 5.0   # 5 points minimum
            if 'US30' in symbol_upper or 'DJ30' in symbol_upper:
                return 30.0  # 30 points minimum
            return 10.0  # Default for other indices

        # CRYPTO - percentage-based but translate to reasonable pip equivalent
        if asset_class == 'crypto':
            return 0  # Crypto uses dollar-based stops, not pips

        # STOCKS - minimum $0.50 move (50 cents)
        if asset_class in ['stock', 'stocks_high_vol_tech', 'stocks_stable_tech', 'stocks_industrial', 'stocks_defensive']:
            return 50.0  # 50 "pips" = $0.50

        # Default
        return 10.0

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
        current_time: Optional[datetime] = None,
        current_bid: Optional[float] = None,
        current_ask: Optional[float] = None
    ) -> Optional[LimitOrderSignal]:
        """
        Process a symbol and generate signal if conditions met.

        Args:
            symbol: Trading symbol
            df: OHLCV DataFrame (typically M5 timeframe)
            current_spread: Current spread in price terms
            current_time: Current datetime (defaults to now)
            current_bid: Current bid price (for limit order validation)
            current_ask: Current ask price (for limit order validation)

        Returns:
            LimitOrderSignal if valid setup found, None otherwise
        """
        logger.debug(f"[{symbol}] Starting scan...")

        try:
            if current_time is None:
                current_time = datetime.now()

            # Daily reset check
            self._check_daily_reset()

            # Check rejection cooldown first (avoid spamming invalid signals)
            if self._is_in_rejection_cooldown(symbol):
                logger.debug(f"[{symbol}] In rejection cooldown")
                return None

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

            # ROLLOVER PAUSE - Avoid 21:00-00:00 UTC (thin liquidity, wide spreads)
            # Research: "Avoid 21:00-00:00 UTC rollover/thin markets"
            if self._is_rollover_period(current_time):
                logger.debug(f"[{symbol}] Rollover period (21:00-00:00 UTC) - pausing execution")
                return None

            # NOTE: Drawdown limits are enforced by risk_engine.py, not here
            # This avoids duplicate DD logic with different baseline calculations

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

            # Get current bid/ask from DataFrame if not provided
            if current_bid is None or current_ask is None:
                if 'close' in df.columns and len(df) > 0:
                    last_close = df['close'].iloc[-1]
                    # Estimate bid/ask from close and spread
                    half_spread = current_spread / 2
                    current_bid = current_bid or (last_close - half_spread)
                    current_ask = current_ask or (last_close + half_spread)

            # Detect regime
            regime = self.regime_detector.detect(df)

            # Log only when regime changes (reduce spam)
            state_key = f"{regime.get('regime')}_{int(regime.get('adx', 0))}"
            if symbol not in self._last_logged_state or self._last_logged_state[symbol] != state_key:
                logger.info(f"[{symbol}] {asset_class} | ADX={regime.get('adx', 0):.1f} | Regime={regime.get('regime')}")
                self._last_logged_state[symbol] = state_key

            # Pass bid/ask to strategy via regime dict for validation
            regime['current_bid'] = current_bid
            regime['current_ask'] = current_ask
            regime['current_spread'] = current_spread

            # Generate signal
            signal = strategy.generate_signal(symbol, df, regime)

            if signal is None:
                return None

            # Validate limit order price against current bid/ask
            # SELL LIMIT must be >= current ask
            # BUY LIMIT must be <= current bid
            if current_bid is not None and current_ask is not None:
                direction_lower = signal.direction.lower()
                entry = signal.entry_price

                if direction_lower in ('sell', 'short'):
                    if entry < current_ask:
                        logger.warning(
                            f"[{symbol}] SELL LIMIT {entry:.5f} below ask {current_ask:.5f} - "
                            f"invalid entry, applying cooldown"
                        )
                        self._mark_rejection_cooldown(symbol, f"SELL entry {entry:.2f} < ask {current_ask:.2f}")
                        return None
                elif direction_lower in ('buy', 'long'):
                    if entry > current_bid:
                        logger.warning(
                            f"[{symbol}] BUY LIMIT {entry:.5f} above bid {current_bid:.5f} - "
                            f"invalid entry, applying cooldown"
                        )
                        self._mark_rejection_cooldown(symbol, f"BUY entry {entry:.2f} > bid {current_bid:.2f}")
                        return None

            # Calculate lot size
            signal.lot_size = self._calculate_lot_size(signal, asset_class)

            # Reject if lot size is 0 (stop too tight or invalid)
            if signal.lot_size <= 0:
                logger.debug(f"[{symbol}] Signal rejected: lot_size=0 (stop too tight)")
                return None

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
        """Get current engine status for monitoring.

        NOTE: DD values here are informational only.
        Authoritative DD enforcement is in risk_engine.py.
        """
        daily_dd_pct = abs(min(0, self.daily_pnl)) / self.daily_starting_balance * 100 if self.daily_starting_balance > 0 else 0
        total_dd_pct = abs(min(0, self.total_pnl)) / self.starting_balance * 100 if self.starting_balance > 0 else 0

        return {
            'account_balance': self.account_balance,
            'starting_balance': self.starting_balance,
            'daily_pnl': self.daily_pnl,
            'total_pnl': self.total_pnl,
            'daily_drawdown_pct': daily_dd_pct,
            'total_drawdown_pct': total_dd_pct,
            'open_positions': len(self.open_positions),
            'positions_by_class': dict(self.positions_by_class),
        }
