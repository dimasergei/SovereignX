"""
Signal Filters for Sovereign V5.

Provides pre-trade filters to improve signal quality:
1. Disagreement Sizing - reduce position size when models disagree
2. Spread Filter - skip trades when spread is abnormally high
3. Time-of-Day Filter - skip volatile session times
4. Volatility Filter - adjust for market conditions

Usage:
    from signals.signal_filters import SignalFilterPipeline

    filters = SignalFilterPipeline()
    signal = filters.apply(signal, market_data)
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Optional, Dict, Any, List, Tuple
from collections import deque
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FilterResult:
    """Result of applying a filter."""
    passed: bool = True
    position_scalar: float = 1.0  # Multiplier for position size
    reason: str = ""
    filter_name: str = ""


@dataclass
class MarketData:
    """Market data for filter decisions."""
    symbol: str = ""
    current_spread: float = 0.0
    average_spread: float = 0.0
    atr: float = 0.0
    current_price: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    session: str = ""  # "london", "newyork", "asia", "overlap"
    tp_distance: float = 0.0  # Take profit distance for R:R calculation
    sl_distance: float = 0.0  # Stop loss distance for R:R calculation


class DisagreementSizer:
    """
    Reduce position size based on model disagreement.

    Model agreement from MLSignalAdapter ranges from 0 to 1:
    - agreement > 0.8: Full position size
    - agreement 0.5-0.8: Half position size
    - agreement < 0.5: Skip trade

    This aligns with the ensemble approach where higher agreement
    indicates stronger signal conviction.
    """

    def __init__(
        self,
        full_size_threshold: float = 0.70,
        half_size_threshold: float = 0.40,
        min_size_scalar: float = 0.5
    ):
        """
        Initialize disagreement sizer.

        Args:
            full_size_threshold: Agreement level for full position
            half_size_threshold: Agreement level for reduced position
            min_size_scalar: Minimum position scalar (0.5 = half size)
        """
        self.full_size_threshold = full_size_threshold
        self.half_size_threshold = half_size_threshold
        self.min_size_scalar = min_size_scalar

    def apply(self, signal: Any, model_agreement: float) -> FilterResult:
        """
        Apply disagreement sizing to signal.

        Args:
            signal: TradingSignal object
            model_agreement: Agreement score from MLSignalAdapter (0-1)

        Returns:
            FilterResult with position scalar
        """
        result = FilterResult(filter_name="disagreement_sizer")

        if model_agreement >= self.full_size_threshold:
            # High agreement - full size
            result.passed = True
            result.position_scalar = 1.0
            result.reason = f"High agreement ({model_agreement:.2f} >= {self.full_size_threshold})"

        elif model_agreement >= self.half_size_threshold:
            # Medium agreement - reduced size
            result.passed = True
            result.position_scalar = self.min_size_scalar
            result.reason = f"Medium agreement ({model_agreement:.2f}) - half size"

        else:
            # Low agreement - skip trade
            result.passed = False
            result.position_scalar = 0.0
            result.reason = f"Low agreement ({model_agreement:.2f} < {self.half_size_threshold}) - SKIP"

        logger.debug(f"DisagreementSizer: {result.reason}")
        return result


class SpreadFilter:
    """
    Filter trades based on spread conditions.

    Enhanced with spread-aware R:R calculation:
    - Rejects if spread > 30% of TP distance (spread eating profits)
    - Calculates actual R:R after spread cost
    - Rejects if actual R:R < 0.7 (still profitable at 55%+ WR)

    Also tracks rolling average and rejects:
    - Current spread > 2x average spread
    - Spread exceeds absolute maximum
    """

    def __init__(
        self,
        spread_multiplier_threshold: float = 2.0,
        max_absolute_spread: Optional[float] = None,
        window_size: int = 100,
        max_spread_pct_of_tp: float = 0.50,  # TODO: Revert to 0.30 after testing - temporarily raised for dead zone testing
        min_actual_rr: float = 0.7           # Reject if R:R after spread < 0.7
    ):
        """
        Initialize spread filter.

        Args:
            spread_multiplier_threshold: Skip if spread > this * avg_spread
            max_absolute_spread: Maximum absolute spread (in price units)
            window_size: Number of ticks for moving average
            max_spread_pct_of_tp: Max spread as % of TP distance (0.50 = 50% for testing)
            min_actual_rr: Minimum R:R after subtracting spread from TP
        """
        self.spread_multiplier_threshold = spread_multiplier_threshold
        self.max_absolute_spread = max_absolute_spread
        self.window_size = window_size
        self.max_spread_pct_of_tp = max_spread_pct_of_tp
        self.min_actual_rr = min_actual_rr

        # Track spreads per symbol
        self._spread_history: Dict[str, deque] = {}

    def update_spread(self, symbol: str, spread: float):
        """
        Update spread history for a symbol.

        Args:
            symbol: Trading symbol
            spread: Current spread value
        """
        if symbol not in self._spread_history:
            self._spread_history[symbol] = deque(maxlen=self.window_size)
        self._spread_history[symbol].append(spread)

    def get_average_spread(self, symbol: str) -> float:
        """Get average spread for symbol."""
        if symbol not in self._spread_history or not self._spread_history[symbol]:
            return 0.0
        return np.mean(self._spread_history[symbol])

    def apply(
        self,
        signal: Any,
        current_spread: float,
        symbol: str,
        tp_distance: float = 0.0,
        sl_distance: float = 0.0
    ) -> FilterResult:
        """
        Apply spread filter to signal with R:R awareness.

        Args:
            signal: TradingSignal object
            current_spread: Current market spread
            symbol: Trading symbol
            tp_distance: Take profit distance from entry (optional for R:R check)
            sl_distance: Stop loss distance from entry (optional for R:R check)

        Returns:
            FilterResult
        """
        result = FilterResult(filter_name="spread_filter")

        # TODO: Re-enable spread filter after overnight Asian session validation
        # TEMPORARILY DISABLED: All spread checks bypassed for overnight testing
        # Re-enable once morning review confirms trade execution pipeline works
        # Recommended: Set max_spread_pct_of_tp back to 0.30 (30%)
        result.passed = True
        result.position_scalar = 1.0
        result.reason = "Spread filter DISABLED for overnight testing"
        return result

        # Update spread history
        self.update_spread(symbol, current_spread)

        # Get average spread
        avg_spread = self.get_average_spread(symbol)

        # ================================================================
        # CHECK 1: Spread-aware R:R calculation (CRITICAL for scalping)
        # ================================================================
        if tp_distance > 0 and sl_distance > 0:
            spread_pct_of_tp = current_spread / tp_distance

            # Reject if spread > 30% of TP distance
            if spread_pct_of_tp > self.max_spread_pct_of_tp:
                result.passed = False
                result.position_scalar = 0.0
                result.reason = (
                    f"Spread {current_spread:.5f} = {spread_pct_of_tp*100:.1f}% of TP "
                    f"(max {self.max_spread_pct_of_tp*100:.0f}%)"
                )
                logger.info(f"SpreadFilter REJECT: {result.reason}")
                return result

            # Calculate actual R:R after spread cost
            actual_tp = tp_distance - current_spread
            actual_rr = actual_tp / sl_distance if sl_distance > 0 else 0

            if actual_rr < self.min_actual_rr:
                result.passed = False
                result.position_scalar = 0.0
                result.reason = (
                    f"Actual R:R {actual_rr:.2f} < {self.min_actual_rr} "
                    f"(spread {current_spread:.5f} eats TP)"
                )
                logger.info(f"SpreadFilter REJECT: {result.reason}")
                return result

        # ================================================================
        # CHECK 2: Absolute maximum spread
        # ================================================================
        if self.max_absolute_spread and current_spread > self.max_absolute_spread:
            result.passed = False
            result.position_scalar = 0.0
            result.reason = f"Spread {current_spread:.5f} exceeds max {self.max_absolute_spread:.5f}"
            logger.info(f"SpreadFilter REJECT: {result.reason}")
            return result

        # ================================================================
        # CHECK 3: Relative to average (widened spreads = liquidity issues)
        # ================================================================
        if avg_spread > 0:
            spread_ratio = current_spread / avg_spread

            if spread_ratio > self.spread_multiplier_threshold:
                result.passed = False
                result.position_scalar = 0.0
                result.reason = f"Spread {current_spread:.5f} is {spread_ratio:.1f}x avg ({avg_spread:.5f})"
                logger.info(f"SpreadFilter REJECT: {result.reason}")
            else:
                result.passed = True
                result.position_scalar = 1.0
                if tp_distance > 0:
                    actual_tp = tp_distance - current_spread
                    actual_rr = actual_tp / sl_distance if sl_distance > 0 else 0
                    result.reason = f"Spread OK: {spread_ratio:.1f}x avg, actual R:R={actual_rr:.2f}"
                else:
                    result.reason = f"Spread OK ({spread_ratio:.1f}x avg)"
        else:
            # No average yet, let it pass
            result.passed = True
            result.position_scalar = 1.0
            result.reason = "Spread check skipped (no avg yet)"

        logger.debug(f"SpreadFilter: {result.reason}")
        return result


class TimeOfDayFilter:
    """
    Filter trades based on time of day.

    Skips:
    - First/last 30 minutes of session
    - 30 minutes around major news (if news calendar provided)

    Supports multiple sessions (London, New York, Asia).
    """

    # Session times (UTC)
    SESSIONS = {
        'asia': {'open': time(0, 0), 'close': time(8, 0)},
        'london': {'open': time(7, 0), 'close': time(16, 0)},
        'newyork': {'open': time(12, 0), 'close': time(21, 0)},
    }

    def __init__(
        self,
        skip_session_minutes: int = 30,
        skip_news_minutes: int = 30,
        news_calendar: Optional[List[datetime]] = None
    ):
        """
        Initialize time filter.

        Args:
            skip_session_minutes: Minutes to skip at session open/close
            skip_news_minutes: Minutes to skip around news events
            news_calendar: List of news event times (UTC)
        """
        self.skip_session_minutes = skip_session_minutes
        self.skip_news_minutes = skip_news_minutes
        self.news_calendar = news_calendar or []

    def _get_current_session(self, current_time: time) -> Optional[str]:
        """Determine current trading session."""
        for session_name, times in self.SESSIONS.items():
            if times['open'] <= current_time < times['close']:
                return session_name
        return None

    def _is_session_edge(self, current_dt: datetime) -> Tuple[bool, str]:
        """Check if we're at session open/close."""
        current_time = current_dt.time()
        skip_delta = timedelta(minutes=self.skip_session_minutes)

        for session_name, times in self.SESSIONS.items():
            # Check session open
            session_open = datetime.combine(current_dt.date(), times['open'])
            if session_open <= current_dt < session_open + skip_delta:
                return True, f"{session_name} session open"

            # Check session close
            session_close = datetime.combine(current_dt.date(), times['close'])
            if session_close - skip_delta <= current_dt < session_close:
                return True, f"{session_name} session close"

        return False, ""

    def _is_near_news(self, current_dt: datetime) -> Tuple[bool, str]:
        """Check if we're near a news event."""
        if not self.news_calendar:
            return False, ""

        skip_delta = timedelta(minutes=self.skip_news_minutes)

        for news_time in self.news_calendar:
            if abs(current_dt - news_time) < skip_delta:
                return True, f"Near news event at {news_time}"

        return False, ""

    def add_news_event(self, event_time: datetime):
        """Add a news event to the calendar."""
        self.news_calendar.append(event_time)
        # Keep sorted and deduplicated
        self.news_calendar = sorted(set(self.news_calendar))

    def apply(self, signal: Any, current_time: Optional[datetime] = None) -> FilterResult:
        """
        Apply time filter to signal.

        Args:
            signal: TradingSignal object
            current_time: Current UTC time (default: now)

        Returns:
            FilterResult
        """
        result = FilterResult(filter_name="time_filter")

        if current_time is None:
            current_time = datetime.utcnow()

        # Check session edges
        is_edge, edge_reason = self._is_session_edge(current_time)
        if is_edge:
            result.passed = False
            result.position_scalar = 0.0
            result.reason = f"Skip: {edge_reason} (first/last {self.skip_session_minutes} min)"
            logger.debug(f"TimeFilter: {result.reason}")
            return result

        # Check news proximity
        is_news, news_reason = self._is_near_news(current_time)
        if is_news:
            result.passed = False
            result.position_scalar = 0.0
            result.reason = f"Skip: {news_reason}"
            logger.debug(f"TimeFilter: {result.reason}")
            return result

        result.passed = True
        result.position_scalar = 1.0
        result.reason = "Time check OK"
        return result


class VolatilityScaledStops:
    """
    Calculate volatility-scaled stop loss and take profit.

    Uses ATR for dynamic stops:
    - Stop Loss = Entry - (ATR * sl_multiplier)
    - Take Profit = Entry + (ATR * tp_multiplier)

    Also adjusts position size based on volatility regime.
    """

    def __init__(
        self,
        sl_atr_multiplier: float = 2.0,
        tp_atr_multiplier: float = 3.0,
        atr_period: int = 14,
        high_vol_threshold: float = 1.5,  # Reduce size if vol > 1.5x normal
        low_vol_threshold: float = 0.5    # Increase size if vol < 0.5x normal
    ):
        """
        Initialize volatility stops.

        Args:
            sl_atr_multiplier: ATR multiplier for stop loss
            tp_atr_multiplier: ATR multiplier for take profit
            atr_period: Period for ATR calculation
            high_vol_threshold: Ratio above which to reduce size
            low_vol_threshold: Ratio below which to increase size
        """
        self.sl_atr_multiplier = sl_atr_multiplier
        self.tp_atr_multiplier = tp_atr_multiplier
        self.atr_period = atr_period
        self.high_vol_threshold = high_vol_threshold
        self.low_vol_threshold = low_vol_threshold

        # Track ATR history per symbol
        self._atr_history: Dict[str, deque] = {}

    def calculate_atr(
        self,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray
    ) -> float:
        """Calculate ATR from OHLC data."""
        if len(close) < self.atr_period + 1:
            return high[-1] - low[-1] if len(high) > 0 else 0.0

        tr_list = []
        for i in range(-self.atr_period, 0):
            h_l = high[i] - low[i]
            h_pc = abs(high[i] - close[i-1]) if i > -self.atr_period else h_l
            l_pc = abs(low[i] - close[i-1]) if i > -self.atr_period else h_l
            tr_list.append(max(h_l, h_pc, l_pc))

        return np.mean(tr_list)

    def update_atr_history(self, symbol: str, atr: float):
        """Update ATR history for volatility regime detection."""
        if symbol not in self._atr_history:
            self._atr_history[symbol] = deque(maxlen=100)
        self._atr_history[symbol].append(atr)

    def get_volatility_regime(self, symbol: str, current_atr: float) -> float:
        """
        Get volatility regime scalar.

        Returns position size scalar based on current vs average ATR.
        """
        if symbol not in self._atr_history or len(self._atr_history[symbol]) < 20:
            return 1.0

        avg_atr = np.mean(self._atr_history[symbol])
        if avg_atr == 0:
            return 1.0

        vol_ratio = current_atr / avg_atr

        if vol_ratio > self.high_vol_threshold:
            # High volatility - reduce size
            return 0.5
        elif vol_ratio < self.low_vol_threshold:
            # Low volatility - can increase size slightly
            return 1.2
        else:
            return 1.0

    def calculate_stops(
        self,
        entry_price: float,
        atr: float,
        is_long: bool
    ) -> Tuple[float, float]:
        """
        Calculate stop loss and take profit levels.

        Args:
            entry_price: Entry price
            atr: Current ATR value
            is_long: True for long position

        Returns:
            Tuple of (stop_loss, take_profit)
        """
        sl_distance = atr * self.sl_atr_multiplier
        tp_distance = atr * self.tp_atr_multiplier

        if is_long:
            stop_loss = entry_price - sl_distance
            take_profit = entry_price + tp_distance
        else:
            stop_loss = entry_price + sl_distance
            take_profit = entry_price - tp_distance

        return stop_loss, take_profit

    def apply(
        self,
        signal: Any,
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        entry_price: float,
        is_long: bool,
        symbol: str
    ) -> Tuple[float, float, float]:
        """
        Apply volatility-scaled stops to signal.

        Args:
            signal: TradingSignal object
            high, low, close: OHLC arrays
            entry_price: Intended entry price
            is_long: True for long position
            symbol: Trading symbol

        Returns:
            Tuple of (stop_loss, take_profit, position_scalar)
        """
        atr = self.calculate_atr(high, low, close)
        self.update_atr_history(symbol, atr)

        stop_loss, take_profit = self.calculate_stops(entry_price, atr, is_long)
        position_scalar = self.get_volatility_regime(symbol, atr)

        logger.debug(
            f"VolatilityStops: ATR={atr:.5f}, SL={stop_loss:.5f}, "
            f"TP={take_profit:.5f}, scalar={position_scalar:.2f}"
        )

        return stop_loss, take_profit, position_scalar


class KellyCriterionSizer:
    """
    Position sizing using Kelly Criterion.

    f = (win_rate * avg_win - (1-win_rate) * avg_loss) / avg_win

    Capped at 25% of Kelly for safety (quarter Kelly).
    Tracks performance from recent N trades.
    """

    def __init__(
        self,
        kelly_fraction: float = 0.25,  # Use 25% of Kelly
        min_trades_for_kelly: int = 20,
        max_risk_pct: float = 2.0,  # Maximum risk per trade
        trade_window: int = 50  # Track last N trades
    ):
        """
        Initialize Kelly sizer.

        Args:
            kelly_fraction: Fraction of Kelly to use (0.25 = quarter Kelly)
            min_trades_for_kelly: Minimum trades before using Kelly
            max_risk_pct: Maximum risk percentage
            trade_window: Number of recent trades to consider
        """
        self.kelly_fraction = kelly_fraction
        self.min_trades = min_trades_for_kelly
        self.max_risk_pct = max_risk_pct
        self.trade_window = trade_window

        # Track trade results
        self._trade_results: deque = deque(maxlen=trade_window)

    def record_trade(self, pnl: float, is_winner: bool):
        """
        Record a trade result.

        Args:
            pnl: Absolute P&L (positive for win, negative for loss)
            is_winner: Whether trade was profitable
        """
        self._trade_results.append({
            'pnl': abs(pnl),
            'is_winner': is_winner
        })

    def calculate_kelly(self) -> float:
        """
        Calculate Kelly fraction from recent trades.

        Returns:
            Optimal risk fraction (0 to max_risk_pct)
        """
        if len(self._trade_results) < self.min_trades:
            # Not enough data, use conservative default
            return 0.5  # 0.5% default risk

        wins = [t for t in self._trade_results if t['is_winner']]
        losses = [t for t in self._trade_results if not t['is_winner']]

        if not wins or not losses:
            return 0.5

        win_rate = len(wins) / len(self._trade_results)
        avg_win = np.mean([t['pnl'] for t in wins])
        avg_loss = np.mean([t['pnl'] for t in losses])

        if avg_win == 0:
            return 0.5

        # Kelly formula
        # f = (p * b - q) / b where b = avg_win/avg_loss
        p = win_rate
        q = 1 - p
        b = avg_win / avg_loss

        kelly = (p * b - q) / b

        # Apply fraction (quarter Kelly for safety)
        fractional_kelly = kelly * self.kelly_fraction

        # Cap at max risk
        capped_kelly = max(0.1, min(self.max_risk_pct, fractional_kelly * 100))

        logger.debug(
            f"Kelly: win_rate={win_rate:.2f}, avg_win/loss={b:.2f}, "
            f"full_kelly={kelly:.4f}, fractional={capped_kelly:.2f}%"
        )

        return capped_kelly

    def get_position_size_pct(self, signal_confidence: float = 1.0) -> float:
        """
        Get position size as percentage of account.

        Args:
            signal_confidence: Signal confidence (0-1) to scale position

        Returns:
            Risk percentage
        """
        kelly_pct = self.calculate_kelly()

        # Scale by signal confidence
        adjusted_pct = kelly_pct * signal_confidence

        return max(0.1, min(self.max_risk_pct, adjusted_pct))


class SignalFilterPipeline:
    """
    Combined filter pipeline for signals.

    Applies all filters in sequence and combines results.
    """

    def __init__(
        self,
        enable_disagreement: bool = True,
        enable_spread: bool = True,
        enable_time: bool = True,
        enable_volatility: bool = True,
        enable_kelly: bool = True
    ):
        """
        Initialize filter pipeline.

        Args:
            enable_*: Enable/disable individual filters
        """
        self.filters_enabled = {
            'disagreement': enable_disagreement,
            'spread': enable_spread,
            'time': enable_time,
            'volatility': enable_volatility,
            'kelly': enable_kelly
        }

        # Initialize filters
        self.disagreement_sizer = DisagreementSizer()
        self.spread_filter = SpreadFilter()
        self.time_filter = TimeOfDayFilter()
        self.volatility_stops = VolatilityScaledStops()
        self.kelly_sizer = KellyCriterionSizer()

    def apply(
        self,
        signal: Any,
        market_data: Optional[MarketData] = None,
        model_agreement: float = 1.0,
        ohlc_data: Optional[Dict] = None
    ) -> Tuple[Any, Dict[str, FilterResult]]:
        """
        Apply all enabled filters to signal.

        Args:
            signal: TradingSignal object
            market_data: Current market data
            model_agreement: Model agreement score (0-1)
            ohlc_data: Dict with 'high', 'low', 'close' arrays

        Returns:
            Tuple of (modified_signal, filter_results)
        """
        results = {}
        combined_scalar = 1.0
        should_skip = False

        # 1. Disagreement sizing
        if self.filters_enabled['disagreement']:
            result = self.disagreement_sizer.apply(signal, model_agreement)
            results['disagreement'] = result
            if not result.passed:
                should_skip = True
            combined_scalar *= result.position_scalar

        # 2. Spread filter (with R:R awareness)
        if self.filters_enabled['spread'] and market_data:
            result = self.spread_filter.apply(
                signal,
                market_data.current_spread,
                market_data.symbol,
                tp_distance=market_data.tp_distance,
                sl_distance=market_data.sl_distance
            )
            results['spread'] = result
            if not result.passed:
                should_skip = True
            combined_scalar *= result.position_scalar

        # 3. Time filter
        if self.filters_enabled['time']:
            result = self.time_filter.apply(signal, datetime.utcnow())
            results['time'] = result
            if not result.passed:
                should_skip = True
            combined_scalar *= result.position_scalar

        # 4. Volatility-scaled stops
        if self.filters_enabled['volatility'] and ohlc_data and market_data:
            is_long = getattr(signal, 'direction', 0) > 0
            entry_price = market_data.current_price

            sl, tp, vol_scalar = self.volatility_stops.apply(
                signal,
                ohlc_data['high'],
                ohlc_data['low'],
                ohlc_data['close'],
                entry_price,
                is_long,
                market_data.symbol
            )

            # Update signal stops
            if hasattr(signal, 'stop_loss'):
                signal.stop_loss = sl
            if hasattr(signal, 'take_profit'):
                signal.take_profit = tp

            combined_scalar *= vol_scalar
            results['volatility'] = FilterResult(
                passed=True,
                position_scalar=vol_scalar,
                reason=f"SL={sl:.5f}, TP={tp:.5f}",
                filter_name="volatility"
            )

        # 5. Kelly sizing
        if self.filters_enabled['kelly']:
            confidence = getattr(signal, 'confidence', 0.5)
            kelly_pct = self.kelly_sizer.get_position_size_pct(confidence)
            results['kelly'] = FilterResult(
                passed=True,
                position_scalar=kelly_pct / 2.0,  # Normalize (assuming 2% base)
                reason=f"Kelly risk: {kelly_pct:.2f}%",
                filter_name="kelly"
            )

        # Apply combined scalar to signal
        if should_skip:
            if hasattr(signal, 'action'):
                signal.action = 'neutral'
            if hasattr(signal, 'direction'):
                signal.direction = 0.0
            if hasattr(signal, 'filter_reason'):
                reasons = [r.reason for r in results.values() if not r.passed]
                signal.filter_reason = '; '.join(reasons)
        else:
            if hasattr(signal, 'position_scalar'):
                signal.position_scalar *= combined_scalar

        return signal, results

    def record_trade_result(self, pnl: float, is_winner: bool):
        """Record trade result for Kelly calculation."""
        self.kelly_sizer.record_trade(pnl, is_winner)

    def update_spread(self, symbol: str, spread: float):
        """Update spread history."""
        self.spread_filter.update_spread(symbol, spread)

    def add_news_event(self, event_time: datetime):
        """Add news event to time filter."""
        self.time_filter.add_news_event(event_time)

    def get_filter_status(self) -> Dict[str, Any]:
        """Get status of all filters."""
        return {
            'filters_enabled': self.filters_enabled,
            'kelly_trades_tracked': len(self.kelly_sizer._trade_results),
            'spread_symbols_tracked': list(self.spread_filter._spread_history.keys()),
            'news_events': len(self.time_filter.news_calendar),
        }
