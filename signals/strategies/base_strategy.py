"""
Base Strategy - Abstract base class for all trading strategies.

All strategies must generate LIMIT orders only.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional

import pandas as pd
import numpy as np

from config.strategy_params import INDICATORS, SPREAD_CONFIG
from config.symbols import price_to_pips, get_pip_multiplier

logger = logging.getLogger(__name__)


@dataclass
class LimitOrderSignal:
    """Signal for placing a limit order."""
    symbol: str
    direction: str              # 'BUY' or 'SELL'
    entry_price: float          # Limit order price
    stop_loss: float
    take_profit: float
    lot_size: float             # Calculated by engine
    expiry_minutes: int
    strategy: str               # Strategy that generated this signal
    regime: str                 # Market regime at signal time
    confidence: float           # 0-1 confidence score
    reason: str                 # Human-readable reason

    def __post_init__(self):
        """Validate signal after creation."""
        if self.direction not in ('BUY', 'SELL'):
            raise ValueError(f"Invalid direction: {self.direction}")
        if self.entry_price <= 0:
            raise ValueError(f"Invalid entry price: {self.entry_price}")
        if self.confidence < 0 or self.confidence > 1:
            self.confidence = max(0, min(1, self.confidence))

    @property
    def risk_reward(self) -> float:
        """Calculate risk:reward ratio."""
        if self.direction == 'BUY':
            risk = abs(self.entry_price - self.stop_loss)
            reward = abs(self.take_profit - self.entry_price)
        else:
            risk = abs(self.stop_loss - self.entry_price)
            reward = abs(self.entry_price - self.take_profit)

        return reward / risk if risk > 0 else 0

    def to_dict(self) -> Dict:
        """Convert to dictionary for logging/storage."""
        return {
            'symbol': self.symbol,
            'direction': self.direction,
            'entry_price': self.entry_price,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'lot_size': self.lot_size,
            'expiry_minutes': self.expiry_minutes,
            'strategy': self.strategy,
            'regime': self.regime,
            'confidence': self.confidence,
            'reason': self.reason,
            'risk_reward': self.risk_reward,
        }


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.

    Subclasses must implement:
    - should_trade_now(): Check if within trading hours
    - generate_signal(): Generate limit order signal
    """

    def __init__(self, name: str):
        """Initialize strategy with name."""
        self.name = name
        self.rsi_period = INDICATORS.get('rsi_period', 14)
        self.atr_period = INDICATORS.get('atr_period', 14)

    @abstractmethod
    def should_trade_now(self, symbol: str, current_time: datetime) -> bool:
        """
        Check if within valid trading hours for this asset.

        Args:
            symbol: Trading symbol
            current_time: Current datetime

        Returns:
            True if trading is allowed now
        """
        pass

    @abstractmethod
    def generate_signal(
        self,
        symbol: str,
        df: pd.DataFrame,
        regime: Dict
    ) -> Optional[LimitOrderSignal]:
        """
        Generate a limit order signal if conditions are met.

        Args:
            symbol: Trading symbol
            df: OHLCV DataFrame (M5 timeframe typically)
            regime: Regime info from RegimeDetector

        Returns:
            LimitOrderSignal or None if no valid setup
        """
        pass

    def check_spread(
        self,
        symbol: str,
        current_spread: float,
        avg_spread: float
    ) -> bool:
        """
        Check if spread is acceptable for trading.

        Args:
            symbol: Trading symbol
            current_spread: Current spread
            avg_spread: Average spread for this symbol

        Returns:
            True if spread is acceptable
        """
        max_multiplier = SPREAD_CONFIG.get('max_spread_multiplier', 2.0)
        return current_spread <= avg_spread * max_multiplier

    def calculate_lot_size(
        self,
        account_balance: float,
        risk_pct: float,
        entry: float,
        sl: float,
        pip_value: float,
        symbol: str = 'EURUSD.x',
        min_lot: float = 0.01,
        max_lot: float = 100.0
    ) -> float:
        """
        Calculate position size based on risk.

        Args:
            account_balance: Account balance in account currency
            risk_pct: Risk percentage (e.g., 0.5 for 0.5%)
            entry: Entry price
            sl: Stop loss price
            pip_value: Value per pip per standard lot
            symbol: Trading symbol for pip calculation
            min_lot: Minimum lot size
            max_lot: Maximum lot size

        Returns:
            Lot size rounded to 2 decimals
        """
        risk_amount = account_balance * (risk_pct / 100)
        sl_distance = abs(entry - sl)

        if sl_distance == 0:
            return 0.0

        # Calculate lot size using proper pip multiplier for the symbol
        # Risk = sl_pips * pip_value * lot_size
        pip_multiplier = get_pip_multiplier(symbol)
        lot_size = risk_amount / (sl_distance * pip_value * pip_multiplier)

        # Clamp to valid range
        lot_size = max(min_lot, min(max_lot, lot_size))

        return round(lot_size, 2)

    def _calculate_atr(self, df: pd.DataFrame, period: int = None) -> float:
        """
        Calculate Average True Range.

        Args:
            df: OHLCV DataFrame
            period: ATR period (default from config)

        Returns:
            ATR value
        """
        if period is None:
            period = self.atr_period

        if len(df) < period + 1:
            return 0.0

        high = df['high'].values
        low = df['low'].values
        close = df['close'].values

        tr1 = high[1:] - low[1:]
        tr2 = np.abs(high[1:] - close[:-1])
        tr3 = np.abs(low[1:] - close[:-1])
        tr = np.maximum(tr1, np.maximum(tr2, tr3))

        # Simple moving average of TR
        atr = pd.Series(tr).rolling(window=period).mean().iloc[-1]

        return atr if not np.isnan(atr) else 0.0

    def _calculate_rsi(self, df: pd.DataFrame, period: int = None) -> float:
        """
        Calculate Relative Strength Index.

        Args:
            df: OHLCV DataFrame
            period: RSI period (default from config)

        Returns:
            RSI value (0-100)
        """
        if period is None:
            period = self.rsi_period

        if len(df) < period + 1:
            return 50.0  # Neutral

        close = df['close']
        delta = close.diff()

        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        avg_gain = gain.rolling(window=period).mean().iloc[-1]
        avg_loss = loss.rolling(window=period).mean().iloc[-1]

        if avg_loss == 0:
            return 100.0

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        return rsi if not np.isnan(rsi) else 50.0

    def _calculate_ema(self, df: pd.DataFrame, period: int) -> float:
        """Calculate EMA of close price."""
        if len(df) < period:
            return df['close'].iloc[-1]
        return df['close'].ewm(span=period, adjust=False).mean().iloc[-1]

    def _validate_rr(self, entry: float, sl: float, tp: float, min_rr: float) -> bool:
        """
        Validate risk:reward ratio meets minimum.

        Args:
            entry: Entry price
            sl: Stop loss
            tp: Take profit
            min_rr: Minimum R:R required

        Returns:
            True if R:R >= min_rr
        """
        risk = abs(entry - sl)
        reward = abs(tp - entry)

        if risk == 0:
            return False

        rr = reward / risk
        return rr >= min_rr

    def _check_volume_confirmation(
        self,
        df: pd.DataFrame,
        period: int = 10,
        multiplier: float = 2.0
    ) -> bool:
        """
        Check if current volume exceeds average volume threshold.

        Research shows 22% accuracy improvement with volume confirmation.
        Require 2x average volume (10-period) for signal confirmation.

        Args:
            df: OHLCV DataFrame with 'tick_volume' or 'volume' column
            period: Period for average volume calculation (default 10)
            multiplier: Required multiple of average volume (default 2.0)

        Returns:
            True if volume confirms signal (current >= avg * multiplier)
        """
        # Check for volume column (MT5 uses tick_volume, others use volume)
        vol_col = None
        if 'tick_volume' in df.columns:
            vol_col = 'tick_volume'
        elif 'volume' in df.columns:
            vol_col = 'volume'
        elif 'real_volume' in df.columns:
            vol_col = 'real_volume'

        if vol_col is None:
            # No volume data available - allow signal (can't confirm)
            logger.debug("No volume data available for confirmation")
            return True

        if len(df) < period + 1:
            return True  # Not enough data

        # Calculate average volume over period (excluding current bar)
        avg_volume = df[vol_col].iloc[-(period + 1):-1].mean()
        current_volume = df[vol_col].iloc[-1]

        if avg_volume <= 0:
            return True  # Avoid division by zero

        volume_ratio = current_volume / avg_volume

        if volume_ratio >= multiplier:
            logger.debug(f"Volume confirmed: {current_volume:.0f} >= {multiplier}x avg ({avg_volume:.0f})")
            return True
        else:
            logger.debug(f"Volume too low: {current_volume:.0f} < {multiplier}x avg ({avg_volume:.0f})")
            return False

    def _calculate_ibs(self, df: pd.DataFrame) -> float:
        """
        Calculate Internal Bar Strength (IBS).

        IBS = (Close - Low) / (High - Low)

        Research-based thresholds for mean reversion:
        - Buy when IBS < 0.2 (closed near low)
        - Sell when IBS > 0.8 (closed near high)

        Args:
            df: OHLCV DataFrame

        Returns:
            IBS value (0-1), or 0.5 if unable to calculate
        """
        if len(df) < 1:
            return 0.5

        high = df['high'].iloc[-1]
        low = df['low'].iloc[-1]
        close = df['close'].iloc[-1]

        range_size = high - low
        if range_size <= 0:
            return 0.5  # Doji or no range

        ibs = (close - low) / range_size
        return max(0, min(1, ibs))  # Clamp to 0-1
