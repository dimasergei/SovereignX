# core/market_simulation.py
"""
Realistic Market Simulation - Mimics live trading fills.

Simulates real-world market conditions for paper trading:
- Dynamic bid/ask spreads based on symbol, session, and volatility
- Slippage based on order size, liquidity, and market conditions
- Partial fills for large orders
- Requotes during high volatility
- Fill latency simulation

Usage:
    simulator = MarketSimulator()

    # Get realistic fill price for a buy order
    fill = simulator.get_fill_price(
        symbol="EURUSD",
        direction="buy",
        size=0.10,
        requested_price=1.0850,
        volatility=0.0015
    )
    # fill = {"price": 1.08507, "slippage_pips": 0.7, "spread_pips": 1.2, "filled_size": 0.10}
"""

import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, Optional, Tuple, List
import math

logger = logging.getLogger(__name__)


class TradingSession(Enum):
    """Trading session windows (UTC)."""
    ASIAN = "asian"       # 00:00 - 08:00 UTC (Tokyo/Sydney)
    LONDON = "london"     # 08:00 - 16:00 UTC
    NEW_YORK = "new_york" # 13:00 - 21:00 UTC
    OVERLAP = "overlap"   # 13:00 - 16:00 UTC (London/NY overlap - highest liquidity)
    OFF_HOURS = "off"     # 21:00 - 00:00 UTC (low liquidity)


class MarketCondition(Enum):
    """Current market conditions."""
    NORMAL = "normal"
    VOLATILE = "volatile"
    LOW_LIQUIDITY = "low_liquidity"
    NEWS_EVENT = "news_event"


@dataclass
class SpreadConfig:
    """Spread configuration for a symbol type."""
    base_spread_pips: float      # Normal spread in pips
    volatile_multiplier: float   # Spread multiplier during volatility
    session_multipliers: Dict[TradingSession, float] = field(default_factory=dict)
    min_spread_pips: float = 0.1
    max_spread_pips: float = 50.0


@dataclass
class FillResult:
    """Result of a simulated fill."""
    success: bool
    fill_price: float
    filled_size: float
    requested_price: float
    spread_pips: float
    slippage_pips: float
    total_cost_pips: float  # spread + slippage
    partial_fill: bool
    requote: bool
    fill_latency_ms: float
    session: TradingSession
    condition: MarketCondition
    message: str = ""


# ============================================================================
# SPREAD CONFIGURATIONS BY SYMBOL TYPE
# Based on typical retail broker spreads (realistic, not ideal)
# ============================================================================

SPREAD_CONFIGS: Dict[str, SpreadConfig] = {
    # Major Forex Pairs - Tightest spreads
    "EURUSD": SpreadConfig(
        base_spread_pips=1.0,
        volatile_multiplier=2.5,
        session_multipliers={
            TradingSession.OVERLAP: 0.8,
            TradingSession.LONDON: 0.9,
            TradingSession.NEW_YORK: 1.0,
            TradingSession.ASIAN: 1.4,
            TradingSession.OFF_HOURS: 2.0,
        }
    ),
    "GBPUSD": SpreadConfig(
        base_spread_pips=1.2,
        volatile_multiplier=3.0,
        session_multipliers={
            TradingSession.OVERLAP: 0.8,
            TradingSession.LONDON: 0.85,
            TradingSession.NEW_YORK: 1.0,
            TradingSession.ASIAN: 1.5,
            TradingSession.OFF_HOURS: 2.2,
        }
    ),
    "USDJPY": SpreadConfig(
        base_spread_pips=1.0,
        volatile_multiplier=2.5,
        session_multipliers={
            TradingSession.OVERLAP: 0.9,
            TradingSession.LONDON: 1.0,
            TradingSession.NEW_YORK: 1.0,
            TradingSession.ASIAN: 0.85,  # JPY pairs tighter during Asian
            TradingSession.OFF_HOURS: 1.8,
        }
    ),
    "USDCHF": SpreadConfig(
        base_spread_pips=1.3,
        volatile_multiplier=2.8,
        session_multipliers={
            TradingSession.OVERLAP: 0.85,
            TradingSession.LONDON: 0.9,
            TradingSession.NEW_YORK: 1.0,
            TradingSession.ASIAN: 1.4,
            TradingSession.OFF_HOURS: 2.0,
        }
    ),
    "AUDUSD": SpreadConfig(
        base_spread_pips=1.2,
        volatile_multiplier=2.5,
        session_multipliers={
            TradingSession.OVERLAP: 0.9,
            TradingSession.LONDON: 1.0,
            TradingSession.NEW_YORK: 1.1,
            TradingSession.ASIAN: 0.85,  # AUD tighter during Asian
            TradingSession.OFF_HOURS: 2.0,
        }
    ),
    "NZDUSD": SpreadConfig(
        base_spread_pips=1.5,
        volatile_multiplier=2.5,
        session_multipliers={
            TradingSession.OVERLAP: 0.9,
            TradingSession.LONDON: 1.0,
            TradingSession.NEW_YORK: 1.1,
            TradingSession.ASIAN: 0.85,
            TradingSession.OFF_HOURS: 2.2,
        }
    ),
    "USDCAD": SpreadConfig(
        base_spread_pips=1.4,
        volatile_multiplier=2.5,
        session_multipliers={
            TradingSession.OVERLAP: 0.85,
            TradingSession.LONDON: 1.0,
            TradingSession.NEW_YORK: 0.9,  # CAD tighter during NY
            TradingSession.ASIAN: 1.5,
            TradingSession.OFF_HOURS: 2.2,
        }
    ),

    # Cross Pairs - Wider spreads
    "EURGBP": SpreadConfig(base_spread_pips=1.5, volatile_multiplier=2.8),
    "EURJPY": SpreadConfig(base_spread_pips=1.8, volatile_multiplier=3.0),
    "GBPJPY": SpreadConfig(base_spread_pips=2.5, volatile_multiplier=4.0),  # Volatile pair
    "AUDJPY": SpreadConfig(base_spread_pips=2.0, volatile_multiplier=3.0),
    "CADJPY": SpreadConfig(base_spread_pips=2.2, volatile_multiplier=3.0),
    "CHFJPY": SpreadConfig(base_spread_pips=2.5, volatile_multiplier=3.5),
    "NZDJPY": SpreadConfig(base_spread_pips=2.5, volatile_multiplier=3.0),
    "EURAUD": SpreadConfig(base_spread_pips=2.5, volatile_multiplier=3.0),
    "EURNZD": SpreadConfig(base_spread_pips=3.5, volatile_multiplier=3.5),
    "EURCAD": SpreadConfig(base_spread_pips=2.5, volatile_multiplier=3.0),
    "EURCHF": SpreadConfig(base_spread_pips=2.0, volatile_multiplier=3.0),
    "GBPAUD": SpreadConfig(base_spread_pips=3.0, volatile_multiplier=4.0),
    "GBPNZD": SpreadConfig(base_spread_pips=4.0, volatile_multiplier=4.5),
    "GBPCAD": SpreadConfig(base_spread_pips=3.0, volatile_multiplier=3.5),
    "GBPCHF": SpreadConfig(base_spread_pips=2.8, volatile_multiplier=3.5),
    "AUDNZD": SpreadConfig(base_spread_pips=2.5, volatile_multiplier=3.0),
    "AUDCAD": SpreadConfig(base_spread_pips=2.5, volatile_multiplier=3.0),
    "AUDCHF": SpreadConfig(base_spread_pips=2.8, volatile_multiplier=3.0),
    "NZDCAD": SpreadConfig(base_spread_pips=3.0, volatile_multiplier=3.5),
    "NZDCHF": SpreadConfig(base_spread_pips=3.5, volatile_multiplier=3.5),
    "CADCHF": SpreadConfig(base_spread_pips=3.0, volatile_multiplier=3.5),

    # Metals - Higher spreads
    "XAUUSD": SpreadConfig(
        base_spread_pips=25.0,  # 25 cents (gold uses cents as pips)
        volatile_multiplier=4.0,
        session_multipliers={
            TradingSession.OVERLAP: 0.8,
            TradingSession.LONDON: 0.9,
            TradingSession.NEW_YORK: 1.0,
            TradingSession.ASIAN: 1.3,
            TradingSession.OFF_HOURS: 2.5,
        },
        min_spread_pips=15.0,
        max_spread_pips=150.0,
    ),
    "XAGUSD": SpreadConfig(
        base_spread_pips=3.0,  # 3 cents
        volatile_multiplier=4.0,
        min_spread_pips=2.0,
        max_spread_pips=20.0,
    ),

    # Oil
    "XTIUSD": SpreadConfig(base_spread_pips=4.0, volatile_multiplier=5.0, min_spread_pips=3.0, max_spread_pips=30.0),
    "XBRUSD": SpreadConfig(base_spread_pips=4.0, volatile_multiplier=5.0, min_spread_pips=3.0, max_spread_pips=30.0),
    "USOIL": SpreadConfig(base_spread_pips=4.0, volatile_multiplier=5.0, min_spread_pips=3.0, max_spread_pips=30.0),
    "WTI": SpreadConfig(base_spread_pips=4.0, volatile_multiplier=5.0, min_spread_pips=3.0, max_spread_pips=30.0),

    # Indices
    "US500": SpreadConfig(base_spread_pips=0.5, volatile_multiplier=3.0, min_spread_pips=0.3, max_spread_pips=5.0),
    "SPX500": SpreadConfig(base_spread_pips=0.5, volatile_multiplier=3.0, min_spread_pips=0.3, max_spread_pips=5.0),
    "US30": SpreadConfig(base_spread_pips=2.0, volatile_multiplier=3.5, min_spread_pips=1.5, max_spread_pips=15.0),
    "USTEC": SpreadConfig(base_spread_pips=1.5, volatile_multiplier=3.5, min_spread_pips=1.0, max_spread_pips=12.0),
    "NAS100": SpreadConfig(base_spread_pips=1.5, volatile_multiplier=3.5, min_spread_pips=1.0, max_spread_pips=12.0),
    "UK100": SpreadConfig(base_spread_pips=1.5, volatile_multiplier=3.0, min_spread_pips=1.0, max_spread_pips=10.0),
    "GER40": SpreadConfig(base_spread_pips=1.5, volatile_multiplier=3.0, min_spread_pips=1.0, max_spread_pips=10.0),

    # Crypto - Wide and volatile spreads
    "BTCUSD": SpreadConfig(base_spread_pips=50.0, volatile_multiplier=5.0, min_spread_pips=30.0, max_spread_pips=500.0),
    "ETHUSD": SpreadConfig(base_spread_pips=3.0, volatile_multiplier=5.0, min_spread_pips=2.0, max_spread_pips=30.0),
}

# Default spread for unknown symbols
DEFAULT_SPREAD_CONFIG = SpreadConfig(
    base_spread_pips=2.0,
    volatile_multiplier=3.0,
    session_multipliers={
        TradingSession.OVERLAP: 0.9,
        TradingSession.LONDON: 1.0,
        TradingSession.NEW_YORK: 1.0,
        TradingSession.ASIAN: 1.3,
        TradingSession.OFF_HOURS: 2.0,
    }
)


# ============================================================================
# SLIPPAGE MODEL PARAMETERS
# ============================================================================

@dataclass
class SlippageModel:
    """Slippage model parameters."""
    # Base slippage (random component, pips)
    base_slippage_mean: float = 0.3
    base_slippage_std: float = 0.2

    # Size-based slippage (larger orders = more slippage)
    size_threshold_lots: float = 0.5  # Orders above this get size-based slippage
    size_slippage_factor: float = 0.5  # Additional pips per lot above threshold

    # Volatility-based slippage
    volatility_threshold: float = 0.002  # ATR% above this triggers extra slippage
    volatility_slippage_factor: float = 2.0  # Multiplier for high volatility

    # Session-based slippage multipliers
    session_multipliers: Dict[TradingSession, float] = field(default_factory=lambda: {
        TradingSession.OVERLAP: 0.7,   # Best liquidity
        TradingSession.LONDON: 0.85,
        TradingSession.NEW_YORK: 0.9,
        TradingSession.ASIAN: 1.3,     # Lower liquidity
        TradingSession.OFF_HOURS: 2.0,  # Worst liquidity
    })

    # Positive slippage probability (favorable fills)
    positive_slippage_prob: float = 0.15  # 15% chance of positive slippage

    # Maximum slippage cap (pips)
    max_slippage_pips: float = 10.0


# Symbol-specific slippage models
SLIPPAGE_MODELS: Dict[str, SlippageModel] = {
    # Major pairs - low slippage
    "EURUSD": SlippageModel(base_slippage_mean=0.2, base_slippage_std=0.15, max_slippage_pips=3.0),
    "GBPUSD": SlippageModel(base_slippage_mean=0.3, base_slippage_std=0.2, max_slippage_pips=4.0),
    "USDJPY": SlippageModel(base_slippage_mean=0.2, base_slippage_std=0.15, max_slippage_pips=3.0),

    # Metals - higher slippage
    "XAUUSD": SlippageModel(
        base_slippage_mean=15.0, base_slippage_std=10.0,  # In cents
        size_threshold_lots=0.1, size_slippage_factor=20.0,
        max_slippage_pips=100.0
    ),
    "XAGUSD": SlippageModel(
        base_slippage_mean=1.5, base_slippage_std=1.0,
        max_slippage_pips=10.0
    ),

    # Oil - can be slippy
    "XTIUSD": SlippageModel(base_slippage_mean=2.0, base_slippage_std=1.5, max_slippage_pips=15.0),

    # Crypto - high slippage
    "BTCUSD": SlippageModel(
        base_slippage_mean=20.0, base_slippage_std=15.0,
        size_threshold_lots=0.05, size_slippage_factor=50.0,
        max_slippage_pips=200.0, positive_slippage_prob=0.20
    ),
}

DEFAULT_SLIPPAGE_MODEL = SlippageModel()


# ============================================================================
# MARKET SIMULATOR CLASS
# ============================================================================

class MarketSimulator:
    """
    Simulates realistic market conditions for paper trading.

    Features:
    - Dynamic spreads based on symbol, session, volatility
    - Realistic slippage based on size and conditions
    - Partial fills for large orders
    - Requote simulation during volatility
    """

    def __init__(
        self,
        enable_slippage: bool = True,
        enable_dynamic_spreads: bool = True,
        enable_partial_fills: bool = True,
        enable_requotes: bool = True,
        aggression_factor: float = 1.0,  # 1.0 = realistic, 0.5 = optimistic, 2.0 = pessimistic
        random_seed: Optional[int] = None
    ):
        """
        Initialize market simulator.

        Args:
            enable_slippage: Simulate slippage on fills
            enable_dynamic_spreads: Use session/volatility-based spreads
            enable_partial_fills: Simulate partial fills for large orders
            enable_requotes: Simulate requotes during high volatility
            aggression_factor: Multiply all costs by this (1.0 = realistic)
            random_seed: For reproducible simulations (backtesting)
        """
        self.enable_slippage = enable_slippage
        self.enable_dynamic_spreads = enable_dynamic_spreads
        self.enable_partial_fills = enable_partial_fills
        self.enable_requotes = enable_requotes
        self.aggression_factor = aggression_factor

        if random_seed is not None:
            random.seed(random_seed)

        # Statistics tracking
        self.total_fills = 0
        self.total_slippage_pips = 0.0
        self.total_spread_cost_pips = 0.0
        self.requote_count = 0
        self.partial_fill_count = 0

        logger.info(
            f"[MARKET_SIM] Initialized: slippage={enable_slippage}, "
            f"dynamic_spreads={enable_dynamic_spreads}, partial_fills={enable_partial_fills}, "
            f"requotes={enable_requotes}, aggression={aggression_factor}"
        )

    def get_current_session(self, timestamp: Optional[datetime] = None) -> TradingSession:
        """
        Determine current trading session based on UTC time.

        Sessions (UTC):
        - Asian: 00:00 - 08:00
        - London: 08:00 - 16:00
        - New York: 13:00 - 21:00
        - Overlap: 13:00 - 16:00 (London/NY)
        - Off Hours: 21:00 - 00:00
        """
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)
        elif timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)

        hour = timestamp.hour

        # Weekend check (Friday 21:00 - Sunday 22:00 UTC)
        weekday = timestamp.weekday()
        if weekday == 5 or (weekday == 4 and hour >= 21) or (weekday == 6 and hour < 22):
            return TradingSession.OFF_HOURS

        # London/NY overlap (best liquidity)
        if 13 <= hour < 16:
            return TradingSession.OVERLAP

        # New York session
        if 16 <= hour < 21:
            return TradingSession.NEW_YORK

        # London session (before overlap)
        if 8 <= hour < 13:
            return TradingSession.LONDON

        # Asian session
        if 0 <= hour < 8:
            return TradingSession.ASIAN

        # Off hours (21:00 - 00:00)
        return TradingSession.OFF_HOURS

    def get_market_condition(
        self,
        volatility: float = 0.0,
        is_news_time: bool = False
    ) -> MarketCondition:
        """Determine market condition based on volatility and news."""
        if is_news_time:
            return MarketCondition.NEWS_EVENT

        if volatility > 0.003:  # >0.3% ATR is volatile
            return MarketCondition.VOLATILE

        session = self.get_current_session()
        if session in (TradingSession.OFF_HOURS, TradingSession.ASIAN):
            if volatility < 0.0005:
                return MarketCondition.LOW_LIQUIDITY

        return MarketCondition.NORMAL

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol for lookup (remove broker suffixes)."""
        return symbol.upper().replace('.X', '').replace('.', '')

    def _get_pip_size(self, symbol: str) -> float:
        """Get pip size for symbol."""
        sym = self._normalize_symbol(symbol)

        # JPY pairs: 0.01 pip
        if 'JPY' in sym:
            return 0.01

        # Gold: $0.10 pip (10 cents)
        if 'XAU' in sym:
            return 0.10

        # Silver: $0.01 pip
        if 'XAG' in sym:
            return 0.01

        # Oil: $0.01 pip
        if any(oil in sym for oil in ['XTI', 'XBR', 'OIL', 'WTI']):
            return 0.01

        # Indices: 0.1 point
        if any(idx in sym for idx in ['US500', 'SPX', 'US30', 'NAS', 'USTEC', 'UK100', 'GER']):
            return 0.1

        # Crypto: $1 for BTC, $0.10 for others
        if 'BTC' in sym:
            return 1.0
        if 'ETH' in sym:
            return 0.10

        # Standard forex: 0.0001
        return 0.0001

    def get_spread(
        self,
        symbol: str,
        volatility: float = 0.0,
        timestamp: Optional[datetime] = None
    ) -> Tuple[float, float]:
        """
        Get current bid/ask spread for a symbol.

        Args:
            symbol: Trading symbol
            volatility: Current ATR% (0.001 = 0.1%)
            timestamp: Time to check (default: now)

        Returns:
            Tuple of (spread_pips, spread_price_units)
        """
        sym = self._normalize_symbol(symbol)
        config = SPREAD_CONFIGS.get(sym, DEFAULT_SPREAD_CONFIG)
        pip_size = self._get_pip_size(symbol)

        # Base spread
        spread_pips = config.base_spread_pips

        if self.enable_dynamic_spreads:
            # Session multiplier
            session = self.get_current_session(timestamp)
            session_mult = config.session_multipliers.get(session, 1.0)
            spread_pips *= session_mult

            # Volatility multiplier
            if volatility > 0.002:  # High volatility threshold
                vol_mult = 1.0 + (volatility - 0.002) * config.volatile_multiplier * 100
                spread_pips *= min(vol_mult, config.volatile_multiplier)

            # Random jitter (+/- 10%)
            jitter = 1.0 + random.uniform(-0.10, 0.10)
            spread_pips *= jitter

        # Apply aggression factor
        spread_pips *= self.aggression_factor

        # Clamp to min/max
        spread_pips = max(config.min_spread_pips, min(config.max_spread_pips, spread_pips))

        # Convert to price units
        spread_price = spread_pips * pip_size

        return spread_pips, spread_price

    def get_slippage(
        self,
        symbol: str,
        direction: str,
        size: float,
        volatility: float = 0.0,
        timestamp: Optional[datetime] = None
    ) -> Tuple[float, float]:
        """
        Calculate slippage for an order.

        Args:
            symbol: Trading symbol
            direction: "buy" or "sell"
            size: Order size in lots
            volatility: Current ATR%
            timestamp: Time of order

        Returns:
            Tuple of (slippage_pips, slippage_price_units)
            Positive = unfavorable, Negative = favorable
        """
        if not self.enable_slippage:
            return 0.0, 0.0

        sym = self._normalize_symbol(symbol)
        model = SLIPPAGE_MODELS.get(sym, DEFAULT_SLIPPAGE_MODEL)
        pip_size = self._get_pip_size(symbol)

        # Base slippage (random normal distribution)
        base_slip = max(0, random.gauss(model.base_slippage_mean, model.base_slippage_std))

        # Size-based component
        size_slip = 0.0
        if size > model.size_threshold_lots:
            excess_size = size - model.size_threshold_lots
            size_slip = excess_size * model.size_slippage_factor

        # Volatility component
        vol_slip = 0.0
        if volatility > model.volatility_threshold:
            vol_slip = (volatility - model.volatility_threshold) * model.volatility_slippage_factor * 1000

        # Session multiplier
        session = self.get_current_session(timestamp)
        session_mult = model.session_multipliers.get(session, 1.0)

        # Total slippage
        total_slip = (base_slip + size_slip + vol_slip) * session_mult

        # Positive slippage chance (favorable fill)
        if random.random() < model.positive_slippage_prob:
            total_slip = -total_slip * random.uniform(0.3, 0.8)  # Favorable but usually smaller

        # Apply aggression factor
        total_slip *= self.aggression_factor

        # Clamp to max
        total_slip = max(-model.max_slippage_pips, min(model.max_slippage_pips, total_slip))

        # Convert to price units
        slip_price = total_slip * pip_size

        return total_slip, slip_price

    def check_requote(
        self,
        symbol: str,
        volatility: float = 0.0,
        timestamp: Optional[datetime] = None
    ) -> Tuple[bool, float]:
        """
        Check if a requote would occur.

        Args:
            symbol: Trading symbol
            volatility: Current ATR%
            timestamp: Time of order

        Returns:
            Tuple of (is_requote, new_price_offset_pips)
        """
        if not self.enable_requotes:
            return False, 0.0

        # Requote probability based on conditions
        base_requote_prob = 0.02  # 2% base chance

        # Higher during volatility
        if volatility > 0.003:
            base_requote_prob += (volatility - 0.003) * 10  # +10% per 0.1% vol above threshold

        # Higher during off hours
        session = self.get_current_session(timestamp)
        if session == TradingSession.OFF_HOURS:
            base_requote_prob *= 2.0
        elif session == TradingSession.ASIAN:
            base_requote_prob *= 1.5

        # Apply aggression
        base_requote_prob *= self.aggression_factor

        # Cap at 20%
        base_requote_prob = min(0.20, base_requote_prob)

        if random.random() < base_requote_prob:
            # Requote! Price moved against us
            pip_size = self._get_pip_size(symbol)
            offset_pips = random.uniform(0.5, 3.0) * self.aggression_factor
            self.requote_count += 1
            return True, offset_pips

        return False, 0.0

    def check_partial_fill(
        self,
        symbol: str,
        size: float,
        timestamp: Optional[datetime] = None
    ) -> Tuple[bool, float]:
        """
        Check if partial fill would occur.

        Args:
            symbol: Trading symbol
            size: Order size in lots
            timestamp: Time of order

        Returns:
            Tuple of (is_partial, filled_percentage)
        """
        if not self.enable_partial_fills:
            return False, 1.0

        # Partial fill probability based on size
        # Small orders almost never get partial fills
        if size < 0.5:
            return False, 1.0

        # Medium orders (0.5-2 lots): rare partial fills
        if size < 2.0:
            if random.random() < 0.05 * self.aggression_factor:
                fill_pct = random.uniform(0.7, 0.95)
                self.partial_fill_count += 1
                return True, fill_pct
            return False, 1.0

        # Large orders (2+ lots): more common partial fills
        if random.random() < 0.15 * self.aggression_factor:
            fill_pct = random.uniform(0.5, 0.9)
            self.partial_fill_count += 1
            return True, fill_pct

        return False, 1.0

    def get_fill_price(
        self,
        symbol: str,
        direction: str,
        size: float,
        requested_price: float,
        volatility: float = 0.0,
        timestamp: Optional[datetime] = None
    ) -> FillResult:
        """
        Get realistic fill price for an order.

        This is the main method for simulating realistic fills.

        Args:
            symbol: Trading symbol
            direction: "buy" or "sell"
            size: Order size in lots
            requested_price: Price requested (mid price)
            volatility: Current ATR% (0.001 = 0.1%)
            timestamp: Time of order

        Returns:
            FillResult with all fill details
        """
        pip_size = self._get_pip_size(symbol)
        session = self.get_current_session(timestamp)
        condition = self.get_market_condition(volatility)

        # Get spread
        spread_pips, spread_price = self.get_spread(symbol, volatility, timestamp)

        # Check for requote first
        requote, requote_offset = self.check_requote(symbol, volatility, timestamp)

        # Check for partial fill
        is_partial, fill_pct = self.check_partial_fill(symbol, size, timestamp)
        filled_size = size * fill_pct

        # Get slippage
        slip_pips, slip_price = self.get_slippage(symbol, direction, filled_size, volatility, timestamp)

        # Calculate fill price
        # For BUY: pay the ask (mid + half spread) + slippage
        # For SELL: receive the bid (mid - half spread) - slippage
        direction_lower = direction.lower()

        if direction_lower in ("buy", "long"):
            # Buyer pays ask + slippage
            fill_price = requested_price + (spread_price / 2) + slip_price
            if requote:
                fill_price += requote_offset * pip_size
        else:
            # Seller receives bid - slippage
            fill_price = requested_price - (spread_price / 2) - slip_price
            if requote:
                fill_price -= requote_offset * pip_size

        # Total cost (spread is always paid, slippage can be +/-)
        total_cost_pips = spread_pips + slip_pips

        # Simulate fill latency (ms)
        base_latency = 50  # 50ms base
        if session == TradingSession.OFF_HOURS:
            base_latency = 150
        elif session == TradingSession.ASIAN:
            base_latency = 100

        latency = base_latency + random.uniform(0, 50)

        # Update statistics
        self.total_fills += 1
        self.total_slippage_pips += slip_pips
        self.total_spread_cost_pips += spread_pips

        # Round fill price appropriately
        decimals = 5 if 'JPY' not in symbol.upper() else 3
        if any(x in symbol.upper() for x in ['XAU', 'GOLD']):
            decimals = 2
        fill_price = round(fill_price, decimals)

        return FillResult(
            success=True,
            fill_price=fill_price,
            filled_size=round(filled_size, 2),
            requested_price=requested_price,
            spread_pips=spread_pips,
            slippage_pips=slip_pips,
            total_cost_pips=total_cost_pips,
            partial_fill=is_partial,
            requote=requote,
            fill_latency_ms=latency,
            session=session,
            condition=condition,
            message=f"Filled {filled_size:.2f} lots @ {fill_price} (spread={spread_pips:.1f}pips, slip={slip_pips:.1f}pips)"
        )

    def get_bid_ask(
        self,
        symbol: str,
        mid_price: float,
        volatility: float = 0.0,
        timestamp: Optional[datetime] = None
    ) -> Dict[str, float]:
        """
        Get realistic bid/ask prices from mid price.

        Args:
            symbol: Trading symbol
            mid_price: Current mid/last price
            volatility: Current ATR%
            timestamp: Time

        Returns:
            Dict with bid, ask, spread, spread_pips
        """
        spread_pips, spread_price = self.get_spread(symbol, volatility, timestamp)

        bid = mid_price - spread_price / 2
        ask = mid_price + spread_price / 2

        # Round appropriately
        decimals = 5 if 'JPY' not in symbol.upper() else 3
        if any(x in symbol.upper() for x in ['XAU', 'GOLD']):
            decimals = 2

        return {
            'bid': round(bid, decimals),
            'ask': round(ask, decimals),
            'mid': mid_price,
            'spread': spread_price,
            'spread_pips': spread_pips,
        }

    def get_statistics(self) -> Dict[str, float]:
        """Get simulation statistics."""
        avg_slippage = self.total_slippage_pips / max(1, self.total_fills)
        avg_spread = self.total_spread_cost_pips / max(1, self.total_fills)

        return {
            'total_fills': self.total_fills,
            'avg_slippage_pips': avg_slippage,
            'avg_spread_pips': avg_spread,
            'avg_total_cost_pips': avg_slippage + avg_spread,
            'requote_count': self.requote_count,
            'requote_rate': self.requote_count / max(1, self.total_fills),
            'partial_fill_count': self.partial_fill_count,
            'partial_fill_rate': self.partial_fill_count / max(1, self.total_fills),
        }

    def reset_statistics(self):
        """Reset simulation statistics."""
        self.total_fills = 0
        self.total_slippage_pips = 0.0
        self.total_spread_cost_pips = 0.0
        self.requote_count = 0
        self.partial_fill_count = 0


# Global default simulator instance
_default_simulator: Optional[MarketSimulator] = None


def get_default_simulator() -> MarketSimulator:
    """Get or create the default market simulator instance."""
    global _default_simulator
    if _default_simulator is None:
        _default_simulator = MarketSimulator()
    return _default_simulator


def set_default_simulator(simulator: MarketSimulator):
    """Set the default market simulator instance."""
    global _default_simulator
    _default_simulator = simulator
