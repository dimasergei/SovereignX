"""
ICT/TJR Smart Money Concepts Trading Strategy.

Complete implementation of Inner Circle Trader methodology:
- Market Structure (BOS, CHoCH, MSS)
- Liquidity (BSL, SSL, Equal H/L)
- Entry Zones (Order Blocks, Fair Value Gaps)
- Premium/Discount Zones
- Kill Zones (London, NY)
- Power of Three (Accumulation, Manipulation, Distribution)
"""

import logging
from dataclasses import dataclass
from datetime import datetime, time, date, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import pytz

from config.symbols import price_to_pips, get_pip_multiplier

logger = logging.getLogger(__name__)


# =============================================================================
# ASSET TYPE CLASSIFICATION
# =============================================================================

class AssetType:
    """Asset type constants for symbol classification."""
    FOREX = 'forex'
    CRYPTO = 'crypto'
    STOCK = 'stock'
    INDEX = 'index'
    COMMODITY = 'commodity'
    METAL = 'metal'
    UNKNOWN = 'unknown'


# Symbol patterns for asset classification
FOREX_PAIRS = {
    'EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD', 'NZDUSD',
    'EURGBP', 'EURJPY', 'GBPJPY', 'EURCAD', 'EURAUD', 'EURCHF', 'EURNZD',
    'GBPAUD', 'GBPCAD', 'GBPCHF', 'GBPNZD', 'AUDCAD', 'AUDCHF', 'AUDJPY',
    'AUDNZD', 'CADJPY', 'CADCHF', 'CHFJPY', 'NZDCAD', 'NZDCHF', 'NZDJPY',
}

CRYPTO_SYMBOLS = {
    'BTCUSD', 'ETHUSD', 'LTCUSD', 'XRPUSD', 'BCHUSD', 'BNBUSD', 'SOLUSD',
    'ADAUSD', 'DOGEUSD', 'DOTUSD', 'MATICUSD', 'AVAXUSD', 'LINKUSD',
}

INDEX_SYMBOLS = {
    'US30', 'SPX500', 'NAS100', 'UK100', 'GER40', 'FRA40', 'JAP225',
    'AUS200', 'ESP35', 'HK50', 'CHINA50', 'EU50',
}

STOCK_SYMBOLS = {
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA', 'BA', 'NFLX',
    'KO', 'ORCL', 'PLTR', 'AMD', 'INTC', 'DIS', 'V', 'JPM', 'WMT', 'PG',
}

METAL_SYMBOLS = {'XAUUSD', 'XAGUSD', 'XPTUSD', 'XPDUSD', 'GOLD', 'SILVER'}

COMMODITY_SYMBOLS = {'WTI', 'BRENT', 'USOIL', 'UKOIL', 'NGAS', 'NATGAS'}

# Risk adjustment per asset type (multiplier of base risk)
ASSET_RISK_MULTIPLIERS = {
    AssetType.FOREX: 1.0,      # Standard 0.5% risk
    AssetType.CRYPTO: 0.5,     # Reduce to 0.25% (higher volatility)
    AssetType.STOCK: 1.0,      # Standard 0.5% risk
    AssetType.INDEX: 1.0,      # Standard 0.5% risk
    AssetType.COMMODITY: 1.0,  # Standard 0.5% risk
    AssetType.METAL: 1.0,      # Standard 0.5% risk
    AssetType.UNKNOWN: 0.5,    # Conservative for unknown
}

# Spread multiplier threshold - skip if current > avg * threshold
SPREAD_VOLATILITY_THRESHOLD = 2.0


def get_asset_type(symbol: str) -> str:
    """
    Determine the asset type of a trading symbol.

    Args:
        symbol: Trading symbol (e.g., 'EURUSD.x', 'BTCUSD.x')

    Returns:
        Asset type string (forex, crypto, stock, index, commodity, metal)
    """
    # Remove common suffixes (.x, .r, etc.)
    base_symbol = symbol.upper().split('.')[0]

    # Check each category
    if base_symbol in FOREX_PAIRS:
        return AssetType.FOREX

    if base_symbol in CRYPTO_SYMBOLS:
        return AssetType.CRYPTO

    if base_symbol in INDEX_SYMBOLS:
        return AssetType.INDEX

    if base_symbol in STOCK_SYMBOLS:
        return AssetType.STOCK

    if base_symbol in METAL_SYMBOLS:
        return AssetType.METAL

    if base_symbol in COMMODITY_SYMBOLS:
        return AssetType.COMMODITY

    # Fallback heuristics
    if any(crypto in base_symbol for crypto in ['BTC', 'ETH', 'LTC', 'XRP', 'BNB', 'SOL']):
        return AssetType.CRYPTO

    if any(idx in base_symbol for idx in ['30', '40', '50', '100', '200', '225', '500']):
        return AssetType.INDEX

    if base_symbol.startswith('XA') and base_symbol.endswith('USD'):
        return AssetType.METAL

    # Check forex pattern (6 chars, both halves are currency codes)
    major_currencies = {'USD', 'EUR', 'GBP', 'JPY', 'CHF', 'AUD', 'CAD', 'NZD'}
    if len(base_symbol) == 6:
        base_curr = base_symbol[:3]
        quote_curr = base_symbol[3:]
        if base_curr in major_currencies or quote_curr in major_currencies:
            return AssetType.FOREX

    return AssetType.UNKNOWN


def get_risk_multiplier(asset_type: str) -> float:
    """Get risk multiplier for an asset type."""
    return ASSET_RISK_MULTIPLIERS.get(asset_type, 0.5)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SwingPoint:
    """A swing high or low point."""
    price: float
    index: int
    timestamp: datetime
    swing_type: str  # 'high' or 'low'


@dataclass
class LiquidityLevel:
    """A liquidity level where stops are clustered."""
    price: float
    level_type: str  # 'BSL' (buy-side) or 'SSL' (sell-side)
    strength: int  # 1-3
    source: str  # 'swing', 'equal_hl', 'session', 'asian'
    swept: bool = False
    sweep_time: Optional[datetime] = None


@dataclass
class OrderBlock:
    """An Order Block entry zone."""
    top: float
    bottom: float
    direction: str  # 'bullish' or 'bearish'
    index: int
    timestamp: datetime
    mitigated: bool = False

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class FairValueGap:
    """A Fair Value Gap (imbalance)."""
    top: float
    bottom: float
    direction: str  # 'bullish' or 'bearish'
    index: int
    timestamp: datetime
    filled: bool = False
    symbol: str = 'EURUSD.x'

    @property
    def mid(self) -> float:
        """Consequent encroachment - 50% of FVG."""
        return (self.top + self.bottom) / 2

    @property
    def size_pips(self) -> float:
        return price_to_pips(self.symbol, self.top - self.bottom)


@dataclass
class StructureBreak:
    """A break of structure event."""
    break_type: str  # 'BOS', 'CHoCH', 'MSS'
    direction: str  # 'bullish' or 'bearish'
    level_broken: float
    break_price: float
    index: int
    timestamp: datetime
    displacement: bool = False  # True if strong momentum


@dataclass
class ICTSignal:
    """Complete ICT trading signal with limit order support."""
    action: str  # 'buy', 'sell', 'neutral'
    entry_price: float  # Limit order price (zone-based, not market)
    stop_loss: float
    take_profit: float
    confluence: List[str]
    r_r_ratio: float
    reason: str
    confidence: float
    kill_zone: str
    entry_type: str  # 'fvg', 'ob', 'breaker'
    # Limit order fields
    order_type: str = 'limit'  # 'limit' or 'market'
    entry_zone_top: float = 0.0
    entry_zone_bottom: float = 0.0
    expiry_minutes: int = 60  # Order expiry in minutes (default 1 hour)
    # Asset-specific fields
    asset_type: str = AssetType.UNKNOWN
    risk_multiplier: float = 1.0  # Applied to base risk per trade

    def __post_init__(self):
        if self.action == 'neutral':
            self.confluence = []
            self.r_r_ratio = 0.0
            self.order_type = 'market'


# =============================================================================
# ICT STRATEGY CLASS
# =============================================================================

class ICTStrategy:
    """
    Complete ICT/TJR Smart Money Concepts Trading Strategy.

    TRADE FLOW:
    1. Get HTF bias (H4/D1 structure)
    2. Wait for kill zone
    3. Mark Asian range
    4. Identify liquidity levels
    5. Wait for liquidity sweep
    6. Confirm with MSS (market structure shift)
    7. Find entry zone (FVG or OB)
    8. Enter in correct zone (discount for longs, premium for shorts)
    9. Target opposite liquidity
    """

    # Kill Zone Times (UTC)
    ASIAN_START = time(0, 0)
    ASIAN_END = time(5, 0)
    LONDON_START = time(8, 0)
    LONDON_END = time(10, 0)
    NY_START = time(14, 30)
    NY_END = time(16, 30)

    # Stock Market Hours (UTC) - US market 9:30 AM - 4 PM EST = 14:30 - 21:00 UTC
    US_STOCK_OPEN = time(14, 30)
    US_STOCK_CLOSE = time(21, 0)

    # Index Extended Hours (Futures) - includes pre/post market
    INDEX_EXTENDED_START = time(8, 0)   # London open
    INDEX_EXTENDED_END = time(21, 0)    # US close

    # Parameters
    MIN_ASIAN_RANGE_PIPS = 10
    MAX_ASIAN_RANGE_PIPS = 50
    MIN_RR_RATIO = 2.0
    SWEEP_BUFFER_PIPS = 5
    FVG_MIN_SIZE_PIPS = 3
    EQUAL_HL_TOLERANCE_PIPS = 3
    SWING_LOOKBACK = 5
    DISPLACEMENT_MIN_PIPS = 10

    def __init__(self, config: Optional[Dict] = None):
        """Initialize ICT Strategy with optional config overrides."""
        if config:
            self.MIN_ASIAN_RANGE_PIPS = config.get('MIN_ASIAN_RANGE_PIPS', 10)
            self.MAX_ASIAN_RANGE_PIPS = config.get('MAX_ASIAN_RANGE_PIPS', 50)
            self.MIN_RR_RATIO = config.get('MIN_RR_RATIO', 2.0)
            self.SWEEP_BUFFER_PIPS = config.get('SWEEP_BUFFER_PIPS', 5)
            self.FVG_MIN_SIZE_PIPS = config.get('FVG_MIN_SIZE_PIPS', 3)

        # State tracking
        self._asian_range: Dict[str, Dict] = {}
        self._htf_bias: Dict[str, str] = {}
        self._liquidity_levels: Dict[str, List[LiquidityLevel]] = {}
        self._swept_levels: Dict[str, List[LiquidityLevel]] = {}
        self._structure: Dict[str, Dict] = {}
        self._pending_entries: Dict[str, Dict] = {}
        self._session_trades: Dict[str, Dict[str, bool]] = {}
        self._last_reset_date: Optional[date] = None

        # Spread tracking for volatility detection
        # Stores rolling average spread per symbol: {symbol: [spread_values]}
        self._spread_history: Dict[str, List[float]] = {}
        self._spread_history_size = 100  # Keep last 100 spread readings

    # =========================================================================
    # MARKET STRUCTURE
    # =========================================================================

    def find_swing_points(self, df: pd.DataFrame, lookback: int = 5) -> List[SwingPoint]:
        """
        Find swing highs and lows using n-candle formation.

        Swing High: Center candle high > all surrounding candle highs
        Swing Low: Center candle low < all surrounding candle lows
        """
        swings = []
        half = lookback // 2

        if len(df) < lookback:
            return swings

        highs = df['high'].values
        lows = df['low'].values

        for i in range(half, len(df) - half):
            # Check for swing high
            is_swing_high = True
            for j in range(i - half, i + half + 1):
                if j != i and highs[j] >= highs[i]:
                    is_swing_high = False
                    break

            if is_swing_high:
                swings.append(SwingPoint(
                    price=highs[i],
                    index=i,
                    timestamp=df.index[i] if hasattr(df.index[i], 'timestamp') else datetime.now(),
                    swing_type='high'
                ))

            # Check for swing low
            is_swing_low = True
            for j in range(i - half, i + half + 1):
                if j != i and lows[j] <= lows[i]:
                    is_swing_low = False
                    break

            if is_swing_low:
                swings.append(SwingPoint(
                    price=lows[i],
                    index=i,
                    timestamp=df.index[i] if hasattr(df.index[i], 'timestamp') else datetime.now(),
                    swing_type='low'
                ))

        return sorted(swings, key=lambda x: x.index)

    def detect_bos(self, df: pd.DataFrame, swings: List[SwingPoint]) -> Optional[StructureBreak]:
        """
        Detect Break of Structure (trend continuation).

        Bullish BOS: Price breaks above previous swing high in uptrend
        Bearish BOS: Price breaks below previous swing low in downtrend
        """
        if len(swings) < 3:
            return None

        recent_highs = [s for s in swings[-10:] if s.swing_type == 'high']
        recent_lows = [s for s in swings[-10:] if s.swing_type == 'low']

        if not recent_highs or not recent_lows:
            return None

        current_price = df['close'].iloc[-1]
        last_high = recent_highs[-1] if recent_highs else None
        last_low = recent_lows[-1] if recent_lows else None

        # Check for bullish BOS (break above swing high)
        if last_high and current_price > last_high.price:
            return StructureBreak(
                break_type='BOS',
                direction='bullish',
                level_broken=last_high.price,
                break_price=current_price,
                index=len(df) - 1,
                timestamp=datetime.utcnow(),
                displacement=self._check_displacement(df, 'bullish')
            )

        # Check for bearish BOS (break below swing low)
        if last_low and current_price < last_low.price:
            return StructureBreak(
                break_type='BOS',
                direction='bearish',
                level_broken=last_low.price,
                break_price=current_price,
                index=len(df) - 1,
                timestamp=datetime.utcnow(),
                displacement=self._check_displacement(df, 'bearish')
            )

        return None

    def detect_choch(self, df: pd.DataFrame, swings: List[SwingPoint]) -> Optional[StructureBreak]:
        """
        Detect Change of Character (early reversal warning).

        Bullish CHoCH: First higher low after series of lower lows
        Bearish CHoCH: First lower high after series of higher highs
        """
        if len(swings) < 4:
            return None

        # Get recent swing sequence
        recent_lows = [s for s in swings if s.swing_type == 'low'][-4:]
        recent_highs = [s for s in swings if s.swing_type == 'high'][-4:]

        # Check for bullish CHoCH (LL -> HL)
        if len(recent_lows) >= 3:
            if (recent_lows[-3].price > recent_lows[-2].price and  # LL
                recent_lows[-1].price > recent_lows[-2].price):    # then HL
                return StructureBreak(
                    break_type='CHoCH',
                    direction='bullish',
                    level_broken=recent_lows[-2].price,
                    break_price=recent_lows[-1].price,
                    index=recent_lows[-1].index,
                    timestamp=datetime.utcnow()
                )

        # Check for bearish CHoCH (HH -> LH)
        if len(recent_highs) >= 3:
            if (recent_highs[-3].price < recent_highs[-2].price and  # HH
                recent_highs[-1].price < recent_highs[-2].price):    # then LH
                return StructureBreak(
                    break_type='CHoCH',
                    direction='bearish',
                    level_broken=recent_highs[-2].price,
                    break_price=recent_highs[-1].price,
                    index=recent_highs[-1].index,
                    timestamp=datetime.utcnow()
                )

        return None

    def detect_mss(self, df: pd.DataFrame, swings: List[SwingPoint]) -> Optional[StructureBreak]:
        """
        Detect Market Structure Shift (confirmed reversal).

        MSS = Structure break against trend + displacement move.
        This is the confirmation after CHoCH.
        """
        if len(swings) < 4:
            return None

        current_price = df['close'].iloc[-1]
        recent_highs = [s for s in swings if s.swing_type == 'high'][-5:]
        recent_lows = [s for s in swings if s.swing_type == 'low'][-5:]

        # For bullish MSS: Need break above recent lower high with displacement
        if len(recent_highs) >= 2 and len(recent_lows) >= 2:
            # Check if we were in downtrend (lower highs)
            if recent_highs[-2].price > recent_highs[-1].price:
                # Now check if price broke above that lower high
                if current_price > recent_highs[-1].price:
                    if self._check_displacement(df, 'bullish'):
                        return StructureBreak(
                            break_type='MSS',
                            direction='bullish',
                            level_broken=recent_highs[-1].price,
                            break_price=current_price,
                            index=len(df) - 1,
                            timestamp=datetime.utcnow(),
                            displacement=True
                        )

            # Check if we were in uptrend (higher lows)
            if recent_lows[-2].price < recent_lows[-1].price:
                # Now check if price broke below that higher low
                if current_price < recent_lows[-1].price:
                    if self._check_displacement(df, 'bearish'):
                        return StructureBreak(
                            break_type='MSS',
                            direction='bearish',
                            level_broken=recent_lows[-1].price,
                            break_price=current_price,
                            index=len(df) - 1,
                            timestamp=datetime.utcnow(),
                            displacement=True
                        )

        return None

    def _check_displacement(self, df: pd.DataFrame, direction: str, symbol: str = 'EURUSD.x') -> bool:
        """Check if there's strong displacement (momentum) in given direction."""
        if len(df) < 3:
            return False

        # Check last 3 candles for strong move
        recent = df.iloc[-3:]
        total_move = abs(recent['close'].iloc[-1] - recent['open'].iloc[0])
        move_pips = price_to_pips(symbol, total_move)

        # Also check if bodies are mostly in same direction
        bullish_bodies = sum(1 for _, row in recent.iterrows() if row['close'] > row['open'])
        bearish_bodies = sum(1 for _, row in recent.iterrows() if row['close'] < row['open'])

        if direction == 'bullish':
            return move_pips >= self.DISPLACEMENT_MIN_PIPS and bullish_bodies >= 2
        else:
            return move_pips >= self.DISPLACEMENT_MIN_PIPS and bearish_bodies >= 2

    # =========================================================================
    # LIQUIDITY
    # =========================================================================

    def find_liquidity_levels(self, df: pd.DataFrame, symbol: str) -> List[LiquidityLevel]:
        """
        Find all liquidity levels (BSL above highs, SSL below lows).

        Sources:
        - Swing highs/lows
        - Equal highs/lows
        - Session highs/lows
        - Asian range levels
        """
        levels = []

        # Get swing points
        swings = self.find_swing_points(df, self.SWING_LOOKBACK)

        # Add swing high liquidity (BSL - buy side liquidity)
        for swing in swings:
            if swing.swing_type == 'high':
                levels.append(LiquidityLevel(
                    price=swing.price,
                    level_type='BSL',
                    strength=1,
                    source='swing'
                ))
            else:
                levels.append(LiquidityLevel(
                    price=swing.price,
                    level_type='SSL',
                    strength=1,
                    source='swing'
                ))

        # Find equal highs/lows (stronger liquidity)
        equal_levels = self.find_equal_highs_lows(df)
        for eq in equal_levels:
            # Check if already exists, increase strength
            existing = next((l for l in levels if abs(l.price - eq['price']) < 0.0003), None)
            if existing:
                existing.strength = min(3, existing.strength + 1)
                existing.source = 'equal_hl'
            else:
                levels.append(LiquidityLevel(
                    price=eq['price'],
                    level_type='BSL' if eq['type'] == 'high' else 'SSL',
                    strength=2,
                    source='equal_hl'
                ))

        # Add Asian range levels if available
        asian = self._asian_range.get(symbol)
        if asian:
            levels.append(LiquidityLevel(
                price=asian['high'],
                level_type='BSL',
                strength=2,
                source='asian'
            ))
            levels.append(LiquidityLevel(
                price=asian['low'],
                level_type='SSL',
                strength=2,
                source='asian'
            ))

        # Store and return
        self._liquidity_levels[symbol] = levels
        return levels

    def find_equal_highs_lows(self, df: pd.DataFrame, tolerance_pips: float = None) -> List[Dict]:
        """
        Find equal highs and equal lows (strong liquidity pools).

        Equal = 2+ touches within tolerance.
        """
        if tolerance_pips is None:
            tolerance_pips = self.EQUAL_HL_TOLERANCE_PIPS

        tolerance = tolerance_pips * 0.0001
        equal_levels = []

        highs = df['high'].values
        lows = df['low'].values

        # Find equal highs
        for i in range(len(highs)):
            count = 1
            for j in range(i + 1, len(highs)):
                if abs(highs[i] - highs[j]) <= tolerance:
                    count += 1

            if count >= 2:
                # Check if already recorded
                if not any(abs(e['price'] - highs[i]) <= tolerance and e['type'] == 'high' for e in equal_levels):
                    equal_levels.append({
                        'price': highs[i],
                        'type': 'high',
                        'touches': count
                    })

        # Find equal lows
        for i in range(len(lows)):
            count = 1
            for j in range(i + 1, len(lows)):
                if abs(lows[i] - lows[j]) <= tolerance:
                    count += 1

            if count >= 2:
                if not any(abs(e['price'] - lows[i]) <= tolerance and e['type'] == 'low' for e in equal_levels):
                    equal_levels.append({
                        'price': lows[i],
                        'type': 'low',
                        'touches': count
                    })

        return equal_levels

    def detect_liquidity_sweep(
        self, df: pd.DataFrame, levels: List[LiquidityLevel], symbol: str
    ) -> Optional[Dict]:
        """
        Detect when price sweeps a liquidity level.

        Sweep = Price wicks through level but closes back inside.
        """
        if len(df) < 2:
            return None

        last_candle = df.iloc[-1]
        prev_candle = df.iloc[-2]

        for level in levels:
            if level.swept:
                continue

            # Check for BSL sweep (sweep above high)
            if level.level_type == 'BSL':
                # Wick above level, close below
                if (last_candle['high'] > level.price + (self.SWEEP_BUFFER_PIPS * 0.0001) and
                    last_candle['close'] < level.price):
                    level.swept = True
                    level.sweep_time = datetime.utcnow()

                    if symbol not in self._swept_levels:
                        self._swept_levels[symbol] = []
                    self._swept_levels[symbol].append(level)

                    logger.info(
                        f"[{symbol}] LIQUIDITY SWEEP: Took out BSL @ {level.price:.5f} "
                        f"(swept to {last_candle['high']:.5f})"
                    )

                    return {
                        'swept': True,
                        'level': level,
                        'sweep_price': last_candle['high'],
                        'direction': 'bearish'  # Swept BSL = bearish bias
                    }

            # Check for SSL sweep (sweep below low)
            elif level.level_type == 'SSL':
                # Wick below level, close above
                if (last_candle['low'] < level.price - (self.SWEEP_BUFFER_PIPS * 0.0001) and
                    last_candle['close'] > level.price):
                    level.swept = True
                    level.sweep_time = datetime.utcnow()

                    if symbol not in self._swept_levels:
                        self._swept_levels[symbol] = []
                    self._swept_levels[symbol].append(level)

                    logger.info(
                        f"[{symbol}] LIQUIDITY SWEEP: Took out SSL @ {level.price:.5f} "
                        f"(swept to {last_candle['low']:.5f})"
                    )

                    return {
                        'swept': True,
                        'level': level,
                        'sweep_price': last_candle['low'],
                        'direction': 'bullish'  # Swept SSL = bullish bias
                    }

        return None

    # =========================================================================
    # ENTRY ZONES
    # =========================================================================

    def find_order_block(self, df: pd.DataFrame, direction: str) -> Optional[OrderBlock]:
        """
        Find Order Block after displacement move.

        Bullish OB: Last bearish candle before bullish displacement
        Bearish OB: Last bullish candle before bearish displacement
        """
        if len(df) < 5:
            return None

        # Look at recent candles for displacement
        recent = df.iloc[-10:]

        if direction == 'bullish':
            # Find bullish displacement (strong up move)
            for i in range(len(recent) - 3, 0, -1):
                # Check for displacement (3 candles moving up strongly)
                move = recent.iloc[i + 2]['close'] - recent.iloc[i]['open']
                if move > self.DISPLACEMENT_MIN_PIPS * 0.0001:
                    # Find last bearish candle before this move
                    for j in range(i, -1, -1):
                        candle = recent.iloc[j]
                        if candle['close'] < candle['open']:  # Bearish candle
                            return OrderBlock(
                                top=candle['high'],
                                bottom=candle['low'],
                                direction='bullish',
                                index=j,
                                timestamp=datetime.utcnow()
                            )
                    break

        else:  # bearish
            # Find bearish displacement (strong down move)
            for i in range(len(recent) - 3, 0, -1):
                move = recent.iloc[i]['open'] - recent.iloc[i + 2]['close']
                if move > self.DISPLACEMENT_MIN_PIPS * 0.0001:
                    # Find last bullish candle before this move
                    for j in range(i, -1, -1):
                        candle = recent.iloc[j]
                        if candle['close'] > candle['open']:  # Bullish candle
                            return OrderBlock(
                                top=candle['high'],
                                bottom=candle['low'],
                                direction='bearish',
                                index=j,
                                timestamp=datetime.utcnow()
                            )
                    break

        return None

    def find_fair_value_gap(self, df: pd.DataFrame, direction: str, symbol: str = 'EURUSD.x') -> Optional[FairValueGap]:
        """
        Find Fair Value Gap (3-candle imbalance).

        Bullish FVG: Candle 1 high < Candle 3 low (gap between)
        Bearish FVG: Candle 1 low > Candle 3 high (gap between)
        """
        if len(df) < 5:
            return None

        # Check recent candles for FVG
        for i in range(len(df) - 3, max(0, len(df) - 15), -1):
            c1 = df.iloc[i]      # First candle
            c2 = df.iloc[i + 1]  # Middle candle (creates imbalance)
            c3 = df.iloc[i + 2]  # Third candle

            if direction == 'bullish':
                # Bullish FVG: gap between c1 high and c3 low
                if c1['high'] < c3['low']:
                    gap_size = price_to_pips(symbol, c3['low'] - c1['high'])
                    if gap_size >= self.FVG_MIN_SIZE_PIPS:
                        return FairValueGap(
                            top=c3['low'],
                            bottom=c1['high'],
                            direction='bullish',
                            index=i + 1,
                            timestamp=datetime.utcnow(),
                            symbol=symbol
                        )

            else:  # bearish
                # Bearish FVG: gap between c1 low and c3 high
                if c1['low'] > c3['high']:
                    gap_size = price_to_pips(symbol, c1['low'] - c3['high'])
                    if gap_size >= self.FVG_MIN_SIZE_PIPS:
                        return FairValueGap(
                            top=c1['low'],
                            bottom=c3['high'],
                            direction='bearish',
                            index=i + 1,
                            timestamp=datetime.utcnow(),
                            symbol=symbol
                        )

        return None

    def find_breaker_block(self, df: pd.DataFrame, failed_ob: OrderBlock) -> Optional[Dict]:
        """
        Find Breaker Block (failed OB that flips role).

        When price breaks through an OB, it becomes a breaker.
        Previous support becomes resistance and vice versa.
        """
        if not failed_ob:
            return None

        current_price = df['close'].iloc[-1]

        # Check if OB was broken through
        if failed_ob.direction == 'bullish':
            # Bullish OB failed if price broke below it
            if current_price < failed_ob.bottom:
                return {
                    'top': failed_ob.top,
                    'bottom': failed_ob.bottom,
                    'direction': 'bearish',  # Now acts as resistance
                    'type': 'breaker'
                }
        else:
            # Bearish OB failed if price broke above it
            if current_price > failed_ob.top:
                return {
                    'top': failed_ob.top,
                    'bottom': failed_ob.bottom,
                    'direction': 'bullish',  # Now acts as support
                    'type': 'breaker'
                }

        return None

    # =========================================================================
    # LIMIT ORDER ENTRY CALCULATION
    # =========================================================================

    def calculate_limit_entry_price(
        self,
        entry_zone: Dict,
        entry_type: str,
        direction: str
    ) -> Tuple[float, float, float]:
        """
        Calculate optimal limit entry price based on zone type and direction.

        ICT methodology: Wait at the zone, don't chase.
        - Bearish FVG: SELL LIMIT at top of FVG (better fill)
        - Bullish FVG: BUY LIMIT at bottom of FVG (better fill)
        - OB entry: Middle of OB candle body

        Args:
            entry_zone: Dict with 'top', 'bottom', 'mid' keys
            entry_type: 'fvg' or 'ob'
            direction: 'bullish' or 'bearish'

        Returns:
            Tuple of (limit_entry_price, zone_top, zone_bottom)
        """
        zone_top = entry_zone['top']
        zone_bottom = entry_zone['bottom']

        if entry_type == 'fvg':
            if direction == 'bearish':
                # Bearish FVG: SELL LIMIT at top of FVG
                # Price must retrace UP into the gap before selling
                limit_price = zone_top
            else:
                # Bullish FVG: BUY LIMIT at bottom of FVG
                # Price must retrace DOWN into the gap before buying
                limit_price = zone_bottom
        else:
            # Order Block: Enter at middle of the OB body
            # This gives a balanced entry point
            limit_price = entry_zone['mid']

        return limit_price, zone_top, zone_bottom

    def get_kill_zone_expiry_minutes(self, kill_zone: str) -> int:
        """
        Calculate minutes until kill zone ends for order expiry.

        Args:
            kill_zone: 'london' or 'ny'

        Returns:
            Minutes until kill zone ends (min 15, max 120)
        """
        now_utc = datetime.now(pytz.UTC)
        current_time = now_utc.time()

        if kill_zone == 'london':
            # London ends at 10:00 UTC
            end_time = datetime.combine(now_utc.date(), self.LONDON_END)
            end_time = pytz.UTC.localize(end_time)
        elif kill_zone == 'ny':
            # NY ends at 16:30 UTC
            end_time = datetime.combine(now_utc.date(), self.NY_END)
            end_time = pytz.UTC.localize(end_time)
        else:
            # Default 60 minutes
            return 60

        # Calculate remaining minutes
        remaining = (end_time - now_utc).total_seconds() / 60

        # Clamp between 15 and 120 minutes
        return max(15, min(120, int(remaining)))

    # =========================================================================
    # PREMIUM/DISCOUNT ZONES
    # =========================================================================

    def calculate_equilibrium(self, swing_high: float, swing_low: float, symbol: str = 'EURUSD.x') -> Dict:
        """
        Calculate premium/discount zones.

        Equilibrium = 50% of range
        Premium = Above 50% (look for shorts)
        Discount = Below 50% (look for longs)
        """
        eq = (swing_high + swing_low) / 2
        range_size = swing_high - swing_low

        return {
            'equilibrium': eq,
            'premium_start': eq,
            'premium_end': swing_high,
            'discount_start': swing_low,
            'discount_end': eq,
            'range_pips': price_to_pips(symbol, range_size)
        }

    def calculate_ote_zone(self, swing_high: float, swing_low: float, direction: str) -> Dict:
        """
        Calculate Optimal Trade Entry zone (61.8% - 78.6% Fibonacci).
        """
        range_size = swing_high - swing_low

        if direction == 'bullish':
            # For longs, OTE is retracement down from high
            ote_top = swing_high - (range_size * 0.618)
            ote_bottom = swing_high - (range_size * 0.786)
        else:
            # For shorts, OTE is retracement up from low
            ote_bottom = swing_low + (range_size * 0.618)
            ote_top = swing_low + (range_size * 0.786)

        return {
            'ote_top': ote_top,
            'ote_bottom': ote_bottom,
            'ote_mid': (ote_top + ote_bottom) / 2
        }

    def is_in_discount(self, price: float, equilibrium: float) -> bool:
        """Check if price is in discount zone (for longs)."""
        return price < equilibrium

    def is_in_premium(self, price: float, equilibrium: float) -> bool:
        """Check if price is in premium zone (for shorts)."""
        return price > equilibrium

    # =========================================================================
    # SPREAD MONITORING
    # =========================================================================

    def update_spread_history(self, symbol: str, current_spread: float):
        """
        Update rolling spread history for a symbol.

        Args:
            symbol: Trading symbol
            current_spread: Current spread in pips
        """
        if symbol not in self._spread_history:
            self._spread_history[symbol] = []

        self._spread_history[symbol].append(current_spread)

        # Keep only recent history
        if len(self._spread_history[symbol]) > self._spread_history_size:
            self._spread_history[symbol] = self._spread_history[symbol][-self._spread_history_size:]

    def get_average_spread(self, symbol: str) -> Optional[float]:
        """
        Get average spread for a symbol from history.

        Returns:
            Average spread in pips or None if no history
        """
        history = self._spread_history.get(symbol, [])
        if not history:
            return None
        return sum(history) / len(history)

    def check_spread_acceptable(
        self,
        symbol: str,
        current_spread: float,
        threshold_multiplier: float = SPREAD_VOLATILITY_THRESHOLD
    ) -> Tuple[bool, str]:
        """
        Check if current spread is acceptable for trading.

        Skips trade if current spread > average * threshold (volatility spike).

        Args:
            symbol: Trading symbol
            current_spread: Current spread in pips
            threshold_multiplier: Maximum multiple of average spread (default 2.0)

        Returns:
            Tuple of (is_acceptable, reason_string)
        """
        # Always update history
        self.update_spread_history(symbol, current_spread)

        avg_spread = self.get_average_spread(symbol)

        if avg_spread is None:
            # Not enough history yet, accept if reasonable absolute value
            # For forex < 5 pips is usually acceptable
            if current_spread < 10:
                return True, f"Spread {current_spread:.1f} pips (building history)"
            return False, f"Spread {current_spread:.1f} pips too wide (no history baseline)"

        max_acceptable = avg_spread * threshold_multiplier

        if current_spread > max_acceptable:
            return False, (
                f"Spread spike: {current_spread:.1f} pips > "
                f"{max_acceptable:.1f} pips (avg {avg_spread:.1f} x {threshold_multiplier})"
            )

        return True, f"Spread {current_spread:.1f} pips OK (avg: {avg_spread:.1f})"

    # =========================================================================
    # SESSION/TIME MANAGEMENT
    # =========================================================================

    def mark_asian_range(self, df: pd.DataFrame, symbol: str) -> Optional[Dict]:
        """
        Mark Asian session high/low (00:00-05:00 UTC).

        Skip if range is outside 10-50 pips.
        """
        if df.empty:
            return None

        # Filter for Asian session bars
        now_utc = datetime.now(pytz.UTC)
        today = now_utc.date()

        # Try to get today's Asian session data
        asian_bars = []
        for idx, row in df.iterrows():
            try:
                if hasattr(idx, 'hour'):
                    bar_time = idx
                else:
                    continue

                bar_date = bar_time.date() if hasattr(bar_time, 'date') else today

                # Check if this bar is from today's Asian session
                if bar_date == today and self.ASIAN_START <= bar_time.time() < self.ASIAN_END:
                    asian_bars.append(row)
            except Exception:
                continue

        # If no bars from today, use last N bars as proxy
        if not asian_bars:
            # Use approximate number of bars for Asian session
            # M5 = 60 bars for 5 hours, M15 = 20 bars
            asian_bars = df.tail(60).to_dict('records')
            if not asian_bars:
                return None

        # Calculate range
        highs = [b['high'] if isinstance(b, dict) else b.high for b in asian_bars]
        lows = [b['low'] if isinstance(b, dict) else b.low for b in asian_bars]

        if not highs or not lows:
            return None

        asian_high = max(highs)
        asian_low = min(lows)
        range_pips = price_to_pips(symbol, asian_high - asian_low)

        # Validate range
        if range_pips < self.MIN_ASIAN_RANGE_PIPS:
            logger.info(f"[{symbol}] Asian range too small: {range_pips:.1f} pips (min: {self.MIN_ASIAN_RANGE_PIPS})")
            return None

        if range_pips > self.MAX_ASIAN_RANGE_PIPS:
            logger.info(f"[{symbol}] Asian range too large: {range_pips:.1f} pips (max: {self.MAX_ASIAN_RANGE_PIPS})")
            return None

        self._asian_range[symbol] = {
            'high': asian_high,
            'low': asian_low,
            'range_pips': range_pips,
            'date': today
        }

        logger.info(f"[{symbol}] Asian range: {asian_low:.5f}-{asian_high:.5f} ({range_pips:.1f} pips)")

        return self._asian_range[symbol]

    def check_kill_zone(self, asset_type: str = AssetType.FOREX) -> Dict:
        """
        Check if current time is in a valid trading window for the asset type.

        Asset-specific trading windows:
        - Forex: Standard kill zones (London 08:00-10:00, NY 14:30-16:30 UTC)
        - Crypto: 24/7 trading (no kill zone filter)
        - Stock: US market hours only (14:30-21:00 UTC)
        - Index: Extended hours (08:00-21:00 UTC - London open to US close)
        - Commodity: London/NY sessions (08:00-10:00, 14:30-16:30 UTC)
        - Metal: Same as commodity

        Args:
            asset_type: The type of asset being traded

        Returns:
            Dict with 'active', 'zone', and optionally 'reason'
        """
        now_utc = datetime.now(pytz.UTC)
        current_time = now_utc.time()
        weekday = now_utc.weekday()

        # Crypto trades 24/7 - always active
        if asset_type == AssetType.CRYPTO:
            # Skip weekends for crypto too? Some brokers don't offer weekend trading
            # For now, allow 24/7
            return {'active': True, 'zone': 'crypto_24h'}

        # Skip weekends for non-crypto
        if weekday >= 5:  # Saturday = 5, Sunday = 6
            return {'active': False, 'zone': None, 'reason': 'weekend'}

        # Stock-specific: US market hours only
        if asset_type == AssetType.STOCK:
            if self.US_STOCK_OPEN <= current_time < self.US_STOCK_CLOSE:
                return {'active': True, 'zone': 'us_market'}
            return {'active': False, 'zone': None, 'reason': 'outside_stock_hours'}

        # Index-specific: Extended hours (London to US close)
        if asset_type == AssetType.INDEX:
            if self.INDEX_EXTENDED_START <= current_time < self.INDEX_EXTENDED_END:
                # Determine which session we're in
                if self.LONDON_START <= current_time < self.LONDON_END:
                    zone = 'london'
                elif self.NY_START <= current_time < self.NY_END:
                    zone = 'ny'
                else:
                    zone = 'extended'
                return {'active': True, 'zone': zone}
            return {'active': False, 'zone': None, 'reason': 'outside_index_hours'}

        # Forex, Commodity, Metal: Standard kill zones
        # Skip Monday Asian (day 0), Friday NY (day 4)
        skip_monday_asian = weekday == 0 and current_time < self.ASIAN_END
        skip_friday_ny = weekday == 4 and current_time >= self.NY_START

        if skip_monday_asian or skip_friday_ny:
            return {'active': False, 'zone': None, 'reason': 'skip_day'}

        # Check London kill zone
        if self.LONDON_START <= current_time < self.LONDON_END:
            return {'active': True, 'zone': 'london'}

        # Check NY kill zone
        if self.NY_START <= current_time < self.NY_END:
            return {'active': True, 'zone': 'ny'}

        # Check Asian session (marking only, no trades for forex)
        if self.ASIAN_START <= current_time < self.ASIAN_END:
            return {'active': False, 'zone': 'asian', 'reason': 'marking_only'}

        return {'active': False, 'zone': None}

    def check_power_of_three_phase(self) -> str:
        """
        Identify current phase of Power of Three.

        - Accumulation: Asian session (quiet consolidation)
        - Manipulation: Kill zone open (false move/sweep)
        - Distribution: After manipulation (true move)
        """
        now_utc = datetime.now(pytz.UTC)
        current_time = now_utc.time()

        if self.ASIAN_START <= current_time < self.ASIAN_END:
            return 'accumulation'

        if (self.LONDON_START <= current_time < time(8, 30) or
            self.NY_START <= current_time < time(15, 0)):
            return 'manipulation'

        if (time(8, 30) <= current_time < self.LONDON_END or
            time(15, 0) <= current_time < self.NY_END):
            return 'distribution'

        return 'neutral'

    # =========================================================================
    # HTF BIAS
    # =========================================================================

    def get_htf_bias(self, df_h4: pd.DataFrame, df_d1: pd.DataFrame, symbol: str) -> str:
        """
        Determine higher timeframe bias.

        Bullish: H4 making HH/HL, D1 in discount or uptrend
        Bearish: H4 making LH/LL, D1 in premium or downtrend
        """
        if df_h4.empty or df_d1.empty:
            return 'neutral'

        # Get H4 structure
        h4_swings = self.find_swing_points(df_h4, 3)
        h4_highs = [s for s in h4_swings if s.swing_type == 'high'][-3:]
        h4_lows = [s for s in h4_swings if s.swing_type == 'low'][-3:]

        h4_bullish = False
        h4_bearish = False

        if len(h4_highs) >= 2 and len(h4_lows) >= 2:
            # Check for HH and HL (bullish)
            if (h4_highs[-1].price > h4_highs[-2].price and
                h4_lows[-1].price > h4_lows[-2].price):
                h4_bullish = True

            # Check for LH and LL (bearish)
            if (h4_highs[-1].price < h4_highs[-2].price and
                h4_lows[-1].price < h4_lows[-2].price):
                h4_bearish = True

        # Get D1 context
        d1_high = df_d1['high'].max()
        d1_low = df_d1['low'].min()
        d1_eq = (d1_high + d1_low) / 2
        current_price = df_h4['close'].iloc[-1]

        d1_in_discount = current_price < d1_eq
        d1_in_premium = current_price > d1_eq

        # Determine bias
        if h4_bullish and d1_in_discount:
            bias = 'bullish'
        elif h4_bearish and d1_in_premium:
            bias = 'bearish'
        elif h4_bullish:
            bias = 'bullish'
        elif h4_bearish:
            bias = 'bearish'
        else:
            bias = 'neutral'

        self._htf_bias[symbol] = bias
        return bias

    # =========================================================================
    # MAIN SIGNAL GENERATION
    # =========================================================================

    def generate_signal(
        self,
        symbol: str,
        data: Dict[str, pd.DataFrame],
        current_spread_pips: Optional[float] = None
    ) -> ICTSignal:
        """
        Main signal generation using multi-timeframe ICT analysis.

        Args:
            symbol: Trading symbol
            data: Dict of DataFrames {'M1': df, 'M5': df, 'M15': df, 'H1': df, 'H4': df, 'D1': df}
            current_spread_pips: Current spread in pips (optional, for spread check)

        Returns:
            ICTSignal with entry details or neutral signal
        """
        # Check for daily reset
        self._check_daily_reset()

        # Determine asset type for this symbol
        asset_type = get_asset_type(symbol)
        risk_multiplier = get_risk_multiplier(asset_type)

        # Default neutral signal with asset info
        neutral = ICTSignal(
            action='neutral',
            entry_price=0,
            stop_loss=0,
            take_profit=0,
            confluence=[],
            r_r_ratio=0,
            reason='',
            confidence=0,
            kill_zone='',
            entry_type='',
            asset_type=asset_type,
            risk_multiplier=risk_multiplier
        )

        # 1. Check kill zone (asset-type aware)
        kz = self.check_kill_zone(asset_type)
        if not kz['active']:
            neutral.reason = f"Outside trading window ({kz.get('reason', 'waiting')}) for {asset_type}"
            return neutral

        kill_zone = kz['zone']

        # 2. Check spread if provided (skip during volatility spikes)
        if current_spread_pips is not None:
            spread_ok, spread_reason = self.check_spread_acceptable(symbol, current_spread_pips)
            if not spread_ok:
                neutral.reason = spread_reason
                logger.warning(f"[{symbol}] Skipping: {spread_reason}")
                return neutral

        # 3. Check if already traded this session
        if not self._can_trade_session(symbol, kill_zone):
            neutral.reason = f"Already traded {symbol} in {kill_zone} session"
            return neutral

        # 4. Get required dataframes
        df_m5 = data.get('M5')
        df_m15 = data.get('M15')
        df_h1 = data.get('H1')
        df_h4 = data.get('H4')
        df_d1 = data.get('D1')

        if df_m5 is None or df_m5.empty:
            neutral.reason = "Missing M5 data"
            return neutral

        # 5. Get HTF bias
        htf_bias = 'neutral'
        if df_h4 is not None and df_d1 is not None and not df_h4.empty and not df_d1.empty:
            htf_bias = self.get_htf_bias(df_h4, df_d1, symbol)

        # 6. Get Asian range (use M15 or H1)
        asian_df = df_m15 if df_m15 is not None and not df_m15.empty else df_h1
        if asian_df is not None:
            self.mark_asian_range(asian_df, symbol)

        asian = self._asian_range.get(symbol)
        if not asian:
            neutral.reason = "No valid Asian range"
            return neutral

        # 7. Find liquidity levels
        liq_df = df_m15 if df_m15 is not None and not df_m15.empty else df_m5
        levels = self.find_liquidity_levels(liq_df, symbol)

        # 8. Check for liquidity sweep
        sweep = self.detect_liquidity_sweep(df_m5, levels, symbol)

        if not sweep:
            neutral.reason = "Waiting for liquidity sweep"
            return neutral

        sweep_direction = sweep['direction']
        swept_level = sweep['level']

        # 9. Confirm alignment with HTF bias (if available)
        confluence = ['SWEEP']

        if htf_bias != 'neutral':
            if htf_bias == sweep_direction:
                confluence.append('HTF_BIAS')
            else:
                neutral.reason = f"Sweep direction ({sweep_direction}) conflicts with HTF bias ({htf_bias})"
                return neutral

        # 10. Check for MSS confirmation
        swings = self.find_swing_points(df_m5, self.SWING_LOOKBACK)
        mss = self.detect_mss(df_m5, swings)

        if mss and mss.direction == sweep_direction:
            confluence.append('MSS')
            logger.info(f"[{symbol}] MSS CONFIRMED: {mss.direction.upper()} with displacement")
        else:
            # Try CHoCH as lesser confirmation
            choch = self.detect_choch(df_m5, swings)
            if choch and choch.direction == sweep_direction:
                confluence.append('CHoCH')
            else:
                neutral.reason = "Waiting for structure confirmation (MSS/CHoCH)"
                return neutral

        # 11. Find entry zone (FVG or OB)
        fvg = self.find_fair_value_gap(df_m5, sweep_direction, symbol)
        ob = self.find_order_block(df_m5, sweep_direction)

        entry_zone = None
        entry_type = ''

        if fvg:
            entry_zone = {'top': fvg.top, 'bottom': fvg.bottom, 'mid': fvg.mid}
            entry_type = 'fvg'
            confluence.append('FVG')
            logger.info(f"[{symbol}] FVG found: {fvg.bottom:.5f}-{fvg.top:.5f} ({fvg.size_pips:.1f} pips)")
        elif ob:
            entry_zone = {'top': ob.top, 'bottom': ob.bottom, 'mid': ob.mid}
            entry_type = 'ob'
            confluence.append('OB')
            logger.info(f"[{symbol}] OB found: {ob.bottom:.5f}-{ob.top:.5f}")
        else:
            neutral.reason = "No entry zone (FVG/OB) found"
            return neutral

        # 12. Check premium/discount zone
        eq_data = self.calculate_equilibrium(asian['high'], asian['low'], symbol)
        current_price = df_m5['close'].iloc[-1]

        if sweep_direction == 'bullish':
            if self.is_in_discount(entry_zone['mid'], eq_data['equilibrium']):
                confluence.append('DISCOUNT')
        else:
            if self.is_in_premium(entry_zone['mid'], eq_data['equilibrium']):
                confluence.append('PREMIUM')

        # 13. Calculate LIMIT entry price (not market!)
        # ICT methodology: Wait at the zone, don't chase
        limit_entry, zone_top, zone_bottom = self.calculate_limit_entry_price(
            entry_zone, entry_type, sweep_direction
        )

        if sweep_direction == 'bullish':
            # Long trade - BUY LIMIT
            stop_loss = swept_level.price - (self.SWEEP_BUFFER_PIPS * 0.0001)
            # Target opposite liquidity (BSL above)
            bsl_levels = [l for l in levels if l.level_type == 'BSL' and l.price > limit_entry]
            if bsl_levels:
                take_profit = min(l.price for l in bsl_levels) - (0.0001)  # Just below target
            else:
                take_profit = asian['high']
            action = 'buy'
        else:
            # Short trade - SELL LIMIT
            stop_loss = swept_level.price + (self.SWEEP_BUFFER_PIPS * 0.0001)
            # Target opposite liquidity (SSL below)
            ssl_levels = [l for l in levels if l.level_type == 'SSL' and l.price < limit_entry]
            if ssl_levels:
                take_profit = max(l.price for l in ssl_levels) + (0.0001)  # Just above target
            else:
                take_profit = asian['low']
            action = 'sell'

        # 14. Calculate R:R from limit entry
        risk = abs(limit_entry - stop_loss)
        reward = abs(take_profit - limit_entry)
        r_r_ratio = reward / risk if risk > 0 else 0

        if r_r_ratio < self.MIN_RR_RATIO:
            neutral.reason = f"R:R too low ({r_r_ratio:.2f} < {self.MIN_RR_RATIO})"
            return neutral

        # 15. Calculate confidence based on confluence
        confidence = min(1.0, len(confluence) * 0.2)

        # 16. Calculate order expiry (until end of kill zone)
        expiry_minutes = self.get_kill_zone_expiry_minutes(kill_zone)

        # 17. Build reason string
        reason = f"{kill_zone.title()} sweep + {' + '.join(confluence[1:])}"

        # Mark session as traded
        self._mark_session_traded(symbol, kill_zone)

        logger.info(
            f"[{symbol}] LIMIT ORDER: {action.upper()} LIMIT @ {limit_entry:.5f}\n"
            f"  Asset Type: {asset_type} | Risk Multiplier: {risk_multiplier}x\n"
            f"  Entry Zone: {zone_bottom:.5f}-{zone_top:.5f} ({entry_type.upper()})\n"
            f"  Confluence: {confluence}\n"
            f"  SL: {stop_loss:.5f} | TP: {take_profit:.5f}\n"
            f"  R:R = 1:{r_r_ratio:.1f} | Expiry: {expiry_minutes}min"
        )

        return ICTSignal(
            action=action,
            entry_price=limit_entry,  # LIMIT price, not market
            stop_loss=stop_loss,
            take_profit=take_profit,
            confluence=confluence,
            r_r_ratio=r_r_ratio,
            reason=reason,
            confidence=confidence,
            kill_zone=kill_zone,
            entry_type=entry_type,
            order_type='limit',
            entry_zone_top=zone_top,
            entry_zone_bottom=zone_bottom,
            expiry_minutes=expiry_minutes,
            asset_type=asset_type,
            risk_multiplier=risk_multiplier
        )

    # =========================================================================
    # STATE MANAGEMENT
    # =========================================================================

    def _check_daily_reset(self):
        """Reset daily state at 00:00 UTC."""
        today = date.today()
        if self._last_reset_date != today:
            logger.info("ICT Strategy: Daily reset")
            self._asian_range = {}
            self._swept_levels = {}
            self._pending_entries = {}
            self._session_trades = {}
            self._last_reset_date = today

    def _can_trade_session(self, symbol: str, kill_zone: str) -> bool:
        """Check if we can trade this symbol in this session."""
        if symbol not in self._session_trades:
            self._session_trades[symbol] = {'london': False, 'ny': False}
        return not self._session_trades[symbol].get(kill_zone, False)

    def _mark_session_traded(self, symbol: str, kill_zone: str):
        """Mark that we've traded this symbol in this session."""
        if symbol not in self._session_trades:
            self._session_trades[symbol] = {'london': False, 'ny': False}
        self._session_trades[symbol][kill_zone] = True

    def get_state_summary(self, symbol: str) -> Dict:
        """Get current state summary for a symbol."""
        return {
            'htf_bias': self._htf_bias.get(symbol, 'unknown'),
            'asian_range': self._asian_range.get(symbol),
            'liquidity_levels': len(self._liquidity_levels.get(symbol, [])),
            'swept_levels': len(self._swept_levels.get(symbol, [])),
            'session_trades': self._session_trades.get(symbol, {})
        }
