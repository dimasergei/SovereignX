#!/usr/bin/env python3
"""
ICT STRATEGY ISOLATED BACKTEST
==============================
Pure ICT/TJR Smart Money Concepts - No ML, No Multi-Alpha

Tests the exact entry/exit logic from signals/ict_strategy.py:
- Asian range marking (00:00-05:00 UTC)
- Kill zone filtering (London 08:00-10:00, NY 14:30-16:30 UTC)
- Liquidity sweep detection (BSL/SSL)
- MSS/CHoCH confirmation
- FVG/OB entry zones
- Premium/Discount alignment
- Limit order entries

Pairs: EURUSD, GBPUSD, XAUUSD
Timeframe: M15
Period: 2025 (or available data)

Usage:
    python scripts/backtest_ict_only.py
"""

import os
import sys
import json
from datetime import datetime, time, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 not installed")
    sys.exit(1)

from config import gft_account_3


# =============================================================================
# CONFIGURATION
# =============================================================================

SYMBOLS = ['EURUSD.x', 'GBPUSD.x', 'XAUUSD.x']
TIMEFRAME = mt5.TIMEFRAME_M15
DATA_START = datetime(2025, 1, 1)
DATA_END = datetime(2025, 12, 31)

# ICT Parameters (from config)
ASIAN_START = time(0, 0)
ASIAN_END = time(5, 0)
LONDON_START = time(8, 0)
LONDON_END = time(10, 0)
NY_START = time(14, 30)
NY_END = time(16, 30)

MIN_ASIAN_RANGE_PIPS = 10
MAX_ASIAN_RANGE_PIPS = 50
MIN_RR_RATIO = 2.0
SWEEP_BUFFER_PIPS = 5
FVG_MIN_SIZE_PIPS = 3
SWING_LOOKBACK = 5
DISPLACEMENT_MIN_PIPS = 10

# Costs (spread in pips, pip value in price terms)
COSTS = {
    'EURUSD.x': {'spread': 1.0, 'pip': 0.0001},
    'EURUSD': {'spread': 1.0, 'pip': 0.0001},
    'GBPUSD.x': {'spread': 1.5, 'pip': 0.0001},
    'GBPUSD': {'spread': 1.5, 'pip': 0.0001},
    'XAUUSD.x': {'spread': 3.0, 'pip': 0.1},  # Gold: 1 pip = $0.10, spread ~30 cents
    'XAUUSD': {'spread': 3.0, 'pip': 0.1},
}

# Adjusted parameters for more realistic trading
MIN_ASIAN_RANGE_PIPS_BY_SYMBOL = {
    'EURUSD.x': 10, 'EURUSD': 10,
    'GBPUSD.x': 12, 'GBPUSD': 12,
    'XAUUSD.x': 50, 'XAUUSD': 50,  # Gold needs larger range (50 pips = $5)
}
MAX_ASIAN_RANGE_PIPS_BY_SYMBOL = {
    'EURUSD.x': 50, 'EURUSD': 50,
    'GBPUSD.x': 60, 'GBPUSD': 60,
    'XAUUSD.x': 300, 'XAUUSD': 300,  # Gold can have larger ranges
}
SWEEP_BUFFER_PIPS_BY_SYMBOL = {
    'EURUSD.x': 3, 'EURUSD': 3,
    'GBPUSD.x': 4, 'GBPUSD': 4,
    'XAUUSD.x': 10, 'XAUUSD': 10,  # Larger buffer for gold
}
FVG_MIN_SIZE_PIPS_BY_SYMBOL = {
    'EURUSD.x': 2, 'EURUSD': 2,
    'GBPUSD.x': 2, 'GBPUSD': 2,
    'XAUUSD.x': 10, 'XAUUSD': 10,  # Larger FVG for gold
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SwingPoint:
    price: float
    index: int
    timestamp: datetime
    swing_type: str  # 'high' or 'low'


@dataclass
class LiquidityLevel:
    price: float
    level_type: str  # 'BSL' or 'SSL'
    strength: int
    source: str
    swept: bool = False


@dataclass
class FairValueGap:
    top: float
    bottom: float
    direction: str
    index: int


@dataclass
class Trade:
    timestamp: datetime
    symbol: str
    direction: str  # 'buy' or 'sell'
    entry_price: float
    stop_loss: float
    take_profit: float
    target_rr: float
    outcome: str  # 'TP', 'SL', 'TIMEOUT'
    exit_price: float
    actual_rr: float
    pnl_pips: float
    bars_held: int
    kill_zone: str
    entry_type: str  # 'fvg' or 'ob'
    confluence: List[str] = field(default_factory=list)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def price_to_pips(symbol: str, price_diff: float) -> float:
    """Convert price difference to pips."""
    pip_val = COSTS.get(symbol, COSTS.get(symbol.replace('.x', ''), {})).get('pip', 0.0001)
    return abs(price_diff) / pip_val


def pips_to_price(symbol: str, pips: float) -> float:
    """Convert pips to price."""
    pip_val = COSTS.get(symbol, COSTS.get(symbol.replace('.x', ''), {})).get('pip', 0.0001)
    return pips * pip_val


def get_time_utc(dt) -> time:
    """Extract UTC time from datetime."""
    if hasattr(dt, 'hour'):
        return time(dt.hour, dt.minute)
    return time(0, 0)


def in_time_range(current: time, start: time, end: time) -> bool:
    """Check if time is in range."""
    return start <= current < end


# =============================================================================
# ICT ANALYSIS FUNCTIONS
# =============================================================================

def find_swing_points(df: pd.DataFrame, lookback: int = 5) -> List[SwingPoint]:
    """Find swing highs and lows."""
    swings = []
    half = lookback // 2

    if len(df) < lookback:
        return swings

    highs = df['high'].values
    lows = df['low'].values
    times = df.index

    for i in range(half, len(df) - half):
        is_high = all(highs[i] >= highs[j] for j in range(i - half, i + half + 1) if j != i)
        is_low = all(lows[i] <= lows[j] for j in range(i - half, i + half + 1) if j != i)

        if is_high:
            swings.append(SwingPoint(highs[i], i, times[i], 'high'))
        if is_low:
            swings.append(SwingPoint(lows[i], i, times[i], 'low'))

    return sorted(swings, key=lambda x: x.index)


def get_asian_range(df: pd.DataFrame, date, symbol: str) -> Optional[Dict]:
    """Get Asian session range for a specific date."""
    asian_df = df[
        (df.index.date == date) &
        (df.index.time >= ASIAN_START) &
        (df.index.time < ASIAN_END)
    ]

    if len(asian_df) < 5:
        return None

    asian_high = asian_df['high'].max()
    asian_low = asian_df['low'].min()
    range_pips = price_to_pips(symbol, asian_high - asian_low)

    # Use symbol-specific range limits
    min_range = MIN_ASIAN_RANGE_PIPS_BY_SYMBOL.get(symbol, MIN_ASIAN_RANGE_PIPS)
    max_range = MAX_ASIAN_RANGE_PIPS_BY_SYMBOL.get(symbol, MAX_ASIAN_RANGE_PIPS)

    if range_pips < min_range or range_pips > max_range:
        return None

    return {
        'high': asian_high,
        'low': asian_low,
        'range_pips': range_pips,
        'date': date
    }


def find_liquidity_levels(df: pd.DataFrame, asian_range: Dict, symbol: str) -> List[LiquidityLevel]:
    """Find liquidity levels including Asian range."""
    levels = []

    # Add Asian range levels
    if asian_range:
        levels.append(LiquidityLevel(
            price=asian_range['high'],
            level_type='BSL',
            strength=2,
            source='asian'
        ))
        levels.append(LiquidityLevel(
            price=asian_range['low'],
            level_type='SSL',
            strength=2,
            source='asian'
        ))

    # Find swing points
    swings = find_swing_points(df, SWING_LOOKBACK)
    for swing in swings[-20:]:  # Recent 20 swings
        if swing.swing_type == 'high':
            levels.append(LiquidityLevel(swing.price, 'BSL', 1, 'swing'))
        else:
            levels.append(LiquidityLevel(swing.price, 'SSL', 1, 'swing'))

    return levels


def detect_sweep(df: pd.DataFrame, i: int, levels: List[LiquidityLevel], symbol: str) -> Optional[Dict]:
    """Detect liquidity sweep at bar i."""
    if i < 1:
        return None

    candle = df.iloc[i]
    sweep_buffer = SWEEP_BUFFER_PIPS_BY_SYMBOL.get(symbol, SWEEP_BUFFER_PIPS)
    buffer = pips_to_price(symbol, sweep_buffer)

    for level in levels:
        if level.swept:
            continue

        # BSL sweep (wick above, close below) -> bearish bias
        if level.level_type == 'BSL':
            if candle['high'] > level.price + buffer and candle['close'] < level.price:
                level.swept = True
                return {
                    'level': level,
                    'direction': 'bearish',
                    'sweep_price': candle['high'],  # The actual high that swept
                    'sl_price': candle['high'] + buffer  # SL above sweep high for sells
                }

        # SSL sweep (wick below, close above) -> bullish bias
        elif level.level_type == 'SSL':
            if candle['low'] < level.price - buffer and candle['close'] > level.price:
                level.swept = True
                return {
                    'level': level,
                    'direction': 'bullish',
                    'sweep_price': candle['low'],  # The actual low that swept
                    'sl_price': candle['low'] - buffer  # SL below sweep low for buys
                }

    return None


def check_displacement(df: pd.DataFrame, i: int, direction: str, symbol: str) -> bool:
    """Check for displacement move."""
    if i < 3:
        return False

    recent = df.iloc[i-3:i+1]
    move = abs(recent['close'].iloc[-1] - recent['open'].iloc[0])
    move_pips = price_to_pips(symbol, move)

    if direction == 'bullish':
        bullish_bars = sum(1 for _, r in recent.iterrows() if r['close'] > r['open'])
        return move_pips >= DISPLACEMENT_MIN_PIPS and bullish_bars >= 2
    else:
        bearish_bars = sum(1 for _, r in recent.iterrows() if r['close'] < r['open'])
        return move_pips >= DISPLACEMENT_MIN_PIPS and bearish_bars >= 2


def detect_mss(df: pd.DataFrame, i: int, direction: str, symbol: str) -> bool:
    """Detect Market Structure Shift."""
    if i < 20:
        return False

    recent_df = df.iloc[max(0, i-20):i+1]
    swings = find_swing_points(recent_df, 3)

    recent_highs = [s for s in swings if s.swing_type == 'high'][-3:]
    recent_lows = [s for s in swings if s.swing_type == 'low'][-3:]

    if len(recent_highs) < 2 or len(recent_lows) < 2:
        return False

    current_price = df.iloc[i]['close']

    # Bullish MSS: break above recent lower high with displacement
    if direction == 'bullish':
        if recent_highs[-2].price > recent_highs[-1].price:  # Was making LH
            if current_price > recent_highs[-1].price:
                return check_displacement(df, i, 'bullish', symbol)

    # Bearish MSS: break below recent higher low with displacement
    else:
        if recent_lows[-2].price < recent_lows[-1].price:  # Was making HL
            if current_price < recent_lows[-1].price:
                return check_displacement(df, i, 'bearish', symbol)

    return False


def find_fvg(df: pd.DataFrame, i: int, direction: str, symbol: str) -> Optional[FairValueGap]:
    """Find Fair Value Gap."""
    if i < 5:
        return None

    min_fvg_pips = FVG_MIN_SIZE_PIPS_BY_SYMBOL.get(symbol, FVG_MIN_SIZE_PIPS)

    for j in range(i - 2, max(0, i - 15), -1):
        c1 = df.iloc[j]
        c2 = df.iloc[j + 1]
        c3 = df.iloc[j + 2]

        if direction == 'bullish':
            if c1['high'] < c3['low']:
                gap_pips = price_to_pips(symbol, c3['low'] - c1['high'])
                if gap_pips >= min_fvg_pips:
                    return FairValueGap(c3['low'], c1['high'], 'bullish', j + 1)
        else:
            if c1['low'] > c3['high']:
                gap_pips = price_to_pips(symbol, c1['low'] - c3['high'])
                if gap_pips >= min_fvg_pips:
                    return FairValueGap(c1['low'], c3['high'], 'bearish', j + 1)

    return None


def find_order_block(df: pd.DataFrame, i: int, direction: str, symbol: str) -> Optional[Dict]:
    """Find Order Block."""
    if i < 10:
        return None

    recent = df.iloc[max(0, i-10):i+1]

    if direction == 'bullish':
        for j in range(len(recent) - 3, 0, -1):
            move = recent.iloc[j + 2]['close'] - recent.iloc[j]['open']
            if price_to_pips(symbol, move) > DISPLACEMENT_MIN_PIPS:
                for k in range(j, -1, -1):
                    candle = recent.iloc[k]
                    if candle['close'] < candle['open']:  # Bearish candle
                        return {
                            'top': candle['high'],
                            'bottom': candle['low'],
                            'mid': (candle['high'] + candle['low']) / 2
                        }
                break
    else:
        for j in range(len(recent) - 3, 0, -1):
            move = recent.iloc[j]['open'] - recent.iloc[j + 2]['close']
            if price_to_pips(symbol, move) > DISPLACEMENT_MIN_PIPS:
                for k in range(j, -1, -1):
                    candle = recent.iloc[k]
                    if candle['close'] > candle['open']:  # Bullish candle
                        return {
                            'top': candle['high'],
                            'bottom': candle['low'],
                            'mid': (candle['high'] + candle['low']) / 2
                        }
                break

    return None


# =============================================================================
# TRADE SIMULATION
# =============================================================================

def simulate_limit_order(df: pd.DataFrame, i: int, trade_params: Dict, symbol: str,
                         max_wait_bars: int = 48, max_hold_bars: int = 200) -> Tuple[str, float, int, int]:
    """
    Simulate limit order: wait for fill, then manage trade.

    Returns: (outcome, exit_price, bars_to_fill, bars_held)
    - If order never fills, returns ('EXPIRED', 0, max_wait_bars, 0)
    """
    direction = trade_params['direction']
    limit_price = trade_params['entry_price']
    sl = trade_params['stop_loss']
    tp = trade_params['take_profit']

    spread = pips_to_price(symbol, COSTS.get(symbol, COSTS.get(symbol.replace('.x', ''), {})).get('spread', 2.0))

    filled = False
    fill_bar = i
    actual_entry = limit_price

    # Phase 1: Wait for limit order fill (max 48 bars = 12 hours on M15)
    for j in range(i + 1, min(i + max_wait_bars, len(df))):
        h, l = df.iloc[j]['high'], df.iloc[j]['low']

        # Check if SL hit BEFORE fill (invalidation)
        if direction == 'buy':
            if l <= sl:
                return 'INVALIDATED', 0, j - i, 0
            # Check fill
            if l <= limit_price:
                filled = True
                fill_bar = j
                actual_entry = limit_price + spread / 2
                break
        else:  # sell
            if h >= sl:
                return 'INVALIDATED', 0, j - i, 0
            # Check fill
            if h >= limit_price:
                filled = True
                fill_bar = j
                actual_entry = limit_price - spread / 2
                break

    if not filled:
        return 'EXPIRED', 0, max_wait_bars, 0

    # Phase 2: Manage trade after fill
    for j in range(fill_bar + 1, min(fill_bar + max_hold_bars, len(df))):
        h, l = df.iloc[j]['high'], df.iloc[j]['low']

        if direction == 'buy':
            if l <= sl:
                return 'SL', sl - spread / 2, fill_bar - i, j - fill_bar
            if h >= tp:
                return 'TP', tp - spread / 2, fill_bar - i, j - fill_bar
        else:  # sell
            if h >= sl:
                return 'SL', sl + spread / 2, fill_bar - i, j - fill_bar
            if l <= tp:
                return 'TP', tp + spread / 2, fill_bar - i, j - fill_bar

    # Timeout
    exit_idx = min(fill_bar + max_hold_bars - 1, len(df) - 1)
    exit_price = df.iloc[exit_idx]['close']
    if direction == 'sell':
        exit_price += spread / 2
    else:
        exit_price -= spread / 2
    return 'TIMEOUT', exit_price, fill_bar - i, max_hold_bars


# =============================================================================
# MAIN BACKTEST
# =============================================================================

def connect_mt5() -> bool:
    print("\n[MT5] Connecting...")
    if not mt5.initialize(
        path=gft_account_3.MT5_PATH,
        login=gft_account_3.MT5_LOGIN,
        password=gft_account_3.MT5_PASSWORD,
        server=gft_account_3.MT5_SERVER
    ):
        print(f"[MT5] Failed: {mt5.last_error()}")
        return False
    info = mt5.account_info()
    print(f"[MT5] Connected: {info.login}")
    return True


def find_symbol(base: str) -> Optional[str]:
    """Find valid symbol."""
    for s in [base, base.replace('.x', ''), base.upper(), base.upper().replace('.X', '')]:
        if mt5.symbol_info(s):
            return s
    return None


def get_data(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Get M15 data."""
    rates = mt5.copy_rates_range(symbol, TIMEFRAME, start, end)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    return df


def run_ict_backtest():
    """Run ICT-only backtest."""
    print("=" * 80)
    print("ICT STRATEGY ISOLATED BACKTEST")
    print("Pure Smart Money Concepts - No ML, No Multi-Alpha")
    print("=" * 80)

    if not connect_mt5():
        return

    all_trades: List[Trade] = []
    results_by_symbol = {}

    for base_symbol in SYMBOLS:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue

        mt5.symbol_select(symbol, True)
        print(f"\n{'='*60}")
        print(f"[{symbol}] Loading data...")

        df = get_data(symbol, DATA_START, DATA_END)
        if len(df) < 500:
            # Try with earlier dates if 2025 data insufficient
            df = get_data(symbol, datetime(2024, 1, 1), datetime(2025, 12, 31))

        if len(df) < 500:
            print(f"  Insufficient data: {len(df)} bars")
            continue

        date_range = f"{df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}"
        print(f"  Data: {len(df)} M15 bars ({date_range})")

        symbol_trades = []
        session_traded = {}  # Track: {date_killzone: True}

        dates = sorted(set(df.index.date))

        for current_date in dates:
            weekday = pd.Timestamp(current_date).dayofweek

            # Skip weekends
            if weekday >= 5:
                continue

            # Skip Monday Asian (weekday 0)
            skip_monday_asian = weekday == 0
            skip_friday_ny = weekday == 4

            # Get Asian range for this day
            asian_range = get_asian_range(df, current_date, symbol)
            if asian_range is None:
                continue

            # Get day's data
            day_df = df[df.index.date == current_date]

            # Find liquidity levels
            lookback_df = df[(df.index.date >= current_date - timedelta(days=5)) & (df.index.date <= current_date)]
            levels = find_liquidity_levels(lookback_df, asian_range, symbol)

            # Iterate through bars
            for i, (timestamp, row) in enumerate(day_df.iterrows()):
                current_time = timestamp.time()

                # Determine kill zone
                kill_zone = None
                if in_time_range(current_time, LONDON_START, LONDON_END):
                    if not skip_monday_asian:
                        kill_zone = 'london'
                elif in_time_range(current_time, NY_START, NY_END):
                    if not skip_friday_ny:
                        kill_zone = 'ny'

                if kill_zone is None:
                    continue

                # Check if already traded this session
                session_key = f"{current_date}_{kill_zone}"
                if session_traded.get(session_key):
                    continue

                # Get full index in main df
                full_idx = df.index.get_loc(timestamp)
                if isinstance(full_idx, slice):
                    full_idx = full_idx.start

                # Detect liquidity sweep
                sweep = detect_sweep(df, full_idx, levels, symbol)
                if sweep is None:
                    continue

                direction = sweep['direction']
                swept_level = sweep['level']

                # Check for MSS or displacement confirmation (less strict than pure MSS)
                has_mss = detect_mss(df, full_idx, direction, symbol)
                has_displacement = check_displacement(df, full_idx, direction, symbol)

                if not has_mss and not has_displacement:
                    continue

                confluence = ['SWEEP']
                if has_mss:
                    confluence.append('MSS')
                elif has_displacement:
                    confluence.append('DISPLACEMENT')

                # Find entry zone
                entry_zone = None
                entry_type = None

                fvg = find_fvg(df, full_idx, direction, symbol)
                if fvg:
                    entry_zone = {'top': fvg.top, 'bottom': fvg.bottom, 'mid': (fvg.top + fvg.bottom) / 2}
                    entry_type = 'fvg'
                    confluence.append('FVG')
                else:
                    ob = find_order_block(df, full_idx, direction, symbol)
                    if ob:
                        entry_zone = ob
                        entry_type = 'ob'
                        confluence.append('OB')

                if entry_zone is None:
                    continue

                # Check premium/discount
                eq = (asian_range['high'] + asian_range['low']) / 2
                if direction == 'bullish' and entry_zone['mid'] < eq:
                    confluence.append('DISCOUNT')
                elif direction == 'bearish' and entry_zone['mid'] > eq:
                    confluence.append('PREMIUM')

                # Calculate entry, SL, TP
                # Entry at MID of zone (better fill probability)
                # SL from sweep detection (based on actual sweep candle wick)

                if direction == 'bullish':
                    entry_price = entry_zone['mid']  # Use mid for better fill probability
                    stop_loss = sweep['sl_price']  # Below the sweep low

                    # Target BSL above
                    bsl_targets = [l for l in levels if l.level_type == 'BSL' and l.price > entry_price and not l.swept]
                    if bsl_targets:
                        take_profit = min(l.price for l in bsl_targets)
                    else:
                        take_profit = asian_range['high']

                    action = 'buy'
                else:
                    entry_price = entry_zone['mid']  # Use mid for better fill probability
                    stop_loss = sweep['sl_price']  # Above the sweep high

                    # Target SSL below
                    ssl_targets = [l for l in levels if l.level_type == 'SSL' and l.price < entry_price and not l.swept]
                    if ssl_targets:
                        take_profit = max(l.price for l in ssl_targets)
                    else:
                        take_profit = asian_range['low']

                    action = 'sell'

                # Calculate R:R
                risk = abs(entry_price - stop_loss)
                reward = abs(take_profit - entry_price)

                if risk <= 0:
                    continue

                target_rr = reward / risk

                if target_rr < MIN_RR_RATIO:
                    continue

                # Simulate limit order trade
                trade_params = {
                    'direction': action,
                    'entry_price': entry_price,
                    'stop_loss': stop_loss,
                    'take_profit': take_profit
                }

                outcome, exit_price, bars_to_fill, bars_held = simulate_limit_order(
                    df, full_idx, trade_params, symbol
                )

                # Skip if order expired or was invalidated before fill
                if outcome in ('EXPIRED', 'INVALIDATED'):
                    continue

                # Calculate actual P&L (only for filled trades)
                if action == 'buy':
                    pnl_raw = exit_price - entry_price
                else:
                    pnl_raw = entry_price - exit_price

                pnl_pips = price_to_pips(symbol, pnl_raw)
                actual_rr = pnl_raw / risk if risk > 0 else 0

                trade = Trade(
                    timestamp=timestamp,
                    symbol=symbol,
                    direction=action,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    target_rr=target_rr,
                    outcome=outcome,
                    exit_price=exit_price,
                    actual_rr=actual_rr,
                    pnl_pips=pnl_pips,
                    bars_held=bars_held,
                    kill_zone=kill_zone,
                    entry_type=entry_type,
                    confluence=confluence
                )

                symbol_trades.append(trade)
                all_trades.append(trade)
                session_traded[session_key] = True

        # Symbol summary
        if symbol_trades:
            wins = sum(1 for t in symbol_trades if t.outcome == 'TP')
            losses = sum(1 for t in symbol_trades if t.outcome == 'SL')
            timeouts = sum(1 for t in symbol_trades if t.outcome == 'TIMEOUT')

            win_rate = wins / len(symbol_trades) * 100 if symbol_trades else 0

            total_wins = sum(t.pnl_pips for t in symbol_trades if t.outcome == 'TP')
            total_losses = abs(sum(t.pnl_pips for t in symbol_trades if t.outcome == 'SL'))
            profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')

            avg_winner = np.mean([t.actual_rr for t in symbol_trades if t.outcome == 'TP']) if wins > 0 else 0
            avg_loser = np.mean([t.actual_rr for t in symbol_trades if t.outcome == 'SL']) if losses > 0 else 0

            avg_rr_achieved = np.mean([t.actual_rr for t in symbol_trades])
            total_r = sum(t.actual_rr for t in symbol_trades)

            results_by_symbol[symbol] = {
                'total_trades': len(symbol_trades),
                'wins': wins,
                'losses': losses,
                'timeouts': timeouts,
                'win_rate': round(win_rate, 1),
                'profit_factor': round(profit_factor, 2),
                'avg_rr_achieved': round(avg_rr_achieved, 2),
                'avg_winner_r': round(avg_winner, 2),
                'avg_loser_r': round(avg_loser, 2),
                'total_r': round(total_r, 2),
                'total_pips': round(sum(t.pnl_pips for t in symbol_trades), 1),
            }

            print(f"\n  [RESULTS] {symbol}")
            print(f"    Trades: {len(symbol_trades)} (W:{wins} L:{losses} T:{timeouts})")
            print(f"    Win Rate: {win_rate:.1f}%")
            print(f"    Profit Factor: {profit_factor:.2f}")
            print(f"    Avg R:R Achieved: {avg_rr_achieved:.2f}")
            print(f"    Total R: {total_r:+.2f}")
        else:
            print(f"  No trades generated for {symbol}")
            results_by_symbol[symbol] = {'total_trades': 0}

    mt5.shutdown()

    # ==========================================================================
    # FINAL REPORT
    # ==========================================================================

    print("\n" + "=" * 80)
    print("ICT STRATEGY ISOLATED BACKTEST - FINAL RESULTS")
    print("=" * 80)

    if all_trades:
        total_trades = len(all_trades)
        total_wins = sum(1 for t in all_trades if t.outcome == 'TP')
        total_losses = sum(1 for t in all_trades if t.outcome == 'SL')
        total_timeouts = sum(1 for t in all_trades if t.outcome == 'TIMEOUT')

        overall_win_rate = total_wins / total_trades * 100

        win_pips = sum(t.pnl_pips for t in all_trades if t.outcome == 'TP')
        loss_pips = abs(sum(t.pnl_pips for t in all_trades if t.outcome == 'SL'))
        overall_pf = win_pips / loss_pips if loss_pips > 0 else float('inf')

        overall_avg_rr = np.mean([t.actual_rr for t in all_trades])
        overall_total_r = sum(t.actual_rr for t in all_trades)
        overall_total_pips = sum(t.pnl_pips for t in all_trades)

        # Kill zone breakdown
        london_trades = [t for t in all_trades if t.kill_zone == 'london']
        ny_trades = [t for t in all_trades if t.kill_zone == 'ny']

        london_wr = sum(1 for t in london_trades if t.outcome == 'TP') / len(london_trades) * 100 if london_trades else 0
        ny_wr = sum(1 for t in ny_trades if t.outcome == 'TP') / len(ny_trades) * 100 if ny_trades else 0

        # Entry type breakdown
        fvg_trades = [t for t in all_trades if t.entry_type == 'fvg']
        ob_trades = [t for t in all_trades if t.entry_type == 'ob']

        fvg_wr = sum(1 for t in fvg_trades if t.outcome == 'TP') / len(fvg_trades) * 100 if fvg_trades else 0
        ob_wr = sum(1 for t in ob_trades if t.outcome == 'TP') / len(ob_trades) * 100 if ob_trades else 0

        print(f"\n{'METRIC':<25} {'VALUE':>15}")
        print("-" * 42)
        print(f"{'Total Trades':<25} {total_trades:>15}")
        print(f"{'Wins':<25} {total_wins:>15}")
        print(f"{'Losses':<25} {total_losses:>15}")
        print(f"{'Timeouts':<25} {total_timeouts:>15}")
        print(f"{'Win Rate':<25} {overall_win_rate:>14.1f}%")
        print(f"{'Profit Factor':<25} {overall_pf:>15.2f}")
        print(f"{'Avg R:R Achieved':<25} {overall_avg_rr:>15.2f}")
        print(f"{'Total R':<25} {overall_total_r:>+14.2f}R")
        print(f"{'Total Pips':<25} {overall_total_pips:>+14.1f}")

        print(f"\n{'KILL ZONE BREAKDOWN':<25}")
        print("-" * 42)
        print(f"{'London Trades':<25} {len(london_trades):>15}")
        print(f"{'London Win Rate':<25} {london_wr:>14.1f}%")
        print(f"{'NY Trades':<25} {len(ny_trades):>15}")
        print(f"{'NY Win Rate':<25} {ny_wr:>14.1f}%")

        print(f"\n{'ENTRY TYPE BREAKDOWN':<25}")
        print("-" * 42)
        print(f"{'FVG Entries':<25} {len(fvg_trades):>15}")
        print(f"{'FVG Win Rate':<25} {fvg_wr:>14.1f}%")
        print(f"{'OB Entries':<25} {len(ob_trades):>15}")
        print(f"{'OB Win Rate':<25} {ob_wr:>14.1f}%")

        print(f"\n{'SYMBOL BREAKDOWN':<25}")
        print("-" * 42)
        for sym, res in results_by_symbol.items():
            if res['total_trades'] > 0:
                print(f"  {sym}: {res['total_trades']} trades, {res['win_rate']}% WR, PF={res['profit_factor']}, {res['total_r']:+.2f}R")

        # Sample trades
        print(f"\n{'SAMPLE TRADES (First 10)':<25}")
        print("-" * 100)
        print(f"{'Date':<20} {'Symbol':<12} {'Dir':<6} {'Entry':>10} {'SL':>10} {'TP':>10} {'Exit':>10} {'Result':<8} {'R:R':>6}")
        print("-" * 100)
        for t in all_trades[:10]:
            print(f"{str(t.timestamp)[:19]:<20} {t.symbol:<12} {t.direction:<6} {t.entry_price:>10.5f} {t.stop_loss:>10.5f} {t.take_profit:>10.5f} {t.exit_price:>10.5f} {t.outcome:<8} {t.actual_rr:>+5.2f}R")

        # Save results
        results = {
            'strategy': 'ICT Pure',
            'date_run': datetime.now().isoformat(),
            'symbols': SYMBOLS,
            'timeframe': 'M15',
            'summary': {
                'total_trades': total_trades,
                'wins': total_wins,
                'losses': total_losses,
                'timeouts': total_timeouts,
                'win_rate': round(overall_win_rate, 1),
                'profit_factor': round(overall_pf, 2),
                'avg_rr_achieved': round(overall_avg_rr, 2),
                'total_r': round(overall_total_r, 2),
                'total_pips': round(overall_total_pips, 1),
            },
            'by_kill_zone': {
                'london': {'trades': len(london_trades), 'win_rate': round(london_wr, 1)},
                'ny': {'trades': len(ny_trades), 'win_rate': round(ny_wr, 1)},
            },
            'by_entry_type': {
                'fvg': {'trades': len(fvg_trades), 'win_rate': round(fvg_wr, 1)},
                'ob': {'trades': len(ob_trades), 'win_rate': round(ob_wr, 1)},
            },
            'by_symbol': results_by_symbol,
            'trades': [
                {
                    'timestamp': str(t.timestamp),
                    'symbol': t.symbol,
                    'direction': t.direction,
                    'entry': t.entry_price,
                    'sl': t.stop_loss,
                    'tp': t.take_profit,
                    'exit': t.exit_price,
                    'outcome': t.outcome,
                    'rr_achieved': round(t.actual_rr, 2),
                    'pips': round(t.pnl_pips, 1),
                    'kill_zone': t.kill_zone,
                    'entry_type': t.entry_type,
                    'confluence': t.confluence,
                }
                for t in all_trades
            ]
        }

        os.makedirs('backtest_results', exist_ok=True)
        output_file = f'backtest_results/ict_pure_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n[OUTPUT] Results saved to: {output_file}")

    else:
        print("\nNo trades generated. Possible reasons:")
        print("- No valid Asian range (10-50 pips)")
        print("- No liquidity sweeps during kill zones")
        print("- No MSS confirmation after sweep")
        print("- No valid FVG/OB entry zones")
        print("- R:R below minimum 2.0")

    print("\n" + "=" * 80)
    print("BACKTEST COMPLETE")
    print("=" * 80)

    return all_trades, results_by_symbol


if __name__ == "__main__":
    run_ict_backtest()
