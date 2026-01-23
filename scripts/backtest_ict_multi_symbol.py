#!/usr/bin/env python3
"""
ICT STRATEGY MULTI-SYMBOL BACKTEST
==================================
Comprehensive backtest across 21 symbols with full statistics and analysis.

Symbol Categories:
- Forex Majors (8): EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, NZDUSD, EURGBP
- Forex Crosses (4): EURJPY, GBPJPY, AUDJPY, CADJPY
- Commodities (3): XAUUSD, XAGUSD, USOIL
- Indices (4): US30, NAS100, SPX500, US2000
- Crypto (2): BTCUSD, ETHUSD

Output:
- Per-symbol statistics
- Rankings (Top 5 by PF, Win Rate, Bottom 5)
- Correlation matrix
- Aggregate stats
- Recommendations

Usage:
    python scripts/backtest_ict_multi_symbol.py
"""

import os
import sys
import json
from datetime import datetime, time, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 not installed")
    sys.exit(1)

from config import gft_account_2


# =============================================================================
# CONFIGURATION - ALL 21 SYMBOLS
# =============================================================================

# Symbol variations to try (broker-specific suffixes)
SYMBOL_VARIANTS = {
    # Forex Majors
    'EURUSD': ['EURUSD.x', 'EURUSD', 'EURUSDm', 'EURUSD.'],
    'GBPUSD': ['GBPUSD.x', 'GBPUSD', 'GBPUSDm', 'GBPUSD.'],
    'USDJPY': ['USDJPY.x', 'USDJPY', 'USDJPYm', 'USDJPY.'],
    'AUDUSD': ['AUDUSD.x', 'AUDUSD', 'AUDUSDm', 'AUDUSD.'],
    'USDCAD': ['USDCAD.x', 'USDCAD', 'USDCADm', 'USDCAD.'],
    'USDCHF': ['USDCHF.x', 'USDCHF', 'USDCHFm', 'USDCHF.'],
    'NZDUSD': ['NZDUSD.x', 'NZDUSD', 'NZDUSDm', 'NZDUSD.'],
    'EURGBP': ['EURGBP.x', 'EURGBP', 'EURGBPm', 'EURGBP.'],
    # Forex Crosses
    'EURJPY': ['EURJPY.x', 'EURJPY', 'EURJPYm', 'EURJPY.'],
    'GBPJPY': ['GBPJPY.x', 'GBPJPY', 'GBPJPYm', 'GBPJPY.'],
    'AUDJPY': ['AUDJPY.x', 'AUDJPY', 'AUDJPYm', 'AUDJPY.'],
    'CADJPY': ['CADJPY.x', 'CADJPY', 'CADJPYm', 'CADJPY.'],
    # Commodities
    'XAUUSD': ['XAUUSD.x', 'XAUUSD', 'XAUUSDm', 'GOLD', 'GOLD.x'],
    'XAGUSD': ['XAGUSD.x', 'XAGUSD', 'XAGUSDm', 'SILVER', 'SILVER.x'],
    'USOIL': ['USOIL.x', 'USOIL', 'WTI', 'WTI.x', 'USOUSD', 'USOUSD.x', 'XTIUSD', 'XTIUSD.x', 'UKOIL.x', 'CL'],
    # Indices
    'US30': ['US30.x', 'US30', 'DJ30', 'DJ30.x', 'DOW30', 'DOW30.x', 'US30Cash', 'US30.cash'],
    'NAS100': ['NAS100.x', 'NAS100', 'USTEC', 'USTEC.x', 'NDX100', 'US100', 'US100.x', 'NAS100Cash'],
    'SPX500': ['SPX500.x', 'SPX500', 'SP500', 'SP500.x', 'US500', 'US500.x', 'SPX500Cash'],
    'US2000': ['US2000.x', 'US2000', 'RUSSELL', 'RUSSELL.x', 'RUS2000', 'RUS2000.x', 'US2000Cash'],
    # Crypto
    'BTCUSD': ['BTCUSD.x', 'BTCUSD', 'BTCUSDm', 'BITCOIN', 'BTC/USD'],
    'ETHUSD': ['ETHUSD.x', 'ETHUSD', 'ETHUSDm', 'ETHEREUM', 'ETH/USD'],
}

TIMEFRAME = mt5.TIMEFRAME_M15

# Test period - 3 years
DATA_START = datetime(2023, 1, 1)
DATA_END = datetime(2025, 12, 31)

# ICT Parameters
ASIAN_START = time(0, 0)
ASIAN_END = time(5, 0)
LONDON_START = time(8, 0)
LONDON_END = time(10, 0)
NY_START = time(14, 30)
NY_END = time(16, 30)

MIN_RR_RATIO = 2.0
SWING_LOOKBACK = 5
DISPLACEMENT_MIN_PIPS = 10

# Skip rules - DISABLED to match backtest requirements
SKIP_MONDAY_ASIAN = False
SKIP_FRIDAY_NY = False

# =============================================================================
# SYMBOL-SPECIFIC CONFIGURATIONS
# =============================================================================

SYMBOL_CONFIG = {
    # Forex Majors (pip = 0.0001 for most, 0.01 for JPY pairs)
    'EURUSD': {'pip': 0.0001, 'spread': 1.0, 'min_asian': 10, 'max_asian': 50, 'sweep_buffer': 3, 'fvg_min': 2, 'disp_min': 10, 'category': 'forex_major'},
    'GBPUSD': {'pip': 0.0001, 'spread': 1.5, 'min_asian': 12, 'max_asian': 60, 'sweep_buffer': 4, 'fvg_min': 2, 'disp_min': 12, 'category': 'forex_major'},
    'USDJPY': {'pip': 0.01, 'spread': 1.5, 'min_asian': 10, 'max_asian': 60, 'sweep_buffer': 5, 'fvg_min': 3, 'disp_min': 15, 'category': 'forex_major'},
    'AUDUSD': {'pip': 0.0001, 'spread': 1.5, 'min_asian': 8, 'max_asian': 45, 'sweep_buffer': 3, 'fvg_min': 2, 'disp_min': 10, 'category': 'forex_major'},
    'USDCAD': {'pip': 0.0001, 'spread': 1.5, 'min_asian': 8, 'max_asian': 45, 'sweep_buffer': 3, 'fvg_min': 2, 'disp_min': 10, 'category': 'forex_major'},
    'USDCHF': {'pip': 0.0001, 'spread': 1.5, 'min_asian': 8, 'max_asian': 45, 'sweep_buffer': 3, 'fvg_min': 2, 'disp_min': 10, 'category': 'forex_major'},
    'NZDUSD': {'pip': 0.0001, 'spread': 2.0, 'min_asian': 8, 'max_asian': 40, 'sweep_buffer': 3, 'fvg_min': 2, 'disp_min': 10, 'category': 'forex_major'},
    'EURGBP': {'pip': 0.0001, 'spread': 1.5, 'min_asian': 6, 'max_asian': 35, 'sweep_buffer': 2, 'fvg_min': 1, 'disp_min': 8, 'category': 'forex_major'},

    # Forex Crosses (JPY pairs)
    'EURJPY': {'pip': 0.01, 'spread': 2.0, 'min_asian': 15, 'max_asian': 80, 'sweep_buffer': 6, 'fvg_min': 4, 'disp_min': 20, 'category': 'forex_cross'},
    'GBPJPY': {'pip': 0.01, 'spread': 2.5, 'min_asian': 20, 'max_asian': 100, 'sweep_buffer': 8, 'fvg_min': 5, 'disp_min': 25, 'category': 'forex_cross'},
    'AUDJPY': {'pip': 0.01, 'spread': 2.0, 'min_asian': 12, 'max_asian': 70, 'sweep_buffer': 5, 'fvg_min': 3, 'disp_min': 15, 'category': 'forex_cross'},
    'CADJPY': {'pip': 0.01, 'spread': 2.0, 'min_asian': 12, 'max_asian': 70, 'sweep_buffer': 5, 'fvg_min': 3, 'disp_min': 15, 'category': 'forex_cross'},

    # Commodities
    'XAUUSD': {'pip': 0.1, 'spread': 3.0, 'min_asian': 50, 'max_asian': 300, 'sweep_buffer': 10, 'fvg_min': 10, 'disp_min': 30, 'category': 'commodity'},
    'XAGUSD': {'pip': 0.01, 'spread': 3.0, 'min_asian': 10, 'max_asian': 60, 'sweep_buffer': 5, 'fvg_min': 3, 'disp_min': 15, 'category': 'commodity'},
    'USOIL': {'pip': 0.01, 'spread': 4.0, 'min_asian': 20, 'max_asian': 150, 'sweep_buffer': 8, 'fvg_min': 5, 'disp_min': 25, 'category': 'commodity'},

    # Indices (pip value varies significantly)
    'US30': {'pip': 1.0, 'spread': 3.0, 'min_asian': 50, 'max_asian': 400, 'sweep_buffer': 20, 'fvg_min': 15, 'disp_min': 50, 'category': 'index'},
    'NAS100': {'pip': 1.0, 'spread': 2.0, 'min_asian': 30, 'max_asian': 250, 'sweep_buffer': 15, 'fvg_min': 10, 'disp_min': 40, 'category': 'index'},
    'SPX500': {'pip': 0.1, 'spread': 1.0, 'min_asian': 50, 'max_asian': 300, 'sweep_buffer': 15, 'fvg_min': 10, 'disp_min': 30, 'category': 'index'},
    'US2000': {'pip': 0.1, 'spread': 2.0, 'min_asian': 30, 'max_asian': 200, 'sweep_buffer': 10, 'fvg_min': 8, 'disp_min': 25, 'category': 'index'},

    # Crypto (high volatility)
    'BTCUSD': {'pip': 1.0, 'spread': 30.0, 'min_asian': 200, 'max_asian': 2000, 'sweep_buffer': 100, 'fvg_min': 50, 'disp_min': 200, 'category': 'crypto'},
    'ETHUSD': {'pip': 0.1, 'spread': 2.0, 'min_asian': 15, 'max_asian': 150, 'sweep_buffer': 8, 'fvg_min': 5, 'disp_min': 20, 'category': 'crypto'},
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SwingPoint:
    price: float
    index: int
    timestamp: datetime
    swing_type: str


@dataclass
class LiquidityLevel:
    price: float
    level_type: str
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
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    target_rr: float
    outcome: str
    exit_price: float
    actual_rr: float
    pnl_pips: float
    bars_held: int
    kill_zone: str
    entry_type: str
    confluence: List[str] = field(default_factory=list)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_symbol_config(symbol: str) -> Dict:
    """Get config for a symbol, handling broker suffixes."""
    # Strip common suffixes
    base = symbol.replace('.x', '').replace('m', '').replace('.', '').replace('/', '').upper()

    # Try exact match first
    if base in SYMBOL_CONFIG:
        return SYMBOL_CONFIG[base]

    # Try partial matches
    for key in SYMBOL_CONFIG:
        if key in base or base in key:
            return SYMBOL_CONFIG[key]

    # Default config for unknown symbols
    return {'pip': 0.0001, 'spread': 2.0, 'min_asian': 10, 'max_asian': 50, 'sweep_buffer': 3, 'fvg_min': 2, 'disp_min': 10, 'category': 'unknown'}


def price_to_pips(symbol: str, price_diff: float) -> float:
    config = get_symbol_config(symbol)
    return abs(price_diff) / config['pip']


def pips_to_price(symbol: str, pips: float) -> float:
    config = get_symbol_config(symbol)
    return pips * config['pip']


def in_time_range(current: time, start: time, end: time) -> bool:
    return start <= current < end


# =============================================================================
# ICT ANALYSIS FUNCTIONS
# =============================================================================

def find_swing_points(df: pd.DataFrame, lookback: int = 5) -> List[SwingPoint]:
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
    config = get_symbol_config(symbol)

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

    if range_pips < config['min_asian'] or range_pips > config['max_asian']:
        return None

    return {'high': asian_high, 'low': asian_low, 'range_pips': range_pips, 'date': date}


def find_liquidity_levels(df: pd.DataFrame, asian_range: Dict, symbol: str) -> List[LiquidityLevel]:
    levels = []

    if asian_range:
        levels.append(LiquidityLevel(asian_range['high'], 'BSL', 2, 'asian'))
        levels.append(LiquidityLevel(asian_range['low'], 'SSL', 2, 'asian'))

    swings = find_swing_points(df, SWING_LOOKBACK)
    for swing in swings[-20:]:
        if swing.swing_type == 'high':
            levels.append(LiquidityLevel(swing.price, 'BSL', 1, 'swing'))
        else:
            levels.append(LiquidityLevel(swing.price, 'SSL', 1, 'swing'))

    return levels


def detect_sweep(df: pd.DataFrame, i: int, levels: List[LiquidityLevel], symbol: str) -> Optional[Dict]:
    if i < 1:
        return None

    config = get_symbol_config(symbol)
    candle = df.iloc[i]
    buffer = pips_to_price(symbol, config['sweep_buffer'])

    for level in levels:
        if level.swept:
            continue

        if level.level_type == 'BSL':
            if candle['high'] > level.price + buffer and candle['close'] < level.price:
                level.swept = True
                return {
                    'level': level,
                    'direction': 'bearish',
                    'sweep_price': candle['high'],
                    'sl_price': candle['high'] + buffer
                }

        elif level.level_type == 'SSL':
            if candle['low'] < level.price - buffer and candle['close'] > level.price:
                level.swept = True
                return {
                    'level': level,
                    'direction': 'bullish',
                    'sweep_price': candle['low'],
                    'sl_price': candle['low'] - buffer
                }

    return None


def check_displacement(df: pd.DataFrame, i: int, direction: str, symbol: str) -> bool:
    if i < 3:
        return False

    config = get_symbol_config(symbol)
    recent = df.iloc[i-3:i+1]
    move = abs(recent['close'].iloc[-1] - recent['open'].iloc[0])
    move_pips = price_to_pips(symbol, move)

    if direction == 'bullish':
        bullish_bars = sum(1 for _, r in recent.iterrows() if r['close'] > r['open'])
        return move_pips >= config['disp_min'] and bullish_bars >= 2
    else:
        bearish_bars = sum(1 for _, r in recent.iterrows() if r['close'] < r['open'])
        return move_pips >= config['disp_min'] and bearish_bars >= 2


def detect_mss(df: pd.DataFrame, i: int, direction: str, symbol: str) -> bool:
    if i < 20:
        return False

    recent_df = df.iloc[max(0, i-20):i+1]
    swings = find_swing_points(recent_df, 3)

    recent_highs = [s for s in swings if s.swing_type == 'high'][-3:]
    recent_lows = [s for s in swings if s.swing_type == 'low'][-3:]

    if len(recent_highs) < 2 or len(recent_lows) < 2:
        return False

    current_price = df.iloc[i]['close']

    if direction == 'bullish':
        if recent_highs[-2].price > recent_highs[-1].price:
            if current_price > recent_highs[-1].price:
                return check_displacement(df, i, 'bullish', symbol)
    else:
        if recent_lows[-2].price < recent_lows[-1].price:
            if current_price < recent_lows[-1].price:
                return check_displacement(df, i, 'bearish', symbol)

    return False


def find_fvg(df: pd.DataFrame, i: int, direction: str, symbol: str) -> Optional[FairValueGap]:
    if i < 5:
        return None

    config = get_symbol_config(symbol)

    for j in range(i - 2, max(0, i - 15), -1):
        c1 = df.iloc[j]
        c3 = df.iloc[j + 2]

        if direction == 'bullish':
            if c1['high'] < c3['low']:
                gap_pips = price_to_pips(symbol, c3['low'] - c1['high'])
                if gap_pips >= config['fvg_min']:
                    return FairValueGap(c3['low'], c1['high'], 'bullish', j + 1)
        else:
            if c1['low'] > c3['high']:
                gap_pips = price_to_pips(symbol, c1['low'] - c3['high'])
                if gap_pips >= config['fvg_min']:
                    return FairValueGap(c1['low'], c3['high'], 'bearish', j + 1)

    return None


def find_order_block(df: pd.DataFrame, i: int, direction: str, symbol: str) -> Optional[Dict]:
    if i < 10:
        return None

    config = get_symbol_config(symbol)
    recent = df.iloc[max(0, i-10):i+1]

    if direction == 'bullish':
        for j in range(len(recent) - 3, 0, -1):
            move = recent.iloc[j + 2]['close'] - recent.iloc[j]['open']
            if price_to_pips(symbol, move) > config['disp_min']:
                for k in range(j, -1, -1):
                    candle = recent.iloc[k]
                    if candle['close'] < candle['open']:
                        return {'top': candle['high'], 'bottom': candle['low'],
                                'mid': (candle['high'] + candle['low']) / 2}
                break
    else:
        for j in range(len(recent) - 3, 0, -1):
            move = recent.iloc[j]['open'] - recent.iloc[j + 2]['close']
            if price_to_pips(symbol, move) > config['disp_min']:
                for k in range(j, -1, -1):
                    candle = recent.iloc[k]
                    if candle['close'] > candle['open']:
                        return {'top': candle['high'], 'bottom': candle['low'],
                                'mid': (candle['high'] + candle['low']) / 2}
                break

    return None


def simulate_limit_order(df: pd.DataFrame, i: int, trade_params: Dict, symbol: str,
                         max_wait_bars: int = 48, max_hold_bars: int = 200) -> Tuple[str, float, int, int]:
    config = get_symbol_config(symbol)
    direction = trade_params['direction']
    limit_price = trade_params['entry_price']
    sl = trade_params['stop_loss']
    tp = trade_params['take_profit']

    spread = pips_to_price(symbol, config['spread'])

    filled = False
    fill_bar = i

    for j in range(i + 1, min(i + max_wait_bars, len(df))):
        h, l = df.iloc[j]['high'], df.iloc[j]['low']

        if direction == 'buy':
            if l <= sl:
                return 'INVALIDATED', 0, j - i, 0
            if l <= limit_price:
                filled = True
                fill_bar = j
                break
        else:
            if h >= sl:
                return 'INVALIDATED', 0, j - i, 0
            if h >= limit_price:
                filled = True
                fill_bar = j
                break

    if not filled:
        return 'EXPIRED', 0, max_wait_bars, 0

    for j in range(fill_bar + 1, min(fill_bar + max_hold_bars, len(df))):
        h, l = df.iloc[j]['high'], df.iloc[j]['low']

        if direction == 'buy':
            if l <= sl:
                return 'SL', sl - spread / 2, fill_bar - i, j - fill_bar
            if h >= tp:
                return 'TP', tp - spread / 2, fill_bar - i, j - fill_bar
        else:
            if h >= sl:
                return 'SL', sl + spread / 2, fill_bar - i, j - fill_bar
            if l <= tp:
                return 'TP', tp + spread / 2, fill_bar - i, j - fill_bar

    exit_idx = min(fill_bar + max_hold_bars - 1, len(df) - 1)
    exit_price = df.iloc[exit_idx]['close']
    return 'TIMEOUT', exit_price, fill_bar - i, max_hold_bars


# =============================================================================
# BACKTEST ENGINE
# =============================================================================

def run_backtest_symbol(df: pd.DataFrame, symbol: str) -> Tuple[List[Trade], Dict]:
    """Run backtest for a single symbol."""
    trades = []
    session_traded = {}
    daily_pnl = {}  # For drawdown calculation

    dates = sorted(set(df.index.date))

    for current_date in dates:
        weekday = pd.Timestamp(current_date).dayofweek
        if weekday >= 5:
            continue

        # Skip rules - DISABLED per requirements
        skip_monday_asian = SKIP_MONDAY_ASIAN and weekday == 0
        skip_friday_ny = SKIP_FRIDAY_NY and weekday == 4

        asian_range = get_asian_range(df, current_date, symbol)
        if asian_range is None:
            continue

        day_df = df[df.index.date == current_date]
        lookback_df = df[(df.index.date >= current_date - timedelta(days=5)) & (df.index.date <= current_date)]
        levels = find_liquidity_levels(lookback_df, asian_range, symbol)

        for i, (timestamp, row) in enumerate(day_df.iterrows()):
            current_time = timestamp.time()

            kill_zone = None
            if in_time_range(current_time, LONDON_START, LONDON_END):
                if not skip_monday_asian:
                    kill_zone = 'london'
            elif in_time_range(current_time, NY_START, NY_END):
                if not skip_friday_ny:
                    kill_zone = 'ny'

            if kill_zone is None:
                continue

            session_key = f"{current_date}_{kill_zone}"
            if session_traded.get(session_key):
                continue

            full_idx = df.index.get_loc(timestamp)
            if isinstance(full_idx, slice):
                full_idx = full_idx.start

            sweep = detect_sweep(df, full_idx, levels, symbol)
            if sweep is None:
                continue

            direction = sweep['direction']

            has_mss = detect_mss(df, full_idx, direction, symbol)
            has_displacement = check_displacement(df, full_idx, direction, symbol)

            if not has_mss and not has_displacement:
                continue

            confluence = ['SWEEP']
            if has_mss:
                confluence.append('MSS')
            elif has_displacement:
                confluence.append('DISPLACEMENT')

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

            eq = (asian_range['high'] + asian_range['low']) / 2
            if direction == 'bullish' and entry_zone['mid'] < eq:
                confluence.append('DISCOUNT')
            elif direction == 'bearish' and entry_zone['mid'] > eq:
                confluence.append('PREMIUM')

            if direction == 'bullish':
                entry_price = entry_zone['mid']
                stop_loss = sweep['sl_price']
                bsl_targets = [l for l in levels if l.level_type == 'BSL' and l.price > entry_price and not l.swept]
                take_profit = min(l.price for l in bsl_targets) if bsl_targets else asian_range['high']
                action = 'buy'
            else:
                entry_price = entry_zone['mid']
                stop_loss = sweep['sl_price']
                ssl_targets = [l for l in levels if l.level_type == 'SSL' and l.price < entry_price and not l.swept]
                take_profit = max(l.price for l in ssl_targets) if ssl_targets else asian_range['low']
                action = 'sell'

            risk = abs(entry_price - stop_loss)
            reward = abs(take_profit - entry_price)

            if risk <= 0:
                continue

            target_rr = reward / risk
            if target_rr < MIN_RR_RATIO:
                continue

            trade_params = {
                'direction': action,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'take_profit': take_profit
            }

            outcome, exit_price, bars_to_fill, bars_held = simulate_limit_order(df, full_idx, trade_params, symbol)

            if outcome in ('EXPIRED', 'INVALIDATED'):
                continue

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

            trades.append(trade)
            session_traded[session_key] = True

            # Track daily P&L for drawdown
            date_str = str(current_date)
            if date_str not in daily_pnl:
                daily_pnl[date_str] = 0
            daily_pnl[date_str] += actual_rr

    return trades, daily_pnl


def calculate_stats(trades: List[Trade]) -> Dict:
    """Calculate comprehensive statistics for a set of trades."""
    if not trades:
        return {
            'trades': 0, 'wins': 0, 'losses': 0, 'timeouts': 0,
            'win_rate': 0, 'profit_factor': 0, 'total_r': 0,
            'avg_r_trade': 0, 'max_dd_r': 0, 'sharpe': 0
        }

    wins = sum(1 for t in trades if t.outcome == 'TP')
    losses = sum(1 for t in trades if t.outcome == 'SL')
    timeouts = sum(1 for t in trades if t.outcome == 'TIMEOUT')

    win_rate = wins / len(trades) * 100 if trades else 0

    win_r = sum(t.actual_rr for t in trades if t.outcome == 'TP')
    loss_r = abs(sum(t.actual_rr for t in trades if t.outcome == 'SL'))
    profit_factor = win_r / loss_r if loss_r > 0 else float('inf') if win_r > 0 else 0

    total_r = sum(t.actual_rr for t in trades)
    avg_r_trade = total_r / len(trades) if trades else 0

    # Calculate drawdown
    equity_curve = []
    running_equity = 0
    for t in sorted(trades, key=lambda x: x.timestamp):
        running_equity += t.actual_rr
        equity_curve.append(running_equity)

    max_dd = 0
    peak = 0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd

    # Calculate Sharpe (using R values as returns)
    returns = [t.actual_rr for t in trades]
    if len(returns) > 1 and np.std(returns) > 0:
        sharpe = (np.mean(returns) / np.std(returns)) * np.sqrt(252)  # Annualized
    else:
        sharpe = 0

    return {
        'trades': len(trades),
        'wins': wins,
        'losses': losses,
        'timeouts': timeouts,
        'win_rate': round(win_rate, 1),
        'profit_factor': round(profit_factor, 2),
        'total_r': round(total_r, 2),
        'avg_r_trade': round(avg_r_trade, 3),
        'max_dd_r': round(max_dd, 2),
        'sharpe': round(sharpe, 2)
    }


def calculate_correlation_matrix(trades_by_symbol: Dict[str, List[Trade]]) -> pd.DataFrame:
    """Calculate correlation matrix between symbol returns."""
    # Build daily returns for each symbol
    all_dates = set()
    symbol_daily_returns = {}

    for symbol, trades in trades_by_symbol.items():
        if not trades:
            continue
        daily_r = defaultdict(float)
        for t in trades:
            date_str = t.timestamp.strftime('%Y-%m-%d')
            daily_r[date_str] += t.actual_rr
            all_dates.add(date_str)
        symbol_daily_returns[symbol] = daily_r

    if len(symbol_daily_returns) < 2:
        return pd.DataFrame()

    # Create DataFrame with all dates
    all_dates = sorted(all_dates)
    data = {}
    for symbol, daily_r in symbol_daily_returns.items():
        data[symbol] = [daily_r.get(d, 0) for d in all_dates]

    df = pd.DataFrame(data, index=all_dates)

    # Only include symbols with enough data
    valid_symbols = [s for s in df.columns if df[s].abs().sum() > 0]
    if len(valid_symbols) < 2:
        return pd.DataFrame()

    return df[valid_symbols].corr()


# =============================================================================
# MT5 CONNECTION
# =============================================================================

def connect_mt5() -> bool:
    print("\n[MT5] Connecting...")
    if not mt5.initialize(
        path=gft_account_2.MT5_PATH,
        login=gft_account_2.MT5_LOGIN,
        password=gft_account_2.MT5_PASSWORD,
        server=gft_account_2.MT5_SERVER
    ):
        print(f"[MT5] Failed: {mt5.last_error()}")
        return False
    info = mt5.account_info()
    print(f"[MT5] Connected: {info.login}")
    return True


def find_symbol(base: str) -> Optional[str]:
    """Find valid symbol from variants."""
    variants = SYMBOL_VARIANTS.get(base, [base, base + '.x', base + 'm'])
    for s in variants:
        if mt5.symbol_info(s):
            return s
    return None


def get_data(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Get data using copy_rates_from for better compatibility."""
    # Use copy_rates_from to get max available bars, then filter
    now = datetime.now()
    rates = mt5.copy_rates_from(symbol, TIMEFRAME, now, 99999)

    if rates is None or len(rates) == 0:
        # Fallback to copy_rates_range
        rates = mt5.copy_rates_range(symbol, TIMEFRAME, start, end)
        if rates is None or len(rates) == 0:
            return pd.DataFrame()

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)

    # Filter to requested date range
    df = df[(df.index >= start) & (df.index <= end)]
    return df


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_multi_symbol_backtest():
    """Run multi-symbol ICT backtest."""
    print("=" * 100)
    print("ICT STRATEGY MULTI-SYMBOL BACKTEST")
    print("21 Symbols | 3 Years | Full Analysis")
    print("=" * 100)
    print(f"\nPeriod: {DATA_START.strftime('%Y-%m-%d')} to {DATA_END.strftime('%Y-%m-%d')}")
    print(f"Skip Monday Asian: {SKIP_MONDAY_ASIAN}")
    print(f"Skip Friday NY: {SKIP_FRIDAY_NY}")

    if not connect_mt5():
        return

    all_results = {}
    trades_by_symbol = {}
    all_trades = []

    symbols_to_test = list(SYMBOL_VARIANTS.keys())

    print(f"\nTesting {len(symbols_to_test)} symbols...")
    print("-" * 100)

    for i, base_symbol in enumerate(symbols_to_test, 1):
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"  [{i:2d}/{len(symbols_to_test)}] {base_symbol:<10} - NOT FOUND (skipping)")
            continue

        mt5.symbol_select(symbol, True)

        df = get_data(symbol, DATA_START, DATA_END)
        if len(df) < 500:
            print(f"  [{i:2d}/{len(symbols_to_test)}] {symbol:<15} - Insufficient data ({len(df)} bars)")
            continue

        date_range = f"{df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}"

        trades, daily_pnl = run_backtest_symbol(df, symbol)
        trades_by_symbol[base_symbol] = trades
        all_trades.extend(trades)

        if trades:
            stats = calculate_stats(trades)
            all_results[base_symbol] = {
                'symbol': symbol,
                'stats': stats,
                'daily_pnl': daily_pnl,
                'category': get_symbol_config(symbol)['category']
            }
            print(f"  [{i:2d}/{len(symbols_to_test)}] {symbol:<15} | {stats['trades']:>4} trades | "
                  f"WR: {stats['win_rate']:>5.1f}% | PF: {stats['profit_factor']:>5.2f} | "
                  f"Total R: {stats['total_r']:>+7.2f} | Sharpe: {stats['sharpe']:>5.2f}")
        else:
            print(f"  [{i:2d}/{len(symbols_to_test)}] {symbol:<15} | No trades generated")
            all_results[base_symbol] = {'symbol': symbol, 'stats': calculate_stats([]), 'category': get_symbol_config(symbol)['category']}

    mt5.shutdown()

    # ==========================================================================
    # RESULTS OUTPUT
    # ==========================================================================

    print("\n" + "=" * 100)
    print("PER-SYMBOL STATISTICS")
    print("=" * 100)

    # Sort by profit factor
    sorted_symbols = sorted(
        [(s, r) for s, r in all_results.items() if r['stats']['trades'] > 0],
        key=lambda x: x[1]['stats']['profit_factor'],
        reverse=True
    )

    print(f"\n{'Symbol':<12} | {'Trades':>7} | {'Win Rate':>8} | {'PF':>7} | {'Total R':>9} | {'Avg R':>8} | {'Max DD':>8} | {'Sharpe':>7}")
    print("-" * 100)

    for symbol, result in sorted_symbols:
        s = result['stats']
        print(f"{symbol:<12} | {s['trades']:>7} | {s['win_rate']:>7.1f}% | {s['profit_factor']:>7.2f} | "
              f"{s['total_r']:>+8.2f}R | {s['avg_r_trade']:>+7.3f}R | {s['max_dd_r']:>7.2f}R | {s['sharpe']:>7.2f}")

    # ==========================================================================
    # RANKINGS
    # ==========================================================================

    print("\n" + "=" * 100)
    print("RANKINGS")
    print("=" * 100)

    # Top 5 by Profit Factor
    print("\n--- TOP 5 BY PROFIT FACTOR ---")
    for i, (symbol, result) in enumerate(sorted_symbols[:5], 1):
        s = result['stats']
        print(f"  {i}. {symbol:<10} PF={s['profit_factor']:.2f}, WR={s['win_rate']:.1f}%, {s['trades']} trades, {s['total_r']:+.2f}R")

    # Top 5 by Win Rate
    sorted_by_wr = sorted(sorted_symbols, key=lambda x: x[1]['stats']['win_rate'], reverse=True)
    print("\n--- TOP 5 BY WIN RATE ---")
    for i, (symbol, result) in enumerate(sorted_by_wr[:5], 1):
        s = result['stats']
        print(f"  {i}. {symbol:<10} WR={s['win_rate']:.1f}%, PF={s['profit_factor']:.2f}, {s['trades']} trades, {s['total_r']:+.2f}R")

    # Top 5 by Total R
    sorted_by_r = sorted(sorted_symbols, key=lambda x: x[1]['stats']['total_r'], reverse=True)
    print("\n--- TOP 5 BY TOTAL R ---")
    for i, (symbol, result) in enumerate(sorted_by_r[:5], 1):
        s = result['stats']
        print(f"  {i}. {symbol:<10} R={s['total_r']:+.2f}, PF={s['profit_factor']:.2f}, WR={s['win_rate']:.1f}%, {s['trades']} trades")

    # Bottom 5 (candidates to drop)
    print("\n--- BOTTOM 5 (CANDIDATES TO DROP) ---")
    for i, (symbol, result) in enumerate(sorted_symbols[-5:][::-1], 1):
        s = result['stats']
        reason = []
        if s['profit_factor'] < 1.0:
            reason.append("PF<1")
        if s['win_rate'] < 35:
            reason.append("WR<35%")
        if s['total_r'] < 0:
            reason.append("Negative R")
        if s['trades'] < 10:
            reason.append("Low sample")
        reason_str = ", ".join(reason) if reason else "Low performance"
        print(f"  {i}. {symbol:<10} PF={s['profit_factor']:.2f}, WR={s['win_rate']:.1f}%, R={s['total_r']:+.2f} | Reason: {reason_str}")

    # ==========================================================================
    # CORRELATION MATRIX
    # ==========================================================================

    print("\n" + "=" * 100)
    print("CORRELATION MATRIX (Top Performers)")
    print("=" * 100)

    # Only correlate top performers with enough trades
    top_symbols = {s: trades_by_symbol[s] for s, _ in sorted_symbols[:10] if s in trades_by_symbol and len(trades_by_symbol[s]) >= 10}

    if len(top_symbols) >= 2:
        corr_matrix = calculate_correlation_matrix(top_symbols)
        if not corr_matrix.empty:
            print("\n" + corr_matrix.round(2).to_string())

            # Find highly correlated pairs
            print("\n--- HIGHLY CORRELATED PAIRS (>0.5) ---")
            high_corr = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > 0.5:
                        high_corr.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))

            if high_corr:
                for s1, s2, corr in sorted(high_corr, key=lambda x: abs(x[2]), reverse=True):
                    print(f"  {s1} <-> {s2}: {corr:+.2f}")
            else:
                print("  No highly correlated pairs found")
    else:
        print("\n  Insufficient data for correlation analysis")

    # ==========================================================================
    # AGGREGATE STATS
    # ==========================================================================

    print("\n" + "=" * 100)
    print("AGGREGATE STATISTICS (All Symbols Combined)")
    print("=" * 100)

    if all_trades:
        agg_stats = calculate_stats(all_trades)

        # Calculate max concurrent positions
        trade_periods = []
        for t in all_trades:
            # Estimate trade duration based on bars_held
            entry_time = t.timestamp
            exit_time = entry_time + timedelta(minutes=15 * t.bars_held)
            trade_periods.append((entry_time, exit_time, t.symbol))

        # Find max concurrent
        max_concurrent = 0
        all_times = sorted(set([p[0] for p in trade_periods] + [p[1] for p in trade_periods]))
        for check_time in all_times:
            concurrent = sum(1 for entry, exit, _ in trade_periods if entry <= check_time < exit)
            max_concurrent = max(max_concurrent, concurrent)

        print(f"\n  Total Trades:         {agg_stats['trades']}")
        print(f"  Total Wins:           {agg_stats['wins']}")
        print(f"  Total Losses:         {agg_stats['losses']}")
        print(f"  Overall Win Rate:     {agg_stats['win_rate']:.1f}%")
        print(f"  Overall Profit Factor:{agg_stats['profit_factor']:.2f}")
        print(f"  Total R:              {agg_stats['total_r']:+.2f}R")
        print(f"  Average R per Trade:  {agg_stats['avg_r_trade']:+.3f}R")
        print(f"  Max Drawdown:         {agg_stats['max_dd_r']:.2f}R")
        print(f"  Sharpe Ratio:         {agg_stats['sharpe']:.2f}")
        print(f"  Max Concurrent Pos:   {max_concurrent}")

        # By category
        print("\n--- BY CATEGORY ---")
        for category in ['forex_major', 'forex_cross', 'commodity', 'index', 'crypto']:
            cat_trades = [t for t in all_trades if get_symbol_config(t.symbol)['category'] == category]
            if cat_trades:
                cat_stats = calculate_stats(cat_trades)
                print(f"  {category.upper():<15} | {cat_stats['trades']:>4} trades | WR: {cat_stats['win_rate']:>5.1f}% | "
                      f"PF: {cat_stats['profit_factor']:>5.2f} | R: {cat_stats['total_r']:>+7.2f}")

    # ==========================================================================
    # RECOMMENDATIONS
    # ==========================================================================

    print("\n" + "=" * 100)
    print("RECOMMENDATIONS")
    print("=" * 100)

    # Symbols to include (PF > 1.5, at least 10 trades)
    include_symbols = [s for s, r in sorted_symbols if r['stats']['profit_factor'] > 1.5 and r['stats']['trades'] >= 10]

    # Symbols to consider (1.0 < PF < 1.5, decent sample)
    consider_symbols = [s for s, r in sorted_symbols if 1.0 < r['stats']['profit_factor'] <= 1.5 and r['stats']['trades'] >= 10]

    # Symbols to exclude (PF < 1.0 or insufficient data)
    exclude_symbols = [s for s, r in sorted_symbols if r['stats']['profit_factor'] < 1.0 or r['stats']['trades'] < 10]

    print("\n--- INCLUDE (PF > 1.5, 10+ trades) ---")
    if include_symbols:
        for s in include_symbols:
            r = all_results[s]['stats']
            print(f"  + {s:<10} PF={r['profit_factor']:.2f}, WR={r['win_rate']:.1f}%, {r['trades']} trades")
    else:
        print("  None meet criteria")

    print("\n--- CONSIDER (1.0 < PF < 1.5) ---")
    if consider_symbols:
        for s in consider_symbols:
            r = all_results[s]['stats']
            print(f"  ? {s:<10} PF={r['profit_factor']:.2f}, WR={r['win_rate']:.1f}%, {r['trades']} trades")
    else:
        print("  None in this range")

    print("\n--- EXCLUDE (PF < 1.0 or <10 trades) ---")
    if exclude_symbols:
        for s in exclude_symbols:
            r = all_results[s]['stats']
            reason = "PF<1" if r['profit_factor'] < 1.0 else "Low sample"
            print(f"  - {s:<10} PF={r['profit_factor']:.2f}, {r['trades']} trades | {reason}")
    else:
        print("  None to exclude")

    # Position limits recommendation based on correlation
    print("\n--- POSITION LIMIT RECOMMENDATIONS ---")
    print("  To manage correlation risk:")
    print("  - Max 2 positions in correlated forex pairs (e.g., EURUSD + GBPUSD)")
    print("  - Max 1 position per JPY cross")
    print("  - Max 1 position in indices at a time")
    print("  - Consider inverse correlation: Go opposite on highly correlated pairs")

    # ==========================================================================
    # SAVE RESULTS
    # ==========================================================================

    output = {
        'run_date': datetime.now().isoformat(),
        'period': f"{DATA_START.strftime('%Y-%m-%d')} to {DATA_END.strftime('%Y-%m-%d')}",
        'skip_monday_asian': SKIP_MONDAY_ASIAN,
        'skip_friday_ny': SKIP_FRIDAY_NY,
        'symbols_tested': len(symbols_to_test),
        'symbols_with_data': len([r for r in all_results.values() if r['stats']['trades'] > 0]),
        'aggregate': calculate_stats(all_trades) if all_trades else {},
        'by_symbol': {s: r['stats'] for s, r in all_results.items()},
        'rankings': {
            'top_5_pf': [s for s, _ in sorted_symbols[:5]],
            'top_5_wr': [s for s, _ in sorted_by_wr[:5]],
            'top_5_r': [s for s, _ in sorted_by_r[:5]],
            'bottom_5': [s for s, _ in sorted_symbols[-5:]],
        },
        'recommendations': {
            'include': include_symbols,
            'consider': consider_symbols,
            'exclude': exclude_symbols,
        }
    }

    os.makedirs('backtest_results', exist_ok=True)
    output_file = f'backtest_results/ict_multi_symbol_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n[OUTPUT] Results saved to: {output_file}")

    print("\n" + "=" * 100)
    print("BACKTEST COMPLETE")
    print("=" * 100)

    return all_results, trades_by_symbol


if __name__ == "__main__":
    run_multi_symbol_backtest()
