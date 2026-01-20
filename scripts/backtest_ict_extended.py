#!/usr/bin/env python3
"""
ICT STRATEGY EXTENDED VALIDATION
================================
Out-of-sample testing across multiple years.

Test periods:
1. 2023 (Jan 1 - Dec 31) - Out of sample
2. 2024 (Jan 1 - Dec 31) - Out of sample
3. 2025 (available data) - In sample

Walk-forward validation:
- Train: 2023
- Test: 2024

Validation criteria: PF > 1.5 across ALL periods
"""

import os
import sys
import json
from datetime import datetime, time, timedelta, date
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
# CONFIGURATION
# =============================================================================

SYMBOLS = ['EURUSD.x', 'GBPUSD.x', 'XAUUSD.x']
TIMEFRAME = mt5.TIMEFRAME_M15

# Test periods
PERIODS = {
    '2023': {'start': datetime(2023, 1, 1), 'end': datetime(2023, 12, 31, 23, 59)},
    '2024': {'start': datetime(2024, 1, 1), 'end': datetime(2024, 12, 31, 23, 59)},
    '2025': {'start': datetime(2025, 1, 1), 'end': datetime(2025, 12, 31, 23, 59)},
}

# ICT Parameters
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

# Costs
COSTS = {
    'EURUSD.x': {'spread': 1.0, 'pip': 0.0001},
    'EURUSD': {'spread': 1.0, 'pip': 0.0001},
    'GBPUSD.x': {'spread': 1.5, 'pip': 0.0001},
    'GBPUSD': {'spread': 1.5, 'pip': 0.0001},
    'XAUUSD.x': {'spread': 3.0, 'pip': 0.1},
    'XAUUSD': {'spread': 3.0, 'pip': 0.1},
}

# Symbol-specific parameters
MIN_ASIAN_RANGE_PIPS_BY_SYMBOL = {
    'EURUSD.x': 10, 'EURUSD': 10,
    'GBPUSD.x': 12, 'GBPUSD': 12,
    'XAUUSD.x': 50, 'XAUUSD': 50,
}
MAX_ASIAN_RANGE_PIPS_BY_SYMBOL = {
    'EURUSD.x': 50, 'EURUSD': 50,
    'GBPUSD.x': 60, 'GBPUSD': 60,
    'XAUUSD.x': 300, 'XAUUSD': 300,
}
SWEEP_BUFFER_PIPS_BY_SYMBOL = {
    'EURUSD.x': 3, 'EURUSD': 3,
    'GBPUSD.x': 4, 'GBPUSD': 4,
    'XAUUSD.x': 10, 'XAUUSD': 10,
}
FVG_MIN_SIZE_PIPS_BY_SYMBOL = {
    'EURUSD.x': 2, 'EURUSD': 2,
    'GBPUSD.x': 2, 'GBPUSD': 2,
    'XAUUSD.x': 10, 'XAUUSD': 10,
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

def price_to_pips(symbol: str, price_diff: float) -> float:
    pip_val = COSTS.get(symbol, COSTS.get(symbol.replace('.x', ''), {})).get('pip', 0.0001)
    return abs(price_diff) / pip_val


def pips_to_price(symbol: str, pips: float) -> float:
    pip_val = COSTS.get(symbol, COSTS.get(symbol.replace('.x', ''), {})).get('pip', 0.0001)
    return pips * pip_val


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

    min_range = MIN_ASIAN_RANGE_PIPS_BY_SYMBOL.get(symbol, MIN_ASIAN_RANGE_PIPS)
    max_range = MAX_ASIAN_RANGE_PIPS_BY_SYMBOL.get(symbol, MAX_ASIAN_RANGE_PIPS)

    if range_pips < min_range or range_pips > max_range:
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

    candle = df.iloc[i]
    sweep_buffer = SWEEP_BUFFER_PIPS_BY_SYMBOL.get(symbol, SWEEP_BUFFER_PIPS)
    buffer = pips_to_price(symbol, sweep_buffer)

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

    min_fvg_pips = FVG_MIN_SIZE_PIPS_BY_SYMBOL.get(symbol, FVG_MIN_SIZE_PIPS)

    for j in range(i - 2, max(0, i - 15), -1):
        c1 = df.iloc[j]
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
    if i < 10:
        return None

    recent = df.iloc[max(0, i-10):i+1]

    if direction == 'bullish':
        for j in range(len(recent) - 3, 0, -1):
            move = recent.iloc[j + 2]['close'] - recent.iloc[j]['open']
            if price_to_pips(symbol, move) > DISPLACEMENT_MIN_PIPS:
                for k in range(j, -1, -1):
                    candle = recent.iloc[k]
                    if candle['close'] < candle['open']:
                        return {'top': candle['high'], 'bottom': candle['low'],
                                'mid': (candle['high'] + candle['low']) / 2}
                break
    else:
        for j in range(len(recent) - 3, 0, -1):
            move = recent.iloc[j]['open'] - recent.iloc[j + 2]['close']
            if price_to_pips(symbol, move) > DISPLACEMENT_MIN_PIPS:
                for k in range(j, -1, -1):
                    candle = recent.iloc[k]
                    if candle['close'] > candle['open']:
                        return {'top': candle['high'], 'bottom': candle['low'],
                                'mid': (candle['high'] + candle['low']) / 2}
                break

    return None


def simulate_limit_order(df: pd.DataFrame, i: int, trade_params: Dict, symbol: str,
                         max_wait_bars: int = 48, max_hold_bars: int = 200) -> Tuple[str, float, int, int]:
    direction = trade_params['direction']
    limit_price = trade_params['entry_price']
    sl = trade_params['stop_loss']
    tp = trade_params['take_profit']

    spread = pips_to_price(symbol, COSTS.get(symbol, COSTS.get(symbol.replace('.x', ''), {})).get('spread', 2.0))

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

def run_backtest_period(df: pd.DataFrame, symbol: str, period_name: str) -> Tuple[List[Trade], Dict]:
    """Run backtest for a single period."""
    trades = []
    session_traded = {}
    monthly_stats = defaultdict(lambda: {'trades': 0, 'wins': 0, 'losses': 0, 'total_r': 0})

    dates = sorted(set(df.index.date))

    for current_date in dates:
        weekday = pd.Timestamp(current_date).dayofweek
        if weekday >= 5:
            continue

        skip_monday_asian = weekday == 0
        skip_friday_ny = weekday == 4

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

            # Monthly tracking
            month_key = timestamp.strftime('%Y-%m')
            monthly_stats[month_key]['trades'] += 1
            monthly_stats[month_key]['total_r'] += actual_rr
            if outcome == 'TP':
                monthly_stats[month_key]['wins'] += 1
            elif outcome == 'SL':
                monthly_stats[month_key]['losses'] += 1

    return trades, dict(monthly_stats)


def calculate_period_stats(trades: List[Trade]) -> Dict:
    """Calculate statistics for a period."""
    if not trades:
        return {
            'total_trades': 0, 'wins': 0, 'losses': 0, 'timeouts': 0,
            'win_rate': 0, 'profit_factor': 0, 'avg_rr': 0, 'total_r': 0, 'total_pips': 0
        }

    wins = sum(1 for t in trades if t.outcome == 'TP')
    losses = sum(1 for t in trades if t.outcome == 'SL')
    timeouts = sum(1 for t in trades if t.outcome == 'TIMEOUT')

    win_rate = wins / len(trades) * 100

    win_pips = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
    loss_pips = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
    profit_factor = win_pips / loss_pips if loss_pips > 0 else float('inf')

    avg_rr = np.mean([t.actual_rr for t in trades])
    total_r = sum(t.actual_rr for t in trades)
    total_pips = sum(t.pnl_pips for t in trades)

    return {
        'total_trades': len(trades),
        'wins': wins,
        'losses': losses,
        'timeouts': timeouts,
        'win_rate': round(win_rate, 1),
        'profit_factor': round(profit_factor, 2),
        'avg_rr': round(avg_rr, 2),
        'total_r': round(total_r, 2),
        'total_pips': round(total_pips, 1)
    }


# =============================================================================
# MAIN EXECUTION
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
    for s in [base, base.replace('.x', ''), base.upper(), base.upper().replace('.X', '')]:
        if mt5.symbol_info(s):
            return s
    return None


def get_data(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    rates = mt5.copy_rates_range(symbol, TIMEFRAME, start, end)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    return df


def run_extended_validation():
    """Run extended validation across all periods."""
    print("=" * 80)
    print("ICT STRATEGY EXTENDED VALIDATION")
    print("Out-of-Sample Testing: 2023, 2024, 2025")
    print("=" * 80)

    if not connect_mt5():
        return

    all_results = {}
    all_trades_by_period = {}

    for period_name, period_dates in PERIODS.items():
        print(f"\n{'='*80}")
        print(f"TESTING PERIOD: {period_name}")
        print(f"{'='*80}")

        period_trades = []
        period_monthly = {}

        for base_symbol in SYMBOLS:
            symbol = find_symbol(base_symbol)
            if not symbol:
                print(f"  [SKIP] {base_symbol} - not found")
                continue

            mt5.symbol_select(symbol, True)
            print(f"\n  [{symbol}] Loading {period_name} data...")

            df = get_data(symbol, period_dates['start'], period_dates['end'])

            if len(df) < 100:
                print(f"    Insufficient data: {len(df)} bars")
                continue

            date_range = f"{df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}"
            print(f"    Data: {len(df)} M15 bars ({date_range})")

            trades, monthly = run_backtest_period(df, symbol, period_name)
            period_trades.extend(trades)

            for month, stats in monthly.items():
                if month not in period_monthly:
                    period_monthly[month] = {'trades': 0, 'wins': 0, 'losses': 0, 'total_r': 0}
                period_monthly[month]['trades'] += stats['trades']
                period_monthly[month]['wins'] += stats['wins']
                period_monthly[month]['losses'] += stats['losses']
                period_monthly[month]['total_r'] += stats['total_r']

            if trades:
                symbol_stats = calculate_period_stats(trades)
                print(f"    {symbol}: {symbol_stats['total_trades']} trades, "
                      f"{symbol_stats['win_rate']}% WR, PF={symbol_stats['profit_factor']}, "
                      f"{symbol_stats['total_r']:+.2f}R")

        all_trades_by_period[period_name] = period_trades
        all_results[period_name] = {
            'stats': calculate_period_stats(period_trades),
            'monthly': period_monthly
        }

    mt5.shutdown()

    # ==========================================================================
    # RESULTS SUMMARY
    # ==========================================================================

    print("\n" + "=" * 80)
    print("EXTENDED VALIDATION RESULTS SUMMARY")
    print("=" * 80)

    print(f"\n{'Period':<10} {'Trades':>8} {'Wins':>6} {'Losses':>8} {'WR%':>8} {'PF':>8} {'Avg R:R':>10} {'Total R':>10}")
    print("-" * 78)

    validation_passed = True

    for period_name in ['2023', '2024', '2025']:
        if period_name in all_results:
            stats = all_results[period_name]['stats']
            pf_status = "PASS" if stats['profit_factor'] > 1.5 else "FAIL"
            print(f"{period_name:<10} {stats['total_trades']:>8} {stats['wins']:>6} {stats['losses']:>8} "
                  f"{stats['win_rate']:>7.1f}% {stats['profit_factor']:>7.2f} {pf_status} "
                  f"{stats['avg_rr']:>9.2f} {stats['total_r']:>+9.2f}R")

            if stats['profit_factor'] <= 1.5 and stats['total_trades'] > 0:
                validation_passed = False

    # Monthly breakdown
    print("\n" + "=" * 80)
    print("MONTHLY BREAKDOWN")
    print("=" * 80)

    for period_name in ['2023', '2024', '2025']:
        if period_name in all_results and all_results[period_name]['monthly']:
            print(f"\n{period_name}:")
            print(f"  {'Month':<10} {'Trades':>8} {'Wins':>6} {'Losses':>8} {'WR%':>8} {'R':>10}")
            print(f"  {'-'*52}")

            monthly = all_results[period_name]['monthly']
            for month in sorted(monthly.keys()):
                m = monthly[month]
                wr = m['wins'] / m['trades'] * 100 if m['trades'] > 0 else 0
                print(f"  {month:<10} {m['trades']:>8} {m['wins']:>6} {m['losses']:>8} "
                      f"{wr:>7.1f}% {m['total_r']:>+9.2f}R")

    # Walk-forward validation
    print("\n" + "=" * 80)
    print("WALK-FORWARD VALIDATION")
    print("=" * 80)

    if '2023' in all_results and '2024' in all_results:
        train_stats = all_results['2023']['stats']
        test_stats = all_results['2024']['stats']

        print(f"\n  Train (2023): {train_stats['total_trades']} trades, PF={train_stats['profit_factor']}, "
              f"{train_stats['total_r']:+.2f}R")
        print(f"  Test  (2024): {test_stats['total_trades']} trades, PF={test_stats['profit_factor']}, "
              f"{test_stats['total_r']:+.2f}R")

        if train_stats['profit_factor'] > 0 and test_stats['profit_factor'] > 0:
            degradation = (test_stats['profit_factor'] / train_stats['profit_factor'] - 1) * 100
            print(f"\n  PF Degradation: {degradation:+.1f}%")

            if test_stats['profit_factor'] >= train_stats['profit_factor'] * 0.7:
                print("  Walk-Forward: PASS PASSED (Test PF >= 70% of Train PF)")
            else:
                print("  Walk-Forward: FAIL FAILED (Significant degradation)")
                validation_passed = False

    # Final verdict
    print("\n" + "=" * 80)
    print("VALIDATION VERDICT")
    print("=" * 80)

    criteria = []
    for period_name in ['2023', '2024', '2025']:
        if period_name in all_results:
            stats = all_results[period_name]['stats']
            if stats['total_trades'] > 0:
                passed = stats['profit_factor'] > 1.5
                criteria.append((period_name, stats['profit_factor'], passed))

    print(f"\n  Criteria: PF > 1.5 across all periods")
    print(f"\n  {'Period':<10} {'PF':>8} {'Status':>10}")
    print(f"  {'-'*30}")

    for period, pf, passed in criteria:
        status = "PASS PASS" if passed else "FAIL FAIL"
        print(f"  {period:<10} {pf:>8.2f} {status:>10}")

    all_passed = all(c[2] for c in criteria) if criteria else False

    if all_passed:
        print(f"\n  PASS VALIDATION PASSED - Edge persists across all periods")
        print(f"  => PROCEED TO AUTOMATION")
    else:
        print(f"\n  FAIL VALIDATION FAILED - Edge does not persist")
        print(f"  => DO NOT AUTOMATE without further analysis")

    # Save results
    output = {
        'validation_date': datetime.now().isoformat(),
        'criteria': 'PF > 1.5 all periods',
        'passed': all_passed,
        'periods': {p: all_results[p] for p in all_results},
        'walk_forward': {
            'train_period': '2023',
            'test_period': '2024',
            'train_pf': all_results.get('2023', {}).get('stats', {}).get('profit_factor', 0),
            'test_pf': all_results.get('2024', {}).get('stats', {}).get('profit_factor', 0),
        }
    }

    os.makedirs('backtest_results', exist_ok=True)
    output_file = f'backtest_results/ict_extended_validation_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  [OUTPUT] Results saved to: {output_file}")

    print("\n" + "=" * 80)

    return all_results


if __name__ == "__main__":
    run_extended_validation()
