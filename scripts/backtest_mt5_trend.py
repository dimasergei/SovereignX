#!/usr/bin/env python3
"""
MT5 Trend Following Backtest - Real Historical Data

Strategy:
- LONG: Price > EMA50 AND EMA50 > EMA200
- SHORT: Price < EMA50 AND EMA50 < EMA200
- SL: 2 ATR
- TP: 4 ATR (2:1 R:R)

Breakeven WR = 33.3% (with 2:1 R:R)
Target: 40%+ WR = profitable

Usage:
    python scripts/backtest_mt5_trend.py
"""

import os
import sys
import csv
from datetime import datetime
from typing import Optional, Dict, List, Tuple
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 package not installed. Run: pip install MetaTrader5")
    sys.exit(1)

from config import gft_account_2

# ============================================================================
# SYMBOL UNIVERSE
# ============================================================================

SYMBOLS = {
    # Forex Majors
    'EURUSD.x': {'type': 'forex', 'spread_pct': 0.0002},
    'GBPUSD.x': {'type': 'forex', 'spread_pct': 0.00025},
    'USDJPY.x': {'type': 'forex', 'spread_pct': 0.0002},
    'USDCHF.x': {'type': 'forex', 'spread_pct': 0.00025},
    'AUDUSD.x': {'type': 'forex', 'spread_pct': 0.0002},
    'USDCAD.x': {'type': 'forex', 'spread_pct': 0.00025},
    'NZDUSD.x': {'type': 'forex', 'spread_pct': 0.00025},

    # Forex Crosses
    'EURJPY.x': {'type': 'forex', 'spread_pct': 0.0003},
    'GBPJPY.x': {'type': 'forex', 'spread_pct': 0.0004},
    'EURGBP.x': {'type': 'forex', 'spread_pct': 0.00025},
    'AUDNZD.x': {'type': 'forex', 'spread_pct': 0.0004},
    'EURCHF.x': {'type': 'forex', 'spread_pct': 0.0003},
    'GBPCHF.x': {'type': 'forex', 'spread_pct': 0.0004},

    # Metals
    'XAUUSD.x': {'type': 'metal', 'spread_pct': 0.0003},
    'XAGUSD.x': {'type': 'metal', 'spread_pct': 0.001},

    # Indices
    'US30.x': {'type': 'index', 'spread_pct': 0.0002},
    'NAS100.x': {'type': 'index', 'spread_pct': 0.0002},
    'SPX500.x': {'type': 'index', 'spread_pct': 0.0002},
    'GER40.x': {'type': 'index', 'spread_pct': 0.0003},

    # Crypto
    'BTCUSD.x': {'type': 'crypto', 'spread_pct': 0.001},
    'ETHUSD.x': {'type': 'crypto', 'spread_pct': 0.0015},
    'LTCUSD.x': {'type': 'crypto', 'spread_pct': 0.002},
    'SOLUSD.x': {'type': 'crypto', 'spread_pct': 0.002},
    'BCHUSD.x': {'type': 'crypto', 'spread_pct': 0.002},
    'BNBUSD.x': {'type': 'crypto', 'spread_pct': 0.002},

    # Oil
    'USOIL.x': {'type': 'oil', 'spread_pct': 0.0005},
    'UKOIL.x': {'type': 'oil', 'spread_pct': 0.0005},
}

SYMBOL_ALTERNATIVES = {
    'US30.x': ['US30', 'DJ30', 'DJI30'],
    'NAS100.x': ['NAS100', 'USTEC', 'NDX100'],
    'SPX500.x': ['SPX500', 'US500', 'SP500'],
    'GER40.x': ['GER40', 'DE40', 'DAX40', 'GER30'],
    'BTCUSD.x': ['BTCUSD', 'BTC/USD'],
    'ETHUSD.x': ['ETHUSD', 'ETH/USD'],
    'LTCUSD.x': ['LTCUSD', 'LTC/USD'],
    'SOLUSD.x': ['SOLUSD', 'SOL/USD'],
    'BCHUSD.x': ['BCHUSD', 'BCH/USD'],
    'BNBUSD.x': ['BNBUSD', 'BNB/USD'],
    'USOIL.x': ['USOIL', 'WTI', 'CRUDEOIL', 'USOUSD'],
    'UKOIL.x': ['UKOIL', 'BRENT', 'UKOUSD'],
}

# Strategy parameters
STOP_LOSS_ATR = 2.0   # 2 ATR stop
TAKE_PROFIT_ATR = 4.0  # 4 ATR target (2:1 R:R)
EMA_FAST = 50
EMA_SLOW = 200


def compute_ema_series(data: np.ndarray, period: int) -> np.ndarray:
    """Compute EMA series for entire array."""
    if len(data) < period:
        return np.full(len(data), np.nan)

    ema = np.zeros(len(data))
    alpha = 2 / (period + 1)

    # Initialize with SMA
    ema[:period] = np.nan
    ema[period-1] = np.mean(data[:period])

    # Calculate EMA
    for i in range(period, len(data)):
        ema[i] = alpha * data[i] + (1 - alpha) * ema[i-1]

    return ema


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
    """Compute current ATR."""
    if len(close) < period + 1:
        return high[-1] - low[-1]

    tr_list = []
    for i in range(-period, 0):
        h, l, c_prev = high[i], low[i], close[i-1]
        tr = max(h - l, abs(h - c_prev), abs(l - c_prev))
        tr_list.append(tr)
    return np.mean(tr_list)


def trend_signal(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    ema50: float,
    ema200: float,
    is_crypto: bool = False
) -> Optional[Dict]:
    """
    Generate trend following signal.

    LONG: Price > EMA50 AND EMA50 > EMA200
    SHORT: Price < EMA50 AND EMA50 < EMA200 (not for crypto)
    """
    if np.isnan(ema50) or np.isnan(ema200):
        return None

    price = close[-1]
    atr = compute_atr(high, low, close, 14)

    # LONG signal
    if price > ema50 and ema50 > ema200:
        return {
            'direction': 1.0,
            'atr': atr,
            'ema50': ema50,
            'ema200': ema200,
            'entry_reason': 'trend_long'
        }

    # SHORT signal (not for crypto)
    if not is_crypto and price < ema50 and ema50 < ema200:
        return {
            'direction': -1.0,
            'atr': atr,
            'ema50': ema50,
            'ema200': ema200,
            'entry_reason': 'trend_short'
        }

    return None


def simulate_trade(
    df_future: pd.DataFrame,
    entry_price: float,
    direction: float,
    sl_price: float,
    tp_price: float,
    max_bars: int = 100
) -> Tuple[str, int, float]:
    """Simulate trade by looking forward."""
    for i in range(min(len(df_future), max_bars)):
        row = df_future.iloc[i]
        high, low = row['high'], row['low']

        if direction > 0:  # Long
            if low <= sl_price:
                return 'SL', i + 1, sl_price
            if high >= tp_price:
                return 'TP', i + 1, tp_price
        else:  # Short
            if high >= sl_price:
                return 'SL', i + 1, sl_price
            if low <= tp_price:
                return 'TP', i + 1, tp_price

    exit_price = df_future.iloc[-1]['close'] if len(df_future) > 0 else entry_price
    return 'TIMEOUT', min(len(df_future), max_bars), exit_price


def connect_mt5():
    """Connect to MT5."""
    print("\n[MT5] Connecting to MetaTrader 5...")

    if not mt5.initialize(
        path=gft_account_2.MT5_PATH,
        login=gft_account_2.MT5_LOGIN,
        password=gft_account_2.MT5_PASSWORD,
        server=gft_account_2.MT5_SERVER
    ):
        print(f"[MT5] Failed: {mt5.last_error()}")
        return False

    info = mt5.account_info()
    if info:
        print(f"[MT5] Connected: {info.login} @ {info.server}")
    return True


def get_mt5_data(symbol: str, timeframe: int, count: int) -> pd.DataFrame:
    """Get historical data from MT5."""
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    return df


def find_valid_symbol(base_symbol: str) -> Optional[str]:
    """Find valid symbol name in MT5."""
    if mt5.symbol_info(base_symbol) is not None:
        return base_symbol

    no_suffix = base_symbol.replace('.x', '')
    if mt5.symbol_info(no_suffix) is not None:
        return no_suffix

    for alt in SYMBOL_ALTERNATIVES.get(base_symbol, []):
        if mt5.symbol_info(alt) is not None:
            return alt
        if mt5.symbol_info(alt + '.x') is not None:
            return alt + '.x'
    return None


def run_backtest():
    """Run trend following backtest."""
    print("=" * 75)
    print("TREND FOLLOWING BACKTEST - REAL MT5 DATA")
    print("=" * 75)
    print(f"\nStrategy: EMA{EMA_FAST}/{EMA_SLOW} crossover")
    print(f"Entry: Price {'>'} EMA{EMA_FAST} {'>'} EMA{EMA_SLOW} (long)")
    print(f"       Price {'<'} EMA{EMA_FAST} {'<'} EMA{EMA_SLOW} (short)")
    print(f"SL: {STOP_LOSS_ATR} ATR, TP: {TAKE_PROFIT_ATR} ATR (2:1 R:R)")
    print(f"Breakeven WR: 33.3%, Target: 40%+")

    if not connect_mt5():
        return

    MT5_H1 = mt5.TIMEFRAME_H1

    all_results = []
    summaries = []

    print("\n" + "-" * 75)

    for base_symbol, config in SYMBOLS.items():
        symbol = find_valid_symbol(base_symbol)
        if symbol is None:
            print(f"[SKIP] {base_symbol} - not found")
            continue

        mt5.symbol_select(symbol, True)

        # Get spread
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info and symbol_info.bid > 0:
            spread_pct = (symbol_info.spread * symbol_info.point) / symbol_info.bid
        else:
            spread_pct = config['spread_pct']

        print(f"\n[{symbol}] Fetching H1 data...")

        df = get_mt5_data(symbol, MT5_H1, 50000)
        if df.empty or len(df) < EMA_SLOW + 100:
            print(f"  Insufficient data: {len(df)} bars")
            continue

        start_date = df['time'].iloc[0]
        end_date = df['time'].iloc[-1]
        days = (end_date - start_date).days
        print(f"  {len(df):,} bars ({days} days)")

        # Pre-compute EMAs
        close_arr = df['close'].values
        ema50_arr = compute_ema_series(close_arr, EMA_FAST)
        ema200_arr = compute_ema_series(close_arr, EMA_SLOW)

        is_crypto = config['type'] == 'crypto'

        signals = 0
        wins = 0
        losses = 0
        timeouts = 0
        total_pnl_r = 0  # Track P&L in R units

        # Track last signal to avoid repeated entries
        last_direction = 0
        cooldown = 0

        for i in range(EMA_SLOW + 10, len(df) - 100):
            # Cooldown after trade
            if cooldown > 0:
                cooldown -= 1
                continue

            hist_close = df['close'].values[:i+1]
            hist_high = df['high'].values[:i+1]
            hist_low = df['low'].values[:i+1]

            ema50 = ema50_arr[i]
            ema200 = ema200_arr[i]

            signal = trend_signal(hist_close, hist_high, hist_low, ema50, ema200, is_crypto)

            if signal is None:
                last_direction = 0
                continue

            # Skip if same direction as last signal (avoid repeated entries)
            if signal['direction'] == last_direction:
                continue

            last_direction = signal['direction']

            entry_price = hist_close[-1]
            atr = signal['atr']

            # Minimum distance
            if 'JPY' in symbol.upper():
                min_dist = 0.20
            elif config['type'] == 'metal':
                min_dist = 1.0
            elif config['type'] == 'index':
                min_dist = 10.0
            elif config['type'] == 'crypto':
                min_dist = entry_price * 0.002
            elif config['type'] == 'oil':
                min_dist = 0.20
            else:
                min_dist = 0.0020

            sl_distance = max(atr * STOP_LOSS_ATR, min_dist)
            tp_distance = max(atr * TAKE_PROFIT_ATR, min_dist)

            if signal['direction'] > 0:
                sl_price = entry_price - sl_distance
                tp_price = entry_price + tp_distance
            else:
                sl_price = entry_price + sl_distance
                tp_price = entry_price - tp_distance

            # Simulate
            future_data = df.iloc[i+1:i+101]
            outcome, bars_held, exit_price = simulate_trade(
                future_data, entry_price, signal['direction'], sl_price, tp_price, 100
            )

            # Cooldown after trade
            cooldown = bars_held + 5

            signals += 1

            if outcome == 'TP':
                wins += 1
                total_pnl_r += 2.0  # Win = +2R
            elif outcome == 'SL':
                losses += 1
                total_pnl_r -= 1.0  # Loss = -1R
            else:
                timeouts += 1
                # Calculate actual P&L for timeout
                if signal['direction'] > 0:
                    pnl = (exit_price - entry_price) / sl_distance
                else:
                    pnl = (entry_price - exit_price) / sl_distance
                total_pnl_r += pnl

            bar_time = df.iloc[i]['time']
            all_results.append({
                'symbol': symbol,
                'timestamp': str(bar_time),
                'direction': signal['direction'],
                'outcome': outcome,
                'bars_held': bars_held,
            })

        if signals > 0:
            win_rate = (wins / signals) * 100
            ev_per_trade = total_pnl_r / signals

            # Profitable if WR > 33.3% for 2:1 R:R
            is_profitable = win_rate > 33.3

            summary = {
                'symbol': symbol,
                'type': config['type'],
                'signals': signals,
                'wins': wins,
                'losses': losses,
                'timeouts': timeouts,
                'win_rate': win_rate,
                'total_r': total_pnl_r,
                'ev_per_trade': ev_per_trade,
                'spread_pct': spread_pct * 100,
                'profitable': is_profitable,
            }
            summaries.append(summary)

            status = "✓ PROFITABLE" if is_profitable else "✗ LOSING"
            print(f"  Signals: {signals}, WR: {win_rate:.1f}%, EV: {ev_per_trade:+.2f}R {status}")
        else:
            print(f"  No signals")

    mt5.shutdown()

    # Save results
    os.makedirs('logs', exist_ok=True)
    csv_path = 'logs/backtest_mt5_trend.csv'
    if all_results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n[CSV] Saved to {csv_path}")

    # Print rankings
    print("\n" + "=" * 75)
    print("TREND FOLLOWING RESULTS - RANKED BY WIN RATE")
    print("=" * 75)

    summaries.sort(key=lambda x: x['win_rate'], reverse=True)

    print(f"\n{'Symbol':<12} {'Type':<8} {'Sigs':>6} {'WR%':>8} {'EV/Trade':>10} {'Total R':>10} {'Status':<12}")
    print("-" * 75)

    profitable = []
    losing = []

    for s in summaries:
        status = "✓ PROFIT" if s['profitable'] else "✗ LOSS"
        if s['profitable']:
            profitable.append(s)
        else:
            losing.append(s)

        print(f"{s['symbol']:<12} {s['type']:<8} {s['signals']:>6} {s['win_rate']:>7.1f}% {s['ev_per_trade']:>+9.2f}R {s['total_r']:>+9.1f}R {status}")

    # Summary stats
    print("\n" + "=" * 75)
    print("SUMMARY")
    print("=" * 75)

    total_signals = sum(s['signals'] for s in summaries)
    total_wins = sum(s['wins'] for s in summaries)
    total_r = sum(s['total_r'] for s in summaries)

    if total_signals > 0:
        overall_wr = (total_wins / total_signals) * 100
        overall_ev = total_r / total_signals

        print(f"\nOverall: {total_signals} signals, {overall_wr:.1f}% WR, {overall_ev:+.2f}R per trade")
        print(f"Total P&L: {total_r:+.1f}R")
        print(f"\nBreakeven WR: 33.3%")
        print(f"Current WR:   {overall_wr:.1f}% -> {'PROFITABLE' if overall_wr > 33.3 else 'LOSING'}")

    print(f"\nProfitable symbols: {len(profitable)}")
    for s in profitable:
        print(f"  {s['symbol']:<12} - {s['win_rate']:.1f}% WR, {s['ev_per_trade']:+.2f}R/trade")

    print(f"\nLosing symbols: {len(losing)}")

    # Best performers
    if profitable:
        print("\n" + "-" * 75)
        print("TRADEABLE UNIVERSE (WR > 40%)")
        print("-" * 75)

        tradeable = [s for s in summaries if s['win_rate'] >= 40]
        if tradeable:
            for s in tradeable:
                print(f"  {s['symbol']:<12} - {s['win_rate']:.1f}% WR, EV: {s['ev_per_trade']:+.2f}R")
        else:
            print("  No symbols with WR >= 40%")

    print("\n" + "=" * 75)

    return summaries


if __name__ == "__main__":
    run_backtest()
