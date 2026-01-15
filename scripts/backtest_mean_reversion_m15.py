#!/usr/bin/env python3
"""
Mean Reversion Backtest Script - M15 Timeframe

Runs historical backtest of the mean reversion strategy on M15 data.
Outputs results to logs/backtest_signals_m15.csv.

Usage:
    python scripts/backtest_mean_reversion_m15.py
"""

import os
import sys
import csv
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Symbols to backtest - same 4 as live system
SYMBOLS = [
    'EURUSD.x', 'GBPUSD.x', 'AUDUSD.x', 'USDCAD.x'
]

# ATR multipliers (same as live)
STOP_LOSS_ATR_MULT = 1.0
TAKE_PROFIT_ATR_MULT = 1.0

# Spread estimates by session (as % of price)
SPREAD_ESTIMATES = {
    'asian': 0.0002,      # 0.02% - tightest
    'london': 0.00025,    # 0.025%
    'ny_morning': 0.00025,
    'ny_afternoon': 0.0003,
    'dead_zone': 0.0004,  # 0.04% - widest
}


def get_session(hour_est: int) -> Tuple[str, bool]:
    """
    Get trading session and whether it's in dead zone.

    Returns:
        (session_name, is_dead_zone)
    """
    # Dead zone: 12 PM - 10:59 PM EST
    if 12 <= hour_est <= 22:
        return 'dead_zone', True
    elif 23 <= hour_est or hour_est < 4:
        return 'asian', False
    elif 4 <= hour_est < 8:
        return 'london', False
    elif 8 <= hour_est < 12:
        return 'ny_morning', False
    else:
        return 'ny_afternoon', False


def compute_rsi(close: np.ndarray, period: int = 14) -> float:
    """Compute RSI."""
    if len(close) < period + 1:
        return 50.0
    delta = np.diff(close[-(period+1):])
    gains = np.where(delta > 0, delta, 0)
    losses = np.where(delta < 0, -delta, 0)
    avg_gain = np.mean(gains)
    avg_loss = np.mean(losses)
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
    """Compute ATR."""
    if len(close) < period + 1:
        return (high[-1] - low[-1])

    tr_list = []
    for i in range(-period, 0):
        h, l, c_prev = high[i], low[i], close[i-1]
        tr = max(h - l, abs(h - c_prev), abs(l - c_prev))
        tr_list.append(tr)
    return np.mean(tr_list)


def compute_ema(data: np.ndarray, period: int) -> float:
    """Compute EMA."""
    if len(data) == 0:
        return 0
    alpha = 2 / (period + 1)
    result = data[0]
    for val in data[1:]:
        result = alpha * val + (1 - alpha) * result
    return result


def mean_reversion_signal(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    symbol: str
) -> Optional[Dict]:
    """
    Generate mean reversion signal - EXACT SAME LOGIC AS LIVE.

    Returns dict with signal info or None.
    """
    if len(close) < 30:
        return None

    # RSI for oversold/overbought
    rsi = compute_rsi(close, 14)

    # Momentum filter - don't catch falling knives
    momentum_5 = (close[-1] - close[-5]) / close[-5] * 100 if len(close) >= 5 else 0
    falling_fast = momentum_5 < -0.5
    rising_fast = momentum_5 > 0.5

    # Z-score for extreme deviation
    ma20 = np.mean(close[-20:])
    std20 = np.std(close[-20:])
    zscore = (close[-1] - ma20) / std20 if std20 > 0 else 0

    # ATR for stops
    atr = compute_atr(high, low, close, 14)

    # Reversal candle detection
    bullish_reversal = close[-1] > close[-2] and low[-1] < low[-2]
    bearish_reversal = close[-1] < close[-2] and high[-1] > high[-2]

    # EMA calculations for logging
    ema20 = compute_ema(close[-20:], 20) if len(close) >= 20 else close[-1]
    ema50 = compute_ema(close[-50:], 50) if len(close) >= 50 else close[-1]
    ema20_dist = ((close[-1] - ema20) / ema20) * 100
    ema50_dist = ((close[-1] - ema50) / ema50) * 100

    # LONG: Oversold bounce
    if rsi < 30 and zscore < -1.0 and bullish_reversal and not falling_fast:
        confidence = min(0.75, 0.50 + (30 - rsi) * 0.02 + abs(zscore) * 0.05)
        return {
            'direction': 1.0,
            'confidence': confidence,
            'rsi': rsi,
            'zscore': zscore,
            'atr': atr,
            'momentum_5': momentum_5,
            'ema20_dist': ema20_dist,
            'ema50_dist': ema50_dist,
            'entry_reason': f'oversold_bounce_rsi{rsi:.0f}'
        }

    # SHORT: Overbought fade
    if rsi > 70 and zscore > 1.0 and bearish_reversal and not rising_fast:
        confidence = min(0.75, 0.50 + (rsi - 70) * 0.02 + abs(zscore) * 0.05)
        return {
            'direction': -1.0,
            'confidence': confidence,
            'rsi': rsi,
            'zscore': zscore,
            'atr': atr,
            'momentum_5': momentum_5,
            'ema20_dist': ema20_dist,
            'ema50_dist': ema50_dist,
            'entry_reason': f'overbought_fade_rsi{rsi:.0f}'
        }

    return None


def simulate_trade(
    df_future: 'pd.DataFrame',
    entry_price: float,
    direction: float,
    sl_price: float,
    tp_price: float,
    max_bars: int = 200  # 200 M15 bars = ~50 hours (same as 50 H1 bars)
) -> Tuple[str, int, float]:
    """
    Simulate trade by looking forward in data.

    Returns:
        (outcome, bars_held, exit_price)
        outcome: 'TP', 'SL', 'TIMEOUT'
    """
    for i in range(min(len(df_future), max_bars)):
        row = df_future.iloc[i]
        high, low = row['high'], row['low']

        if direction > 0:  # Long
            # Check SL first (more conservative)
            if low <= sl_price:
                return 'SL', i + 1, sl_price
            if high >= tp_price:
                return 'TP', i + 1, tp_price
        else:  # Short
            if high >= sl_price:
                return 'SL', i + 1, sl_price
            if low <= tp_price:
                return 'TP', i + 1, tp_price

    # Timeout - exit at last close
    exit_price = df_future.iloc[-1]['close'] if len(df_future) > 0 else entry_price
    return 'TIMEOUT', min(len(df_future), max_bars), exit_price


def run_backtest():
    """Run the M15 backtest."""
    import pandas as pd
    from data.paper_fetcher import PaperDataFetcher

    print("=" * 60)
    print("MEAN REVERSION BACKTEST - M15 TIMEFRAME")
    print("=" * 60)
    print(f"Symbols: {', '.join(SYMBOLS)}")
    print(f"Timeframe: M15")
    print(f"Period: 2 years (~70,000 bars per symbol)")

    # Initialize data fetcher
    fetcher = PaperDataFetcher()

    # Results storage
    results = []

    # Stats
    total_signals = 0
    wins = 0
    losses = 0
    timeouts = 0

    stats_by_session = {}
    stats_by_symbol = {}

    for symbol in SYMBOLS:
        print(f"\nProcessing {symbol}...")

        # Fetch 2 years of M15 data
        # 2 years * 365 days * 24 hours * 4 bars/hour = ~70,000 bars
        df = fetcher.get_historical_bars(symbol, 'M15', 70000)

        if df.empty or len(df) < 100:
            print(f"  Insufficient data for {symbol} ({len(df)} bars)")
            continue

        print(f"  Loaded {len(df)} bars ({len(df)/4/24:.0f} days)")

        # Initialize symbol stats
        if symbol not in stats_by_symbol:
            stats_by_symbol[symbol] = {'signals': 0, 'wins': 0, 'losses': 0}

        # Walk through data
        for i in range(50, len(df) - 200):  # Need lookback and forward data
            # Get historical data up to this point
            hist = df.iloc[:i+1]
            close = hist['close'].values
            high = hist['high'].values
            low = hist['low'].values

            # Check for signal
            signal = mean_reversion_signal(close, high, low, symbol)

            if signal is None:
                continue

            # Get current bar time for session check
            current_bar = df.iloc[i]
            bar_time = current_bar['time'] if 'time' in current_bar else datetime.now()

            # Get hour (EST)
            if hasattr(bar_time, 'hour'):
                hour_est = bar_time.hour
            else:
                hour_est = (i % 96) // 4  # 96 M15 bars per day

            session, is_dead_zone = get_session(hour_est)

            # Skip dead zone signals (same as live)
            if is_dead_zone:
                continue

            # Calculate entry, SL, TP
            entry_price = close[-1]
            atr = signal['atr']

            # 10-pip floor
            symbol_upper = symbol.upper()
            if 'JPY' in symbol_upper:
                min_dist = 0.10
            else:
                min_dist = 0.0010

            sl_distance = max(atr * STOP_LOSS_ATR_MULT, min_dist)
            tp_distance = max(atr * TAKE_PROFIT_ATR_MULT, min_dist)

            if signal['direction'] > 0:  # Long
                sl_price = entry_price - sl_distance
                tp_price = entry_price + tp_distance
            else:  # Short
                sl_price = entry_price + sl_distance
                tp_price = entry_price - tp_distance

            # Get spread estimate
            spread_pct = SPREAD_ESTIMATES.get(session, 0.00025)
            spread = entry_price * spread_pct

            # Simulate trade
            future_data = df.iloc[i+1:i+201]  # Next 200 M15 bars (~50 hours)
            outcome, bars_held, exit_price = simulate_trade(
                future_data, entry_price, signal['direction'], sl_price, tp_price
            )

            # Calculate P&L
            if signal['direction'] > 0:
                pnl_pct = ((exit_price - entry_price) / entry_price) * 100
            else:
                pnl_pct = ((entry_price - exit_price) / entry_price) * 100

            # Adjust for spread
            pnl_pct -= spread_pct * 100

            # Update stats
            total_signals += 1
            stats_by_symbol[symbol]['signals'] += 1

            if session not in stats_by_session:
                stats_by_session[session] = {'signals': 0, 'wins': 0, 'losses': 0}
            stats_by_session[session]['signals'] += 1

            if outcome == 'TP':
                wins += 1
                stats_by_symbol[symbol]['wins'] += 1
                stats_by_session[session]['wins'] += 1
            elif outcome == 'SL':
                losses += 1
                stats_by_symbol[symbol]['losses'] += 1
                stats_by_session[session]['losses'] += 1
            else:
                timeouts += 1

            # Store result
            results.append({
                'timestamp': str(bar_time),
                'symbol': symbol,
                'timeframe': 'M15',
                'direction': signal['direction'],
                'rsi': round(signal['rsi'], 2),
                'zscore': round(signal['zscore'], 4),
                'spread_pct': round(spread_pct * 100, 4),
                'atr_pct': round((atr / entry_price) * 100, 4),
                'hour_est': hour_est,
                'session': session,
                'ema20_distance_pct': round(signal['ema20_dist'], 4),
                'ema50_distance_pct': round(signal['ema50_dist'], 4),
                'momentum_5': round(signal['momentum_5'], 4),
                'entry_price': round(entry_price, 5),
                'sl_price': round(sl_price, 5),
                'tp_price': round(tp_price, 5),
                'outcome': outcome,
                'bars_held': bars_held,
                'pnl_pct': round(pnl_pct, 4),
                'entry_reason': signal['entry_reason']
            })

    # Save to CSV
    os.makedirs('logs', exist_ok=True)
    csv_path = 'logs/backtest_signals_m15.csv'

    if results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved to {csv_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("M15 BACKTEST RESULTS")
    print("=" * 60)

    print(f"\nTotal Signals: {total_signals}")

    if total_signals > 0:
        win_rate = (wins / total_signals) * 100
        print(f"Wins (TP hit): {wins} ({win_rate:.1f}%)")
        print(f"Losses (SL hit): {losses} ({(losses/total_signals)*100:.1f}%)")
        print(f"Timeouts: {timeouts} ({(timeouts/total_signals)*100:.1f}%)")

        # By session
        print("\n--- By Session ---")
        for session, stats in sorted(stats_by_session.items()):
            n = stats['signals']
            w = stats['wins']
            wr = (w / n * 100) if n > 0 else 0
            print(f"  {session:15} | {n:4} signals | {wr:5.1f}% win rate")

        # By symbol
        print("\n--- By Symbol ---")
        for symbol, stats in sorted(stats_by_symbol.items()):
            n = stats['signals']
            w = stats['wins']
            wr = (w / n * 100) if n > 0 else 0
            print(f"  {symbol:12} | {n:4} signals | {wr:5.1f}% win rate")
    else:
        print("No signals generated!")

    print("\n" + "=" * 60)

    return results


if __name__ == "__main__":
    run_backtest()
