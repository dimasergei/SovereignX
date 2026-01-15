#!/usr/bin/env python3
"""
TREND Strategy Backtest Script - H1 Timeframe

Runs historical backtest of the TREND following strategy on AUDUSD and USDCAD.
Outputs results to logs/backtest_signals_trend.csv.

Usage:
    python scripts/backtest_trend.py
"""

import os
import sys
import csv
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Symbols to backtest - only the 70% WR mean reversion pairs
SYMBOLS = ['AUDUSD.x', 'USDCAD.x']

# ATR multipliers for TREND strategy (uses 1.5x stops, 2x TP)
STOP_LOSS_ATR_MULT = 1.5
TAKE_PROFIT_ATR_MULT = 3.0  # 2:1 R:R

# Spread estimates by session (as % of price)
SPREAD_ESTIMATES = {
    'asian': 0.0002,
    'london': 0.00025,
    'ny_morning': 0.00025,
    'ny_afternoon': 0.0003,
    'dead_zone': 0.0004,
}


def get_session(hour_est: int) -> Tuple[str, bool]:
    """Get trading session and whether it's in dead zone."""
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


def compute_ema(data: np.ndarray, period: int) -> float:
    """Compute EMA."""
    if len(data) == 0:
        return 0
    alpha = 2 / (period + 1)
    result = data[0]
    for val in data[1:]:
        result = alpha * val + (1 - alpha) * result
    return result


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


def trend_signal(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    symbol: str
) -> Optional[Dict]:
    """
    Generate TREND signal - EXACT SAME LOGIC AS LIVE.

    LONG: Price above EMA50 with positive slope, pullback or momentum entry
    SHORT: Price below EMA50 with negative slope, pullback or momentum entry
    """
    if len(close) < 60:
        return None

    # EMAs
    ema20 = compute_ema(close, 20)
    ema50 = compute_ema(close, 50)

    # MACRO TREND DETECTION
    ema50_10_bars_ago = compute_ema(close[:-10], 50) if len(close) > 60 else ema50
    ema50_slope = (ema50 - ema50_10_bars_ago) / ema50_10_bars_ago * 100

    macro_bullish = close[-1] > ema50 and ema50_slope > 0
    macro_bearish = close[-1] < ema50 and ema50_slope < 0

    # RSI for confirmation
    rsi = compute_rsi(close, 14)

    # Volume for confirmation
    vol_spike = False
    if volume is not None and len(volume) >= 20:
        avg_vol = np.mean(volume[-20:])
        vol_spike = volume[-1] > avg_vol * 1.5 if avg_vol > 0 else False

    # ATR for stops
    atr = compute_atr(high, low, close, 14)

    # THRESHOLDS (same as live)
    SLOPE_THRESHOLD = 0.0005  # 0.05%
    PULLBACK_ZONE = 0.005     # 0.5% from EMA20

    # EMA distances for logging
    ema20_dist = ((close[-1] - ema20) / ema20) * 100
    ema50_dist = ((close[-1] - ema50) / ema50) * 100

    # LONG: Price above EMA50 with positive slope
    if macro_bullish and ema50_slope > SLOPE_THRESHOLD:
        near_ema20 = abs(close[-1] - ema20) / ema20 < PULLBACK_ZONE
        above_ema50 = close[-1] > ema50

        pullback_entry = near_ema20 or close[-1] < ema20
        momentum_entry = close[-1] > close[-2] > close[-3]  # 2 green candles

        if above_ema50 and (pullback_entry or momentum_entry):
            confirmations = 0
            confirm_reasons = []

            if momentum_entry:
                confirmations += 1
                confirm_reasons.append("momentum")

            if rsi < 70:
                confirmations += 1
                confirm_reasons.append(f"rsi_{rsi:.0f}")

            if vol_spike:
                confirmations += 1
                confirm_reasons.append("vol_spike")

            if confirmations >= 1:
                confidence = 0.50 + confirmations * 0.15
                return {
                    'direction': 1.0,
                    'confidence': min(confidence, 0.85),
                    'rsi': rsi,
                    'ema50_slope': ema50_slope,
                    'atr': atr,
                    'ema20_dist': ema20_dist,
                    'ema50_dist': ema50_dist,
                    'confirmations': confirmations,
                    'entry_reason': f"trend_long_{'+'.join(confirm_reasons)}"
                }

    # SHORT: Price below EMA50 with negative slope
    elif macro_bearish and ema50_slope < -SLOPE_THRESHOLD:
        near_ema20 = abs(close[-1] - ema20) / ema20 < PULLBACK_ZONE
        below_ema50 = close[-1] < ema50

        pullback_entry = near_ema20 or close[-1] > ema20
        momentum_entry = close[-1] < close[-2] < close[-3]  # 2 red candles

        if below_ema50 and (pullback_entry or momentum_entry):
            confirmations = 0
            confirm_reasons = []

            if momentum_entry:
                confirmations += 1
                confirm_reasons.append("momentum")

            if rsi > 30:
                confirmations += 1
                confirm_reasons.append(f"rsi_{rsi:.0f}")

            if vol_spike:
                confirmations += 1
                confirm_reasons.append("vol_spike")

            if confirmations >= 1:
                confidence = 0.50 + confirmations * 0.15
                return {
                    'direction': -1.0,
                    'confidence': min(confidence, 0.85),
                    'rsi': rsi,
                    'ema50_slope': ema50_slope,
                    'atr': atr,
                    'ema20_dist': ema20_dist,
                    'ema50_dist': ema50_dist,
                    'confirmations': confirmations,
                    'entry_reason': f"trend_short_{'+'.join(confirm_reasons)}"
                }

    return None


def simulate_trade(
    df_future: 'pd.DataFrame',
    entry_price: float,
    direction: float,
    sl_price: float,
    tp_price: float,
    max_bars: int = 50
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
    """Run the TREND backtest."""
    import pandas as pd
    from data.paper_fetcher import PaperDataFetcher

    print("=" * 60)
    print("TREND STRATEGY BACKTEST - H1 TIMEFRAME")
    print("=" * 60)
    print(f"Symbols: {', '.join(SYMBOLS)}")
    print(f"Timeframe: H1")
    print(f"R:R: 2:1 (1.5 ATR SL, 3 ATR TP)")
    print(f"Period: 2 years")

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

        # Fetch 2 years of H1 data (~17,500 bars)
        df = fetcher.get_historical_bars(symbol, 'H1', 17500)

        if df.empty or len(df) < 100:
            print(f"  Insufficient data for {symbol} ({len(df)} bars)")
            continue

        print(f"  Loaded {len(df)} bars ({len(df)/24:.0f} days)")

        # Initialize symbol stats
        if symbol not in stats_by_symbol:
            stats_by_symbol[symbol] = {'signals': 0, 'wins': 0, 'losses': 0}

        # Get volume if available
        has_volume = 'volume' in df.columns

        # Walk through data
        for i in range(60, len(df) - 50):  # Need lookback and forward data
            hist = df.iloc[:i+1]
            close = hist['close'].values
            high = hist['high'].values
            low = hist['low'].values
            volume = hist['volume'].values if has_volume else None

            # Check for signal
            signal = trend_signal(close, high, low, volume, symbol)

            if signal is None:
                continue

            # Get current bar time for session check
            current_bar = df.iloc[i]
            bar_time = current_bar['time'] if 'time' in current_bar else datetime.now()

            # Get hour (EST)
            if hasattr(bar_time, 'hour'):
                hour_est = bar_time.hour
            else:
                hour_est = (i % 24)

            session, is_dead_zone = get_session(hour_est)

            # Skip dead zone signals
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

            # Simulate trade
            future_data = df.iloc[i+1:i+51]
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
                'timeframe': 'H1',
                'strategy': 'TREND',
                'direction': signal['direction'],
                'rsi': round(signal['rsi'], 2),
                'ema50_slope': round(signal['ema50_slope'], 4),
                'spread_pct': round(spread_pct * 100, 4),
                'atr_pct': round((atr / entry_price) * 100, 4),
                'hour_est': hour_est,
                'session': session,
                'ema20_distance_pct': round(signal['ema20_dist'], 4),
                'ema50_distance_pct': round(signal['ema50_dist'], 4),
                'confirmations': signal['confirmations'],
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
    csv_path = 'logs/backtest_signals_trend.csv'

    if results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved to {csv_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("TREND BACKTEST RESULTS")
    print("=" * 60)

    print(f"\nTotal Signals: {total_signals}")

    if total_signals > 0:
        win_rate = (wins / total_signals) * 100
        print(f"Wins (TP hit): {wins} ({win_rate:.1f}%)")
        print(f"Losses (SL hit): {losses} ({(losses/total_signals)*100:.1f}%)")
        print(f"Timeouts: {timeouts} ({(timeouts/total_signals)*100:.1f}%)")

        # Expected value calculation (2:1 R:R)
        # Win: +2R, Loss: -1R
        ev_per_trade = (win_rate/100 * 2) - ((100-win_rate)/100 * 1)
        print(f"\nExpected Value: {ev_per_trade:.2f}R per trade")
        print(f"  (Win = +2R, Loss = -1R with 2:1 R:R)")

        # By session
        print("\n--- By Session ---")
        for session, stats in sorted(stats_by_session.items()):
            n = stats['signals']
            w = stats['wins']
            wr = (w / n * 100) if n > 0 else 0
            ev = (wr/100 * 2) - ((100-wr)/100 * 1)
            print(f"  {session:15} | {n:4} signals | {wr:5.1f}% WR | EV: {ev:+.2f}R")

        # By symbol
        print("\n--- By Symbol ---")
        for symbol, stats in sorted(stats_by_symbol.items()):
            n = stats['signals']
            w = stats['wins']
            wr = (w / n * 100) if n > 0 else 0
            ev = (wr/100 * 2) - ((100-wr)/100 * 1)
            print(f"  {symbol:12} | {n:4} signals | {wr:5.1f}% WR | EV: {ev:+.2f}R")

        # Breakeven calculation
        print("\n--- Breakeven Analysis ---")
        print(f"  At 2:1 R:R, breakeven WR = 33.3%")
        print(f"  Current WR: {win_rate:.1f}% -> {'PROFITABLE' if win_rate > 33.3 else 'UNPROFITABLE'}")
    else:
        print("No signals generated!")

    print("\n" + "=" * 60)

    return results


if __name__ == "__main__":
    run_backtest()
