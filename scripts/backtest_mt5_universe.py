#!/usr/bin/env python3
"""
MT5 Universe Backtest - Pull REAL historical data from MetaTrader 5

This script:
1. Connects to MT5 terminal
2. Downloads max available H1 data for each symbol
3. Runs mean reversion backtest with real data
4. Outputs ranked table filtered by win rate criteria

Usage:
    python scripts/backtest_mt5_universe.py
"""

import os
import sys
import csv
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Try to import MT5
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    print("ERROR: MetaTrader5 package not installed. Run: pip install MetaTrader5")
    sys.exit(1)

# Import account config for MT5 credentials
from config import gft_account_2

# ============================================================================
# SYMBOL UNIVERSE TO TEST
# ============================================================================

# GFT uses .x suffix for all symbols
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
    'XAUUSD.x': {'type': 'metal', 'spread_pct': 0.0003},  # Gold ~30 cents on $2000
    'XAGUSD.x': {'type': 'metal', 'spread_pct': 0.001},   # Silver wider spread

    # Indices
    'US30.x': {'type': 'index', 'spread_pct': 0.0002},
    'NAS100.x': {'type': 'index', 'spread_pct': 0.0002},
    'SPX500.x': {'type': 'index', 'spread_pct': 0.0002},
    'GER40.x': {'type': 'index', 'spread_pct': 0.0003},

    # Crypto
    'BTCUSD.x': {'type': 'crypto', 'spread_pct': 0.001},  # 0.1% typical
    'ETHUSD.x': {'type': 'crypto', 'spread_pct': 0.0015}, # 0.15% typical

    # Oil
    'USOIL.x': {'type': 'oil', 'spread_pct': 0.0005},
    'UKOIL.x': {'type': 'oil', 'spread_pct': 0.0005},
}

# Alternative symbol names (some brokers don't use .x)
SYMBOL_ALTERNATIVES = {
    'US30.x': ['US30', 'DJ30', 'DJI30'],
    'NAS100.x': ['NAS100', 'USTEC', 'NDX100'],
    'SPX500.x': ['SPX500', 'US500', 'SP500'],
    'GER40.x': ['GER40', 'DE40', 'DAX40', 'GER30'],
    'BTCUSD.x': ['BTCUSD', 'BTC/USD'],
    'ETHUSD.x': ['ETHUSD', 'ETH/USD'],
    'USOIL.x': ['USOIL', 'WTI', 'CRUDEOIL', 'USOUSD'],
    'UKOIL.x': ['UKOIL', 'BRENT', 'UKOUSD'],
}

# ATR multipliers (1:1 R:R for mean reversion)
STOP_LOSS_ATR_MULT = 1.0
TAKE_PROFIT_ATR_MULT = 1.0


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


def mean_reversion_signal(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    symbol: str,
    is_crypto: bool = False
) -> Optional[Dict]:
    """
    Generate mean reversion signal.

    For crypto: Only LONG signals (no shorting crypto).
    """
    if len(close) < 30:
        return None

    # RSI for oversold/overbought
    rsi = compute_rsi(close, 14)

    # Momentum filter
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

    # EMA calculations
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

    # SHORT: Overbought fade (NOT for crypto)
    if not is_crypto and rsi > 70 and zscore > 1.0 and bearish_reversal and not rising_fast:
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
    df_future: pd.DataFrame,
    entry_price: float,
    direction: float,
    sl_price: float,
    tp_price: float,
    max_bars: int = 50
) -> Tuple[str, int, float]:
    """Simulate trade by looking forward in data."""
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
    """Connect to MT5 terminal."""
    print("\n[MT5] Connecting to MetaTrader 5...")

    if not mt5.initialize(
        path=gft_account_2.MT5_PATH,
        login=gft_account_2.MT5_LOGIN,
        password=gft_account_2.MT5_PASSWORD,
        server=gft_account_2.MT5_SERVER
    ):
        print(f"[MT5] Failed to connect: {mt5.last_error()}")
        return False

    account_info = mt5.account_info()
    if account_info:
        print(f"[MT5] Connected to {account_info.server}")
        print(f"[MT5] Account: {account_info.login} ({account_info.name})")
        print(f"[MT5] Balance: ${account_info.balance:,.2f}")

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
    """Find a valid symbol name in MT5."""
    # Try the base symbol first
    if mt5.symbol_info(base_symbol) is not None:
        return base_symbol

    # Try without .x suffix
    no_suffix = base_symbol.replace('.x', '')
    if mt5.symbol_info(no_suffix) is not None:
        return no_suffix

    # Try alternatives
    alternatives = SYMBOL_ALTERNATIVES.get(base_symbol, [])
    for alt in alternatives:
        if mt5.symbol_info(alt) is not None:
            return alt
        # Also try with .x suffix
        if mt5.symbol_info(alt + '.x') is not None:
            return alt + '.x'

    return None


def run_backtest():
    """Run the comprehensive MT5 backtest."""
    print("=" * 70)
    print("MT5 UNIVERSE BACKTEST - REAL HISTORICAL DATA")
    print("=" * 70)

    # Connect to MT5
    if not connect_mt5():
        print("\nFailed to connect to MT5. Exiting.")
        return

    # Results storage
    all_results = []
    symbol_summaries = []

    # MT5 timeframe constant for H1
    MT5_H1 = mt5.TIMEFRAME_H1

    print("\n" + "-" * 70)
    print("FETCHING DATA AND RUNNING BACKTESTS")
    print("-" * 70)

    for base_symbol, config in SYMBOLS.items():
        # Find valid symbol name
        symbol = find_valid_symbol(base_symbol)

        if symbol is None:
            print(f"\n[SKIP] {base_symbol} - Symbol not found in MT5")
            continue

        # Enable symbol for data access
        mt5.symbol_select(symbol, True)

        print(f"\n[{symbol}] Fetching H1 data...")

        # Get max available data (request a lot, MT5 will return what's available)
        df = get_mt5_data(symbol, MT5_H1, 50000)

        if df.empty or len(df) < 100:
            print(f"  Insufficient data: {len(df)} bars")
            continue

        # Calculate date range
        start_date = df['time'].iloc[0]
        end_date = df['time'].iloc[-1]
        days = (end_date - start_date).days

        print(f"  Loaded {len(df):,} bars ({days} days)")
        print(f"  Date range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

        # Get actual spread from MT5
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info:
            actual_spread_points = symbol_info.spread
            point = symbol_info.point
            actual_spread = actual_spread_points * point
            price = symbol_info.bid if symbol_info.bid > 0 else df['close'].iloc[-1]
            actual_spread_pct = actual_spread / price if price > 0 else config['spread_pct']
            print(f"  Current spread: {actual_spread_points} points ({actual_spread_pct*100:.4f}%)")
        else:
            actual_spread_pct = config['spread_pct']

        # Determine if crypto (no shorting)
        is_crypto = config['type'] == 'crypto'

        # Run backtest
        signals = 0
        wins = 0
        losses = 0
        timeouts = 0
        total_spread_impact = 0
        total_tp_distance = 0

        stats_by_session = {}
        stats_by_hour = {h: {'signals': 0, 'wins': 0} for h in range(24)}

        for i in range(50, len(df) - 50):
            hist = df.iloc[:i+1]
            close = hist['close'].values
            high = hist['high'].values
            low = hist['low'].values

            signal = mean_reversion_signal(close, high, low, symbol, is_crypto)

            if signal is None:
                continue

            # Get bar time
            bar_time = df.iloc[i]['time']
            hour_est = bar_time.hour  # Assuming server time is close to EST

            session, is_dead_zone = get_session(hour_est)

            # Skip dead zone
            if is_dead_zone:
                continue

            # Calculate entry, SL, TP
            entry_price = close[-1]
            atr = signal['atr']

            # Minimum distance based on symbol type
            if 'JPY' in symbol.upper():
                min_dist = 0.10
            elif config['type'] == 'metal':
                min_dist = 0.50  # Gold/Silver
            elif config['type'] == 'index':
                min_dist = 5.0   # Indices
            elif config['type'] == 'crypto':
                min_dist = entry_price * 0.001  # 0.1% of price
            elif config['type'] == 'oil':
                min_dist = 0.10  # Oil
            else:
                min_dist = 0.0010  # Forex

            sl_distance = max(atr * STOP_LOSS_ATR_MULT, min_dist)
            tp_distance = max(atr * TAKE_PROFIT_ATR_MULT, min_dist)

            if signal['direction'] > 0:
                sl_price = entry_price - sl_distance
                tp_price = entry_price + tp_distance
            else:
                sl_price = entry_price + sl_distance
                tp_price = entry_price - tp_distance

            # Simulate trade
            future_data = df.iloc[i+1:i+51]
            outcome, bars_held, exit_price = simulate_trade(
                future_data, entry_price, signal['direction'], sl_price, tp_price
            )

            # Track spread impact
            spread_impact = actual_spread_pct / (tp_distance / entry_price) if tp_distance > 0 else 0
            total_spread_impact += spread_impact
            total_tp_distance += tp_distance

            # Update stats
            signals += 1
            stats_by_hour[hour_est]['signals'] += 1

            if session not in stats_by_session:
                stats_by_session[session] = {'signals': 0, 'wins': 0, 'losses': 0}
            stats_by_session[session]['signals'] += 1

            if outcome == 'TP':
                wins += 1
                stats_by_session[session]['wins'] += 1
                stats_by_hour[hour_est]['wins'] += 1
            elif outcome == 'SL':
                losses += 1
                stats_by_session[session]['losses'] += 1
            else:
                timeouts += 1

            # Store result for CSV
            all_results.append({
                'symbol': symbol,
                'timestamp': str(bar_time),
                'direction': signal['direction'],
                'rsi': round(signal['rsi'], 2),
                'zscore': round(signal['zscore'], 4),
                'hour_est': hour_est,
                'session': session,
                'outcome': outcome,
                'spread_pct': round(actual_spread_pct * 100, 4),
            })

        # Calculate summary
        if signals > 0:
            win_rate = (wins / signals) * 100
            avg_spread_impact = (total_spread_impact / signals) * 100
            avg_tp = total_tp_distance / signals if signals > 0 else 0
            avg_spread_vs_tp = (actual_spread_pct * entry_price / avg_tp * 100) if avg_tp > 0 else 0

            # Best hours
            best_hours = sorted(
                [(h, s['wins']/s['signals']*100 if s['signals'] > 0 else 0, s['signals'])
                 for h, s in stats_by_hour.items() if s['signals'] >= 5],
                key=lambda x: x[1], reverse=True
            )[:3]

            summary = {
                'symbol': symbol,
                'type': config['type'],
                'bars': len(df),
                'days': days,
                'signals': signals,
                'win_rate': win_rate,
                'wins': wins,
                'losses': losses,
                'timeouts': timeouts,
                'spread_pct': actual_spread_pct * 100,
                'avg_spread_vs_tp': avg_spread_vs_tp,
                'best_hours': best_hours,
                'stats_by_session': stats_by_session,
            }
            symbol_summaries.append(summary)

            print(f"  Signals: {signals}, Win Rate: {win_rate:.1f}%, Spread/TP: {avg_spread_vs_tp:.1f}%")
        else:
            print(f"  No signals generated")

    # Disconnect MT5
    mt5.shutdown()

    # Save all results to CSV
    os.makedirs('logs', exist_ok=True)
    csv_path = 'logs/backtest_mt5_universe.csv'

    if all_results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n[CSV] Results saved to {csv_path}")

    # Print final summary
    print("\n" + "=" * 70)
    print("BACKTEST RESULTS - RANKED BY WIN RATE")
    print("=" * 70)

    # Sort by win rate
    symbol_summaries.sort(key=lambda x: x['win_rate'], reverse=True)

    # Print table header
    print(f"\n{'Symbol':<12} {'Type':<8} {'Signals':>8} {'WR%':>8} {'Spread%':>10} {'Sprd/TP%':>10} {'Status':<12}")
    print("-" * 70)

    tradeable = []
    rejected = []

    for s in symbol_summaries:
        # Check criteria
        passes_wr = s['win_rate'] > 55
        passes_signals = s['signals'] >= 50
        passes_spread = s['avg_spread_vs_tp'] < 30

        if passes_wr and passes_signals and passes_spread:
            status = "✓ TRADEABLE"
            tradeable.append(s)
        else:
            reasons = []
            if not passes_wr:
                reasons.append(f"WR<55%")
            if not passes_signals:
                reasons.append(f"N<50")
            if not passes_spread:
                reasons.append(f"Sprd>30%")
            status = f"✗ {','.join(reasons)}"
            rejected.append(s)

        print(f"{s['symbol']:<12} {s['type']:<8} {s['signals']:>8} {s['win_rate']:>7.1f}% {s['spread_pct']:>9.3f}% {s['avg_spread_vs_tp']:>9.1f}% {status}")

    # Summary
    print("\n" + "=" * 70)
    print("TRADEABLE UNIVERSE")
    print("=" * 70)

    if tradeable:
        print(f"\n{len(tradeable)} symbols passed all criteria:\n")
        for s in tradeable:
            print(f"  {s['symbol']:<12} - {s['win_rate']:.1f}% WR, {s['signals']} signals")

            # Print session breakdown
            for session, stats in sorted(s['stats_by_session'].items()):
                if stats['signals'] > 0:
                    wr = stats['wins'] / stats['signals'] * 100
                    print(f"    {session:<12}: {stats['signals']:>4} signals, {wr:.1f}% WR")

            # Print best hours
            if s['best_hours']:
                hours_str = ', '.join([f"{h}:00 ({wr:.0f}%)" for h, wr, n in s['best_hours']])
                print(f"    Best hours: {hours_str}")
            print()
    else:
        print("\nNo symbols passed all criteria!")

    print("=" * 70)

    return symbol_summaries


if __name__ == "__main__":
    run_backtest()
