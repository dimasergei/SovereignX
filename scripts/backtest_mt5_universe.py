#!/usr/bin/env python3
"""
MT5 Universe Backtest - Pull REAL historical data from MetaTrader 5

This script:
1. Connects to MT5 terminal
2. Downloads max available H1 AND M15 data for each symbol
3. Runs mean reversion backtest with real data on BOTH timeframes
4. Outputs separate ranked tables for H1 and M15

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

# Alternative symbol names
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

# Timeframes to test
TIMEFRAMES = {
    'H1': {'mt5_tf': None, 'bars': 50000, 'max_hold': 50},   # Will set mt5.TIMEFRAME_H1
    'M15': {'mt5_tf': None, 'bars': 100000, 'max_hold': 200}, # Will set mt5.TIMEFRAME_M15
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
    """Generate mean reversion signal."""
    if len(close) < 30:
        return None

    rsi = compute_rsi(close, 14)
    momentum_5 = (close[-1] - close[-5]) / close[-5] * 100 if len(close) >= 5 else 0
    falling_fast = momentum_5 < -0.5
    rising_fast = momentum_5 > 0.5

    ma20 = np.mean(close[-20:])
    std20 = np.std(close[-20:])
    zscore = (close[-1] - ma20) / std20 if std20 > 0 else 0

    atr = compute_atr(high, low, close, 14)

    bullish_reversal = close[-1] > close[-2] and low[-1] < low[-2]
    bearish_reversal = close[-1] < close[-2] and high[-1] > high[-2]

    ema20 = compute_ema(close[-20:], 20) if len(close) >= 20 else close[-1]
    ema50 = compute_ema(close[-50:], 50) if len(close) >= 50 else close[-1]
    ema20_dist = ((close[-1] - ema20) / ema20) * 100
    ema50_dist = ((close[-1] - ema50) / ema50) * 100

    # LONG: Oversold bounce
    if rsi < 30 and zscore < -1.0 and bullish_reversal and not falling_fast:
        confidence = min(0.75, 0.50 + (30 - rsi) * 0.02 + abs(zscore) * 0.05)
        return {
            'direction': 1.0, 'confidence': confidence, 'rsi': rsi,
            'zscore': zscore, 'atr': atr, 'momentum_5': momentum_5,
            'ema20_dist': ema20_dist, 'ema50_dist': ema50_dist,
            'entry_reason': f'oversold_bounce_rsi{rsi:.0f}'
        }

    # SHORT: Overbought fade (NOT for crypto)
    if not is_crypto and rsi > 70 and zscore > 1.0 and bearish_reversal and not rising_fast:
        confidence = min(0.75, 0.50 + (rsi - 70) * 0.02 + abs(zscore) * 0.05)
        return {
            'direction': -1.0, 'confidence': confidence, 'rsi': rsi,
            'zscore': zscore, 'atr': atr, 'momentum_5': momentum_5,
            'ema20_dist': ema20_dist, 'ema50_dist': ema50_dist,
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

        if direction > 0:
            if low <= sl_price:
                return 'SL', i + 1, sl_price
            if high >= tp_price:
                return 'TP', i + 1, tp_price
        else:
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
    if mt5.symbol_info(base_symbol) is not None:
        return base_symbol

    no_suffix = base_symbol.replace('.x', '')
    if mt5.symbol_info(no_suffix) is not None:
        return no_suffix

    alternatives = SYMBOL_ALTERNATIVES.get(base_symbol, [])
    for alt in alternatives:
        if mt5.symbol_info(alt) is not None:
            return alt
        if mt5.symbol_info(alt + '.x') is not None:
            return alt + '.x'

    return None


def run_backtest_for_timeframe(
    symbol: str,
    config: Dict,
    df: pd.DataFrame,
    actual_spread_pct: float,
    timeframe: str,
    max_hold_bars: int
) -> Tuple[Dict, List[Dict]]:
    """Run backtest on a single symbol/timeframe combination."""

    is_crypto = config['type'] == 'crypto'
    results = []

    signals = 0
    wins = 0
    losses = 0
    timeouts = 0
    total_spread_impact = 0
    total_tp_distance = 0

    stats_by_session = {}
    stats_by_hour = {h: {'signals': 0, 'wins': 0} for h in range(24)}

    lookback = 50
    forward = max_hold_bars

    for i in range(lookback, len(df) - forward):
        hist = df.iloc[:i+1]
        close = hist['close'].values
        high = hist['high'].values
        low = hist['low'].values

        signal = mean_reversion_signal(close, high, low, symbol, is_crypto)

        if signal is None:
            continue

        bar_time = df.iloc[i]['time']
        hour_est = bar_time.hour

        session, is_dead_zone = get_session(hour_est)

        if is_dead_zone:
            continue

        entry_price = close[-1]
        atr = signal['atr']

        # Minimum distance based on symbol type
        if 'JPY' in symbol.upper():
            min_dist = 0.10
        elif config['type'] == 'metal':
            min_dist = 0.50
        elif config['type'] == 'index':
            min_dist = 5.0
        elif config['type'] == 'crypto':
            min_dist = entry_price * 0.001
        elif config['type'] == 'oil':
            min_dist = 0.10
        else:
            min_dist = 0.0010

        sl_distance = max(atr * STOP_LOSS_ATR_MULT, min_dist)
        tp_distance = max(atr * TAKE_PROFIT_ATR_MULT, min_dist)

        if signal['direction'] > 0:
            sl_price = entry_price - sl_distance
            tp_price = entry_price + tp_distance
        else:
            sl_price = entry_price + sl_distance
            tp_price = entry_price - tp_distance

        future_data = df.iloc[i+1:i+1+max_hold_bars]
        outcome, bars_held, exit_price = simulate_trade(
            future_data, entry_price, signal['direction'], sl_price, tp_price, max_hold_bars
        )

        spread_impact = actual_spread_pct / (tp_distance / entry_price) if tp_distance > 0 else 0
        total_spread_impact += spread_impact
        total_tp_distance += tp_distance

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

        results.append({
            'symbol': symbol,
            'timeframe': timeframe,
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
    summary = None
    if signals > 0:
        win_rate = (wins / signals) * 100
        avg_tp = total_tp_distance / signals if signals > 0 else 0
        avg_spread_vs_tp = (actual_spread_pct * entry_price / avg_tp * 100) if avg_tp > 0 else 0

        best_hours = sorted(
            [(h, s['wins']/s['signals']*100 if s['signals'] > 0 else 0, s['signals'])
             for h, s in stats_by_hour.items() if s['signals'] >= 5],
            key=lambda x: x[1], reverse=True
        )[:3]

        summary = {
            'symbol': symbol,
            'timeframe': timeframe,
            'type': config['type'],
            'bars': len(df),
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

    return summary, results


def print_rankings(summaries: List[Dict], timeframe: str):
    """Print ranked table for a timeframe."""
    print(f"\n{'Symbol':<12} {'Type':<8} {'Signals':>8} {'WR%':>8} {'Spread%':>10} {'Sprd/TP%':>10} {'Status':<15}")
    print("-" * 75)

    tradeable = []
    rejected = []

    for s in summaries:
        passes_wr = s['win_rate'] > 55
        passes_signals = s['signals'] >= 50
        passes_spread = s['avg_spread_vs_tp'] < 30

        if passes_wr and passes_signals and passes_spread:
            status = "✓ TRADEABLE"
            tradeable.append(s)
        else:
            reasons = []
            if not passes_wr:
                reasons.append("WR<55%")
            if not passes_signals:
                reasons.append("N<50")
            if not passes_spread:
                reasons.append("Sprd>30%")
            status = f"✗ {','.join(reasons)}"
            rejected.append(s)

        print(f"{s['symbol']:<12} {s['type']:<8} {s['signals']:>8} {s['win_rate']:>7.1f}% {s['spread_pct']:>9.3f}% {s['avg_spread_vs_tp']:>9.1f}% {status}")

    return tradeable


def run_backtest():
    """Run the comprehensive MT5 backtest on both H1 and M15."""
    print("=" * 75)
    print("MT5 UNIVERSE BACKTEST - H1 vs M15 COMPARISON")
    print("=" * 75)

    if not connect_mt5():
        print("\nFailed to connect to MT5. Exiting.")
        return

    # Set MT5 timeframe constants
    TIMEFRAMES['H1']['mt5_tf'] = mt5.TIMEFRAME_H1
    TIMEFRAMES['M15']['mt5_tf'] = mt5.TIMEFRAME_M15

    # Results storage
    all_results = []
    summaries_h1 = []
    summaries_m15 = []

    print("\n" + "-" * 75)
    print("FETCHING DATA AND RUNNING BACKTESTS")
    print("-" * 75)

    for base_symbol, config in SYMBOLS.items():
        symbol = find_valid_symbol(base_symbol)

        if symbol is None:
            print(f"\n[SKIP] {base_symbol} - Symbol not found in MT5")
            continue

        mt5.symbol_select(symbol, True)

        # Get actual spread
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info and symbol_info.bid > 0:
            actual_spread = symbol_info.spread * symbol_info.point
            actual_spread_pct = actual_spread / symbol_info.bid
        else:
            actual_spread_pct = config['spread_pct']

        print(f"\n[{symbol}] Spread: {actual_spread_pct*100:.4f}%")

        # Run backtest for each timeframe
        for tf_name, tf_config in TIMEFRAMES.items():
            print(f"  [{tf_name}] Fetching data...")

            df = get_mt5_data(symbol, tf_config['mt5_tf'], tf_config['bars'])

            if df.empty or len(df) < 100:
                print(f"    Insufficient data: {len(df)} bars")
                continue

            start_date = df['time'].iloc[0]
            end_date = df['time'].iloc[-1]
            days = (end_date - start_date).days

            print(f"    {len(df):,} bars ({days} days): {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

            summary, results = run_backtest_for_timeframe(
                symbol, config, df, actual_spread_pct, tf_name, tf_config['max_hold']
            )

            all_results.extend(results)

            if summary:
                if tf_name == 'H1':
                    summaries_h1.append(summary)
                else:
                    summaries_m15.append(summary)
                print(f"    Signals: {summary['signals']}, Win Rate: {summary['win_rate']:.1f}%")
            else:
                print(f"    No signals generated")

    mt5.shutdown()

    # Save all results to CSV
    os.makedirs('logs', exist_ok=True)
    csv_path = 'logs/backtest_mt5_universe.csv'

    if all_results:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n[CSV] All results saved to {csv_path}")

    # =========================================================================
    # H1 RANKINGS
    # =========================================================================
    print("\n" + "=" * 75)
    print("H1 TIMEFRAME RANKINGS")
    print("=" * 75)

    summaries_h1.sort(key=lambda x: x['win_rate'], reverse=True)
    tradeable_h1 = print_rankings(summaries_h1, 'H1')

    # =========================================================================
    # M15 RANKINGS
    # =========================================================================
    print("\n" + "=" * 75)
    print("M15 TIMEFRAME RANKINGS")
    print("=" * 75)

    summaries_m15.sort(key=lambda x: x['win_rate'], reverse=True)
    tradeable_m15 = print_rankings(summaries_m15, 'M15')

    # =========================================================================
    # COMPARISON SUMMARY
    # =========================================================================
    print("\n" + "=" * 75)
    print("H1 vs M15 COMPARISON")
    print("=" * 75)

    # Build comparison table
    all_symbols = set([s['symbol'] for s in summaries_h1] + [s['symbol'] for s in summaries_m15])

    h1_dict = {s['symbol']: s for s in summaries_h1}
    m15_dict = {s['symbol']: s for s in summaries_m15}

    print(f"\n{'Symbol':<12} {'H1 WR%':>10} {'H1 Sigs':>10} {'M15 WR%':>10} {'M15 Sigs':>10} {'Better':<8}")
    print("-" * 65)

    for symbol in sorted(all_symbols):
        h1 = h1_dict.get(symbol)
        m15 = m15_dict.get(symbol)

        h1_wr = f"{h1['win_rate']:.1f}%" if h1 else "-"
        h1_sigs = str(h1['signals']) if h1 else "-"
        m15_wr = f"{m15['win_rate']:.1f}%" if m15 else "-"
        m15_sigs = str(m15['signals']) if m15 else "-"

        if h1 and m15:
            better = "H1" if h1['win_rate'] > m15['win_rate'] else "M15"
            diff = abs(h1['win_rate'] - m15['win_rate'])
            better = f"{better} +{diff:.1f}%"
        elif h1:
            better = "H1 only"
        else:
            better = "M15 only"

        print(f"{symbol:<12} {h1_wr:>10} {h1_sigs:>10} {m15_wr:>10} {m15_sigs:>10} {better:<8}")

    # Final summary
    print("\n" + "=" * 75)
    print("FINAL TRADEABLE UNIVERSE")
    print("=" * 75)

    print(f"\nH1 Tradeable: {len(tradeable_h1)} symbols")
    for s in tradeable_h1:
        print(f"  {s['symbol']:<12} - {s['win_rate']:.1f}% WR")

    print(f"\nM15 Tradeable: {len(tradeable_m15)} symbols")
    for s in tradeable_m15:
        print(f"  {s['symbol']:<12} - {s['win_rate']:.1f}% WR")

    # Session breakdown for tradeable
    print("\n" + "-" * 75)
    print("SESSION BREAKDOWN (Tradeable Symbols Only)")
    print("-" * 75)

    for s in tradeable_h1:
        print(f"\n{s['symbol']} [H1]:")
        for session, stats in sorted(s['stats_by_session'].items()):
            if stats['signals'] > 0:
                wr = stats['wins'] / stats['signals'] * 100
                print(f"  {session:<12}: {stats['signals']:>4} signals, {wr:.1f}% WR")

    print("\n" + "=" * 75)

    return summaries_h1, summaries_m15


if __name__ == "__main__":
    run_backtest()
