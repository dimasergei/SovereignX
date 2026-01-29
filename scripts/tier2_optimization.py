#!/usr/bin/env python3
"""
Regime Filter Optimization for Tier 2 Symbols
Optimize ATR and session filters for expansion symbols.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 not installed")
    sys.exit(1)

from config import gft_account_3
from scripts.backtest_ict_multi_symbol import (
    SYMBOL_VARIANTS, TIMEFRAME, find_symbol, get_data, connect_mt5,
    run_backtest_symbol, Trade
)

# Tier 2 candidates for optimization
TIER_2_SYMBOLS = [
    'US30', 'BTCUSD', 'SPX500', 'AUDUSD', 'NAS100', 
    'NZDUSD', 'EURGBP', 'CADJPY'
]

def calculate_atr_analysis(symbol: str, start_date: datetime, end_date: datetime) -> dict:
    """Calculate ATR analysis for symbol."""
    df = get_data(symbol, start_date, end_date)
    if len(df) < 100:
        return None
    
    df['high_low'] = df['high'] - df['low']
    df['high_close'] = abs(df['high'] - df['close'].shift(1))
    df['low_close'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)
    df['atr_14'] = df['tr'].rolling(window=14).mean()
    
    if 'JPY' in symbol:
        pip_multiplier = 100
    elif 'XAU' in symbol or 'XAG' in symbol:
        pip_multiplier = 10
    elif 'BTC' in symbol or 'ETH' in symbol:
        pip_multiplier = 1
    else:
        pip_multiplier = 10000
    
    df['atr_pips'] = df['atr_14'] * pip_multiplier
    atr_data = df['atr_pips'].dropna()
    
    return {
        'avg_atr': atr_data.mean(),
        'median_atr': atr_data.median(),
        'std_atr': atr_data.std(),
        'p25': atr_data.quantile(0.25),
        'p75': atr_data.quantile(0.75)
    }

def apply_filters(df: pd.DataFrame, symbol: str, atr_threshold: float, sessions: list) -> pd.DataFrame:
    """Apply ATR and session filters."""
    filtered_df = df.copy()
    
    # ATR filter
    filtered_df['high_low'] = filtered_df['high'] - filtered_df['low']
    filtered_df['high_close'] = abs(filtered_df['high'] - filtered_df['close'].shift(1))
    filtered_df['low_close'] = abs(filtered_df['low'] - filtered_df['close'].shift(1))
    filtered_df['tr'] = filtered_df[['high_low', 'high_close', 'low_close']].max(axis=1)
    filtered_df['atr_14'] = filtered_df['tr'].rolling(window=14).mean()
    
    if 'JPY' in symbol:
        pip_multiplier = 100
    elif 'XAU' in symbol or 'XAG' in symbol:
        pip_multiplier = 10
    elif 'BTC' in symbol or 'ETH' in symbol:
        pip_multiplier = 1
    else:
        pip_multiplier = 10000
    
    filtered_df['atr_pips'] = filtered_df['atr_14'] * pip_multiplier
    filtered_df = filtered_df[filtered_df['atr_pips'] >= atr_threshold].copy()
    
    # Session filter
    filtered_df['hour'] = filtered_df.index.hour
    
    def get_session(hour):
        if 21 <= hour or hour <= 6: return 'asia'
        elif 8 <= hour <= 17: return 'europe'
        elif 13 <= hour <= 22: return 'us'
        else: return 'other'
    
    filtered_df['session'] = filtered_df['hour'].apply(get_session)
    filtered_df = filtered_df[filtered_df['session'].isin(sessions)].copy()
    
    return filtered_df

def test_filter_combination(symbol: str, atr_threshold: float, sessions: list, 
                           start_date: datetime, end_date: datetime) -> dict:
    """Test specific filter combination."""
    df = get_data(symbol, start_date, end_date)
    if len(df) < 1000:
        return None
    
    filtered_df = apply_filters(df, symbol, atr_threshold, sessions)
    if len(filtered_df) < 100:
        return {'trades': 0, 'pf': 0, 'wr': 0}
    
    trades, _ = run_backtest_symbol(filtered_df, symbol)
    
    if trades:
        wins = sum(1 for t in trades if t.outcome == 'TP')
        losses = sum(1 for t in trades if t.outcome == 'SL')
        
        wr = wins / len(trades) * 100 if trades else 0
        total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
        total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
        pf = total_wins / total_losses if total_losses > 0 else float('inf')
        
        return {
            'trades': len(trades),
            'wins': wins,
            'losses': losses,
            'wr': wr,
            'pf': pf,
            'atr_threshold': atr_threshold,
            'sessions': sessions
        }
    else:
        return {'trades': 0, 'pf': 0, 'wr': 0}

def optimize_symbol_filters(symbol: str):
    """Optimize filters for a single symbol."""
    print(f"\n[{symbol}] Optimizing filters...")
    
    # Periods
    period_2023_24 = (datetime(2023, 1, 1), datetime(2024, 12, 31))
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    
    # ATR analysis
    atr_2023_24 = calculate_atr_analysis(symbol, *period_2023_24)
    atr_2025 = calculate_atr_analysis(symbol, *period_2025)
    
    if not atr_2023_24:
        return None
    
    # Test thresholds
    base_atr = atr_2023_24['avg_atr']
    atr_thresholds = [base_atr * 0.8, base_atr * 1.0, base_atr * 1.2]
    
    # Session combinations
    session_combos = [
        ['asia'], ['europe'], ['us'],
        ['asia', 'europe'], ['asia', 'us'], ['europe', 'us'],
        ['asia', 'europe', 'us']
    ]
    
    best_config = None
    best_score = -1
    
    for atr_thresh in atr_thresholds:
        for sessions in session_combos:
            # Test on 2023-24
            result_2023_24 = test_filter_combination(symbol, atr_thresh, sessions, *period_2023_24)
            result_2025 = test_filter_combination(symbol, atr_thresh, sessions, *period_2025)
            
            if result_2023_24 and result_2025:
                # Score: 2025 PF priority (60%), trade preservation (40%)
                pf_score = min(result_2025['pf'] / 4.0, 1.0)
                trade_score = min(result_2025['trades'] / 15.0, 1.0)
                total_score = pf_score * 0.6 + trade_score * 0.4
                
                if total_score > best_score and result_2025['pf'] >= 2.0:
                    best_score = total_score
                    best_config = {
                        'atr_threshold': atr_thresh,
                        'sessions': sessions,
                        'result_2023_24': result_2023_24,
                        'result_2025': result_2025,
                        'score': total_score
                    }
    
    return best_config

def run_tier2_optimization():
    """Run optimization for all Tier 2 symbols."""
    print("=" * 80)
    print("TIER 2 SYMBOL FILTER OPTIMIZATION")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    results = {}
    
    for base_symbol in TIER_2_SYMBOLS:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        config = optimize_symbol_filters(symbol)
        
        if config:
            results[symbol] = config
            
            print(f"  Optimal: ATR={config['atr_threshold']:.1f}, Sessions={config['sessions']}")
            print(f"  2023-24: {config['result_2023_24']['trades']} trades, PF={config['result_2023_24']['pf']:.2f}")
            print(f"  2025: {config['result_2025']['trades']} trades, PF={config['result_2025']['pf']:.2f}")
    
    mt5.shutdown()
    
    # Summary
    print("\n" + "=" * 80)
    print("OPTIMIZATION SUMMARY")
    print("=" * 80)
    
    print(f"{'Symbol':<10} {'ATR Thresh':<12} {'Sessions':<20} {'2025 PF':<10} {'2025 Trades':<12} {'Recommend'}")
    print("-" * 80)
    
    approved_symbols = []
    
    for symbol, config in results.items():
        pf_2025 = config['result_2025']['pf']
        trades_2025 = config['result_2025']['trades']
        atr_thresh = config['atr_threshold']
        sessions = str(config['sessions'])
        
        if pf_2025 >= 2.5:
            rec = "ADD TO LIVE"
            approved_symbols.append(symbol)
        elif pf_2025 >= 2.0:
            rec = "MONITOR"
        else:
            rec = "SKIP"
        
        print(f"{symbol:<10} {atr_thresh:<12.1f} {sessions:<20} {pf_2025:<10.2f} {trades_2025:<12} {rec}")
    
    print(f"\nApproved for live trading: {len(approved_symbols)} symbols")
    print(f"Symbols: {', '.join(approved_symbols)}")
    
    # Save results
    with open('backtest_results/tier2_optimization.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/tier2_optimization.json")
    
    return results

if __name__ == "__main__":
    run_tier2_optimization()
