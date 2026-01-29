#!/usr/bin/env python3
"""
ICT Strategy Volatility Threshold Analysis
Define minimum volatility requirements to filter false signals.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, time
from collections import defaultdict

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

def calculate_atr_analysis(symbol: str, start_date: datetime, end_date: datetime) -> dict:
    """Calculate ATR analysis for volatility threshold determination."""
    # Get 1H data for ATR calculation (more stable than M15)
    df = get_data(symbol, start_date, end_date)
    if len(df) < 100:
        return None
    
    # Calculate ATR on 1H timeframe
    df['high_low'] = df['high'] - df['low']
    df['high_close'] = abs(df['high'] - df['close'].shift(1))
    df['low_close'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)
    df['atr_14'] = df['tr'].rolling(window=14).mean()
    
    # Convert to pips based on symbol
    if 'JPY' in symbol:
        pip_multiplier = 100
    elif 'XAU' in symbol:
        pip_multiplier = 10
    else:
        pip_multiplier = 10000
    
    df['atr_pips'] = df['atr_14'] * pip_multiplier
    
    # Remove NaN values
    atr_data = df['atr_pips'].dropna()
    
    if len(atr_data) == 0:
        return None
    
    # Statistics
    avg_atr = atr_data.mean()
    median_atr = atr_data.median()
    std_atr = atr_data.std()
    min_atr = atr_data.min()
    max_atr = atr_data.max()
    
    # Percentiles
    p25 = atr_data.quantile(0.25)
    p75 = atr_data.quantile(0.75)
    p90 = atr_data.quantile(0.90)
    
    return {
        'avg_atr': avg_atr,
        'median_atr': median_atr,
        'std_atr': std_atr,
        'min_atr': min_atr,
        'max_atr': max_atr,
        'p25': p25,
        'p75': p75,
        'p90': p90,
        'total_periods': len(atr_data)
    }

def run_atr_filtered_backtest(symbol: str, df: pd.DataFrame, atr_threshold: float) -> dict:
    """Run backtest with ATR filter applied."""
    # Calculate ATR for filtering
    df['high_low'] = df['high'] - df['low']
    df['high_close'] = abs(df['high'] - df['close'].shift(1))
    df['low_close'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)
    df['atr_14'] = df['tr'].rolling(window=14).mean()
    
    # Convert to pips
    if 'JPY' in symbol:
        pip_multiplier = 100
    elif 'XAU' in symbol:
        pip_multiplier = 10
    else:
        pip_multiplier = 10000
    
    df['atr_pips'] = df['atr_14'] * pip_multiplier
    
    # Filter data based on ATR threshold
    filtered_df = df[df['atr_pips'] >= atr_threshold].copy()
    
    if len(filtered_df) < 100:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_r': 0,
            'original_periods': len(df),
            'filtered_periods': len(filtered_df),
            'filter_efficiency': len(filtered_df) / len(df)
        }
    
    # Run backtest on filtered data
    trades, stats = run_backtest_symbol(filtered_df, symbol)
    
    if trades:
        wins = sum(1 for t in trades if t.outcome == 'TP')
        losses = sum(1 for t in trades if t.outcome == 'SL')
        timeouts = sum(1 for t in trades if t.outcome == 'TIMEOUT')
        
        win_rate = wins / len(trades) * 100 if trades else 0
        total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
        total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        total_r = sum(t.actual_rr for t in trades)
        
        return {
            'total_trades': len(trades),
            'wins': wins,
            'losses': losses,
            'timeouts': timeouts,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_r': total_r,
            'original_periods': len(df),
            'filtered_periods': len(filtered_df),
            'filter_efficiency': len(filtered_df) / len(df)
        }
    else:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_r': 0,
            'original_periods': len(df),
            'filtered_periods': len(filtered_df),
            'filter_efficiency': len(filtered_df) / len(df)
        }

def run_volatility_threshold_analysis():
    """Analyze volatility thresholds for top performing symbols."""
    print("=" * 80)
    print("ICT STRATEGY VOLATILITY THRESHOLD ANALYSIS")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Period definitions
    period_2023_24 = (datetime(2023, 1, 1), datetime(2024, 12, 31))
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    
    # Top symbols from isolation test
    top_symbols = ['EURJPY', 'GBPJPY', 'USDJPY', 'USDCAD']
    
    results = {}
    
    for base_symbol in top_symbols:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        print(f"\n{'='*60}")
        print(f"[{symbol}] Analyzing volatility thresholds...")
        
        # ATR analysis for both periods
        atr_2023_24 = calculate_atr_analysis(symbol, *period_2023_24)
        atr_2025 = calculate_atr_analysis(symbol, *period_2025)
        
        if not atr_2023_24 or not atr_2025:
            print(f"  Insufficient ATR data for {symbol}")
            continue
        
        print(f"  2023-24 Avg ATR: {atr_2023_24['avg_atr']:.2f} pips")
        print(f"  2025 Avg ATR: {atr_2025['avg_atr']:.2f} pips")
        print(f"  ATR Change: {(atr_2025['avg_atr']/atr_2023_24['avg_atr']-1)*100:+.1f}%")
        
        # Test different ATR thresholds
        print(f"\n  Testing ATR thresholds...")
        
        # Get data for backtesting
        df_2023_24 = get_data(symbol, *period_2023_24)
        df_2025 = get_data(symbol, *period_2025)
        
        if len(df_2023_24) < 1000 or len(df_2025) < 1000:
            print(f"  Insufficient backtest data")
            continue
        
        # Test thresholds based on percentiles
        thresholds_to_test = [
            atr_2023_24['p25'] * 0.8,  # Very low
            atr_2023_24['p25'],        # 25th percentile
            atr_2023_24['median_atr'], # Median
            atr_2023_24['p75'],        # 75th percentile
            atr_2023_24['p90'] * 0.9   # High but not extreme
        ]
        
        threshold_results = []
        
        for threshold in thresholds_to_test:
            # Test on 2023-24
            result_2023_24 = run_atr_filtered_backtest(symbol, df_2023_24, threshold)
            result_2025 = run_atr_filtered_backtest(symbol, df_2025, threshold)
            
            threshold_results.append({
                'threshold': threshold,
                'result_2023_24': result_2023_24,
                'result_2025': result_2025
            })
            
            print(f"    Threshold {threshold:.1f} pips:")
            print(f"      2023-24: {result_2023_24['total_trades']} trades, PF={result_2023_24['profit_factor']:.2f}")
            print(f"      2025: {result_2025['total_trades']} trades, PF={result_2025['profit_factor']:.2f}")
        
        # Find optimal threshold
        best_threshold = None
        best_score = -1
        
        for tr in threshold_results:
            # Score based on 2025 performance and trade preservation
            r2025 = tr['result_2025']
            r2023_24 = tr['result_2023_24']
            
            if r2025['profit_factor'] > 2.0 and r2025['total_trades'] > 5:
                # Score: PF preservation + trade preservation
                pf_score = min(r2025['profit_factor'] / 3.0, 1.0)  # Normalize to 3.0 PF
                trade_score = min(r2025['total_trades'] / 20.0, 1.0)  # Normalize to 20 trades
                efficiency_score = r2025['filter_efficiency']
                
                total_score = (pf_score * 0.5 + trade_score * 0.3 + efficiency_score * 0.2)
                
                if total_score > best_score:
                    best_score = total_score
                    best_threshold = tr['threshold']
        
        # Store results
        results[symbol] = {
            'atr_2023_24': atr_2023_24,
            'atr_2025': atr_2025,
            'threshold_tests': threshold_results,
            'recommended_threshold': best_threshold,
            'best_score': best_score
        }
        
        print(f"\n  Recommended ATR Threshold: {best_threshold:.1f} pips")
        print(f"  Best Score: {best_score:.3f}")
    
    mt5.shutdown()
    
    # Summary
    print("\n" + "=" * 80)
    print("VOLATILITY THRESHOLD ANALYSIS SUMMARY")
    print("=" * 80)
    
    print(f"{'Symbol':<10} {'2023-24 ATR':<12} {'2025 ATR':<12} {'Change%':<10} {'Recommended':<12}")
    print("-" * 70)
    
    for symbol, result in results.items():
        atr_2023_24 = result['atr_2023_24']['avg_atr']
        atr_2025 = result['atr_2025']['avg_atr']
        change_pct = (atr_2025 / atr_2023_24 - 1) * 100
        threshold = result['recommended_threshold']
        
        print(f"{symbol:<10} {atr_2023_24:<12.1f} {atr_2025:<12.1f} {change_pct:<+10.1f} {threshold:<12.1f}")
    
    # Save results
    with open('backtest_results/volatility_threshold_analysis.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Analysis saved to: backtest_results/volatility_threshold_analysis.json")
    
    print("\n" + "=" * 80)
    print("VOLATILITY THRESHOLD ANALYSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_volatility_threshold_analysis()
