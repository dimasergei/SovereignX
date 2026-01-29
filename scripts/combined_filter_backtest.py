#!/usr/bin/env python3
"""
ICT Strategy Combined Filter Backtest (2023-24)
Verify filters don't destroy performance on original backtest period.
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

# Filter parameters from previous analysis
ATR_THRESHOLDS = {
    'EURJPY': 6.6,
    'GBPJPY': 8.1,
    'USDJPY': 7.0,
    'USDCAD': 4.3
}

SESSION_FILTERS = {
    'EURJPY': ['asia', 'europe'],
    'GBPJPY': ['asia', 'europe', 'us'],
    'USDJPY': ['asia', 'europe', 'us'],
    'USDCAD': ['asia', 'europe']
}

def apply_combined_filters(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Apply ATR and session filters to dataframe."""
    filtered_df = df.copy()
    
    # Calculate ATR for volatility filter
    filtered_df['high_low'] = filtered_df['high'] - filtered_df['low']
    filtered_df['high_close'] = abs(filtered_df['high'] - filtered_df['close'].shift(1))
    filtered_df['low_close'] = abs(filtered_df['low'] - filtered_df['close'].shift(1))
    filtered_df['tr'] = filtered_df[['high_low', 'high_close', 'low_close']].max(axis=1)
    filtered_df['atr_14'] = filtered_df['tr'].rolling(window=14).mean()
    
    # Convert to pips
    if 'JPY' in symbol:
        pip_multiplier = 100
    elif 'XAU' in symbol:
        pip_multiplier = 10
    else:
        pip_multiplier = 10000
    
    filtered_df['atr_pips'] = filtered_df['atr_14'] * pip_multiplier
    
    # Apply ATR filter
    atr_threshold = ATR_THRESHOLDS.get(symbol, 5.0)
    filtered_df = filtered_df[filtered_df['atr_pips'] >= atr_threshold].copy()
    
    # Add session information
    filtered_df['hour'] = filtered_df.index.hour
    
    def get_session(hour):
        if 21 <= hour or hour <= 6:  # Asia
            return 'asia'
        elif 8 <= hour <= 17:  # Europe
            return 'europe'
        elif 13 <= hour <= 22:  # US
            return 'us'
        else:
            return 'other'
    
    filtered_df['session'] = filtered_df['hour'].apply(get_session)
    
    # Apply session filter
    allowed_sessions = SESSION_FILTERS.get(symbol, ['asia', 'europe', 'us'])
    filtered_df = filtered_df[filtered_df['session'].isin(allowed_sessions)].copy()
    
    return filtered_df

def run_filtered_backtest_comparison(symbol: str, start_date: datetime, end_date: datetime) -> dict:
    """Run comparison between original and filtered backtest."""
    # Get original data
    df = get_data(symbol, start_date, end_date)
    if len(df) < 1000:
        return None
    
    # Original backtest (no filters)
    original_trades, _ = run_backtest_symbol(df, symbol)
    
    # Filtered backtest
    filtered_df = apply_combined_filters(df, symbol)
    filtered_trades, _ = run_backtest_symbol(filtered_df, symbol)
    
    # Calculate original metrics
    original_metrics = {
        'total_trades': len(original_trades),
        'original_periods': len(df),
        'filtered_periods': len(df)  # No filtering applied
    }
    
    if original_trades:
        wins = sum(1 for t in original_trades if t.outcome == 'TP')
        losses = sum(1 for t in original_trades if t.outcome == 'SL')
        timeouts = sum(1 for t in original_trades if t.outcome == 'TIMEOUT')
        
        original_metrics.update({
            'wins': wins,
            'losses': losses,
            'timeouts': timeouts,
            'win_rate': wins / len(original_trades) * 100,
            'total_wins_pips': sum(t.pnl_pips for t in original_trades if t.outcome == 'TP'),
            'total_losses_pips': abs(sum(t.pnl_pips for t in original_trades if t.outcome == 'SL')),
            'total_r': sum(t.actual_rr for t in original_trades)
        })
        
        original_metrics['profit_factor'] = (original_metrics['total_wins_pips'] / 
                                            original_metrics['total_losses_pips'] if original_metrics['total_losses_pips'] > 0 else float('inf'))
        original_metrics['avg_rr'] = np.mean([t.actual_rr for t in original_trades])
        original_metrics['sharpe'] = (original_metrics['total_r'] / 
                                     (np.std([t.actual_rr for t in original_trades]) * np.sqrt(len(original_trades))) if len(original_trades) > 1 else 0)
    else:
        original_metrics.update({
            'wins': 0, 'losses': 0, 'timeouts': 0, 'win_rate': 0,
            'total_wins_pips': 0, 'total_losses_pips': 0, 'total_r': 0,
            'profit_factor': 0, 'avg_rr': 0, 'sharpe': 0
        })
    
    # Calculate filtered metrics
    filtered_metrics = {
        'total_trades': len(filtered_trades),
        'original_periods': len(df),
        'filtered_periods': len(filtered_df),
        'filter_efficiency': len(filtered_df) / len(df)
    }
    
    if filtered_trades:
        wins = sum(1 for t in filtered_trades if t.outcome == 'TP')
        losses = sum(1 for t in filtered_trades if t.outcome == 'SL')
        timeouts = sum(1 for t in filtered_trades if t.outcome == 'TIMEOUT')
        
        filtered_metrics.update({
            'wins': wins,
            'losses': losses,
            'timeouts': timeouts,
            'win_rate': wins / len(filtered_trades) * 100,
            'total_wins_pips': sum(t.pnl_pips for t in filtered_trades if t.outcome == 'TP'),
            'total_losses_pips': abs(sum(t.pnl_pips for t in filtered_trades if t.outcome == 'SL')),
            'total_r': sum(t.actual_rr for t in filtered_trades)
        })
        
        filtered_metrics['profit_factor'] = (filtered_metrics['total_wins_pips'] / 
                                            filtered_metrics['total_losses_pips'] if filtered_metrics['total_losses_pips'] > 0 else float('inf'))
        filtered_metrics['avg_rr'] = np.mean([t.actual_rr for t in filtered_trades])
        filtered_metrics['sharpe'] = (filtered_metrics['total_r'] / 
                                    (np.std([t.actual_rr for t in filtered_trades]) * np.sqrt(len(filtered_trades))) if len(filtered_trades) > 1 else 0)
    else:
        filtered_metrics.update({
            'wins': 0, 'losses': 0, 'timeouts': 0, 'win_rate': 0,
            'total_wins_pips': 0, 'total_losses_pips': 0, 'total_r': 0,
            'profit_factor': 0, 'avg_rr': 0, 'sharpe': 0
        })
    
    # Calculate changes
    trade_change = (filtered_metrics['total_trades'] / original_metrics['total_trades'] - 1) * 100 if original_metrics['total_trades'] > 0 else 0
    pf_change = (filtered_metrics['profit_factor'] / original_metrics['profit_factor'] - 1) * 100 if original_metrics['profit_factor'] > 0 else 0
    return_change = (filtered_metrics['total_r'] / original_metrics['total_r'] - 1) * 100 if original_metrics['total_r'] != 0 else 0
    
    return {
        'symbol': symbol,
        'original': original_metrics,
        'filtered': filtered_metrics,
        'changes': {
            'trade_change_pct': trade_change,
            'pf_change_pct': pf_change,
            'return_change_pct': return_change
        }
    }

def run_combined_filter_backtest():
    """Run combined filter backtest on 2023-24 data."""
    print("=" * 80)
    print("ICT STRATEGY COMBINED FILTER BACKTEST (2023-24)")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Period definition
    period_2023_24 = (datetime(2023, 1, 1), datetime(2024, 12, 31))
    
    # Top symbols
    top_symbols = ['EURJPY', 'GBPJPY', 'USDJPY', 'USDCAD']
    
    results = []
    aggregate_original = {'trades': 0, 'wins': 0, 'losses': 0, 'total_r': 0, 'total_wins_pips': 0, 'total_losses_pips': 0}
    aggregate_filtered = {'trades': 0, 'wins': 0, 'losses': 0, 'total_r': 0, 'total_wins_pips': 0, 'total_losses_pips': 0}
    
    print(f"\n{'Symbol':<10} {'Original':<10} {'Filtered':<10} {'Trade Δ':<8} {'PF Δ':<8} {'Return Δ':<9} {'Status'}")
    print("-" * 75)
    
    for base_symbol in top_symbols:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        print(f"[{symbol}] Running filtered backtest...")
        
        result = run_filtered_backtest_comparison(symbol, *period_2023_24)
        
        if result:
            results.append(result)
            
            # Add to aggregates
            orig = result['original']
            filt = result['filtered']
            
            aggregate_original['trades'] += orig['total_trades']
            aggregate_original['wins'] += orig['wins']
            aggregate_original['losses'] += orig['losses']
            aggregate_original['total_r'] += orig['total_r']
            aggregate_original['total_wins_pips'] += orig['total_wins_pips']
            aggregate_original['total_losses_pips'] += orig['total_losses_pips']
            
            aggregate_filtered['trades'] += filt['total_trades']
            aggregate_filtered['wins'] += filt['wins']
            aggregate_filtered['losses'] += filt['losses']
            aggregate_filtered['total_r'] += filt['total_r']
            aggregate_filtered['total_wins_pips'] += filt['total_wins_pips']
            aggregate_filtered['total_losses_pips'] += filt['total_losses_pips']
            
            # Determine status
            pf_filtered = filt['profit_factor']
            if pf_filtered >= 2.8:
                status = "✅ GOOD"
            elif pf_filtered >= 2.0:
                status = "⚠️ OK"
            else:
                status = "❌ POOR"
            
            print(f"{symbol:<10} {orig['total_trades']:<10} {filt['total_trades']:<10} "
                  f"{result['changes']['trade_change_pct']:+7.1f}% {result['changes']['pf_change_pct']:+7.1f}% "
                  f"{result['changes']['return_change_pct']:+8.1f}% {status}")
    
    mt5.shutdown()
    
    # Calculate aggregate metrics
    aggregate_original['win_rate'] = (aggregate_original['wins'] / aggregate_original['trades'] * 100) if aggregate_original['trades'] > 0 else 0
    aggregate_original['profit_factor'] = (aggregate_original['total_wins_pips'] / aggregate_original['total_losses_pips']) if aggregate_original['total_losses_pips'] > 0 else float('inf')
    aggregate_original['avg_rr'] = aggregate_original['total_r'] / aggregate_original['trades'] if aggregate_original['trades'] > 0 else 0
    
    aggregate_filtered['win_rate'] = (aggregate_filtered['wins'] / aggregate_filtered['trades'] * 100) if aggregate_filtered['trades'] > 0 else 0
    aggregate_filtered['profit_factor'] = (aggregate_filtered['total_wins_pips'] / aggregate_filtered['total_losses_pips']) if aggregate_filtered['total_losses_pips'] > 0 else float('inf')
    aggregate_filtered['avg_rr'] = aggregate_filtered['total_r'] / aggregate_filtered['trades'] if aggregate_filtered['trades'] > 0 else 0
    
    # Summary
    print("\n" + "=" * 80)
    print("COMBINED FILTER BACKTEST SUMMARY")
    print("=" * 80)
    
    print(f"\n{'AGGREGATE PERFORMANCE':<25}")
    print("-" * 50)
    print(f"{'Total Trades':<25} Original: {aggregate_original['trades']:3d} → Filtered: {aggregate_filtered['trades']:3d}")
    print(f"{'Trade Reduction':<25} {(aggregate_filtered['trades']/aggregate_original['trades']-1)*100:+.1f}%")
    print(f"{'Win Rate':<25} Original: {aggregate_original['win_rate']:5.1f}% → Filtered: {aggregate_filtered['win_rate']:5.1f}%")
    print(f"{'Profit Factor':<25} Original: {aggregate_original['profit_factor']:6.2f} → Filtered: {aggregate_filtered['profit_factor']:6.2f}")
    print(f"{'Total Return (R)':<25} Original: {aggregate_original['total_r']:+7.1f} → Filtered: {aggregate_filtered['total_r']:+7.1f}")
    print(f"{'Return Change':<25} {(aggregate_filtered['total_r']/aggregate_original['total_r']-1)*100:+.1f}%")
    
    # Decision gate
    filtered_pf = aggregate_filtered['profit_factor']
    trade_preservation = aggregate_filtered['trades'] / aggregate_original['trades']
    
    print(f"\n{'DECISION GATE':<25}")
    print("-" * 50)
    print(f"{'PF > 2.8':<25} {'✅ PASS' if filtered_pf >= 2.8 else '❌ FAIL'} ({filtered_pf:.2f})")
    print(f"{'Trade Preservation > 50%':<25} {'✅ PASS' if trade_preservation >= 0.5 else '❌ FAIL'} ({trade_preservation:.1%})")
    print(f"{'Return Preservation':<25} {'✅ PASS' if aggregate_filtered['total_r'] >= aggregate_original['total_r'] * 0.5 else '❌ FAIL'}")
    
    overall_pass = filtered_pf >= 2.8 and trade_preservation >= 0.5
    print(f"{'Overall':<25} {'✅ PASS' if overall_pass else '❌ FAIL'}")
    
    # Recommendations
    print(f"\n{'RECOMMENDATIONS':<25}")
    print("-" * 50)
    if overall_pass:
        print("✅ Filters are beneficial - proceed to 2025 forward test")
    elif filtered_pf >= 2.0:
        print("⚠️ Filters are neutral - consider loosening thresholds")
    else:
        print("❌ Filters too restrictive - adjust parameters and retry")
    
    # Save results
    final_results = {
        'aggregate_original': aggregate_original,
        'aggregate_filtered': aggregate_filtered,
        'individual_results': results,
        'decision_gate': {
            'pf_pass': filtered_pf >= 2.8,
            'trade_preservation_pass': trade_preservation >= 0.5,
            'overall_pass': overall_pass,
            'filtered_pf': filtered_pf,
            'trade_preservation': trade_preservation
        }
    }
    
    with open('backtest_results/combined_filter_2023_24.json', 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/combined_filter_2023_24.json")
    
    print("\n" + "=" * 80)
    print("COMBINED FILTER BACKTEST COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_combined_filter_backtest()
