#!/usr/bin/env python3
"""
ICT Strategy Forward Test on 2025 Data WITH Filters
Confirm filters restore trade frequency and maintain profitability in 2025.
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

def run_2025_filtered_backtest(symbol: str, start_date: datetime, end_date: datetime) -> dict:
    """Run filtered backtest on 2025 data."""
    # Get 2025 data
    df = get_data(symbol, start_date, end_date)
    if len(df) < 1000:
        return None
    
    # Apply filters
    filtered_df = apply_combined_filters(df, symbol)
    
    # Run backtest on filtered data
    trades, _ = run_backtest_symbol(filtered_df, symbol)
    
    if trades:
        wins = sum(1 for t in trades if t.outcome == 'TP')
        losses = sum(1 for t in trades if t.outcome == 'SL')
        timeouts = sum(1 for t in trades if t.outcome == 'TIMEOUT')
        
        win_rate = wins / len(trades) * 100 if trades else 0
        total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
        total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        total_r = sum(t.actual_rr for t in trades)
        avg_rr = np.mean([t.actual_rr for t in trades])
        sharpe = total_r / (np.std([t.actual_rr for t in trades]) * np.sqrt(len(trades))) if len(trades) > 1 else 0
        
        return {
            'total_trades': len(trades),
            'wins': wins,
            'losses': losses,
            'timeouts': timeouts,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_r': total_r,
            'avg_rr': avg_rr,
            'sharpe': sharpe,
            'original_periods': len(df),
            'filtered_periods': len(filtered_df),
            'filter_efficiency': len(filtered_df) / len(df)
        }
    else:
        return {
            'total_trades': 0,
            'wins': 0,
            'losses': 0,
            'timeouts': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_r': 0,
            'avg_rr': 0,
            'sharpe': 0,
            'original_periods': len(df),
            'filtered_periods': len(filtered_df),
            'filter_efficiency': len(filtered_df) / len(df)
        }

def run_2025_forward_test():
    """Run forward test on 2025 data with filters."""
    print("=" * 80)
    print("ICT STRATEGY FORWARD TEST ON 2025 DATA WITH FILTERS")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Period definition
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    
    # Top symbols
    top_symbols = ['EURJPY', 'GBPJPY', 'USDJPY', 'USDCAD']
    
    results = []
    aggregate_2025 = {'trades': 0, 'wins': 0, 'losses': 0, 'total_r': 0, 'total_wins_pips': 0, 'total_losses_pips': 0}
    
    # Load 2023-24 baseline for comparison
    try:
        with open('backtest_results/combined_filter_2023_24.json', 'r') as f:
            baseline_2023_24 = json.load(f)
        baseline_trades = baseline_2023_24['aggregate_filtered']['trades']
        baseline_return = baseline_2023_24['aggregate_filtered']['total_r']
    except:
        baseline_trades = 66  # From previous output
        baseline_return = 215.1
    
    print(f"\n{'Symbol':<10} {'2025 Trades':<12} {'2025 PF':<8} {'2025 Return':<12} {'vs 2023-24':<12} {'Recommend'}")
    print("-" * 75)
    
    for base_symbol in top_symbols:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        print(f"[{symbol}] Running 2025 filtered backtest...")
        
        result = run_2025_filtered_backtest(symbol, *period_2025)
        
        if result:
            # Add to aggregates
            aggregate_2025['trades'] += result['total_trades']
            aggregate_2025['wins'] += result['wins']
            aggregate_2025['losses'] += result['losses']
            aggregate_2025['total_r'] += result['total_r']
            
            # Calculate recommendation
            pf = result['profit_factor']
            trades = result['total_trades']
            
            if pf >= 2.5 and trades >= 5:
                recommendation = "✅ GO"
            elif pf >= 2.0 and trades >= 3:
                recommendation = "⚠️ MONITOR"
            else:
                recommendation = "❌ NO-GO"
            
            # Calculate vs baseline (per symbol average)
            baseline_trades_per_symbol = baseline_trades / len(top_symbols)
            baseline_return_per_symbol = baseline_return / len(top_symbols)
            
            trade_vs_baseline = (trades / baseline_trades_per_symbol - 1) * 100 if baseline_trades_per_symbol > 0 else 0
            
            results.append({
                'symbol': symbol,
                'result': result,
                'recommendation': recommendation,
                'trade_vs_baseline': trade_vs_baseline
            })
            
            print(f"{symbol:<10} {trades:<12} {pf:<8.2f} {result['total_r']:+12.1f} {trade_vs_baseline:+11.1f}% {recommendation}")
    
    mt5.shutdown()
    
    # Calculate aggregate metrics
    aggregate_2025['win_rate'] = (aggregate_2025['wins'] / aggregate_2025['trades'] * 100) if aggregate_2025['trades'] > 0 else 0
    aggregate_2025['profit_factor'] = (aggregate_2025['total_wins_pips'] / aggregate_2025['total_losses_pips']) if aggregate_2025['total_losses_pips'] > 0 else float('inf')
    aggregate_2025['avg_rr'] = aggregate_2025['total_r'] / aggregate_2025['trades'] if aggregate_2025['trades'] > 0 else 0
    
    # Summary
    print("\n" + "=" * 80)
    print("2025 FORWARD TEST SUMMARY")
    print("=" * 80)
    
    # Calculate vs baseline
    trade_restoration = aggregate_2025['trades'] / baseline_trades
    return_vs_baseline = aggregate_2025['total_r'] / baseline_return
    
    print(f"\n{'AGGREGATE 2025 PERFORMANCE':<30}")
    print("-" * 50)
    print(f"{'Total Trades':<30} {aggregate_2025['trades']} (vs {baseline_trades} baseline)")
    print(f"{'Trade Restoration':<30} {trade_restoration:.1%} (target: ≥65%)")
    print(f"{'Win Rate':<30} {aggregate_2025['win_rate']:.1f}%")
    print(f"{'Profit Factor':<30} {aggregate_2025['profit_factor']:.2f} (target: ≥2.5)")
    print(f"{'Total Return (R)':<30} {aggregate_2025['total_r']:+.1f} (vs {baseline_return:+.1f} baseline)")
    print(f"{'Return vs Baseline':<30} {return_vs_baseline:.1%} (target: ≥50%)")
    
    # Individual symbol breakdown
    print(f"\n{'INDIVIDUAL SYMBOL BREAKDOWN':<30}")
    print("-" * 50)
    
    go_symbols = []
    monitor_symbols = []
    no_go_symbols = []
    
    for r in results:
        symbol = r['symbol']
        result = r['result']
        rec = r['recommendation']
        
        print(f"{symbol:<10}: {result['total_trades']} trades, PF={result['profit_factor']:.2f}, {rec}")
        
        if "GO" in rec:
            go_symbols.append(symbol)
        elif "MONITOR" in rec:
            monitor_symbols.append(symbol)
        else:
            no_go_symbols.append(symbol)
    
    # Pass criteria check
    print(f"\n{'PASS CRITERIA CHECK':<30}")
    print("-" * 50)
    
    criteria_1 = trade_restoration >= 0.65  # Trade count restored to ≥65%
    criteria_2 = aggregate_2025['profit_factor'] >= 2.5  # PF maintained ≥2.5
    criteria_3 = return_vs_baseline >= 0.5  # Return at least 50% of baseline
    
    # Check individual symbols
    all_symbols_above_1_8 = all(r['result']['profit_factor'] >= 1.8 for r in results)
    
    print(f"{'Trade Restoration ≥65%':<30} {'✅ PASS' if criteria_1 else '❌ FAIL'} ({trade_restoration:.1%})")
    print(f"{'PF Maintained ≥2.5':<30} {'✅ PASS' if criteria_2 else '❌ FAIL'} ({aggregate_2025['profit_factor']:.2f})")
    print(f"{'Return ≥50% of Baseline':<30} {'✅ PASS' if criteria_3 else '❌ FAIL'} ({return_vs_baseline:.1%})")
    print(f"{'All Symbols PF ≥1.8':<30} {'✅ PASS' if all_symbols_above_1_8 else '❌ FAIL'}")
    
    overall_pass = criteria_1 and criteria_2 and criteria_3 and all_symbols_above_1_8
    print(f"{'OVERALL':<30} {'✅ PASS' if overall_pass else '❌ FAIL'}")
    
    # Recommendations
    print(f"\n{'RECOMMENDATIONS':<30}")
    print("-" * 50)
    
    if overall_pass:
        print("✅ FILTERS SUCCESSFUL - Proceed to robustness testing")
        if go_symbols:
            print(f"   Ready for live trading: {', '.join(go_symbols)}")
        if monitor_symbols:
            print(f"   Monitor closely: {', '.join(monitor_symbols)}")
        if no_go_symbols:
            print(f"   Consider dropping: {', '.join(no_go_symbols)}")
    else:
        print("❌ FILTERS NEED ADJUSTMENT")
        if not criteria_1:
            print("   → Loosen ATR thresholds or expand session windows")
        if not criteria_2:
            print("   → Tighten filters or investigate symbol-specific issues")
        if not criteria_3:
            print("   → Check for market regime changes")
        if not all_symbols_above_1_8:
            print("   → Drop underperforming symbols")
    
    # Save results
    final_results = {
        'aggregate_2025': aggregate_2025,
        'individual_results': results,
        'baseline_comparison': {
            'baseline_trades': baseline_trades,
            'baseline_return': baseline_return,
            'trade_restoration': trade_restoration,
            'return_vs_baseline': return_vs_baseline
        },
        'pass_criteria': {
            'trade_restoration_pass': criteria_1,
            'pf_maintained_pass': criteria_2,
            'return_preservation_pass': criteria_3,
            'all_symbols_above_1_8': all_symbols_above_1_8,
            'overall_pass': overall_pass
        },
        'recommendations': {
            'go_symbols': go_symbols,
            'monitor_symbols': monitor_symbols,
            'no_go_symbols': no_go_symbols
        }
    }
    
    with open('backtest_results/forward_test_2025.json', 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/forward_test_2025.json")
    
    print("\n" + "=" * 80)
    print("2025 FORWARD TEST COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_2025_forward_test()
