#!/usr/bin/env python3
"""
ATR Threshold Loosening Test - 15% Reduction (Fixed)
Test impact of loosening ATR thresholds by 15% on Tier 2 symbols.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime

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

# Tier 2 symbols to test
TIER_2_SYMBOLS = ['US30', 'BTCUSD', 'SPX500', 'AUDUSD', 'NZDUSD', 'EURGBP', 'CADJPY']

def test_atr_loosening(symbol: str, original_threshold: float, loosened_threshold: float) -> dict:
    """Test symbol performance with loosened ATR threshold."""
    
    # Get 2025 data for testing
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    df = get_data(symbol, *period_2025)
    
    if len(df) < 1000:
        return None
    
    # Calculate ATR
    df['high_low'] = df['high'] - df['low']
    df['high_close'] = abs(df['high'] - df['close'].shift(1))
    df['low_close'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)
    df['atr_14'] = df['tr'].rolling(window=14).mean()
    
    # Convert to pips
    if 'JPY' in symbol:
        pip_multiplier = 100
    elif 'XAU' in symbol or 'XAG' in symbol:
        pip_multiplier = 10
    elif 'BTC' in symbol or 'ETH' in symbol:
        pip_multiplier = 1
    else:
        pip_multiplier = 10000
    
    df['atr_pips'] = df['atr_14'] * pip_multiplier
    
    # Apply session filters (use optimized sessions from previous analysis)
    optimized_sessions = {
        'US30': ['asia', 'europe'],
        'BTCUSD': ['asia', 'europe'],
        'SPX500': ['asia', 'europe', 'us'],
        'AUDUSD': ['asia', 'europe', 'us'],
        'NZDUSD': ['asia', 'europe'],
        'EURGBP': ['asia', 'europe'],
        'CADJPY': ['asia', 'europe', 'us']
    }
    
    sessions = optimized_sessions.get(symbol.replace('.x', ''), ['asia', 'europe'])
    
    # Test with loosened threshold
    filtered_df = df[df['atr_pips'] >= loosened_threshold].copy()
    
    # Apply session filter
    filtered_df['hour'] = filtered_df.index.hour
    
    def get_session(hour):
        if 21 <= hour or hour <= 6: return 'asia'
        elif 8 <= hour <= 17: return 'europe'
        elif 13 <= hour <= 22: return 'us'
        else: return 'other'
    
    filtered_df['session'] = filtered_df['hour'].apply(get_session)
    filtered_df = filtered_df[filtered_df['session'].isin(sessions)].copy()
    
    # Run backtest
    trades, _ = run_backtest_symbol(filtered_df, symbol)
    
    if trades:
        wins = sum(1 for t in trades if t.outcome == 'TP')
        losses = sum(1 for t in trades if t.outcome == 'SL')
        timeouts = sum(1 for t in trades if t.outcome == 'TIMEOUT')
        
        wr = wins / len(trades) * 100 if trades else 0
        total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
        total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
        pf = total_wins / total_losses if total_losses > 0 else float('inf')
        total_r = sum(t.actual_rr for t in trades)
        sharpe = total_r / (np.std([t.actual_rr for t in trades]) * np.sqrt(len(trades))) if len(trades) > 1 else 0
        
        return {
            'symbol': symbol,
            'original_threshold': original_threshold,
            'loosened_threshold': loosened_threshold,
            'threshold_reduction_pct': 15.0,
            'trades': len(trades),
            'wins': wins,
            'losses': losses,
            'timeouts': timeouts,
            'win_rate': wr,
            'profit_factor': pf,
            'total_r': total_r,
            'sharpe': sharpe,
            'monthly_trades': len(trades) / 12,
            'pf_change': 'N/A'  # Will calculate after comparison
        }
    else:
        return {
            'symbol': symbol,
            'original_threshold': original_threshold,
            'loosened_threshold': loosened_threshold,
            'threshold_reduction_pct': 15.0,
            'trades': 0,
            'wins': 0,
            'losses': 0,
            'timeouts': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_r': 0,
            'sharpe': 0,
            'monthly_trades': 0,
            'pf_change': 'N/A'
        }

def run_atr_loosening_test():
    """Run ATR loosening test for all Tier 2 symbols."""
    print("=" * 80)
    print("ATR THRESHOLD LOOSENING TEST - 15% REDUCTION")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Load current optimization results
    with open('backtest_results/tier2_optimization.json', 'r') as f:
        current_optimization = json.load(f)
    
    results = []
    
    print(f"\nTesting {len(TIER_2_SYMBOLS)} Tier 2 symbols with 15% ATR threshold reduction...")
    
    for base_symbol in TIER_2_SYMBOLS:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        
        # Get current optimized threshold
        opt_data = current_optimization.get(symbol + '.x', {})
        current_threshold = opt_data.get('atr_threshold', 0)
        
        # Get current 2025 performance
        current_2025 = opt_data.get('result_2025', {})
        current_trades = current_2025.get('trades', 0)
        current_pf = current_2025.get('pf', 0)
        
        # Calculate loosened threshold (15% reduction = 85% of current)
        loosened_threshold = current_threshold * 0.85
        
        print(f"\n[{symbol}] Testing ATR threshold reduction...")
        print(f"  Current: {current_threshold:.1f} → Loosened: {loosened_threshold:.1f} (-15%)")
        
        # Test with loosened threshold
        result = test_atr_loosening(symbol, current_threshold, loosened_threshold)
        
        if result:
            # Calculate changes
            trade_change = result['trades'] - current_trades
            trade_change_pct = (trade_change / current_trades * 100) if current_trades > 0 else 0
            
            if current_pf > 0 and current_pf != float('inf'):
                pf_change = ((result['profit_factor'] - current_pf) / current_pf * 100)
            else:
                pf_change = 0
            
            result['current_trades'] = current_trades
            result['current_pf'] = current_pf
            result['trade_change'] = trade_change
            result['trade_change_pct'] = trade_change_pct
            result['pf_change_pct'] = pf_change
            
            print(f"  Current: {current_trades} trades, PF {current_pf:.2f}")
            print(f"  Loosened: {result['trades']} trades, PF {result['profit_factor']:.2f}")
            print(f"  Change: +{trade_change} trades ({trade_change_pct:+.1f}%), PF {pf_change:+.1f}%")
            
            # Quality assessment
            if result['profit_factor'] >= 3.5:
                quality = "✅ EXCELLENT"
            elif result['profit_factor'] >= 2.5:
                quality = "⚠️ ACCEPTABLE"
            elif result['profit_factor'] >= 2.0:
                quality = "⚠️ MARGINAL"
            else:
                quality = "❌ POOR"
            
            result['quality_assessment'] = quality
            print(f"  Quality: {quality}")
            
            results.append(result)
    
    mt5.shutdown()
    
    # Summary table
    print("\n" + "=" * 80)
    print("ATR LOOSENING TEST SUMMARY")
    print("=" * 80)
    
    print(f"{'Symbol':<10} {'Current PF':<12} {'New PF':<10} {'PF Change':<10} {'Current Trades':<14} {'New Trades':<11} {'Trade Change':<12} {'Quality':<10}")
    print("-" * 100)
    
    total_current_trades = 0
    total_new_trades = 0
    acceptable_symbols = 0
    
    for result in results:
        symbol = result['symbol'].replace('.x', '')
        current_pf = result['current_pf']
        new_pf = result['profit_factor']
        pf_change = result['pf_change_pct']
        current_trades = result['current_trades']
        new_trades = result['trades']
        trade_change = result['trade_change_pct']
        quality = result['quality_assessment']
        
        total_current_trades += current_trades
        total_new_trades += new_trades
        
        if new_pf >= 2.5:
            acceptable_symbols += 1
        
        # Handle infinite PF display
        current_pf_str = f"{current_pf:.2f}" if current_pf != float('inf') else "∞"
        new_pf_str = f"{new_pf:.2f}" if new_pf != float('inf') else "∞"
        
        print(f"{symbol:<10} {current_pf_str:<12} {new_pf_str:<10} {pf_change:+7.1f}% {current_trades:<14} {new_trades:<11} {trade_change:+8.1f}% {quality:<10}")
    
    print("-" * 100)
    
    # Calculate percentage change safely
    if total_current_trades > 0:
        trade_change_pct = ((total_new_trades - total_current_trades) / total_current_trades * 100)
        print(f"{'TOTAL':<10} {'':<12} {'':<10} {'':<10} {total_current_trades:<14} {total_new_trades:<11} {trade_change_pct:+8.1f}% {'':<10}")
    else:
        print(f"{'TOTAL':<10} {'':<12} {'':<10} {'':<10} {total_current_trades:<14} {total_new_trades:<11} {'N/A':<8} {'':<10}")
    
    # Analysis
    total_trade_increase = total_new_trades - total_current_trades
    monthly_increase = total_trade_increase / 12
    
    print(f"\n{'ANALYSIS':<20}")
    print("-" * 40)
    print(f"Total trade increase: +{total_trade_increase} trades/year")
    print(f"Monthly increase: +{monthly_increase:.2f} trades/month")
    print(f"Acceptable symbols (PF ≥ 2.5): {acceptable_symbols}/{len(results)}")
    
    # Calculate new total frequency
    current_total_monthly = 8.26  # From previous analysis
    new_total_monthly = current_total_monthly + monthly_increase
    
    print(f"\n{'FREQUENCY IMPACT':<20}")
    print("-" * 40)
    print(f"Current total frequency: {current_total_monthly:.2f} trades/month")
    print(f"New total frequency: {new_total_monthly:.2f} trades/month")
    print(f"Status: {'✅ MEETS TARGET' if new_total_monthly >= 8 else '❌ BELOW TARGET'}")
    
    # Recommendation
    print(f"\n{'RECOMMENDATION':<20}")
    print("-" * 40)
    
    if acceptable_symbols == len(results) and new_total_monthly >= 8:
        recommendation = "✅ APPROVE - All symbols maintain quality with increased frequency"
    elif acceptable_symbols >= len(results) * 0.8 and new_total_monthly >= 8:
        recommendation = "⚠️ CONDITIONAL - Most symbols good, consider selective loosening"
    else:
        recommendation = "❌ REJECT - Too many symbols lose quality"
    
    print(recommendation)
    
    # Save results
    final_results = {
        'test_date': datetime.now().isoformat(),
        'threshold_reduction': 15.0,
        'current_total_monthly': current_total_monthly,
        'new_total_monthly': new_total_monthly,
        'monthly_increase': monthly_increase,
        'acceptable_symbols': acceptable_symbols,
        'total_symbols': len(results),
        'recommendation': recommendation,
        'detailed_results': results
    }
    
    with open('backtest_results/atr_loosening_15_percent_test.json', 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/atr_loosening_15_percent_test.json")
    
    return final_results

if __name__ == "__main__":
    run_atr_loosening_test()
