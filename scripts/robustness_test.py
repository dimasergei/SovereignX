#!/usr/bin/env python3
"""
ICT Strategy Parameter Robustness Test (±10% Test)
Verify filters don't create brittle overfitting.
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

# Original filter parameters
ORIGINAL_ATR_THRESHOLDS = {
    'EURJPY': 6.6,
    'GBPJPY': 8.1,
    'USDJPY': 7.0,
    'USDCAD': 4.3
}

ORIGINAL_SESSION_FILTERS = {
    'EURJPY': ['asia', 'europe'],
    'GBPJPY': ['asia', 'europe', 'us'],
    'USDJPY': ['asia', 'europe', 'us'],
    'USDCAD': ['asia', 'europe']
}

def apply_varied_filters(df: pd.DataFrame, symbol: str, atr_threshold: float, sessions: list) -> pd.DataFrame:
    """Apply varied ATR and session filters."""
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
    filtered_df = filtered_df[filtered_df['session'].isin(sessions)].copy()
    
    return filtered_df

def test_robustness_variation(symbol: str, start_date: datetime, end_date: datetime, 
                             atr_variation: float, session_variation: str, base_symbol: str) -> dict:
    """Test a specific variation of filter parameters."""
    # Get data
    df = get_data(symbol, start_date, end_date)
    if len(df) < 1000:
        return None
    
    # Calculate varied parameters
    original_atr = ORIGINAL_ATR_THRESHOLDS[base_symbol]
    varied_atr = original_atr * atr_variation
    
    # Session variations
    original_sessions = ORIGINAL_SESSION_FILTERS[base_symbol]
    
    if session_variation == 'original':
        varied_sessions = original_sessions.copy()
    elif session_variation == 'expand':
        # Add US session if not present
        varied_sessions = original_sessions.copy()
        if 'us' not in varied_sessions:
            varied_sessions.append('us')
    elif session_variation == 'reduce':
        # Remove US session if present
        varied_sessions = [s for s in original_sessions if s != 'us']
    else:
        varied_sessions = original_sessions
    
    # Apply varied filters
    filtered_df = apply_varied_filters(df, symbol, varied_atr, varied_sessions)
    
    # Run backtest
    trades, _ = run_backtest_symbol(filtered_df, symbol)
    
    if trades:
        wins = sum(1 for t in trades if t.outcome == 'TP')
        losses = sum(1 for t in trades if t.outcome == 'SL')
        
        win_rate = wins / len(trades) * 100 if trades else 0
        total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
        total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        total_r = sum(t.actual_rr for t in trades)
        
        return {
            'total_trades': len(trades),
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_r': total_r,
            'atr_threshold': varied_atr,
            'sessions': varied_sessions,
            'atr_variation': atr_variation,
            'session_variation': session_variation
        }
    else:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_r': 0,
            'atr_threshold': varied_atr,
            'sessions': varied_sessions,
            'atr_variation': atr_variation,
            'session_variation': session_variation
        }

def run_robustness_test():
    """Run ±10% robustness test on filter parameters."""
    print("=" * 80)
    print("ICT STRATEGY PARAMETER ROBUSTNESS TEST (±10%)")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Period definition (use 2025 for forward-looking robustness)
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    
    # Top symbols
    top_symbols = ['EURJPY', 'GBPJPY', 'USDJPY', 'USDCAD']
    
    # Test variations
    atr_variations = [0.9, 1.0, 1.1]  # -10%, original, +10%
    session_variations = ['original', 'expand', 'reduce']
    
    results = {}
    
    for base_symbol in top_symbols:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        print(f"\n{'='*60}")
        print(f"[{symbol}] Testing parameter robustness...")
        
        symbol_results = []
        original_atr = ORIGINAL_ATR_THRESHOLDS[base_symbol]  # Use base_symbol instead of symbol
        
        print(f"  Original ATR Threshold: {original_atr:.1f} pips")
        print(f"  Original Sessions: {ORIGINAL_SESSION_FILTERS[base_symbol]}")
        
        for atr_var in atr_variations:
            for sess_var in session_variations:
                result = test_robustness_variation(symbol, *period_2025, atr_var, sess_var, base_symbol)
                
                if result:
                    symbol_results.append(result)
                    
                    atr_label = f"{atr_var*100:.0f}%" if atr_var != 1.0 else "orig"
                    sess_label = sess_var[:3].upper()
                    
                    print(f"    ATR {atr_label:>4} | Session {sess_label:<6}: "
                          f"{result['total_trades']:2d} trades, PF={result['profit_factor']:5.2f}")
        
        results[symbol] = {
            'original_atr': original_atr,
            'original_sessions': ORIGINAL_SESSION_FILTERS[base_symbol],  # Use base_symbol
            'variations': symbol_results
        }
        
        # Analyze robustness
        valid_results = [r for r in symbol_results if r['total_trades'] > 0 and r['profit_factor'] > 0]
        
        if valid_results:
            pf_values = [r['profit_factor'] for r in valid_results]
            trade_values = [r['total_trades'] for r in valid_results]
            
            pf_std = np.std(pf_values)
            pf_range = max(pf_values) - min(pf_values)
            pf_cv = pf_std / np.mean(pf_values) if np.mean(pf_values) > 0 else float('inf')
            
            print(f"\n  Robustness Analysis:")
            print(f"    PF Range: {pf_range:.2f} (min: {min(pf_values):.2f}, max: {max(pf_values):.2f})")
            print(f"    PF Std Dev: {pf_std:.2f}")
            print(f"    PF Coeff of Variation: {pf_cv:.3f}")
            
            # Check if PF stays within 5% of original
            original_pf = next((r['profit_factor'] for r in valid_results 
                               if r['atr_variation'] == 1.0 and r['session_variation'] == 'original'), 0)
            
            if original_pf > 0:
                within_5_percent = all(abs(r['profit_factor'] / original_pf - 1) <= 0.05 for r in valid_results)
                print(f"    PF within 5% of original: {'✅ YES' if within_5_percent else '❌ NO'}")
                
                results[symbol]['robustness'] = {
                    'pf_range': pf_range,
                    'pf_std': pf_std,
                    'pf_cv': pf_cv,
                    'original_pf': original_pf,
                    'within_5_percent': within_5_percent
                }
    
    mt5.shutdown()
    
    # Summary
    print("\n" + "=" * 80)
    print("ROBUSTNESS TEST SUMMARY")
    print("=" * 80)
    
    robust_symbols = []
    non_robust_symbols = []
    
    print(f"\n{'Symbol':<10} {'Original PF':<12} {'PF Range':<10} {'PF CV':<8} {'Robust':<8}")
    print("-" * 60)
    
    for symbol, result in results.items():
        if 'robustness' in result:
            robust = result['robustness']
            pf_range = robust['pf_range']
            pf_cv = robust['pf_cv']
            original_pf = robust['original_pf']
            is_robust = robust['within_5_percent']
            
            print(f"{symbol:<10} {original_pf:<12.2f} {pf_range:<10.2f} {pf_cv:<8.3f} {'✅ YES' if is_robust else '❌ NO':<8}")
            
            if is_robust:
                robust_symbols.append(symbol)
            else:
                non_robust_symbols.append(symbol)
        else:
            print(f"{symbol:<10} {'N/A':<12} {'N/A':<10} {'N/A':<8} {'❌ NO':<8}")
            non_robust_symbols.append(symbol)
    
    # Recommendations
    print(f"\n{'ROBUSTNESS ASSESSMENT':<25}")
    print("-" * 40)
    
    if robust_symbols:
        print(f"✅ Robust symbols: {', '.join(robust_symbols)}")
        print("   → Parameters are stable, proceed with original settings")
    
    if non_robust_symbols:
        print(f"⚠️ Non-robust symbols: {', '.join(non_robust_symbols)}")
        print("   → Consider parameter optimization or symbol exclusion")
    
    # Find optimal parameters for non-robust symbols
    if non_robust_symbols:
        print(f"\n{'OPTIMIZATION SUGGESTIONS':<25}")
        print("-" * 40)
        
        for symbol in non_robust_symbols:
            if symbol in results and 'variations' in results[symbol]:
                variations = results[symbol]['variations']
                valid_variations = [v for v in variations if v['total_trades'] > 3 and v['profit_factor'] > 2.0]
                
                if valid_variations:
                    # Find best trade-off between PF and trade count
                    best_score = -1
                    best_variation = None
                    
                    for var in valid_variations:
                        # Score: PF weight 70%, trade count weight 30%
                        pf_score = min(var['profit_factor'] / 5.0, 1.0)  # Normalize to 5.0
                        trade_score = min(var['total_trades'] / 15.0, 1.0)  # Normalize to 15 trades
                        total_score = pf_score * 0.7 + trade_score * 0.3
                        
                        if total_score > best_score:
                            best_score = total_score
                            best_variation = var
                    
                    if best_variation:
                        print(f"  {symbol}: ATR={best_variation['atr_threshold']:.1f}, Sessions={best_variation['sessions']}")
                        print(f"          Expected: {best_variation['total_trades']} trades, PF={best_variation['profit_factor']:.2f}")
    
    # Final recommendations
    print(f"\n{'FINAL RECOMMENDATIONS':<25}")
    print("-" * 40)
    
    if len(robust_symbols) >= 3:
        print("✅ Strategy is robust enough for live trading")
        print("   → Use original parameters for robust symbols")
        print("   → Consider optimized parameters for non-robust symbols")
    elif len(robust_symbols) >= 2:
        print("⚠️ Strategy partially robust")
        print("   → Proceed with robust symbols only")
        print("   → Optimize or exclude non-robust symbols")
    else:
        print("❌ Strategy not robust enough")
        print("   → Requires significant parameter re-optimization")
    
    # Save results
    final_results = {
        'robust_symbols': robust_symbols,
        'non_robust_symbols': non_robust_symbols,
        'detailed_results': results
    }
    
    with open('backtest_results/robustness_test.json', 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/robustness_test.json")
    
    print("\n" + "=" * 80)
    print("ROBUSTNESS TEST COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_robustness_test()
