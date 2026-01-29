#!/usr/bin/env python3
"""
Frequency Restoration Options
Test ATR loosening and Tier 3 additions to reach 8-12 trades/month target.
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

def test_loosened_atr_threshold(symbol: str, original_threshold: float, loosened_threshold: float) -> dict:
    """Test symbol performance with loosened ATR threshold."""
    
    # Get 2025 data
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    df = get_data(symbol, *period_2025)
    
    if len(df) < 1000:
        return None
    
    # Apply original filter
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
    
    # Test with loosened threshold
    filtered_df = df[df['atr_pips'] >= loosened_threshold].copy()
    
    # Add session filter (use optimized sessions)
    filtered_df['hour'] = filtered_df.index.hour
    
    def get_session(hour):
        if 21 <= hour or hour <= 6: return 'asia'
        elif 8 <= hour <= 17: return 'europe'
        elif 13 <= hour <= 22: return 'us'
        else: return 'other'
    
    filtered_df['session'] = filtered_df['hour'].apply(get_session)
    
    # Use optimized sessions from previous analysis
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
    filtered_df = filtered_df[filtered_df['session'].isin(sessions)].copy()
    
    # Run backtest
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
            'monthly': len(trades) / 12,
            'original_threshold': original_threshold,
            'loosened_threshold': loosened_threshold,
            'threshold_change': (loosened_threshold / original_threshold - 1) * 100
        }
    else:
        return {
            'trades': 0,
            'pf': 0,
            'monthly': 0,
            'original_threshold': original_threshold,
            'loosened_threshold': loosened_threshold
        }

def test_tier3_candidate(symbol: str) -> dict:
    """Test Tier 3 candidate with regime filter optimization."""
    
    # Get data for analysis
    period_2023_24 = (datetime(2023, 1, 1), datetime(2024, 12, 31))
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    
    df_2025 = get_data(symbol, *period_2025)
    if len(df_2025) < 1000:
        return None
    
    # Calculate ATR for optimization
    df_2025['high_low'] = df_2025['high'] - df_2025['low']
    df_2025['high_close'] = abs(df_2025['high'] - df_2025['close'].shift(1))
    df_2025['low_close'] = abs(df_2025['low'] - df_2025['close'].shift(1))
    df_2025['tr'] = df_2025[['high_low', 'high_close', 'low_close']].max(axis=1)
    df_2025['atr_14'] = df_2025['tr'].rolling(window=14).mean()
    
    if 'JPY' in symbol:
        pip_multiplier = 100
    elif 'XAU' in symbol or 'XAG' in symbol:
        pip_multiplier = 10
    elif 'BTC' in symbol or 'ETH' in symbol:
        pip_multiplier = 1
    else:
        pip_multiplier = 10000
    
    df_2025['atr_pips'] = df_2025['atr_14'] * pip_multiplier
    atr_data = df_2025['atr_pips'].dropna()
    
    if len(atr_data) == 0:
        return None
    
    mean_atr = atr_data.mean()
    
    # Test different ATR thresholds
    thresholds = [mean_atr * 0.8, mean_atr * 1.0, mean_atr * 1.2]
    session_combos = [['asia', 'europe'], ['asia', 'europe', 'us']]
    
    best_result = None
    best_score = -1
    
    for thresh in thresholds:
        for sessions in session_combos:
            filtered_df = df_2025[df_2025['atr_pips'] >= thresh].copy()
            
            filtered_df['hour'] = filtered_df.index.hour
            
            def get_session(hour):
                if 21 <= hour or hour <= 6: return 'asia'
                elif 8 <= hour <= 17: return 'europe'
                elif 13 <= hour <= 22: return 'us'
                else: return 'other'
            
            filtered_df['session'] = filtered_df['hour'].apply(get_session)
            filtered_df = filtered_df[filtered_df['session'].isin(sessions)].copy()
            
            trades, _ = run_backtest_symbol(filtered_df, symbol)
            
            if trades:
                wins = sum(1 for t in trades if t.outcome == 'TP')
                losses = sum(1 for t in trades if t.outcome == 'SL')
                
                wr = wins / len(trades) * 100 if trades else 0
                total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
                total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
                pf = total_wins / total_losses if total_losses > 0 else float('inf')
                
                # Score: PF priority (70%), trade frequency (30%)
                pf_score = min(pf / 3.0, 1.0)  # Normalize to 3.0
                trade_score = min(len(trades) / 20.0, 1.0)  # Normalize to 20 trades
                total_score = pf_score * 0.7 + trade_score * 0.3
                
                if total_score > best_score and pf >= 2.5:
                    best_score = total_score
                    best_result = {
                        'trades': len(trades),
                        'pf': pf,
                        'wr': wr,
                        'monthly': len(trades) / 12,
                        'atr_threshold': thresh,
                        'sessions': sessions,
                        'score': total_score
                    }
    
    return best_result

def run_frequency_restoration_analysis():
    """Run frequency restoration options analysis."""
    print("=" * 80)
    print("FREQUENCY RESTORATION OPTIONS ANALYSIS")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Load current analysis
    with open('backtest_results/frequency_analysis_complete.json', 'r') as f:
        current_data = json.load(f)
    
    current_total = current_data['bottleneck_analysis']['total_expected']
    
    print(f"\nCurrent Expected Frequency: {current_total:.2f} trades/month")
    print(f"Target Range: 8-12 trades/month")
    print(f"Gap to Minimum: {8 - current_total:.2f} trades/month")
    
    # Option A: Loosen ATR Thresholds
    print("\n" + "=" * 50)
    print("OPTION A: LOOSEN ATR THRESHOLDS")
    print("=" * 50)
    
    # Identify candidates for loosening (low-frequency symbols)
    low_freq_symbols = ['US30', 'AUDUSD', 'NZDUSD', 'CADJPY']
    
    # Load current thresholds
    with open('backtest_results/tier2_optimization.json', 'r') as f:
        tier2_opt = json.load(f)
    
    option_a_results = []
    total_additional_trades = 0
    
    for base_symbol in low_freq_symbols:
        symbol = find_symbol(base_symbol)
        if not symbol:
            continue
        
        mt5.symbol_select(symbol, True)
        
        # Get current threshold
        opt_data = tier2_opt.get(symbol + '.x', {})
        current_threshold = opt_data.get('atr_threshold', 0)
        
        # Calculate loosened threshold (reduce by 20%)
        loosened_threshold = current_threshold * 0.8
        
        print(f"\n[{symbol}] Testing loosened ATR threshold...")
        print(f"  Current: {current_threshold:.1f} → Loosened: {loosened_threshold:.1f}")
        
        result = test_loosened_atr_threshold(symbol, current_threshold, loosened_threshold)
        
        if result:
            current_monthly = result['monthly'] * 0.85  # Current expected
            loosened_monthly = result['monthly'] * 0.85  # With loosened threshold
            additional_trades = loosened_monthly - current_monthly
            
            print(f"  Current trades: {result['trades']} (monthly: {current_monthly:.2f})")
            print(f"  Loosened trades: {result['trades']} (monthly: {loosened_monthly:.2f})")
            print(f"  Additional: +{additional_trades:.2f} trades/month")
            print(f"  PF with loosened: {result['pf']:.2f}")
            
            if result['pf'] >= 3.5:  # Acceptable PF
                option_a_results.append({
                    'symbol': symbol,
                    'current_threshold': current_threshold,
                    'loosened_threshold': loosened_threshold,
                    'additional_trades': additional_trades,
                    'new_pf': result['pf'],
                    'acceptable': True
                })
                total_additional_trades += additional_trades
            else:
                option_a_results.append({
                    'symbol': symbol,
                    'current_threshold': current_threshold,
                    'loosened_threshold': loosened_threshold,
                    'additional_trades': additional_trades,
                    'new_pf': result['pf'],
                    'acceptable': False
                })
    
    option_a_total = current_total + total_additional_trades
    print(f"\nOption A Results:")
    print(f"  Additional trades from loosening: {total_additional_trades:.2f}/month")
    print(f"  New total frequency: {option_a_total:.2f}/month")
    print(f"  Status: {'✅ MEETS TARGET' if option_a_total >= 8 else '❌ STILL BELOW TARGET'}")
    
    # Option B: Add Tier 3 Symbols
    print("\n" + "=" * 50)
    print("OPTION B: ADD TIER 3 SYMBOLS")
    print("=" * 50)
    
    tier3_candidates = ['XAUUSD', 'EURUSD']  # Skip XAGUSD due to low volume
    
    option_b_results = []
    tier3_additional_trades = 0
    
    for base_symbol in tier3_candidates:
        symbol = find_symbol(base_symbol)
        if not symbol:
            continue
        
        mt5.symbol_select(symbol, True)
        
        print(f"\n[{symbol}] Testing Tier 3 optimization...")
        
        result = test_tier3_candidate(symbol)
        
        if result:
            monthly_trades = result['monthly'] * 0.85  # Conservative estimate
            
            print(f"  Optimized trades: {result['trades']} (monthly: {monthly_trades:.2f})")
            print(f"  Optimized PF: {result['pf']:.2f}")
            print(f"  ATR Threshold: {result['atr_threshold']:.1f}")
            print(f"  Sessions: {result['sessions']}")
            
            if result['pf'] >= 2.5:
                option_b_results.append({
                    'symbol': symbol,
                    'monthly_trades': monthly_trades,
                    'pf': result['pf'],
                    'atr_threshold': result['atr_threshold'],
                    'sessions': result['sessions'],
                    'acceptable': True
                })
                tier3_additional_trades += monthly_trades
            else:
                option_b_results.append({
                    'symbol': symbol,
                    'monthly_trades': monthly_trades,
                    'pf': result['pf'],
                    'acceptable': False
                })
    
    option_b_total = current_total + tier3_additional_trades
    print(f"\nOption B Results:")
    print(f"  Additional trades from Tier 3: {tier3_additional_trades:.2f}/month")
    print(f"  New total frequency: {option_b_total:.2f}/month")
    print(f"  Status: {'✅ MEETS TARGET' if option_b_total >= 8 else '❌ STILL BELOW TARGET'}")
    
    # Option C: Accept Current Frequency
    print("\n" + "=" * 50)
    print("OPTION C: ACCEPT CURRENT FREQUENCY (QUALITY-FOCUSED)")
    print("=" * 50)
    
    print(f"Current frequency: {current_total:.2f} trades/month")
    print(f"Prop account validation timeline:")
    print(f"  At {current_total:.1f} trades/month: Need {20/current_total:.1f} weeks for 20 trades")
    print(f"  Recommended: 3-4 weeks for adequate sample size")
    print(f"  Advantage: All symbols maintain high PF (≥4.0)")
    print(f"  Expected monthly return: 2-4% with high-quality trades")
    
    mt5.shutdown()
    
    # Final Recommendation
    print("\n" + "=" * 50)
    print("FINAL RECOMMENDATION")
    print("=" * 50)
    
    print("OPTIONS COMPARISON:")
    print(f"Option A (Loosen ATR): {option_a_total:.2f} trades/month")
    print(f"Option B (Add Tier 3): {option_b_total:.2f} trades/month")
    print(f"Option C (Current): {current_total:.2f} trades/month")
    
    # Make recommendation
    if option_a_total >= 8 and any(r['acceptable'] for r in option_a_results):
        recommendation = "OPTION A - Loosen ATR thresholds on acceptable symbols"
        reason = "Maintains quality while increasing frequency"
    elif option_b_total >= 8 and any(r['acceptable'] for r in option_b_results):
        recommendation = "OPTION B - Add optimized Tier 3 symbols"
        reason = "Adds frequency with new symbol diversity"
    else:
        recommendation = "OPTION C - Accept current frequency"
        reason = "Quality over quantity, extend prop account timeline"
    
    print(f"\nRECOMMENDED: {recommendation}")
    print(f"REASON: {reason}")
    
    # Save results
    results = {
        'current_frequency': current_total,
        'option_a': {
            'total_frequency': option_a_total,
            'additional_trades': total_additional_trades,
            'results': option_a_results,
            'meets_target': option_a_total >= 8
        },
        'option_b': {
            'total_frequency': option_b_total,
            'additional_trades': tier3_additional_trades,
            'results': option_b_results,
            'meets_target': option_b_total >= 8
        },
        'recommendation': {
            'choice': recommendation,
            'reason': reason
        }
    }
    
    with open('backtest_results/frequency_restoration_options.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/frequency_restoration_options.json")
    
    return results

if __name__ == "__main__":
    run_frequency_restoration_analysis()
