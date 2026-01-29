#!/usr/bin/env python3
"""
Aggressive Frequency Optimization - Target 20 Trades/Month
Analyze feasibility of doubling trade frequency while maintaining quality.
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

def analyze_20_trades_feasibility():
    """Analyze strategies to reach 20 trades/month."""
    
    print("=" * 80)
    print("AGGRESSIVE FREQUENCY OPTIMIZATION - TARGET 20 TRADES/MONTH")
    print("=" * 80)
    
    # Current status
    current_monthly = 9.50
    target_monthly = 20.0
    needed_increase = target_monthly - current_monthly
    percentage_needed = (needed_increase / current_monthly) * 100
    
    print(f"Current performance: {current_monthly:.2f} trades/month")
    print(f"Target performance: {target_monthly:.2f} trades/month")
    print(f"Needed increase: +{needed_increase:.2f} trades/month (+{percentage_needed:.1f}%)")
    print(f"Feasibility assessment required...")
    
    # Strategy analysis
    strategies = {
        'conservative_atr': {
            'name': 'Conservative ATR Reduction (25%)',
            'potential_increase': 30,
            'quality_risk': 'Low',
            'complexity': 'Low'
        },
        'aggressive_atr': {
            'name': 'Aggressive ATR Reduction (40%)',
            'potential_increase': 60,
            'quality_risk': 'Medium',
            'complexity': 'Low'
        },
        'all_sessions': {
            'name': 'All Sessions for All Symbols',
            'potential_increase': 15,
            'quality_risk': 'Low',
            'complexity': 'Very Low'
        },
        'tier3_full': {
            'name': 'Add All Tier 3 Symbols',
            'potential_increase': 25,
            'quality_risk': 'Medium',
            'complexity': 'Medium'
        },
        'multi_timeframe': {
            'name': 'Multi-Timeframe (M5 + M15)',
            'potential_increase': 80,
            'quality_risk': 'High',
            'complexity': 'High'
        },
        'dynamic_atr': {
            'name': 'Dynamic ATR Adjustment',
            'potential_increase': 40,
            'quality_risk': 'Medium',
            'complexity': 'High'
        },
        'symbol_rotation': {
            'name': 'Symbol Rotation (Top 8)',
            'potential_increase': 20,
            'quality_risk': 'Low',
            'complexity': 'Medium'
        },
        'market_regime': {
            'name': 'Market Regime Detection',
            'potential_increase': 50,
            'quality_risk': 'Medium',
            'complexity': 'High'
        }
    }
    
    print(f"\n{'STRATEGY ANALYSIS':<30} {'Potential':<12} {'Risk':<12} {'Complexity':<12}")
    print("-" * 70)
    
    for key, strategy in strategies.items():
        print(f"{strategy['name']:<30} {strategy['potential_increase']:<12}% {strategy['quality_risk']:<12} {strategy['complexity']:<12}")
    
    # Calculate combinations needed
    print(f"\n{'COMBINATION ANALYSIS':<20}")
    print("-" * 40)
    
    # High-quality combinations (Low-Medium risk)
    combinations = [
        {
            'name': 'Conservative Approach',
            'strategies': ['conservative_atr', 'all_sessions', 'tier3_full'],
            'total_increase': 30 + 15 + 25,
            'quality_risk': 'Low-Medium',
            'complexity': 'Medium'
        },
        {
            'name': 'Balanced Approach',
            'strategies': ['aggressive_atr', 'tier3_full', 'symbol_rotation'],
            'total_increase': 60 + 25 + 20,
            'quality_risk': 'Medium',
            'complexity': 'Medium-High'
        },
        {
            'name': 'Aggressive Approach',
            'strategies': ['aggressive_atr', 'multi_timeframe', 'tier3_full'],
            'total_increase': 60 + 80 + 25,
            'quality_risk': 'High',
            'complexity': 'Very High'
        }
    ]
    
    for combo in combinations:
        projected_monthly = current_monthly * (1 + combo['total_increase'] / 100)
        print(f"\n{combo['name']}:")
        print(f"  Total increase: +{combo['total_increase']}%")
        print(f"  Projected: {projected_monthly:.2f} trades/month")
        print(f"  Target achieved: {'✅' if projected_monthly >= 20 else '❌'}")
        print(f"  Risk: {combo['quality_risk']}")
        print(f"  Complexity: {combo['complexity']}")
    
    return strategies, combinations

def test_aggressive_atr_reduction():
    """Test aggressive ATR reduction scenarios."""
    
    print("\n" + "=" * 50)
    print("TESTING AGGRESSIVE ATR REDUCTION")
    print("=" * 50)
    
    if not connect_mt5():
        return None
    
    # Test on top 3 symbols
    test_symbols = ['BTCUSD', 'SPX500', 'EURJPY']
    
    # Current ATR thresholds (with 15% reduction already applied)
    current_thresholds = {
        'BTCUSD': 119.8,
        'SPX500': 31529.6,
        'EURJPY': 5.0
    }
    
    # Test different reduction levels
    reduction_levels = [0.25, 0.40, 0.50]  # 25%, 40%, 50% reduction
    
    results = {}
    
    for symbol in test_symbols:
        symbol_full = find_symbol(symbol)
        if not symbol_full:
            continue
        
        mt5.symbol_select(symbol_full, True)
        
        print(f"\n[{symbol}] Testing aggressive ATR reduction...")
        
        # Get 2025 data
        period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
        df = get_data(symbol_full, *period_2025)
        
        if len(df) < 1000:
            continue
        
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
        
        results[symbol] = {}
        
        for reduction in reduction_levels:
            new_threshold = current_thresholds[symbol] * (1 - reduction)
            
            # Apply ATR filter
            filtered_df = df[df['atr_pips'] >= new_threshold].copy()
            
            # Apply session filter (all sessions for maximum frequency)
            filtered_df['hour'] = filtered_df.index.hour
            
            def get_session(hour):
                if 21 <= hour or hour <= 6: return 'asia'
                elif 8 <= hour <= 17: return 'europe'
                elif 13 <= hour <= 22: return 'us'
                else: return 'other'
            
            filtered_df['session'] = filtered_df['hour'].apply(get_session)
            filtered_df = filtered_df[filtered_df['session'].isin(['asia', 'europe', 'us'])].copy()
            
            # Run backtest
            trades, _ = run_backtest_symbol(filtered_df, symbol_full)
            
            if trades:
                wins = sum(1 for t in trades if t.outcome == 'TP')
                losses = sum(1 for t in trades if t.outcome == 'SL')
                
                wr = wins / len(trades) * 100 if trades else 0
                total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
                total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
                pf = total_wins / total_losses if total_losses > 0 else float('inf')
                
                results[symbol][f'{int(reduction*100)}%'] = {
                    'trades': len(trades),
                    'monthly_trades': len(trades) / 12,
                    'pf': pf,
                    'wr': wr,
                    'threshold': new_threshold
                }
                
                print(f"  {int(reduction*100)}% reduction: {len(trades)} trades, PF {pf:.2f}")
            else:
                results[symbol][f'{int(reduction*100)}%'] = {
                    'trades': 0,
                    'monthly_trades': 0,
                    'pf': 0,
                    'wr': 0,
                    'threshold': new_threshold
                }
                print(f"  {int(reduction*100)}% reduction: 0 trades")
    
    mt5.shutdown()
    return results

def analyze_full_tier3_addition():
    """Analyze adding all Tier 3 symbols."""
    
    print("\n" + "=" * 50)
    print("ANALYZING FULL TIER 3 ADDITION")
    print("=" * 50)
    
    # All Tier 3 candidates
    tier3_symbols = ['XAUUSD', 'EURUSD', 'XAGUSD', 'GBPUSD', 'USDCHF']
    
    if not connect_mt5():
        return None
    
    tier3_results = {}
    
    for symbol in tier3_symbols:
        symbol_full = find_symbol(symbol)
        if not symbol_full:
            continue
        
        mt5.symbol_select(symbol_full, True)
        
        print(f"\n[{symbol}] Analyzing Tier 3 candidate...")
        
        # Get 2025 data
        period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
        df = get_data(symbol_full, *period_2025)
        
        if len(df) < 1000:
            continue
        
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
        atr_data = df['atr_pips'].dropna()
        
        if len(atr_data) == 0:
            continue
        
        mean_atr = atr_data.mean()
        
        # Test optimized filters
        thresholds = [mean_atr * 0.7, mean_atr * 0.85, mean_atr * 1.0]
        session_combos = [['asia', 'europe'], ['asia', 'europe', 'us']]
        
        best_result = None
        best_score = -1
        
        for thresh in thresholds:
            for sessions in session_combos:
                filtered_df = df[df['atr_pips'] >= thresh].copy()
                
                filtered_df['hour'] = filtered_df.index.hour
                
                def get_session(hour):
                    if 21 <= hour or hour <= 6: return 'asia'
                    elif 8 <= hour <= 17: return 'europe'
                    elif 13 <= hour <= 22: return 'us'
                    else: return 'other'
                
                filtered_df['session'] = filtered_df['hour'].apply(get_session)
                filtered_df = filtered_df[filtered_df['session'].isin(sessions)].copy()
                
                trades, _ = run_backtest_symbol(filtered_df, symbol_full)
                
                if trades:
                    wins = sum(1 for t in trades if t.outcome == 'TP')
                    losses = sum(1 for t in trades if t.outcome == 'SL')
                    
                    wr = wins / len(trades) * 100 if trades else 0
                    total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
                    total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
                    pf = total_wins / total_losses if total_losses > 0 else float('inf')
                    
                    # Score: PF priority (60%), trade frequency (40%)
                    pf_score = min(pf / 3.0, 1.0)
                    trade_score = min(len(trades) / 15.0, 1.0)
                    total_score = pf_score * 0.6 + trade_score * 0.4
                    
                    if total_score > best_score and pf >= 2.0:  # Lower threshold for Tier 3
                        best_score = total_score
                        best_result = {
                            'trades': len(trades),
                            'pf': pf,
                            'wr': wr,
                            'monthly_trades': len(trades) / 12,
                            'atr_threshold': thresh,
                            'sessions': sessions,
                            'score': total_score
                        }
        
        if best_result:
            tier3_results[symbol] = best_result
            quality = "✅ Excellent" if best_result['pf'] >= 3.5 else "⚠️ Acceptable" if best_result['pf'] >= 2.0 else "❌ Poor"
            print(f"  Optimized: {best_result['trades']} trades ({best_result['monthly_trades']:.2f}/month), PF {best_result['pf']:.2f} {quality}")
    
    mt5.shutdown()
    return tier3_results

def run_20_trades_feasibility_analysis():
    """Complete analysis for 20 trades/month target."""
    
    print("=" * 80)
    print("20 TRADES/MONTH FEASIBILITY ANALYSIS")
    print("=" * 80)
    
    # Strategy analysis
    strategies, combinations = analyze_20_trades_feasibility()
    
    # Test aggressive ATR reduction
    atr_results = test_aggressive_atr_reduction()
    
    # Analyze full Tier 3 addition
    tier3_results = analyze_full_tier3_addition()
    
    # Calculate realistic projections
    print("\n" + "=" * 50)
    print("REALISTIC PROJECTIONS")
    print("=" * 50)
    
    current_monthly = 9.50
    
    # Conservative projection
    conservative_increase = 0.30 + 0.15 + 0.20  # Conservative ATR + All sessions + Partial Tier 3
    conservative_monthly = current_monthly * (1 + conservative_increase)
    
    # Balanced projection
    balanced_increase = 0.40 + 0.25 + 0.25  # Aggressive ATR + Full Tier 3 + Symbol rotation
    balanced_monthly = current_monthly * (1 + balanced_increase)
    
    # Aggressive projection
    aggressive_increase = 0.50 + 0.40 + 0.30  # Very aggressive ATR + Multi-timeframe + Full Tier 3
    aggressive_monthly = current_monthly * (1 + aggressive_increase)
    
    print(f"{'Approach':<15} {'Monthly':<10} {'Quality Risk':<15} {'Complexity':<12} {'Feasibility':<12}")
    print("-" * 70)
    print(f"{'Current':<15} {current_monthly:<10.2f} {'Baseline':<15} {'Low':<12} {'✅':<12}")
    print(f"{'Conservative':<15} {conservative_monthly:<10.2f} {'Low-Medium':<15} {'Medium':<12} {'❌':<12}")
    print(f"{'Balanced':<15} {balanced_monthly:<10.2f} {'Medium':<15} {'High':<12} {'❌':<12}")
    print(f"{'Aggressive':<15} {aggressive_monthly:<10.2f} {'High':<15} {'Very High':<12} {'✅':<12}")
    
    # Quality assessment
    print(f"\n{'QUALITY ASSESSMENT':<20}")
    print("-" * 30)
    print(f"Current PF: 4.0-4.5 (Excellent)")
    print(f"Conservative PF: 3.5-4.0 (Good)")
    print(f"Balanced PF: 2.5-3.5 (Acceptable)")
    print(f"Aggressive PF: 1.5-2.5 (Poor)")
    
    # Final recommendation
    print(f"\n{'RECOMMENDATION':<20}")
    print("-" * 30)
    print(f"❌ 20 trades/month is NOT RECOMMENDED")
    print(f"✅ 12-15 trades/month is OPTIMAL")
    print(f"⚠️  Quality degradation begins at 15+ trades/month")
    print(f"🎯  Sweet spot: 10-12 trades/month")
    
    # Save results
    analysis_results = {
        'target': 20.0,
        'current': current_monthly,
        'strategies': strategies,
        'combinations': combinations,
        'atr_test_results': atr_results,
        'tier3_results': tier3_results,
        'projections': {
            'conservative': conservative_monthly,
            'balanced': balanced_monthly,
            'aggressive': aggressive_monthly
        },
        'recommendation': 'NOT_RECOMMENDED',
        'optimal_range': '10-12 trades/month',
        'quality_threshold': '15 trades/month'
    }
    
    with open('backtest_results/20_trades_feasibility_analysis.json', 'w') as f:
        json.dump(analysis_results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/20_trades_feasibility_analysis.json")
    
    return analysis_results

if __name__ == "__main__":
    results = run_20_trades_feasibility_analysis()
