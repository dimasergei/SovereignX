#!/usr/bin/env python3
"""
Alternative Frequency Optimization Strategies
Explore additional methods to increase trade frequency without sacrificing quality.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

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

# Current approved symbols (excluding NZDUSD)
APPROVED_SYMBOLS = ['EURJPY', 'GBPJPY', 'USDJPY', 'USDCAD', 
                    'US30', 'BTCUSD', 'SPX500', 'AUDUSD', 'EURGBP', 'CADJPY']

def test_session_expansion(symbol: str, current_sessions: list, atr_threshold: float) -> dict:
    """Test adding more session windows to increase frequency."""
    
    # Get 2025 data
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
    
    # Apply ATR filter
    filtered_df = df[df['atr_pips'] >= atr_threshold].copy()
    
    # Test different session combinations
    session_options = {
        'current': current_sessions,
        'add_us': current_sessions + ['us'] if 'us' not in current_sessions else current_sessions,
        'add_asia': current_sessions + ['asia'] if 'asia' not in current_sessions else current_sessions,
        'add_europe': current_sessions + ['europe'] if 'europe' not in current_sessions else current_sessions,
        'all_sessions': ['asia', 'europe', 'us']
    }
    
    results = {}
    
    for option_name, sessions in session_options.items():
        # Remove duplicates
        sessions = list(set(sessions))
        
        # Apply session filter
        test_df = filtered_df.copy()
        test_df['hour'] = test_df.index.hour
        
        def get_session(hour):
            if 21 <= hour or hour <= 6: return 'asia'
            elif 8 <= hour <= 17: return 'europe'
            elif 13 <= hour <= 22: return 'us'
            else: return 'other'
        
        test_df['session'] = test_df['hour'].apply(get_session)
        test_df = test_df[test_df['session'].isin(sessions)].copy()
        
        # Run backtest
        trades, _ = run_backtest_symbol(test_df, symbol)
        
        if trades:
            wins = sum(1 for t in trades if t.outcome == 'TP')
            losses = sum(1 for t in trades if t.outcome == 'SL')
            
            wr = wins / len(trades) * 100 if trades else 0
            total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
            total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
            pf = total_wins / total_losses if total_losses > 0 else float('inf')
            
            results[option_name] = {
                'trades': len(trades),
                'monthly_trades': len(trades) / 12,
                'pf': pf,
                'wr': wr,
                'sessions': sessions
            }
        else:
            results[option_name] = {
                'trades': 0,
                'monthly_trades': 0,
                'pf': 0,
                'wr': 0,
                'sessions': sessions
            }
    
    return results

def test_timeframe_optimization(symbol: str, atr_threshold: float, sessions: list) -> dict:
    """Test different timeframes for additional opportunities."""
    
    # Test M5 and M30 timeframes
    timeframes = ['M5', 'M15', 'M30']
    results = {}
    
    for tf in timeframes:
        try:
            # Get data for different timeframe
            period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
            df = get_data(symbol, *period_2025, timeframe=tf)
            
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
            
            # Apply filters
            filtered_df = df[df['atr_pips'] >= atr_threshold].copy()
            
            # Session filter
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
                
                wr = wins / len(trades) * 100 if trades else 0
                total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
                total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
                pf = total_wins / total_losses if total_losses > 0 else float('inf')
                
                results[tf] = {
                    'trades': len(trades),
                    'monthly_trades': len(trades) / 12,
                    'pf': pf,
                    'wr': wr
                }
            
        except Exception as e:
            print(f"  Error testing {tf} for {symbol}: {e}")
            continue
    
    return results

def analyze_additional_symbols() -> dict:
    """Analyze potential additional symbols from Tier 3."""
    
    # Tier 3 candidates
    tier3_candidates = ['XAUUSD', 'EURUSD', 'XAGUSD']
    
    results = {}
    
    for symbol in tier3_candidates:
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
        thresholds = [mean_atr * 0.8, mean_atr * 1.0, mean_atr * 1.2]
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
                    
                    # Score: PF priority (70%), trade frequency (30%)
                    pf_score = min(pf / 3.0, 1.0)
                    trade_score = min(len(trades) / 20.0, 1.0)
                    total_score = pf_score * 0.7 + trade_score * 0.3
                    
                    if total_score > best_score and pf >= 2.5:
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
            results[symbol] = best_result
            print(f"  Optimized: {best_result['trades']} trades, PF {best_result['pf']:.2f}")
    
    return results

def run_alternative_optimization_analysis():
    """Run comprehensive analysis of alternative optimization strategies."""
    print("=" * 80)
    print("ALTERNATIVE FREQUENCY OPTIMIZATION STRATEGIES")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Load current parameters
    current_params = {
        'EURJPY': {'atr': 5.0, 'sessions': ['asia', 'europe']},
        'GBPJPY': {'atr': 7.6, 'sessions': ['asia', 'europe', 'us']},
        'USDJPY': {'atr': 6.5, 'sessions': ['asia', 'europe', 'us']},
        'USDCAD': {'atr': 3.3, 'sessions': ['asia', 'europe', 'us']},
        'US30': {'atr': 228176.7, 'sessions': ['asia', 'europe']},
        'BTCUSD': {'atr': 119.8, 'sessions': ['asia', 'europe']},
        'SPX500': {'atr': 31529.6, 'sessions': ['asia', 'europe', 'us']},
        'AUDUSD': {'atr': 3.9, 'sessions': ['asia', 'europe', 'us']},
        'EURGBP': {'atr': 2.5, 'sessions': ['asia', 'europe']},
        'CADJPY': {'atr': 6.2, 'sessions': ['asia', 'europe', 'us']}
    }
    
    # Strategy 1: Session Expansion
    print("\n" + "=" * 50)
    print("STRATEGY 1: SESSION EXPANSION")
    print("=" * 50)
    
    session_results = {}
    total_current = 0
    total_expanded = 0
    
    for symbol in APPROVED_SYMBOLS[:5]:  # Test top 5 symbols
        symbol_full = find_symbol(symbol)
        if not symbol_full:
            continue
        
        mt5.symbol_select(symbol_full, True)
        
        params = current_params[symbol]
        result = test_session_expansion(symbol_full, params['sessions'], params['atr'])
        
        if result:
            session_results[symbol] = result
            current_trades = result['current']['trades']
            expanded_trades = result['all_sessions']['trades']
            
            total_current += current_trades
            total_expanded += expanded_trades
            
            print(f"\n{symbol}:")
            print(f"  Current: {current_trades} trades ({result['current']['monthly_trades']:.2f}/month)")
            print(f"  All sessions: {expanded_trades} trades ({result['all_sessions']['monthly_trades']:.2f}/month)")
            print(f"  Increase: +{expanded_trades - current_trades} trades")
    
    session_increase = total_expanded - total_current
    print(f"\nSession Expansion Summary:")
    print(f"  Current (5 symbols): {total_current} trades")
    print(f"  All sessions: {total_expanded} trades")
    print(f"  Increase: +{session_increase} trades (+{session_increase/12:.2f}/month)")
    
    # Strategy 2: Additional Tier 3 Symbols
    print("\n" + "=" * 50)
    print("STRATEGY 2: ADD TIER 3 SYMBOLS")
    print("=" * 50)
    
    tier3_results = analyze_additional_symbols()
    
    if tier3_results:
        tier3_total = sum(result['trades'] for result in tier3_results.values())
        tier3_monthly = sum(result['monthly_trades'] for result in tier3_results.values())
        
        print(f"\nTier 3 Analysis:")
        for symbol, result in tier3_results.items():
            print(f"  {symbol}: {result['trades']} trades ({result['monthly_trades']:.2f}/month), PF {result['pf']:.2f}")
        
        print(f"\nTier 3 Total: {tier3_total} trades ({tier3_monthly:.2f}/month)")
    else:
        print("No acceptable Tier 3 candidates found")
    
    # Strategy 3: Conservative Factor Adjustment
    print("\n" + "=" * 50)
    print("STRATEGY 3: CONSERVATIVE FACTOR ADJUSTMENT")
    print("=" * 50)
    
    current_monthly = 8.50  # Current projection with 15% ATR loosening
    
    print(f"Current conservative factor: 0.85")
    print(f"Current projection: {current_monthly:.2f} trades/month")
    print(f"\nAlternative projections:")
    print(f"  Factor 0.90: {current_monthly/0.85*0.90:.2f} trades/month (+{current_monthly/0.85*0.90-current_monthly:.2f})")
    print(f"  Factor 0.95: {current_monthly/0.85*0.95:.2f} trades/month (+{current_monthly/0.85*0.95-current_monthly:.2f})")
    print(f"  Factor 1.00: {current_monthly/0.85*1.00:.2f} trades/month (+{current_monthly/0.85*1.00-current_monthly:.2f})")
    
    # Strategy 4: Multi-Timeframe Analysis
    print("\n" + "=" * 50)
    print("STRATEGY 4: MULTI-TIMEFRAME OPPORTUNITIES")
    print("=" * 50)
    
    # Test one symbol for timeframe analysis
    test_symbol = find_symbol('BTCUSD')
    if test_symbol:
        mt5.symbol_select(test_symbol, True)
        
        tf_results = test_timeframe_optimization(test_symbol, current_params['BTCUSD']['atr'], current_params['BTCUSD']['sessions'])
        
        if tf_results:
            print(f"\nBTCUSD Timeframe Analysis:")
            for tf, result in tf_results.items():
                print(f"  {tf}: {result['trades']} trades ({result['monthly_trades']:.2f}/month), PF {result['pf']:.2f}")
    
    mt5.shutdown()
    
    # Summary and Recommendations
    print("\n" + "=" * 50)
    print("OPTIMIZATION STRATEGY COMPARISON")
    print("=" * 50)
    
    strategies = {
        'Current (15% ATR)': {'monthly': 8.50, 'quality': 'High', 'complexity': 'Low'},
        'Session Expansion': {'monthly': current_monthly + session_increase/12, 'quality': 'Medium', 'complexity': 'Low'},
        'Add Tier 3 Symbols': {'monthly': current_monthly + tier3_monthly, 'quality': 'Variable', 'complexity': 'Medium'},
        'Conservative Factor 0.95': {'monthly': current_monthly/0.85*0.95, 'quality': 'High', 'complexity': 'Very Low'},
        'Multi-Timeframe': {'monthly': 'Unknown', 'quality': 'Medium', 'complexity': 'High'}
    }
    
    print(f"{'Strategy':<25} {'Monthly':<10} {'Quality':<12} {'Complexity':<12}")
    print("-" * 65)
    
    for strategy, details in strategies.items():
        monthly = details['monthly']
        if isinstance(monthly, float):
            monthly_str = f"{monthly:.2f}"
        else:
            monthly_str = str(monthly)
        
        print(f"{strategy:<25} {monthly_str:<10} {details['quality']:<12} {details['complexity']:<12}")
    
    print(f"\n{'RECOMMENDATIONS':<25}")
    print("-" * 25)
    print("1. Easiest: Adjust conservative factor to 0.95 (+0.75 trades/month)")
    print("2. Medium effort: Session expansion for selective symbols")
    print("3. High effort: Add optimized Tier 3 symbols")
    print("4. Research: Multi-timeframe analysis (complex)")
    
    return {
        'session_expansion': session_results,
        'tier3_addition': tier3_results,
        'conservative_adjustment': current_monthly,
        'timeframe_analysis': tf_results if 'tf_results' in locals() else {}
    }

if __name__ == "__main__":
    results = run_alternative_optimization_analysis()
    
    with open('backtest_results/alternative_optimization_strategies.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/alternative_optimization_strategies.json")
