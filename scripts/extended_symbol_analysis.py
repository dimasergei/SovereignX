#!/usr/bin/env python3
"""
Extended Symbol Analysis - Testing More Symbols
Analyze additional symbols beyond the current 19 for potential inclusion.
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

# Extended symbol list beyond current 19
EXTENDED_SYMBOLS = [
    # Forex pairs not yet tested
    'AUDJPY', 'CADJPY', 'CHFJPY', 'EURAUD', 'EURCHF', 'EURCAD', 'EURNZD',
    'GBPAUD', 'GBPCAD', 'GBPCHF', 'GBPNZD', 'NZDCAD', 'NZDCHF', 'NZDJPY',
    'USDCAD', 'USDCHF', 'USDCNY', 'USDMXN', 'USDNOK', 'USDPLN', 'USDRUB',
    'USDSEK', 'USDSGD', 'USDTRY', 'USDZAR',
    
    # Additional indices
    'DAX', 'CAC40', 'FTSE100', 'NIKKEI225', 'ASX200', 'HSI', 'SHANGHAI',
    'NASDAQ100', 'DOWJONES', 'RUSSELL2000', 'VIX', 'STOXX50',
    
    # Additional commodities
    'BRENT', 'WTI', 'NATGAS', 'COPPER', 'ALUMINUM', 'ZINC', 'NICKEL',
    
    # Additional crypto
    'ETHUSD', 'LTCUSD', 'XRPUSD', 'ADAUSD', 'DOTUSD', 'LINKUSD', 'BCHUSD',
    
    # Bonds
    'US10Y', 'US30Y', 'GER10Y', 'UK10Y', 'JPN10Y'
]

def analyze_extended_symbols():
    """Analyze extended symbol list for potential candidates."""
    
    print("=" * 80)
    print("EXTENDED SYMBOL ANALYSIS - TESTING MORE SYMBOLS")
    print("=" * 80)
    
    if not connect_mt5():
        return None
    
    print(f"Testing {len(EXTENDED_SYMBOLS)} additional symbols...")
    
    results = {}
    successful_tests = 0
    failed_tests = 0
    
    for symbol in EXTENDED_SYMBOLS:
        symbol_full = find_symbol(symbol)
        if not symbol_full:
            print(f"[SKIP] {symbol} - not found")
            failed_tests += 1
            continue
        
        mt5.symbol_select(symbol_full, True)
        
        print(f"\n[{symbol}] Analyzing extended candidate...")
        
        # Get 2025 data
        period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
        df = get_data(symbol_full, *period_2025)
        
        if len(df) < 1000:
            print(f"  [SKIP] Insufficient data: {len(df)} bars")
            failed_tests += 1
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
        elif 'BTC' in symbol or 'ETH' in symbol or 'LTC' in symbol or 'XRP' in symbol:
            pip_multiplier = 1
        elif 'BRENT' in symbol or 'WTI' in symbol or 'NATGAS' in symbol:
            pip_multiplier = 100
        else:
            pip_multiplier = 10000
        
        df['atr_pips'] = df['atr_14'] * pip_multiplier
        atr_data = df['atr_pips'].dropna()
        
        if len(atr_data) == 0:
            print(f"  [SKIP] No ATR data available")
            failed_tests += 1
            continue
        
        mean_atr = atr_data.mean()
        std_atr = atr_data.std()
        
        # Test multiple ATR thresholds
        thresholds = [
            mean_atr * 0.7,  # Aggressive
            mean_atr * 0.85, # Conservative
            mean_atr * 1.0,  # Standard
            mean_atr * 1.2   # Conservative
        ]
        
        session_combos = [
            ['asia', 'europe'],
            ['asia', 'europe', 'us'],
            ['europe', 'us'],
            ['asia', 'us']
        ]
        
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
                    
                    # Scoring: PF priority (50%), trade frequency (30%), win rate (20%)
                    pf_score = min(pf / 3.0, 1.0)  # Cap at 1.0
                    trade_score = min(len(trades) / 20.0, 1.0)  # Cap at 1.0
                    wr_score = wr / 100.0
                    
                    total_score = pf_score * 0.5 + trade_score * 0.3 + wr_score * 0.2
                    
                    if total_score > best_score and pf >= 2.0:  # Minimum PF threshold
                        best_score = total_score
                        best_result = {
                            'trades': len(trades),
                            'pf': pf,
                            'wr': wr,
                            'monthly_trades': len(trades) / 12,
                            'atr_threshold': thresh,
                            'sessions': sessions,
                            'score': total_score,
                            'mean_atr': mean_atr,
                            'std_atr': std_atr
                        }
        
        if best_result:
            results[symbol] = best_result
            successful_tests += 1
            
            # Quality assessment
            if best_result['pf'] >= 4.0:
                quality = "✅ Excellent"
            elif best_result['pf'] >= 3.0:
                quality = "⚠️ Good"
            elif best_result['pf'] >= 2.0:
                quality = "⚠️ Acceptable"
            else:
                quality = "❌ Poor"
            
            print(f"  ✅ {best_result['trades']} trades ({best_result['monthly_trades']:.2f}/month)")
            print(f"     PF {best_result['pf']:.2f}, WR {best_result['wr']:.1f}%")
            print(f"     Quality: {quality}, Score: {best_result['score']:.3f}")
        else:
            failed_tests += 1
            print(f"  ❌ No acceptable results")
    
    mt5.shutdown()
    
    print(f"\n{'EXTENDED SYMBOL ANALYSIS SUMMARY':<50}")
    print("-" * 50)
    print(f"Total symbols tested: {len(EXTENDED_SYMBOLS)}")
    print(f"Successful tests: {successful_tests}")
    print(f"Failed tests: {failed_tests}")
    print(f"Success rate: {successful_tests/len(EXTENDED_SYMBOLS)*100:.1f}%")
    
    return results

def categorize_extended_results(results):
    """Categorize extended symbol results by performance."""
    
    if not results:
        return None
    
    print(f"\n{'CATEGORIZING EXTENDED RESULTS':<50}")
    print("-" * 50)
    
    categories = {
        'excellent': [],
        'good': [],
        'acceptable': [],
        'high_frequency': [],
        'high_quality': []
    }
    
    for symbol, result in results.items():
        # Quality categories
        if result['pf'] >= 4.0:
            categories['excellent'].append((symbol, result))
        elif result['pf'] >= 3.0:
            categories['good'].append((symbol, result))
        elif result['pf'] >= 2.0:
            categories['acceptable'].append((symbol, result))
        
        # High frequency (>= 1.5 trades/month)
        if result['monthly_trades'] >= 1.5:
            categories['high_frequency'].append((symbol, result))
        
        # High quality (PF >= 3.5 AND >= 0.5 trades/month)
        if result['pf'] >= 3.5 and result['monthly_trades'] >= 0.5:
            categories['high_quality'].append((symbol, result))
    
    # Print category summaries
    for category, symbols in categories.items():
        if symbols:
            print(f"\n{category.upper()} ({len(symbols)} symbols):")
            for symbol, result in symbols[:5]:  # Top 5 only
                print(f"  {symbol}: {result['monthly_trades']:.2f}/month, PF {result['pf']:.2f}")
            if len(symbols) > 5:
                print(f"  ... and {len(symbols) - 5} more")
    
    return categories

def calculate_extended_impact(results, categories):
    """Calculate impact of adding extended symbols."""
    
    if not results or not categories:
        return None
    
    print(f"\n{'EXTENDED SYMBOLS IMPACT ANALYSIS':<50}")
    print("-" * 50)
    
    current_monthly = 9.50
    
    # Different addition scenarios
    scenarios = {
        'excellent_only': categories.get('excellent', []),
        'high_quality': categories.get('high_quality', []),
        'high_frequency': categories.get('high_frequency', []),
        'all_acceptable': categories.get('excellent', []) + categories.get('good', []) + categories.get('acceptable', [])
    }
    
    print(f"{'Scenario':<20} {'Symbols':<8} {'Monthly':<10} {'Total':<10} {'Quality':<10}")
    print("-" * 60)
    
    for scenario_name, symbols in scenarios.items():
        additional_monthly = sum(result['monthly_trades'] for _, result in symbols)
        total_monthly = current_monthly + additional_monthly
        
        # Calculate average quality
        if symbols:
            avg_pf = sum(result['pf'] for _, result in symbols) / len(symbols)
            quality = f"{avg_pf:.2f}"
        else:
            quality = "N/A"
        
        print(f"{scenario_name:<20} {len(symbols):<8} {additional_monthly:<10.2f} {total_monthly:<10.2f} {quality:<10}")
    
    # Find optimal combination for 20 trades/month target
    print(f"\n{'OPTIMAL COMBINATION ANALYSIS':<50}")
    print("-" * 50)
    
    # Sort by score
    sorted_symbols = sorted(results.items(), key=lambda x: x[1]['score'], reverse=True)
    
    # Greedy approach to reach 20 trades/month
    target = 20.0
    current = current_monthly
    selected_symbols = []
    
    for symbol, result in sorted_symbols:
        if current >= target:
            break
        if result['pf'] >= 2.5:  # Minimum quality threshold
            selected_symbols.append((symbol, result))
            current += result['monthly_trades']
    
    print(f"Target: {target:.2f} trades/month")
    print(f"Current: {current_monthly:.2f} trades/month")
    print(f"Selected {len(selected_symbols)} additional symbols:")
    
    total_pf = 0
    for symbol, result in selected_symbols:
        print(f"  {symbol}: +{result['monthly_trades']:.2f}/month, PF {result['pf']:.2f}")
        total_pf += result['pf']
    
    print(f"Projected total: {current:.2f} trades/month")
    print(f"Target achieved: {'✅' if current >= target else '❌'}")
    
    if selected_symbols:
        avg_pf = total_pf / len(selected_symbols)
        print(f"Average new symbol PF: {avg_pf:.2f}")
        print(f"Quality: {'Excellent' if avg_pf >= 4.0 else 'Good' if avg_pf >= 3.0 else 'Acceptable' if avg_pf >= 2.5 else 'Poor'}")
    
    return {
        'scenarios': scenarios,
        'optimal_combination': selected_symbols,
        'projected_total': current,
        'target_achieved': current >= target
    }

def run_extended_symbol_analysis():
    """Complete extended symbol analysis."""
    
    print("=" * 80)
    print("EXTENDED SYMBOL ANALYSIS - TESTING MORE SYMBOLS")
    print("=" * 80)
    
    # Analyze extended symbols
    results = analyze_extended_symbols()
    
    if not results:
        print("No successful extended symbol tests")
        return None
    
    # Categorize results
    categories = categorize_extended_results(results)
    
    # Calculate impact
    impact_analysis = calculate_extended_impact(results, categories)
    
    # Save results
    analysis_results = {
        'analysis_date': datetime.now().isoformat(),
        'symbols_tested': len(EXTENDED_SYMBOLS),
        'successful_tests': len(results),
        'results': results,
        'categories': {k: [(s, {'monthly_trades': r['monthly_trades'], 'pf': r['pf'], 'score': r['score']}) for s, r in v] for k, v in categories.items()},
        'impact_analysis': impact_analysis
    }
    
    with open('backtest_results/extended_symbol_analysis.json', 'w') as f:
        json.dump(analysis_results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/extended_symbol_analysis.json")
    
    return analysis_results

if __name__ == "__main__":
    results = run_extended_symbol_analysis()
