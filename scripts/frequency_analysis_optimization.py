#!/usr/bin/env python3
"""
Trade Frequency Analysis & Optimization
Identify root causes of frequency discrepancy and propose solutions.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load all necessary data
def load_all_data():
    """Load all relevant backtest and optimization data."""
    data = {}
    
    # Load 3-year backtest data
    with open('backtest_results/ict_multi_symbol_20260129_200712.json', 'r') as f:
        data['backtest_3yr'] = json.load(f)
    
    # Load Tier 2 optimization data
    with open('backtest_results/tier2_optimization.json', 'r') as f:
        data['tier2_opt'] = json.load(f)
    
    # Load 2025 isolation data for Tier 1
    with open('backtest_results/symbol_isolation_test.json', 'r') as f:
        data['tier1_2025'] = json.load(f)
    
    # Load 2025 isolation data for Tier 2
    with open('backtest_results/symbol_isolation_2025_remaining.json', 'r') as f:
        data['tier2_2025'] = json.load(f)
    
    return data

def create_trade_frequency_table(data):
    """Create detailed trade frequency breakdown table."""
    
    # Define symbols
    tier1_symbols = ['EURJPY', 'GBPJPY', 'USDJPY', 'USDCAD']
    tier2_symbols = ['US30', 'BTCUSD', 'SPX500', 'AUDUSD', 'NZDUSD', 'EURGBP', 'CADJPY']
    
    table = []
    
    # Process Tier 1 symbols
    for symbol in tier1_symbols:
        # 3Yr data
        symbol_3yr = data['backtest_3yr']['by_symbol'].get(symbol, {})
        trades_3yr = symbol_3yr.get('trades', 0)
        monthly_3yr = trades_3yr / 36
        
        # 2025 data
        symbol_2025 = next((s for s in data['tier1_2025'] if s['symbol'] == symbol + '.x'), {})
        trades_2025 = symbol_2025.get('trades_2025', 0)
        monthly_2025 = trades_2025 / 12
        
        # Filter parameters (from previous analysis)
        filter_params = {
            'EURJPY': {'atr': 5.9, 'sessions': 'Asia+Europe'},
            'GBPJPY': {'atr': 8.9, 'sessions': 'All'},
            'USDJPY': {'atr': 7.7, 'sessions': 'All'},
            'USDCAD': {'atr': 3.9, 'sessions': 'All'}
        }
        
        params = filter_params.get(symbol, {'atr': 'N/A', 'sessions': 'N/A'})
        
        # Expected live trades (conservative estimate based on 2025)
        expected_live = monthly_2025 * 0.9  # 90% of 2025 performance
        
        table.append({
            'Symbol': symbol,
            'Tier': 'T1',
            '3Yr Trades': trades_3yr,
            '3Yr Mo/Avg': round(monthly_3yr, 2),
            '2025 Trades': trades_2025,
            '2025 Mo/Avg': round(monthly_2025, 2),
            'ATR Filter': f"{params['atr']} pips",
            'Sessions': params['sessions'],
            'Expected Live Mo/Trades': round(expected_live, 2)
        })
    
    # Process Tier 2 symbols
    for symbol in tier2_symbols:
        # 3Yr data
        symbol_3yr = data['backtest_3yr']['by_symbol'].get(symbol, {})
        trades_3yr = symbol_3yr.get('trades', 0)
        monthly_3yr = trades_3yr / 36
        
        # 2025 data
        symbol_2025 = next((s for s in data['tier2_2025']['results'] if s['symbol'] == symbol + '.x'), {})
        trades_2025 = symbol_2025.get('trades_2025', 0)
        monthly_2025 = trades_2025 / 12
        
        # Filter parameters from optimization
        opt_data = data['tier2_opt'].get(symbol + '.x', {})
        atr_threshold = opt_data.get('atr_threshold', 0)
        sessions = opt_data.get('sessions', [])
        
        # Format ATR for display
        if symbol in ['US30', 'SPX500']:
            atr_display = f"{atr_threshold:.0f}"
        else:
            atr_display = f"{atr_threshold:.1f}"
        
        # Expected live trades (conservative estimate)
        expected_live = monthly_2025 * 0.85  # 85% for Tier 2
        
        table.append({
            'Symbol': symbol,
            'Tier': 'T2',
            '3Yr Trades': trades_3yr,
            '3Yr Mo/Avg': round(monthly_3yr, 2),
            '2025 Trades': trades_2025,
            '2025 Mo/Avg': round(monthly_2025, 2),
            'ATR Filter': f"{atr_display} pips",
            'Sessions': '+'.join(sessions),
            'Expected Live Mo/Trades': round(expected_live, 2)
        })
    
    return table

def analyze_frequency_bottlenecks(table):
    """Analyze which symbols/filters are reducing frequency."""
    
    tier1_total = sum(row['Expected Live Mo/Trades'] for row in table if row['Tier'] == 'T1')
    tier2_total = sum(row['Expected Live Mo/Trades'] for row in table if row['Tier'] == 'T2')
    total = tier1_total + tier2_total
    
    # Compare with raw 2025 data
    tier1_raw_2025 = sum(row['2025 Mo/Avg'] for row in table if row['Tier'] == 'T1')
    tier2_raw_2025 = sum(row['2025 Mo/Avg'] for row in table if row['Tier'] == 'T2')
    total_raw_2025 = tier1_raw_2025 + tier2_raw_2025
    
    # Calculate conservative factor impact
    conservative_factor = total / total_raw_2025 if total_raw_2025 > 0 else 0
    
    analysis = {
        'tier1_expected': tier1_total,
        'tier2_expected': tier2_total,
        'total_expected': total,
        'tier1_raw_2025': tier1_raw_2025,
        'tier2_raw_2025': tier2_raw_2025,
        'total_raw_2025': total_raw_2025,
        'conservative_factor': conservative_factor,
        'gap_to_target': 8.0 - total  # Target minimum 8 trades/month
    }
    
    return analysis

def assess_atr_restrictiveness(data):
    """Assess if ATR thresholds are too restrictive."""
    
    # Load ATR analysis data
    with open('backtest_results/volatility_threshold_analysis.json', 'r') as f:
        atr_data = json.load(f)
    
    tier2_symbols = ['US30', 'BTCUSD', 'SPX500', 'AUDUSD', 'NZDUSD', 'EURGBP', 'CADJPY']
    
    restrictiveness = []
    
    for symbol in tier2_symbols:
        # Get optimized ATR threshold
        opt_data = data['tier2_opt'].get(symbol + '.x', {})
        opt_atr = opt_data.get('atr_threshold', 0)
        
        # Get mean ATR from analysis
        symbol_atr_data = atr_data.get(symbol, {})
        if symbol_atr_data:
            mean_atr_2023_24 = symbol_atr_data.get('atr_2023_24', {}).get('avg_atr', 0)
            mean_atr_2025 = symbol_atr_data.get('atr_2025', {}).get('avg_atr', 0)
            
            if mean_atr_2023_24 > 0:
                pct_of_mean_2023_24 = (opt_atr / mean_atr_2023_24) * 100
            else:
                pct_of_mean_2023_24 = 0
                
            if mean_atr_2025 > 0:
                pct_of_mean_2025 = (opt_atr / mean_atr_2025) * 100
            else:
                pct_of_mean_2025 = 0
            
            # Classify restrictiveness
            if pct_of_mean_2023_24 > 120:
                restrict_level = "VERY RESTRICTIVE"
            elif pct_of_mean_2023_24 > 100:
                restrict_level = "MODERATELY RESTRICTIVE"
            elif pct_of_mean_2023_24 > 80:
                restrict_level = "BALANCED"
            else:
                restrict_level = "PERMISSIVE"
            
            restrictiveness.append({
                'Symbol': symbol,
                'Optimized ATR': round(opt_atr, 1),
                'Mean ATR 2023-24': round(mean_atr_2023_24, 1),
                'Mean ATR 2025': round(mean_atr_2025, 1),
                '% of Mean 2023-24': round(pct_of_mean_2023_24, 1),
                '% of Mean 2025': round(pct_of_mean_2025, 1),
                'Restrictiveness': restrict_level
            })
    
    return restrictiveness

def identify_low_frequency_symbols(table):
    """Identify naturally low-frequency symbols."""
    
    low_freq = []
    moderate_freq = []
    high_freq = []
    
    for row in table:
        symbol = row['Symbol']
        monthly_2025 = row['2025 Mo/Avg']
        
        freq_data = {
            'Symbol': symbol,
            '3Yr Monthly': row['3Yr Mo/Avg'],
            '2025 Monthly': monthly_2025,
            'Expected Live': row['Expected Live Mo/Trades']
        }
        
        if monthly_2025 <= 0.5:
            low_freq.append(freq_data)
        elif monthly_2025 <= 1.0:
            moderate_freq.append(freq_data)
        else:
            high_freq.append(freq_data)
    
    return {
        'low_frequency': low_freq,
        'moderate_frequency': moderate_freq,
        'high_frequency': high_freq
    }

def run_frequency_analysis():
    """Run complete frequency analysis."""
    print("=" * 80)
    print("TRADE FREQUENCY ANALYSIS & OPTIMIZATION")
    print("=" * 80)
    
    # Load data
    data = load_all_data()
    
    # Task 1: Trade Frequency Breakdown
    print("\n" + "=" * 50)
    print("TASK 1: TRADE FREQUENCY BREAKDOWN BY SYMBOL")
    print("=" * 50)
    
    table = create_trade_frequency_table(data)
    
    # Print table
    print(f"{'Symbol':<10} {'Tier':<4} {'3Yr Trades':<10} {'3Yr Mo/Avg':<10} {'2025 Trades':<11} {'2025 Mo/Avg':<11} {'ATR Filter':<12} {'Expected Live'}")
    print("-" * 100)
    
    for row in table:
        print(f"{row['Symbol']:<10} {row['Tier']:<4} {row['3Yr Trades']:<10} {row['3Yr Mo/Avg']:<10} "
              f"{row['2025 Trades']:<11} {row['2025 Mo/Avg']:<11} {row['ATR Filter']:<12} {row['Expected Live Mo/Trades']:<11}")
    
    # Calculate totals
    tier1_total = sum(row['Expected Live Mo/Trades'] for row in table if row['Tier'] == 'T1')
    tier2_total = sum(row['Expected Live Mo/Trades'] for row in table if row['Tier'] == 'T2')
    total = tier1_total + tier2_total
    
    print("-" * 100)
    print(f"{'TOTAL':<10} {'':<4} {'':<10} {'':<10} {'':<11} {'':<11} {'':<12} {total:<11}")
    print(f"{'TIER 1':<10} {'':<4} {'':<10} {'':<10} {'':<11} {'':<11} {'':<12} {tier1_total:<11}")
    print(f"{'TIER 2':<10} {'':<4} {'':<10} {'':<10} {'':<11} {'':<11} {'':<12} {tier2_total:<11}")
    
    # Task 2: Identify Frequency Bottlenecks
    print("\n" + "=" * 50)
    print("TASK 2: FREQUENCY BOTTLENECK ANALYSIS")
    print("=" * 50)
    
    analysis = analyze_frequency_bottlenecks(table)
    
    print(f"Tier 1 Expected Frequency: {analysis['tier1_expected']:.2f} trades/month")
    print(f"Tier 2 Expected Frequency: {analysis['tier2_expected']:.2f} trades/month")
    print(f"Total Expected: {analysis['total_expected']:.2f} trades/month")
    print(f"Total Raw 2025: {analysis['total_raw_2025']:.2f} trades/month")
    print(f"Conservative Factor Applied: {analysis['conservative_factor']:.3f}")
    print(f"Gap to Target (8 trades/month): {analysis['gap_to_target']:.2f} trades/month")
    
    # Task 3: ATR Filter Tightness Assessment
    print("\n" + "=" * 50)
    print("TASK 3: ATR FILTER TIGHTNESS ASSESSMENT")
    print("=" * 50)
    
    restrictiveness = assess_atr_restrictiveness(data)
    
    print(f"{'Symbol':<10} {'Opt ATR':<10} {'Mean 2023-24':<12} {'Mean 2025':<10} {'% of Mean':<10} {'Restrictiveness':<20}")
    print("-" * 80)
    
    overly_restrictive = []
    for row in restrictiveness:
        print(f"{row['Symbol']:<10} {row['Optimized ATR']:<10} {row['Mean ATR 2023-24']:<12} "
              f"{row['Mean ATR 2025']:<10} {row['% of Mean 2023-24']:<10} {row['Restrictiveness']:<20}")
        
        if row['Restrictiveness'] in ['VERY RESTRICTIVE', 'MODERATELY RESTRICTIVE']:
            overly_restrictive.append(row)
    
    # Task 4: Conservative Factor Audit
    print("\n" + "=" * 50)
    print("TASK 4: CONSERVATIVE FACTOR AUDIT")
    print("=" * 50)
    
    print(f"Raw 2025 Total: {analysis['total_raw_2025']:.2f} trades/month")
    print(f"After Conservative Factor: {analysis['total_expected']:.2f} trades/month")
    print(f"Conservative Factor: {analysis['conservative_factor']:.3f}")
    
    # Test different factors
    raw_total = analysis['total_raw_2025']
    print(f"\nAlternative Projections:")
    print(f"  With ×0.90 factor: {raw_total * 0.90:.2f} trades/month")
    print(f"  With ×0.95 factor: {raw_total * 0.95:.2f} trades/month")
    print(f"  With ×1.00 factor: {raw_total * 1.00:.2f} trades/month")
    
    # Task 5: Low-Frequency Symbol Identification
    print("\n" + "=" * 50)
    print("TASK 5: LOW-FREQUENCY SYMBOL IDENTIFICATION")
    print("=" * 50)
    
    freq_analysis = identify_low_frequency_symbols(table)
    
    print(f"LOW FREQUENCY (≤0.5 trades/month): {len(freq_analysis['low_frequency'])} symbols")
    for symbol in freq_analysis['low_frequency']:
        print(f"  {symbol['Symbol']}: {symbol['2025 Monthly']:.2f} trades/month")
    
    print(f"\nMODERATE FREQUENCY (0.5-1.0 trades/month): {len(freq_analysis['moderate_frequency'])} symbols")
    for symbol in freq_analysis['moderate_frequency']:
        print(f"  {symbol['Symbol']}: {symbol['2025 Monthly']:.2f} trades/month")
    
    print(f"\nHIGH FREQUENCY (>1.0 trades/month): {len(freq_analysis['high_frequency'])} symbols")
    for symbol in freq_analysis['high_frequency']:
        print(f"  {symbol['Symbol']}: {symbol['2025 Monthly']:.2f} trades/month")
    
    # Root Cause Analysis
    print("\n" + "=" * 50)
    print("ROOT CAUSE ANALYSIS")
    print("=" * 50)
    
    print("PRIMARY BOTTLENECKS IDENTIFIED:")
    print(f"1. Conservative Factor: {analysis['conservative_factor']:.3f} reduces frequency by {(1-analysis['conservative_factor'])*100:.1f}%")
    print(f"2. Low-Frequency Symbols: {len(freq_analysis['low_frequency'])} symbols naturally generate ≤0.5 trades/month")
    print(f"3. 2025 Market Conditions: Lower trade frequency across all symbols vs 3Yr average")
    
    low_freq_total = sum(s['Expected Live'] for s in freq_analysis['low_frequency'])
    print(f"   Low-frequency symbols contribute only {low_freq_total:.2f} trades/month to total")
    
    # Save results
    results = {
        'frequency_table': table,
        'bottleneck_analysis': analysis,
        'atr_restrictiveness': restrictiveness,
        'frequency_classification': freq_analysis,
        'overly_restrictive_symbols': overly_restrictive
    }
    
    with open('backtest_results/frequency_analysis_complete.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Complete analysis saved to: backtest_results/frequency_analysis_complete.json")
    
    return results

if __name__ == "__main__":
    run_frequency_analysis()
