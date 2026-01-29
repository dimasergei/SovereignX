#!/usr/bin/env python3
"""
Trade Frequency Projection and Correlation Analysis
Calculate expected monthly trades and check symbol diversification.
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
    SYMBOL_VARIANTS, TIMEFRAME, find_symbol, get_data, connect_mt5
)

# Final symbol set after optimization
TIER_1_SYMBOLS = ['EURJPY', 'GBPJPY', 'USDJPY', 'USDCAD']
TIER_2_SYMBOLS = ['US30', 'BTCUSD', 'SPX500', 'AUDUSD', 'NZDUSD', 'EURGBP', 'CADJPY']
TIER_3_CONSIDER = ['EURUSD', 'XAGUSD', 'XAUUSD']

ALL_SYMBOLS = TIER_1_SYMBOLS + TIER_2_SYMBOLS

def calculate_correlation_matrix(symbols: list, start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """Calculate 30-day rolling correlation matrix for symbols."""
    print("Calculating correlation matrix...")
    
    # Get daily returns for all symbols
    returns_data = {}
    
    for base_symbol in symbols:
        symbol = find_symbol(base_symbol)
        if not symbol:
            continue
        
        mt5.symbol_select(symbol, True)
        
        # Get daily data
        df = get_data(symbol, start_date, end_date)
        if len(df) < 30:
            continue
        
        # Calculate daily returns
        df['daily_return'] = df['close'].pct_change()
        returns_data[base_symbol] = df['daily_return'].dropna()
    
    # Create correlation matrix
    if len(returns_data) < 2:
        return pd.DataFrame()
    
    # Align all returns on same dates
    aligned_returns = pd.DataFrame(returns_data)
    correlation_matrix = aligned_returns.corr()
    
    return correlation_matrix

def analyze_correlations(correlation_matrix: pd.DataFrame) -> dict:
    """Analyze correlation relationships."""
    if correlation_matrix.empty:
        return {}
    
    analysis = {}
    
    for symbol in correlation_matrix.columns:
        if symbol in TIER_2_SYMBOLS:
            # Calculate average correlation with Tier 1 symbols
            tier1_correlations = []
            for tier1_symbol in TIER_1_SYMBOLS:
                if tier1_symbol in correlation_matrix.columns:
                    corr = correlation_matrix.loc[symbol, tier1_symbol]
                    if not pd.isna(corr):
                        tier1_correlations.append(corr)
            
            if tier1_correlations:
                avg_corr = np.mean(tier1_correlations)
                max_corr = np.max(tier1_correlations)
                
                analysis[symbol] = {
                    'avg_correlation_tier1': avg_corr,
                    'max_correlation_tier1': max_corr,
                    'correlations_with_tier1': dict(zip(TIER_1_SYMBOLS, tier1_correlations))
                }
    
    return analysis

def calculate_trade_frequency_projection() -> dict:
    """Calculate expected monthly trade frequency."""
    # Load 2025 data for all symbols
    trade_data = {}
    
    # Tier 1 data (from previous analysis)
    trade_data.update({
        'EURJPY': {'trades_2025': 8, 'monthly': 0.67},
        'GBPJPY': {'trades_2025': 8, 'monthly': 0.67},
        'USDJPY': {'trades_2025': 5, 'monthly': 0.42},
        'USDCAD': {'trades_2025': 9, 'monthly': 0.75}
    })
    
    # Tier 2 optimized data
    trade_data.update({
        'US30': {'trades_2025': 3, 'monthly': 0.25},
        'BTCUSD': {'trades_2025': 26, 'monthly': 2.17},
        'SPX500': {'trades_2025': 12, 'monthly': 1.00},
        'AUDUSD': {'trades_2025': 2, 'monthly': 0.17},
        'NZDUSD': {'trades_2025': 1, 'monthly': 0.08},
        'EURGBP': {'trades_2025': 8, 'monthly': 0.67},
        'CADJPY': {'trades_2025': 4, 'monthly': 0.33}
    })
    
    # Tier 3 consideration data
    trade_data.update({
        'EURUSD': {'trades_2025': 10, 'monthly': 0.83},
        'XAGUSD': {'trades_2025': 3, 'monthly': 0.25},
        'XAUUSD': {'trades_2025': 38, 'monthly': 3.17}
    })
    
    return trade_data

def run_frequency_and_correlation_analysis():
    """Run complete analysis."""
    print("=" * 80)
    print("TRADE FREQUENCY PROJECTION & CORRELATION ANALYSIS")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Calculate trade frequency projection
    print("\n" + "=" * 50)
    print("TRADE FREQUENCY PROJECTION")
    print("=" * 50)
    
    trade_data = calculate_trade_frequency_projection()
    
    # Tier 1 baseline
    tier1_monthly = sum(trade_data[sym]['monthly'] for sym in TIER_1_SYMBOLS)
    
    # Tier 2 addition
    tier2_monthly = sum(trade_data[sym]['monthly'] for sym in TIER_2_SYMBOLS)
    
    # Tier 3 consideration
    tier3_monthly = sum(trade_data[sym]['monthly'] for sym in TIER_3_CONSIDER)
    
    print(f"\n{'TIER 1 (Primary)':<25}")
    print("-" * 40)
    for symbol in TIER_1_SYMBOLS:
        print(f"  {symbol:<10}: {trade_data[symbol]['monthly']:5.2f} trades/month")
    print(f"  {'Subtotal':<10}: {tier1_monthly:5.2f} trades/month")
    
    print(f"\n{'TIER 2 (Expansion)':<25}")
    print("-" * 40)
    for symbol in TIER_2_SYMBOLS:
        print(f"  {symbol:<10}: {trade_data[symbol]['monthly']:5.2f} trades/month")
    print(f"  {'Subtotal':<10}: {tier2_monthly:5.2f} trades/month")
    
    print(f"\n{'TIER 3 (Consideration)':<25}")
    print("-" * 40)
    for symbol in TIER_3_CONSIDER:
        print(f"  {symbol:<10}: {trade_data[symbol]['monthly']:5.2f} trades/month")
    print(f"  {'Subtotal':<10}: {tier3_monthly:5.2f} trades/month")
    
    # Projections
    current_total = tier1_monthly + tier2_monthly
    with_tier3 = current_total + tier3_monthly
    conservative_current = current_total * 0.85
    conservative_with_tier3 = with_tier3 * 0.85
    
    print(f"\n{'PROJECTIONS':<25}")
    print("-" * 40)
    print(f"  Current (T1+T2):     {current_total:5.2f} trades/month")
    print(f"  With Tier 3:         {with_tier3:5.2f} trades/month")
    print(f"  Conservative (85%):  {conservative_current:5.2f} trades/month")
    print(f"  Conservative + T3:   {conservative_with_tier3:5.2f} trades/month")
    
    # Target analysis
    target_min = 15
    target_max = 20
    
    print(f"\n{'TARGET ANALYSIS':<25}")
    print("-" * 40)
    print(f"  Target: {target_min}-{target_max} trades/month")
    print(f"  Current projection: {conservative_current:.1f} trades/month")
    print(f"  Gap to minimum: {target_min - conservative_current:.1f} trades/month")
    
    if conservative_current >= target_min:
        status = "✅ ON TARGET"
    elif conservative_with_tier3 >= target_min:
        status = "⚠️ NEEDS TIER 3"
    else:
        status = "❌ BELOW TARGET"
    
    print(f"  Status: {status}")
    
    # Correlation analysis
    print("\n" + "=" * 50)
    print("CORRELATION ANALYSIS")
    print("=" * 50)
    
    # Calculate correlations for recent period
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90)  # 3 months
    
    correlation_matrix = calculate_correlation_matrix(ALL_SYMBOLS, start_date, end_date)
    correlation_analysis = analyze_correlations(correlation_matrix)
    
    if correlation_analysis:
        print(f"\n{'Symbol':<10} {'Avg Corr':<12} {'Max Corr':<12} {'Recommendation':<15}")
        print("-" * 55)
        
        approved_symbols = []
        review_symbols = []
        
        for symbol, analysis in correlation_analysis.items():
            avg_corr = analysis['avg_correlation_tier1']
            max_corr = analysis['max_correlation_tier1']
            
            if avg_corr > 0.80:
                rec = "DROP"
                review_symbols.append(symbol)
            elif avg_corr > 0.70:
                rec = "REVIEW"
                review_symbols.append(symbol)
            else:
                rec = "KEEP"
                approved_symbols.append(symbol)
            
            print(f"{symbol:<10} {avg_corr:<12.3f} {max_corr:<12.3f} {rec:<15}")
        
        print(f"\n{'SUMMARY':<20}")
        print("-" * 30)
        print(f"  Approved symbols: {len(approved_symbols)}")
        print(f"  Symbols for review: {len(review_symbols)}")
        print(f"  Approved: {', '.join(approved_symbols)}")
        
        if review_symbols:
            print(f"  Review needed: {', '.join(review_symbols)}")
    
    mt5.shutdown()
    
    # Final recommendations
    print("\n" + "=" * 50)
    print("FINAL RECOMMENDATIONS")
    print("=" * 50)
    
    if conservative_current >= target_min:
        print("✅ PROCEED WITH CURRENT SYMBOL SET")
        print("   Trade frequency target achieved")
    elif conservative_with_tier3 >= target_min:
        print("⚠️ ADD SELECTED TIER 3 SYMBOLS")
        print("   Recommend: EURUSD + XAUUSD (highest contributors)")
        print("   Expected: +4.0 trades/month")
    else:
        print("❌ TRADE FREQUENCY INSUFFICIENT")
        print("   Consider: Looser filters or additional symbols")
    
    print(f"\nExpected final symbol count: {len(TIER_1_SYMBOLS) + len(TIER_2_SYMBOLS)} symbols")
    print(f"Expected monthly trades: {conservative_current:.1f} (conservative)")
    
    return {
        'trade_projection': {
            'tier1_monthly': tier1_monthly,
            'tier2_monthly': tier2_monthly,
            'tier3_monthly': tier3_monthly,
            'current_total': current_total,
            'with_tier3': with_tier3,
            'conservative_current': conservative_current,
            'conservative_with_tier3': conservative_with_tier3
        },
        'correlation_analysis': correlation_analysis,
        'recommendations': {
            'status': status,
            'approved_symbols': approved_symbols if correlation_analysis else [],
            'review_symbols': review_symbols if correlation_analysis else []
        }
    }

if __name__ == "__main__":
    results = run_frequency_and_correlation_analysis()
    
    # Save results
    with open('backtest_results/frequency_correlation_analysis.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/frequency_correlation_analysis.json")
