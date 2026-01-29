#!/usr/bin/env python3
"""
ICT Strategy Asian Session Filter Validation
Verify if Asian session volatility shift explains trade reduction.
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

def analyze_session_performance(symbol: str, start_date: datetime, end_date: datetime) -> dict:
    """Analyze strategy performance by trading session."""
    df = get_data(symbol, start_date, end_date)
    if len(df) < 100:
        return None
    
    # Add session information
    df['hour'] = df.index.hour
    df['date'] = df.index.date
    
    # Define sessions (UTC)
    def get_session(hour):
        if 21 <= hour or hour <= 6:  # 21:00-06:00 UTC (Asia/Tokyo focus)
            return 'asia'
        elif 8 <= hour <= 17:  # 08:00-17:00 UTC (Europe)
            return 'europe'
        elif 13 <= hour <= 22:  # 13:00-22:00 UTC (US)
            return 'us'
        else:
            return 'other'
    
    df['session'] = df['hour'].apply(get_session)
    
    # Run backtest and categorize trades by session
    all_trades, _ = run_backtest_symbol(df, symbol)
    
    session_stats = {
        'asia': {'trades': 0, 'wins': 0, 'losses': 0, 'total_r': 0, 'pf': 0},
        'europe': {'trades': 0, 'wins': 0, 'losses': 0, 'total_r': 0, 'pf': 0},
        'us': {'trades': 0, 'wins': 0, 'losses': 0, 'total_r': 0, 'pf': 0},
        'other': {'trades': 0, 'wins': 0, 'losses': 0, 'total_r': 0, 'pf': 0}
    }
    
    for trade in all_trades:
        trade_hour = trade.timestamp.hour
        session = get_session(trade_hour)
        
        session_stats[session]['trades'] += 1
        session_stats[session]['total_r'] += trade.actual_rr
        
        if trade.outcome == 'TP':
            session_stats[session]['wins'] += 1
        elif trade.outcome == 'SL':
            session_stats[session]['losses'] += 1
    
    # Calculate profit factors
    for session in session_stats:
        wins_r = sum(t.actual_rr for t in all_trades 
                     if t.outcome == 'TP' and get_session(t.timestamp.hour) == session)
        losses_r = abs(sum(t.actual_rr for t in all_trades 
                          if t.outcome == 'SL' and get_session(t.timestamp.hour) == session))
        
        session_stats[session]['pf'] = wins_r / losses_r if losses_r > 0 else float('inf')
        session_stats[session]['win_rate'] = (session_stats[session]['wins'] / 
                                            session_stats[session]['trades'] * 100) if session_stats[session]['trades'] > 0 else 0
    
    # Calculate session percentages
    total_trades = len(all_trades)
    for session in session_stats:
        session_stats[session]['trade_pct'] = (session_stats[session]['trades'] / total_trades * 100) if total_trades > 0 else 0
    
    return {
        'total_trades': total_trades,
        'session_stats': session_stats
    }

def run_session_filtered_backtest(symbol: str, df: pd.DataFrame, allowed_sessions: list) -> dict:
    """Run backtest with session filter applied."""
    # Add session information
    df['hour'] = df.index.hour
    
    def get_session(hour):
        if 21 <= hour or hour <= 6:  # Asia
            return 'asia'
        elif 8 <= hour <= 17:  # Europe
            return 'europe'
        elif 13 <= hour <= 22:  # US
            return 'us'
        else:
            return 'other'
    
    df['session'] = df['hour'].apply(get_session)
    
    # Filter by allowed sessions
    filtered_df = df[df['session'].isin(allowed_sessions)].copy()
    
    if len(filtered_df) < 100:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_r': 0,
            'original_periods': len(df),
            'filtered_periods': len(filtered_df),
            'filter_efficiency': len(filtered_df) / len(df)
        }
    
    # Run backtest on filtered data
    trades, stats = run_backtest_symbol(filtered_df, symbol)
    
    if trades:
        wins = sum(1 for t in trades if t.outcome == 'TP')
        losses = sum(1 for t in trades if t.outcome == 'SL')
        timeouts = sum(1 for t in trades if t.outcome == 'TIMEOUT')
        
        win_rate = wins / len(trades) * 100 if trades else 0
        total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
        total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        total_r = sum(t.actual_rr for t in trades)
        
        return {
            'total_trades': len(trades),
            'wins': wins,
            'losses': losses,
            'timeouts': timeouts,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_r': total_r,
            'original_periods': len(df),
            'filtered_periods': len(filtered_df),
            'filter_efficiency': len(filtered_df) / len(df)
        }
    else:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_r': 0,
            'original_periods': len(df),
            'filtered_periods': len(filtered_df),
            'filter_efficiency': len(filtered_df) / len(df)
        }

def run_asian_session_analysis():
    """Analyze Asian session impact on strategy performance."""
    print("=" * 80)
    print("ICT STRATEGY ASIAN SESSION FILTER VALIDATION")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Period definitions
    period_2023_24 = (datetime(2023, 1, 1), datetime(2024, 12, 31))
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    
    # Top symbols
    top_symbols = ['EURJPY', 'GBPJPY', 'USDJPY', 'USDCAD']
    
    results = {}
    
    for base_symbol in top_symbols:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        print(f"\n{'='*60}")
        print(f"[{symbol}] Analyzing session performance...")
        
        # Session analysis for both periods
        session_2023_24 = analyze_session_performance(symbol, *period_2023_24)
        session_2025 = analyze_session_performance(symbol, *period_2025)
        
        if not session_2023_24 or not session_2025:
            print(f"  Insufficient session data for {symbol}")
            continue
        
        # Print session breakdown
        print(f"\n  2023-24 Session Breakdown:")
        for session, stats in session_2023_24['session_stats'].items():
            if stats['trades'] > 0:
                print(f"    {session.capitalize():<8}: {stats['trades']:3d} trades ({stats['trade_pct']:5.1f}%), "
                      f"PF={stats['pf']:6.2f}, WR={stats['win_rate']:5.1f}%")
        
        print(f"\n  2025 Session Breakdown:")
        for session, stats in session_2025['session_stats'].items():
            if stats['trades'] > 0:
                print(f"    {session.capitalize():<8}: {stats['trades']:3d} trades ({stats['trade_pct']:5.1f}%), "
                      f"PF={stats['pf']:6.2f}, WR={stats['win_rate']:5.1f}%")
        
        # Asian session specific analysis
        asia_2023_24 = session_2023_24['session_stats']['asia']
        asia_2025 = session_2025['session_stats']['asia']
        
        print(f"\n  Asian Session Analysis:")
        print(f"    2023-24: {asia_2023_24['trades']} trades, PF={asia_2023_24['pf']:.2f}")
        print(f"    2025: {asia_2025['trades']} trades, PF={asia_2025['pf']:.2f}")
        
        if asia_2023_24['trades'] > 0:
            trade_change = (asia_2025['trades'] / asia_2023_24['trades'] - 1) * 100
            print(f"    Trade Change: {trade_change:+.1f}%")
        
        # Test session filters
        print(f"\n  Testing session filters...")
        
        df_2023_24 = get_data(symbol, *period_2023_24)
        df_2025 = get_data(symbol, *period_2025)
        
        if len(df_2023_24) < 1000 or len(df_2025) < 1000:
            print(f"  Insufficient backtest data")
            continue
        
        # Test different session combinations
        session_filters = [
            (['asia'], 'Asia Only'),
            (['europe'], 'Europe Only'),
            (['us'], 'US Only'),
            (['asia', 'europe'], 'Asia + Europe'),
            (['asia', 'us'], 'Asia + US'),
            (['europe', 'us'], 'Europe + US'),
            (['asia', 'europe', 'us'], 'All Sessions')
        ]
        
        filter_results = []
        
        for sessions, filter_name in session_filters:
            result_2023_24 = run_session_filtered_backtest(symbol, df_2023_24, sessions)
            result_2025 = run_session_filtered_backtest(symbol, df_2025, sessions)
            
            filter_results.append({
                'filter_name': filter_name,
                'sessions': sessions,
                'result_2023_24': result_2023_24,
                'result_2025': result_2025
            })
            
            print(f"    {filter_name:<15}: 2023-24 {result_2023_24['total_trades']:3d} trades (PF={result_2023_24['profit_factor']:5.2f}), "
                  f"2025 {result_2025['total_trades']:3d} trades (PF={result_2025['profit_factor']:5.2f})")
        
        # Find best session filter
        best_filter = None
        best_score = -1
        
        for fr in filter_results:
            r2025 = fr['result_2025']
            r2023_24 = fr['result_2023_24']
            
            if r2025['profit_factor'] > 2.0 and r2025['total_trades'] > 3:
                # Score based on 2025 performance and trade preservation
                pf_score = min(r2025['profit_factor'] / 4.0, 1.0)  # Normalize to 4.0 PF
                trade_score = min(r2025['total_trades'] / 15.0, 1.0)  # Normalize to 15 trades
                
                total_score = (pf_score * 0.7 + trade_score * 0.3)
                
                if total_score > best_score:
                    best_score = total_score
                    best_filter = fr
        
        # Store results
        results[symbol] = {
            'session_2023_24': session_2023_24,
            'session_2025': session_2025,
            'filter_tests': filter_results,
            'best_filter': best_filter,
            'best_score': best_score
        }
        
        if best_filter:
            print(f"\n  Best Session Filter: {best_filter['filter_name']}")
            print(f"  Best Score: {best_score:.3f}")
    
    mt5.shutdown()
    
    # Summary
    print("\n" + "=" * 80)
    print("ASIAN SESSION FILTER ANALYSIS SUMMARY")
    print("=" * 80)
    
    print(f"{'Symbol':<10} {'Asia 2023-24':<12} {'Asia 2025':<12} {'Change%':<10} {'Best Filter':<15}")
    print("-" * 70)
    
    for symbol, result in results.items():
        asia_2023_24 = result['session_2023_24']['session_stats']['asia']
        asia_2025 = result['session_2025']['session_stats']['asia']
        
        trades_2023_24 = asia_2023_24['trades']
        trades_2025 = asia_2025['trades']
        
        change_pct = ((trades_2025 / trades_2023_24) - 1) * 100 if trades_2023_24 > 0 else 0
        best_filter = result['best_filter']['filter_name'] if result['best_filter'] else 'None'
        
        print(f"{symbol:<10} {trades_2023_24:<12d} {trades_2025:<12d} {change_pct:<+10.1f} {best_filter:<15}")
    
    # Overall recommendations
    print(f"\n{'SESSION FILTER RECOMMENDATIONS':<25}")
    print("-" * 40)
    
    asia_performers = []
    for symbol, result in results.items():
        asia_2025 = result['session_2025']['session_stats']['asia']
        if asia_2025['pf'] > 2.0 and asia_2025['trades'] > 3:
            asia_performers.append(symbol)
    
    if asia_performers:
        print(f"✅ Asian session still strong: {', '.join(asia_performers)}")
        print("   → Consider Asia-only or Asia-preferring filters")
    else:
        print("⚠️  Asian session degraded significantly")
        print("   → Consider multi-session filters or session diversification")
    
    # Save results
    with open('backtest_results/asian_session_analysis.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Analysis saved to: backtest_results/asian_session_analysis.json")
    
    print("\n" + "=" * 80)
    print("ASIAN SESSION FILTER ANALYSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_asian_session_analysis()
