#!/usr/bin/env python3
"""
ICT Strategy Top 5 Symbol Isolation Test
Test each top performer individually on 2025 data to identify robust edges.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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

# 2025 test period
DATA_START = datetime(2025, 1, 1)
DATA_END = datetime(2025, 12, 31)

# Top 5 symbols from 3-year backtest
TOP_SYMBOLS = [
    {'symbol': 'EURJPY', 'pf_3yr': 9.12, 'trades_3yr': 32},
    {'symbol': 'GBPJPY', 'pf_3yr': 7.56, 'trades_3yr': 31},
    {'symbol': 'XAUUSD', 'pf_3yr': 5.25, 'trades_3yr': 62},
    {'symbol': 'USDCAD', 'pf_3yr': 5.41, 'trades_3yr': 32},
    {'symbol': 'USDJPY', 'pf_3yr': 4.52, 'trades_3yr': 25}
]

def run_symbol_isolation_test():
    """Test each symbol individually on 2025 data."""
    print("=" * 80)
    print("ICT STRATEGY TOP 5 SYMBOL ISOLATION TEST")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    results = []
    
    for symbol_info in TOP_SYMBOLS:
        base_symbol = symbol_info['symbol']
        pf_3yr = symbol_info['pf_3yr']
        trades_3yr = symbol_info['trades_3yr']
        
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        print(f"\n{'='*60}")
        print(f"[{symbol}] Testing 2025 performance...")
        print(f"  3-Year Reference: PF={pf_3yr}, {trades_3yr} trades")
        
        # Get 2025 data
        df = get_data(symbol, DATA_START, DATA_END)
        if len(df) < 100:
            print(f"  Insufficient 2025 data: {len(df)} bars")
            continue
        
        print(f"  2025 Data: {len(df)} M15 bars")
        
        # Run backtest on this symbol only
        symbol_trades, symbol_stats = run_backtest_symbol(df, symbol)
        
        if symbol_trades:
            wins = sum(1 for t in symbol_trades if t.outcome == 'TP')
            losses = sum(1 for t in symbol_trades if t.outcome == 'SL')
            timeouts = sum(1 for t in symbol_trades if t.outcome == 'TIMEOUT')
            
            win_rate = wins / len(symbol_trades) * 100 if symbol_trades else 0
            total_wins = sum(t.pnl_pips for t in symbol_trades if t.outcome == 'TP')
            total_losses = abs(sum(t.pnl_pips for t in symbol_trades if t.outcome == 'SL'))
            profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
            
            avg_rr = np.mean([t.actual_rr for t in symbol_trades])
            total_r = sum(t.actual_rr for t in symbol_trades)
            sharpe = total_r / (np.std([t.actual_rr for t in symbol_trades]) * np.sqrt(len(symbol_trades))) if len(symbol_trades) > 1 else 0
            
            # Calculate degradation
            pf_degradation = (pf_3yr - profit_factor) / pf_3yr * 100
            trade_degradation = (trades_3yr - len(symbol_trades)) / trades_3yr * 100
            
            # Recommendation logic
            if profit_factor >= 2.5:
                recommendation = "YES - Strong performer"
            elif profit_factor >= 2.0:
                recommendation = "MONITOR - Acceptable"
            elif profit_factor >= 1.5:
                recommendation = "CAUTION - Marginal"
            else:
                recommendation = "NO - Poor performance"
            
            result = {
                'symbol': symbol,
                'pf_3yr': pf_3yr,
                'trades_3yr': trades_3yr,
                'pf_2025': profit_factor,
                'trades_2025': len(symbol_trades),
                'win_rate_2025': win_rate,
                'total_r_2025': total_r,
                'sharpe_2025': sharpe,
                'pf_degradation_pct': pf_degradation,
                'trade_degradation_pct': trade_degradation,
                'recommendation': recommendation,
                'detailed_trades': [
                    {
                        'timestamp': str(t.timestamp),
                        'direction': t.direction,
                        'entry_price': t.entry_price,
                        'outcome': t.outcome,
                        'actual_rr': t.actual_rr,
                        'pnl_pips': t.pnl_pips
                    } for t in symbol_trades[:10]  # First 10 trades for analysis
                ]
            }
            
            results.append(result)
            
            print(f"  [2025] {symbol}: {len(symbol_trades)} trades, {win_rate:.1f}% WR, PF={profit_factor:.2f}")
            print(f"  PF Degradation: {pf_degradation:.1f}% | Trade Degradation: {trade_degradation:.1f}%")
            print(f"  Recommendation: {recommendation}")
        else:
            print(f"  [2025] No trades for {symbol}")
            result = {
                'symbol': symbol,
                'pf_3yr': pf_3yr,
                'trades_3yr': trades_3yr,
                'pf_2025': 0,
                'trades_2025': 0,
                'win_rate_2025': 0,
                'total_r_2025': 0,
                'sharpe_2025': 0,
                'pf_degradation_pct': 100,
                'trade_degradation_pct': 100,
                'recommendation': "NO - No trades generated",
                'detailed_trades': []
            }
            results.append(result)
    
    mt5.shutdown()
    
    # Summary table
    print("\n" + "=" * 80)
    print("SYMBOL ISOLATION TEST RESULTS")
    print("=" * 80)
    
    print(f"{'Symbol':<10} {'3Yr PF':<8} {'2025 PF':<8} {'Trades':<8} {'Drop%':<7} {'Recommend'}")
    print("-" * 70)
    
    for result in results:
        print(f"{result['symbol']:<10} {result['pf_3yr']:<8.2f} {result['pf_2025']:<8.2f} "
              f"{result['trades_2025']:<8} {result['pf_degradation_pct']:<7.1f} {result['recommendation']}")
    
    # Analysis summary
    strong_performers = [r for r in results if r['pf_2025'] >= 2.5]
    acceptable_performers = [r for r in results if 2.0 <= r['pf_2025'] < 2.5]
    marginal_performers = [r for r in results if 1.5 <= r['pf_2025'] < 2.0]
    poor_performers = [r for r in results if r['pf_2025'] < 1.5]
    
    print(f"\n{'PERFORMANCE BREAKDOWN':<25}")
    print("-" * 40)
    print(f"{'Strong (PF ≥ 2.5)':<25} {len(strong_performers)} symbols")
    print(f"{'Acceptable (2.0 ≤ PF < 2.5)':<25} {len(acceptable_performers)} symbols")
    print(f"{'Marginal (1.5 ≤ PF < 2.0)':<25} {len(marginal_performers)} symbols")
    print(f"{'Poor (PF < 1.5)':<25} {len(poor_performers)} symbols")
    
    # Recommendations
    print(f"\n{'RECOMMENDATIONS':<25}")
    print("-" * 40)
    
    if strong_performers:
        print(f"✅ KEEP for live trading:")
        for r in strong_performers:
            print(f"   - {r['symbol']} (PF: {r['pf_2025']:.2f})")
    
    if acceptable_performers:
        print(f"⚠️  MONITOR closely:")
        for r in acceptable_performers:
            print(f"   - {r['symbol']} (PF: {r['pf_2025']:.2f})")
    
    if marginal_performers:
        print(f"🔄 CONSIDER re-optimizing:")
        for r in marginal_performers:
            print(f"   - {r['symbol']} (PF: {r['pf_2025']:.2f})")
    
    if poor_performers:
        print(f"❌ DROP from portfolio:")
        for r in poor_performers:
            print(f"   - {r['symbol']} (PF: {r['pf_2025']:.2f})")
    
    # Save results
    with open('backtest_results/symbol_isolation_test.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/symbol_isolation_test.json")
    
    print("\n" + "=" * 80)
    print("SYMBOL ISOLATION TEST COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_symbol_isolation_test()
