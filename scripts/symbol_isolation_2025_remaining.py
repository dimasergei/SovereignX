#!/usr/bin/env python3
"""
ICT Strategy 2025 Isolation Test for Remaining 15 Symbols
Run individual 2025 backtests for symbols missing 2025 data.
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

# Symbols that need 2025 testing (excluding USOIL which had 0 trades)
SYMBOLS_TO_TEST = [
    'US30', 'GBPUSD', 'BTCUSD', 'SPX500', 'AUDUSD', 'NAS100', 
    'NZDUSD', 'EURGBP', 'CADJPY', 'ETHUSD', 'EURUSD', 'AUDJPY', 'XAGUSD'
]

def run_symbol_2025_isolation(symbol: str) -> dict:
    """Run 2025 isolation test for a single symbol."""
    # Period definition
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    
    # Get 2025 data
    df = get_data(symbol, *period_2025)
    if len(df) < 1000:
        return {
            'symbol': symbol,
            'error': 'Insufficient data',
            'trades_2025': 0,
            'pf_2025': 0,
            'win_rate_2025': 0
        }
    
    # Run backtest
    trades, stats = run_backtest_symbol(df, symbol)
    
    if trades:
        wins = sum(1 for t in trades if t.outcome == 'TP')
        losses = sum(1 for t in trades if t.outcome == 'SL')
        timeouts = sum(1 for t in trades if t.outcome == 'TIMEOUT')
        
        win_rate = wins / len(trades) * 100 if trades else 0
        total_wins = sum(t.pnl_pips for t in trades if t.outcome == 'TP')
        total_losses = abs(sum(t.pnl_pips for t in trades if t.outcome == 'SL'))
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        total_r = sum(t.actual_rr for t in trades)
        sharpe = total_r / (np.std([t.actual_rr for t in trades]) * np.sqrt(len(trades))) if len(trades) > 1 else 0
        
        return {
            'symbol': symbol,
            'trades_2025': len(trades),
            'wins_2025': wins,
            'losses_2025': losses,
            'timeouts_2025': timeouts,
            'win_rate_2025': win_rate,
            'profit_factor_2025': profit_factor,
            'total_r_2025': total_r,
            'sharpe_2025': sharpe,
            'detailed_trades': [
                {
                    'timestamp': t.timestamp.isoformat(),
                    'direction': t.direction,
                    'entry_price': t.entry_price,
                    'outcome': t.outcome,
                    'actual_rr': t.actual_rr,
                    'pnl_pips': t.pnl_pips
                } for t in trades
            ]
        }
    else:
        return {
            'symbol': symbol,
            'trades_2025': 0,
            'wins_2025': 0,
            'losses_2025': 0,
            'timeouts_2025': 0,
            'win_rate_2025': 0,
            'profit_factor_2025': 0,
            'total_r_2025': 0,
            'sharpe_2025': 0,
            'detailed_trades': []
        }

def run_2025_isolation_batch():
    """Run 2025 isolation tests for all remaining symbols."""
    print("=" * 80)
    print("ICT STRATEGY 2025 ISOLATION TEST - REMAINING SYMBOLS")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    results = []
    
    print(f"\nTesting {len(SYMBOLS_TO_TEST)} symbols for 2025 performance...")
    
    for base_symbol in SYMBOLS_TO_TEST:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        print(f"\n[{symbol}] Running 2025 isolation test...")
        
        result = run_symbol_2025_isolation(symbol)
        results.append(result)
        
        if 'error' in result:
            print(f"  ERROR: {result['error']}")
        else:
            print(f"  Results: {result['trades_2025']} trades, PF={result['profit_factor_2025']:.2f}, WR={result['win_rate_2025']:.1f}%")
    
    mt5.shutdown()
    
    # Summary
    print("\n" + "=" * 80)
    print("2025 ISOLATION TEST SUMMARY")
    print("=" * 80)
    
    print(f"\n{'Symbol':<10} {'2025 Trades':<12} {'2025 PF':<10} {'2025 WR':<10} {'Status'}")
    print("-" * 65)
    
    successful_tests = []
    failed_tests = []
    
    for result in results:
        symbol = result['symbol']
        trades = result['trades_2025']
        pf = result['profit_factor_2025']
        wr = result['win_rate_2025']
        
        if trades > 0:
            if pf >= 2.5:
                status = "✅ STRONG"
            elif pf >= 2.0:
                status = "⚠️ ACCEPTABLE"
            elif pf >= 1.5:
                status = "⚠️ MARGINAL"
            else:
                status = "❌ POOR"
            
            successful_tests.append(result)
        else:
            status = "❌ NO TRADES"
            failed_tests.append(result)
        
        print(f"{symbol:<10} {trades:<12} {pf:<10.2f} {wr:<10.1f} {status}")
    
    # Analysis
    print(f"\n{'ANALYSIS SUMMARY':<20}")
    print("-" * 40)
    print(f"Total symbols tested: {len(results)}")
    print(f"Symbols with trades: {len(successful_tests)}")
    print(f"Symbols with no trades: {len(failed_tests)}")
    print(f"Symbols with PF ≥ 2.5: {len([r for r in successful_tests if r['profit_factor_2025'] >= 2.5])}")
    print(f"Symbols with PF 2.0-2.5: {len([r for r in successful_tests if 2.0 <= r['profit_factor_2025'] < 2.5])}")
    print(f"Symbols with PF < 2.0: {len([r for r in successful_tests if r['profit_factor_2025'] < 2.0])}")
    
    # Save results
    final_results = {
        'test_date': datetime.now().isoformat(),
        'period': '2025-01-01 to 2025-12-31',
        'symbols_tested': len(results),
        'successful_tests': len(successful_tests),
        'failed_tests': len(failed_tests),
        'results': results
    }
    
    with open('backtest_results/symbol_isolation_2025_remaining.json', 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    print(f"\n[OUTPUT] Results saved to: backtest_results/symbol_isolation_2025_remaining.json")
    
    print("\n" + "=" * 80)
    print("2025 ISOLATION TEST COMPLETE")
    print("=" * 80)
    
    return final_results

if __name__ == "__main__":
    run_2025_isolation_batch()
