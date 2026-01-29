#!/usr/bin/env python3
"""
ICT Strategy 2025 Out-of-Sample Validation
Run backtest on 2025 data only to validate forward performance.
"""

import os
import sys
import json
from datetime import datetime, time, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 not installed")
    sys.exit(1)

from config import gft_account_3

# Use same configuration as multi-symbol backtest
from scripts.backtest_ict_multi_symbol import (
    SYMBOL_VARIANTS, TIMEFRAME, ASIAN_START, ASIAN_END, LONDON_START, LONDON_END,
    NY_START, NY_END, MIN_RR_RATIO, SWING_LOOKBACK, DISPLACEMENT_MIN_PIPS,
    SKIP_MONDAY_ASIAN, SKIP_FRIDAY_NY, get_symbol_config, price_to_pips, pips_to_price,
    find_swing_points, get_asian_range, find_liquidity_levels, detect_sweep,
    check_displacement, detect_mss, find_fvg, find_order_block, simulate_limit_order,
    Trade, connect_mt5, find_symbol, get_data, run_backtest_symbol
)

# 2025 only test period
DATA_START = datetime(2025, 1, 1)
DATA_END = datetime(2025, 12, 31)

def run_2025_backtest():
    """Run ICT backtest on 2025 data only."""
    print("=" * 80)
    print("ICT STRATEGY 2025 OUT-OF-SAMPLE VALIDATION")
    print("=" * 80)

    if not connect_mt5():
        return

    all_trades = []
    results_by_symbol = {}

    # Test top performers from 3-year backtest
    top_symbols = ['EURJPY', 'GBPJPY', 'USDCAD', 'XAUUSD', 'USDJPY', 
                   'US30', 'GBPUSD', 'BTCUSD', 'SPX500', 'NZDUSD']

    for base_symbol in top_symbols:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue

        mt5.symbol_select(symbol, True)
        print(f"\n{'='*60}")
        print(f"[{symbol}] Loading 2025 data...")

        df = get_data(symbol, DATA_START, DATA_END)
        if len(df) < 100:
            print(f"  Insufficient 2025 data: {len(df)} bars")
            continue

        print(f"  2025 Data: {len(df)} M15 bars")

        symbol_trades, symbol_stats = run_backtest_symbol(df, symbol)
        all_trades.extend(symbol_trades)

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

            results_by_symbol[symbol] = {
                'total_trades': len(symbol_trades),
                'wins': wins,
                'losses': losses,
                'timeouts': timeouts,
                'win_rate': round(win_rate, 1),
                'profit_factor': round(profit_factor, 2),
                'avg_rr': round(avg_rr, 2),
                'total_r': round(total_r, 2),
            }

            print(f"  [2025] {symbol}: {len(symbol_trades)} trades, {win_rate:.1f}% WR, PF={profit_factor:.2f}, {total_r:+.2f}R")
        else:
            print(f"  [2025] No trades for {symbol}")

    mt5.shutdown()

    # Overall 2025 results
    print("\n" + "=" * 80)
    print("2025 OUT-OF-SAMPLE RESULTS")
    print("=" * 80)

    if all_trades:
        total_trades = len(all_trades)
        total_wins = sum(1 for t in all_trades if t.outcome == 'TP')
        total_losses = sum(1 for t in all_trades if t.outcome == 'SL')
        total_timeouts = sum(1 for t in all_trades if t.outcome == 'TIMEOUT')

        overall_win_rate = total_wins / total_trades * 100
        win_pips = sum(t.pnl_pips for t in all_trades if t.outcome == 'TP')
        loss_pips = abs(sum(t.pnl_pips for t in all_trades if t.outcome == 'SL'))
        overall_pf = win_pips / loss_pips if loss_pips > 0 else float('inf')
        overall_avg_rr = np.mean([t.actual_rr for t in all_trades])
        overall_total_r = sum(t.actual_rr for t in all_trades)

        print(f"\n{'METRIC':<20} {'2025 VALUE':<15} {'3-YEAR VALUE':<15} {'CHANGE'}")
        print("-" * 65)
        print(f"{'Total Trades':<20} {total_trades:<15} {'546':<15} {((total_trades-546)/546*100):+.1f}%")
        print(f"{'Win Rate':<20} {overall_win_rate:<14.1f}% {'48.7%':<15} {(overall_win_rate-48.7):+.1f}%")
        print(f"{'Profit Factor':<20} {overall_pf:<15.2f} {'3.66':<15} {(overall_pf-3.66):+.2f}")
        print(f"{'Avg R:R':<20} {overall_avg_rr:<15.2f} {'1.959':<15} {(overall_avg_rr-1.959):+.3f}")
        print(f"{'Total R':<20} {overall_total_r:<+15.2f} {'+1069.43':<15} {(overall_total_r-1069.43):+.2f}")

        # Performance degradation check
        pf_degradation = (3.66 - overall_pf) / 3.66 * 100
        wr_degradation = (48.7 - overall_win_rate)

        print(f"\n{'DEGRADATION ANALYSIS':<20}")
        print("-" * 40)
        print(f"{'PF Degradation':<20} {pf_degradation:.1f}%")
        print(f"{'WR Degradation':<20} {wr_degradation:.1f}%")
        
        # Pass/Fail criteria
        pf_pass = overall_pf > 2.0
        wr_pass = overall_win_rate > 45.0
        return_degradation = (1069.43 - overall_total_r) / 1069.43 * 100
        return_pass = return_degradation < 50.0

        print(f"\n{'VALIDATION RESULTS':<20}")
        print("-" * 40)
        print(f"{'PF > 2.0':<20} {'✅ PASS' if pf_pass else '❌ FAIL'} ({overall_pf:.2f})")
        print(f"{'WR > 45%':<20} {'✅ PASS' if wr_pass else '❌ FAIL'} ({overall_win_rate:.1f}%)")
        print(f"{'Return < 50% drop':<20} {'✅ PASS' if return_pass else '❌ FAIL'} ({return_degradation:.1f}% drop)")

        overall_pass = pf_pass and wr_pass and return_pass
        print(f"\n{'OVERALL 2025 TEST':<20} {'✅ PASS' if overall_pass else '❌ FAIL'}")

        # Save 2025 results
        results_2025 = {
            'period': '2025',
            'total_trades': total_trades,
            'win_rate': overall_win_rate,
            'profit_factor': overall_pf,
            'avg_rr': overall_avg_rr,
            'total_r': overall_total_r,
            'by_symbol': results_by_symbol,
            'validation': {
                'pf_pass': pf_pass,
                'wr_pass': wr_pass,
                'return_pass': return_pass,
                'overall_pass': overall_pass
            }
        }

        with open('backtest_results/ict_2025_validation.json', 'w') as f:
            json.dump(results_2025, f, indent=2, default=str)

        print(f"\n[OUTPUT] 2025 validation saved to: backtest_results/ict_2025_validation.json")

    else:
        print("No trades generated in 2025")

    print("\n" + "=" * 80)
    print("2025 VALIDATION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_2025_backtest()
