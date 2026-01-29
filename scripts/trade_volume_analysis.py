#!/usr/bin/env python3
"""
ICT Strategy Trade Volume Decline Analysis
Investigate why 2025 had 73.8% fewer trades compared to 2023-24.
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
    get_asian_range, find_swing_points, find_liquidity_levels, detect_sweep,
    check_displacement, detect_mss, find_fvg, find_order_block
)

def analyze_market_conditions(symbol: str, start_date: datetime, end_date: datetime) -> dict:
    """Analyze market conditions for a specific period."""
    df = get_data(symbol, start_date, end_date)
    if len(df) < 100:
        return None
    
    # Calculate daily volatility (ATR-based)
    df['high_low'] = df['high'] - df['low']
    df['high_close'] = abs(df['high'] - df['close'].shift(1))
    df['low_close'] = abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['high_low', 'high_close', 'low_close']].max(axis=1)
    df['atr'] = df['tr'].rolling(window=14).mean()
    
    # Daily stats
    daily_data = df.resample('D').agg({
        'high': 'max', 'low': 'min', 'open': 'first', 'close': 'last',
        'atr': 'mean'
    }).dropna()
    
    # Add volume if available
    if 'volume' in df.columns:
        daily_volume = df.resample('D')['volume'].sum()
        daily_data['volume'] = daily_volume
    else:
        daily_data['volume'] = 0  # Default if no volume data
    
    # Trend analysis
    daily_data['daily_range'] = daily_data['high'] - daily_data['low']
    daily_data['price_change'] = abs(daily_data['close'] - daily_data['open'])
    daily_data['trend_strength'] = daily_data['price_change'] / daily_data['daily_range']
    
    # Liquidity analysis
    avg_spread = 0  # Would need real-time data, using proxy
    volume_trend = daily_data['volume'].rolling(20).mean().iloc[-1] / daily_data['volume'].rolling(20).mean().iloc[0] if len(daily_data) > 20 else 1
    
    results = {
        'avg_daily_volatility': daily_data['atr'].mean(),
        'avg_daily_range': daily_data['daily_range'].mean(),
        'trend_frequency': (daily_data['trend_strength'] > 0.6).mean() * 100,  # Strong trend days
        'avg_volume': daily_data['volume'].mean(),
        'volume_trend': volume_trend,
        'volatility_trend': daily_data['atr'].rolling(20).mean().iloc[-1] / daily_data['atr'].rolling(20).mean().iloc[0] if len(daily_data) > 20 else 1,
        'total_days': len(daily_data)
    }
    
    return results

def count_potential_setups(symbol: str, start_date: datetime, end_date: datetime) -> dict:
    """Count how many ICT setups would have been generated (regardless of execution)."""
    df = get_data(symbol, start_date, end_date)
    if len(df) < 100:
        return None
    
    setups = {
        'asian_ranges': 0,
        'liquidity_sweeps': 0,
        'fvg_formations': 0,
        'order_blocks': 0,
        'mss_signals': 0,
        'total_potential_trades': 0
    }
    
    dates = sorted(set(df.index.date))
    
    for current_date in dates:
        weekday = pd.Timestamp(current_date).dayofweek
        if weekday >= 5:
            continue
        
        # Asian range
        asian_range = get_asian_range(df, current_date, symbol)
        if asian_range:
            setups['asian_ranges'] += 1
            
            # Check for liquidity sweeps
            swing_points = find_swing_points(df)
            liquidity_levels = find_liquidity_levels(df, asian_range, symbol)
            
            for level in liquidity_levels:
                # Check if sweep occurred
                for session in ['london', 'ny']:
                    sweep_result = detect_sweep(df, current_date, symbol, session, level)
                    if sweep_result:
                        setups['liquidity_sweeps'] += 1
                        
                        # Check for displacement
                        if check_displacement(df, current_date, symbol, session, level):
                            setups['mss_signals'] += 1
                            
                            # Check for FVG/OB
                            fvg = find_fvg(df, current_date, symbol, session, level)
                            if fvg:
                                setups['fvg_formations'] += 1
                                setups['total_potential_trades'] += 1
                            else:
                                ob = find_order_block(df, current_date, symbol, session, level)
                                if ob:
                                    setups['order_blocks'] += 1
                                    setups['total_potential_trades'] += 1
                        break
    
    return setups

def run_trade_volume_analysis():
    """Analyze trade volume decline between 2023-24 and 2025."""
    print("=" * 80)
    print("ICT STRATEGY TRADE VOLUME DECLINE ANALYSIS")
    print("=" * 80)
    
    if not connect_mt5():
        return
    
    # Period definitions
    period_2023_24 = (datetime(2023, 1, 1), datetime(2024, 12, 31))
    period_2025 = (datetime(2025, 1, 1), datetime(2025, 12, 31))
    
    # Test symbols
    test_symbols = ['EURJPY', 'GBPJPY', 'XAUUSD', 'USDCAD', 'USDJPY']
    
    results = {}
    
    for base_symbol in test_symbols:
        symbol = find_symbol(base_symbol)
        if not symbol:
            print(f"\n[SKIP] {base_symbol} - not found")
            continue
        
        mt5.symbol_select(symbol, True)
        print(f"\n{'='*60}")
        print(f"[{symbol}] Analyzing market conditions...")
        
        # Market conditions analysis
        conditions_2023_24 = analyze_market_conditions(symbol, *period_2023_24)
        conditions_2025 = analyze_market_conditions(symbol, *period_2025)
        
        # Setup counting
        print(f"[{symbol}] Counting potential setups...")
        setups_2023_24 = count_potential_setups(symbol, *period_2023_24)
        setups_2025 = count_potential_setups(symbol, *period_2025)
        
        if conditions_2023_24 and conditions_2025 and setups_2023_24 and setups_2025:
            # Calculate changes
            vol_change = (conditions_2025['avg_daily_volatility'] / conditions_2023_24['avg_daily_volatility'] - 1) * 100
            trend_change = (conditions_2025['trend_frequency'] / conditions_2023_24['trend_frequency'] - 1) * 100
            setup_change = (setups_2025['total_potential_trades'] / setups_2023_24['total_potential_trades'] - 1) * 100
            
            results[symbol] = {
                'conditions_2023_24': conditions_2023_24,
                'conditions_2025': conditions_2025,
                'setups_2023_24': setups_2023_24,
                'setups_2025': setups_2025,
                'changes': {
                    'volatility_change_pct': vol_change,
                    'trend_frequency_change_pct': trend_change,
                    'potential_setups_change_pct': setup_change
                }
            }
            
            print(f"  Volatility Change: {vol_change:+.1f}%")
            print(f"  Trend Frequency Change: {trend_change:+.1f}%")
            print(f"  Potential Setups Change: {setup_change:+.1f}%")
            print(f"  2023-24 Setups: {setups_2023_24['total_potential_trades']}")
            print(f"  2025 Setups: {setups_2025['total_potential_trades']}")
    
    mt5.shutdown()
    
    # Summary analysis
    print("\n" + "=" * 80)
    print("TRADE VOLUME DECLINE ANALYSIS SUMMARY")
    print("=" * 80)
    
    if results:
        # Aggregate changes
        avg_vol_change = np.mean([r['changes']['volatility_change_pct'] for r in results.values()])
        avg_trend_change = np.mean([r['changes']['trend_frequency_change_pct'] for r in results.values()])
        avg_setup_change = np.mean([r['changes']['potential_setups_change_pct'] for r in results.values()])
        
        print(f"\n{'Metric':<25} {'Average Change':<15} {'Interpretation'}")
        print("-" * 65)
        print(f"{'Volatility':<25} {avg_vol_change:+.1f}% {'Market regime' if abs(avg_vol_change) > 10 else 'Stable'}")
        print(f"{'Trend Frequency':<25} {avg_trend_change:+.1f}% {'Trend shift' if abs(avg_trend_change) > 10 else 'Stable'}")
        print(f"{'Potential Setups':<25} {avg_setup_change:+.1f}% {'Filter tightness' if abs(avg_setup_change) < 20 else 'Market change'}")
        
        # Primary cause identification
        if abs(avg_vol_change) > 15:
            primary_cause = "MARKET REGIME CHANGE - Volatility shifted significantly"
        elif abs(avg_trend_change) > 15:
            primary_cause = "TREND ENVIRONMENT CHANGE - Market behavior shifted"
        elif avg_setup_change < -30:
            primary_cause = "FILTER OVERFITTING - Entry criteria too restrictive for 2025"
        else:
            primary_cause = "COMBINED FACTORS - Multiple minor changes"
        
        print(f"\n{'PRIMARY CAUSE':<25} {primary_cause}")
        
        # Recommendations
        print(f"\n{'RECOMMENDATIONS':<25}")
        if "REGIME" in primary_cause:
            print("- Add volatility regime filter (ATR threshold)")
            print("- Adapt parameters for current volatility levels")
        elif "TREND" in primary_cause:
            print("- Add trend strength filter (ADX/RSI)")
            print("- Focus on symbols with stable trend patterns")
        elif "OVERFITTING" in primary_cause:
            print("- Loosen entry filter thresholds")
            print("- Re-test with relaxed parameters")
        else:
            print("- Implement adaptive parameter system")
            print("- Add multiple regime filters")
        
        # Save results
        with open('backtest_results/trade_volume_analysis.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n[OUTPUT] Analysis saved to: backtest_results/trade_volume_analysis.json")
    
    print("\n" + "=" * 80)
    print("TRADE VOLUME ANALYSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_trade_volume_analysis()
