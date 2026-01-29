#!/usr/bin/env python3
"""
ICT Strategy Trade Volume Decline Analysis - Simplified
Focus on market conditions and basic setup counting.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 not installed")
    sys.exit(1)

from config import gft_account_3
from scripts.backtest_ict_multi_symbol import find_symbol, get_data, connect_mt5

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
    
    # Trend analysis
    daily_data['daily_range'] = daily_data['high'] - daily_data['low']
    daily_data['price_change'] = abs(daily_data['close'] - daily_data['open'])
    daily_data['trend_strength'] = daily_data['price_change'] / daily_data['daily_range']
    
    # Simple setup indicators (proxy for ICT setups)
    # Asian range volatility
    df['hour'] = df.index.hour
    asian_data = df[(df['hour'] >= 0) & (df['hour'] <= 5)]
    asian_volatility = asian_data['high_low'].groupby(asian_data.index.date).mean()
    
    # London session volatility
    london_data = df[(df['hour'] >= 8) & (df['hour'] <= 10)]
    london_volatility = london_data['high_low'].groupby(london_data.index.date).mean()
    
    # NY session volatility  
    ny_data = df[(df['hour'] >= 14) & (df['hour'] <= 16)]
    ny_volatility = ny_data['high_low'].groupby(ny_data.index.date).mean()
    
    results = {
        'avg_daily_volatility': daily_data['atr'].mean(),
        'avg_daily_range': daily_data['daily_range'].mean(),
        'trend_frequency': (daily_data['trend_strength'] > 0.6).mean() * 100,
        'avg_asian_volatility': asian_volatility.mean(),
        'avg_london_volatility': london_volatility.mean(),
        'avg_ny_volatility': ny_volatility.mean(),
        'volatility_trend': daily_data['atr'].rolling(20).mean().iloc[-1] / daily_data['atr'].rolling(20).mean().iloc[0] if len(daily_data) > 20 else 1,
        'total_days': len(daily_data),
        'high_volatility_days': (daily_data['atr'] > daily_data['atr'].quantile(0.75)).sum(),
        'low_volatility_days': (daily_data['atr'] < daily_data['atr'].quantile(0.25)).sum()
    }
    
    return results

def count_basic_setups(symbol: str, start_date: datetime, end_date: datetime) -> dict:
    """Count basic setup proxies without complex ICT logic."""
    df = get_data(symbol, start_date, end_date)
    if len(df) < 100:
        return None
    
    # Calculate high_low first
    df['high_low'] = df['high'] - df['low']
    
    # Simple setup proxies
    setups = {
        'volatile_asian_sessions': 0,
        'volatile_london_sessions': 0,
        'volatile_ny_sessions': 0,
        'large_range_days': 0,
        'trending_days': 0,
        'total_potential_days': 0
    }
    
    df['hour'] = df.index.hour
    df['date'] = df.index.date
    
    # Calculate daily ranges and trends
    daily_data = df.resample('D').agg({
        'high': 'max', 'low': 'min', 'open': 'first', 'close': 'last'
    }).dropna()
    
    daily_data['daily_range'] = daily_data['high'] - daily_data['low']
    daily_data['price_change'] = abs(daily_data['close'] - daily_data['open'])
    daily_data['trend_strength'] = daily_data['price_change'] / daily_data['daily_range']
    
    # Session volatilities
    asian_data = df[(df['hour'] >= 0) & (df['hour'] <= 5)]
    london_data = df[(df['hour'] >= 8) & (df['hour'] <= 10)]
    ny_data = df[(df['hour'] >= 14) & (df['hour'] <= 16)]
    
    asian_vol = asian_data['high_low'].groupby(asian_data.index.date).mean()
    london_vol = london_data['high_low'].groupby(london_data.index.date).mean()
    ny_vol = ny_data['high_low'].groupby(ny_data.index.date).mean()
    
    # Count setup proxies
    setups['volatile_asian_sessions'] = (asian_vol > asian_vol.quantile(0.6)).sum()
    setups['volatile_london_sessions'] = (london_vol > london_vol.quantile(0.6)).sum()
    setups['volatile_ny_sessions'] = (ny_vol > ny_vol.quantile(0.6)).sum()
    setups['large_range_days'] = (daily_data['daily_range'] > daily_data['daily_range'].quantile(0.7)).sum()
    setups['trending_days'] = (daily_data['trend_strength'] > 0.6).sum()
    setups['total_potential_days'] = len(daily_data)
    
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
        print(f"[{symbol}] Counting setup proxies...")
        setups_2023_24 = count_basic_setups(symbol, *period_2023_24)
        setups_2025 = count_basic_setups(symbol, *period_2025)
        
        if conditions_2023_24 and conditions_2025 and setups_2023_24 and setups_2025:
            # Calculate changes
            vol_change = (conditions_2025['avg_daily_volatility'] / conditions_2023_24['avg_daily_volatility'] - 1) * 100
            trend_change = (conditions_2025['trend_frequency'] / conditions_2023_24['trend_frequency'] - 1) * 100
            setup_change = (setups_2025['total_potential_days'] / setups_2023_24['total_potential_days'] - 1) * 100
            
            # Session volatility changes
            asian_change = (conditions_2025['avg_asian_volatility'] / conditions_2023_24['avg_asian_volatility'] - 1) * 100
            london_change = (conditions_2025['avg_london_volatility'] / conditions_2023_24['avg_london_volatility'] - 1) * 100
            ny_change = (conditions_2025['avg_ny_volatility'] / conditions_2023_24['avg_ny_volatility'] - 1) * 100
            
            results[symbol] = {
                'conditions_2023_24': conditions_2023_24,
                'conditions_2025': conditions_2025,
                'setups_2023_24': setups_2023_24,
                'setups_2025': setups_2025,
                'changes': {
                    'volatility_change_pct': vol_change,
                    'trend_frequency_change_pct': trend_change,
                    'potential_days_change_pct': setup_change,
                    'asian_vol_change_pct': asian_change,
                    'london_vol_change_pct': london_change,
                    'ny_vol_change_pct': ny_change
                }
            }
            
            print(f"  Overall Volatility Change: {vol_change:+.1f}%")
            print(f"  Trend Frequency Change: {trend_change:+.1f}%")
            print(f"  Asian Session Volatility: {asian_change:+.1f}%")
            print(f"  London Session Volatility: {london_change:+.1f}%")
            print(f"  NY Session Volatility: {ny_change:+.1f}%")
            print(f"  2023-24 Potential Days: {setups_2023_24['total_potential_days']}")
            print(f"  2025 Potential Days: {setups_2025['total_potential_days']}")
    
    mt5.shutdown()
    
    # Summary analysis
    print("\n" + "=" * 80)
    print("TRADE VOLUME DECLINE ANALYSIS SUMMARY")
    print("=" * 80)
    
    if results:
        # Aggregate changes
        avg_vol_change = np.mean([r['changes']['volatility_change_pct'] for r in results.values()])
        avg_trend_change = np.mean([r['changes']['trend_frequency_change_pct'] for r in results.values()])
        avg_asian_change = np.mean([r['changes']['asian_vol_change_pct'] for r in results.values()])
        avg_london_change = np.mean([r['changes']['london_vol_change_pct'] for r in results.values()])
        avg_ny_change = np.mean([r['changes']['ny_vol_change_pct'] for r in results.values()])
        
        print(f"\n{'Metric':<25} {'Average Change':<15} {'Interpretation'}")
        print("-" * 65)
        print(f"{'Overall Volatility':<25} {avg_vol_change:+.1f}% {'Regime shift' if abs(avg_vol_change) > 10 else 'Stable'}")
        print(f"{'Trend Frequency':<25} {avg_trend_change:+.1f}% {'Trend shift' if abs(avg_trend_change) > 10 else 'Stable'}")
        print(f"{'Asian Session':<25} {avg_asian_change:+.1f}% {'Session change' if abs(avg_asian_change) > 15 else 'Stable'}")
        print(f"{'London Session':<25} {avg_london_change:+.1f}% {'Session change' if abs(avg_london_change) > 15 else 'Stable'}")
        print(f"{'NY Session':<25} {avg_ny_change:+.1f}% {'Session change' if abs(avg_ny_change) > 15 else 'Stable'}")
        
        # Primary cause identification
        significant_changes = []
        if abs(avg_vol_change) > 15:
            significant_changes.append("MARKET REGIME CHANGE")
        if abs(avg_asian_change) > 20:
            significant_changes.append("ASIAN SESSION SHIFT")
        if abs(avg_london_change) > 20:
            significant_changes.append("LONDON SESSION SHIFT")
        if abs(avg_ny_change) > 20:
            significant_changes.append("NY SESSION SHIFT")
        
        if significant_changes:
            primary_cause = f"MULTIPLE FACTORS: {', '.join(significant_changes)}"
        else:
            primary_cause = "FILTER OVERFITTING - Entry criteria too restrictive for 2025"
        
        print(f"\n{'PRIMARY CAUSE':<25} {primary_cause}")
        
        # Recommendations
        print(f"\n{'RECOMMENDATIONS':<25}")
        if "REGIME" in primary_cause:
            print("- Add volatility regime filter (ATR threshold)")
            print("- Adapt parameters for current volatility levels")
        if "ASIAN" in primary_cause:
            print("- Adjust Asian session range parameters")
            print("- Re-test with modified Asian session filters")
        if "LONDON" in primary_cause or "NY" in primary_cause:
            print("- Modify kill zone time windows")
            print("- Add session-specific volatility filters")
        if "OVERFITTING" in primary_cause:
            print("- Loosen entry filter thresholds")
            print("- Re-test with relaxed parameters")
        
        # Save results
        with open('backtest_results/trade_volume_analysis.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n[OUTPUT] Analysis saved to: backtest_results/trade_volume_analysis.json")
    
    print("\n" + "=" * 80)
    print("TRADE VOLUME ANALYSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_trade_volume_analysis()
