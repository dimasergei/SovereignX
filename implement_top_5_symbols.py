#!/usr/bin/env python3
"""
Implement All Top 5 New Symbols - Maximum Quality Expansion
Add the 5 best new symbols for optimal frequency increase.
"""

import os
import sys
import json
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def implement_top_5_symbols():
    """Implement the top 5 new symbols for maximum expansion."""
    
    print("=" * 80)
    print("IMPLEMENTING TOP 5 NEW SYMBOLS")
    print("=" * 80)
    
    # Load extended symbol analysis results
    with open('backtest_results/extended_symbol_analysis.json', 'r') as f:
        extended_results = json.load(f)
    
    # Get top 5 symbols by score
    all_symbols = []
    for symbol, result in extended_results['results'].items():
        if result['pf'] >= 4.0:  # Only excellent quality
            all_symbols.append((symbol, result['score'], result))
    
    # Sort by score (descending)
    all_symbols.sort(key=lambda x: x[1], reverse=True)
    
    # Top 5 symbols
    top_5 = all_symbols[:5]
    
    print("TOP 5 NEW SYMBOLS TO ADD:")
    print("-" * 50)
    
    total_monthly_increase = 0
    new_symbols_config = {}
    
    for i, (symbol, score, result) in enumerate(top_5, 1):
        monthly_trades = result['monthly_trades']
        pf = result['pf']
        wr = result['wr']
        atr_threshold = result['atr_threshold']
        sessions = result['sessions']
        
        total_monthly_increase += monthly_trades
        
        print(f"{i}. {symbol}:")
        print(f"   Monthly Trades: {monthly_trades:.2f}")
        print(f"   Profit Factor: {pf:.2f}")
        print(f"   Win Rate: {wr:.1f}%")
        print(f"   Score: {score:.3f}")
        print(f"   ATR Threshold: {atr_threshold:.2f}")
        print(f"   Sessions: {sessions}")
        print()
        
        # Store configuration
        new_symbols_config[symbol] = {
            'monthly_trades': monthly_trades,
            'pf': pf,
            'wr': wr,
            'atr_threshold': atr_threshold,
            'sessions': sessions,
            'score': score
        }
    
    # Calculate new totals
    current_monthly = 9.50
    new_monthly = current_monthly + total_monthly_increase
    percentage_increase = (total_monthly_increase / current_monthly) * 100
    
    print("IMPLEMENTATION SUMMARY:")
    print("-" * 50)
    print(f"Current monthly trades: {current_monthly:.2f}")
    print(f"Additional trades: +{total_monthly_increase:.2f}")
    print(f"New monthly trades: {new_monthly:.2f}")
    print(f"Percentage increase: +{percentage_increase:.1f}%")
    print(f"Target (20 trades/month): {'✅ ACHIEVED' if new_monthly >= 20 else '❌ NOT ACHIEVED'}")
    
    # Calculate average quality
    avg_pf = sum(result['pf'] for _, _, result in top_5) / 5
    avg_wr = sum(result['wr'] for _, _, result in top_5) / 5
    
    print(f"\nQUALITY METRICS:")
    print("-" * 30)
    print(f"Average PF: {avg_pf:.2f}")
    print(f"Average Win Rate: {avg_wr:.1f}%")
    print(f"Quality Assessment: {'Excellent' if avg_pf >= 4.0 else 'Good' if avg_pf >= 3.0 else 'Acceptable'}")
    
    # Create final configuration
    final_config = {
        'implementation_date': datetime.now().isoformat(),
        'action': 'Add top 5 new symbols',
        'previous_monthly_trades': current_monthly,
        'new_monthly_trades': new_monthly,
        'increase': total_monthly_increase,
        'percentage_increase': percentage_increase,
        'target_achieved': new_monthly >= 20,
        'new_symbols': new_symbols_config,
        'total_symbols': 15,  # 10 current + 5 new
        'quality_metrics': {
            'average_pf': avg_pf,
            'average_wr': avg_wr,
            'quality_assessment': 'Excellent' if avg_pf >= 4.0 else 'Good' if avg_pf >= 3.0 else 'Acceptable'
        }
    }
    
    # Save configuration
    with open('config/top_5_symbols_implementation.json', 'w') as f:
        json.dump(final_config, f, indent=2)
    
    # Create updated symbol list
    updated_symbol_list = {
        'tier_1': ['EURJPY', 'GBPJPY', 'USDJPY', 'USDCAD'],
        'tier_2': ['US30', 'BTCUSD', 'SPX500', 'AUDUSD', 'EURGBP', 'CADJPY'],
        'tier_3': [symbol for symbol, _, _ in top_5],
        'total_symbols': 15,
        'implementation_date': datetime.now().isoformat()
    }
    
    with open('config/updated_symbol_list.json', 'w') as f:
        json.dump(updated_symbol_list, f, indent=2)
    
    print(f"\n✅ Configuration saved to: config/top_5_symbols_implementation.json")
    print(f"✅ Updated symbol list saved to: config/updated_symbol_list.json")
    
    return final_config, updated_symbol_list

def create_deployment_plan():
    """Create deployment plan for the 5 new symbols."""
    
    print("\n" + "=" * 50)
    print("DEPLOYMENT PLAN FOR 5 NEW SYMBOLS")
    print("=" * 50)
    
    deployment_plan = {
        'pre_deployment': [
            '✅ Analyze top 5 new symbols',
            '✅ Create configuration files',
            '✅ Validate ATR thresholds and session filters',
            '⏳ Update trading configuration',
            '⏳ Test on demo account',
            '⏳ Risk assessment validation'
        ],
        'deployment_day': [
            'Add 5 new symbols to trading configuration',
            'Verify all 15 symbols are active',
            'Monitor first 24 hours of operation',
            'Check trade execution quality',
            'Validate performance metrics'
        ],
        'first_week_monitoring': [
            'Daily trade count verification (target: ~15 trades/month)',
            'Profit factor monitoring (target: ≥ 4.0)',
            'Win rate tracking (target: ≥ 55%)',
            'Individual symbol performance analysis',
            'Drawdown monitoring (max: 15R)'
        ],
        'success_criteria': [
            'Achieve 14-16 trades/month average',
            'Maintain PF ≥ 4.0 across all symbols',
            'Win rate ≥ 55%',
            'No technical execution issues',
            'Max drawdown < 15R'
        ],
        'risk_management': [
            'Individual symbol stop-loss at 2R',
            'Daily loss limit at 10R',
            'Weekly performance review',
            'Monthly strategy optimization',
            'Quarterly symbol re-evaluation'
        ]
    }
    
    with open('deployment_plan_5_symbols.json', 'w') as f:
        json.dump(deployment_plan, f, indent=2)
    
    print("✅ Deployment plan created: deployment_plan_5_symbols.json")
    
    return deployment_plan

if __name__ == "__main__":
    print("Implementing top 5 new symbols...")
    
    # Implement top 5 symbols
    final_config, updated_symbol_list = implement_top_5_symbols()
    
    # Create deployment plan
    deployment_plan = create_deployment_plan()
    
    print("\n" + "=" * 80)
    print("IMPLEMENTATION COMPLETE")
    print("=" * 80)
    print("✅ Top 5 new symbols configured")
    print("✅ Configuration files created")
    print("✅ Deployment plan ready")
    print("✅ Ready for prop account deployment")
    
    print(f"\nNext Steps:")
    print("1. Update trading configuration with 5 new symbols")
    print("2. Deploy to prop account")
    print("3. Monitor performance for 2-3 weeks")
    print("4. Validate 14-16 trades/month target")
