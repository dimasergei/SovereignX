#!/usr/bin/env python3
"""
ICT Strategy Cost Verification Analysis
Calculate realistic cost impact based on broker specifications.
"""

import json

def calculate_broker_costs():
    """Calculate costs for different broker scenarios."""
    
    # Original backtest results
    original_trades = 546
    original_return_r = 1069.43
    
    # Broker scenarios
    scenarios = {
        'retail_standard': {
            'name': 'Retail Standard Account',
            'spreads': {
                'EURJPY': 1.5,
                'GBPJPY': 2.0,
                'XAUUSD': 30.0,
                'USDCAD': 1.8,
                'USDJPY': 1.2
            },
            'commission_per_lot': 7.0,  # $7 per round turn
            'typical_position': 0.1,  # 0.1 lots
            'slippage_pips': 2.0
        },
        'retail_ecn': {
            'name': 'Retail ECN Account',
            'spreads': {
                'EURJPY': 0.5,
                'GBPJPY': 0.8,
                'XAUUSD': 20.0,
                'USDCAD': 0.6,
                'USDJPY': 0.4
            },
            'commission_per_lot': 5.0,  # $5 per round turn
            'typical_position': 0.1,  # 0.1 lots
            'slippage_pips': 1.0
        },
        'professional': {
            'name': 'Professional Account',
            'spreads': {
                'EURJPY': 0.2,
                'GBPJPY': 0.3,
                'XAUUSD': 15.0,
                'USDCAD': 0.2,
                'USDJPY': 0.1
            },
            'commission_per_lot': 3.5,  # $3.5 per round turn
            'typical_position': 1.0,  # 1.0 lots
            'slippage_pips': 0.5
        }
    }
    
    # Trade distribution (approximate based on backtest)
    trade_distribution = {
        'EURJPY': 32,
        'GBPJPY': 31,
        'XAUUSD': 62,
        'USDCAD': 32,
        'USDJPY': 25,
        'other': 364  # Remaining trades
    }
    
    # Pip values in USD (approximate)
    pip_values = {
        'EURJPY': 0.0091,  # ~$0.0091 per pip for 0.1 lot
        'GBPJPY': 0.0126,  # ~$0.0126 per pip for 0.1 lot
        'XAUUSD': 0.01,    # $0.01 per pip for 0.01 lot (gold)
        'USDCAD': 0.0098,  # ~$0.0098 per pip for 0.1 lot
        'USDJPY': 0.0091,  # ~$0.0091 per pip for 0.1 lot
        'other': 0.009     # Average for other pairs
    }
    
    print("=" * 80)
    print("ICT STRATEGY COST VERIFICATION ANALYSIS")
    print("=" * 80)
    
    results = {}
    
    for scenario_key, scenario in scenarios.items():
        print(f"\n{'='*60}")
        print(f"SCENARIO: {scenario['name']}")
        print(f"Position Size: {scenario['typical_position']} lots")
        print(f"Slippage: {scenario['slippage_pips']} pips")
        print(f"Commission: ${scenario['commission_per_lot']} per lot")
        
        total_spread_cost = 0
        total_slippage_cost = 0
        total_commission_cost = 0
        
        print(f"\n{'Symbol':<10} {'Trades':<8} {'Spread':<8} {'Slippage':<10} {'Commission':<12} {'Total Cost'}")
        print("-" * 70)
        
        for symbol, trades in trade_distribution.items():
            if symbol == 'other':
                # Use average values for other symbols
                spread = 2.0  # Average spread
                pip_value = pip_values['other']
            else:
                spread = scenario['spreads'].get(symbol, 2.0)
                pip_value = pip_values.get(symbol, 0.009)
            
            # Calculate costs
            spread_cost = trades * spread * pip_value * 2  # Entry + exit
            slippage_cost = trades * scenario['slippage_pips'] * pip_value * 2
            commission_cost = trades * scenario['commission_per_lot'] * scenario['typical_position']
            total_cost = spread_cost + slippage_cost + commission_cost
            
            total_spread_cost += spread_cost
            total_slippage_cost += slippage_cost
            total_commission_cost += commission_cost
            
            print(f"{symbol:<10} {trades:<8} ${spread_cost:<7.2f} ${slippage_cost:<9.2f} ${commission_cost:<11.2f} ${total_cost:<9.2f}")
        
        total_cost_all = total_spread_cost + total_slippage_cost + total_commission_cost
        
        # Convert to R (assuming 1R = $10 for 0.1 lot position)
        r_multiplier = 10.0 / scenario['typical_position']
        total_cost_r = total_cost_all / r_multiplier
        adjusted_return_r = original_return_r - total_cost_r
        cost_drop_pct = (total_cost_r / original_return_r) * 100
        
        # Recalculate metrics
        adjusted_pf = original_return_r / total_cost_all * r_multiplier if total_cost_all > 0 else 0
        
        print(f"\n{'COST SUMMARY':<20}")
        print("-" * 40)
        print(f"{'Total Spread Cost':<20} ${total_spread_cost:.2f}")
        print(f"{'Total Slippage Cost':<20} ${total_slippage_cost:.2f}")
        print(f"{'Total Commission Cost':<20} ${total_commission_cost:.2f}")
        print(f"{'Total Cost (USD)':<20} ${total_cost_all:.2f}")
        print(f"{'Total Cost (R)':<20} {total_cost_r:.2f}")
        print(f"{'Original Return (R)':<20} {original_return_r:+.2f}")
        print(f"{'Adjusted Return (R)':<20} {adjusted_return_r:+.2f}")
        print(f"{'Cost Impact (%)':<20} {cost_drop_pct:.1f}%")
        
        # Validation
        cost_acceptable = cost_drop_pct < 35.0
        pf_acceptable = adjusted_pf > 2.0
        
        print(f"\n{'VALIDATION':<20}")
        print("-" * 40)
        print(f"{'Cost < 35%':<20} {'✅ PASS' if cost_acceptable else '❌ FAIL'} ({cost_drop_pct:.1f}%)")
        print(f"{'PF > 2.0':<20} {'✅ PASS' if pf_acceptable else '❌ FAIL'} ({adjusted_pf:.2f})")
        print(f"{'Overall':<20} {'✅ PASS' if cost_acceptable and pf_acceptable else '❌ FAIL'}")
        
        results[scenario_key] = {
            'name': scenario['name'],
            'total_cost_usd': total_cost_all,
            'total_cost_r': total_cost_r,
            'adjusted_return_r': adjusted_return_r,
            'cost_drop_pct': cost_drop_pct,
            'adjusted_pf': adjusted_pf,
            'cost_acceptable': cost_acceptable,
            'pf_acceptable': pf_acceptable,
            'overall_pass': cost_acceptable and pf_acceptable
        }
    
    # Position sizing recommendations
    print(f"\n{'='*80}")
    print("POSITION SIZING RECOMMENDATIONS")
    print("=" * 80)
    
    account_balance = 10000  # Example $10,000 account
    risk_per_trade = 0.01   # 1% risk per trade
    
    for scenario_key, result in results.items():
        if result['overall_pass']:
            scenario = scenarios[scenario_key]
            
            # Calculate position sizing
            max_loss_per_trade = account_balance * risk_per_trade
            avg_stop_loss_pips = 20  # Average stop loss in pips
            pip_value = 0.009  # Average pip value for 0.1 lot
            
            # Position size calculation
            position_size_lots = max_loss_per_trade / (avg_stop_loss_pips * pip_value * 100)
            
            # Monthly expectations (based on 2025 performance: ~12 trades/month)
            monthly_trades = 12
            avg_win_r = 1.96  # From 2025 results
            win_rate = 0.49   # From 2025 results
            
            expected_monthly_r = monthly_trades * avg_win_r * (win_rate - (1 - win_rate))
            expected_monthly_return = expected_monthly_r * 10 * position_size_lots  # Convert to USD
            
            print(f"\n{result['name']}:")
            print(f"  Recommended Position Size: {position_size_lots:.2f} lots")
            print(f"  Risk per Trade: ${max_loss_per_trade:.2f} ({risk_per_trade*100:.0f}%)")
            print(f"  Expected Monthly Return: ${expected_monthly_return:+.2f}")
            print(f"  Monthly Return %: {expected_monthly_return/account_balance*100:+.1f}%")
    
    # Save results
    with open('backtest_results/cost_verification.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n[OUTPUT] Cost analysis saved to: backtest_results/cost_verification.json")
    
    print("\n" + "=" * 80)
    print("COST VERIFICATION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    calculate_broker_costs()
