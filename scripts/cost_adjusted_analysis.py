#!/usr/bin/env python3
"""
ICT Strategy Cost-Adjusted Performance Analysis
Calculate realistic slippage and commission impact on backtest results.
"""

import json

def calculate_cost_adjusted_performance():
    """Calculate performance after realistic costs."""
    
    # Original backtest results
    original_trades = 546
    original_return_r = 1069.43
    original_sharpe = 5.05
    
    # Cost assumptions (conservative)
    slippage_per_trade_pips = 3  # Conservative estimate for mixed symbols
    commission_per_trade_r = 0.05  # 0.05R per trade (entry + exit)
    
    # Calculate total cost drag
    total_slippage_pips = original_trades * 2 * slippage_per_trade_pips  # entry + exit
    avg_pip_value_r = 0.1  # Average pip value in R terms (conservative)
    total_slippage_r = total_slippage_pips * avg_pip_value_r
    total_commission_r = original_trades * commission_per_trade_r
    total_drag_r = total_slippage_r + total_commission_r
    
    # Adjusted performance
    adjusted_return_r = original_return_r - total_drag_r
    return_drop_pct = (total_drag_r / original_return_r) * 100
    
    # Recalculate Sharpe (approximate)
    volatility_reduction = total_drag_r / original_trades  # Additional volatility per trade
    adjusted_sharpe = original_sharpe * (adjusted_return_r / original_return_r)
    
    print("=" * 80)
    print("COST-ADJUSTED PERFORMANCE ANALYSIS")
    print("=" * 80)
    
    print(f"\n{'COST CALCULATION':<30}")
    print("-" * 50)
    print(f"{'Total Trades':<30} {original_trades}")
    print(f"{'Slippage per trade (pips)':<30} {slippage_per_trade_pips}")
    print(f"{'Total slippage (pips)':<30} {total_slippage_pips:,}")
    print(f"{'Average pip value (R)':<30} {avg_pip_value_r}")
    print(f"{'Total slippage cost (R)':<30} {total_slippage_r:.2f}")
    print(f"{'Commission per trade (R)':<30} {commission_per_trade_r}")
    print(f"{'Total commission cost (R)':<30} {total_commission_r:.2f}")
    print(f"{'TOTAL DRAG (R)':<30} {total_drag_r:.2f}")
    
    print(f"\n{'PERFORMANCE COMPARISON':<30}")
    print("-" * 50)
    print(f"{'Original Return (R)':<30} {original_return_r:+.2f}")
    print(f"{'Cost Drag (R)':<30} {total_drag_r:.2f}")
    print(f"{'Adjusted Return (R)':<30} {adjusted_return_r:+.2f}")
    print(f"{'Return Drop (%)':<30} {return_drop_pct:.1f}%")
    print(f"{'Original Sharpe':<30} {original_sharpe:.2f}")
    print(f"{'Adjusted Sharpe':<30} {adjusted_sharpe:.2f}")
    
    # Calculate adjusted profit factor
    # Assuming costs affect wins and losses proportionally
    original_pf = 3.66
    cost_impact_on_pf = 1 + (total_drag_r / original_return_r) * 0.5  # Conservative estimate
    adjusted_pf = original_pf / cost_impact_on_pf
    
    print(f"{'Original Profit Factor':<30} {original_pf:.2f}")
    print(f"{'Adjusted Profit Factor':<30} {adjusted_pf:.2f}")
    
    # Validation criteria
    pf_pass = adjusted_pf > 2.0
    return_pass = return_drop_pct < 30.0  # Less than 30% drop acceptable
    
    print(f"\n{'COST-ADJUSTED VALIDATION':<30}")
    print("-" * 50)
    print(f"{'PF > 2.0 after costs':<30} {'✅ PASS' if pf_pass else '❌ FAIL'} ({adjusted_pf:.2f})")
    print(f"{'Return drop < 30%':<30} {'✅ PASS' if return_pass else '❌ FAIL'} ({return_drop_pct:.1f}%)")
    
    overall_cost_pass = pf_pass and return_pass
    print(f"{'OVERALL COST TEST':<30} {'✅ PASS' if overall_cost_pass else '❌ FAIL'}")
    
    return {
        'total_drag_r': total_drag_r,
        'adjusted_return_r': adjusted_return_r,
        'return_drop_pct': return_drop_pct,
        'adjusted_pf': adjusted_pf,
        'adjusted_sharpe': adjusted_sharpe,
        'pf_pass': pf_pass,
        'return_pass': return_pass,
        'overall_cost_pass': overall_cost_pass
    }

if __name__ == "__main__":
    calculate_cost_adjusted_performance()
