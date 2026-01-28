#!/usr/bin/env python3
"""
Extended Validation of ADX>60 Edge

Since broker data only goes back to Jan 2025, we'll:
1. Use FULL available period (Jan 2025 - Jan 2026) for more trades
2. Walk-forward: Train Jan-Aug 2025, Test Sep 2025-Jan 2026
3. Monthly breakdown to check for clustering
4. Statistical significance testing
"""

import logging
import sys
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import List, Dict
import pandas as pd
import numpy as np
from scipy import stats

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.backtest.data_loader import BacktestDataLoader
from scripts.backtest.multi_alpha_backtest import MultiAlphaBacktest, Signal, StrategyType, Regime
from scripts.backtest.execution_sim import ExecutionSimulator, Trade
from scripts.backtest.analysis import PerformanceAnalyzer
from config.asset_class_params import get_atr_multiplier

logger = logging.getLogger(__name__)


class ADX60TrendBacktest(MultiAlphaBacktest):
    """ADX>60 trend-only backtest with session filter."""

    def __init__(self, adx_min: float = 60.0, **kwargs):
        super().__init__(**kwargs)
        self.adx_min = adx_min

    def _in_session(self, ts: datetime) -> bool:
        """London (07-16 UTC) + NY (13-21 UTC) = 07-21 UTC."""
        return 7 <= ts.hour < 21

    def _ema_aligned(self, row: pd.Series, direction: int) -> bool:
        close = row['close']
        ema20 = row.get('ema_20', row.get('ema20', close))
        ema50 = row.get('ema_50', row.get('ema50', close))
        if direction == 1:
            return close > ema20 and close > ema50
        return close < ema20 and close < ema50

    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[Signal]:
        all_signals = []

        for symbol in data.keys():
            df = data[symbol]
            if len(df) < 60:
                continue

            for i in range(60, len(df)):
                row = df.iloc[i]
                prev_row = df.iloc[i-1]

                # ADX filter
                adx = row.get('adx', 25)
                if adx < self.adx_min:
                    continue

                # Session filter
                ts = row.name if hasattr(row, 'name') else datetime.now()
                if not self._in_session(ts):
                    continue

                # Get trend signal
                regime, _ = self.detect_regime(row, symbol)
                signal = self.check_trend_signal(row, prev_row, symbol, regime)

                if signal is None:
                    continue

                # EMA alignment
                if not self._ema_aligned(row, signal.direction):
                    continue

                all_signals.append(signal)

        all_signals.sort(key=lambda s: s.timestamp)
        return all_signals


def run_backtest_period(data: Dict[str, pd.DataFrame], adx_min: float = 60.0) -> Dict:
    """Run backtest on given data."""
    strategy = ADX60TrendBacktest(adx_min=adx_min, enable_all_strategies=True)
    signals = strategy.generate_signals(data)

    if not signals:
        return {'trades': [], 'total': 0, 'win_rate': 0, 'pf': 0, 'return_pct': 0}

    simulator = ExecutionSimulator(initial_balance=10000.0, risk_per_trade=0.005)
    trades = simulator.run_backtest(signals, data)

    if not trades:
        return {'trades': [], 'total': 0, 'win_rate': 0, 'pf': 0, 'return_pct': 0}

    analyzer = PerformanceAnalyzer(trades, 10000.0, simulator.equity_curve)
    report = analyzer.calculate_metrics()

    return {
        'trades': trades,
        'total': report.total_trades,
        'win_rate': report.win_rate,
        'pf': report.profit_factor,
        'return_pct': report.total_return_pct,
        'max_dd_pct': report.max_drawdown_pct,
        'sharpe': report.sharpe_ratio,
    }


def get_monthly_breakdown(trades: List[Trade]) -> Dict[str, Dict]:
    """Get monthly performance breakdown."""
    monthly = defaultdict(lambda: {'trades': 0, 'wins': 0, 'pnl': 0.0})

    for t in trades:
        month = t.entry_time.strftime('%Y-%m')
        monthly[month]['trades'] += 1
        if t.pnl > 0:
            monthly[month]['wins'] += 1
        monthly[month]['pnl'] += t.pnl

    # Calculate metrics
    result = {}
    for month in sorted(monthly.keys()):
        m = monthly[month]
        wr = m['wins'] / m['trades'] if m['trades'] > 0 else 0
        result[month] = {
            'trades': m['trades'],
            'wins': m['wins'],
            'win_rate': round(wr * 100, 1),
            'pnl': round(m['pnl'], 2)
        }

    return result


def calculate_statistical_significance(trades: List[Trade]) -> Dict:
    """Calculate statistical significance of results."""
    if not trades:
        return {'significant': False, 'p_value': 1.0, 'message': 'No trades'}

    pnls = [t.pnl for t in trades]
    n = len(pnls)
    wins = sum(1 for p in pnls if p > 0)
    mean_pnl = np.mean(pnls)
    std_pnl = np.std(pnls) if len(pnls) > 1 else 0

    # T-test: Is mean PnL significantly different from 0?
    if std_pnl > 0:
        t_stat, p_value = stats.ttest_1samp(pnls, 0)
    else:
        t_stat, p_value = 0, 1.0

    # Binomial test: Is win rate significantly different from 50%?
    binom_result = stats.binomtest(wins, n, 0.5, alternative='greater')
    binom_p = binom_result.pvalue

    return {
        'n_trades': n,
        'n_wins': wins,
        'win_rate': wins / n if n > 0 else 0,
        'mean_pnl': mean_pnl,
        'std_pnl': std_pnl,
        't_statistic': t_stat,
        'p_value_ttest': p_value,
        'p_value_binomial': binom_p,
        'significant_ttest': p_value < 0.05,
        'significant_binomial': binom_p < 0.05,
        'min_trades_for_sig': 30,  # Rule of thumb
        'has_enough_trades': n >= 30,
    }


def main():
    logging.basicConfig(level=logging.WARNING)

    print("\n" + "="*80)
    print("EXTENDED VALIDATION: ADX>60 TREND STRATEGY")
    print("="*80)

    # Load data
    print("\nLoading data...")
    loader = BacktestDataLoader("data/m5")
    m5_data = loader.load_all("2025-01-01", "2026-01-31")

    # Target symbols (JPY crosses + indices)
    target_symbols = ["USDJPY", "EURJPY", "GBPJPY", "US30", "NAS100"]
    # Note: SPX500 not available, CADJPY/AUDJPY excluded to match user request

    # Prepare H1 data for full period
    print("Preparing H1 data...")
    h1_data_full = {}
    for symbol in target_symbols:
        if symbol not in m5_data:
            print(f"  {symbol}: NOT AVAILABLE")
            continue

        df = m5_data[symbol]
        h1_df = df.resample('1h').agg({
            'open': 'first', 'high': 'max', 'low': 'min',
            'close': 'last', 'volume': 'sum'
        }).dropna()
        h1_df = loader.add_indicators(h1_df, symbol)
        h1_data_full[symbol] = h1_df
        print(f"  {symbol}: {len(h1_df)} H1 bars ({h1_df.index.min().date()} to {h1_df.index.max().date()})")

    # =========================================================================
    # TEST 1: Full available period (Jan 2025 - Jan 2026)
    # =========================================================================
    print("\n" + "="*80)
    print("TEST 1: FULL PERIOD (Jan 2025 - Jan 2026)")
    print("="*80)

    result_full = run_backtest_period(h1_data_full, adx_min=60.0)

    print(f"\nTotal Trades: {result_full['total']}")
    print(f"Win Rate: {result_full['win_rate']*100:.1f}%")
    print(f"Profit Factor: {result_full['pf']:.2f}")
    print(f"Total Return: {result_full['return_pct']:.1f}%")
    print(f"Max Drawdown: {result_full['max_dd_pct']:.1f}%")

    # Monthly breakdown
    print("\nMONTHLY BREAKDOWN:")
    print("-" * 60)
    print(f"{'Month':<10} {'Trades':>8} {'Wins':>6} {'Win%':>7} {'PnL':>12}")
    print("-" * 60)

    monthly = get_monthly_breakdown(result_full['trades'])
    for month, m in monthly.items():
        print(f"{month:<10} {m['trades']:>8} {m['wins']:>6} {m['win_rate']:>6.1f}% ${m['pnl']:>10.2f}")

    print("-" * 60)

    # Statistical significance
    print("\nSTATISTICAL SIGNIFICANCE:")
    sig = calculate_statistical_significance(result_full['trades'])
    print(f"  Trades: {sig['n_trades']} (need 30+ for significance)")
    print(f"  Win Rate: {sig['win_rate']*100:.1f}% ({sig['n_wins']}/{sig['n_trades']})")
    print(f"  Mean PnL: ${sig['mean_pnl']:.2f} +/- ${sig['std_pnl']:.2f}")
    print(f"  T-test p-value: {sig['p_value_ttest']:.4f} {'(SIGNIFICANT)' if sig['significant_ttest'] else '(not significant)'}")
    print(f"  Binomial p-value: {sig['p_value_binomial']:.4f} {'(SIGNIFICANT)' if sig['significant_binomial'] else '(not significant)'}")

    # =========================================================================
    # TEST 2: Walk-Forward Validation
    # =========================================================================
    print("\n" + "="*80)
    print("TEST 2: WALK-FORWARD VALIDATION")
    print("  Train: Jan 2025 - Aug 2025 (8 months)")
    print("  Test:  Sep 2025 - Jan 2026 (5 months, out-of-sample)")
    print("="*80)

    # Split data
    train_data = {}
    test_data = {}
    for symbol, df in h1_data_full.items():
        train_data[symbol] = df[:'2025-08-31']
        test_data[symbol] = df['2025-09-01':]

    # Train period
    result_train = run_backtest_period(train_data, adx_min=60.0)
    print(f"\nTRAIN PERIOD (Jan-Aug 2025):")
    print(f"  Trades: {result_train['total']}")
    print(f"  Win Rate: {result_train['win_rate']*100:.1f}%")
    print(f"  Profit Factor: {result_train['pf']:.2f}")
    print(f"  Return: {result_train['return_pct']:.1f}%")

    # Test period
    result_test = run_backtest_period(test_data, adx_min=60.0)
    print(f"\nTEST PERIOD (Sep 2025 - Jan 2026) - OUT OF SAMPLE:")
    print(f"  Trades: {result_test['total']}")
    print(f"  Win Rate: {result_test['win_rate']*100:.1f}%")
    print(f"  Profit Factor: {result_test['pf']:.2f}")
    print(f"  Return: {result_test['return_pct']:.1f}%")

    # =========================================================================
    # TEST 3: Compare ADX thresholds on full data
    # =========================================================================
    print("\n" + "="*80)
    print("TEST 3: ADX THRESHOLD COMPARISON (Full Period)")
    print("="*80)
    print(f"{'ADX Min':<10} {'Trades':>8} {'Win%':>8} {'PF':>8} {'Return%':>10}")
    print("-" * 50)

    for adx_thresh in [50, 55, 60, 65, 70]:
        r = run_backtest_period(h1_data_full, adx_min=adx_thresh)
        marker = " *" if r['pf'] >= 1.0 else ""
        print(f"ADX>{adx_thresh:<5} {r['total']:>8} {r['win_rate']*100:>7.1f}% {r['pf']:>7.2f}{marker} {r['return_pct']:>9.1f}%")

    print("-" * 50)

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80)

    edge_confirmed = (
        result_full['pf'] >= 1.0 and
        result_test['pf'] >= 1.0 and  # Out-of-sample must be profitable
        result_full['total'] >= 30  # Minimum trades
    )

    if edge_confirmed:
        print("\n*** EDGE CONFIRMED ***")
        print("  - Full period profitable (PF >= 1.0)")
        print("  - Out-of-sample profitable (PF >= 1.0)")
        print("  - Sufficient trade count (30+)")
        print("\n  RECOMMENDATION: Proceed to paper trading validation")
    else:
        print("\n[!] EDGE NOT CONFIRMED")
        reasons = []
        if result_full['pf'] < 1.0:
            reasons.append(f"Full period PF {result_full['pf']:.2f} < 1.0")
        if result_test['pf'] < 1.0:
            reasons.append(f"Out-of-sample PF {result_test['pf']:.2f} < 1.0")
        if result_full['total'] < 30:
            reasons.append(f"Only {result_full['total']} trades (need 30+)")
        for r in reasons:
            print(f"  - {r}")

    # Monthly consistency check
    profitable_months = sum(1 for m in monthly.values() if m['pnl'] > 0)
    total_months = len(monthly)
    print(f"\nMONTHLY CONSISTENCY: {profitable_months}/{total_months} months profitable ({profitable_months/total_months*100:.0f}%)")

    # Check for clustering
    trades_per_month = [m['trades'] for m in monthly.values()]
    if trades_per_month:
        cv = np.std(trades_per_month) / np.mean(trades_per_month) if np.mean(trades_per_month) > 0 else 0
        print(f"TRADE CLUSTERING: CV={cv:.2f} ({'Clustered' if cv > 1.0 else 'Distributed'})")

    # Save results
    output = {
        'full_period': {
            'trades': result_full['total'],
            'win_rate': result_full['win_rate'],
            'profit_factor': result_full['pf'],
            'return_pct': result_full['return_pct'],
            'monthly': monthly,
            'significance': sig,
        },
        'walk_forward': {
            'train': {
                'period': 'Jan-Aug 2025',
                'trades': result_train['total'],
                'win_rate': result_train['win_rate'],
                'profit_factor': result_train['pf'],
            },
            'test': {
                'period': 'Sep 2025 - Jan 2026',
                'trades': result_test['total'],
                'win_rate': result_test['win_rate'],
                'profit_factor': result_test['pf'],
            },
        },
        'edge_confirmed': edge_confirmed,
    }

    output_path = Path("backtest_results/extended_validation_adx60.json")
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    print("\n" + "="*80)
    print("VALIDATION COMPLETE")
    print("="*80)

    return 0 if edge_confirmed else 1


if __name__ == "__main__":
    sys.exit(main())
