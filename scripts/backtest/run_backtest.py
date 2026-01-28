#!/usr/bin/env python3
"""
V5 Multi-Alpha Strategy Backtest Runner

CRITICAL: Uses M5 timeframe to match live production exactly.
Live system: bots/gft_bot.py fetches 500 M5 bars for strategy decisions.

Main backtest runner script.

Usage:
    python scripts/backtest/run_backtest.py --data-dir data/m5
    python scripts/backtest/run_backtest.py --start-date 2023-01-01 --end-date 2024-12-31
    python scripts/backtest/run_backtest.py --test-only  # Only run on out-of-sample data

Output:
    - Console summary
    - Detailed CSV of all trades
    - Performance report markdown
"""

import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime
import json

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.backtest.data_loader import BacktestDataLoader, load_from_mt5_pickle
from scripts.backtest.multi_alpha_backtest import MultiAlphaBacktest
from scripts.backtest.execution_sim import ExecutionSimulator
from scripts.backtest.analysis import PerformanceAnalyzer, save_trades_to_csv

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool = False):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
        ]
    )


def main():
    parser = argparse.ArgumentParser(
        description="V5 Multi-Alpha Strategy Backtest"
    )
    parser.add_argument(
        "--data-dir",
        default="data/m5",
        help="Directory containing M5 data files (matching live production)"
    )
    parser.add_argument(
        "--pickle-file",
        default=None,
        help="Path to MT5 pickle file (alternative to data-dir)"
    )
    parser.add_argument(
        "--output-dir",
        default="backtest_results",
        help="Directory for output files"
    )
    parser.add_argument(
        "--start-date",
        default="2025-01-14",
        help="Start date (YYYY-MM-DD) - broker has ~1 year of M5 data from Jan 2025"
    )
    parser.add_argument(
        "--end-date",
        default="2026-01-31",
        help="End date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--train-end",
        default="2025-10-31",
        help="End of training period (YYYY-MM-DD) - test period is Nov 2025 - Jan 2026"
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Only run on out-of-sample test data"
    )
    parser.add_argument(
        "--initial-balance",
        type=float,
        default=10000.0,
        help="Initial account balance"
    )
    parser.add_argument(
        "--risk-per-trade",
        type=float,
        default=0.005,
        help="Risk per trade (0.005 = 0.5%%)"
    )
    parser.add_argument(
        "--all-strategies",
        action="store_true",
        default=True,
        help="Enable all 4 strategies (default: True)"
    )
    parser.add_argument(
        "--mean-reversion-only",
        action="store_true",
        help="Only enable mean reversion (matches current live)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )
    args = parser.parse_args()

    setup_logging(args.verbose)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # Timestamp for output files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("\n" + "=" * 60)
    print("V5 MULTI-ALPHA STRATEGY BACKTEST")
    print("=" * 60)
    print(f"Start Date:       {args.start_date}")
    print(f"End Date:         {args.end_date}")
    print(f"Train End:        {args.train_end}")
    print(f"Initial Balance:  ${args.initial_balance:,.2f}")
    print(f"Risk Per Trade:   {args.risk_per_trade * 100:.2f}%")
    print(f"Test Only:        {args.test_only}")
    print(f"All Strategies:   {not args.mean_reversion_only}")
    print("=" * 60 + "\n")

    # 1. Load data
    print("Loading data...")
    data = {}

    if args.pickle_file and Path(args.pickle_file).exists():
        logger.info(f"Loading from pickle: {args.pickle_file}")
        raw_data = load_from_mt5_pickle(args.pickle_file)
        if raw_data:
            # Need to process through loader for indicators
            loader = BacktestDataLoader(args.data_dir)
            for symbol, df in raw_data.items():
                try:
                    df = loader.add_indicators(df, symbol)
                    df = loader._add_session_flags(df, symbol)
                    data[symbol] = df[args.start_date:args.end_date]
                except Exception as e:
                    logger.warning(f"Failed to process {symbol}: {e}")
    else:
        loader = BacktestDataLoader(args.data_dir)
        data = loader.load_all(args.start_date, args.end_date)

    if not data:
        print("ERROR: No data loaded. Check data directory and date range.")
        print(f"Tried to load from: {args.data_dir}")
        sys.exit(1)

    print(f"Loaded {len(data)} symbols")
    for symbol in sorted(data.keys()):
        print(f"  {symbol}: {len(data[symbol])} bars")

    # 2. Split train/test if needed
    if args.test_only:
        print(f"\nUsing only test data (from {args.train_end})...")
        test_data = {}
        for symbol, df in data.items():
            test_df = df[args.train_end:]
            if len(test_df) > 60:  # Minimum bars needed
                test_data[symbol] = test_df
        data = test_data
        print(f"Test set: {len(data)} symbols")

    # 3. Generate signals
    print("\nGenerating signals...")
    enable_all = not args.mean_reversion_only
    strategy = MultiAlphaBacktest(enable_all_strategies=enable_all)
    signals = strategy.generate_signals(data)

    print(f"Generated {len(signals)} signals")
    print(f"By strategy: {strategy.get_signal_stats()}")

    if not signals:
        print("ERROR: No signals generated. Check strategy logic and data.")
        sys.exit(1)

    # 4. Simulate execution
    print("\nSimulating trades...")
    simulator = ExecutionSimulator(
        initial_balance=args.initial_balance,
        risk_per_trade=args.risk_per_trade
    )
    trades = simulator.run_backtest(signals, data)

    print(f"Executed {len(trades)} trades")

    if not trades:
        print("WARNING: No trades executed. Check signal timing and data alignment.")

    # 5. Analyze performance
    print("\nAnalyzing performance...")
    analyzer = PerformanceAnalyzer(
        trades,
        args.initial_balance,
        simulator.equity_curve
    )
    report = analyzer.calculate_metrics()

    # 6. Output results
    # Console summary
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS - V5 MULTI-ALPHA STRATEGY")
    print("=" * 60)
    print(f"Period: {args.start_date} to {args.end_date}")
    if args.test_only:
        print(f"(Out-of-sample test from {args.train_end})")
    print(f"Initial Balance: ${args.initial_balance:,.2f}")
    print()
    print(f"Total Trades:    {report.total_trades}")
    print(f"Win Rate:        {report.win_rate:.1%}")
    print(f"Profit Factor:   {report.profit_factor:.2f}")
    print(f"Total Return:    ${report.total_return:,.2f} ({report.total_return_pct:.1f}%)")
    print(f"Max Drawdown:    ${report.max_drawdown:,.2f} ({report.max_drawdown_pct:.1f}%)")
    print(f"Sharpe Ratio:    {report.sharpe_ratio:.2f}")
    print(f"Sortino Ratio:   {report.sortino_ratio:.2f}")
    print(f"Calmar Ratio:    {report.calmar_ratio:.2f}")
    print(f"Avg R:           {report.avg_r:.2f}")
    print(f"Expectancy:      ${report.expectancy:.2f}")
    print()

    # Strategy breakdown
    print("BY STRATEGY:")
    for strat, metrics in report.strategy_breakdown.items():
        print(f"  {strat}: {metrics['trades']} trades, "
              f"{metrics['win_rate']:.1%} WR, "
              f"{metrics['pf']:.2f} PF, "
              f"${metrics['pnl']:,.2f}")
    print()

    # Top/bottom symbols
    print("TOP 5 SYMBOLS:")
    sorted_symbols = sorted(report.symbol_breakdown.items(),
                           key=lambda x: x[1]['pnl'], reverse=True)
    for symbol, metrics in sorted_symbols[:5]:
        print(f"  {symbol}: ${metrics['pnl']:,.2f}, {metrics['win_rate']:.1%} WR")
    print()

    print("BOTTOM 5 SYMBOLS:")
    for symbol, metrics in sorted_symbols[-5:]:
        print(f"  {symbol}: ${metrics['pnl']:,.2f}, {metrics['win_rate']:.1%} WR")
    print()

    # Exit reasons
    print("BY EXIT REASON:")
    for reason, metrics in report.exit_reason_breakdown.items():
        print(f"  {reason}: {metrics['trades']} ({metrics['pct_of_total']:.1f}%), "
              f"{metrics['win_rate']:.1%} WR, ${metrics['pnl']:,.2f}")
    print()

    # Statistical significance
    sig = report.statistical_significance
    print(f"Statistical Significance: p-value = {sig['p_value']:.4f}")
    if sig['is_significant']:
        print("  RESULTS ARE STATISTICALLY SIGNIFICANT (p < 0.05)")
    else:
        print("  Results are NOT statistically significant")
    if sig['has_enough_trades']:
        print(f"  {report.total_trades} trades (>500 minimum)")
    else:
        print(f"  WARNING: Only {report.total_trades} trades (need >500 for significance)")
    print()

    # Decision logic
    print("=" * 60)
    print("DECISION:")
    print("=" * 60)

    if report.profit_factor > 1.2 and report.win_rate > 0.50 and sig['is_significant']:
        print("EDGE CONFIRMED - Continue live validation")
        print("  Next step: Run on single GFT account for 20-30 more trades")
        decision = "EDGE_CONFIRMED"
    elif report.profit_factor > 1.0:
        print("MARGINAL EDGE - Proceed with caution")
        print("  Consider: Reduce position size, tighten filters")
        decision = "MARGINAL_EDGE"
    else:
        print("NO EDGE DETECTED - STOP LIVE TRADING")
        print("  Action required: Redesign strategy before risking more capital")
        decision = "NO_EDGE"
    print()

    # 7. Save outputs
    # Trades CSV
    trades_csv = output_dir / f"trades_{timestamp}.csv"
    save_trades_to_csv(trades, str(trades_csv))
    print(f"Saved trades to: {trades_csv}")

    # Full report
    report_text = analyzer.generate_report()
    report_file = output_dir / f"report_{timestamp}.txt"
    with open(report_file, 'w') as f:
        f.write(report_text)
    print(f"Saved report to: {report_file}")

    # Summary JSON
    summary = {
        'timestamp': timestamp,
        'period': {
            'start': args.start_date,
            'end': args.end_date,
            'train_end': args.train_end,
            'test_only': args.test_only,
        },
        'config': {
            'initial_balance': args.initial_balance,
            'risk_per_trade': args.risk_per_trade,
            'all_strategies': not args.mean_reversion_only,
        },
        'metrics': {
            'total_trades': report.total_trades,
            'win_rate': report.win_rate,
            'profit_factor': report.profit_factor,
            'total_return': report.total_return,
            'total_return_pct': report.total_return_pct,
            'max_drawdown': report.max_drawdown,
            'max_drawdown_pct': report.max_drawdown_pct,
            'sharpe_ratio': report.sharpe_ratio,
            'sortino_ratio': report.sortino_ratio,
            'calmar_ratio': report.calmar_ratio,
            'avg_r': report.avg_r,
            'expectancy': report.expectancy,
        },
        'statistical_significance': {
            'p_value': sig['p_value'],
            'is_significant': sig['is_significant'],
            'has_enough_trades': sig['has_enough_trades'],
        },
        'decision': decision,
        'strategy_breakdown': report.strategy_breakdown,
        'symbol_breakdown': {k: {kk: vv for kk, vv in v.items() if kk != 'asset_class'}
                           for k, v in report.symbol_breakdown.items()},
    }

    summary_file = output_dir / f"summary_{timestamp}.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved summary to: {summary_file}")

    print("\n" + "=" * 60)
    print("BACKTEST COMPLETE")
    print("=" * 60)

    return 0 if decision != "NO_EDGE" else 1


if __name__ == "__main__":
    sys.exit(main())
