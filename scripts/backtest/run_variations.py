#!/usr/bin/env python3
"""
V5 Backtest Variation Runner

Run multiple backtest configurations to find what works.
"""

import argparse
import logging
import sys
import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Optional, Callable
import pandas as pd
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.backtest.data_loader import BacktestDataLoader
from scripts.backtest.multi_alpha_backtest import MultiAlphaBacktest, Signal, StrategyType, Regime
from scripts.backtest.execution_sim import ExecutionSimulator, Trade
from scripts.backtest.analysis import PerformanceAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class TestConfig:
    """Configuration for a backtest variation."""
    name: str
    output_file: str
    # SL/TP configuration
    sl_atr_mult: float = 1.0  # SL = ATR * this
    tp_atr_mult: float = 2.0  # TP = ATR * this
    min_sl_pips: float = 0.0  # Minimum SL in pips
    min_tp_pips: float = 0.0  # Minimum TP in pips
    # Symbol filter
    symbols: Optional[List[str]] = None  # None = all
    # Strategy filter
    strategies: Optional[List[StrategyType]] = None  # None = all
    # ADX filter
    adx_min: Optional[float] = None  # Minimum ADX (for trending)
    adx_max: Optional[float] = None  # Maximum ADX (for ranging)
    # Data
    data_dir: str = "data/m5"
    timeframe: str = "M5"


class VariableMultiAlphaBacktest(MultiAlphaBacktest):
    """Extended backtest class with configurable SL/TP."""

    def __init__(self, config: TestConfig, **kwargs):
        super().__init__(**kwargs)
        self.config = config

    def _adjust_sl_tp(self, signal: Signal, atr: float, symbol: str) -> Signal:
        """Adjust SL/TP based on config."""
        close = signal.entry_price
        direction = signal.direction

        # Calculate base SL/TP distances
        sl_distance = atr * self.config.sl_atr_mult
        tp_distance = atr * self.config.tp_atr_mult

        # Apply pip floors if specified
        if self.config.min_sl_pips > 0:
            pip_value = 0.0001 if 'JPY' not in symbol else 0.01
            min_sl_distance = self.config.min_sl_pips * pip_value
            sl_distance = max(sl_distance, min_sl_distance)

        if self.config.min_tp_pips > 0:
            pip_value = 0.0001 if 'JPY' not in symbol else 0.01
            min_tp_distance = self.config.min_tp_pips * pip_value
            tp_distance = max(tp_distance, min_tp_distance)

        # Set new SL/TP
        if direction == 1:  # Long
            signal.stop_loss = close - sl_distance
            signal.take_profit = close + tp_distance
        else:  # Short
            signal.stop_loss = close + sl_distance
            signal.take_profit = close - tp_distance

        return signal

    def _passes_adx_filter(self, adx: float) -> bool:
        """Check if ADX passes the filter."""
        if self.config.adx_min is not None and adx < self.config.adx_min:
            return False
        if self.config.adx_max is not None and adx > self.config.adx_max:
            return False
        return True

    def _passes_strategy_filter(self, strategy: StrategyType) -> bool:
        """Check if strategy passes the filter."""
        if self.config.strategies is None:
            return True
        return strategy in self.config.strategies

    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[Signal]:
        """Generate signals with config filters applied."""
        all_signals = []

        # Filter symbols if specified
        symbols_to_use = list(data.keys())
        if self.config.symbols:
            symbols_to_use = [s for s in symbols_to_use if s in self.config.symbols]

        for symbol in symbols_to_use:
            df = data[symbol]
            if len(df) < 60:
                continue

            logger.info(f"Generating signals for {symbol}...")
            symbol_signals = []

            for i in range(60, len(df)):
                row = df.iloc[i]
                prev_row = df.iloc[i-1]

                # Check ADX filter
                adx = row.get('adx', 25)
                if not self._passes_adx_filter(adx):
                    continue

                # Detect regime
                regime, _ = self.detect_regime(row, symbol)

                # Check each strategy
                signal = None

                # Trend
                if self._passes_strategy_filter(StrategyType.TREND):
                    signal = self.check_trend_signal(row, prev_row, symbol, regime)

                # Mean Reversion
                if signal is None and self._passes_strategy_filter(StrategyType.MEAN_REVERSION):
                    signal = self.check_mean_reversion_signal(row, prev_row, symbol, regime)

                # Breakout
                if signal is None and self._passes_strategy_filter(StrategyType.BREAKOUT):
                    signal = self.check_breakout_signal(row, prev_row, symbol, regime)

                if signal:
                    # Adjust SL/TP
                    atr = row.get('atr', row['close'] * 0.01)
                    signal = self._adjust_sl_tp(signal, atr, symbol)
                    symbol_signals.append(signal)

            logger.info(f"  {symbol}: {len(symbol_signals)} signals")
            all_signals.extend(symbol_signals)

        # Sort by timestamp
        all_signals.sort(key=lambda s: s.timestamp)
        return all_signals


def run_test(config: TestConfig, test_data: Dict[str, pd.DataFrame]) -> Dict:
    """Run a single test configuration."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Running: {config.name}")
    logger.info(f"{'='*60}")

    # Generate signals
    strategy = VariableMultiAlphaBacktest(config, enable_all_strategies=True)
    signals = strategy.generate_signals(test_data)

    logger.info(f"Generated {len(signals)} signals")

    if not signals:
        return {
            'name': config.name,
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_return_pct': 0,
            'max_drawdown_pct': 0,
            'error': 'No signals generated'
        }

    # Simulate trades
    simulator = ExecutionSimulator(
        initial_balance=10000.0,
        risk_per_trade=0.005
    )
    trades = simulator.run_backtest(signals, test_data)

    logger.info(f"Executed {len(trades)} trades")

    if not trades:
        return {
            'name': config.name,
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_return_pct': 0,
            'max_drawdown_pct': 0,
            'error': 'No trades executed'
        }

    # Analyze
    analyzer = PerformanceAnalyzer(trades, 10000.0, simulator.equity_curve)
    report = analyzer.calculate_metrics()

    result = {
        'name': config.name,
        'config': {
            'sl_atr_mult': config.sl_atr_mult,
            'tp_atr_mult': config.tp_atr_mult,
            'min_sl_pips': config.min_sl_pips,
            'min_tp_pips': config.min_tp_pips,
            'symbols': config.symbols,
            'strategies': [s.value for s in config.strategies] if config.strategies else None,
            'adx_min': config.adx_min,
            'adx_max': config.adx_max,
            'timeframe': config.timeframe,
        },
        'total_trades': report.total_trades,
        'win_rate': round(report.win_rate * 100, 1),
        'profit_factor': round(report.profit_factor, 2),
        'total_return_pct': round(report.total_return_pct, 1),
        'max_drawdown_pct': round(report.max_drawdown_pct, 1),
        'sharpe_ratio': round(report.sharpe_ratio, 2),
        'avg_r': round(report.avg_r, 2),
        'expectancy': round(report.expectancy, 2),
        'strategy_breakdown': report.strategy_breakdown,
    }

    # Save to file
    output_path = Path(config.output_file)
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(f"Saved results to {output_path}")

    return result


def prepare_h1_data(m5_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Resample M5 data to H1."""
    h1_data = {}

    for symbol, df in m5_data.items():
        # Resample OHLCV
        h1_df = df.resample('1h').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()

        # Recalculate indicators
        loader = BacktestDataLoader("data/m5")
        h1_df = loader.add_indicators(h1_df, symbol)

        h1_data[symbol] = h1_df
        logger.info(f"  {symbol}: {len(h1_df)} H1 bars")

    return h1_data


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    print("\n" + "="*60)
    print("V5 BACKTEST VARIATION RUNNER")
    print("="*60)

    # Load M5 data
    print("\nLoading M5 data...")
    loader = BacktestDataLoader("data/m5")
    m5_data = loader.load_all("2025-01-14", "2026-01-31")

    if not m5_data:
        print("ERROR: No data loaded")
        return 1

    print(f"Loaded {len(m5_data)} symbols")

    # Use test period only (Nov 2025 - Jan 2026)
    print("\nFiltering to test period (2025-10-31 onwards)...")
    test_data = {}
    for symbol, df in m5_data.items():
        test_df = df['2025-10-31':]
        if len(test_df) > 60:
            test_data[symbol] = test_df
    print(f"Test data: {len(test_data)} symbols")

    # Prepare H1 data
    print("\nResampling to H1 data...")
    h1_data = prepare_h1_data(test_data)

    # Define test configurations
    tests = [
        # Test 1: Scalping R:R (tight TP, wider SL)
        TestConfig(
            name="Test 1: Scalping R:R (SL=2.0 ATR, TP=1.0 ATR)",
            output_file="backtest_results/test1_scalp_rr.json",
            sl_atr_mult=2.0,
            tp_atr_mult=1.0,
            timeframe="M5"
        ),

        # Test 2: 1:1 R:R with pip floors
        TestConfig(
            name="Test 2: 1:1 R:R (15 pip floors)",
            output_file="backtest_results/test2_1to1_rr.json",
            sl_atr_mult=1.0,
            tp_atr_mult=1.0,
            min_sl_pips=15.0,
            min_tp_pips=15.0,
            timeframe="M5"
        ),

        # Test 3: H1 timeframe
        TestConfig(
            name="Test 3: H1 Timeframe",
            output_file="backtest_results/test3_h1.json",
            sl_atr_mult=1.0,
            tp_atr_mult=2.0,
            timeframe="H1"
        ),

        # Test 4: Mean Reversion Only (ranging pairs)
        TestConfig(
            name="Test 4: Mean Reversion Only (ranging pairs, ADX<25)",
            output_file="backtest_results/test4_mr_only.json",
            sl_atr_mult=1.0,
            tp_atr_mult=2.0,
            symbols=["EURCHF", "EURGBP", "AUDUSD"],  # AUDNZD not available
            strategies=[StrategyType.MEAN_REVERSION],
            adx_max=25.0,
            timeframe="M5"
        ),

        # Test 5: Trend Only (trending pairs, H1)
        TestConfig(
            name="Test 5: Trend Only (JPY crosses + indices, ADX>30, H1)",
            output_file="backtest_results/test5_trend_only.json",
            sl_atr_mult=1.0,
            tp_atr_mult=2.0,
            symbols=["USDJPY", "EURJPY", "GBPJPY", "CADJPY", "AUDJPY", "US30", "NAS100"],
            strategies=[StrategyType.TREND],
            adx_min=30.0,
            timeframe="H1"
        ),
    ]

    # Run all tests
    results = []
    for config in tests:
        # Use appropriate data
        if config.timeframe == "H1":
            # Filter H1 data by symbols if specified
            data_to_use = h1_data
            if config.symbols:
                data_to_use = {s: h1_data[s] for s in config.symbols if s in h1_data}
        else:
            data_to_use = test_data
            if config.symbols:
                data_to_use = {s: test_data[s] for s in config.symbols if s in test_data}

        result = run_test(config, data_to_use)
        results.append(result)

    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE - ALL TEST VARIATIONS")
    print("="*80)
    print(f"{'Test':<50} {'Trades':>8} {'Win%':>7} {'PF':>6} {'Return%':>10} {'MaxDD%':>8}")
    print("-"*80)

    for r in results:
        print(f"{r['name'][:50]:<50} {r['total_trades']:>8} {r['win_rate']:>6.1f}% {r['profit_factor']:>6.2f} {r['total_return_pct']:>9.1f}% {r['max_drawdown_pct']:>7.1f}%")

    print("-"*80)

    # Find best result
    profitable = [r for r in results if r['profit_factor'] > 1.0]
    if profitable:
        best = max(profitable, key=lambda x: x['profit_factor'])
        print(f"\nBEST RESULT: {best['name']}")
        print(f"  Profit Factor: {best['profit_factor']:.2f}")
        print(f"  Win Rate: {best['win_rate']:.1f}%")
        print(f"  Return: {best['total_return_pct']:.1f}%")
    else:
        print("\nNO PROFITABLE CONFIGURATION FOUND")
        best = max(results, key=lambda x: x['profit_factor'])
        print(f"Least bad: {best['name']} (PF: {best['profit_factor']:.2f})")

    # Save combined results
    combined_path = Path("backtest_results/all_variations_summary.json")
    with open(combined_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'results': results,
            'best_test': best['name'] if profitable else None
        }, f, indent=2, default=str)
    print(f"\nSaved combined summary to {combined_path}")

    print("\n" + "="*60)
    print("VARIATION TESTING COMPLETE")
    print("="*60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
