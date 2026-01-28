#!/usr/bin/env python3
"""
Test 6: Aggressive filtering on Test 5 baseline to find edge.

Goal: Push profit factor above 1.0
"""

import logging
import sys
import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Optional
import pandas as pd
import numpy as np

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.backtest.data_loader import BacktestDataLoader
from scripts.backtest.multi_alpha_backtest import MultiAlphaBacktest, Signal, StrategyType, Regime
from scripts.backtest.execution_sim import ExecutionSimulator
from scripts.backtest.analysis import PerformanceAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class FilterConfig:
    """Filter configuration for Test 6."""
    name: str
    # ADX filter
    adx_min: float = 30.0
    # Session filter (hours in UTC)
    session_filter: bool = False
    london_start: int = 7
    london_end: int = 16
    ny_start: int = 13
    ny_end: int = 21
    # EMA alignment
    ema_alignment: bool = False
    # RSI filter
    rsi_filter: bool = False
    rsi_min: float = 40.0
    rsi_max: float = 60.0
    # ATR filter
    atr_filter: bool = False


class FilteredTrendBacktest(MultiAlphaBacktest):
    """Trend-only backtest with aggressive filters."""

    def __init__(self, filter_config: FilterConfig, **kwargs):
        super().__init__(**kwargs)
        self.filter_config = filter_config
        self.filtered_reasons = {
            'adx': 0,
            'session': 0,
            'ema': 0,
            'rsi': 0,
            'atr': 0,
            'passed': 0
        }

    def _in_trading_session(self, timestamp: datetime) -> bool:
        """Check if timestamp is within London or NY session."""
        hour = timestamp.hour
        # London: 07:00-16:00 UTC
        # NY: 13:00-21:00 UTC
        # Combined: 07:00-21:00 with overlap 13:00-16:00
        london = self.filter_config.london_start <= hour < self.filter_config.london_end
        ny = self.filter_config.ny_start <= hour < self.filter_config.ny_end
        return london or ny

    def _check_ema_alignment(self, row: pd.Series, direction: int) -> bool:
        """Check if price is on correct side of EMA20 and EMA50."""
        close = row['close']
        ema20 = row.get('ema_20', row.get('ema20', close))
        ema50 = row.get('ema_50', row.get('ema50', close))

        if direction == 1:  # Long: price above both EMAs
            return close > ema20 and close > ema50
        else:  # Short: price below both EMAs
            return close < ema20 and close < ema50

    def _check_rsi_filter(self, row: pd.Series) -> bool:
        """Check if RSI is in the neutral zone (not exhausted)."""
        rsi = row.get('rsi', 50)
        return self.filter_config.rsi_min <= rsi <= self.filter_config.rsi_max

    def _check_atr_filter(self, row: pd.Series) -> bool:
        """Check if current ATR is above average (volatility present)."""
        atr = row.get('atr', 0)
        atr_avg = row.get('atr_sma', row.get('atr_avg', atr))
        if atr_avg == 0:
            return True
        return atr > atr_avg

    def generate_signals(self, data: Dict[str, pd.DataFrame]) -> List[Signal]:
        """Generate trend signals with aggressive filters."""
        all_signals = []
        self.filtered_reasons = {k: 0 for k in self.filtered_reasons}

        for symbol in data.keys():
            df = data[symbol]
            if len(df) < 60:
                continue

            logger.info(f"Generating signals for {symbol}...")
            symbol_signals = []

            for i in range(60, len(df)):
                row = df.iloc[i]
                prev_row = df.iloc[i-1]

                # Filter 1: ADX threshold
                adx = row.get('adx', 25)
                if adx < self.filter_config.adx_min:
                    self.filtered_reasons['adx'] += 1
                    continue

                # Filter 2: Session filter
                if self.filter_config.session_filter:
                    timestamp = row.name if hasattr(row, 'name') else datetime.now()
                    if not self._in_trading_session(timestamp):
                        self.filtered_reasons['session'] += 1
                        continue

                # Detect regime and check for trend signal
                regime, _ = self.detect_regime(row, symbol)
                signal = self.check_trend_signal(row, prev_row, symbol, regime)

                if signal is None:
                    continue

                # Filter 3: EMA alignment
                if self.filter_config.ema_alignment:
                    if not self._check_ema_alignment(row, signal.direction):
                        self.filtered_reasons['ema'] += 1
                        continue

                # Filter 4: RSI filter (momentum, not exhausted)
                if self.filter_config.rsi_filter:
                    if not self._check_rsi_filter(row):
                        self.filtered_reasons['rsi'] += 1
                        continue

                # Filter 5: ATR filter (volatility present)
                if self.filter_config.atr_filter:
                    if not self._check_atr_filter(row):
                        self.filtered_reasons['atr'] += 1
                        continue

                # Signal passed all filters
                self.filtered_reasons['passed'] += 1
                symbol_signals.append(signal)

            logger.info(f"  {symbol}: {len(symbol_signals)} signals")
            all_signals.extend(symbol_signals)

        all_signals.sort(key=lambda s: s.timestamp)
        return all_signals


def add_atr_sma(df: pd.DataFrame) -> pd.DataFrame:
    """Add ATR SMA for volatility filter."""
    if 'atr' in df.columns:
        df['atr_sma'] = df['atr'].rolling(window=20).mean()
    return df


def run_filtered_test(config: FilterConfig, data: Dict[str, pd.DataFrame]) -> Dict:
    """Run a single filtered test."""
    logger.info(f"\nRunning: {config.name}")
    logger.info(f"  ADX min: {config.adx_min}")
    logger.info(f"  Session filter: {config.session_filter}")
    logger.info(f"  EMA alignment: {config.ema_alignment}")
    logger.info(f"  RSI filter: {config.rsi_filter}")
    logger.info(f"  ATR filter: {config.atr_filter}")

    strategy = FilteredTrendBacktest(config, enable_all_strategies=True)
    signals = strategy.generate_signals(data)

    logger.info(f"Filter stats: {strategy.filtered_reasons}")
    logger.info(f"Generated {len(signals)} signals")

    if not signals:
        return {
            'name': config.name,
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_return_pct': 0,
            'max_drawdown_pct': 0,
            'filter_stats': strategy.filtered_reasons,
            'error': 'No signals generated'
        }

    simulator = ExecutionSimulator(initial_balance=10000.0, risk_per_trade=0.005)
    trades = simulator.run_backtest(signals, data)

    if not trades:
        return {
            'name': config.name,
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'total_return_pct': 0,
            'max_drawdown_pct': 0,
            'filter_stats': strategy.filtered_reasons,
            'error': 'No trades executed'
        }

    analyzer = PerformanceAnalyzer(trades, 10000.0, simulator.equity_curve)
    report = analyzer.calculate_metrics()

    return {
        'name': config.name,
        'total_trades': report.total_trades,
        'win_rate': round(report.win_rate * 100, 1),
        'profit_factor': round(report.profit_factor, 2),
        'total_return_pct': round(report.total_return_pct, 1),
        'max_drawdown_pct': round(report.max_drawdown_pct, 1),
        'sharpe_ratio': round(report.sharpe_ratio, 2),
        'expectancy': round(report.expectancy, 2),
        'filter_stats': strategy.filtered_reasons,
    }


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    print("\n" + "="*70)
    print("TEST 6: AGGRESSIVE FILTERING ON TREND STRATEGY")
    print("Goal: Push profit factor above 1.0")
    print("="*70)

    # Load M5 data
    print("\nLoading M5 data...")
    loader = BacktestDataLoader("data/m5")
    m5_data = loader.load_all("2025-01-14", "2026-01-31")

    # Filter to test period and target symbols
    target_symbols = ["USDJPY", "EURJPY", "GBPJPY", "CADJPY", "AUDJPY", "US30", "NAS100"]
    test_data_m5 = {}
    for symbol in target_symbols:
        if symbol in m5_data:
            df = m5_data[symbol]['2025-10-31':]
            if len(df) > 60:
                test_data_m5[symbol] = df

    print(f"Target symbols: {list(test_data_m5.keys())}")

    # Resample to H1
    print("\nResampling to H1...")
    h1_data = {}
    for symbol, df in test_data_m5.items():
        h1_df = df.resample('1h').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }).dropna()

        # Add indicators
        h1_df = loader.add_indicators(h1_df, symbol)
        # Add ATR SMA for volatility filter
        h1_df = add_atr_sma(h1_df)

        h1_data[symbol] = h1_df
        print(f"  {symbol}: {len(h1_df)} H1 bars")

    # Define test configurations
    tests = [
        # Test 5 baseline (for comparison)
        FilterConfig(
            name="Test 5 (baseline): ADX>30 only",
            adx_min=30.0,
        ),

        # Test 6a: Higher ADX
        FilterConfig(
            name="Test 6a: ADX>40 only",
            adx_min=40.0,
        ),

        # Test 6b: ADX + Session
        FilterConfig(
            name="Test 6b: ADX>40 + Session filter",
            adx_min=40.0,
            session_filter=True,
        ),

        # Test 6c: ADX + Session + EMA
        FilterConfig(
            name="Test 6c: ADX>40 + Session + EMA alignment",
            adx_min=40.0,
            session_filter=True,
            ema_alignment=True,
        ),

        # Test 6d: All filters
        FilterConfig(
            name="Test 6d: All filters combined",
            adx_min=40.0,
            session_filter=True,
            ema_alignment=True,
            rsi_filter=True,
            atr_filter=True,
        ),

        # Bonus: Try ADX>50 (very strong trends)
        FilterConfig(
            name="Test 6e: ADX>50 (extreme trends)",
            adx_min=50.0,
            session_filter=True,
            ema_alignment=True,
        ),
    ]

    # Run all tests
    results = []
    for config in tests:
        result = run_filtered_test(config, h1_data)
        results.append(result)

    # Print results table
    print("\n" + "="*90)
    print("RESULTS COMPARISON - TEST 6 VARIATIONS")
    print("="*90)
    print(f"{'Test':<45} {'Trades':>8} {'Win%':>7} {'PF':>6} {'Return%':>10} {'MaxDD%':>8}")
    print("-"*90)

    for r in results:
        pf_marker = " ✓" if r['profit_factor'] >= 1.0 else ""
        print(f"{r['name'][:45]:<45} {r['total_trades']:>8} {r['win_rate']:>6.1f}% {r['profit_factor']:>5.2f}{pf_marker} {r['total_return_pct']:>9.1f}% {r['max_drawdown_pct']:>7.1f}%")

    print("-"*90)

    # Find profitable tests
    profitable = [r for r in results if r['profit_factor'] >= 1.0]
    if profitable:
        print(f"\n[OK] FOUND {len(profitable)} PROFITABLE CONFIGURATION(S):")
        for p in profitable:
            print(f"  - {p['name']}: PF={p['profit_factor']:.2f}, WR={p['win_rate']:.1f}%, Return={p['total_return_pct']:.1f}%")
    else:
        print("\n[X] NO PROFITABLE CONFIGURATION FOUND")
        best = max(results, key=lambda x: x['profit_factor'])
        print(f"  Closest: {best['name']} (PF: {best['profit_factor']:.2f})")

    # Analysis
    print("\n" + "="*70)
    print("ANALYSIS")
    print("="*70)

    for r in results:
        if 'filter_stats' in r:
            stats = r['filter_stats']
            print(f"\n{r['name']}:")
            print(f"  Passed filters: {stats.get('passed', 0)}")
            print(f"  Filtered by ADX: {stats.get('adx', 0)}")
            print(f"  Filtered by Session: {stats.get('session', 0)}")
            print(f"  Filtered by EMA: {stats.get('ema', 0)}")
            print(f"  Filtered by RSI: {stats.get('rsi', 0)}")
            print(f"  Filtered by ATR: {stats.get('atr', 0)}")

    # Save results
    output_path = Path("backtest_results/test6_aggressive_filters.json")
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'target_symbols': target_symbols,
            'results': results,
            'profitable_found': len(profitable) > 0
        }, f, indent=2, default=str)
    print(f"\nSaved results to {output_path}")

    print("\n" + "="*70)
    print("TEST 6 COMPLETE")
    print("="*70)

    return 0 if profitable else 1


if __name__ == "__main__":
    sys.exit(main())
